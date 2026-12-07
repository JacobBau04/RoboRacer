#!/usr/bin/env python3
from dataclasses import dataclass
from functools import partial
from typing import final

import jax
import jax.numpy as jnp
import numpy as np
import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from mppi_utils import calc_interpolated_ref_trajectory
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from nav_msgs.msg import Path
import os
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped
from infer_env import InferEnv, load_wall_distance_field
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import Float32MultiArray
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point
import time
import threading
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

class WallEnv(InferEnv):
    def __init__(self, map_yaml):
        sdf, origin, resolution = load_wall_distance_field(map_yaml)

        self.wall_sdf = jnp.asarray(sdf, dtype=jnp.float32)
        self.wall_origin = jnp.asarray(origin, dtype=jnp.float32)
        self.wall_resolution = float(resolution)

    # how far [m] to look for a wall, and how many ray-march steps to take
    WALL_RAY_MAX = 5.0
    WALL_RAY_STEPS = 30

    def _sdf(self, xy):
        """Distance to the nearest wall at points of any shape (..., 2)."""
        flat = xy.reshape(-1, 2)
        return self.sample_wall_distance(flat).reshape(xy.shape[:-1])

    def _ref_heading(self, xy, ref):
        """Heading of the nearest reference point to each xy, shape (...)."""
        d2 = jnp.sum((xy[..., None, :] - ref[:, :2]) ** 2, axis=-1)
        return ref[jnp.argmin(d2, axis=-1), 2]

    def _ray_wall_distance(self, xy, ref, side):
        """
        Distance from xy to the wall along the reference path's normal.
        side = +1 for left, -1 for right. Sphere-traces the SDF: each step
        moves by the distance to the nearest wall, so it never passes one.
        """
        yaw = self._ref_heading(xy, ref)
        direction = side * jnp.stack((-jnp.sin(yaw), jnp.cos(yaw)), axis=-1)

        def body(_, t):
            step = self._sdf(xy + direction * t[..., None])
            return jnp.minimum(t + step, self.WALL_RAY_MAX)

        return jax.lax.fori_loop(0, self.WALL_RAY_STEPS, body,
                                 jnp.zeros(xy.shape[:-1], dtype=jnp.float32))

    def sample_left_wall_distance(self, xy, ref):
        """Distance to the wall on the left of the reference path, shape (...)."""
        return self._ray_wall_distance(xy, ref, 1.0)

    def sample_right_wall_distance(self, xy, ref):
        """Distance to the wall on the right of the reference path, shape (...)."""
        return self._ray_wall_distance(xy, ref, -1.0)

@dataclass(frozen=True)
class MPPIConfig:
    # frozen so jax.jit can take it as a static argument: use tuples, not arrays
    NX: int = 4  # length of state vector: x = [p_x, p_y, yaw, v]
    NU: int = 2  # length of input vector: u = [a, delta]
    T: int = 4096 # number of sampled control sequences
    H: int = 20  # horizon length
    DT: float = 0.1  # time step [s]
    INTEGRATOR: str = "rk4"  # "euler" or "rk4" (bonus)

    # ---------------------------------------------------
    # TODO: you may need to tune the following parameters
    LAMBDA: float = 0.05  # temperature
    U_STD: tuple = (1.0, 0.12)  # std of the sampled inputs [a, delta]
    WB: float = 0.33  # Wheelbase [m]
    MIN_STEER: float = -0.4189  # minimum steering angle [rad]
    MAX_STEER: float = 0.4189  # maximum steering angle [rad]
    MIN_ACCEL: float = -3.0  # minimum acceleration [m/ss]
    MAX_ACCEL: float = 3.0  # maximum acceleration [m/ss]
    MIN_SPEED: float = 0.0  # minimum speed [m/s]
    MAX_SPEED: float = 2.5  # maximum speed [m/s]


    
    # Tracking
    TRACK_DEVIATION_PENALTY = 0.25
    HEADING_PENALTY = 0.5
    VELOCITY_PENALTY = 1

    # Collision avoidance
    WALL_AVOIDANCE_PENALTY = 600.0
    OPPONENT_AVOIDANCE_PENALTY = 450.0

    # Control smoothnes
    ACCELLERATION_PENALTY = 0.1
    STEERING_ANGLE_PENALTY = 0.1

    # Progress
    PROGRESS_PENALTY = 0

    # Clearance
    CAR_RADIUS = 0.16
    WALL_BUBBLE = 0.15
    OPPONENT_BUBBLE = 0.3

    #Search scoring (gaussians)
    # Each Gaussian is score = 1 - exp(-max(d - RADIUS, 0)^2 / (2 * SIGMA^2)):
    # 0 inside RADIUS, rising to ~1 by about RADIUS + 3*SIGMA. Keep SIGMA small
    # so the score acts as a sharp "too close / fine" boundary. A large SIGMA
    # keeps rewarding extra distance well past RADIUS, which in a 1.7 m
    # corridor ranks centre-hugging and braking-behind-the-opponent plans above
    # racing-line and passing plans (the car stopped behind obstacles).
    # Odom is the rear axle and the car's nose is ~0.46 m ahead of it, so the
    # wall radius covers the nose, not just a circle around the rear axle.
    WALL_SAMPLING_RADIUS: float = 0.46
    WALL_SIGMA: float = 0.05
    OPPONENT_SAMPLING_RADIUS: float = 0.46  # e.g. CAR_RADIUS + OPPONENT_BUBBLE
    OPPONENT_SIGMA: float = 0.1  # a bit softer than the walls: predictions are uncertain

    SEARCH_STD = (1.0, 0.35)
    FEW_SAMPLES = 50
    TOP_TRAJECTORIES = 3
    # Search noise is drawn at SEARCH_KNOTS points across the horizon and linearly
    # interpolated between them, so each search sample is a smooth manoeuvre
    # (e.g. "drift left, then straighten") instead of jagged per-step noise.
    # Must be >= 2. Fewer knots = smoother, broader manoeuvres.
    SEARCH_KNOTS: int = 4
    # How strongly the search score prefers low-cost candidates among the
    # feasible ones: quality = exp(-normalized_cost / SCORE_TEMPERATURE), with
    # normalized_cost in [0, 1]. Smaller = only the very best candidates score
    # well; larger = score is driven mostly by the feasibility Gaussian.
    SCORE_TEMPERATURE: float = 0.3

    #Sampling Around Winners
    TOTAL_ROLLOUTS: int = 500
    ROLL_STD = (1.0,0.12)

def dynamics(x, u, cfg):
    """
    Kinematic bicycle model f(x, u) of a single state (README Section II.a)
    Use jnp instead of np or math so JAX can trace it.
    :param x: state [p_x, p_y, yaw, v], shape (NX,)
    :param u: input [a, delta],def dynamics(x, u, cfg):
    """
    wheelbase = cfg.WB

    x_next = x[3] * jnp.cos(x[2])
    y_next = x[3] * jnp.sin(x[2])
    theta_next = (x[3]/wheelbase) * jnp.tan(u[1])
    v_next = u[0]
    
    return jnp.array([x_next,y_next,theta_next,v_next])

def opponent_gaussian(x, opponent_xy, cfg):
    opponent_feasability_gaussian = 1 - jnp.exp(
    -jnp.maximum(jnp.linalg.norm(x - opponent_xy, axis=-1) - cfg.OPPONENT_SAMPLING_RADIUS, 0.0)**2
    / (2 * cfg.OPPONENT_SIGMA**2))
    return opponent_feasability_gaussian

def wall_gaussians(x, wall_env, ref,cfg):
    left_distance = wall_env.sample_left_wall_distance(xy=x, ref=ref)
    left_distance = jnp.where(jnp.isnan(left_distance), 0.0, left_distance)

    right_distance = wall_env.sample_right_wall_distance(xy=x, ref=ref)
    right_distance = jnp.where(jnp.isnan(right_distance), 0.0, right_distance)
    
    left_wall_gaussian = 1 - jnp.exp(-jnp.maximum(left_distance-cfg.WALL_SAMPLING_RADIUS,0.0) **2 / (2*cfg.WALL_SIGMA**2))
    right_wall_gaussian = 1 - jnp.exp(-jnp.maximum(right_distance-cfg.WALL_SAMPLING_RADIUS,0.0) **2 / (2*cfg.WALL_SIGMA**2))
    return left_wall_gaussian,right_wall_gaussian

def drive_gaussian(x,opponent_xy,wall_env,ref,cfg):
     left_wall_gaussian,right_wall_gaussian = wall_gaussians(x,wall_env,ref,cfg)
     opponent_gaussian_1 = opponent_gaussian(x,opponent_xy,cfg)
     drive_gaussian = left_wall_gaussian * right_wall_gaussian * opponent_gaussian_1
     return drive_gaussian


def step_euler(x, u, cfg):
    """
    Forward Euler step: x_{k+1} = x_k + f(x_k, u_k) * DT (README Section II.b.i)
    :return: next state, shape (NX,)
    """

    step = x + dynamics(x,u,cfg) * cfg.DT

    velocity = jnp.clip(step[3], cfg.MIN_SPEED, cfg.MAX_SPEED)

    step = step.at[3].set(velocity)

    return step


def step_rk4(x, u, cfg):
    """
    def step_rk4(x, u, cfg):
    """
    dt = cfg.DT

    k1 = dynamics(x, u, cfg)
    k2 = dynamics(x + 0.5 * dt * k1, u, cfg)
    k3 = dynamics(x + 0.5 * dt * k2, u, cfg)
    k4 = dynamics(x + dt * k3, u, cfg)

    x_next = x + (dt / 6.0) * (k1 + 2.0*k2 + 2.0*k3 + k4)

    # Enforce velocity limits
    velocity = jnp.clip(x_next[3], cfg.MIN_SPEED, cfg.MAX_SPEED)
    x_next = x_next.at[3].set(velocity)

    return x_next


def step(x, u, cfg):
    """
    Discretized dynamics F(x, u): the state after DT, holding u constant
    """
    if cfg.INTEGRATOR == "rk4":
        return step_rk4(x, u, cfg)
    return step_euler(x, u, cfg)


def simulate(x0, U, cfg):
    """
    Simulate one control sequence from x0
    :param x0: initial state, shape (NX,)
    :param U: control sequence u_0 ... u_{H-1}, shape (H, NU)
    :return: states x_0 ... x_H, shape (H+1, NX), starting with x0
    """
    def f(x, u):
        x_next = step(x, u, cfg)
        return x_next, x_next

    _, trajectories = jax.lax.scan(f, x0, U)  
    return jnp.vstack((x0, trajectories))

simulate_jit = jax.jit(simulate, static_argnames="cfg")

def rollout(x0, U, cfg):
    """
    Simulate all T sampled control sequences from x0, in parallel
    :param x0: initial state, shape (NX,)
    :param U: sampled control sequences, shape (T, H, NU)
    :return: states, shape (T, H+1, NX)
    """

    rollout_batched = jax.vmap(simulate,in_axes=(None,0,None))
    rollout_trajectories = rollout_batched(x0,U,cfg)


    return rollout_trajectories


def cost(X, U, ref, cfg, opponent_xy, wall_env,
         debug=False, return_components=False):
    """
    Cost of each step of one trajectory (README Section III.a): c[t] is the cost
    of applying u_t and reaching x_{t+1}
        c[t] = (x_{t+1} - ref_{t+1})^T Q (x_{t+1} - ref_{t+1})   (Qf for the last step)
             + u_t^T R u_t
             + (u_t - u_{t-1})^T Rd (u_t - u_{t-1})              (from t = 1)
    :param X: states x_0 ... x_H, shape (H+1, NX)
    :param U: inputs u_0 ... u_{H-1}, shape (H, NU)
    :param ref: reference states, shape (H+1, NX)
    :return: c, shape (H,)
    """

    
    def track_deviation_penalty(X,ref):
        """
        Penalty for raceline deviation
        """
        XY_coords = X[1:,:2]
        ref_coords = ref[1:,:2]
        deltas = jnp.linalg.norm(XY_coords-ref_coords,axis=1)
        return deltas **2

    def heading_error(X,ref):
        """
        Keep heading relatively close to the waypoint heading
        """
        heading_X = X[1:, 2]
        heading_ref = ref[1:, 2]
        heading_errors = jnp.arctan2(
            jnp.sin(heading_ref-heading_X),
            jnp.cos(heading_ref-heading_X)
            )
        return heading_errors **2
      
    def progress_around_track(X,ref):
        """
        Measure Arclength progress on the raceline
        """

        car_position_initial = X[0,:2]
        car_position_final = X[-1,:2]

        segment_starts = ref[:-1, :2]
        segment_ends = ref[1:, :2]

        segment_vectors = segment_ends - segment_starts

        normed_delta = jnp.maximum(jnp.linalg.norm(segment_vectors, axis=1), 1e-6)


        n_hat= segment_vectors/normed_delta[:,None]
        t_initial = jnp.sum((car_position_initial - segment_starts) * n_hat, axis=1)
        a_initial = jnp.clip(t_initial / normed_delta, 0.0, 1.0)
        projected_initial = segment_starts + a_initial[:, None] * segment_vectors

        t_final = jnp.sum((car_position_final - segment_starts) * n_hat,axis=1)
        a_final = jnp.clip(t_final / normed_delta, 0.0, 1.0)
        projected_final = segment_starts + a_final[:, None] * segment_vectors

        distances_initial = jnp.linalg.norm(projected_initial - car_position_initial,axis=1)
        distances_final = jnp.linalg.norm(projected_final - car_position_final,axis=1)


        closest_segment_initial = jnp.argmin(distances_initial)
        closest_segment_final = jnp.argmin(distances_final)


        # SELECT THE CORRECT PROJECTIONS

        projected_initial = projected_initial[closest_segment_initial]
        projected_final = projected_final[closest_segment_final]

        a_initial = a_initial[closest_segment_initial]
        a_final = a_final[closest_segment_final]


        segment_lengths = jnp.linalg.norm(segment_vectors, axis=1)

        cumulative_lengths = jnp.concatenate((
            jnp.zeros(1),
            jnp.cumsum(segment_lengths)
        ))

        s_initial = (
            cumulative_lengths[closest_segment_initial]
            + a_initial * segment_lengths[closest_segment_initial]
        )

        s_final = (
            cumulative_lengths[closest_segment_final]
            + a_final * segment_lengths[closest_segment_final]
        )

        arclength = s_final - s_initial

        return arclength
    
    def wall_avoidance(X,wall_env,cfg):
            """
            Penalty for avoiding walls
            """
            wall_distances = wall_env.sample_wall_distance(X[1:, :2])

            clearance_violation = jnp.maximum(
                cfg.CAR_RADIUS + cfg.WALL_BUBBLE - wall_distances,
                0.0
                    )
            
            return clearance_violation ** 2

    def opponent_avoidance(X, opponent_xy, cfg):
        """
        Lazy Implementation. Does not use Gaussians - Needs Updates
        """

        ego_xy = X[1:, :2]

        distances = jnp.linalg.norm(
            ego_xy - opponent_xy,
            axis=1
        )

        clearance_violation = jnp.maximum(
            cfg.CAR_RADIUS + cfg.OPPONENT_BUBBLE - distances,
            0.0
        )

        return clearance_violation ** 2

    def accelleration_delta(U):
        """
        Penalty for jerky accelleration
        """
        accelleration= U[:,0]
        accelleration_second = accelleration[1:]
        accelleration_first = accelleration[:-1]
        deltas = accelleration_second - accelleration_first
        return jnp.concatenate((jnp.zeros(1), deltas**2))
        
    def steering_angle_delta(U):
        """
        Penalty for fast steering angle changes
        """
        steering_angle = U[:,-1]
        steering_angle_second = steering_angle[1:]
        steering_angle_first = steering_angle[:-1]
        deltas = steering_angle_second - steering_angle_first
        return jnp.concatenate((jnp.zeros(1), deltas**2))

    def velocity_error(X, ref):
        """
        Penalty velocity delta
        """
        velocity_X = X[1:, 3]
        velocity_ref = ref[1:, 3]
        return (velocity_X - velocity_ref) **2

    track_cost = track_deviation_penalty(X, ref) * cfg.TRACK_DEVIATION_PENALTY

    heading_cost = heading_error(X, ref) * cfg.HEADING_PENALTY

    opponent_cost = opponent_avoidance(X, opponent_xy,cfg) * cfg.OPPONENT_AVOIDANCE_PENALTY

    wall_cost = wall_avoidance(X,wall_env,cfg) * cfg.WALL_AVOIDANCE_PENALTY

    accel_cost = accelleration_delta(U) * cfg.ACCELLERATION_PENALTY

    steering_cost = steering_angle_delta(U) * cfg.STEERING_ANGLE_PENALTY

    velocity_cost = velocity_error(X, ref) * cfg.VELOCITY_PENALTY

    progress_cost = -progress_around_track(X, ref) * cfg.PROGRESS_PENALTY / cfg.H

    cost_array = (
        track_cost
        + heading_cost
        + opponent_cost
        + accel_cost
        + steering_cost
        + velocity_cost
        + wall_cost
        + progress_cost
    )

    if return_components:
        return {
            "Track": jnp.sum(track_cost),
            "Heading": jnp.sum(heading_cost),
            "Opponent": jnp.sum(opponent_cost),
            "Wall": jnp.sum(wall_cost),
            "Acceleration": jnp.sum(accel_cost),
            "Steering": jnp.sum(steering_cost),
            "Velocity": jnp.sum(velocity_cost),
            "Progress": jnp.sum(progress_cost),
            "TOTAL": jnp.sum(cost_array)
        }

    return cost_array


@partial(jax.jit, static_argnames=("cfg", "wall_env"))
def mppi_step(key, U, x0, ref, cfg, opponent_xy, wall_env):
    """
    One MPPI update (README Section IV)
    :param key: JAX random key, a new one at every call
    :param U: mean control sequence, already warm started, shape (H, NU)
    :param x0: current state, shape (NX,)
    :param ref: reference states, shape (H+1, NX)
    :param cfg: MPPIConfig
    :return: the new mean control sequence, shape (H, NU),
             the sampled trajectories (for visualization), shape (T, H+1, NX),
             and the weights of the samples at each step, shape (T, H)
    For the covariance update (bonus), you may change the inputs and outputs.
    """
    # --------------------------------------------------------
    # TODO 1. Sample: T control sequences around U with noise of std cfg.U_STD
    #         (jax.random.normal(key, shape)), clipped to the input bounds.
    #         Bonus: sample from a truncated distribution instead of clipping
    

    # Two independent keys so the search noise and the refinement noise are
    # different random numbers (the same key would give identical draws).
    key_search, key_refine = jax.random.split(key)

    U_min = jnp.array([cfg.MIN_ACCEL,-cfg.MAX_STEER])
    U_max = jnp.array([cfg.MAX_ACCEL,cfg.MAX_STEER])

    # Per-step cost of one trajectory, vectorized over many trajectories.
    # Used twice: to rank the search candidates and to weight the refined rollouts.
    cost_vectorized = jax.vmap(cost, in_axes=(0, 0, None, None, None, None))

    # ======================================================================
    # STAGE 1 - SEARCH: a few broad, smooth candidates around the current plan
    # ======================================================================
    # Draw noise at SEARCH_KNOTS points spread over the horizon, then linearly
    # interpolate to every one of the H steps. Each candidate becomes a smooth
    # manoeuvre (shape (FEW_SAMPLES, H, NU)) rather than per-step white noise,
    # which mostly cancels itself out and produces jagged steering.
    knot_noise = jax.random.normal(
        key_search, shape=(cfg.FEW_SAMPLES, cfg.SEARCH_KNOTS, cfg.NU)
    ) * jnp.array(cfg.SEARCH_STD)

    # Position of each step along the knots, e.g. 0.0 ... 3.0 for 4 knots.
    knot_position = jnp.linspace(0.0, cfg.SEARCH_KNOTS - 1, cfg.H)
    # Index of the knot to the left of each step (capped so left+1 is valid),
    # and how far the step sits between that knot and the next one (0..1).
    left_knot = jnp.clip(jnp.floor(knot_position).astype(jnp.int32), 0, cfg.SEARCH_KNOTS - 2)
    blend = (knot_position - left_knot)[None, :, None]
    search_noise = knot_noise[:, left_knot] * (1.0 - blend) + knot_noise[:, left_knot + 1] * blend

    search_controls = jnp.clip(U[None, :, :] + search_noise, U_min, U_max)

    # Candidate 0 is the warm-started plan U itself, with no noise added.
    # U is the good region found on the previous tick, so it competes in the
    # search like any other candidate: if it still scores best, the refinement
    # keeps sampling there; if it heads into a wall or the opponent, its score
    # collapses and the rollouts move to whichever search candidate wins.
    candidate_controls = jnp.concatenate((U[None, :, :], search_controls), axis=0)  # (FEW_SAMPLES+1, H, NU)
    candidate_trajectories = rollout(x0, candidate_controls, cfg)                   # (FEW_SAMPLES+1, H+1, NX)

    # ======================================================================
    # STAGE 2 - SCORE: feasibility (Gaussians) x quality (cost)
    # ======================================================================
    # Feasibility: the Gaussian field is ~1 far from walls/opponent and ~0 when
    # too close. drive_gaussian returns one value per point, shape
    # (candidates, H); a trajectory is only as safe as its worst moment, so
    # take the minimum over time. The start state x0 is skipped ([:, 1:]) so the
    # H points line up with the H rows of opponent_xy.
    candidate_xy = candidate_trajectories[:, 1:, :2]
    point_feasibility = drive_gaussian(candidate_xy, opponent_xy, wall_env, ref, cfg)
    feasibility = jnp.min(point_feasibility, axis=1)                                # (candidates,)

    # Quality: feasibility alone says "not bad", not "good" - in open track
    # almost every candidate scores ~1. Use the regular MPPI cost (tracking,
    # heading, speed, smoothness, ...) to rank the feasible candidates.
    # Normalize to [0, 1] so SCORE_TEMPERATURE does not depend on cost scale.
    candidate_cost = jnp.sum(
        cost_vectorized(candidate_trajectories, candidate_controls, ref, cfg, opponent_xy, wall_env),
        axis=1,
    )
    cost_normalized = (candidate_cost - jnp.min(candidate_cost)) / (
        jnp.max(candidate_cost) - jnp.min(candidate_cost) + 1e-6
    )
    quality = jnp.exp(-cost_normalized / cfg.SCORE_TEMPERATURE)

    search_trajectory_scores = feasibility * quality                                # (candidates,)

    # ======================================================================
    # STAGE 3 - ALLOCATE: split the refinement budget among the top winners
    # ======================================================================
    # Keep the TOP_TRAJECTORIES best candidates (several winners keep both
    # sides of an opponent alive). Each gets a share of TOTAL_ROLLOUTS
    # proportional to its score; flooring leaves a remainder, which goes to the
    # best winner so the shares always add up to exactly TOTAL_ROLLOUTS.
    # The +1e-6 avoids 0/0 if every winner scores 0 (all go to the best one).
    indices = jnp.argsort(-search_trajectory_scores)[:cfg.TOP_TRAJECTORIES]
    winning_sampled_controls = candidate_controls[indices]
    winning_scores = search_trajectory_scores[indices]
    rollout_allocations = jnp.floor(
        winning_scores / (jnp.sum(winning_scores) + 1e-6) * cfg.TOTAL_ROLLOUTS
    ).astype(jnp.int32)
    rollout_allocations = rollout_allocations.at[0].add(cfg.TOTAL_ROLLOUTS - jnp.sum(rollout_allocations))

    # ======================================================================
    # STAGE 4 - REFINE: regular MPPI around the winners
    # ======================================================================
    # Repeat each winner by its allocation, e.g. allocations [250, 150, 100]
    # gives 250 copies of winner 0, then 150 of winner 1, then 100 of winner 2.
    # total_repeat_length fixes the output size so jax.jit can compile it.
    centers = jnp.repeat(winning_sampled_controls, rollout_allocations, axis=0,
                         total_repeat_length=cfg.TOTAL_ROLLOUTS)
    # Small, per-step noise (ROLL_STD) around each center: local refinement.
    new_noise = jax.random.normal(key_refine, shape=(cfg.TOTAL_ROLLOUTS, cfg.H, cfg.NU)) * jnp.array(cfg.ROLL_STD)
    all_new_controls = jnp.clip(centers + new_noise, U_min, U_max)
    all_new_trajectories = rollout(x0,all_new_controls,cfg)

    # Per-step costs of the refined rollouts, then cost-to-go: the cost from
    # step t to the end of the horizon (reverse cumulative sum).
    S_array = cost_vectorized(all_new_trajectories,all_new_controls,ref,cfg,opponent_xy,wall_env)
    cost_to_go = jnp.flip(jnp.cumsum(jnp.flip(S_array, axis=1), axis=1),axis=1)
    
    # TODO 4. Weight: for each step t, normalize S[:, t] to [0, 1] over the
    #         samples, (S - min) / (max - min + 1e-6), then take its softmax
    #         over the samples, w[:, t] = softmax(-S[:, t] / cfg.LAMBDA)

    normalized = (cost_to_go-jnp.min(cost_to_go,axis=0))/ (jnp.max(cost_to_go,axis=0)-jnp.min(cost_to_go,axis=0)+1e-6)
    weights = jax.nn.softmax(-normalized / cfg.LAMBDA, axis=0)
    

    # TODO 5. Update: U_new[t] = sum over the samples k of w[k, t] * u_k[t]
    #         Bonus: also update the covariance
    # --------------------------------------------------------
    update = jnp.sum(weights[:, :, None] * all_new_controls, axis=0)

    return update, all_new_trajectories, cost_to_go[:, 0], all_new_controls

class MPPI(Node):
    """
    Implement Kinematic MPPI on the car
    This is just a template, you are free to implement your own node!
    """
    def __init__(self):
        super().__init__('mppi_node')
        # launch/levine_launch.py sets track:=levine, launch/spielberg_launch.py track:=spielberg
        self.declare_parameter('wall_map_yaml', '')
        self.declare_parameter('waypoint_path', '')


        # TODO: create ROS subscribers and publishers
        #       use MPPI as a tracker (similar to pure pursuit)
        self.pose_sub_ = self.create_subscription(Odometry, '/ego_racecar/odom', self.odom_callback, 1)
        self.drive_pub_ = self.create_publisher(AckermannDriveStamped, '/drive', 1)
        self.path_pub_ = self.create_publisher(Path, '/mppi/selected_path', 10)
        self.opponent_sub_ = self.create_subscription(Path,'/opponent/predicted_path',self.opponent_callback,qos_profile_sensor_data)
        self.wall_distance_pub_ = self.create_publisher(
            Float32MultiArray,
            '/mppi/wall_distances',
            10
        )

        self.wall_debug_pub_ = self.create_publisher(
            MarkerArray,
            '/mppi/wall_debug',
            10
        )
        # TODO: load the waypoints of `track` from the package's installed waypoints/ folder:
        #       os.path.join(get_package_share_directory('mppi'), 'waypoints', <your csv>)
        #       (ament_index_python.packages). A path like /home/you/... only exists on your laptop.

        self.declare_parameter('track', 'levine')
        track = self.get_parameter('track').value

        
        map_yaml = self.get_parameter('wall_map_yaml').value
        csv_path = self.get_parameter('waypoint_path').value

        if not map_yaml:
            map_yaml = os.path.join(
                get_package_share_directory('mppi_bringup'),
                'maps',
                track + '.yaml'
            )

        if not csv_path:
            csv_path = os.path.join(
                get_package_share_directory('mppi'),
                'waypoints',
                track + '.csv'
            )

        self.wall_env = WallEnv(map_yaml)

        self.wall_sdf_np = np.asarray(self.wall_env.wall_sdf)
        self.wall_origin_np = np.asarray(self.wall_env.wall_origin)
        self.wall_resolution = self.wall_env.wall_resolution

        if os.path.basename(csv_path) == 'lev_blocked.csv':

            self.waypoints = np.loadtxt(
                csv_path,
                delimiter=';',
                comments='#'
            )

            self.ref_x = self.waypoints[:, 1].copy()
            self.ref_y = self.waypoints[:, 2].copy()
            self.ref_yaw = self.waypoints[:, 3].copy()
            self.ref_v = self.waypoints[:, 5].copy()

        else:

            self.waypoints = np.loadtxt(
                csv_path,
                delimiter=',',
                skiprows=1
            )

            self.ref_x = self.waypoints[:, 0].copy()
            self.ref_y = self.waypoints[:, 1].copy()
            self.ref_yaw = self.waypoints[:, 2].copy()
            self.ref_v = self.waypoints[:, 3].copy()
       

        self.yaw = None
        self.car_x = None
        self.car_y = None

        self.take_snapshots = False
        self.config = MPPIConfig()
        self.U = jnp.zeros((self.config.H, self.config.NU))  # mean control sequence
        self.key = jax.random.PRNGKey(0)
        self.opponent_xy = jnp.full((self.config.H, 2),1000.0)
        self.opponent_path_time = None
        self.opponent_timeout = 2.0

        mppi_step(
            self.key,
            self.U,
            jnp.zeros(self.config.NX),
            jnp.zeros((self.config.H + 1, self.config.NX)),
            self.config,
            self.opponent_xy,
            self.wall_env
        )

        
    def opponent_callback(self, msg):
        if len(msg.poses) == 0:
            self.opponent_path_time = None
            return

        points = np.array([
            [pose.pose.position.x, pose.pose.position.y]
            for pose in msg.poses
        ], dtype=np.float32).reshape(-1, 2)

        if len(points) < 2:
            self.opponent_path_time = None
            return

        if not np.isfinite(points).all():
            self.opponent_path_time = None
            return

        predicted = points[1:]

        if len(predicted) >= self.config.H:
            predicted = predicted[:self.config.H]

        else:
            padding = np.repeat(
                predicted[-1:],
                self.config.H - len(predicted),
                axis=0
            )

            predicted = np.vstack((predicted, padding))

        self.opponent_xy = jnp.asarray(predicted)

        self.opponent_path_time = (
            self.get_clock().now().nanoseconds * 1e-9
        )  

    def publish_drive(self, speed, steering):
        msg = AckermannDriveStamped()
        msg.drive.speed = float(speed)
        msg.drive.steering_angle = float(steering)
        self.drive_pub_.publish(msg)

    def odom_callback(self, odom_msg):
        # TODO: extract the state x0 = [p_x, p_y, yaw, v] from the ROS msg

        self.car_x = odom_msg.pose.pose.position.x
        self.car_y = odom_msg.pose.pose.position.y
                
    

        quaternion = np.array([odom_msg.pose.pose.orientation.x, 
                                            odom_msg.pose.pose.orientation.y, 
                                            odom_msg.pose.pose.orientation.z, 
                                            odom_msg.pose.pose.orientation.w])
        self.yaw = np.arctan2(2 * (quaternion[3] * quaternion[2] + quaternion[0] * quaternion[1]),
                                    1 - 2 * (quaternion[1]**2 + quaternion[2]**2))
                
        vehicle_state = jnp.array([self.car_x, self.car_y, self.yaw, odom_msg.twist.twist.linear.x])

        if not np.isfinite(np.asarray(vehicle_state)).all():
            self.publish_drive(0.0, 0.0)
            return

        # TODO: Calculate the reference trajectory for the next H steps
                #       with the current vehicle state.
                #       ref_x, ref_y, ref_yaw, ref_v are columns of self.waypoints
        
                
        ref_path = np.asarray(
        self.calc_ref_trajectory(
            vehicle_state,
            self.ref_x,
            self.ref_y,
            self.ref_yaw,
            self.ref_v
        )).copy()

        assert ref_path.shape == (self.config.H + 1, self.config.NX)

        ref_path[:, 2] = np.unwrap(ref_path[:, 2])

        ref_path[:, 2] += 2 * np.pi * np.round(
            (float(vehicle_state[2]) - ref_path[0, 2]) / (2 * np.pi)
        )

        ref_path = jnp.asarray(ref_path)



        # TODO: warm start: the first input of self.U was applied at the last
        #       step, so shift self.U one step forward (drop the first input
        #       and repeat the last one)

        self.U = jnp.vstack((self.U[1:], self.U[-1]))

        # a new random key at every step, so MPPI draws new samples
        self.key, subkey = jax.random.split(self.key)
        now = self.get_clock().now().nanoseconds * 1e-9

        opponent_active = (
            self.opponent_path_time is not None
            and 0.0 <= now - self.opponent_path_time <= self.opponent_timeout
        )

        opponent_xy = (
            self.opponent_xy
            if opponent_active
            else jnp.full((self.config.H, 2), 1000.0)
        )
        # TODO: run MPPI, keep the new mean control sequence in self.U

        self.U, sampled_paths, sampled_costs, sampled_controls = mppi_step(
            subkey,
            self.U,
            vehicle_state,
            ref_path,
            self.config,
            opponent_xy,
            self.wall_env
        )

        selected_trajectory = simulate_jit(
            vehicle_state,
            self.U,
            self.config
        )

        now = time.monotonic()

    
        wall_distances = np.asarray(self.wall_env.sample_wall_distance(selected_trajectory[1:, :2]))

        msg = Float32MultiArray()
        msg.data = wall_distances.tolist()

        self.wall_distance_pub_.publish(msg)

        path_msg = Path()
        path_msg.header.stamp = self.get_clock().now().to_msg()
        path_msg.header.frame_id = "map"

        for state in np.asarray(selected_trajectory):
            pose = PoseStamped()
            pose.header = path_msg.header

            pose.pose.position.x = float(state[0])
            pose.pose.position.y = float(state[1])
            pose.pose.position.z = 0.0

            yaw = float(state[2])
            pose.pose.orientation.z = float(np.sin(yaw / 2))
            pose.pose.orientation.w = float(np.cos(yaw / 2))

            path_msg.poses.append(pose)

        self.path_pub_.publish(path_msg)

        selected_cost = cost(
                selected_trajectory,
                self.U,
                ref_path,
                self.config,
                opponent_xy,
                self.wall_env,
                debug=True)
      
    

        steer_output = self.U[0,1]
        
        speed_output = jnp.clip(
            vehicle_state[3] + self.U[0, 0] * self.config.DT,
            self.config.MIN_SPEED,
            self.config.MAX_SPEED
        )

        self.publish_drive(speed_output, steer_output)

    def calc_ref_trajectory(self, x0, cx, cy, cyaw, cv):
        """
        Calculate interpolated reference trajectory for H steps: [x, y, yaw, v]

        :param x0: current state [p_x, p_y, yaw, v]
        :param cx: Course X-Position
        :param cy: Course y-Position
        :param cyaw: Course Heading
        :param cv: speed profile
        :return: reference trajectory ref (H+1 x NX)
        """
        return calc_interpolated_ref_trajectory(
            x0[0], x0[1],
            cx, cy, cyaw, cv,
            self.config.DT,
            self.config.H
        )


def main(args=None):
    rclpy.init(args=args)
    print("MPPI Initialized")
    mppi_node = MPPI()
    try:
        rclpy.spin(mppi_node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass  # Ctrl-C: stop quietly
    finally:
        mppi_node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()