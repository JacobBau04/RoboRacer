#!/usr/bin/env python3
"""
DEMO COPY of mppi_node.py for a solo lap of Levine 2nd floor on the real car (generated; edit mppi_node.py
for the controller itself). Same two-stage sampler (search -> top-3 grouped plans -> refine -> strategy
swap), same cost; differences:
  - raceline CSV format detected from the file contents (semicolon raceline or comma x,y,yaw,v)
  - ROS parameters (defaults are for the real car):
      odom_topic     /pf/pose/odom
      wall_map_yaml  the particle filter's levine_2nd.yaml (MUST be the map the particle filter localizes on)
      waypoint_path  mppi_bringup/waypoints/levine_2nd_real.csv (= mpc/waypoints/levine_real_mincurv.csv, the line
                     the MPC drove on the car, in the semicolon format the opponent detector/predictor also read)
      pose_offset    0.27 m: the particle-filter pose is the LiDAR, this far ahead of the rear axle (sim: 0.0)
      delay_comp     0.26 s: the state is moved forward through the commands still acting before planning (sim: 0.0)
      min_start_speed 0.5 m/s: the motor stutters below ~0.5 m/s, so a launch is commanded at least this
      use_opponent   false
  - conservative first-lap params: MAX_SPEED 2.0, MIN_SPEED 0.0, TOTAL_ROLLOUTS 1000, REF_V_SCALE 0.5
  - car fits: MAX_STEER 0.38 (wheels reach ~0.34 rad), WALL_SAMPLING_RADIUS 0.25 (the real hallway is ~1.5 m
    wide; at 0.46 the feasibility kill rejected most rollouts that follow the raceline)
Run on the car (particle filter on levine_2nd, car placed on the raceline):
  python3 mppi_node_demo.py
Run in the sim:
  python3 mppi_node_demo.py --ros-args -p odom_topic:=/ego_racecar/odom -p pose_offset:=0.0 -p delay_comp:=0.0 \
      -p wall_map_yaml:=<sim map yaml> -p waypoint_path:=<sim raceline>
"""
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
import math
from collections import deque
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
    LAMBDA: float = 0.05  # temperature (WEIGHTING 'minmax' only)
    # Sample weighting (ported from RoboRacer_B_opp_modes race-ready defaults): see mppi_weights
    WEIGHTING: str = 'ess'         # 'ess' or 'minmax' (the old LAMBDA behaviour)
    WEIGHT_ESS: float = 50.0       # 'ess': target effective sample size (per refine group)
    WEIGHT_PER_STEP: bool = False  # False: one weight per sample from its total cost (standard MPPI)
    U_STD: tuple = (1.0, 0.12)  # std of the sampled inputs [a, delta]
    WB: float = 0.33  # Wheelbase [m]
    MIN_STEER: float = -0.38  # DEMO: real car: wheels reach ~0.34 rad (0.89 x command), servo clips left at 0.383
    MAX_STEER: float = 0.38   # DEMO: (was 0.4189, the sim's limit)
    MIN_ACCEL: float = -3.0  # minimum acceleration [m/ss]
    MAX_ACCEL: float = 3.0  # maximum acceleration [m/ss]
    MIN_SPEED: float = 0.0  # DEMO: no reversing on the first car run
    MAX_SPEED: float = 2.0  # DEMO: conservative first lap
    REF_V_SCALE: float = 0.5  # DEMO: keeps the raceline's slower corners; reference speed = min(raceline speed x this, MAX_SPEED)


    
    # Tracking
    TRACK_DEVIATION_PENALTY = 0.25  # unused since the Frenet split below

    # Frenet track cost (ported from RoboRacer_B_opp_modes, FRENET_PLAN steps 6 + 9).
    # The track error, split into a sideways part d and an along-track part lag, measured from
    # reference point t along its heading. With both weights equal it is exactly the old
    # TRACK_DEVIATION_PENALTY * distance^2.
    TRACK_D_PENALTY: float = 0.25
    TRACK_LAG_PENALTY: float = 0.25
    # Lower the d weight near an opponent so going around it is cheap. One weight per callback,
    # from the bumper gap along the raceline (linear ramps):
    #   opponent ahead:  full beyond D_FAR, down to W_D_NEAR at D_NEAR
    #   alongside, or ahead of it by less than MERGE_START: W_D_NEAR
    #   past it: back up to full between MERGE_START and MERGE_END
    D_RAMP: bool = True
    W_D_NEAR: float = 0.05
    D_FAR: float = 3.0          # [m]
    D_NEAR: float = 0.58        # [m] (1 car length)
    MERGE_START: float = 0.58   # [m]
    MERGE_END: float = 1.16     # [m] (2 car lengths)
    # Car geometry (ego position = rear axle, opponent position = its center)
    EGO_REAR_M: float = 0.12    # rear axle -> rear bumper
    EGO_FRONT_M: float = 0.46   # rear axle -> front bumper
    OPP_HALF_M: float = 0.29    # opponent center -> its bumpers

    # Follow cap (ported from RoboRacer_B_opp_modes, FRENET_PLAN A-T3 fix): while an opponent is
    # ahead and within the distance needed to slow to its speed + FOLLOW_MARGIN at FOLLOW_DECEL
    # (+ FOLLOW_BUFFER_M), the reference speed is capped at that speed.
    FOLLOW_CAP: bool = True
    FOLLOW_MARGIN: float = 1.0      # [m/s]
    FOLLOW_DECEL: float = 2.0       # [m/s^2]
    FOLLOW_BUFFER_M: float = 1.0    # [m]

    # Body points instead of one circle at the rear axle (ported from RoboRacer_B_opp_modes)
    FRONT_WALL: float = 0.30    # [m] > 0: also check a point this far ahead of the rear axle against walls
    OPP_BODY: bool = True       # opponent distance from 3 points on the ego body (rear axle, middle, front)
    OPP_BODY_R: float = 0.45    # contact radius for those points: ego half-width 0.16 + opponent half-length 0.29
                                # (threshold = OPP_BODY_R + OPPONENT_BUBBLE)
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
    OPPONENT_BUBBLE = 0.15  # with OPP_BODY: threshold OPP_BODY_R + this from 3 body points

    # DEMO: 0.25 (was 0.46). A search candidate is killed when it passes within ~this + 0.06 m of a wall
    # (sideways along the raceline normal). The Levine 2nd-floor hallway is ~1.5 m wide and the raceline
    # keeps ~0.5 m from the inner wall, so 0.46 killed most candidates that follow the raceline (sim
    # levine_blocked: 1.7 m wide, 2%) and the winners were full-lock swerves. 0.25 kills at ~0.31 m,
    # where the wall cost (CAR_RADIUS + WALL_BUBBLE) starts.
    WALL_SAMPLING_RADIUS: float = 0.25
    WALL_SIGMA: float = 0.05
    OPPONENT_SAMPLING_RADIUS: float = 0.46  # e.g. CAR_RADIUS + OPPONENT_BUBBLE
    OPPONENT_SIGMA: float = 0.1  # a bit softer than the walls: predictions are uncertain

    KILL_THRESHOLD: float = 0.5
    SEARCH_STD = (1.0, 0.35)
    FEW_SAMPLES = 20
    TOP_TRAJECTORIES = 3

    #Lane Change Parameters
    HALF_TIME: int = 0.5
    LANE_WIDTH: float = 0.4

    
    SEARCH_KNOTS: int = 4
    SCORE_TEMPERATURE: float = 0.3

    #Sampling Around Winners
    TOTAL_ROLLOUTS: int = 1000  # DEMO: lighter compute on the car (3000 in mppi_node.py)
    ROLL_STD = (1.0,0.12)

    #Strategy Swap Threshold
    STRATEGY_SWAP_THRESHOLD: float = 10.0  # cost units (gap between the top 2 groups ~1-200); 30 cost speed, 3 brought back weaving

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
         debug=False, return_components=False, w_d=None):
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
            out = clearance_violation ** 2
            if cfg.FRONT_WALL > 0.0:   # also the front of the car (ported from RoboRacer_B_opp_modes)
                fx = X[1:, 0] + cfg.FRONT_WALL * jnp.cos(X[1:, 2])
                fy = X[1:, 1] + cfg.FRONT_WALL * jnp.sin(X[1:, 2])
                fd = wall_env.sample_wall_distance(jnp.stack([fx, fy], axis=1))
                out = out + jnp.maximum(cfg.CAR_RADIUS + cfg.WALL_BUBBLE - fd, 0.0) ** 2
            return out

    def opponent_avoidance(X, opponent_xy, cfg):
        """
        Lazy Implementation. Does not use Gaussians - Needs Updates
        """

        ego_xy = X[1:, :2]
        if cfg.OPP_BODY:   # (ported from RoboRacer_B_opp_modes) the bumpers touch long before the rear axle gets close
            head = jnp.stack([jnp.cos(X[1:, 2]), jnp.sin(X[1:, 2])], axis=1)
            pts = [ego_xy + head * off for off in (0.0, 0.21, 0.42)]   # rear axle, middle, front
            dmin = jnp.min(jnp.stack([jnp.linalg.norm(q - opponent_xy, axis=1) for q in pts]), axis=0)
            return jnp.maximum(cfg.OPP_BODY_R + cfg.OPPONENT_BUBBLE - dmin, 0.0) ** 2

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

    def track_frenet_errors(X, ref):
        """d (+ = left) and lag (+ = ahead) of each step, from reference point t along its heading"""
        e = X[1:, :2] - ref[1:, :2]
        c, s = jnp.cos(ref[1:, 2]), jnp.sin(ref[1:, 2])
        lag = e[:, 0] * c + e[:, 1] * s
        d = -e[:, 0] * s + e[:, 1] * c
        return d, lag

    # w_d: the d weight for this callback (lowered near an opponent), same for every sample
    if w_d is None:
        w_d = cfg.TRACK_D_PENALTY
    track_d, track_lag = track_frenet_errors(X, ref)
    track_cost = track_d ** 2 * w_d + track_lag ** 2 * cfg.TRACK_LAG_PENALTY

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


def mppi_weights(cost_to_go, cfg):
    """
    MPPI sample weights from the cost-to-go, shape (K, H) -> (K, H), summing to 1 over the K samples
    (ported from RoboRacer_B_opp_modes, HOUSTON NIGHT weighting).
    WEIGHT_PER_STEP False: one weight per sample from its total cost (standard MPPI); True: per step.
    'ess':    temperature chosen each call (bisection on log lambda) so the effective sample size
              1 / sum(w^2) ~ WEIGHT_ESS, whatever the cost scale or a few very expensive samples
    'minmax': (S - min) / (max - min), softmax with LAMBDA (the old behaviour)
    """
    H = cost_to_go.shape[1]
    if not cfg.WEIGHT_PER_STEP:
        cost_to_go = jnp.broadcast_to(cost_to_go[:, :1], cost_to_go.shape)
    cmin = jnp.min(cost_to_go, axis=0)
    if cfg.WEIGHTING == 'ess':
        dz = cost_to_go - cmin
        def ess_of(loglam):
            w = jax.nn.softmax(-dz / jnp.exp(loglam)[None, :], axis=0)
            return 1.0 / jnp.sum(w ** 2, axis=0)
        def body(_, lh):
            lo, hi = lh
            mid = 0.5 * (lo + hi)
            e = ess_of(mid)
            return (jnp.where(e < cfg.WEIGHT_ESS, mid, lo), jnp.where(e < cfg.WEIGHT_ESS, hi, mid))
        lo, hi = jax.lax.fori_loop(0, 24, body, (jnp.full(H, -8.0), jnp.full(H, 8.0)))
        return jax.nn.softmax(-dz / jnp.exp(0.5 * (lo + hi))[None, :], axis=0)
    normalized = (cost_to_go - cmin) / (jnp.max(cost_to_go, axis=0) - cmin + 1e-6)
    return jax.nn.softmax(-normalized / cfg.LAMBDA, axis=0)


@partial(jax.jit, static_argnames=("cfg", "wall_env"))
def mppi_step(key, U, x0, ref, cfg, opponent_xy, wall_env,last_winning_trajectory, w_d):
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
   
    key_search, key_refine = jax.random.split(key)

    U_min = jnp.array([cfg.MIN_ACCEL,-cfg.MAX_STEER])
    U_max = jnp.array([cfg.MAX_ACCEL,cfg.MAX_STEER])


    # w_d (Frenet d weight for this callback) is the same for every sample
    cost_vectorized = jax.vmap(partial(cost, w_d=w_d), in_axes=(0, 0, None, None, None, None))



    #Create 50 matrices each 4 by 2. With accelleration and steering gaussian noise, multiplied by search_std.
    knot_noise = jax.random.normal(
        key_search, shape=(cfg.FEW_SAMPLES, cfg.SEARCH_KNOTS, cfg.NU)
    ) * jnp.array(cfg.SEARCH_STD)

    #Create a linspace array from 0 to search_knots-1
    knot_position = jnp.linspace(0.0, cfg.SEARCH_KNOTS - 1, cfg.H)

    #Find the closest integer floor divided at each knot
    left_knot = jnp.clip(jnp.floor(knot_position).astype(jnp.int32), 0, cfg.SEARCH_KNOTS - 2)
    #subtract left knot from knot position
    blend = (knot_position - left_knot)[None, :, None]
    #Generate interpolated noise
    search_noise = knot_noise[:, left_knot] * (1.0 - blend) + knot_noise[:, left_knot + 1] * blend

    #Add the noise to u to generate our controls
    search_controls = jnp.clip(U[None, :, :] + search_noise, U_min, U_max)

    #Generate Right and Left Lane Trajectories

    #Current Speed
    speed = jnp.maximum(x0[3],0.5)
    #Time spent steering each way
    half_time = cfg.HALF_TIME
    #Timesteps spent steering each way
    steps = int(half_time / cfg.DT)
    #Targeted Lateral Displacement
    lane_width = cfg.LANE_WIDTH
    #Steer neccessary to move lane_width sideways
    steer = cfg.WB * lane_width / (speed**2 * half_time**2)

    #Create Arrays
    pattern = jnp.zeros(cfg.H)
    pattern = pattern.at[:steps].set(steer)
    pattern = pattern.at[steps:2*steps].set(-steer)

    #Left Lane Trajectory
    left_lane = jnp.clip(U.at[:,1].add(pattern),U_min,U_max)[None]
    #Right Lane Trajectory
    right_lane = jnp.clip(U.at[:,1].add(-pattern),U_min,U_max)[None]
    #Braking Trajectory
    brake_trajectory = jnp.clip(U[None,:,:] + jnp.array([-2.0,0.0]),U_min,U_max)
    #Create our candidate search controls
    candidate_controls = jnp.concatenate((U[None, :, :], search_controls, left_lane,right_lane,brake_trajectory), axis=0) 
    #Roll those out into trajectories 
    candidate_trajectories = rollout(x0, candidate_controls, cfg)                   


    #Cut trajectories to just x and y
    candidate_xy = candidate_trajectories[:, 1:, :2]
    #Run the trajectories through our gaussian, this scores every trajectory based on how close they come to a wall and opponent
    point_feasibility = drive_gaussian(candidate_xy, opponent_xy, wall_env, ref, cfg)
    #Take the minimum of each trajectory to find how close it passes to a wall or opponent
    feasability = jnp.min(point_feasibility, axis=1) 
    #Pick top K Trajectories to search around
    candidate_cost = jnp.sum(
        cost_vectorized(candidate_trajectories, candidate_controls, ref, cfg, opponent_xy, wall_env),
        axis=1,
    )
    candidate_cost = jnp.where(feasability < cfg.KILL_THRESHOLD,1e9, candidate_cost)
    #Find Indices
    candidate_winner_indices = jnp.argsort(candidate_cost)[:cfg.TOP_TRAJECTORIES]
    #Pick Top 3 Control Sequences
    candidate_winner_controls= candidate_controls[candidate_winner_indices]

    #Allocation of Rollouts for the top 3
    N = cfg.TOTAL_ROLLOUTS // cfg.TOP_TRAJECTORIES

    #Generate Noise for Each of the Winners
    candidate_winner_noise = jax.random.normal(key_refine, shape=(cfg.TOP_TRAJECTORIES, N, cfg.H, cfg.NU)) * jnp.array(cfg.ROLL_STD)
    #Create random variations on the three winners
    all_new_controls = jnp.clip(candidate_winner_controls[:,None] + candidate_winner_noise, U_min, U_max)
    
    #Create my trajectories for each of the three groups of controls    
    all_new_trajectories = jax.vmap(lambda group: rollout(x0,group,cfg))(all_new_controls)


    # Per-step costs of the refined rollouts, then cost-to-go: the cost from
    # step t to the end of the horizon (reverse cumulative sum).
    S_array = jax.vmap(lambda trajs, ctrls: cost_vectorized(trajs, ctrls, ref, cfg, opponent_xy, wall_env))(all_new_trajectories, all_new_controls)
    # (3, N, H): the outer vmap peels the groups, cost_vectorized peels the copies
    cost_to_go = jnp.flip(jnp.cumsum(jnp.flip(S_array, axis=2), axis=2), axis=2)   # (3, N, H)
    

    # weights within each group (samples on axis 0 of each group's (N, H) cost-to-go)
    weights = jax.vmap(lambda ctg: mppi_weights(ctg, cfg))(cost_to_go)   # (3, N, H)

    # TODO 5. Update: U_new[t] = sum over the samples k of w[k, t] * u_k[t]
    #         Bonus: also update the covariance
    # --------------------------------------------------------
    group_updates = jnp.sum(weights[..., None] * all_new_controls, axis=1)   # (3, H, NU)
    winner_final_trajectories = rollout(x0, group_updates, cfg) 
    cost_of_winner_trajectories = jnp.sum(cost_vectorized(winner_final_trajectories, group_updates, ref, cfg, opponent_xy, wall_env),axis=1)
    order = jnp.argsort(cost_of_winner_trajectories)
    winner_idx = order[0]
    runner_up_idx = order[1]

    winner_update = group_updates[winner_idx]
    winner_trajectory = winner_final_trajectories[winner_idx]

    runner_up_update = group_updates[runner_up_idx]
    runner_up_trajectory  = winner_final_trajectories[runner_up_idx]


    costs_sorted = cost_of_winner_trajectories[order]
    cost_delta = costs_sorted[1] - costs_sorted[0]
    # x,y only (yaw wraps, v has other units); the node shifts the last plan
    # together with U, so step k of both lines up
    prev_xy = last_winning_trajectory[:, :2]
    winner_distance_from_last_winner = jnp.linalg.norm(winner_trajectory[:, :2] - prev_xy)
    runner_up_distance_from_last_winner = jnp.linalg.norm(runner_up_trajectory[:, :2] - prev_xy)
    # traced values: no Python if inside jit, select with jnp.where
    swap = (cost_delta < cfg.STRATEGY_SWAP_THRESHOLD) & (
        runner_up_distance_from_last_winner <= winner_distance_from_last_winner)
    winner_update = jnp.where(swap, runner_up_update, winner_update)
    winner_trajectory = jnp.where(swap, runner_up_trajectory, winner_trajectory)

    return winner_update, winner_trajectory

def demo_file(*parts):
    """DEMO: a file of mppi_bringup, from the installed package or else next to this source tree."""
    try:
        p = os.path.join(get_package_share_directory('mppi_bringup'), *parts)
        if os.path.exists(p):
            return p
    except Exception:
        pass
    here = os.path.dirname(os.path.realpath(__file__))
    return os.path.join(here, '..', '..', 'mppi_bringup', *parts)


def first_existing(*paths):
    """DEMO: the first of these paths that exists (else the first one, so the error names it)."""
    for p in paths:
        if p and os.path.exists(p):
            return p
    return paths[0]


def levine_2nd_map():
    """DEMO: the particle filter's own levine_2nd map, so the wall field is in the frame the car localizes in."""
    try:
        installed = os.path.join(get_package_share_directory('particle_filter'), 'maps', 'levine_2nd.yaml')
    except Exception:
        installed = None
    return first_existing(installed, os.path.expanduser(
        '~/f1tenth_ws/src/RoboRacer_B_est/particle_filter/maps/levine_2nd.yaml'))


def levine_2nd_raceline():
    """DEMO: mppi_bringup/waypoints/levine_2nd_real.csv, the MPC's real-Levine raceline (levine_2nd frame) in the
    semicolon format, so this node, the opponent detector and the predictor all read the same file."""
    here = os.path.dirname(os.path.realpath(__file__))
    return first_existing(os.path.join(here, '..', '..', 'mppi_bringup', 'waypoints', 'levine_2nd_real.csv'),
                          os.path.expanduser('~/project_ws/src/RoboRacer_project/mppi_bringup/waypoints/levine_2nd_real.csv'))


def is_semicolon_raceline(path):
    """DEMO: True for the raceline format 's_m; x_m; y_m; psi_rad; kappa; vx_mps; ...' (';' separated)."""
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#'):
                return ';' in line
    return False


class MPPI(Node):
    """
    Implement Kinematic MPPI on the car
    This is just a template, you are free to implement your own node!
    """
    def __init__(self):
        super().__init__('mppi_demo')
        # launch/levine_launch.py sets track:=levine, launch/spielberg_launch.py track:=spielberg
        self.declare_parameter('wall_map_yaml', '')
        self.declare_parameter('waypoint_path', '')
        self.declare_parameter('odom_topic', '/pf/pose/odom')       # DEMO: the particle filter (sim: /ego_racecar/odom)
        self.declare_parameter('use_opponent', False)               # DEMO: solo lap, ignore opponent input
        # DEMO: the particle-filter pose is the LiDAR, 0.27 m ahead of the rear axle (base_link -> laser);
        # the bicycle model is for the rear axle. Treated as the rear axle, MPC cut inside every corner. Sim: 0.0
        self.declare_parameter('pose_offset', 0.27)
        # DEMO: command -> pose delay on the car is ~0.20 s (0.06 s of it localization), plus the solve.
        # Without compensation MPC weaved at 0.6 Hz; 0.26 s fixed it (TUNING_LOG R2). Sim: 0.0
        self.declare_parameter('delay_comp', 0.26)
        # DEMO: below ~0.5 m/s the sensorless motor stutters; when the plan accelerates, ask for at least this
        self.declare_parameter('min_start_speed', 0.5)
        self.pose_offset = float(self.get_parameter('pose_offset').value)
        self.delay_comp = float(self.get_parameter('delay_comp').value)
        self.min_start_speed = float(self.get_parameter('min_start_speed').value)
        self.cmd_hist = deque()   # (time.monotonic(), speed, steer) of each sent /drive, for delay_comp


        # TODO: create ROS subscribers and publishers
        #       use MPPI as a tracker (similar to pure pursuit)
        self.pose_sub_ = self.create_subscription(Odometry, self.get_parameter('odom_topic').value, self.odom_callback, 1)
        self.drive_pub_ = self.create_publisher(AckermannDriveStamped, '/drive', 1)
        self.path_pub_ = self.create_publisher(Path, '/mppi/selected_path', 10)
        if self.get_parameter('use_opponent').value:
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
            map_yaml = levine_2nd_map()

        if not csv_path:
            csv_path = levine_2nd_raceline()
        self.get_logger().info(f'DEMO map: {map_yaml}  raceline: {csv_path}')
        self.get_logger().info(f'DEMO odom: {self.get_parameter("odom_topic").value}  pose_offset: {self.pose_offset:.2f} m  '
                               f'delay_comp: {self.delay_comp:.2f} s  min_start_speed: {self.min_start_speed:.2f} m/s')

        self.wall_env = WallEnv(map_yaml)

        self.wall_sdf_np = np.asarray(self.wall_env.wall_sdf)
        self.wall_origin_np = np.asarray(self.wall_env.wall_origin)
        self.wall_resolution = self.wall_env.wall_resolution

        if is_semicolon_raceline(csv_path):   # DEMO: by contents, not by file name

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

        # arc length along the raceline (closed), for bumper gaps to the opponent (d-weight ramp)
        seg = np.hypot(np.diff(self.ref_x, append=self.ref_x[0]), np.diff(self.ref_y, append=self.ref_y[0]))
        self.ref_s = np.concatenate(([0.0], np.cumsum(seg[:-1])))
        self.ref_len = float(np.sum(seg))
       

        self.yaw = None
        self.car_x = None
        self.car_y = None

        self.take_snapshots = False
        self.config = MPPIConfig()
        self.U = jnp.zeros((self.config.H, self.config.NU))  # mean control sequence
        self.last_winning_trajectory = jnp.zeros((self.config.H + 1, self.config.NX))
        self.last_shift_time = time.monotonic()
        self.key = jax.random.PRNGKey(0)
        # DEMO: explicit float32. jnp.full(..., 1000.0) alone is a "weakly typed" array, the detector's
        # prediction is not, and jax.jit recompiles mppi_step (~5 s on the Jetson, car driving blind on its
        # last command) the first time an opponent/obstacle appears.
        self.opponent_xy = jnp.full((self.config.H, 2), 1000.0, dtype=jnp.float32)
        self.opponent_path_time = None
        # DEMO: parameter, 0.5 s (was a fixed 2.0). The predictor republishes at 20 Hz while it tracks
        # something; holding a path for 2 s after it stops made every false detection a 2 s dodge.
        self.declare_parameter('opponent_timeout', 0.5)
        self.opponent_timeout = float(self.get_parameter('opponent_timeout').value)

        mppi_step(
            self.key,
            self.U,
            jnp.zeros(self.config.NX),
            jnp.zeros((self.config.H + 1, self.config.NX)),
            self.config,
            self.opponent_xy,
            self.wall_env,
            self.last_winning_trajectory,
            jnp.asarray(self.config.TRACK_D_PENALTY, dtype=jnp.float32)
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

        self.opponent_xy = jnp.asarray(predicted, dtype=jnp.float32)

        self.opponent_path_time = (
            self.get_clock().now().nanoseconds * 1e-9
        )  

    def raceline_s(self, xy):
        """Arc length of the raceline point nearest to xy."""
        i = int(np.argmin((self.ref_x - xy[0]) ** 2 + (self.ref_y - xy[1]) ** 2))
        return float(self.ref_s[i])

    def follow_cap(self, ego_xy, v_ego):
        """Follow cap (ported from RoboRacer_B_opp_modes, FRENET_PLAN A-T3 fix): while the opponent is
        ahead (bumper gap >= 0) and within the distance needed to slow to its speed + FOLLOW_MARGIN at
        FOLLOW_DECEL (+ FOLLOW_BUFFER_M), cap the reference speed at that speed. Following then costs
        little, and passing at up to FOLLOW_MARGIN faster than the opponent is still free.
        Returns MAX_SPEED when no opponent is close ahead."""
        cfg = self.config
        cap = float(cfg.MAX_SPEED)
        if not cfg.FOLLOW_CAP or self.opponent_path_time is None:
            return cap
        now = self.get_clock().now().nanoseconds * 1e-9
        if not 0.0 <= now - self.opponent_path_time <= self.opponent_timeout:
            return cap
        o = np.asarray(self.opponent_xy)
        if np.abs(o).max() >= 900.0:              # parked placeholder = no opponent
            return cap
        ds = (self.raceline_s(o[0]) - self.raceline_s(ego_xy) + self.ref_len / 2) % self.ref_len - self.ref_len / 2
        gap = ds - cfg.EGO_FRONT_M - cfg.OPP_HALF_M   # our front -> its rear
        if gap < 0.0:                             # alongside or behind us: no cap
            return cap
        n = min(5, len(o) - 1)                    # its speed from the first predicted steps
        v_opp = float(np.sum(np.linalg.norm(np.diff(o[:n + 1], axis=0), axis=1)) / (n * cfg.DT))
        v_c = v_opp + cfg.FOLLOW_MARGIN
        need = max(0.0, v_ego ** 2 - v_c ** 2) / (2.0 * cfg.FOLLOW_DECEL) + cfg.FOLLOW_BUFFER_M
        if gap <= need:
            cap = min(cap, v_c)
        return cap

    def d_weight(self, ego_xy, opponent_xy, opponent_active):
        """Frenet d weight for this callback (ported from RoboRacer_B_opp_modes): full
        TRACK_D_PENALTY far from the opponent, W_D_NEAR when close behind, alongside or just past
        it, with linear ramps in between (bumper gap along the raceline)."""
        cfg = self.config
        full = float(cfg.TRACK_D_PENALTY)
        if not cfg.D_RAMP or not opponent_active:
            return full
        o = np.asarray(opponent_xy)
        if np.abs(o).max() >= 900.0:              # parked placeholder = no opponent
            return full
        # the opponent now: one step before the first predicted point is close enough at 0.1 s
        ds = (self.raceline_s(o[0]) - self.raceline_s(ego_xy) + self.ref_len / 2) % self.ref_len - self.ref_len / 2
        if ds >= 0.0:                              # its center is ahead of our rear axle
            gap = ds - cfg.EGO_FRONT_M - cfg.OPP_HALF_M          # our front -> its rear
            f = np.clip((gap - cfg.D_NEAR) / (cfg.D_FAR - cfg.D_NEAR), 0.0, 1.0)
        else:                                      # it is behind our rear axle
            gap = -ds - cfg.EGO_REAR_M - cfg.OPP_HALF_M          # its front -> our rear
            f = np.clip((gap - cfg.MERGE_START) / (cfg.MERGE_END - cfg.MERGE_START), 0.0, 1.0)
        return cfg.W_D_NEAR + (full - cfg.W_D_NEAR) * float(f)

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
        v_meas = float(odom_msg.twist.twist.linear.x)

        # DEMO: pose point (LiDAR on the car) -> rear axle, then forward through the delay
        self.car_x -= self.pose_offset * math.cos(self.yaw)
        self.car_y -= self.pose_offset * math.sin(self.yaw)
        px, py, pyaw = self.predict_delay(self.car_x, self.car_y, float(self.yaw), v_meas, time.monotonic())

        vehicle_state = jnp.array([px, py, pyaw, v_meas])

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

        # follow cap: limit the reference speed while closing on an opponent close ahead
        ref_path[:, 3] = np.minimum(
            ref_path[:, 3], self.follow_cap(np.asarray(vehicle_state[:2]), float(vehicle_state[3])))

        ref_path = jnp.asarray(ref_path)



        # TODO: warm start: the first input of self.U was applied at the last
        #       step, so shift self.U one step forward (drop the first input
        #       and repeat the last one)

        # shift only once a full DT has passed: odom can arrive much faster
        # than DT, and shifting every message would skip ahead in the plan.
        # The last winning trajectory shifts with U so the strategy-swap
        # comparison in mppi_step lines up in time.
        t_now = time.monotonic()
        if t_now - self.last_shift_time >= self.config.DT:
            self.U = jnp.vstack((self.U[1:], self.U[-1]))
            self.last_winning_trajectory = jnp.vstack(
                (self.last_winning_trajectory[1:], self.last_winning_trajectory[-1]))
            self.last_shift_time = t_now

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
            else jnp.full((self.config.H, 2), 1000.0, dtype=jnp.float32)
        )
        # TODO: run MPPI, keep the new mean control sequence in self.U

        # Frenet d weight for this callback (float32 array: no recompile)
        w_d = jnp.asarray(
            self.d_weight(np.asarray(vehicle_state[:2]), opponent_xy, opponent_active),
            dtype=jnp.float32)

        self.U, winner_trajectory = mppi_step(
            subkey,
            self.U,
            vehicle_state,
            ref_path,
            self.config,
            opponent_xy,
            self.wall_env,
            self.last_winning_trajectory,
            w_d
        )

        self.last_winning_trajectory = winner_trajectory

        # mppi_step already rolled out self.U from vehicle_state
        selected_trajectory = winner_trajectory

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

        # DEMO: the debug cost(...) call that was here is removed: its result was never used and,
        # run eagerly, it took ~24 ms of the ~85 ms callback on the Jetson's CPU

        u0 = np.asarray(self.U[0])
        steer_output = float(u0[1])

        speed_output = float(np.clip(
            v_meas + float(u0[0]) * self.config.DT,
            self.config.MIN_SPEED,
            self.config.MAX_SPEED
        ))
        # DEMO: launch through the motor's low-speed stutter band
        if u0[0] > 0.0 and speed_output < self.min_start_speed:
            speed_output = min(self.min_start_speed, self.config.MAX_SPEED)

        self.publish_drive(speed_output, steer_output)
        self.cmd_hist.append((time.monotonic(), speed_output, steer_output))

    def predict_delay(self, x, y, yaw, v, now):
        """DEMO (same as mpc_node.py): move the measured state forward by delay_comp seconds
        (kinematic bicycle, speed held). The pose shows the car delay_comp ago as far as the new
        command is concerned; in between the car is steered by the commands sent during the last
        delay_comp seconds, so replaying those in order gives the state when the new command acts."""
        tau = self.delay_comp
        hist = self.cmd_hist
        # keep the newest command sent at or before now - tau (active at the start), drop older
        while len(hist) > 1 and hist[1][0] <= now - tau:
            hist.popleft()
        if tau <= 0 or not hist:
            return x, y, yaw
        n = max(1, int(round(tau / 0.01)))           # 10 ms Euler steps
        dt = tau / n
        i = 0
        for k in range(n):
            ts = now - tau + k * dt
            while i + 1 < len(hist) and hist[i + 1][0] <= ts:
                i += 1
            steer = hist[i][2] if hist[i][0] <= ts else 0.0   # nothing sent yet: straight
            x += v * math.cos(yaw) * dt
            y += v * math.sin(yaw) * dt
            yaw += v * math.tan(steer) / self.config.WB * dt
        return x, y, yaw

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
        # the reference moves along the raceline at the raceline's speed: cap it at MAX_SPEED, or
        # (raceline up to 7.6 m/s vs MAX_SPEED 2.5) it runs 10+ m ahead of what the car can reach in
        # the horizon, and the heading/lag/velocity costs pull toward the next corner
        # REF_V_SCALE < 1 keeps the raceline's speed profile (slower corners) instead of a flat MAX_SPEED
        cv = np.minimum(cv * self.config.REF_V_SCALE, self.config.MAX_SPEED)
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