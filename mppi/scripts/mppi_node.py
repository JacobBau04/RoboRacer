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
from mppi_utils import calc_interpolated_ref_trajectory, calc_reachable_ref_trajectory
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from nav_msgs.msg import Path
import os
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped
from infer_env import InferEnv, load_wall_distance_field
from rclpy.qos import qos_profile_sensor_data, QoSProfile, DurabilityPolicy
from std_msgs.msg import Float32MultiArray, String
import json
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point
import time
import math
from collections import deque
from rcl_interfaces.msg import ParameterDescriptor
import threading
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

'''

TODO s:
- change raceline progress penality to frenet frame & use current speed (w/ max accel) as starting point for reference trajectory so ref trajectory is possible), track_deviation_penalty
- reduce steering noise (fewer trajectories pinned at extremes)
-? problem: not making passes. solultion?: increase time horizon > 2s so the end of a pass can be rewarded (or maybe find a different way to reward it)
-? more efficient MPPI sampling: place a constaint on "car cant go outside of walls"
-? run MPC on final MPPI trajectory (with convex "stay inside circle" constraint from this paper: MPPI-IPDDP: A Hybrid Method of Collision-Free Smooth Trajectory Generation for Autonomous Robots)


Every ego_racecar/odom message:
1. Recieve ego state: x, y, yaw, v
    - & opponent(s) trajectory: (s, d, v_s, yaw)
2, Use raceline as reference (21 points)
    - walk forward is using raceline speed (not ego estimated v_s)
3. Opponent handling:
    - if valid estimate of opponent state, use
    - else park opponent(s) at (1000, 1000)
4. mppi_step
    - sample n input sequences (with noise, warm started / centered on last step's solution)
    - roll forward all trajectories
    - compute the cost at each of the 20 steps;
    - compute the cost-to-go;
    - per step, scale the costs to 0-1 and softmax with λ = 0.05;
    - take the weighted average as the new plan.

    - REFERENCE (REF_MODE 'reachable' -> calc_reachable_ref_trajectory in mppi_utils.py), 21 points:
        - point 0 = raceline point nearest the car, at the car's measured speed v (x0[3], not v_s)
        - each step: speed moves toward min(raceline speed, MAX_SPEED), changing by at most
          MAX_ACCEL x DT = +0.32 m/s or MIN_ACCEL x DT = -0.3 m/s
        - each point moves along the raceline by speed x DT (0.1 s); its yaw = raceline yaw there
        - track, heading and velocity costs compare plan step t to reference point t

    - COSTS
        - straight-line (x,y) dist to ref point
        - v error
        - opponent bubble cost: sum of bubble cost from all 3 opponents (once within a threshold circle, cost = max(0, 0.46 − dist)² × 450
            - dist is center to center
        - Heading error: (raceline yaw - ego yaw)², angle-wrapped, x 0.2.
        - Smoothness: (Δsteer)² x 0.1 and (Δaccel)² x 0.1 between consecutive steps.
        - wall bubble: max(0, 0.36 - wall distance)² x 600
        - Progress term? (CURRENTLY ZERO)
5. publish /drive
    - steering angle & commanded speed



a. understand the changes made
b1. update comments for HL summary of each file
b2. check my comment for correctness
c. test, understand, & improve: solo car
d. test, understand, & improve: 1 opponent car



a. understand change
b. look at data from change
c. test change in sim
d. make change?


'''




# TODO: convert to frenet frame maybe?

class WallEnv(InferEnv):
    def __init__(self, map_yaml):
        sdf, origin, resolution = load_wall_distance_field(map_yaml)

        self.wall_sdf = jnp.asarray(sdf, dtype=jnp.float32)
        self.wall_origin = jnp.asarray(origin, dtype=jnp.float32)
        self.wall_resolution = float(resolution)

@dataclass(frozen=True)
class MPPIConfig:
    # frozen so jax.jit can take it as a static argument: use tuples, not arrays
    NX: int = 4  # length of state vector: x = [p_x, p_y, yaw, v]
    NU: int = 2  # length of input vector: u = [a, delta]
    T: int = 1024 # number of sampled control sequences
    H: int = 20  # horizon length
    DT: float = 0.1  # time step [s]
    INTEGRATOR: str = "rk4"  # "euler" or "rk4" (bonus)

    # ---------------------------------------------------
    # TODO: you may need to tune the following parameters
    # =====================================================================================
    # HAIRPIN FIX 1 (2026-12-01): LAMBDA is now in RAW cost units (was 0.05 on costs
    # min-max scaled to 0..1). See the big comment in mppi_step (TODO 4) for why.
    # Old: LAMBDA = 0.05 on (S - min) / (max - min).
    # Closed-loop test on race3 (tools/closed_loop_test.py, car delays + measured tire slip,
    # race3_raceline_ay1p5.csv): LAMBDA 1 drove 2.4 laps clean; 3 stalled in the hairpin
    # (too close to the old averaging); the old weights left the track at s = 45 m.
    # =====================================================================================
    LAMBDA: float = 1.0  # temperature [cost units]
    U_STD: tuple = (1.0, 0.25)  # std of the sampled inputs [a, delta] (car: steer was 0.5, wider than the
    # +-0.38 limit, so ~45% of samples sat at full lock; on the narrow levine_2nd hallways it lost the line
    # after 9 m in a closed-loop sim, with 0.15 it tracked 10.8 cm mean, 2026-11-24)
    WB: float = 0.324  # Wheelbase [m]
    MIN_STEER: float = -0.35  # minimum steering angle [rad] (car: was -0.4189; the MPC raced with 0.38)
    MAX_STEER: float = 0.35  # maximum steering angle [rad] (car: was 0.4189)
    MIN_ACCEL: float = -3.0  # minimum acceleration [m/ss]
    MAX_ACCEL: float = 3.2  # maximum acceleration [m/ss] (FRENET_PLAN A-T3: = the raceline's a_x 3.2, measured on the car; was 3.0)
    MIN_SPEED: float = 0.0  # minimum speed [m/s]
    MAX_SPEED: float = 3.0  # maximum speed [m/s] (FRENET_PLAN A-T3: = the raceline's v_max 8.0, so its speed profile is used; was 2.5 = car first run)
    # Reference speed along the raceline. 'reachable': starts at the car's measured speed, changes by at
    # most MAX_ACCEL / MIN_ACCEL, capped at MAX_SPEED (calc_reachable_ref_trajectory). 'time': the
    # waypoints' own speed (the original; 4.1-7.6 m/s on lev_blocked, so following a car looked expensive
    # and MPPI squeezed past into the wall). Car: needs a real measured speed, see SIM_TO_REAL_NOTES.md.
    REF_MODE: str = 'reachable'


    
    # Tracking
    TRACK_DEVIATION_PENALTY = 0.25  # unused since FRENET_PLAN step 6: split into the two below
    # FRENET_PLAN step 6: the track cost, split into a sideways part d and an along-track part lag,
    # both measured from reference point t along its heading psi_t (cheap: two dot products):
    #   lag = e . (cos psi_t, sin psi_t),  d = e . (-sin psi_t, cos psi_t),  e = plan xy - ref xy
    # This is a rotation of the same error vector, so with both weights 0.25 the cost is exactly the
    # old 0.25 * distance^2, in corners too. TRACK_D_PENALTY is the full d weight; mppi_step gets the
    # d weight as an argument (w_d, float32) so it can change every callback without recompiling.
    TRACK_D_PENALTY = 0.5   # FRENET_PLAN step 11 (B-T4): full d weight 0.25 -> 0.5 (pull onto the line; ramp still lowers it to W_D_NEAR near an opponent)
    # FRENET_PLAN step 8 follow-up: True = exact split (project each plan point onto the reference
    # polyline); False = cheap split (from reference point t along its heading). The cheap one was
    # off by 0.16 m on average at speed (the plan lags far behind its reference point in corners).
    FRENET_EXACT = True
    TRACK_LAG_PENALTY = 0.25  # FRENET_PLAN step 10 (B-T3) tried 0.5: solo lap -0.28 s (17.66 -> 17.38), but opponent wall time 18 -> 31 s/run (p = 0.52); kept 0.25
    HEADING_PENALTY = 0.2
    VELOCITY_PENALTY = 1

    # Collision avoidance
    WALL_AVOIDANCE_PENALTY = 600.0

    OPPONENT_AVOIDANCE_PENALTY = 450.0

    # Control smoothness
    ACCELLERATION_PENALTY = 0.1
    STEERING_ANGLE_PENALTY = 0.1

    # Progress
    PROGRESS_PENALTY = 0

    # Clearance
    CAR_RADIUS = 0.16
    WALL_BUBBLE = 0.2
    SOFT_WALL_BUBBLE = 0.6
    SOFT_WALL_AVOIDANCE_PENALTY = 0.05
    OPPONENT_BUBBLE = 0.3

    # Car geometry along the raceline (positions are the ego's rear axle = its pose, and the
    # opponent's center = its prediction). Sim F1TENTH: length 0.58 m, wheelbase 0.33 m.
    EGO_REAR_M = 0.12           # rear axle -> rear bumper
    EGO_FRONT_M = 0.46          # rear axle -> front bumper
    OPP_HALF_M = 0.29           # opponent center -> its bumpers

    # FRENET_PLAN A-T3 fix ("follow cap"): while an opponent is ahead (bumper gap >= 0) and within
    # the distance needed to slow to its speed + FOLLOW_MARGIN at FOLLOW_DECEL (+ FOLLOW_BUFFER_M),
    # the reference speed is capped at that speed. Following then costs little, and passing at up
    # to FOLLOW_MARGIN faster than the opponent is still free.
    FOLLOW_CAP = True
    FOLLOW_MARGIN = 1.0         # [m/s]
    FOLLOW_DECEL = 2.0          # [m/s^2]
    FOLLOW_BUFFER_M = 1.0       # [m]

    # FRENET_PLAN step 9: lower the d weight near an opponent so going around it is cheap.
    # One weight per callback (the same for every sample), from the gap between the bumpers along
    # the raceline (linear ramps):
    #   opponent ahead:  full beyond D_FAR, down to W_D_NEAR at D_NEAR
    #   alongside, or ahead of it by less than MERGE_START: W_D_NEAR
    #   past it: back up to full between MERGE_START and MERGE_END
    # Positions are the ego's rear axle (the pose) and the opponent's center (the prediction).
    D_RAMP = True               # False: always TRACK_D_PENALTY (as in step 6)
    W_D_NEAR = 0.05             # d weight near the opponent [same units as TRACK_D_PENALTY]
    D_FAR = 3.0                 # [m] behind it: full weight beyond this bumper gap
    D_NEAR = 0.58               # [m] behind it: W_D_NEAR within this gap (1 car length)
    MERGE_START = 0.58          # [m] past it: W_D_NEAR until this gap (1 car length) ...
    MERGE_END = 1.16            # [m] ... back to full at this gap (2 car lengths)
    # (EGO_REAR_M, EGO_FRONT_M, OPP_HALF_M: defined above with the follow cap)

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


# car: compiled once. Called outside jit, simulate's lax.scan was re-traced and re-compiled on every
# pose (~250 ms of a ~300 ms callback on the Jetson CPU, measured 2026-11-24). Same result.
simulate_jit = jax.jit(simulate, static_argnames=("cfg",))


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


def cost(X, U, ref, cfg, opponent_xy_0,opponent_xy_1,opponent_xy_2, wall_env,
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
    
    """OLD OBSTACLE AVOIDANCE CODE BASED ON SCAN CALLBACK
    def obstacle__avoidance(X,wall_list):
            
            Penalty for avoiding obstacles. Do not use for race 3
            
        
            if len(obstacle_list) == 0:
                return jnp.zeros(cfg.H)
        
            XY_coords = X[1:,:2]
            deltas = XY_coords[:, None, :] - obstacle_list[None, :, :]
            distances = jnp.linalg.norm(deltas, axis=2)
            min_distance_from_obs = jnp.min(distances, axis=1)
            clearance = min_distance_from_obs - cfg.CAR_RADIUS        
        
            collision_cost = jnp.where(
            clearance <= 0.0,
            1000.0,
            0.0)
        
            return collision_cost
    """
    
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

    
    def opponent_avoidance(X, opponent_xy_0,opponent_xy_1,opponent_xy_2,cfg):
        """
        Lazy Implementation. Does not use Gaussians - Needs Updates
        """

        ego_xy = X[1:, :2]

        distances_0 = jnp.linalg.norm(
            ego_xy - opponent_xy_0,
            axis=1
        )

        distances_1 = jnp.linalg.norm(
            ego_xy - opponent_xy_1,
            axis=1
        )

        distances_2 = jnp.linalg.norm(
                    ego_xy - opponent_xy_2,
                    axis=1
                )
        

        clearance_violation_0 = jnp.maximum(
            cfg.CAR_RADIUS + cfg.OPPONENT_BUBBLE - distances_0,
            0.0
        )
        clearance_violation_1 = jnp.maximum(
                    cfg.CAR_RADIUS + cfg.OPPONENT_BUBBLE - distances_1,
                    0.0)
        clearance_violation_2 = jnp.maximum(
                            cfg.CAR_RADIUS + cfg.OPPONENT_BUBBLE - distances_2,
                            0.0)
        

        return (clearance_violation_0 ** 2) + (clearance_violation_1 **2) + (clearance_violation_2 **2)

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

    # FRENET_PLAN step 6: d and lag of each step, from reference point t along its heading
    def track_frenet_errors(X, ref):
        e = X[1:, :2] - ref[1:, :2]
        c, s = jnp.cos(ref[1:, 2]), jnp.sin(ref[1:, 2])
        lag = e[:, 0] * c + e[:, 1] * s           # + = ahead of the reference point
        d = -e[:, 0] * s + e[:, 1] * c            # + = left of it
        return d, lag

    # exact: project each plan point onto the reference polyline (20 segments)
    def track_frenet_errors_exact(X, ref):
        P = ref[:, :2]
        A = P[:-1]
        seg = P[1:] - A
        L = jnp.maximum(jnp.linalg.norm(seg, axis=1), 1e-6)
        u = seg / L[:, None]
        s_pts = jnp.concatenate((jnp.zeros(1), jnp.cumsum(L)))
        q = X[1:, :2]                                              # (H, 2)
        rel = q[:, None, :] - A[None, :, :]                        # (H, 20, 2)
        a = jnp.clip(jnp.sum(rel * u[None], axis=2), 0.0, L[None, :])
        proj = A[None] + a[..., None] * u[None]
        dist = jnp.linalg.norm(q[:, None, :] - proj, axis=2)      # (H, 20)
        k = jnp.argmin(dist, axis=1)
        h = jnp.arange(q.shape[0])
        lag = s_pts[k] + a[h, k] - s_pts[1:]                       # + = ahead of reference point t
        cross = u[k, 0] * (q[:, 1] - proj[h, k, 1]) - u[k, 1] * (q[:, 0] - proj[h, k, 0])
        d = jnp.where(cross >= 0, 1.0, -1.0) * dist[h, k]          # + = left
        return d, lag

    if w_d is None:
        w_d = cfg.TRACK_D_PENALTY
    if cfg.FRENET_EXACT:
        track_d, track_lag = track_frenet_errors_exact(X, ref)
    else:
        track_d, track_lag = track_frenet_errors(X, ref)
    track_d_cost = track_d ** 2 * w_d
    track_lag_cost = track_lag ** 2 * cfg.TRACK_LAG_PENALTY
    track_cost = track_d_cost + track_lag_cost

    heading_cost = heading_error(X, ref) * cfg.HEADING_PENALTY

    opponent_cost = opponent_avoidance(X, opponent_xy_0,opponent_xy_1,opponent_xy_2,cfg) * cfg.OPPONENT_AVOIDANCE_PENALTY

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
            "TrackD": jnp.sum(track_d_cost),
            "TrackLag": jnp.sum(track_lag_cost),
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
def mppi_step(key, U, x0, ref, cfg, opponent_xy_0,opponent_xy_1,opponent_xy_2, wall_env, w_d):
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
    
    noise_samples= jax.random.normal(key,shape=(cfg.T,cfg.H,cfg.NU)) * jnp.array(cfg.U_STD)

    """ Set samples"""

    U_min = jnp.array([cfg.MIN_ACCEL,-cfg.MAX_STEER])
    U_max = jnp.array([cfg.MAX_ACCEL,cfg.MAX_STEER])

    sampled_controls = jnp.clip(U[None, :, :] + noise_samples,jnp.array(U_min),jnp.array(U_max))
    # TODO 2. Simulate: roll out all T sequences from x0

    all_trajectories = rollout(x0, sampled_controls, cfg)

    # TODO 3. Score: the cost of each step of each sample, c of shape (T, H)
    #         (vectorize cost() with jax.vmap), then the cost-to-go
    #         S[k, t] = c[k, t] + ... + c[k, H-1] (cumsum of the reversed steps)

    # w_d (FRENET_PLAN step 6): the d weight for this callback, the same for every sample
    cost_vectorized = jax.vmap(lambda Xk, Uk: cost(Xk, Uk, ref, cfg, opponent_xy_0, opponent_xy_1,
                                                   opponent_xy_2, wall_env, w_d=w_d))
    S_array = cost_vectorized(all_trajectories, sampled_controls)
    cost_to_go = jnp.flip(jnp.cumsum(jnp.flip(S_array, axis=1), axis=1),axis=1)
    
    # TODO 4. Weight: for each step t, normalize S[:, t] to [0, 1] over the
    #         samples, (S - min) / (max - min + 1e-6), then take its softmax
    #         over the samples, w[:, t] = softmax(-S[:, t] / cfg.LAMBDA)

    # =====================================================================================
    # HAIRPIN FIX 1 (2026-12-01): standard MPPI weights, w = softmax(-(S - min S) / LAMBDA),
    # LAMBDA in raw cost units. NO division by (max - min) any more.
    #
    # Why: the old min-max scaling divided by the WORST sample. In tight corners 40-90% of
    # the samples run into a wall and cost 400-900, so every sensible sample (cost 5-30)
    # was squashed to ~0.00-0.05 and the softmax gave them all nearly the same weight
    # (best sample ~0.003 vs 0.001 uniform; effective samples 400-850 of 1024). The update
    # was then just the average of the noise = the warm start: in the Houston hairpin the
    # best samples asked for 0.30-0.35 rad and the car was sent 0.0-0.19 rad, went wide
    # and stopped (2026-11-30 runs, snapshots_replay). Re-weighting those same samples
    # with this formula gives steering close to the best samples.
    #
    # Old code:
    #   normalized = (S - min) / (max - min + 1e-6)
    #   weights = softmax(-normalized / 0.05)
    # =====================================================================================
    shifted = cost_to_go - jnp.min(cost_to_go, axis=0)
    weights = jax.nn.softmax(-shifted / cfg.LAMBDA, axis=0)
    

    # TODO 5. Update: U_new[t] = sum over the samples k of w[k, t] * u_k[t]
    #         Bonus: also update the covariance
    # --------------------------------------------------------
    update = jnp.sum(weights[:, :, None] * sampled_controls, axis=0)

    return update, all_trajectories, cost_to_go[:, 0], sampled_controls


# ---- debug output (publish_debug:=true; read by tools/run_recorder.py) --------------------
# The numbers in each /mppi/stats message, in this order. The recorder reads the names from
# /mppi/config, so adding a field at the end keeps old recordings readable.
STATS_FIELDS = (
    'callback_ms',      # odom message in -> /drive published
    'mppi_ms',          # mppi_step alone (sample, roll out, score, weight)
    'period_ms',        # time since the previous callback = the real control period
    'x', 'y', 'yaw', 'v',          # state the plan started from (after pose_offset / delay_comp)
    'speed_cmd', 'steer_cmd',      # what was sent on /drive
    'v_ref0',                      # reference speed at the nearest raceline point
    # cost of the plan MPPI chose (self.U rolled out), each term summed over the horizon
    'cost_track', 'cost_heading', 'cost_velocity', 'cost_wall', 'cost_opponent',
    'cost_accel', 'cost_steer', 'cost_progress', 'cost_total',
    'steer_lock_pct',   # % of sampled steering inputs clipped to +-MAX_STEER
    'ess',              # effective sample size at step 0: 1 / sum(w^2), out of T samples
    'plan_min_wall_m',  # closest the chosen plan gets to a wall
    'plan_min_opp0_m', 'plan_min_opp1_m', 'plan_min_opp2_m',  # ... to each opponent prediction
    'opp0_active', 'opp1_active', 'opp2_active',              # 1 = MPPI used that prediction
    'stats_ms_prev',    # what the previous publish_stats call cost (the debug overhead)
    'follow_cap_mps',   # FRENET_PLAN A-T3 fix: reference speed cap this callback (MAX_SPEED = none)
    # FRENET_PLAN step 6 (cost_track = cost_d + cost_lag)
    'cost_d', 'cost_lag',   # the chosen plan's sideways and along-track track cost
    'w_d',                  # d weight used this callback
    'opp_gap_m',            # gap to the opponent that set w_d (step 9; NaN = none)
    'frenet_d_err_max',     # chosen plan: largest |cheap d - exact d| over the horizon [m]
    'frenet_lag_err_max',   # ... and |cheap lag - exact lag| [m] (exact = projection on the reference)
)


def strong(a):
    """A plain float32 JAX array. jnp.full(shape, 1000.0) (the parked opponent) is "weakly
    typed" and a predicted path is not; jit compiles a function again for each kind, which
    takes over a second. Passing every opponent array through here keeps one kind."""
    return jnp.array(np.asarray(a, dtype=np.float32))


def frenet_cheap_vs_exact(X, ref):
    """FRENET_PLAN step 6 / SIM_TO_REAL_NOTES entry 6: how far the cheap d and lag (from reference
    point t along its heading) are from the exact ones (the plan point projected onto the reference
    polyline: s along it, signed distance to it) for one trajectory. Returns the largest
    |d difference| and |lag difference| over the horizon [m]. numpy, debug output only."""
    P = ref[:, :2]
    seg = P[1:] - P[:-1]
    L = np.maximum(np.linalg.norm(seg, axis=1), 1e-9)
    u = seg / L[:, None]
    s_pts = np.concatenate(([0.0], np.cumsum(L)))          # s of each reference point
    q = X[1:, :2]                                          # plan points 1..H
    rel = q[:, None, :] - P[None, :-1, :]                  # (H, segments, 2)
    a = np.clip(np.sum(rel * u[None], axis=2), 0.0, L[None, :])
    proj = P[None, :-1, :] + a[..., None] * u[None]
    dist = np.linalg.norm(q[:, None, :] - proj, axis=2)
    k = np.argmin(dist, axis=1)
    h = np.arange(len(q))
    s_exact = s_pts[k] + a[h, k]
    cross = u[k, 0] * (q[:, 1] - proj[h, k, 1]) - u[k, 1] * (q[:, 0] - proj[h, k, 0])
    d_exact = np.sign(cross) * dist[h, k]
    lag_exact = s_exact - s_pts[1:]                        # vs reference point t = 1..H
    e = q - P[1:]
    c, sn = np.cos(ref[1:, 2]), np.sin(ref[1:, 2])
    lag_cheap = e[:, 0] * c + e[:, 1] * sn
    d_cheap = -e[:, 0] * sn + e[:, 1] * c
    return float(np.max(np.abs(d_cheap - d_exact))), float(np.max(np.abs(lag_cheap - lag_exact)))


@partial(jax.jit, static_argnames=("cfg", "wall_env"))
def cost_terms(X, U, ref, cfg, opponent_xy_0, opponent_xy_1, opponent_xy_2, wall_env, w_d):
    """Each cost term of one trajectory, summed over the horizon. Compiled: called
    uncompiled, cost() took ~21 ms per pose on the Jetson."""
    return cost(X, U, ref, cfg, opponent_xy_0, opponent_xy_1, opponent_xy_2, wall_env,
                return_components=True, w_d=w_d)

def save_trajectory_snapshot(
    paths, costs, selected, ref,
    opponent_0, opponent_1, opponent_2,
    wall_sdf, wall_origin, wall_resolution, filename,
    best_breakdown, selected_breakdown
):
    fig, ax = plt.subplots(figsize=(10, 9))

    costs = np.asarray(costs)
    paths = np.asarray(paths)

    # ----------------------------------------
    # 1. WALLS FROM THE ACTUAL MPPI DISTANCE FIELD
    # ----------------------------------------

    sdf = np.asarray(wall_sdf)
    origin = np.asarray(wall_origin)
    resolution = float(wall_resolution)

    # Show a region around the ego car
    cx, cy = selected[0, :2]
    radius = 3.5

    xmin, xmax = cx - radius, cx + radius
    ymin, ymax = cy - radius, cy + radius

    # Convert world coordinates to SDF grid indices
    c0 = max(0, int((xmin - origin[0]) / resolution))
    c1 = min(sdf.shape[1], int((xmax - origin[0]) / resolution) + 1)

    r0 = max(0, int((ymin - origin[1]) / resolution))
    r1 = min(sdf.shape[0], int((ymax - origin[1]) / resolution) + 1)

    local_sdf = sdf[r0:r1, c0:c1]

    if local_sdf.shape[0] > 1 and local_sdf.shape[1] > 1:

        xs = origin[0] + (
            np.arange(c0, c1) + 0.5
        ) * resolution

        ys = origin[1] + (
            np.arange(r0, r1) + 0.5
        ) * resolution

        # Wall boundary, approximated from the distance field
        if np.min(local_sdf) <= resolution <= np.max(local_sdf):
            ax.contour(
                xs,
                ys,
                local_sdf,
                levels=[resolution],
                colors="black",
                linewidths=2.5,
                zorder=3
            )

    # ----------------------------------------
    # 2. COST-WEIGHTED TRAJECTORIES
    # ----------------------------------------

    low = np.percentile(costs, 5)
    high = np.percentile(costs, 95)

    normalized = np.clip(
        (costs - low) / (high - low + 1e-6),
        0.0,
        1.0
    )

    cmap = plt.get_cmap("RdYlGn_r")

    colors = cmap(normalized)

    # All samples visible, but faint
    colors[:, 3] = 0.10

    widths = 0.2 + 0.8 * (1.0 - normalized)

    lines = LineCollection(
        paths[:, :, :2],
        colors=colors,
        linewidths=widths,
        zorder=2
    )

    ax.add_collection(lines)

    # Highlight the lowest-cost 5%
    best_mask = costs <= low

    best_colors = cmap(normalized[best_mask])
    best_colors[:, 3] = 0.75

    best_lines = LineCollection(
        paths[best_mask, :, :2],
        colors=best_colors,
        linewidths=2.0,
        zorder=4
    )

    ax.add_collection(best_lines)

    # Colorbar showing actual cost values
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable

    norm = Normalize(vmin=low, vmax=high)

    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])

    fig.colorbar(
        sm,
        ax=ax,
        label="Total MPPI trajectory cost (5th–95th percentile)",
        shrink=0.75
    )

    # ----------------------------------------
    # 3. REFERENCE AND SELECTED TRAJECTORIES
    # ----------------------------------------

    ax.plot(
        ref[:, 0],
        ref[:, 1],
        "k--",
        linewidth=2,
        label="Reference",
        zorder=5
    )

    ax.plot(
        selected[:, 0],
        selected[:, 1],
        color="blue",
        linewidth=3,
        label="Selected MPPI",
        zorder=6
    )

    # ----------------------------------------
    # 4. OPPONENT
    # ----------------------------------------

    opponents = [opponent_0, opponent_1, opponent_2]
    colors = ["magenta", "orange", "cyan"]

    for idx, (opponent, color) in enumerate(zip(opponents, colors)):

        if not np.isfinite(opponent).all() or np.max(np.abs(opponent)) >= 100:
            continue

        ax.plot(
        opponent[:, 0],
        opponent[:, 1],
        color=color,
        linestyle="--",
        linewidth=2.5,
        label=f"Opponent {idx} prediction",
        zorder=7
        )

        ax.scatter(
        opponent[0, 0],
        opponent[0, 1],
        color=color,
        s=150,
        marker="X",
        zorder=8
        )

        ax.add_patch(
        plt.Circle(
            opponent[0, :2],
            0.4,
            color=color,
            alpha=0.15,
            zorder=3
            )
        )

    # ----------------------------------------
    # 5. EGO POSITION
    # ----------------------------------------

    ax.scatter(
        cx,
        cy,
        color="black",
        s=120,
        zorder=9,
        label="Ego"
    )

    # ----------------------------------------
    # 6. PLOT SETTINGS
    # ----------------------------------------

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)

    ax.set_aspect("equal")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")

    ax.set_title(
        f"MPPI Trajectory Costs\n"
        f"Minimum: {np.min(costs):.2f} | "
        f"Median: {np.median(costs):.2f} | "
        f"Maximum: {np.max(costs):.2f}"
    )

    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.2)

    cost_text = "COST BREAKDOWN\n"
    cost_text += f"{'Component':<14} {'Best':>9} {'Selected':>10}\n"
    cost_text += "-" * 37 + "\n"

    for name in best_breakdown:
        cost_text += (
            f"{name:<14} "
            f"{best_breakdown[name]:>9.2f} "
            f"{selected_breakdown[name]:>10.2f}\n"
        )

    fig.text(
    0.76, 0.55,
    cost_text,
    fontsize=10,
    family="monospace",
    verticalalignment="center",
    bbox=dict(facecolor="white", edgecolor="black", alpha=0.95)
)

    fig.set_size_inches(16, 9)
    fig.subplots_adjust(left=0.06, right=0.57)

        # Numbered timesteps for selected MPPI trajectory
    for i, (x, y) in enumerate(selected[1:, :2], start=1):
        ax.annotate(
            str(i),
            (x, y),
            xytext=(0, -14),
            textcoords="offset points",
            ha="center",
            fontsize=7,
            color="blue",
            bbox=dict(
                boxstyle="circle,pad=0.2",
                facecolor="white",
                edgecolor="blue",
                alpha=0.9
            ),
            zorder=15
        )

    # Numbered timesteps for opponent prediction
    for idx, (opponent, color) in enumerate(zip(opponents, colors)):

        if not np.isfinite(opponent).all() or np.max(np.abs(opponent)) >= 100:
            continue

        for i, (x, y) in enumerate(opponent, start=1):
            ax.annotate(
                str(i),
                (x, y),
                xytext=(0, 14),
                textcoords="offset points",
                ha="center",
                fontsize=7,
                color=color,
                bbox=dict(
                    boxstyle="circle,pad=0.2",
                    facecolor="white",
                    edgecolor=color,
                    alpha=0.9
                ),
                zorder=15
            )

    fig.savefig(filename, dpi=150)
    plt.close(fig)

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

        # ---- car settings, ported from the RoboRacer MPC (defaults 0 = sim behaviour unchanged) ----
        # dynamic_typing: a 0 from a launch file arrives as an int
        # The particle-filter pose is the LiDAR, pose_offset m ahead of the rear axle (0.27 on the car);
        # the bicycle model is for the rear axle.
        self.declare_parameter('pose_offset', 0.0, ParameterDescriptor(dynamic_typing=True))
        self.pose_offset = float(self.get_parameter('pose_offset').value)
        # Steering command -> turn in the pose takes ~0.20 s on the car (TUNING_LOG R2: without
        # compensation the MPC weaved at 0.6 Hz). Each solve starts from the measured state moved
        # forward by delay_comp s, replaying the commands already sent in that window.
        self.declare_parameter('delay_comp', 0.0, ParameterDescriptor(dynamic_typing=True))
        self.delay_comp = float(self.get_parameter('delay_comp').value)
        self.cmd_hist = deque()   # (time.monotonic(), speed, steer) of each sent /drive
        self.get_logger().info(f'pose_offset {self.pose_offset:.3f} m, delay_comp {self.delay_comp:.3f} s'
                               + (' (off)' if self.delay_comp <= 0 else ''))
        # true = also publish /mppi/stats every callback and /mppi/config once, for
        # tools/run_recorder.py (launch/sim_lev_blocked_debug_launch.py sets it). Off by default.
        self.declare_parameter('publish_debug', False)
        self.publish_debug = bool(self.get_parameter('publish_debug').value)
        self.last_callback_time = None
        self.last_stats_ms = float('nan')

        # TODO: create ROS subscribers and publishers
        #       use MPPI as a tracker (similar to pure pursuit)

        self.last_snapshot_time = 0.0
        self.snapshot_busy = False

        # <repo>/mppi_debug, found from this file's real path (the installed script is a
        # symlink to src/), so it works in any workspace, not one hardcoded home path.
        self.snapshot_dir = os.path.join(
            os.path.dirname(os.path.realpath(__file__)), "..", "..", "mppi_debug")
        self.snapshot_dir = os.path.normpath(self.snapshot_dir)

        os.makedirs(self.snapshot_dir, exist_ok=True)

        self.pose_sub_ = self.create_subscription(Odometry, '/ego_racecar/odom', self.odom_callback, 1)
        self.drive_pub_ = self.create_publisher(AckermannDriveStamped, '/drive', 1)
        self.path_pub_ = self.create_publisher(Path, '/mppi/selected_path', 10)
        self.opponent_sub_0 = self.create_subscription(Path,'/opponents/predicted_path_0',self.opponent_callback_0,qos_profile_sensor_data)
        self.opponent_sub_1 = self.create_subscription(Path,'/opponents/predicted_path_1',self.opponent_callback_1,qos_profile_sensor_data)
        self.opponent_sub_2 = self.create_subscription(Path,'/opponents/predicted_path_2',self.opponent_callback_2,qos_profile_sensor_data)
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

        # Format from the file's content, not its name (FRENET_PLAN step 3): ';' = the lev_blocked
        # layout (s; x; y; psi; kappa; vx; ...), ',' = x, y, yaw, v.
        with open(csv_path) as f:
            first_row = next((ln for ln in f if ln.strip() and not ln.lstrip().startswith('#')), '')
        if ';' in first_row:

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
       

        # arc length along the raceline (closed), for gaps to opponents (follow cap, d-weight ramp)
        seg = np.hypot(np.diff(self.ref_x, append=self.ref_x[0]), np.diff(self.ref_y, append=self.ref_y[0]))
        self.ref_s = np.concatenate(([0.0], np.cumsum(seg[:-1])))
        self.ref_len = float(np.sum(seg))
        self.last_follow_cap = float('nan')

        self.yaw = None
        self.car_x = None
        self.car_y = None

        self.take_snapshots = False
        self.config = MPPIConfig()
        self.U = jnp.zeros((self.config.H, self.config.NU))  # mean control sequence
        self.key = jax.random.PRNGKey(0)
        self.opponent_xy_0 = jnp.full((self.config.H, 2),1000.0, dtype=jnp.float32)  # float32, not weakly typed: else mppi_step recompiles (~1-2 s, no /drive) when the first opponent appears
        self.opponent_xy_1 = jnp.full((self.config.H, 2),1000.0, dtype=jnp.float32)  # float32, not weakly typed: else mppi_step recompiles (~1-2 s, no /drive) when the first opponent appears
        self.opponent_xy_2 = jnp.full((self.config.H, 2),1000.0, dtype=jnp.float32)  # float32, not weakly typed: else mppi_step recompiles (~1-2 s, no /drive) when the first opponent appears

        self.opponent_path_time_0 = None
        self.opponent_path_time_1 = None
        self.opponent_path_time_2 = None

        self.opponent_timeout = 2.0

        # FRENET_PLAN step 6: the d weight passed into mppi_step, always a float32 array (a Python
        # float would make mppi_step compile again: see SIM_TO_REAL_NOTES.md entry 5)
        self.w_d_full = jnp.asarray(self.config.TRACK_D_PENALTY, dtype=jnp.float32)
        self.last_w_d = self.w_d_full
        self.last_opp_gap = float('nan')

        mppi_step(
            self.key,
            self.U,
            jnp.zeros(self.config.NX),
            jnp.zeros((self.config.H + 1, self.config.NX)),
            self.config,
            self.opponent_xy_0,
            self.opponent_xy_1,
            self.opponent_xy_2,
            self.wall_env,
            self.w_d_full
        )

        if self.publish_debug:
            self.stats_pub_ = self.create_publisher(Float32MultiArray, '/mppi/stats', 10)
            # latched: a recorder that starts later still gets it
            latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.config_pub_ = self.create_publisher(String, '/mppi/config', latched)
            cfg = self.config
            config = {
                'mppi_config': {k: getattr(cfg, k) for k in dir(cfg)
                                if k.isupper() and not callable(getattr(cfg, k))},
                'parameters': {'track': track, 'wall_map_yaml': map_yaml,
                               'waypoint_path': csv_path, 'pose_offset': self.pose_offset,
                               'delay_comp': self.delay_comp,
                               'opponent_timeout': self.opponent_timeout},
                'stats_fields': list(STATS_FIELDS)}
            self.config_pub_.publish(String(data=json.dumps(config)))
            # compile now, so the first driving callback isn't slow. publish_stats always passes
            # plain float32 opponent arrays (see strong()), so this one compile is the only one.
            parked = strong(np.full((cfg.H, 2), 1000.0))
            cost_terms(jnp.zeros((cfg.H + 1, cfg.NX)), self.U,
                       jnp.zeros((cfg.H + 1, cfg.NX)), cfg, parked, parked, parked, self.wall_env,
                       self.w_d_full)
            self.get_logger().info('publish_debug: /mppi/stats and /mppi/config on')

    def publish_stats(self, t_start, mppi_ms, callback_ms, state, ref_path, selected,
                      sampled_costs, sampled_controls, opponents, wall_distances,
                      speed_cmd, steer_cmd):
        """One /mppi/stats message (fields: STATS_FIELDS). Runs after /drive is published,
        so it doesn't delay the command."""
        t_stats = time.perf_counter()
        cfg = self.config
        terms = cost_terms(selected, self.U, ref_path, cfg, *[strong(o) for o in opponents],
                           self.wall_env, self.last_w_d)
        terms = {k: float(v) for k, v in terms.items()}
        # step-0 weights exactly as mppi_step computes them, for the effective sample size
        c = np.asarray(sampled_costs, dtype=np.float64)
        # ===== HAIRPIN FIX 1: same weights as mppi_step now (raw costs, no min-max scaling) =====
        w = np.exp(-(c - c.min()) / cfg.LAMBDA)
        w /= w.sum()
        lock = float(jnp.mean(jnp.abs(sampled_controls[..., 1]) >= cfg.MAX_STEER - 1e-6)) * 100
        plan_xy = np.asarray(selected)[1:, :2]
        opp_min, active = [], []
        for opp in opponents:
            o = np.asarray(opp)
            on = bool(np.abs(o).max() < 900.0)        # inactive = parked at (1000, 1000)
            active.append(1.0 if on else 0.0)
            opp_min.append(float(np.linalg.norm(plan_xy - o, axis=1).min()) if on else np.nan)
        period_ms = (np.nan if self.last_callback_time is None
                     else (t_start - self.last_callback_time) * 1e3)
        self.last_callback_time = t_start
        s = np.asarray(state, dtype=np.float64)
        row = [callback_ms, mppi_ms, period_ms, *s[:4], float(speed_cmd), float(steer_cmd),
               float(ref_path[0, 3]),
               terms['Track'], terms['Heading'], terms['Velocity'], terms['Wall'],
               terms['Opponent'], terms['Acceleration'], terms['Steering'], terms['Progress'],
               terms['TOTAL'], lock, float(1.0 / np.sum(w ** 2)),
               float(np.min(wall_distances)), *opp_min, *active, self.last_stats_ms,
               self.last_follow_cap,
               terms['TrackD'], terms['TrackLag'], float(self.last_w_d), self.last_opp_gap,
               *frenet_cheap_vs_exact(np.asarray(selected), np.asarray(ref_path))]
        assert len(row) == len(STATS_FIELDS)
        self.stats_pub_.publish(Float32MultiArray(data=[float(v) for v in row]))
        self.last_stats_ms = (time.perf_counter() - t_stats) * 1e3

    def opponent_callback_0(self, msg):
        if len(msg.poses) == 0:
            self.opponent_path_time_0 = None
            return

        points = np.array([
            [pose.pose.position.x, pose.pose.position.y]
            for pose in msg.poses
        ], dtype=np.float32).reshape(-1, 2)

        if len(points) < 2:
            self.opponent_path_time_0= None
            return

        if not np.isfinite(points).all():
            self.opponent_path_time_0 = None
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

        self.opponent_xy_0 = jnp.asarray(predicted)

        self.opponent_path_time_0 = (
            self.get_clock().now().nanoseconds * 1e-9
        )  

    def opponent_callback_1(self,msg):
        if len(msg.poses) ==0:
            self.opponent_path_time_1 = None
            return
        points = np.array([
                    [pose.pose.position.x, pose.pose.position.y]
                    for pose in msg.poses
                ], dtype=np.float32).reshape(-1, 2)
        
        if len(points) < 2:
                    self.opponent_path_time_1= None
                    return
        
        if not np.isfinite(points).all():
                    self.opponent_path_time_1 = None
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
        
        self.opponent_xy_1 = jnp.asarray(predicted)
        
        self.opponent_path_time_1 = (
                    self.get_clock().now().nanoseconds * 1e-9
                )  
    def opponent_callback_2(self,msg):
        if len(msg.poses) ==0:
            self.opponent_path_time_2 = None
            return
        points = np.array([
                            [pose.pose.position.x, pose.pose.position.y]
                            for pose in msg.poses
                        ], dtype=np.float32).reshape(-1, 2)
                
        if len(points) < 2:
            self.opponent_path_time_2= None
            return
                
        if not np.isfinite(points).all():
            self.opponent_path_time_2 = None
            return
                
        predicted = points[1:]
                
        if len(predicted) >= self.config.H:
                            predicted = predicted[:self.config.H]
                
        else:
            padding = np.repeat(predicted[-1:],self.config.H - len(predicted),
                                axis=0)
                
            predicted = np.vstack((predicted, padding))
                
        self.opponent_xy_2 = jnp.asarray(predicted)
                
        self.opponent_path_time_2 = (self.get_clock().now().nanoseconds * 1e-9) 

        

    def raceline_s(self, xy):
        """Arc length of the raceline point nearest to xy (0.1 m spacing: within 0.05 m)."""
        i = int(np.argmin((self.ref_x - xy[0]) ** 2 + (self.ref_y - xy[1]) ** 2))
        return float(self.ref_s[i])

    def follow_cap(self, ego_xy, v_ego):
        """FRENET_PLAN A-T3 fix: the reference speed cap from opponents close ahead (MAX_SPEED if none)."""
        cfg = self.config
        cap = float(cfg.MAX_SPEED)
        if not cfg.FOLLOW_CAP:
            return cap
        now = self.get_clock().now().nanoseconds * 1e-9
        s_ego = self.raceline_s(ego_xy)
        for xy, t in ((self.opponent_xy_0, self.opponent_path_time_0),
                      (self.opponent_xy_1, self.opponent_path_time_1),
                      (self.opponent_xy_2, self.opponent_path_time_2)):
            if t is None or not (0 <= now - t <= self.opponent_timeout):
                continue
            o = np.asarray(xy)
            if np.abs(o).max() >= 900.0:
                continue
            ds = (self.raceline_s(o[0]) - s_ego + self.ref_len / 2) % self.ref_len - self.ref_len / 2
            gap = ds - cfg.EGO_FRONT_M - cfg.OPP_HALF_M            # our front -> its rear
            if gap < 0.0:                                          # alongside or behind us: no cap
                continue
            n = min(5, len(o) - 1)
            v_opp = float(np.sum(np.linalg.norm(np.diff(o[:n + 1], axis=0), axis=1)) / (n * cfg.DT))
            v_c = v_opp + cfg.FOLLOW_MARGIN
            need = max(0.0, v_ego ** 2 - v_c ** 2) / (2.0 * cfg.FOLLOW_DECEL) + cfg.FOLLOW_BUFFER_M
            if gap <= need:
                cap = min(cap, v_c)
        return cap

    def d_weight(self, ego_xy, opponents):
        """FRENET_PLAN step 9: the d weight for this callback and the bumper gap that set it
        (+ = opponent ahead, - = opponent behind; NaN = no active opponent). The lowest weight over
        the active opponents wins."""
        cfg = self.config
        full = float(cfg.TRACK_D_PENALTY)
        if not cfg.D_RAMP:
            return full, float('nan')
        s_ego = self.raceline_s(ego_xy)
        best_w, best_gap = full, float('nan')
        for opp in opponents:
            o = np.asarray(opp)
            if np.abs(o).max() >= 900.0:          # parked placeholder = no opponent in this slot
                continue
            ds = (self.raceline_s(o[0]) - s_ego + self.ref_len / 2) % self.ref_len - self.ref_len / 2
            if ds >= 0.0:                          # its center is ahead of our rear axle
                gap = ds - cfg.EGO_FRONT_M - cfg.OPP_HALF_M          # our front -> its rear
                f = np.clip((gap - cfg.D_NEAR) / (cfg.D_FAR - cfg.D_NEAR), 0.0, 1.0)
                signed_gap = gap
            else:                                  # it is behind our rear axle
                gap = -ds - cfg.EGO_REAR_M - cfg.OPP_HALF_M          # its front -> our rear
                f = np.clip((gap - cfg.MERGE_START) / (cfg.MERGE_END - cfg.MERGE_START), 0.0, 1.0)
                signed_gap = -gap
            w = cfg.W_D_NEAR + (full - cfg.W_D_NEAR) * float(f)
            if w < best_w or np.isnan(best_gap):
                best_w, best_gap = min(w, best_w), signed_gap
        return best_w, best_gap

    def publish_drive(self, speed, steering):
        msg = AckermannDriveStamped()
        msg.drive.speed = float(speed)
        msg.drive.steering_angle = float(steering)
        self.drive_pub_.publish(msg)
        # every command the car actually got, for predict_delay
        self.cmd_hist.append((time.monotonic(), float(speed), float(steering)))

    def predict_delay(self, x, y, yaw, v, now):
        """Move the measured state forward by delay_comp seconds (kinematic bicycle, speed
        held constant). Ported unchanged from the RoboRacer MPC (mpc_node.py predict_delay).

        delay_comp = pose delay d_pose + actuation delay d_act. The pose shows the car at
        now - d_pose, and the command sent now acts from now + d_act. In between, the car
        is steered by the commands sent during the last delay_comp seconds (a command sent
        at time c acts from c + d_act), so replaying those in order gives the state at the
        moment the new command starts acting. Only the total delay matters."""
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

    def odom_callback(self, odom_msg):
        t_callback = time.perf_counter()   # for /mppi/stats (publish_debug)
        # TODO: extract the state x0 = [p_x, p_y, yaw, v] from the ROS msg

        self.car_x = odom_msg.pose.pose.position.x
        self.car_y = odom_msg.pose.pose.position.y
                
    

        quaternion = np.array([odom_msg.pose.pose.orientation.x, 
                                            odom_msg.pose.pose.orientation.y, 
                                            odom_msg.pose.pose.orientation.z, 
                                            odom_msg.pose.pose.orientation.w])
        self.yaw = np.arctan2(2 * (quaternion[3] * quaternion[2] + quaternion[0] * quaternion[1]),
                                    1 - 2 * (quaternion[1]**2 + quaternion[2]**2))

        # car: particle-filter pose is the LiDAR, pose_offset m ahead of the rear axle (no-op if 0)
        self.car_x -= self.pose_offset * np.cos(self.yaw)
        self.car_y -= self.pose_offset * np.sin(self.yaw)
        v_meas = odom_msg.twist.twist.linear.x
        # car: where the car will be when this command takes effect (no-op if delay_comp = 0).
        # The reference path, the MPPI start state and the speed command all use this state;
        # speed is held at the measured value.
        x_pred, y_pred, yaw_pred = self.predict_delay(
            float(self.car_x), float(self.car_y), float(self.yaw), v_meas, time.monotonic())

        vehicle_state = jnp.array([x_pred, y_pred, yaw_pred, v_meas])

        if not np.isfinite(np.asarray(vehicle_state)).all():
            self.publish_drive(0.0, 0.0)
            return

        # TODO: Calculate the reference trajectory for the next H steps
                #       with the current vehicle state.
                #       ref_x, ref_y, ref_yaw, ref_v are columns of self.waypoints
        
                
        # FRENET_PLAN A-T3 fix: the follow cap (MAX_SPEED when no opponent is close ahead)
        v_cap = self.follow_cap(np.asarray(vehicle_state[:2]), float(v_meas))
        self.last_follow_cap = v_cap
        ref_path = np.asarray(
        self.calc_ref_trajectory(
            vehicle_state,
            self.ref_x,
            self.ref_y,
            self.ref_yaw,
            self.ref_v,
            v_max=v_cap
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

        inactive = jnp.full((self.config.H, 2), 1000.0, dtype=jnp.float32)  # float32, not weakly typed: else mppi_step recompiles (~1-2 s, no /drive) when the first opponent appears

        opponent_xy_0 = (
            self.opponent_xy_0
            if self.opponent_path_time_0 is not None
            and 0 <= now - self.opponent_path_time_0 <= self.opponent_timeout
            else inactive
        )

        opponent_xy_1 = (
            self.opponent_xy_1
            if self.opponent_path_time_1 is not None
            and 0 <= now - self.opponent_path_time_1 <= self.opponent_timeout
            else inactive
        )

        opponent_xy_2 = (
            self.opponent_xy_2
            if self.opponent_path_time_2 is not None
            and 0 <= now - self.opponent_path_time_2 <= self.opponent_timeout
            else inactive
        )

        # FRENET_PLAN step 9: the d weight for this callback (float32 array: no recompile)
        w_d, self.last_opp_gap = self.d_weight(np.asarray(vehicle_state[:2]),
                                               (opponent_xy_0, opponent_xy_1, opponent_xy_2))
        self.last_w_d = jnp.asarray(w_d, dtype=jnp.float32)

        # TODO: run MPPI, keep the new mean control sequence in self.U

        t_mppi = time.perf_counter()
        self.U, sampled_paths, sampled_costs, sampled_controls = mppi_step(
            subkey,
            self.U,
            vehicle_state,
            ref_path,
            self.config,
            opponent_xy_0,
            opponent_xy_1,
            opponent_xy_2,
            self.wall_env,
            self.last_w_d
        )
        if self.publish_debug:
            jax.block_until_ready(self.U)     # JAX runs asynchronously: wait, then time it
        mppi_ms = (time.perf_counter() - t_mppi) * 1e3

        selected_trajectory = simulate_jit(
            vehicle_state,
            self.U,
            self.config
        )

        now = time.monotonic()

        if self.take_snapshots and now - self.last_snapshot_time >= 1.0 and not self.snapshot_busy:

            self.last_snapshot_time = now
            self.snapshot_busy = True

            paths = np.asarray(sampled_paths)
            costs = np.asarray(sampled_costs)
            selected = np.asarray(selected_trajectory)
            reference = np.asarray(ref_path)
            opponent_0 = np.asarray(opponent_xy_0)
            opponent_1 = np.asarray(opponent_xy_1)
            opponent_2 = np.asarray(opponent_xy_2)

            best_idx = int(np.argmin(costs))

            best_breakdown = cost(
                sampled_paths[best_idx],
                sampled_controls[best_idx],
                ref_path,
                self.config,
                opponent_xy_0,
                opponent_xy_1,
                opponent_xy_2,
                self.wall_env,
                return_components=True,
                w_d=self.last_w_d
            )

            selected_breakdown = cost(
                selected_trajectory,
                self.U,
                ref_path,
                self.config,
                opponent_xy_0,
                opponent_xy_1,
                opponent_xy_2,
                self.wall_env,
                return_components=True,
                w_d=self.last_w_d
            )

            best_breakdown = {
                k: float(v) for k, v in best_breakdown.items()
            }

            selected_breakdown = {
                k: float(v) for k, v in selected_breakdown.items()
            }

            filename = os.path.join(
                self.snapshot_dir,
                f"snapshot_{int(time.time() * 1000)}.png"
            )

            def save_image():
                try:
                    save_trajectory_snapshot(
                    paths,
                    costs,
                    selected,
                    reference,
                    opponent_0,
                    opponent_1,
                    opponent_2,
                    self.wall_sdf_np,
                    self.wall_origin_np,
                    self.wall_resolution,
                    filename,
                    best_breakdown,
                    selected_breakdown
                )
                    print(f"SNAPSHOT SAVED: {filename}")
                except Exception as e:
                    print(f"SNAPSHOT ERROR: {e}")
                finally:
                    self.snapshot_busy = False

            threading.Thread(
                target=save_image,
                daemon=True
            ).start()

        wall_distances = np.asarray(self.wall_env.sample_wall_distance(selected_trajectory[1:, :2]))

        msg = Float32MultiArray()
        msg.data = wall_distances.tolist()

        self.wall_distance_pub_.publish(msg)

        ego_xy = np.asarray(selected_trajectory[1:, :2])        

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

        # car: commented out, the result was never used and the uncompiled call took ~21 ms per pose
        # selected_cost = cost(
        #         selected_trajectory,
        #         self.U,
        #         ref_path,
        #         self.config,
        #         opponent_xy,
        #         self.wall_env,
        #         debug=True)
      
    

        steer_output = self.U[0,1]
        
        speed_output = jnp.clip(
            vehicle_state[3] + self.U[0, 0] * self.config.DT,
            self.config.MIN_SPEED,
            self.config.MAX_SPEED
        )

        self.publish_drive(speed_output, steer_output)

        if self.publish_debug:
            self.publish_stats(
                t_callback, mppi_ms, (time.perf_counter() - t_callback) * 1e3,
                vehicle_state, ref_path, selected_trajectory, sampled_costs, sampled_controls,
                (opponent_xy_0, opponent_xy_1, opponent_xy_2), wall_distances,
                speed_output, steer_output)

    def calc_ref_trajectory(self, x0, cx, cy, cyaw, cv, v_max=None):
        """
        Calculate interpolated reference trajectory for H steps: [x, y, yaw, v]

        :param x0: current state [p_x, p_y, yaw, v]
        :param cx: Course X-Position
        :param cy: Course y-Position
        :param cyaw: Course Heading
        :param cv: speed profile
        :return: reference trajectory ref (H+1 x NX)
        """
        if self.config.REF_MODE == 'reachable':
            return calc_reachable_ref_trajectory(
                float(x0[0]), float(x0[1]), float(x0[3]),
                cx, cy, cyaw, cv,
                self.config.DT,
                self.config.H,
                self.config.MAX_SPEED if v_max is None else v_max,
                self.config.MAX_ACCEL,
                self.config.MIN_ACCEL
            )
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



"""" 
RACE 3

- At each step test if it is better than the last implementation - Ablation study
1. Validate basic obstacle avoidance with arclength progress - DONE
2. Grab cedric's opponent locator code and opponent predictor code - DONE
3. Implement Cedric's v1 opponent passing code with just bubble cost - DONE
4. Need to adjust all of this code to be able to deal with multiple cars - TODO
--------------------------------------------------------------------------------------

PROJECT EXTENSION
5. Use gaussian sampling to generate many opponent trajectores (can use EKF or not but need some kind of sampling)
   ---Kalman filter can be used to make better predicted trajectories, gaussian will probably work fine though.

   OR

   Create an observed opp raceline which we build after one lap for a better estimation of opp raceline. We then converge to it.

6. Bias MPPI samples based on opponent trajectory using saved last opponent trajectory. Start with generating
MPPI samples and then for every future car state. Look at previous calculate opponent trajectorie(s) and then bias
our MPPI sampling to avoid. 

7. RL Passing Decision (maybe)
"""
