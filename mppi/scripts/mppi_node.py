#!/usr/bin/env python3
from dataclasses import dataclass
from functools import partial
import functools
from typing import final

import jax
import jax.numpy as jnp
import os
jax.config.update('jax_compilation_cache_dir', os.path.expanduser('~/.cache/jax_mppi'))
jax.config.update('jax_persistent_cache_min_compile_time_secs', 0.3)
# GPU COPY: CPU-by-default, GPU-for-the-planner. Every small JAX op in the node (warm-start shift, opponent arrays,
# slicing, float() reads, stats) stays on the CPU exactly as in the original: on the Orin each tiny GPU op costs a
# 1.5-3 ms round trip, which made the whole callback ~150 ms slower. Only mppi_step (the T-rollout work) is sent to
# the GPU, through mppi_step_dev below: one transfer in, one out per cycle. Needs JAX_PLATFORMS=cuda,cpu.
try:
    MPPI_GPU = jax.devices('gpu')[0]
except RuntimeError:
    MPPI_GPU = None
MPPI_CPU = jax.devices('cpu')[0]
jax.config.update('jax_default_device', MPPI_CPU)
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
from perception_utils import load_static_hold_config, update_static_hold  # 2026-12-05: static hold, as the predictor
from types import SimpleNamespace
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
try:   # GPU COPY: system matplotlib is built for numpy 1.x and fails under numpy 2 (needed by the GPU JAX); only
    if int(__import__('numpy').__version__.split('.')[0]) >= 2:   # save_trajectory_snapshot uses it (snapshots off
        raise ImportError('matplotlib skipped under numpy 2')         # by default); skip quietly instead of a traceback
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
except ImportError:
    matplotlib = plt = LineCollection = None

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

# RACE-READY (2026-12-02): node-level defaults (night_cfg keys starting with NODE_ override them).
#   NODE_STEER_POSTMAP_TABLE: measured yaw-rate gain (actual / kinematic) vs speed from the 3 race3 runs (IMU);
#     the sent steering = atan(tan(planned) / gain(v)). null = off.
#   NODE_MIN_START_SPEED: minimum speed command from rest (motor deadband ~0.3 m/s), only when MPPI's own plan
#     intends to move and no opponent is predicted within 1.3 m ahead. 0 = off.
#   NODE_SPEED_ANCHOR (2026-12-05): how MPPI's first planned acceleration a becomes the /drive speed.
#     'measured' (default, the original): v_cmd = v_meas + a * DT.
#     'previous': v_cmd = previous v_cmd + a * (time since that command), kept within NODE_SPEED_ANCHOR_GUARD of
#       v_meas. Why: on the car (run 2026-12-05_12-24-14) the VESC follows a speed command in ~0.09 s
#       (a = 11.5 (v_cmd - v)), but each command is published ~80 ms into an ~87 ms cycle, so at the next cycle
#       v_meas is still above the previous command (+0.03 m/s, and the 1A speed reads +0.05 high when braking).
#       Re-anchoring on v_meas undid half of each step: the car braked at -0.47 m/s^2 when MPPI planned -1.48.
#       Falls back to the 'measured' rule after joystick /teleop traffic, a gap > 0.3 s, or below 0.3 m/s.
NODE_DEFAULTS = {
    'NODE_STEER_POSTMAP_TABLE': [[0, 1.0], [1.5, 1.0], [1.8, 0.93], [2.1, 0.8], [2.6, 0.74], [3.0, 0.72], [10, 0.72]],
    'NODE_MIN_START_SPEED': 0.45,
    'NODE_SPEED_ANCHOR': 'measured',
    'NODE_SPEED_ANCHOR_GUARD': 0.8,
    # GPU COPY: skip a pose callback if the last planning step started less than this long ago [s]; 0 = off (plan on
    # every pose, as the original). The warm start shifts the plan by one DT (0.1 s) per planning step, so planning far
    # faster than ~10 Hz would change the controller; on the GPU the planner could otherwise run at the pose rate (25 Hz).
    'NODE_MIN_PERIOD_S': 0.0,
    # 2026-12-06: yaw rate in predict_delay = v tan(steer) / (WB + K v^2) [K in s^2/m]; 0 = kinematic bicycle (original).
    # The car turns less than the kinematic model over the delay window (servo lag + tyre slip): logs of 12-06 show
    # 0.60x at 3.0 m/s and 0.50x at 3.5 m/s, i.e. K ~ 0.025; the steady-turn gain (0.72x at 3.0 m/s) gives K ~ 0.014.
    'NODE_DELAY_YAW_K': 0.0,
    # 2026-12-06 option A: yaw rate each MPPI rollout starts from. 'steady' (original) = the steady-state rate of each
    # sample's own first steering command; 'measured' = the pose message's twist.angular.z (1A /state_estimate: gyro),
    # so the plans know the car is still rotating (straight-line fishtail at 3.75 m/s, run 2026-12-06_11-50-15).
    'NODE_YAW_RATE_INIT': 'steady',
}
SPEED_ANCHORS = ('measured', 'previous')
ANCHOR_MAX_GAP_S = 0.3      # longer than this since the last command (or since /teleop): re-anchor on v_meas
ANCHOR_MIN_SPEED = 0.3      # below this (start from rest, motor deadband): re-anchor on v_meas


def anchored_speed_command(prev_cmd, prev_t, now, v_meas, a, dt_default, guard, v_min, v_max, teleop_t=None):
    """NODE_SPEED_ANCHOR 'previous': the speed command for MPPI's planned acceleration a.

    Chains on the previous command: v_cmd = prev_cmd + a * (now - prev_t), clipped to v_meas +- guard and to
    [v_min, v_max]. Re-anchors on the measured speed (the original rule, v_meas + a * dt_default) when there is no
    previous command, it is older than ANCHOR_MAX_GAP_S, the joystick published /teleop within ANCHOR_MAX_GAP_S
    (MPPI's commands were not reaching the car), or v_meas < ANCHOR_MIN_SPEED.
    Returns (v_cmd, chained: bool)."""
    fresh = prev_cmd is not None and prev_t is not None and 0.0 <= now - prev_t <= ANCHOR_MAX_GAP_S
    teleop = teleop_t is not None and now - teleop_t <= ANCHOR_MAX_GAP_S
    if fresh and not teleop and v_meas >= ANCHOR_MIN_SPEED:
        v, chained = prev_cmd + a * (now - prev_t), True
    else:
        v, chained = v_meas + a * dt_default, False
    v = min(max(v, v_meas - guard), v_meas + guard)
    return float(min(max(v, v_min), v_max)), chained
# The car's 2026-11-30 behaviour (night_cfg:=<this>, plus max_speed:=3.0), checked bit-identical to its mppi_step:
OLD_BEHAVIOUR_CFG = ('{"WEIGHTING": "minmax", "WEIGHT_PER_STEP": true, "STEER_NOISE_CORR": 0.0, "MAX_STEER": 0.35, '
                     '"MIN_STEER": -0.35, "NODE_STEER_POSTMAP_TABLE": null, "NODE_MIN_START_SPEED": 0.0}')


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
    LAMBDA: float = 0.05  # temperature
    U_STD: tuple = (1.0, 0.25)  # std of the sampled inputs [a, delta] (car: steer was 0.5, wider than the
    # +-0.38 limit, so ~45% of samples sat at full lock; on the narrow levine_2nd hallways it lost the line
    # after 9 m in a closed-loop sim, with 0.15 it tracked 10.8 cm mean, 2026-11-24)
    WB: float = 0.324  # Wheelbase [m]
    MIN_STEER: float = -0.38  # minimum steering angle [rad] (race-ready: 0.38; car ran 0.35 on 2026-11-30)
    MAX_STEER: float = 0.38  # maximum steering angle [rad] (race-ready: 0.38; launch arg max_steer overrides)
    MIN_ACCEL: float = -3.0  # minimum acceleration [m/ss]
    MAX_ACCEL: float = 3.2  # maximum acceleration [m/ss] (FRENET_PLAN A-T3: = the raceline's a_x 3.2, measured on the car; was 3.0)
    MIN_SPEED: float = 0.0  # minimum speed [m/s]
    MAX_SPEED: float = 6.0  # maximum speed [m/s] (FRENET_PLAN A-T3: = the raceline's v_max 8.0, so its speed profile is used; was 2.5 = car first run)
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
    HEADING_PENALTY: float = 0.2
    VELOCITY_PENALTY: float = 1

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
    OPPONENT_BUBBLE: float = 0.3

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

    # ---- HOUSTON NIGHT options (2026-12-01). Every default = the behaviour the car ran. Set with the
    # node parameter night_cfg (JSON), e.g. '{"WEIGHTING": "pct", "STEER_STD_KAPPA": 0.2}'.
    # RACE-READY DEFAULTS (2026-12-02): WEIGHTING 'ess' + WEIGHT_PER_STEP False + STEER_NOISE_CORR 0.9 (= "P").
    # The car's 2026-11-30 behaviour = OLD_BEHAVIOUR_CFG below (passed as night_cfg).
    WEIGHTING: str = 'ess'         # 'minmax' (car 11-30), 'pct': (S-min)/(pct(S)-min), 'lam': exp(-(S-min)/WEIGHT_LAMBDA)
    WEIGHT_PCT: float = 50.0       # percentile for 'pct'
    WEIGHT_LAMBDA: float = 1.0     # temperature in cost units for 'lam'
    WEIGHT_TOPK: int = 32          # 'topk': equal weights on the best k samples
    WEIGHT_RANK_TAU: float = 16.0  # 'rank': weight = exp(-rank / tau)
    WEIGHT_ESS: float = 50.0       # 'ess': temperature chosen each step so the ESS ~ this target
    WEIGHT_PER_STEP: bool = False  # True (car 11-30): weights per horizon step from the cost-to-go; False: one weight per sample (total cost)
    LAMBDA_KAPPA: float = 0.0      # per-step temperature x (1 + LAMBDA_KAPPA * |kappa_ref|)
    STEER_STD_KAPPA: float = 0.0   # per-step steering std = U_STD[1] + STEER_STD_KAPPA * |kappa_ref| [rad per 1/m]
    STEER_STD_MAX: float = 0.6     # cap on that std
    STEER_MEAN_FF: float = 0.0     # 0..1: move the sampling mean toward atan(WB * kappa_ref)
    STEER_NOISE_CORR: float = 0.9  # AR(1) correlation of the steering noise between steps (same marginal std); car 11-30: 0
    N_STRUCT: int = 0              # replace this many samples by constant steering sequences over [-MAX, MAX]
    ACCEL_NOISE_CORR: float = 0.0  # night 2: AR(1) correlation of the acceleration noise between steps
    OPP_BODY: bool = False         # night 2: opponent distance from 3 points on the ego body (rear axle, middle, front)
    OPP_BODY_R: float = 0.45       # contact radius for those points: ego half-width 0.16 + opponent half-length 0.29
    STEER_GAIN_K: float = 0.0      # rollout yaw rate = v tan(d) / (WB (1 + K v^2)) (understeer, still kinematic)
    AY_MAX: float = 0.0            # lateral-acceleration cost: AY_PENALTY * max(0, |a_y| - AY_MAX)^2 per step
    AY_PENALTY: float = 0.0
    REF_V0: str = 'measured'       # reference speed starts at: 'measured' (car) or 'min' = min(measured, raceline)
    FRONT_WALL: float = 0.0        # > 0: also check the wall at this distance ahead of the rear axle [m]
    # (EGO_REAR_M, EGO_FRONT_M, OPP_HALF_M: defined above with the follow cap)

    # ---- DYNAMICS MODEL (2026-12-03). 'kinematic' = the bicycle model above (default, unchanged behaviour);
    # 'st' = dynamic single-track model with linear tyres that saturate at mu * load (CommonRoad ST, see
    # dynamics_st). MPPI's state stays [x, y, yaw, v] (rear axle); the ST model carries yaw rate and slip
    # angle internally. Defaults fitted to the 2026-11-30 race3 car logs (IMU yaw rate vs steering + 0.14 s,
    # MPPI driving): yaw-rate error RMS 0.13 rad/s vs 0.25 for the kinematic model and 0.19 with the gym's
    # parameters. Chosen on the conservative side of the fit (best fit: mu 0.50, Cf 6-7, Cr 9-11).
    DYN_MODEL: str = 'kinematic'   # 'kinematic', 'st' or 'st_mf' (2026-12-04: Magic Formula tyres, see below)
    ST_MU: float = 0.45            # friction coefficient (fit 0.45-0.55; < 0.45 the model predicts spins the car did not do)
    ST_C_SF: float = 6.0           # front cornering stiffness per unit load [1/rad] (lateral force = mu * C * F_z * slip)
    ST_C_SR: float = 9.0           # rear cornering stiffness per unit load [1/rad]; Cr > Cf = understeer
    ST_LF: float = 0.155           # CG -> front axle [m] (ST_LF + ST_LR should equal WB)
    ST_LR: float = 0.169           # CG -> rear axle [m]
    ST_H: float = 0.074            # CG height [m] (load transfer under acceleration)
    ST_M: float = 3.74             # mass [kg] (gym default; weigh the car)
    ST_I: float = 0.06             # yaw inertia [kg m^2] (fit 0.047-0.06 equally good; larger = slower turn-in)
    ST_V_MIN: float = 1.0          # below this speed: kinematic (the tyre equations divide by v)
    ST_TIRE_SAT: bool = True       # True: tyre force capped at mu * load (conservative); False: purely linear tyres
    ST_SUBSTEPS: int = 4           # integration sub-steps per DT (the tyre dynamics are stiff at low speed)

    # ---- NONLINEAR TYRE MODEL (2026-12-04, RoboRacer_B_est_mf), used when DYN_MODEL == 'st_mf' ----------------
    # The single-track model above, with the min-time raceline optimizer's tyre (simplified Magic Formula, as in
    # global_racetrajectory_optimization/opt_mintime_traj/src/opt_mintime.py) instead of the clipped linear
    # tyre. Same tyre numbers as params/race3.ini, so MPPI and the raceline expect the same car.
    # Shares ST_LF, ST_LR, ST_H, ST_M, ST_I, ST_V_MIN, ST_SUBSTEPS with 'st'. Left out (as the characterization
    # plan allows): drag, rolling resistance, downforce, lateral load transfer, powertrain.
    #   per axle (2 tyres at fz = axle load / 2):  F_y = D sin(C atan(B a - E (B a - atan(B a)))),
    #   D = 2 MF_MU fz (1 + EPS fz / MF_FZ0) = the axle's peak force
    #   MF_COMBINED (default off): |F_y| <= sqrt(D^2 - F_x^2), F_x = the axle's share (MF_KF_X front) of m * a.
    #   The optimizer has this friction ellipse only as a CONSTRAINT (its line never goes past it); its equations
    #   have no such coupling, so off = the optimizer's dynamics. On: with the 50/50 brake split and the load
    #   moving forward, hard braking in a corner takes relatively more grip from the rear and the model predicts
    #   the car rotating. Not validated on the car: leave off unless the car is seen to do that.
    # MF_MU and MF_B_F are the two tuning knobs. MF_MU 0.47: 12-02 race3 held peak a_y 4.6 m/s^2 (no plateau
    # seen, so possibly higher). MF_B_F 5.0: best 1-s heading prediction in corners on the race3 car logs
    # (mppi/tools/tyre_fit.py, open loop like an MPPI rollout): 12-02 0.200 rad (st 0.267, kinematic 0.487),
    # 11-30 0.096 rad (st 0.112); the 12-02 understeer-curve fit gave 3.5 (0.208 / 0.157 rad), which the
    # raceline optimizer uses (more understeer = slower hairpins = the safe side for the line).
    # B_R, C, E, EPS, FZ0: the optimizer's defaults the fits assumed; keep them unless you refit.
    MF_MU: float = 0.47            # friction: peak lateral acceleration ~ MF_MU * g
    MF_B_F: float = 5.0            # front stiffness factor: lower = softer front = more understeer
    MF_B_R: float = 10.0           # rear stiffness factor (held at 10 in the fit)
    MF_C_F: float = 2.5
    MF_C_R: float = 2.5
    MF_E_F: float = 1.0
    MF_E_R: float = 1.0
    MF_EPS_F: float = -0.1         # load dependence of D
    MF_EPS_R: float = -0.1
    MF_FZ0: float = 39.24          # [N] nominal load of the eps term (the optimizer's value)
    MF_COMBINED: bool = False      # friction ellipse with the longitudinal force (see above; not validated)
    MF_KF_X: float = 0.5           # front share of drive and brake force (4x4, motor braking)
    MF_FAST: bool = True           # small-angle slip + polynomial Magic Formula (~2-4x faster, ~2 cm); False = exact

    # ---- OPPONENT COST MODE (2026-12-04). Where the opponent positions in the opponent cost come from:
    #   'predicted' : the opponent_predictor node's paths (/opponents/predicted_path_i), time-aligned with the
    #                 plan (step k vs predicted step k). The behaviour before 2026-12-04 (default).
    #   'static'    : opponent_cost_static. The opponent's current position from the detector
    #                 (/opponents/detection_odom_i), no time alignment: every plan point is costed against
    #                 where the opponent is now (a fixed bubble).
    #   'kinematic' : opponent_cost_kinematic with predict_opponent_kinematic. Detector position + a
    #                 velocity estimated from successive detections; constant-velocity prediction over
    #                 OPP_KIN_STEPS steps of DT (from the plan's start time, i.e. including delay_comp), costed
    #                 time-aligned: plan step k vs predicted step k (after the last predicted step: OPP_KIN_AFTER).
    # All modes use the same bubble as before: OPP_BODY / OPP_BODY_R / OPPONENT_BUBBLE / CAR_RADIUS, weighted
    # by OPPONENT_AVOIDANCE_PENALTY. The follow cap and the d-weight ramp read the same opponent positions.
    OPP_COST_MODE: str = 'predicted'   # 'predicted', 'static' or 'kinematic'
    OPP_KIN_STEPS: int = 4             # kinematic: predicted steps of DT (4 x 0.1 s = 0.4 s ahead)
    OPP_KIN_STEPS_CORNER: int = 0      # 2026-12-05 'cv'/'ctrv': steps when the opponent is cornering; OPP_KIN_STEPS is
                                       # then the straight value. Blended on the sharpest raceline curvature over the
                                       # stretch it will drive in the straight window: |kappa| <= OPP_KIN_KAPPA_STRAIGHT
                                       # -> OPP_KIN_STEPS, >= OPP_KIN_KAPPA_CORNER -> this, linear between. 0 = off.
    OPP_KIN_KAPPA_STRAIGHT: float = 0.1  # [1/m] (radius 10 m) at or below: straight
    OPP_KIN_KAPPA_CORNER: float = 0.3    # [1/m] (radius 3.3 m) at or above: corner
    OPP_KIN_AFTER: str = 'hold'        # kinematic, plan steps after OPP_KIN_STEPS: 'hold' = the opponent stays at its
                                       # last predicted position (conservative; also costs following it at equal speed),
                                       # 'drop' = no opponent cost after the short prediction
    OPP_KIN_STATIC_HOLD: bool = False  # 2026-12-05 static/kinematic: the opponent predictor's static-object hold
                                       # (perception_utils.update_static_hold, same static_hold_time / static_hold_radius
                                       # from the config file's opponent_predictor section): an object that stays within
                                       # static_hold_radius of one spot for static_hold_time is held at the spot where it
                                       # was last seen for the WHOLE horizon (never dropped); it goes back to the moving
                                       # model as soon as it leaves that radius. False = off (unchanged behaviour).
                                       # Car 2026-12-05_15-53-29: with plain 'drop' a parked car entered the cost only
                                       # ~2 m ahead at 3 m/s.
    OPP_KIN_STATIC_TIMEOUT: float = 3.5  # static hold: keep a held object this long after its last detection [s]
                                       # (= predicted mode: predictor stale_timeout 1.5 s + MPPI opponent_timeout 2.0 s)
    OPP_KIN_FIT_WINDOW: float = 0.6    # kinematic: position, velocity and turn rate from a least-squares quadratic fit
                                       # through the detections of the last OPP_KIN_FIT_WINDOW s (denoises the LiDAR jitter;
                                       # 0.6 s beat step-to-step differences on straights, sweepers and the hairpin)
    OPP_KIN_FIT_MIN_POINTS: int = 4    # kinematic: fewer detections in the window: straight line, no turn rate
    OPP_KIN_VMAX: float = 6.0          # kinematic: cap on the estimated opponent speed [m/s] (detection noise)
    OPP_KIN_MODEL: str = 'cv'          # kinematic motion model: 'cv' = constant velocity (straight line),
                                       # 'ctrv' = constant speed and turn rate (arc; follows the opponent through corners)
                                       # 'track' (2026-12-05) = along the raceline at its measured along-track speed,
                                       # keeping its current left/right offset from the raceline, over the whole
                                       # horizon; its cost fades out with time (OPP_FADE_START/END). OPP_KIN_STEPS
                                       # and OPP_KIN_AFTER are not used by 'track'.
    OPP_FADE_START: float = 0.5        # 'track': a moving opponent's cost counts fully up to this time into the plan [s]
    OPP_FADE_END: float = 1.5          # 'track': ... then fades linearly to 0 at this time (parked objects never fade)
    OPP_TRACK_D_WINDOW: float = 0.3    # 'track': its offset from the raceline from the detections of the last [s]
                                       # (OPP_TRACK_D_DECAY 0: their mean, held; > 0: a line fit = offset now + sideways
                                       # speed). At most OPP_KIN_FIT_WINDOW (the history kept).
    OPP_TRACK_D_DECAY: float = 0.0     # 2026-12-05 'track' lane-change term: the opponent keeps moving sideways at its
                                       # measured sideways speed, fading out with this time constant [s]:
                                       # d(t) = d_now + v_d * T * (1 - exp(-t / T)), so at most v_d * T further.
                                       # 0 = off (offset held, the mean over OPP_TRACK_D_WINDOW).
    OPP_TRACK_D_MAX: float = 1.0       # 'track' with OPP_TRACK_D_DECAY > 0: predicted offset capped at +-this [m]
    OPP_BUBBLE_GROW: bool = False      # 2026-12-05 GPU COPY, OPP_COST_MODE 'kinematic' only. False: fixed round bubble
                                       # (as before). True: a MOVING opponent's bubble widens SIDEWAYS (perpendicular
                                       # to its predicted direction of travel) the further ahead in time the plan step
                                       # is: + min(RATE * t, MAX) [m]; front/back unchanged. Parked / absent opponents
                                       # (prediction not moving) keep the fixed bubble. Why: car run 2026-12-05_20-34-13
                                       # contact at 41.6 s (opponent swung 0.5 m sideways in 0.4 s at a corner exit);
                                       # over 1,900 moving-opponent detections the sideways error of the best
                                       # prediction ('track', offset held) is 0.42 m (p90) at 0.5 s and 0.61 m at 1 s.
    OPP_BUBBLE_GROW_RATE: float = 0.4  # OPP_BUBBLE_GROW: sideways widening per second of prediction [m/s]
    OPP_BUBBLE_GROW_MAX: float = 0.4   # OPP_BUBBLE_GROW: cap on the widening [m] (0.4: a pass still fits in ~92% of
                                       # the opponent positions seen on race3_final; 0.6: ~80%)
    OPP_KIN_YAWRATE_MAX: float = 2.0   # ctrv: cap on the estimated turn rate [rad/s] (~ speed / tightest corner radius)
    OPP_KIN_YAWRATE_VMIN: float = 0.3  # ctrv: below this speed the heading is meaningless: no turn rate (straight line)
    OPP_RAW_TIMEOUT: float = 0.3       # static/kinematic: ignore a detection older than this [s]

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
    if cfg.STEER_GAIN_K > 0.0:   # HOUSTON NIGHT: speed-dependent steering gain (understeer)
        theta_next = theta_next / (1.0 + cfg.STEER_GAIN_K * x[3] ** 2)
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


# ---- DYNAMIC SINGLE-TRACK MODEL (2026-12-03), used when cfg.DYN_MODEL == 'st' ----------------------------
# State z = [x_r, y_r, yaw, v, r, beta]: rear-axle position (as everywhere in MPPI), heading, speed,
# yaw rate r and slip angle beta at the CG. Input u = [a, delta] as in the kinematic model (MPPI commands
# the steering angle; the 0.14 s steering delay is handled by delay_comp, not here).
# Tyres: slip angles  alpha_f = delta - beta - LF*r/v,  alpha_r = -beta + LR*r/v
#        axle loads   Fz_f = m (g LR - a h) / L,  Fz_r = m (g LF + a h) / L   (load transfer under accel)
#        lateral force F = mu * Fz * clip(C * alpha, -1, 1)   (linear, saturating at mu * Fz if ST_TIRE_SAT)
# Motion: I r' = LF F_f - LR F_r;  m v (beta' + r) = F_f + F_r;  CG moves along yaw + beta.
# Steady state: r = v tan(delta) / (L (1 + K v^2)), K = (1/C_SF - 1/C_SR) / (L mu g)  (understeer).

def dynamics_st(z, u, cfg):
    """Time derivative of the single-track state z = [x_r, y_r, yaw, v, r, beta] (see the block above)."""
    g = 9.81
    lf, lr = cfg.ST_LF, cfg.ST_LR
    L = lf + lr
    yaw, v, r, beta = z[2], z[3], z[4], z[5]
    a, delta = u[0], u[1]
    vs = jnp.maximum(v, cfg.ST_V_MIN)                      # the tyre terms divide by v
    fz_f = cfg.ST_M * (g * lr - a * cfg.ST_H) / L
    fz_r = cfg.ST_M * (g * lf + a * cfg.ST_H) / L
    y_f = cfg.ST_C_SF * (delta - beta - lf * r / vs)
    y_r = cfg.ST_C_SR * (-beta + lr * r / vs)
    if cfg.ST_TIRE_SAT:
        y_f = jnp.clip(y_f, -1.0, 1.0)
        y_r = jnp.clip(y_r, -1.0, 1.0)
    f_f = cfg.ST_MU * fz_f * y_f
    f_r = cfg.ST_MU * fz_r * y_r
    r_dot_dyn = (lf * f_f - lr * f_r) / cfg.ST_I
    beta_dot_dyn = (f_f + f_r) / (cfg.ST_M * vs) - r
    # below ST_V_MIN: relax yaw rate and slip to the kinematic values (time constant DT)
    r_kin = v * jnp.tan(delta) / L
    beta_kin = jnp.arctan(lr * jnp.tan(delta) / L)
    low = v < cfg.ST_V_MIN
    r_dot = jnp.where(low, (r_kin - r) / cfg.DT, r_dot_dyn)
    beta_dot = jnp.where(low, (beta_kin - beta) / cfg.DT, beta_dot_dyn)
    # rear-axle velocity = CG velocity minus the rotation r around the CG, lever LR
    x_dot = v * jnp.cos(yaw + beta) + lr * r * jnp.sin(yaw)
    y_dot = v * jnp.sin(yaw + beta) - lr * r * jnp.cos(yaw)
    return jnp.array([x_dot, y_dot, r, a, r_dot, beta_dot])


def step_st(z, u, cfg):
    """One DT of the single-track model in ST_SUBSTEPS sub-steps (RK4 or Euler as cfg.INTEGRATOR)."""
    h = cfg.DT / cfg.ST_SUBSTEPS
    for _ in range(cfg.ST_SUBSTEPS):
        if cfg.INTEGRATOR == "rk4":
            k1 = dynamics_st(z, u, cfg)
            k2 = dynamics_st(z + 0.5 * h * k1, u, cfg)
            k3 = dynamics_st(z + 0.5 * h * k2, u, cfg)
            k4 = dynamics_st(z + h * k3, u, cfg)
            z = z + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        else:
            z = z + h * dynamics_st(z, u, cfg)
        z = z.at[3].set(jnp.clip(z[3], cfg.MIN_SPEED, cfg.MAX_SPEED))
    return z


def st_initial_state(x0, u0, cfg, r0=None):
    """[x0, r, beta] with r and beta at their steady-state values for the first command (no yaw-rate
    measurement is used: the car's pose comes from the particle filter)."""
    g = 9.81
    lf, lr = cfg.ST_LF, cfg.ST_LR
    L = lf + lr
    v, delta = x0[3], u0[1]
    vs = jnp.maximum(v, cfg.ST_V_MIN)
    k_us = (1.0 / cfg.ST_C_SF - 1.0 / cfg.ST_C_SR) / (L * cfg.ST_MU * g)
    r_ss = v * jnp.tan(delta) / (L * (1.0 + k_us * v ** 2))
    r_ss = jnp.clip(r_ss, -cfg.ST_MU * g / vs, cfg.ST_MU * g / vs)  # lateral acceleration <= mu g
    if r0 is not None:   # 2026-12-06 option A: start from the measured yaw rate (NODE_YAW_RATE_INIT 'measured')
        r_ss = jnp.asarray(r0, dtype=x0.dtype)
    beta_ss = lr * r_ss / vs - vs * r_ss / (cfg.ST_MU * g * cfg.ST_C_SR)
    low = v < cfg.ST_V_MIN
    r0 = jnp.where(low, v * jnp.tan(delta) / L, r_ss)
    beta0 = jnp.where(low, jnp.arctan(lr * jnp.tan(delta) / L), beta_ss)
    return jnp.concatenate([x0, jnp.stack([r0, beta0]).astype(x0.dtype)])


def simulate_st(x0, U, cfg, r0=None):
    """simulate() for the single-track model: same inputs and output ([x, y, yaw, v] per step)."""
    def f(z, u):
        z_next = step_st(z, u, cfg)
        return z_next, z_next[:4]

    _, trajectories = jax.lax.scan(f, st_initial_state(x0, U[0], cfg, r0), U)
    return jnp.vstack((x0, trajectories))


# ---- NONLINEAR TYRE MODEL (2026-12-04), used when cfg.DYN_MODEL == 'st_mf' ----------------------------------
# Same state, inputs, positions and low-speed blend as the 'st' model above (whose code is unchanged). What
# differs: the Magic Formula axle force, the longitudinal-force terms of the optimizer's single-track equations
# (the front F_x turns with the wheel), optionally the friction ellipse (MF_COMBINED), and the slip angles:
#   MF_FAST false: exactly as opt_mintime.py (atan slip angles, exact rotations, exact Magic Formula)
#   MF_FAST true (default): small-angle slip angles and side slip (as the 'st' model), and the Magic Formula
#     as an odd polynomial in t = x / sqrt(1 + x^2), fitted once (numpy, when the step compiles) to the
#     configured C, E; if that fit is worse than 1 % of the peak below x = B alpha = 3, the exact formula is
#     used. Same rollouts within ~2 cm (p99, 2 s) as the exact model, about 2-4x less compute.
# Compute: the steering trig is done once per step (not in every RK4 stage), and the axle forces go through
# an optimization_barrier, because XLA otherwise recomputes them in every expression that uses them
# (measured: 2x the cost). This changes no math.

_barrier = getattr(jax.lax, 'optimization_barrier', lambda x: x)   # older JAX: no barrier (only slower)


@functools.lru_cache(maxsize=None)
def mf_shape_poly(C, E, deg=15):
    """Coefficients a_k of sum a_k t^(2k+1), t = x / sqrt(1 + x^2), fitted to sin(C atan(x - E (x - atan x))),
    and the fit's max error for 0 <= x <= 3 (in units of the peak). numpy, run at trace time."""
    xx = np.concatenate([np.linspace(0.0, 3.0, 3000), np.linspace(3.0, 200.0, 3000)])
    tt = xx / np.sqrt(1.0 + xx * xx)
    shape = lambda x: np.sin(C * np.arctan(x - E * (x - np.arctan(x))))
    ww = np.where(xx < 4.0, 1.0, 0.3)
    A = np.stack([tt ** (2 * k + 1) for k in range((deg + 1) // 2)], 1)
    coef = np.linalg.lstsq(A * ww[:, None], shape(xx) * ww, rcond=None)[0]
    xc = np.linspace(0.0, 3.0, 3001)
    tc = xc / np.sqrt(1.0 + xc * xc)
    err = float(np.abs(np.stack([tc ** (2 * k + 1) for k in range(len(coef))], 1) @ coef - shape(xc)).max())
    return tuple(float(c) for c in coef), err


def _mf_shape(x, C, E, fast):
    """sin(C atan(x - E (x - atan x))): the polynomial fit if fast and good enough, else exact."""
    if fast:
        coef, err = mf_shape_poly(float(C), float(E))
        if err <= 0.01:
            t = x * jax.lax.rsqrt(1.0 + x * x)
            t2 = t * t
            acc = coef[-1]
            for c in coef[-2::-1]:
                acc = acc * t2 + c
            return t * acc
    return jnp.sin(C * jnp.arctan(x - E * (x - jnp.arctan(x))))


def mf_input(U, cfg):
    """Extended input per step [a, delta, cos delta, sin delta, tan(delta) / L, kinematic slip], last axis.
    Works for one input (2,) or a sequence (H, 2)."""
    L = cfg.ST_LF + cfg.ST_LR
    a, d = U[..., 0], U[..., 1]
    td = jnp.tan(d)
    return jnp.stack([a, d, jnp.cos(d), jnp.sin(d), td / L, jnp.arctan(cfg.ST_LR * td / L)], axis=-1)


def mf_forces(z, ue, cfg):
    """Axle forces of the 'st_mf' model at state z, extended input ue (mf_input):
    lateral front / rear, longitudinal front / rear [N], and cos / sin of the side slip used."""
    g = 9.81
    lf, lr = cfg.ST_LF, cfg.ST_LR
    L = lf + lr
    m = cfg.ST_M
    v, r, beta = z[3], z[4], z[5]
    a, delta = ue[0], ue[1]
    vs = jnp.maximum(v, cfg.ST_V_MIN)                      # the slip angles divide by v
    fz_f = m * (g * lr - a * cfg.ST_H) / L                 # axle loads with longitudinal load transfer
    fz_r = m * (g * lf + a * cfg.ST_H) / L
    if cfg.MF_FAST:                                        # small angles, as 'st'
        cb, sb = 1.0, beta
        alpha_f = delta - beta - lf * r / vs
        alpha_r = -beta + lr * r / vs
    else:                                                  # opt_mintime.py
        cb, sb = jnp.cos(beta), jnp.sin(beta)
        vx, vy = vs * cb, vs * sb
        alpha_f = delta - jnp.arctan2(vy + lf * r, vx)
        alpha_r = jnp.arctan2(lr * r - vy, vx)
    fzw_f, fzw_r = 0.5 * fz_f, 0.5 * fz_r                  # 2 tyres per axle
    d_f = 2.0 * cfg.MF_MU * fzw_f * (1.0 + cfg.MF_EPS_F * fzw_f / cfg.MF_FZ0)   # peak force of each axle
    d_r = 2.0 * cfg.MF_MU * fzw_r * (1.0 + cfg.MF_EPS_R * fzw_r / cfg.MF_FZ0)
    f_f = d_f * _mf_shape(cfg.MF_B_F * alpha_f, cfg.MF_C_F, cfg.MF_E_F, cfg.MF_FAST)
    f_r = d_r * _mf_shape(cfg.MF_B_R * alpha_r, cfg.MF_C_R, cfg.MF_E_R, cfg.MF_FAST)
    fx_f = cfg.MF_KF_X * m * a                             # longitudinal force per axle (the speed loop makes a)
    fx_r = (1.0 - cfg.MF_KF_X) * m * a
    if cfg.MF_COMBINED:                                    # friction ellipse; keep >= 5 % of D so it never hits 0
        cap_f = jnp.sqrt(jnp.maximum(d_f ** 2 - fx_f ** 2, (0.05 * d_f) ** 2))
        cap_r = jnp.sqrt(jnp.maximum(d_r ** 2 - fx_r ** 2, (0.05 * d_r) ** 2))
        f_f = jnp.clip(f_f, -cap_f, cap_f)
        f_r = jnp.clip(f_r, -cap_r, cap_r)
    f_f, f_r = _barrier((f_f, f_r))
    return f_f, f_r, fx_f, fx_r, cb, sb


def dynamics_st_mf(z, ue, cfg):
    """Time derivative of z = [x_r, y_r, yaw, v, r, beta] with the Magic Formula tyres (see the block above).
    ue: the extended input of mf_input (the steering trig is computed once per step there)."""
    lr, lf = cfg.ST_LR, cfg.ST_LF
    m = cfg.ST_M
    yaw, v, r, beta = z[2], z[3], z[4], z[5]
    a, cd, sd, tan_over_L, beta_kin = ue[0], ue[2], ue[3], ue[4], ue[5]
    vs = jnp.maximum(v, cfg.ST_V_MIN)
    f_f, f_r, fx_f, fx_r, cb, sb = mf_forces(z, ue, cfg)
    c_db = cd * cb + sd * sb                               # cos(delta - beta)
    s_db = sd * cb - cd * sb                               # sin(delta - beta)
    r_dot_dyn = (lf * (f_f * cd + fx_f * sd) - lr * f_r) / cfg.ST_I
    beta_dot_dyn = (f_f * c_db + f_r * cb + fx_f * s_db - fx_r * sb) / (m * vs) - r
    # below ST_V_MIN: relax yaw rate and slip to the kinematic values (time constant DT), as in 'st'
    low = v < cfg.ST_V_MIN
    r_dot = jnp.where(low, (v * tan_over_L - r) / cfg.DT, r_dot_dyn)
    beta_dot = jnp.where(low, (beta_kin - beta) / cfg.DT, beta_dot_dyn)
    x_dot = v * jnp.cos(yaw + beta) + lr * r * jnp.sin(yaw)
    y_dot = v * jnp.sin(yaw + beta) - lr * r * jnp.cos(yaw)
    return jnp.array([x_dot, y_dot, r, a, r_dot, beta_dot])


def step_st_mf(z, ue, cfg):
    """One DT of the 'st_mf' model in ST_SUBSTEPS sub-steps (RK4 or Euler as cfg.INTEGRATOR); ue = mf_input(u)."""
    h = cfg.DT / cfg.ST_SUBSTEPS
    for _ in range(cfg.ST_SUBSTEPS):
        if cfg.INTEGRATOR == "rk4":
            k1 = dynamics_st_mf(z, ue, cfg)
            k2 = dynamics_st_mf(z + 0.5 * h * k1, ue, cfg)
            k3 = dynamics_st_mf(z + 0.5 * h * k2, ue, cfg)
            k4 = dynamics_st_mf(z + h * k3, ue, cfg)
            z = z + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        else:
            z = z + h * dynamics_st_mf(z, ue, cfg)
        z = z.at[3].set(jnp.clip(z[3], cfg.MIN_SPEED, cfg.MAX_SPEED))
    return z


def mf_small_slip(cfg):
    """Per-unit-load cornering stiffness [1/rad] of the front and rear axle at zero slip, and the peak
    lateral acceleration [m/s^2], of the 'st_mf' tyres at static load (for the steady-state start)."""
    g = 9.81
    L = cfg.ST_LF + cfg.ST_LR
    fzw_f = 0.5 * cfg.ST_M * g * cfg.ST_LR / L
    fzw_r = 0.5 * cfg.ST_M * g * cfg.ST_LF / L
    kf = 1.0 + cfg.MF_EPS_F * fzw_f / cfg.MF_FZ0
    kr = 1.0 + cfg.MF_EPS_R * fzw_r / cfg.MF_FZ0
    c_f = cfg.MF_MU * kf * cfg.MF_B_F * cfg.MF_C_F
    c_r = cfg.MF_MU * kr * cfg.MF_B_R * cfg.MF_C_R
    return c_f, c_r, cfg.MF_MU * g * min(kf, kr)


def st_mf_initial_state(x0, u0, cfg, r0=None):
    """As st_initial_state, with the small-slip stiffness of the Magic Formula tyres. r0 (GPU branch,
    NODE_YAW_RATE_INIT 'measured'): start from this measured yaw rate instead of the steady-state guess."""
    g = 9.81
    lf, lr = cfg.ST_LF, cfg.ST_LR
    L = lf + lr
    c_f, c_r, ay_max = mf_small_slip(cfg)
    v, delta = x0[3], u0[1]
    vs = jnp.maximum(v, cfg.ST_V_MIN)
    k_us = (1.0 / c_f - 1.0 / c_r) / (L * g)
    r_ss = v * jnp.tan(delta) / (L * (1.0 + k_us * v ** 2))
    r_ss = jnp.clip(r_ss, -ay_max / vs, ay_max / vs)      # lateral acceleration <= the tyres' peak
    if r0 is not None:   # NODE_YAW_RATE_INIT 'measured', as st_initial_state
        r_ss = jnp.asarray(r0, dtype=x0.dtype)
    beta_ss = lr * r_ss / vs - vs * r_ss / (g * c_r)
    low = v < cfg.ST_V_MIN
    r0 = jnp.where(low, v * jnp.tan(delta) / L, r_ss)
    beta0 = jnp.where(low, jnp.arctan(lr * jnp.tan(delta) / L), beta_ss)
    return jnp.concatenate([x0, jnp.stack([r0, beta0]).astype(x0.dtype)])


def simulate_st_mf(x0, U, cfg, r0=None):
    """simulate() for the 'st_mf' model: same inputs and output ([x, y, yaw, v] per step)."""
    def f(z, ue):
        z_next = step_st_mf(z, ue, cfg)
        return z_next, z_next[:4]

    _, trajectories = jax.lax.scan(f, st_mf_initial_state(x0, U[0], cfg, r0), mf_input(U, cfg))
    return jnp.vstack((x0, trajectories))


DYN_MODELS = ('kinematic', 'st', 'st_mf')


def simulate(x0, U, cfg, r0=None):
    """
    Simulate one control sequence from x0
    :param x0: initial state, shape (NX,)
    :param U: control sequence u_0 ... u_{H-1}, shape (H, NU)
    :return: states x_0 ... x_H, shape (H+1, NX), starting with x0
    """
    if cfg.DYN_MODEL == 'st':   # 2026-12-03: dynamic single-track model (see dynamics_st)
        return simulate_st(x0, U, cfg, r0)
    if cfg.DYN_MODEL == 'st_mf':   # 2026-12-04: single-track model with the Magic Formula tyres
        return simulate_st_mf(x0, U, cfg, r0)
    if cfg.DYN_MODEL != 'kinematic':
        raise ValueError(f"DYN_MODEL must be one of {DYN_MODELS}, got {cfg.DYN_MODEL!r}")

    def f(x, u):
        x_next = step(x, u, cfg)
        return x_next, x_next

    _, trajectories = jax.lax.scan(f, x0, U)
    return jnp.vstack((x0, trajectories))


# car: compiled once. Called outside jit, simulate's lax.scan was re-traced and re-compiled on every
# pose (~250 ms of a ~300 ms callback on the Jetson CPU, measured 2026-11-24). Same result.
simulate_jit = jax.jit(simulate, static_argnames=("cfg",))


def rollout(x0, U, cfg, r0=None):
    """
    Simulate all T sampled control sequences from x0, in parallel
    :param x0: initial state, shape (NX,)
    :param U: sampled control sequences, shape (T, H, NU)
    :return: states, shape (T, H+1, NX)
    """

    rollout_batched = jax.vmap(simulate,in_axes=(None,0,None,None))
    rollout_trajectories = rollout_batched(x0,U,cfg,r0)


    return rollout_trajectories


def cost(X, U, ref, cfg, opponent_xy_0,opponent_xy_1,opponent_xy_2, wall_env,
         debug=False, return_components=False, w_d=None, opp_w=None):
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
            out = clearance_violation ** 2
            if cfg.FRONT_WALL > 0.0:   # HOUSTON NIGHT: also the front of the car
                fx = X[1:, 0] + cfg.FRONT_WALL * jnp.cos(X[1:, 2])
                fy = X[1:, 1] + cfg.FRONT_WALL * jnp.sin(X[1:, 2])
                fd = wall_env.sample_wall_distance(jnp.stack([fx, fy], axis=1))
                out = out + jnp.maximum(cfg.CAR_RADIUS + cfg.WALL_BUBBLE - fd, 0.0) ** 2
            return out

    
    def opponent_avoidance(X, opponent_xy_0,opponent_xy_1,opponent_xy_2,cfg):
        """
        Lazy Implementation. Does not use Gaussians - Needs Updates
        """

        ego_xy = X[1:, :2]
        if cfg.OPP_BODY:   # night 2: the bumpers touch long before the rear axle gets within 0.46 m of the opponent
            head = jnp.stack([jnp.cos(X[1:, 2]), jnp.sin(X[1:, 2])], axis=1)
            pts = [ego_xy + head * off for off in (0.0, 0.21, 0.42)]
            thr = cfg.OPP_BODY_R + cfg.OPPONENT_BUBBLE
            total = jnp.zeros(ego_xy.shape[0])
            for o in (opponent_xy_0, opponent_xy_1, opponent_xy_2):
                dmin = jnp.min(jnp.stack([jnp.linalg.norm(q - o, axis=1) for q in pts]), axis=0)
                total = total + jnp.maximum(thr - dmin, 0.0) ** 2
            return total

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

    # ---- 2026-12-04: opponent cost modes (cfg.OPP_COST_MODE, see MPPIConfig) ----------------------------------
    def _ego_points_and_threshold(X):
        """The ego points checked against an opponent and the bubble radius, as in opponent_avoidance:
        with OPP_BODY the rear axle, middle and front (radius OPP_BODY_R + OPPONENT_BUBBLE), else the rear
        axle only (CAR_RADIUS + OPPONENT_BUBBLE). Each point array: plan steps 1..H, shape (H, 2)."""
        ego_xy = X[1:, :2]
        if cfg.OPP_BODY:
            head = jnp.stack([jnp.cos(X[1:, 2]), jnp.sin(X[1:, 2])], axis=1)
            return [ego_xy + head * off for off in (0.0, 0.21, 0.42)], cfg.OPP_BODY_R + cfg.OPPONENT_BUBBLE
        return [ego_xy], cfg.CAR_RADIUS + cfg.OPPONENT_BUBBLE

    def opponent_cost_static(X, opponent_xy_0, opponent_xy_1, opponent_xy_2):
        """'static': every plan point against each opponent's CURRENT position (row 0), no time alignment.
        Cost per plan step = sum over opponents of max(0, bubble - distance)^2."""
        pts, thr = _ego_points_and_threshold(X)
        total = jnp.zeros(X.shape[0] - 1)
        for o in (opponent_xy_0, opponent_xy_1, opponent_xy_2):
            here = o[0]                                                     # current position, shape (2,)
            dmin = jnp.min(jnp.stack([jnp.linalg.norm(q - here, axis=1) for q in pts]), axis=0)
            total = total + jnp.maximum(thr - dmin, 0.0) ** 2
        return total

    def opponent_cost_kinematic(X, opponent_xy_0, opponent_xy_1, opponent_xy_2):
        """'kinematic': time-aligned against the constant-velocity prediction (predict_opponent_kinematic:
        row k = the opponent at plan step k + 1; after OPP_KIN_STEPS held there or parked far away, OPP_KIN_AFTER).
        Plan step k vs predicted step k. 2026-12-05: opp_w (3, H), only with OPP_KIN_MODEL 'track' = the weight of
        each opponent at each step (the fade); None = every step counts fully (unchanged)."""
        pts, thr = _ego_points_and_threshold(X)
        total = jnp.zeros(X.shape[0] - 1)
        if cfg.OPP_BUBBLE_GROW:   # 2026-12-05: sideways-growing bubble (see MPPIConfig.OPP_BUBBLE_GROW)
            n = X.shape[0] - 1
            grow = jnp.minimum(cfg.OPP_BUBBLE_GROW_RATE * (jnp.arange(n) + 1) * cfg.DT, cfg.OPP_BUBBLE_GROW_MAX)
        for i, o in enumerate((opponent_xy_0, opponent_xy_1, opponent_xy_2)):
            if cfg.OPP_BUBBLE_GROW:
                # direction of travel at each row: backward difference (row 0: forward), so the row before a
                # 'drop' jump to (1000, 1000) keeps its real direction
                step = jnp.concatenate([o[1:2] - o[0:1], o[1:] - o[:-1]], axis=0)          # (H, 2)
                slen = jnp.linalg.norm(step, axis=1)
                moving = (slen > 0.3 * cfg.DT) & (slen < 2.0 * cfg.OPP_KIN_VMAX * cfg.DT)  # > 0.3 m/s, not a jump
                tan = step / jnp.maximum(slen, 1e-6)[:, None]
                scale = thr / (thr + jnp.where(moving, grow, 0.0))                        # 1 = round bubble
                def _dist(q):   # ellipse: along-track distance as is, sideways distance shrunk by scale
                    r = q - o
                    along = r[:, 0] * tan[:, 0] + r[:, 1] * tan[:, 1]
                    side = r[:, 0] * tan[:, 1] - r[:, 1] * tan[:, 0]
                    return jnp.where(moving, jnp.sqrt(along ** 2 + (side * scale) ** 2), jnp.linalg.norm(r, axis=1))
                d = jnp.stack([_dist(q) for q in pts])
            else:
                d = jnp.stack([jnp.linalg.norm(q - o, axis=1) for q in pts])  # step k vs row k
            c = jnp.maximum(thr - jnp.min(d, axis=0), 0.0) ** 2
            total = total + (c if opp_w is None else c * opp_w[i])
        return total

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

    if cfg.OPP_COST_MODE == 'static':          # 2026-12-04: current positions, no time alignment
        opponent_cost = opponent_cost_static(X, opponent_xy_0, opponent_xy_1, opponent_xy_2) * cfg.OPPONENT_AVOIDANCE_PENALTY
    elif cfg.OPP_COST_MODE == 'kinematic':     # 2026-12-04: own short constant-velocity prediction
        opponent_cost = opponent_cost_kinematic(X, opponent_xy_0, opponent_xy_1, opponent_xy_2) * cfg.OPPONENT_AVOIDANCE_PENALTY
    else:                                      # 'predicted': the predictor node's paths (unchanged)
        opponent_cost = opponent_avoidance(X, opponent_xy_0,opponent_xy_1,opponent_xy_2,cfg) * cfg.OPPONENT_AVOIDANCE_PENALTY

    wall_cost = wall_avoidance(X,wall_env,cfg) * cfg.WALL_AVOIDANCE_PENALTY

    accel_cost = accelleration_delta(U) * cfg.ACCELLERATION_PENALTY

    steering_cost = steering_angle_delta(U) * cfg.STEERING_ANGLE_PENALTY

    velocity_cost = velocity_error(X, ref) * cfg.VELOCITY_PENALTY

    progress_cost = -progress_around_track(X, ref) * cfg.PROGRESS_PENALTY / cfg.H

    if cfg.AY_PENALTY > 0.0:   # HOUSTON NIGHT: kinematic lateral acceleration above AY_MAX
        ay = X[:-1, 3] ** 2 * jnp.tan(U[:, 1]) / cfg.WB
        if cfg.STEER_GAIN_K > 0.0:
            ay = ay / (1.0 + cfg.STEER_GAIN_K * X[:-1, 3] ** 2)
        progress_cost = progress_cost + cfg.AY_PENALTY * jnp.maximum(jnp.abs(ay) - cfg.AY_MAX, 0.0) ** 2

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
def mppi_step(key, U, x0, ref, cfg, opponent_xy_0,opponent_xy_1,opponent_xy_2, wall_env, w_d, kappa_ref=None,
              opp_w=None, r0=None):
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
    
    if kappa_ref is None:
        kappa_ref = jnp.zeros(cfg.H, dtype=jnp.float32)
    akap = jnp.abs(kappa_ref)
    if cfg.STEER_STD_KAPPA > 0.0 or cfg.STEER_NOISE_CORR > 0.0 or cfg.ACCEL_NOISE_CORR > 0.0:   # HOUSTON NIGHT sampler options
        unit = jax.random.normal(key, shape=(cfg.T, cfg.H, cfg.NU))
        def _ar1(r):   # AR(1) along the horizon: x_k = r x_(k-1) + sqrt(1-r^2) e_k (same marginal std)
            kk = np.arange(cfg.H)
            M = np.where(kk[:, None] >= kk[None, :], r ** (kk[:, None] - kk[None, :]).clip(0), 0.0) * np.sqrt(1 - r * r)
            M[:, 0] = r ** kk
            return jnp.asarray(M.T, dtype=jnp.float32)
        if cfg.STEER_NOISE_CORR > 0.0:
            unit = unit.at[:, :, 1].set(unit[:, :, 1] @ _ar1(cfg.STEER_NOISE_CORR))
        if cfg.ACCEL_NOISE_CORR > 0.0:
            unit = unit.at[:, :, 0].set(unit[:, :, 0] @ _ar1(cfg.ACCEL_NOISE_CORR))
        std_steer = jnp.minimum(cfg.U_STD[1] + cfg.STEER_STD_KAPPA * akap, cfg.STEER_STD_MAX)
        std = jnp.stack([jnp.full(cfg.H, cfg.U_STD[0]), std_steer], axis=1)        # (H, 2)
        noise_samples = unit * std[None]
    else:
        noise_samples= jax.random.normal(key,shape=(cfg.T,cfg.H,cfg.NU)) * jnp.array(cfg.U_STD)
    if cfg.STEER_MEAN_FF > 0.0:     # HOUSTON NIGHT: sampling mean toward the raceline feed-forward steer
        ff = jnp.clip(jnp.arctan(cfg.WB * kappa_ref), -cfg.MAX_STEER, cfg.MAX_STEER)
        U = U.at[:, 1].set((1.0 - cfg.STEER_MEAN_FF) * U[:, 1] + cfg.STEER_MEAN_FF * ff)

    """ Set samples"""

    U_min = jnp.array([cfg.MIN_ACCEL,-cfg.MAX_STEER])
    U_max = jnp.array([cfg.MAX_ACCEL,cfg.MAX_STEER])

    sampled_controls = jnp.clip(U[None, :, :] + noise_samples,jnp.array(U_min),jnp.array(U_max))
    if cfg.N_STRUCT > 0:   # HOUSTON NIGHT: constant-steering samples (accel = the mean's)
        st_const = jnp.linspace(-cfg.MAX_STEER, cfg.MAX_STEER, cfg.N_STRUCT)
        struct = jnp.stack([jnp.broadcast_to(U[None, :, 0], (cfg.N_STRUCT, cfg.H)),
                            jnp.broadcast_to(st_const[:, None], (cfg.N_STRUCT, cfg.H))], axis=2)
        sampled_controls = sampled_controls.at[:cfg.N_STRUCT].set(struct)
    # TODO 2. Simulate: roll out all T sequences from x0

    all_trajectories = rollout(x0, sampled_controls, cfg, r0)

    # TODO 3. Score: the cost of each step of each sample, c of shape (T, H)
    #         (vectorize cost() with jax.vmap), then the cost-to-go
    #         S[k, t] = c[k, t] + ... + c[k, H-1] (cumsum of the reversed steps)

    # w_d (FRENET_PLAN step 6): the d weight for this callback, the same for every sample
    cost_vectorized = jax.vmap(lambda Xk, Uk: cost(Xk, Uk, ref, cfg, opponent_xy_0, opponent_xy_1,
                                                   opponent_xy_2, wall_env, w_d=w_d, opp_w=opp_w))
    S_array = cost_vectorized(all_trajectories, sampled_controls)
    cost_to_go = jnp.flip(jnp.cumsum(jnp.flip(S_array, axis=1), axis=1),axis=1)
    
    # TODO 4. Weight: for each step t, normalize S[:, t] to [0, 1] over the
    #         samples, (S - min) / (max - min + 1e-6), then take its softmax
    #         over the samples, w[:, t] = softmax(-S[:, t] / cfg.LAMBDA)

    lam_t = cfg.LAMBDA * (1.0 + cfg.LAMBDA_KAPPA * akap)            # (H,) = LAMBDA unless LAMBDA_KAPPA
    if not cfg.WEIGHT_PER_STEP:     # HOUSTON NIGHT: one weight per sample = standard MPPI
        cost_to_go = jnp.broadcast_to(cost_to_go[:, :1], cost_to_go.shape)
    cmin = jnp.min(cost_to_go, axis=0)
    if cfg.WEIGHTING == 'pct':      # HOUSTON NIGHT: robust to a few very expensive (wall) samples
        q = jnp.percentile(cost_to_go, cfg.WEIGHT_PCT, axis=0)
        normalized = jnp.clip((cost_to_go - cmin) / (q - cmin + 1e-6), 0.0, 50.0)
        weights = jax.nn.softmax(-normalized / lam_t[None, :], axis=0)
    elif cfg.WEIGHTING == 'lam':    # HOUSTON NIGHT: standard MPPI temperature in cost units
        weights = jax.nn.softmax(-(cost_to_go - cmin) / (cfg.WEIGHT_LAMBDA * (1.0 + cfg.LAMBDA_KAPPA * akap))[None, :], axis=0)
    elif cfg.WEIGHTING in ('topk', 'rank'):   # HOUSTON NIGHT: rank-based (immune to outliers and cost scale)
        rank = jnp.argsort(jnp.argsort(cost_to_go, axis=0), axis=0).astype(jnp.float32)   # 0 = best
        if cfg.WEIGHTING == 'topk':
            w = (rank < cfg.WEIGHT_TOPK).astype(jnp.float32)
        else:
            w = jnp.exp(-rank / cfg.WEIGHT_RANK_TAU)
        weights = w / jnp.sum(w, axis=0, keepdims=True)
    elif cfg.WEIGHTING == 'ess':    # HOUSTON NIGHT: temperature per step from a bisection on log(lambda) -> ESS target
        dz = cost_to_go - cmin
        def ess_of(loglam):
            w = jax.nn.softmax(-dz / jnp.exp(loglam)[None, :], axis=0)
            return 1.0 / jnp.sum(w ** 2, axis=0)
        lo = jnp.full(cfg.H, -8.0); hi = jnp.full(cfg.H, 8.0)
        def body(_, lh):
            lo, hi = lh; mid = 0.5 * (lo + hi); e = ess_of(mid)
            return (jnp.where(e < cfg.WEIGHT_ESS, mid, lo), jnp.where(e < cfg.WEIGHT_ESS, hi, mid))
        lo, hi = jax.lax.fori_loop(0, 24, body, (lo, hi))
        weights = jax.nn.softmax(-dz / jnp.exp(0.5 * (lo + hi))[None, :], axis=0)
    else:                           # 'minmax': as the car ran
        normalized = (cost_to_go-jnp.min(cost_to_go,axis=0))/ (jnp.max(cost_to_go,axis=0)-jnp.min(cost_to_go,axis=0)+1e-6)
        weights = jax.nn.softmax(-normalized / lam_t[None, :], axis=0)
    

    # TODO 5. Update: U_new[t] = sum over the samples k of w[k, t] * u_k[t]
    #         Bonus: also update the covariance
    # --------------------------------------------------------
    update = jnp.sum(weights[:, :, None] * sampled_controls, axis=0)

    return update, all_trajectories, cost_to_go[:, 0], sampled_controls, 1.0 / jnp.sum(weights[:, 0] ** 2)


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
    # HOUSTON NIGHT
    'ess_used',             # ESS of the weights mppi_step really used (step 0)
    'kappa1',               # |raceline curvature| at reference point 1 [1/m]
    'kappa_max_h',          # max |curvature| over the reference horizon
    'ay_plan_max',          # max kinematic lateral acceleration of the chosen plan [m/s^2]
)


def _mpc_smooth_impl(x0, U, u_prev, cfg, w_x, w_u, w_du_a, w_du_s):
    H, NU = cfg.H, cfg.NU
    flat = U.reshape(-1)
    def pos(f):
        return simulate(x0, f.reshape(H, NU), cfg)[1:, :2].reshape(-1)
    J = jax.jacfwd(pos)(flat)                                   # (2H, H*NU)
    D = jnp.kron(jnp.eye(H) - jnp.eye(H, k=-1), jnp.eye(NU))   # row block 0 = u_0 (compared with u_prev)
    Wk = jnp.kron(jnp.eye(H), jnp.diag(jnp.array([w_du_a, w_du_s], dtype=jnp.float32)))
    e = jnp.concatenate([u_prev, jnp.zeros((H - 1) * NU, dtype=jnp.float32)])
    A = w_x * (J.T @ J) + w_u * jnp.eye(H * NU) + D.T @ Wk @ D
    b = -D.T @ Wk @ (D @ flat - e)
    Us = (flat + jnp.linalg.solve(A, b)).reshape(H, NU)
    return jnp.clip(Us, jnp.array([cfg.MIN_ACCEL, -cfg.MAX_STEER]), jnp.array([cfg.MAX_ACCEL, cfg.MAX_STEER]))


mpc_smooth = jax.jit(_mpc_smooth_impl, static_argnames=("cfg",))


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


def mppi_step_dev(key, U, x0, ref, cfg, opponent_xy_0, opponent_xy_1, opponent_xy_2, wall_env, w_d, kappa_ref=None,
                  opp_w=None, r0=None):
    """GPU COPY: mppi_step on MPPI_GPU (its array inputs are moved there, so the compiled step runs on the GPU),
    returned the same way the node uses it: the new U, the sampled costs and the ESS back on the CPU (one transfer);
    the sampled paths / controls stay on the GPU (only snapshots and one stats figure read them)."""
    if MPPI_GPU is None:
        raise RuntimeError('GPU copy: no GPU device (JAX_PLATFORMS must include cuda)')
    put = lambda a: None if a is None else jax.device_put(a, MPPI_GPU)
    U_new, paths, costs, controls, ess = mppi_step(
        put(key), put(U), put(x0), put(ref), cfg, put(opponent_xy_0), put(opponent_xy_1), put(opponent_xy_2),
        wall_env, put(w_d), put(kappa_ref), opp_w=put(opp_w), r0=put(r0))
    U_new, costs, ess = jax.device_put((U_new, costs, ess), MPPI_CPU)
    return U_new, paths, costs, controls, ess


@partial(jax.jit, static_argnames=("cfg", "wall_env"))
def cost_terms(X, U, ref, cfg, opponent_xy_0, opponent_xy_1, opponent_xy_2, wall_env, w_d, opp_w=None):
    """Each cost term of one trajectory, summed over the horizon. Compiled: called
    uncompiled, cost() took ~21 ms per pose on the Jetson."""
    return cost(X, U, ref, cfg, opponent_xy_0, opponent_xy_1, opponent_xy_2, wall_env,
                return_components=True, w_d=w_d, opp_w=opp_w)

def save_trajectory_snapshot(
    paths, costs, selected, ref,
    opponent_0, opponent_1, opponent_2,
    wall_sdf, wall_origin, wall_resolution, filename,
    best_breakdown, selected_breakdown
):
    if plt is None:   # GPU COPY: matplotlib unavailable under numpy 2
        return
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
        # 2026-12-04: raw detector positions per opponent slot, for OPP_COST_MODE 'static' / 'kinematic'
        # (slot i keeps its identity until the detector's track times out)
        self.raw_opp = [None, None, None]   # per slot: dict(t, stamp, xy, v, psi, r) or None (fitted state)
        self.raw_opp_hist = [deque(), deque(), deque()]   # per slot: recent (stamp, x, y) detections for the fit
        self.static_state = None   # 2026-12-05: per-slot static-hold state (OPP_KIN_STATIC_HOLD), set after the config loads
        self.raw_opp_subs = [
            self.create_subscription(Odometry, f'/opponents/detection_odom_{i}',
                                     (lambda msg, i=i: self.raw_detection_callback(i, msg)), qos_profile_sensor_data)
            for i in range(3)]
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
            self.ref_kappa = self.waypoints[:, 4].copy()   # HOUSTON NIGHT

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
            _dyaw = np.angle(np.exp(1j * np.diff(self.ref_yaw, append=self.ref_yaw[0])))   # HOUSTON NIGHT
            _ds = np.hypot(np.diff(self.ref_x, append=self.ref_x[0]), np.diff(self.ref_y, append=self.ref_y[0]))
            self.ref_kappa = _dyaw / np.maximum(_ds, 1e-6)
       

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
        # CONFIG FILE (2026-12-02): node parameter config_file = YAML with 'mppi_config' (MPPIConfig names) and
        # 'node_options' (NODE_ names). Its values replace the code defaults; night_cfg, max_steer, max_speed still win.
        self.declare_parameter('config_file', '')
        _cfg_path = self.get_parameter('config_file').value
        _file_cfg, _file_node = {}, {}
        if _cfg_path:
            import yaml
            import dataclasses as _dc
            with open(_cfg_path) as _f:
                _file = yaml.safe_load(_f) or {}
            _file_cfg = _file.get('mppi_config') or {}
            _file_node = _file.get('node_options') or {}
            _bad = [k for k in _file_cfg if not hasattr(self.config, k)] + [k for k in _file_node if not k.startswith('NODE_')]
            if _bad:
                raise ValueError(f'config_file {_cfg_path}: unknown names {_bad}')
            _fields = {f.name for f in _dc.fields(MPPIConfig)}
            self.config = _dc.replace(self.config, **{k: (tuple(v) if isinstance(v, list) else v)
                                                      for k, v in _file_cfg.items() if k in _fields})
            self.get_logger().info(f'config file: {_cfg_path}')
        # HOUSTON NIGHT: config overrides (JSON), node-only options start with NODE_
        self.declare_parameter('night_cfg', '')
        _night = json.loads(self.get_parameter('night_cfg').value or '{}')
        self.night_node = {**NODE_DEFAULTS, **_file_node, **{k: v for k, v in _night.items() if k.startswith('NODE_')}}
        _ov = {k: (tuple(v) if isinstance(v, list) else v) for k, v in _night.items() if not k.startswith('NODE_')}
        if _ov:
            import dataclasses as _dc
            self.config = _dc.replace(self.config, **_ov)
        # RACE-READY: max_steer / max_speed node parameters (launch args), override the config when > 0
        self.declare_parameter('max_steer', 0.0, ParameterDescriptor(dynamic_typing=True))
        self.declare_parameter('max_speed', 0.0, ParameterDescriptor(dynamic_typing=True))
        _ms = float(self.get_parameter('max_steer').value)
        _mv = float(self.get_parameter('max_speed').value)
        import dataclasses as _dc
        if _ms > 0.0:
            self.config = _dc.replace(self.config, MAX_STEER=_ms, MIN_STEER=-_ms)
        if _mv > 0.0:
            self.config = _dc.replace(self.config, MAX_SPEED=_mv)
        # DYNAMICS SWITCH (2026-12-04, RoboRacer_B_est_mf): node parameter dyn_model (launch arg dyn_model:=)
        # 'kinematic' | 'st' (linear tyres) | 'st_mf' (Magic Formula tyres); '' = the config file's DYN_MODEL.
        self.declare_parameter('dyn_model', '')
        _dm = str(self.get_parameter('dyn_model').value or '').strip()
        if _dm:
            if _dm not in DYN_MODELS:
                raise ValueError(f'dyn_model must be one of {DYN_MODELS} or empty, got {_dm!r}')
            self.config = _dc.replace(self.config, DYN_MODEL=_dm)
        # CONFIG FILE: the MPPIConfig names that are plain class constants (no type annotation, so not dataclass
        # fields that replace() can set). Set last, because replace() above would drop them.
        for _k, _v in _file_cfg.items():
            if _k not in {f.name for f in _dc.fields(MPPIConfig)}:
                object.__setattr__(self.config, _k, _v)
        # The steering post-map corrects understeer OUTSIDE the model. The tyre models already contain it, so
        # with 'st' / 'st_mf' it must be off (else corrected twice). Switching to 'kinematic' with dyn_model:=
        # brings back the measured race3 table if the config file has none (= mppi_params_kinematic.yaml's).
        _tab_now = self.night_node.get('NODE_STEER_POSTMAP_TABLE')
        if self.config.DYN_MODEL != 'kinematic' and _tab_now:
            self.get_logger().warn(f'DYN_MODEL {self.config.DYN_MODEL}: steering post-map table turned OFF '
                                   f'(the tyre model includes understeer; was {_tab_now})')
            self.night_node['NODE_STEER_POSTMAP_TABLE'] = None
        elif self.config.DYN_MODEL == 'kinematic' and _dm and not _tab_now:
            self.night_node['NODE_STEER_POSTMAP_TABLE'] = NODE_DEFAULTS['NODE_STEER_POSTMAP_TABLE']
            self.get_logger().info('dyn_model kinematic: steering post-map table ON (measured race3 table)')
        _c = self.config
        if _c.DYN_MODEL == 'st_mf':
            _cf, _cr, _aymax = mf_small_slip(_c)
            _dyn_txt = (f'st_mf (Magic Formula): MF_MU {_c.MF_MU} MF_B_F {_c.MF_B_F} MF_B_R {_c.MF_B_R} '
                        f'combined {_c.MF_COMBINED} fast {_c.MF_FAST}; peak a_y {_aymax:.2f} m/s^2, small-slip stiffness per load '
                        f'front {_cf:.2f} rear {_cr:.2f} 1/rad')
        elif _c.DYN_MODEL == 'st':
            _dyn_txt = (f'st (linear tyres): ST_MU {_c.ST_MU} ST_C_SF {_c.ST_C_SF} ST_C_SR {_c.ST_C_SR} '
                        f'sat {_c.ST_TIRE_SAT}')
        else:
            _dyn_txt = 'kinematic bicycle'
        self.get_logger().info(f'DYNAMICS MODEL: {_dyn_txt} (from {"dyn_model:=" + _dm if _dm else "config file"}); '
                               f'steering post-map {"ON" if self.night_node.get("NODE_STEER_POSTMAP_TABLE") else "off"}')
        # 2026-12-04: reject misspelled mode names instead of silently using another mode
        if self.config.OPP_COST_MODE not in ('predicted', 'static', 'kinematic'):
            raise ValueError(f"OPP_COST_MODE must be 'predicted', 'static' or 'kinematic', got {self.config.OPP_COST_MODE!r}")
        if self.config.OPP_KIN_MODEL not in ('cv', 'ctrv', 'track'):
            raise ValueError(f"OPP_KIN_MODEL must be 'cv', 'ctrv' or 'track', got {self.config.OPP_KIN_MODEL!r}")
        if not (0 <= self.config.OPP_KIN_STEPS_CORNER <= self.config.H):
            raise ValueError(f'OPP_KIN_STEPS_CORNER must be 0..H, got {self.config.OPP_KIN_STEPS_CORNER}')
        if not (0.0 <= self.config.OPP_KIN_KAPPA_STRAIGHT < self.config.OPP_KIN_KAPPA_CORNER):
            raise ValueError('need 0 <= OPP_KIN_KAPPA_STRAIGHT < OPP_KIN_KAPPA_CORNER')
        if self.config.OPP_TRACK_D_DECAY < 0.0 or self.config.OPP_TRACK_D_MAX <= 0.0 or self.config.OPP_TRACK_D_WINDOW <= 0.0:
            raise ValueError('need OPP_TRACK_D_DECAY >= 0, OPP_TRACK_D_MAX > 0, OPP_TRACK_D_WINDOW > 0')
        if not (0.0 <= self.config.OPP_FADE_START < self.config.OPP_FADE_END):
            raise ValueError(f'need 0 <= OPP_FADE_START < OPP_FADE_END, got {self.config.OPP_FADE_START}, '
                             f'{self.config.OPP_FADE_END}')
        if self.config.OPP_KIN_AFTER not in ('hold', 'drop'):
            raise ValueError(f"OPP_KIN_AFTER must be 'hold' or 'drop', got {self.config.OPP_KIN_AFTER!r}")
        if not isinstance(self.config.OPP_BUBBLE_GROW, bool):   # YAML 'false' is a bool; "false" in quotes would be truthy
            raise ValueError(f'OPP_BUBBLE_GROW must be true or false (no quotes), got {self.config.OPP_BUBBLE_GROW!r}')
        if self.config.OPP_BUBBLE_GROW_RATE < 0.0 or self.config.OPP_BUBBLE_GROW_MAX < 0.0:
            raise ValueError('need OPP_BUBBLE_GROW_RATE >= 0 and OPP_BUBBLE_GROW_MAX >= 0')
        if self.config.OPP_BUBBLE_GROW and self.config.OPP_COST_MODE != 'kinematic':
            raise ValueError(f"OPP_BUBBLE_GROW only works with OPP_COST_MODE 'kinematic', got {self.config.OPP_COST_MODE!r}")
        # 2026-12-05: static-object hold for static/kinematic mode, the opponent predictor's logic and values
        self.static_state = None
        if self.config.OPP_KIN_STATIC_HOLD and self.config.OPP_COST_MODE in ('static', 'kinematic'):
            _hold_t, _hold_r = load_static_hold_config(_cfg_path)
            # track_reset_timeout 0.8 = the predictor's (a longer detection gap restarts the still-timer)
            self.static_state = [SimpleNamespace(track_reset_timeout=0.8, static_hold_time=_hold_t,
                                                 static_hold_radius=_hold_r) for _ in range(3)]
        if self.config.DYN_MODEL not in DYN_MODELS:
            raise ValueError(f"DYN_MODEL must be one of {DYN_MODELS}, got {self.config.DYN_MODEL!r}")
        if MPPI_GPU is None:
            raise RuntimeError('GPU copy: no GPU device found; refusing to plan 4096 rollouts on the CPU')
        self.get_logger().info(f'GPU COPY: JAX {jax.__version__}: planner on {MPPI_GPU}, everything else on {MPPI_CPU}, '
                               f'T = {self.config.T} rollouts, NODE_MIN_PERIOD_S {self.night_node.get("NODE_MIN_PERIOD_S", 0.0)}')
        self.get_logger().info(f'OPPONENT COST MODE {self.config.OPP_COST_MODE}'
                               + (f' (model {self.config.OPP_KIN_MODEL}, '
                                  + (f'fade {self.config.OPP_FADE_START}-{self.config.OPP_FADE_END} s, offset window {self.config.OPP_TRACK_D_WINDOW} s, '
                                       + (f'lane change T {self.config.OPP_TRACK_D_DECAY} s (max {self.config.OPP_TRACK_D_MAX} m)'
                                          if self.config.OPP_TRACK_D_DECAY > 0 else 'lane change off')
                                     if self.config.OPP_KIN_MODEL == 'track'
                                     else f'steps {self.config.OPP_KIN_STEPS}'
                                          + (f' straight / {self.config.OPP_KIN_STEPS_CORNER} corner (kappa {self.config.OPP_KIN_KAPPA_STRAIGHT}-{self.config.OPP_KIN_KAPPA_CORNER})'
                                             if self.config.OPP_KIN_STEPS_CORNER > 0 else '')
                                          + f', after: {self.config.OPP_KIN_AFTER}')
                                  + (f', static hold {self.static_state[0].static_hold_time} s / {self.static_state[0].static_hold_radius} m,'
                                     f' kept {self.config.OPP_KIN_STATIC_TIMEOUT} s' if self.static_state else ', static hold off') + ')'
                                  if self.config.OPP_COST_MODE == 'kinematic' else ''))
        self.get_logger().info(
            f'OPPONENT BUBBLE: {self.config.OPP_BODY_R + self.config.OPPONENT_BUBBLE if self.config.OPP_BODY else self.config.CAR_RADIUS + self.config.OPPONENT_BUBBLE:.2f} m, '
            + (f'GROWING sideways for moving opponents: + {self.config.OPP_BUBBLE_GROW_RATE} m/s x time ahead, max + {self.config.OPP_BUBBLE_GROW_MAX} m'
               if self.config.OPP_BUBBLE_GROW else 'FIXED (OPP_BUBBLE_GROW false)'))
        self.get_logger().info(f'HOUSTON NIGHT overrides: {_ov} node: {self.night_node} '
                               f'| MAX_STEER {self.config.MAX_STEER} MAX_SPEED {self.config.MAX_SPEED} WEIGHTING {self.config.WEIGHTING} '
                               f'PER_STEP {self.config.WEIGHT_PER_STEP} CORR {self.config.STEER_NOISE_CORR}')
        # 2026-12-05 NODE_SPEED_ANCHOR (see NODE_DEFAULTS): 'measured' = original, 'previous' = chain on the last command
        self.speed_anchor = str(self.night_node.get('NODE_SPEED_ANCHOR', 'measured'))
        if self.speed_anchor not in SPEED_ANCHORS:
            raise ValueError(f'NODE_SPEED_ANCHOR must be one of {SPEED_ANCHORS}, got {self.speed_anchor!r}')
        if self.speed_anchor == 'previous' and int(self.night_node.get('NODE_SPEED_LOOKAHEAD', 1)) > 1:
            raise ValueError("NODE_SPEED_ANCHOR 'previous' and NODE_SPEED_LOOKAHEAD > 1 exclude each other")
        self.anchor_guard = float(self.night_node.get('NODE_SPEED_ANCHOR_GUARD', 0.8))
        self.anchor_prev_cmd = None; self.anchor_prev_t = None; self.anchor_teleop_t = None
        if self.speed_anchor == 'previous':
            # joy_teleop publishes /teleop whenever MPPI is not driving (LB released: zero speed; RB: manual)
            self.teleop_sub_ = self.create_subscription(AckermannDriveStamped, '/teleop', self.teleop_callback, 10)
            self.get_logger().info(f'SPEED ANCHOR: previous (v_cmd = last v_cmd + a * dt, guard +-{self.anchor_guard} m/s; '
                                   f'back to v_meas + a * DT after /teleop, a gap > {ANCHOR_MAX_GAP_S} s or below '
                                   f'{ANCHOR_MIN_SPEED} m/s)')
        else:
            self.get_logger().info('SPEED ANCHOR: measured (v_cmd = v_meas + a * DT, original)')
        self.last_ess_used = float('nan'); self.last_kappa_ref = np.zeros(self.config.H, dtype=np.float32)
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
        # 2026-12-05 OPP_KIN_MODEL 'track': per-opponent per-step cost weights (the fade), always a float32 (3, H)
        # array so mppi_step compiles once; None in every other mode (mppi_step and cost() exactly as before)
        self.track_model = (self.config.OPP_COST_MODE == 'kinematic' and self.config.OPP_KIN_MODEL == 'track')
        self.opp_w_ones = jnp.ones((3, self.config.H), dtype=jnp.float32) if self.track_model else None
        self.last_opp_w = self.opp_w_ones
        _t = (np.arange(self.config.H) + 1) * self.config.DT             # time into the plan of row k
        self.fade = np.clip((self.config.OPP_FADE_END - _t) / (self.config.OPP_FADE_END - self.config.OPP_FADE_START),
                            0.0, 1.0).astype(np.float32)
        self.trk_hist = [deque(), deque(), deque()]   # 'track': per slot recent (stamp, s unwrapped, d)

        mppi_step_dev(   # GPU COPY: warm-up compile on the GPU, same path as the real calls
            self.key,
            self.U,
            jnp.zeros(self.config.NX),
            jnp.zeros((self.config.H + 1, self.config.NX)),
            self.config,
            self.opponent_xy_0,
            self.opponent_xy_1,
            self.opponent_xy_2,
            self.wall_env,
            self.w_d_full,
            jnp.zeros(self.config.H, dtype=jnp.float32),   # HOUSTON NIGHT: same signature as the real calls
            opp_w=self.opp_w_ones,
            r0=self.yaw_rate_r0(0.0)   # option A: compile the path the real calls use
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
                       self.w_d_full, opp_w=self.opp_w_ones)
            self.get_logger().info('publish_debug: /mppi/stats and /mppi/config on')

    def publish_stats(self, t_start, mppi_ms, callback_ms, state, ref_path, selected,
                      sampled_costs, sampled_controls, opponents, wall_distances,
                      speed_cmd, steer_cmd):
        """One /mppi/stats message (fields: STATS_FIELDS). Runs after /drive is published,
        so it doesn't delay the command."""
        t_stats = time.perf_counter()
        cfg = self.config
        terms = cost_terms(selected, self.U, ref_path, cfg, *[strong(o) for o in opponents],
                           self.wall_env, self.last_w_d, opp_w=self.last_opp_w)
        terms = {k: float(v) for k, v in terms.items()}
        # step-0 weights exactly as mppi_step computes them, for the effective sample size
        c = np.asarray(sampled_costs, dtype=np.float64)
        n = (c - c.min()) / (c.max() - c.min() + 1e-6)
        w = np.exp(-(n - n.min()) / cfg.LAMBDA)
        w /= w.sum()
        lock = float(jnp.mean(jnp.abs(sampled_controls[..., 1]) >= cfg.MAX_STEER - 1e-6)) * 100
        plan_xy = np.asarray(selected)[1:, :2]
        opp_min, active = [], []
        for opp in opponents:
            o = np.asarray(opp)
            on = self.opp_slot_on(o)                  # inactive = parked at (1000, 1000)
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
               *frenet_cheap_vs_exact(np.asarray(selected), np.asarray(ref_path)),
               float(self.last_ess_used), float(abs(self.last_kappa_ref[0])),
               float(np.max(np.abs(self.last_kappa_ref))),
               float(np.max(np.abs(np.asarray(selected)[:-1, 3] ** 2 * np.tan(np.asarray(self.U)[:, 1]) / cfg.WB)))]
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
    # ---- 2026-12-04: raw detections + kinematic predictor (OPP_COST_MODE 'static' / 'kinematic') ------------
    def raw_detection_callback(self, slot, msg):
        """Latest state of opponent `slot` from the detector (/opponents/detection_odom_i), for OPP_COST_MODE
        'static' / 'kinematic'. Position, velocity and turn rate come from a least-squares quadratic fit through
        the detections of the last OPP_KIN_FIT_WINDOW s (x(t), y(t) each a + b t + c t^2 around the newest scan):
        position = fit at the newest scan, velocity = its slope (capped at OPP_KIN_VMAX), turn rate =
        (v x a) / |v|^2 (capped at OPP_KIN_YAWRATE_MAX, 0 below OPP_KIN_YAWRATE_VMIN). Fewer than
        OPP_KIN_FIT_MIN_POINTS detections: straight-line fit (turn rate 0); a single detection: velocity 0."""
        x, y = msg.pose.pose.position.x, msg.pose.pose.position.y
        if not (np.isfinite(x) and np.isfinite(y)):
            return
        cfg = self.config
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        now = self.get_clock().now().nanoseconds * 1e-9
        hist = self.raw_opp_hist[slot]
        if hist and stamp <= hist[-1][0]:          # same or older scan: keep the stored state
            return
        st = None
        if self.static_state is not None:          # 2026-12-05: the predictor's static hold, every accepted detection
            st = self.static_state[slot]
            update_static_hold(st, float(x), float(y), stamp)
        if hist and stamp - hist[-1][0] > 0.5:     # track gap: start the fit over
            hist.clear()
        hist.append((stamp, float(x), float(y)))
        while hist and hist[0][0] < stamp - cfg.OPP_KIN_FIT_WINDOW - 1e-9:
            hist.popleft()
        h = np.asarray(hist, dtype=np.float64)
        tt = h[:, 0] - stamp                        # 0 at the newest scan, negative before
        xy = h[-1, 1:3].copy(); v = np.zeros(2); r = 0.0
        if len(h) >= 2:
            deg = 2 if len(h) >= max(3, cfg.OPP_KIN_FIT_MIN_POINTS) else 1
            A = np.vander(tt, deg + 1, increasing=True)                  # [1, t] or [1, t, t^2]
            coef = np.linalg.lstsq(A, h[:, 1:3], rcond=None)[0]           # (deg + 1, 2)
            xy, v = coef[0], coef[1]
            speed = float(np.hypot(*v))
            if speed > cfg.OPP_KIN_VMAX:
                v = v * (cfg.OPP_KIN_VMAX / speed); speed = cfg.OPP_KIN_VMAX
            if deg == 2 and speed >= cfg.OPP_KIN_YAWRATE_VMIN:
                acc = 2.0 * coef[2]
                r = float(np.clip((v[0] * acc[1] - v[1] * acc[0]) / (speed ** 2),
                                  -cfg.OPP_KIN_YAWRATE_MAX, cfg.OPP_KIN_YAWRATE_MAX))
        speed = float(np.hypot(*v))
        psi = float(np.arctan2(v[1], v[0])) if speed >= cfg.OPP_KIN_YAWRATE_VMIN else None
        trk = self.track_state(slot, stamp, float(x), float(y)) if self.track_model else None
        self.raw_opp[slot] = {'t': now, 'stamp': stamp, 'xy': np.asarray(xy, dtype=np.float64), 'trk': trk,
                              'v': np.asarray(v, dtype=np.float64), 'psi': psi, 'r': r if psi is not None else 0.0,
                              'static': bool(st is not None and st.static_hold),
                              'static_xy': np.asarray(st.static_xy if st is not None else xy, dtype=np.float64)}

    def track_frame(self, x, y):
        """Raceline coordinates of point (x, y): s = arc length along the raceline [m], d = offset from it
        (+ = left) [m]. Nearest raceline point, then the exact projection on its segment direction."""
        if not hasattr(self, 'trk_tx'):            # raceline segment directions, computed once
            nx = np.roll(self.ref_x, -1) - self.ref_x
            ny = np.roll(self.ref_y, -1) - self.ref_y
            n = np.maximum(np.hypot(nx, ny), 1e-6)
            self.trk_tx, self.trk_ty = nx / n, ny / n
        i = int(np.argmin((self.ref_x - x) ** 2 + (self.ref_y - y) ** 2))
        ex, ey = x - self.ref_x[i], y - self.ref_y[i]
        s = (self.ref_s[i] + ex * self.trk_tx[i] + ey * self.trk_ty[i]) % self.ref_len
        d = -ex * self.trk_ty[i] + ey * self.trk_tx[i]
        return float(s), float(d)

    def track_point(self, s):
        """(x, y) arrays of the raceline at arc lengths s (any shape, wrapped to the lap), and its unit
        left normal there, linearly interpolated between raceline points."""
        s = np.mod(np.asarray(s, dtype=np.float64), self.ref_len)
        i = np.clip(np.searchsorted(self.ref_s, s, side='right') - 1, 0, len(self.ref_s) - 1)
        a = s - self.ref_s[i]                                   # distance past point i
        x = self.ref_x[i] + a * self.trk_tx[i]
        y = self.ref_y[i] + a * self.trk_ty[i]
        return x, y, -self.trk_ty[i], self.trk_tx[i]            # point, left normal

    def track_state(self, slot, stamp, x, y):
        """OPP_KIN_MODEL 'track' (2026-12-05): from this detection and the last OPP_KIN_FIT_WINDOW s of them,
        the opponent's along-track position and speed (least-squares line through s(t), s unwrapped across
        the lap line) and its offset from the raceline d: OPP_TRACK_D_DECAY 0 = mean d over the last
        OPP_TRACK_D_WINDOW s; > 0 (2026-12-05) = least-squares line through those d(t): d now and sideways speed v_d."""
        cfg = self.config
        s, d = self.track_frame(x, y)
        hist = self.trk_hist[slot]
        if hist and stamp - hist[-1][0] > 0.5:     # track gap: start over (same rule as the xy fit)
            hist.clear()
        if hist:                                   # unwrap s across the start/finish line
            prev = hist[-1][1]
            s = prev + ((s - prev % self.ref_len + self.ref_len / 2) % self.ref_len - self.ref_len / 2)
        hist.append((stamp, s, d))
        while hist and hist[0][0] < stamp - cfg.OPP_KIN_FIT_WINDOW - 1e-9:
            hist.popleft()
        h = np.asarray(hist, dtype=np.float64)
        s0, v_s = h[-1, 1], 0.0
        if len(h) >= 2:
            tt = h[:, 0] - stamp
            coef = np.linalg.lstsq(np.vander(tt, 2, increasing=True), h[:, 1], rcond=None)[0]
            s0, v_s = float(coef[0]), float(np.clip(coef[1], 0.0, cfg.OPP_KIN_VMAX))   # forward only, capped
        hd = h[h[:, 0] >= stamp - cfg.OPP_TRACK_D_WINDOW - 1e-9]
        if cfg.OPP_TRACK_D_DECAY <= 0.0:                 # offset held: the mean (unchanged behaviour)
            return {'s': s0, 'v_s': v_s, 'd': float(np.mean(hd[:, 2])), 'v_d': 0.0}
        d0, v_d = float(hd[-1, 2]), 0.0                  # lane-change term: offset now + sideways speed
        if len(hd) >= 2:
            coef = np.linalg.lstsq(np.vander(hd[:, 0] - stamp, 2, increasing=True), hd[:, 2], rcond=None)[0]
            d0, v_d = float(coef[0]), float(coef[1])
        return {'s': s0, 'v_s': v_s, 'd': d0, 'v_d': v_d}

    def predict_opponent_track(self, det, now):
        """OPP_KIN_MODEL 'track': (H, 2) array, row k = the opponent at plan step k + 1 (delay_comp + (k + 1) DT
        after now, plus the detection's age): s0 + v_s * tau along the raceline, d to the left of it; with
        OPP_TRACK_D_DECAY T > 0, d(tau) = d + v_d * T * (1 - exp(-tau / T)), capped at +-OPP_TRACK_D_MAX."""
        trk = det['trk']
        cfg = self.config
        age = max(0.0, now - det['t'])
        tau = age + self.delay_comp + (np.arange(cfg.H) + 1) * cfg.DT
        x, y, nx, ny = self.track_point(trk['s'] + trk['v_s'] * tau)
        d = trk['d']
        if cfg.OPP_TRACK_D_DECAY > 0.0:
            T = cfg.OPP_TRACK_D_DECAY
            d = np.clip(trk['d'] + trk.get('v_d', 0.0) * T * (1.0 - np.exp(-tau / T)), -cfg.OPP_TRACK_D_MAX, cfg.OPP_TRACK_D_MAX)
        return np.stack([x + d * nx, y + d * ny], axis=1).astype(np.float32)

    def raw_opp_fresh(self, det, now):
        """True if raw detection state `det` is recent enough to use: OPP_RAW_TIMEOUT, or OPP_KIN_STATIC_TIMEOUT
        while it is held as a static object (2026-12-05, as long as predicted mode keeps a stopped car)."""
        if det is None:
            return False
        limit = self.config.OPP_KIN_STATIC_TIMEOUT if det.get('static') else self.config.OPP_RAW_TIMEOUT
        return 0.0 <= now - det['t'] <= limit

    def predict_opponent_kinematic(self, det, now):
        """Kinematic prediction of one opponent, as an (H, 2) array aligned with the plan: row k = its position
        at plan step k + 1, i.e. delay_comp + (k + 1) * DT after now (the plan starts from the pose predicted
        delay_comp ahead), plus the age of the detection. Rows after OPP_KIN_STEPS: OPP_KIN_AFTER.
        OPP_KIN_MODEL 'cv':   straight line,  p(t) = p0 + v t
                      'ctrv': arc at constant speed s and turn rate r from heading psi0:
                              x(t) = x0 + s/r (sin(psi0 + r t) - sin psi0),  y(t) = y0 - s/r (cos(psi0 + r t) - cos psi0)"""
        H, dt = self.config.H, self.config.DT
        n = max(1, min(self.kin_steps(det), H))
        age = max(0.0, now - det['t'])
        steps = np.minimum(np.arange(1, H + 1), n)                  # 1..n, then held at n
        tau = age + self.delay_comp + steps * dt                     # seconds after the detection
        r = det.get('r', 0.0)
        if self.config.OPP_KIN_MODEL == 'ctrv' and det.get('psi') is not None and abs(r) > 1e-3:
            s, psi0 = float(np.hypot(*det['v'])), det['psi']
            rows = np.stack([det['xy'][0] + s / r * (np.sin(psi0 + r * tau) - np.sin(psi0)),
                             det['xy'][1] - s / r * (np.cos(psi0 + r * tau) - np.cos(psi0))], axis=1).astype(np.float32)
        else:
            rows = (det['xy'][None, :] + tau[:, None] * det['v'][None, :]).astype(np.float32)
        if self.config.OPP_KIN_AFTER == 'drop':                      # no opponent after the short prediction
            rows[n:] = 1000.0
        return rows

    def kin_steps(self, det):
        """Prediction steps for one moving opponent (2026-12-05): OPP_KIN_STEPS on straights, OPP_KIN_STEPS_CORNER
        in corners, linear between, from the sharpest raceline |kappa| over the stretch it will drive in the
        straight window (from its nearest raceline point, at least 0.5 m). OPP_KIN_STEPS_CORNER 0: OPP_KIN_STEPS."""
        cfg = self.config
        n_str = int(cfg.OPP_KIN_STEPS)
        if cfg.OPP_KIN_STEPS_CORNER <= 0:
            return n_str
        s0 = self.raceline_s(det['xy'])
        dist = max(0.5, float(np.hypot(*det['v'])) * (self.delay_comp + n_str * cfg.DT))
        ahead = np.mod(self.ref_s - s0, self.ref_len) <= dist
        kmax = float(np.max(np.abs(self.ref_kappa[ahead]))) if np.any(ahead) else 0.0
        f = float(np.clip((kmax - cfg.OPP_KIN_KAPPA_STRAIGHT) / (cfg.OPP_KIN_KAPPA_CORNER - cfg.OPP_KIN_KAPPA_STRAIGHT), 0.0, 1.0))
        return int(round(n_str + f * (cfg.OPP_KIN_STEPS_CORNER - n_str)))

    def opp_slot_on(self, o):
        """True if opponent array o (H, 2) holds an opponent, False if it is the parked placeholder (1000, 1000).
        2026-12-05: in 'static' / 'kinematic' mode only the current position (row 0) decides, because
        OPP_KIN_AFTER 'drop' parks the rows after OPP_KIN_STEPS at 1000 while the opponent is there (the old
        whole-array test called every 'drop' opponent absent: no d-weight ramp, opp*_active always 0).
        'predicted' mode: the original whole-array test, unchanged."""
        o = np.asarray(o)
        if self.config.OPP_COST_MODE in ('static', 'kinematic'):
            return bool(np.abs(o[0]).max() < 900.0)
        return bool(np.abs(o).max() < 900.0)

    def raw_opponent_arrays(self, now):
        """The three (H, 2) opponent arrays for OPP_COST_MODE 'static' (current position repeated) or
        'kinematic' (predict_opponent_kinematic); a slot without a recent detection is parked far away."""
        out = []
        w = np.ones((3, self.config.H), dtype=np.float32)   # 'track': per-step weights (parked / empty: 1)
        for i, det in enumerate(self.raw_opp):
            if not self.raw_opp_fresh(det, now):
                out.append(jnp.full((self.config.H, 2), 1000.0, dtype=jnp.float32))
            elif det.get('static'):                  # 2026-12-05 static hold: where it was last seen, whole horizon
                out.append(jnp.asarray(np.repeat(det['static_xy'][None, :], self.config.H, axis=0), dtype=jnp.float32))
            elif self.config.OPP_COST_MODE == 'static':
                out.append(jnp.asarray(np.repeat(det['xy'][None, :], self.config.H, axis=0), dtype=jnp.float32))
            elif self.track_model and det.get('trk') is not None:   # 2026-12-05: along the track, fading out
                out.append(jnp.asarray(self.predict_opponent_track(det, now), dtype=jnp.float32))
                w[i] = self.fade
            else:
                out.append(jnp.asarray(self.predict_opponent_kinematic(det, now), dtype=jnp.float32))
        if self.track_model:
            self.last_opp_w = jnp.asarray(w, dtype=jnp.float32)
        return out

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
        if cfg.OPP_COST_MODE in ('static', 'kinematic'):   # 2026-12-04: detector positions + velocity estimate
            opps = [(np.asarray(d['static_xy'] if d.get('static') else d['xy'])[None, :],
                     0.0 if d.get('static') else float(np.hypot(*d['v'])))
                    for d in self.raw_opp if self.raw_opp_fresh(d, now)]
        else:
            opps = [(np.asarray(xy), None) for xy, t in ((self.opponent_xy_0, self.opponent_path_time_0),
                                                         (self.opponent_xy_1, self.opponent_path_time_1),
                                                         (self.opponent_xy_2, self.opponent_path_time_2))
                    if t is not None and 0 <= now - t <= self.opponent_timeout]
        for o, v_opp in opps:
            if np.abs(o).max() >= 900.0:
                continue
            ds = (self.raceline_s(o[0]) - s_ego + self.ref_len / 2) % self.ref_len - self.ref_len / 2
            gap = ds - cfg.EGO_FRONT_M - cfg.OPP_HALF_M            # our front -> its rear
            if gap < 0.0:                                          # alongside or behind us: no cap
                continue
            if v_opp is None:                                      # predictor path: speed from its first steps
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
            if not self.opp_slot_on(o):           # parked placeholder = no opponent in this slot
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

    def teleop_callback(self, msg):
        """NODE_SPEED_ANCHOR 'previous': the joystick is driving (or holding the car), so re-anchor on v_meas."""
        self.anchor_teleop_t = time.monotonic()

    def publish_drive(self, speed, steering, model_steer=None):
        msg = AckermannDriveStamped()
        msg.drive.speed = float(speed)
        msg.drive.steering_angle = float(steering)
        self.drive_pub_.publish(msg)
        # every command the car actually got, for predict_delay (the model's steer if post-mapped)
        self.cmd_hist.append((time.monotonic(), float(speed),
                              float(steering if model_steer is None else model_steer)))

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
        k_yaw = float(self.night_node.get('NODE_DELAY_YAW_K', 0.0))   # 2026-12-06, see NODE_DEFAULTS
        i = 0
        for k in range(n):
            ts = now - tau + k * dt
            while i + 1 < len(hist) and hist[i + 1][0] <= ts:
                i += 1
            steer = hist[i][2] if hist[i][0] <= ts else 0.0   # nothing sent yet: straight
            x += v * math.cos(yaw) * dt
            y += v * math.sin(yaw) * dt
            yaw += v * math.tan(steer) / (self.config.WB + k_yaw * v * v) * dt
        return x, y, yaw

    def yaw_rate_r0(self, r):
        """2026-12-06 option A: the yaw rate MPPI's rollouts start from: None = the original steady-state guess
        (NODE_YAW_RATE_INIT 'steady'), else the measured rate as a float32 array, clipped to +-4 rad/s."""
        if str(self.night_node.get('NODE_YAW_RATE_INIT', 'steady')) != 'measured':
            return None
        r = float(r) if math.isfinite(float(r)) else 0.0
        return jnp.asarray(min(max(r, -4.0), 4.0), dtype=jnp.float32)

    def odom_callback(self, odom_msg):
        t_callback = time.perf_counter()   # for /mppi/stats (publish_debug)
        # GPU COPY: keep the planning rate near the CPU one (NODE_MIN_PERIOD_S, see NODE_DEFAULTS)
        _min_period = float(self.night_node.get('NODE_MIN_PERIOD_S', 0.0))
        if _min_period > 0.0:
            if t_callback - getattr(self, '_last_plan_start', -1e9) < _min_period:
                return
            self._last_plan_start = t_callback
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
        _x_ref = vehicle_state
        if self.config.REF_V0 == 'min':   # HOUSTON NIGHT: never start the reference above the raceline speed
            _i0 = int(np.argmin((self.ref_x - float(vehicle_state[0])) ** 2 + (self.ref_y - float(vehicle_state[1])) ** 2))
            _x_ref = vehicle_state.at[3].set(jnp.minimum(vehicle_state[3], min(float(self.ref_v[_i0]), v_cap)))
        ref_path = np.asarray(
        self.calc_ref_trajectory(
            _x_ref,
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
        if self.config.OPP_COST_MODE in ('static', 'kinematic'):   # 2026-12-04: detector positions instead
            opponent_xy_0, opponent_xy_1, opponent_xy_2 = self.raw_opponent_arrays(now)

        # FRENET_PLAN step 9: the d weight for this callback (float32 array: no recompile)
        w_d, self.last_opp_gap = self.d_weight(np.asarray(vehicle_state[:2]),
                                               (opponent_xy_0, opponent_xy_1, opponent_xy_2))
        self.last_w_d = jnp.asarray(w_d, dtype=jnp.float32)

        # TODO: run MPPI, keep the new mean control sequence in self.U

        # HOUSTON NIGHT: raceline curvature at reference points 1..H
        _rp = np.asarray(ref_path)[1:, :2]
        _ik = np.argmin((self.ref_x[None, :] - _rp[:, 0:1]) ** 2 + (self.ref_y[None, :] - _rp[:, 1:2]) ** 2, axis=1)
        self.last_kappa_ref = self.ref_kappa[_ik].astype(np.float32)
        kappa_ref = jnp.asarray(self.last_kappa_ref, dtype=jnp.float32)
        r0_meas = self.yaw_rate_r0(odom_msg.twist.twist.angular.z)   # option A (None = original)
        t_mppi = time.perf_counter()
        self.U, sampled_paths, sampled_costs, sampled_controls, _ess = mppi_step_dev(   # GPU COPY
            subkey,
            self.U,
            vehicle_state,
            ref_path,
            self.config,
            opponent_xy_0,
            opponent_xy_1,
            opponent_xy_2,
            self.wall_env,
            self.last_w_d,
            kappa_ref,
            opp_w=self.last_opp_w,
            r0=r0_meas
        )
        self.last_ess_used = _ess
        if self.publish_debug:
            jax.block_until_ready(self.U)     # JAX runs asynchronously: wait, then time it
        mppi_ms = (time.perf_counter() - t_mppi) * 1e3

        selected_trajectory = simulate_jit(
            vehicle_state,
            self.U,
            self.config,
            r0_meas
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
                w_d=self.last_w_d,
                opp_w=self.last_opp_w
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
                w_d=self.last_w_d,
                opp_w=self.last_opp_w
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
        _ms = self.night_node.get('NODE_MPC_SMOOTH')    # night 2: [w_x, w_u, w_du_accel, w_du_steer] or None
        if _ms:
            _up = getattr(self, 'mpc_u_prev', None)
            _up = self.U[0] if _up is None else _up
            _Us = mpc_smooth(vehicle_state, self.U, jnp.asarray(_up, dtype=jnp.float32), self.config,
                             *[jnp.float32(w) for w in _ms])
            steer_output = _Us[0, 1]
            self.mpc_u_prev = _Us[0]
        
        speed_output = jnp.clip(
            vehicle_state[3] + self.U[0, 0] * self.config.DT,
            self.config.MIN_SPEED,
            self.config.MAX_SPEED
        )

        _kla = int(self.night_node.get('NODE_SPEED_LOOKAHEAD', 1))
        if _kla > 1:   # night 2: send the plan's speed k steps ahead (the step-1 speed asks for only 0.1 s of accel)
            speed_output = float(np.clip(np.asarray(selected_trajectory)[min(_kla, self.config.H), 3],
                                         self.config.MIN_SPEED, self.config.MAX_SPEED))
        if self.speed_anchor == 'previous':   # 2026-12-05: chain on the previous command (see NODE_DEFAULTS)
            speed_output, _ = anchored_speed_command(
                self.anchor_prev_cmd, self.anchor_prev_t, time.monotonic(), float(vehicle_state[3]),
                float(self.U[0, 0]), self.config.DT, self.anchor_guard, self.config.MIN_SPEED,
                self.config.MAX_SPEED, self.anchor_teleop_t)
        _vmin = float(self.night_node.get('NODE_MIN_START_SPEED', 0.0))
        if _vmin > 0.0 and float(v_meas) < 0.3 and float(speed_output) > 0.05:
            # HOUSTON NIGHT: get past the motor deadband, but only when MPPI's own plan intends to move off
            # (planned speed > 0.5 m/s within 0.3 s) and no opponent is predicted close ahead (night 2 fix:
            # without this guard the kick nudged a stopped car 43 times).
            _sel = np.asarray(selected_trajectory)
            _plan_v = float(np.max(_sel[1:min(4, len(_sel)), 3]))
            _cx, _cy, _cyaw = float(vehicle_state[0]), float(vehicle_state[1]), float(vehicle_state[2])
            _blocked = False
            for _o in (opponent_xy_0, opponent_xy_1, opponent_xy_2):
                _p = np.asarray(_o)[0]
                if abs(_p[0]) < 900.0:
                    _dx, _dy = _p[0] - _cx, _p[1] - _cy
                    if _dx * np.cos(_cyaw) + _dy * np.sin(_cyaw) > -0.2 and np.hypot(_dx, _dy) < 1.3:
                        _blocked = True
            if _plan_v > 0.5 and not _blocked:
                speed_output = max(float(speed_output), _vmin)
        if self.speed_anchor == 'previous':   # what is actually sent is what the next command chains on
            self.anchor_prev_cmd, self.anchor_prev_t = float(speed_output), time.monotonic()
        _K = float(self.night_node.get('NODE_STEER_POSTMAP_K', 0.0))
        _tab = self.night_node.get('NODE_STEER_POSTMAP_TABLE')   # [[v, gain], ...]: measured yaw gain vs speed
        if _K > 0.0 or _tab:   # HOUSTON NIGHT: command map outside the model (understeer compensation)
            _v = float(vehicle_state[3])
            if _tab:
                _g = float(np.interp(_v, [r[0] for r in _tab], [r[1] for r in _tab]))
            else:
                _g = 1.0 / (1.0 + _K * _v * _v)
            _sent = float(np.clip(np.arctan(np.tan(float(steer_output)) / max(_g, 0.3)),
                                  -self.config.MAX_STEER, self.config.MAX_STEER))
            self.publish_drive(speed_output, _sent, model_steer=float(steer_output))
            steer_output = _sent
        else:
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
