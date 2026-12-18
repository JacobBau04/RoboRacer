# state_estimation: switchable state estimation (RoboRacer_B_est copy: for MPPI)

**In RoboRacer_B_est the switch is `estimator: pf | 1A` in the MPPI config file (mppi/config/mppi_params.yaml), read
by both this package's estimation_launch.py and mppi's race3_real(_debug)_launch.py: see ../plans/ESTIMATOR_SWITCH.md.**
The table below is the original MPC version of the branch ('race' is now called 'pf').

| estimator | what runs | MPC pose_topic / pose_offset / delay_comp |
|---|---|---|
| `race` | particle filter on raw `/odom` (wheel speed + steering command) + LiDAR, its own map -> laser TF: the race-2 setup | `pf/pose/odom` / 0.27 / 0.20 |
| `1A` | `sensor_prep` -> robot_localization EKF `ekf1` (wheel speed + gyro) -> particle filter in scan mode -> `state_assembler` (rear axle, predicted to now) -> `/state_estimate`; 1B shadow runs alongside (logged only); `viz_tf` publishes map -> odom | `/state_estimate` / 0 / 0.14 |
| `1B` | as 1A, the assembler predicts with the shadow EKF (bicycle yaw model with the steering command) | `/state_estimate` / 0 / 0.14 |
| `1C` | as 1A with robot_localization's ekf1 replaced by `ekf1c`: an EKF that also uses the commands the car received, with a fitted speed loop, tyre model and residual network ([below](#estimator-1c-ekf1c)). Not driven yet | `/state_estimate` / 0 / 0.14 |
| `2A` | not on the car yet (launch stops with a message) | |

Per-estimator settings: `config/estimators/<name>.yaml`. Adding an estimator = one YAML + its nodes in
`estimation_launch.py`.

## Running (all terminals: `export ROS_DOMAIN_ID=12`, source `/opt/ros/jazzy` and `~/f1tenth_ws/install`)

1. Bringup: `ros2 launch f1tenth_stack sick_bringup_launch.py`, then hold LB ~1 s (`/odom` starts after the first
   steering command).
2. State estimation (replaces `particle_filter localize_launch.py`):
   `ros2 launch state_estimation estimation_launch.py` (keep the car still ~2 s: 1A/1B calibrate the gyro).
   Set the pose in RViz/Foxglove (`/initialpose`) or pass `initial_pose:='[x, y, theta]'` (laser pose in map).
3. MPC: `ros2 launch mpc race1_obstacles_launch.py track:=levine_race avoidance:=false note:="..."`
   (race2: `race2_obstacles_launch.py`). It prints the estimator and pose settings it uses.

The recorder stores the estimator in `meta.json`, always records the raw gyro and commands (for offline replays), and
in 1A/1B also `/state_estimate`, `/ekf1/odometry`, `/prep/*`, `/shadow_ekf1/*`.

## Notes
- Map: `particle_filter/config/localize.yaml` `map` (one setting for every estimator).
- Foxglove draws the `/map` grid in the wrong place (TF, scan and poses are right). In 1A/1B, `viz_tf` gives a
  clean map -> odom -> base_link -> laser tree.
- Obstacle avoidance takes its pose from TF map -> laser: the race PF's TF in `race`, `viz_tf` in 1A/1B.
- Car values and their evidence: `~/stage1_data/2026-11-18/session_log.md`, `~/stage1_data/2026-11-19/session_log.md`
  (gyro deg/s and offset, sigma_w 0.03 from driving vibration, cddt, 25 Hz `/state_estimate`).
- Tests (no ROS needed): `python3 -m pytest test -q`.
- History: the stage 1 development workspace `~/stage1_ws` (sim, emulator, VM tools) is kept but not sourced.

## Estimator 1C (ekf1c)

`1C` is the 1A chain with robot_localization's `ekf1` replaced by `ekf1c`, an EKF that also knows what the car was
told to do. Chosen on 2026-12-17 from 12 estimators compared on race-day data
([system_id/estimator_1c_2026-12-17](../system_id/estimator_1c_2026-12-17/README.md)).

**Why.** 1A predicts with constant acceleration and constant yaw rate. Knowing the commands, and how this car responds
to them, predicts the car far better (cross-validated on 23 race-day runs; locked test runs in brackets):

| | speed 60 ms ahead | heading 200 ms ahead, corners | position 200 ms ahead | heading after 1 s with no wheel speed or gyro |
|---|---|---|---|---|
| 1A (car config) | 75.9 mm/s (80.9) | 5.47° (5.06) | 3.61 cm (3.67) | 49° (49) |
| 1C, physics only (`use_residual: false`) | 22.8 mm/s (24.4) | 1.62° (1.54) | 1.00 cm (1.00) | 4.7° (3.3) |
| **1C with the network (default)** | **22.8 mm/s (24.6)** | **1.21° (1.15)** | **0.84 cm (0.85)** | **3.3° (2.7)** |

**The model** ([state_estimation/model_1c.py](state_estimation/model_1c.py)), state `[v, z, b, r, beta, psi, x, y]`:
- speed: the VESC speed loop with an acceleration lag, `dv/dt = z + b`, `dz/dt = (clip(ku (u - v)) - z) / ta`, plus a
  drifting acceleration bias `b` (slope, drag, battery);
- yaw: MPPI's single-track tyre model (`mppi_node.dynamics_st`), tyres, yaw inertia, steering delay (87 ms) and
  trim refit to race-day data; kinematic below 1 m/s;
- a residual network adds a bounded correction to `dv/dt` and `dr/dt` (11 inputs, two tanh layers of 32,
  [config/ekf1c_residual.json](config/ekf1c_residual.json)). It helps heading (−25 %), not speed at 60 ms. It fades
  out below 0.5 m/s (it never saw standstill);
- every number is in [config/ekf1c.yaml](config/ekf1c.yaml), with where it came from.

**Where it acts in the loop, and where it doesn't yet.**
- `/ekf1c/odometry` (50 Hz, odom frame, rear axle, the same format as `/ekf1/odometry`) is the particle filter's
  motion prior and the assembler's odometry: the pose between LiDAR updates, and the speed and yaw rate in
  `/state_estimate` that MPPI starts from.
- Wheel speed and gyro arrive every 20 ms, so in normal driving the model only bridges the gap between samples. Its big
  gains are 60-200 ms ahead and when the sensors drop out: then ekf1c keeps predicting from the commands, and the
  particle filter and the assembler keep getting odometry, for up to 1 s.
- **Not yet:** MPPI moves the pose 0.14 s ahead by itself (`predict_delay` in `mppi_node.py`: kinematic bicycle,
  constant speed). The 200-ms gains above reach the controller only once that step uses this model. That is the
  next step, and a change to the planner: drive 1C as it is first.

**Inputs it needs.** `/prep/wheel_twist`, `/prep/imu` (sensor_prep, as 1A), `/ackermann_cmd` (the mux output, i.e. what
the VESC was told: MPPI while LB is held, the joystick while the operator drives, nothing when the deadman is
released) and `/sensors/core` (battery voltage, for the network). Commands are timed on arrival (MPPI's `/drive`
has no stamp; the delays were fitted on arrival times).

**When things go wrong.**
- No command for 1 s (none yet, deadman released): the model falls back to 1A's idea (speed loop off, constant yaw
  rate, network off). The VESC also stops following a command after about 1 s.
- No wheel speed or gyro for 0.1 s: the filter predicts on the model at 50 Hz and keeps publishing; after 1 s it stops
  publishing. A sensor gap over 1 s restarts speed and yaw rate from the sensors, keeping the pose (no odometry jump).
- Messages a few ms out of order (two topics) are applied at the filter time; older than 30 ms they are dropped and
  counted.
- The speed loop is capped at the car's measured acceleration and braking (4.7 / 4.5 m/s²). Race-day driving never
  reached the cap, but a joystick takeover from 5 m/s asked the uncapped model for 26 m/s² of braking and pushed the
  bias state to 12 m/s².

**Topics.** `/ekf1c/odometry`; `/ekf1c/diagnostics` (FilterDiag every update: innovation, NIS about 1 when the noise
fits; `stale_steering` = predict steps without commands); `/ekf1c/state` (Float64MultiArray: state, commands in use,
battery, counters; labels in `layout.dim[0].label`). The run recorder records all three and `/ackermann_cmd`.

**Switching to it.** Build once (new executable): `colcon build --symlink-install --packages-select state_estimation`
in `~/f1tenth_ws`. Then `estimator: 1C` in the MPPI config file, or `estimator:=1C` on both launches, as for 1A.
`config/estimators/1C.yaml` `pf_odometry_topic: /ekf1/odometry` keeps 1A's particle-filter prior (ekf1 is then
started too), so only the assembler changes: a smaller first step.

**Checked (offline, 2026-12-17; no ROS on that machine).**
- The car's code is the evaluated filter: on all 724 development pieces (215,747 messages) it gives the same estimate
  as the comparison code to 1e-13 (`system_id/estimator_1c_2026-12-17/code/check_port.py`), and a golden case from that
  code is in `test/test_ekf1c.py`.
- Unit tests: `python3 -m pytest test -q` (no ROS).
- All 35 race-day runs replayed end to end through the same code (`tools/replay_1c.py`; 174 minutes, 875,078
  messages, including stand tests, wall hits, joystick driving and the runs the comparison dropped): no failure or
  non-finite state, 7 restarts after sensor gaps over 1 s, the bias state back under 0.5 m/s² at the end of every run.
  On the clean driving the comparison scored, NIS is about 1 (1.1-1.5 for speed, 0.8-1.0 for yaw rate on the runs
  checked); over whole runs it is higher (median 1.7 / 2.1): wall hits and pins can't be modelled, and those
  recordings have no `/ackermann_cmd`, so the replay can't tell when the deadman blocked MPPI's commands.
- The node's ROS wiring against stubbed rclpy: 50 Hz odometry with increasing stamps, model predictions through a
  forced 0.6-s sensor dropout, message field types.
- **Not checked:** a ROS build, anything on the car, CPU on the Jetson (about 0.3-0.7 ms per message in Python on a
  laptop, 100 messages/s).

**Before driving it.**
1. On the Jetson: build, `python3 -m pytest test -q`.
2. Bag replay (`use_sim_time:=true`): the 12-06 bags have no `/ackermann_cmd`; set `cmd_topic: /drive` in
   `config/ekf1c.yaml` for the replay (it ignores joystick takeovers) and set it back afterwards.
3. Stand check with MPPI running: `/ekf1c/odometry` 50 Hz, `/state_estimate` 25 Hz, `top` for ekf1c's CPU, MPPI's
   plan time unchanged; `ros2 topic hz /ackermann_cmd` while LB is held.
4. A few laps at `v_max:=3` with 1C, then with 1A, same session. Check `/ekf1c/diagnostics` NIS and the run report.

**Offline replay** of any recorded run: `python3 tools/replay_1c.py <run folder>` (no ROS): health counters,
innovations, and the 200-ms prediction against "hold speed and yaw rate" from the same estimate.
