# GPU MPPI (branch `RoboRacer_B_gpu`)

This is MPPI with the rollouts on the Jetson's GPU: 4096 rollouts per plan instead of 1024. Everything else is the
opptrack setup from 2026-12-05 (track-following opponent prediction).

**This branch only runs on a machine with the GPU Python set up (below).** `race3_real_launch.py` stops with an error
if `~/f1tenth_gpu_ws/venv` is missing, and `mppi_node` refuses to start without a GPU. It never quietly falls back to
the CPU. For the CPU setup, use `RoboRacer_B_opp_modes`.

## Setup on the car (already done on the current Jetson)

- Workspace: `~/f1tenth_gpu_ws/src/RoboRacer_B_est`. Only `mppi` and `mppi_bringup` are built there:
  `colcon build --packages-select mppi mppi_bringup`. Bringup, the particle filter, state estimation and the VESC
  stack come from `~/f1tenth_ws`.
- GPU Python: `python3 -m venv --system-site-packages ~/f1tenth_gpu_ws/venv`, then `pip install "jax[cuda13]==0.7.2"`
  in it (JAX 0.7.2, CUDA 13 plugin, numpy 2.2.6). Another path can be used with `MPPI_GPU_PYTHON=/path/to/python3`.
- The launch file runs `mppi_node` with `JAX_PLATFORMS=cuda,cpu` and `XLA_PYTHON_CLIENT_PREALLOCATE=false`.
- Jetson power mode during testing: 25 W (`nvpmodel -q`).

## Running it

```bash
source ~/f1tenth_gpu_ws/gpu_env.sh      # ROS + ~/f1tenth_ws + this workspace on top
ros2 launch mppi race3_real_debug_launch.py map:=race3_final \
  raceline:=race3_final/race3_final_s36_m40_mu35.csv v_max:=3 estimator:=1A \
  config:=$HOME/f1tenth_gpu_ws/src/RoboRacer_B_est/mppi/config/mppi_params_opptrack_gpu.yaml
```

Start bringup and localization first, as usual. The first command takes about 3 s while the GPU compiles the planner,
so launch a few seconds before you hand over control.

Configs: `mppi_params_opptrack_gpu.yaml` (car) and `mppi_params_opptrack_sim_gpu.yaml` (sim). Each is the matching
non-GPU opptrack config with `T: 4096` and `NODE_MIN_PERIOD_S: 0.075`; lines that differ are marked `GPU`.

## Opponent bubble switch

One line in either GPU config:

```yaml
OPP_BUBBLE_GROW: false   # false = fixed round bubble (as driven), true = growing bubble
```

- `false` gives exactly the same plans as before the switch was added (checked bit for bit against the old code).
- `true` widens a moving opponent's bubble sideways the further ahead in time the plan looks: +0.2 m at 0.5 s,
  +0.4 m from 1 s on (`OPP_BUBBLE_GROW_RATE` / `OPP_BUBBLE_GROW_MAX`). Front/back distance and parked objects are
  unchanged. It adds no measurable planning time.
- The startup log prints the active mode: `OPPONENT BUBBLE: 0.60 m, FIXED ...` or `... GROWING ...`.
- Why: in car run 2026-12-05_20-34-13 there was a side contact at 41.6 s. The opponent swung 0.5 m sideways in 0.4 s
  coming out of a corner, while we were alongside. Over about 1,900 moving-opponent detections from 2026-12-05, the
  best sideways prediction (offset held) was off by up to 0.42 m (90th percentile) at 0.5 s ahead and 0.61 m at 1 s.
  Predicting "back to the raceline" (the predictor node) or a learned opponent line was worse.
- **`true` has not been driven or tried in the sim yet.**

## Car results 2026-12-05 (20:34 GPU run vs 17:17 / 18:40 CPU runs, same map and raceline)

| | CPU, 1024 rollouts | GPU, 4096 rollouts |
|---|---|---|
| Time for one plan (median) | 63-65 ms | 32 ms |
| Pose in -> command out (median / worst) | 79-83 / 141-473 ms | 53 / 97 ms |
| How often it plans | 10.8-11.3 Hz | 11.8 Hz (held there on purpose by `NODE_MIN_PERIOD_S`) |
| Lap times | best 24.6-25.4 s | 23.8-25.3 s, 5 laps in a row |
| Times the operator took over | 12 / 21 | 3 (start, end, 1 s) |
| Distance from raceline (median / 95th percentile) | 0.17-0.20 / 0.76 m | 0.14 / 0.48 m |

That's one GPU run of 2.5 minutes. `OPPONENT_BUBBLE` was also 0.15 instead of 0.10, and the opponents drove
differently, so only the timing numbers can be credited to the GPU for certain.

## Things to know

- `delay_comp`: since 2026-12-05 ~22:00 the car config sets `delay_comp: 0.17` (top-level key, read by
  `race3_real_launch.py`; it replaces the 1A estimator's 0.14). 0.14 was tuned on the MPC (12 ms solve), so it is too
  small for MPPI, not too big: delay_comp = actuation delay after /drive (~0.13 s; /drive -> yaw-rate lag 120 ms in all
  7 runs of 12-05) + pose-in -> /drive-out (GPU ~44 ms). The three GPU runs above used 0.14. Delete the line to go back.
- On the car a plan takes about 32 ms, against 15-20 ms on the bench. This is probably because the other nodes are
  sharing the CPU at the same time (not confirmed).
- The run summary warning "require_matching_frames ... detects nothing" is wrong: the detector worked (1,462
  detections in the 20:34 run).
- In the 20:21 run the car went straight with steering commands from both MPPI and the joystick: the front wheels
  didn't turn. It started after a battery swap and was gone by 20:34; the cause was not found (servo plug, servo
  horn, or the VESC servo output). If the car ignores steering, test the steering on a stand first.
