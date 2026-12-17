# MPPI Magic Formula tyres (`st_mf`) fitted to the 2026-12-06 race3_final driving

**Question.** Which `MF_*` values (and `ST_I`) make the `st_mf` model in `~/f1tenth_ws/src/RoboRacer_B_est_mf`
(DYN_MODEL `'st_mf'`) predict the car best, using all of race day 2026-12-06 (practice and the race run 19-07-41)?
Which of them can this data identify at all?

**Data.** `results/runs_used.txt`. Every 12-06 GPU-copy run with `raw.npz`, plus `derived/<run>/raw.npz` for the bag-only
runs (`code/bag_to_raw.py`; checked bit-identical to the recorder's own raw.npz on 16-12-30). Dropped:
- 11-50-15: the yaw-K 0.025 weave run, where the car slid (as in the 12-06 `st` refit).
- 12-48-42: the orphan recorder, whose 41 minutes duplicate 12-49-01 .. 13-29-28 (only 2 s are unique).
- 12-08-03 61-77 s: wall hit and pin.

Impacts (gyro jumps), pins, launches, joystick, /initialpose and /drive gaps are dropped automatically. The run
lines in `results/*.txt` list the impact times.

**Method** (`code/tyre_fit_mf.py`). It uses the replay and score of `../2026-12-06_mppi_st_refit`:
- Every 0.1 s, the model is driven open loop for 1 s (and 2 s) by the steering the car really got and the measured
  wheel speed.
- Each start is set up the way MPPI starts a rollout. `steady` is the `_mf` node. `gyro` is the GPU node's
  `NODE_YAW_RATE_INIT 'measured'`, which the race config used.
- Score: RMS heading error against the IMU gyro in corners.

The model is the node's `mf_forces` + `dynamics_st_mf` in numpy. `code/check_vs_node.py` checks it against the node's
JAX code:
- Derivatives and start state agree to 1e-16.
- A 2-s rollout's heading agrees to 3e-11 rad.
- The node's MF_FAST polynomial is within 0.1 % of the exact formula's peak (2.3 % when deep in a slide).

RK4 runs at 0.025 s, the node's DT / ST_SUBSTEPS, so tyres too stiff for the node's integration also fail here.

The fit searches over the following. The node needs `MF_B_F = P_F / MF_MU` and `MF_B_R = P_R / MF_MU`.

| searched | why this form |
|---|---|
| `P_F = MF_MU·MF_B_F`, `P_R = MF_MU·MF_B_R` | linear (small-slip) stiffness per load ≈ 2.44·P [1/rad] |
| `MF_MU` at fixed P | changes only where the tyres saturate. A flat profile means the laps never reached the limit |
| `ST_I` | yaw inertia. Only M/I is identified, so a mass error ends up here |
| `lag` | /drive → wheels (MPPI's delay_comp covers more than this) |

Fixed: `MF_C` 2.5, `MF_E` 1.0, `MF_EPS` −0.1, `MF_FZ0` 39.24, `ST_M` 3.74, `ST_LF/LR` 0.155/0.169, `ST_H` 0.074, steering
gain 1. C, E and EPS need sliding or big load changes. Mass and CG need a scale. A steering gain below 1 (servo,
compliance) would look like extra understeer here.

Model-free check (`--grip`):
- Lateral acceleration v·r by speed. Held 0.5-s peaks give a lower bound on grip.
- Understeer curve: steering − L·r/v = α_f − α_r against a_y in quasi-steady corners, compared with the
  steady-state curves of the config and the fit.

## Run it

```bash
cd ~/data/system_id/lateral_grip/studies/2026-12-13_mppi_mf_fit/code
source /opt/ros/jazzy/setup.bash                      # bag_to_raw.py only
python3 bag_to_raw.py --out ../derived <run folders with only a bag>
./run_all.sh        # Jetson only (pauses while the car stack runs); elsewhere: python3 run_all.py
MF_NODE_DIR=<RoboRacer_B_est_mf>/mppi python3 check_vs_node.py   # model vs the node's JAX code (jax, numba)
# one fit by hand, e.g. new runs:
python3 tyre_fit_mf.py <run>... --start steady --loro --grip --png fit.png --json fit.json
```

## Results

Not run to completion on the Jetson (it went away 2026-12-13). Run `code/run_all.py`. Smoke test only (2 runs,
coarse grid): stiffer rear wanted (MF_B_R ~17 at MF_MU 0.47), ST_I 0.12, lag 0.08 s; above ~3 m/s^2 the car
understeers more than both MF sets.

## This folder (copied 2026-12-13 from ~/data/system_id/lateral_grip/studies/2026-12-13_mppi_mf_fit on the Jetson)

`data/` holds all 35 race-day `raw.npz` (29 from the recorder, 6 made from bags with bag_to_raw.py; the fit
uses 33). The repo .gitignore has `*.npz`: they were added with `git add -f`. No ROS or JAX needed for the fit:

```powershell
pip install numpy matplotlib          # python 3.9+
cd system_id\mppi_mf_fit_2026-12-13\code
python run_all.py --data ..\data --jobs 2     # 4 fits -> ..\results\*.txt / .json / .png  (~45 min on the Jetson)
python run_all.py --data ..\data --only fit_steady_h1   # just the main fit
```
`check_vs_node.py` and `bag_to_raw.py` need the car code / ROS; they're here only for the record.
