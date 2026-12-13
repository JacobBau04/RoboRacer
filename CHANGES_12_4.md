# Changes 2026-12-04

Log of the code changes kept from 2026-12-04 on, newest last. Each entry: the problem first, then the change,
why it fixes the problem, and how it was tested.
Repo state at the start: branch `real-car-obstacle-detection` @ 6345e8e (teammate's perception rewrite), not yet built on the car.

## 1. Static-object hold in the opponent predictor

**Problem:** on the 11:12 Levine run (`mppi/data/2026-12-04_11-12-10`) the car left the line twice at the
top-left corner (t = 77 s and 489 s), the same way both times. About 2 s before the corner the detector saw an
object at (−11.1, 25.5) on the inside of the corner. It was not moving (it was seen at that spot 1,229 times over
the run: something not in the map, or a person). The predictor still predicted it driving along the raceline
toward the car: its speed estimate starts at the detector's speed (or `initial_speed`, 1.0 m/s) and takes a while
to settle to 0. MPPI avoided where the object *would be*, not where it was, steered hard right (−0.35 rad) in a
left-hand corner into the open area there, and ended up 1.1 m off the line. In an offline test, 0.8 s after a
still object first appears, the predictor still estimates 0.87 m/s and predicts it 1.8 m down the track in 2 s.

**Change:** an object that stays within **0.5 m** of one spot for **0.75 s** is predicted to stay where it was
last seen, for the whole 2 s horizon. It goes back to the normal moving-opponent prediction as soon as a
detection is more than 0.5 m from that spot (the 0.75 s timer then restarts). Everything else is unchanged.

**Why this fix:** a still object is then avoided where it is. Avoiding real opponent cars matters most, so the
moving model stays the default for every new object; an object only counts as static after it has shown it is
still, and a real car going faster than 0.67 m/s can never be held.

**Choice of values:** detector jitter on still objects (11:12 run, 3,503 windows of 0.75 s): median 0.07 m,
90th percentile 0.14 m; 2 % of windows exceed 0.5 m. Anything slower than 0.5 / 0.75 = 0.67 m/s is treated as
static. The two values (`static_hold_time`, `static_hold_radius`) live in the MPPI config file (see entry 2).
A possible later addition (not done, to keep it simple): only switch back to moving after 2 detections in a
row are outside the radius.

**Files:**
- `mppi/scripts/perception_utils.py`: new `update_static_hold()`; `predict_opponent_path()` returns the held
  position when `static_hold` is set.
- `mppi/scripts/opponent_predictor_node.py`: one `update_static_hold()` call in each of the three slot classes.
  The C++ predictor (`opponent_predictor_node.cpp`) is not changed; the race3 launches use the Python one.
- `mppi/test/test_perception.py`: new test `test_static_hold_after_still_time_and_release_on_move`.

**Tested:** offline unit tests only (16/16 pass). The same detections without the hold are predicted to travel
1.8 m in 2 s; with it, 0 m. Not yet built or run on the car.

## 2. Static-hold values set only in the MPPI config file

**Problem:** after entry 1, `static_hold_time` and `static_hold_radius` were ROS parameter defaults written in
the predictor code, three times (once per opponent slot). Every other MPPI tuning value is in the config file
(`mppi/config/mppi_params.yaml`), so these two were in a different place, could only be changed by editing code
or passing ROS parameters, and were easy to miss when tuning.

**Change:** the two values moved into a new `opponent_predictor:` section of the MPPI config files
(`mppi/config/*.yaml`), next to `mppi_config` and `node_options`. The launches pass the same `config:=` file
(default `mppi_params.yaml`) to the predictor as `config_file`. There are no code defaults: the predictor stops
at start with an error if the file or a value is missing, or if the section has an unknown name. Values are read
once at start; edits apply at the next launch.

**Why this fix:** all tuning values are in one place and can only be changed there, so the file shows exactly
what ran.

**Values per file:** `mppi_params.yaml`, `mppi_params_kinematic.yaml`, `mppi_params_sim.yaml`: 0.75 s, 0.5 m.
`baseline_params_2026-12-02.yaml`: `static_hold_time: .inf` (hold off), so that file keeps the 12-02 behaviour.
`static_hold_time: .inf` turns the hold off in any file.

**Files:** `mppi/scripts/perception_utils.py` (`load_static_hold_config()`), `mppi/scripts/opponent_predictor_node.py`
(reads it in each of the 3 slots; the two ROS parameters are gone, a `config_file` parameter replaces them),
`mppi/launch/race3_real_launch.py` and `mppi/launch/sim_race3_launch.py` (pass `config_file`), the 4 config files,
`mppi/test/test_perception.py` (tests now load the real `mppi_params.yaml`; new test that a missing value is an error).
`mppi_node.py` ignores the new section (it only reads `mppi_config` and `node_options`).

**Tested:** offline unit tests 17/17 pass; all 4 config files load. Not yet built or launched with ROS.

## 3. Detector wall inflation 0.24 → 0.14 m

**Problem:** the detector removes every scan point within `wall_inflation_radius` of a mapped wall before it
looks for opponents, so it does not report the walls themselves as cars. At 0.24 m that strip is wide for
Levine: the hallways are about 1.45 m wide, so 0.48 m of the width (a third) is a strip where nothing can be
detected. A car (0.31 m wide) or object driving or standing close to a wall loses most of its points there,
falls under the 5-point / 0.08 m size minimum, and is not detected, so MPPI does not avoid it.

**Change:** `wall_inflation_radius` default 0.24 → 0.14 m in the C++ detector
(`mppi/scripts/opponent_lidar_detector_node_4_car.cpp`, line 267), the detector the launches use by default.

**Why this fix:** objects can now be detected down to 0.14 m from a mapped wall; the blind strip along each
wall shrinks from 0.24 to 0.14 m.

**Risk to watch:** a scan point on a wall is only removed if it lands within 0.14 m of the mapped wall. With a
localization error of about 0.15 m and 1.5° (measured at the top-left corner today) wall points can land
farther than that and be reported as phantom opponents along the walls. Check the ghost count in `summary.txt`
after the next run.

**Not changed:** the member default at line 1406 still says 0.24 (it is overwritten by line 267 at start, so
it has no effect). The Python detector (`detector:=python`, `opponent_4_car_detector.py`) still uses 0.18.

**Tested:** not yet; the C++ detector needs a rebuild (`colcon build --packages-select mppi`).

## 2026-12-05 ~10:40: new race3 map `race3_final` (was the user's `bodek` map)
- **What:** added `mppi_bringup/maps/race3_final.{pgm,yaml}` (renamed from bodek, `image:` line fixed) and an identical
  copy in `particle_filter/maps/`; `particle_filter/config/localize.yaml` map `levine_2nd` -> `race3_final`.
  Old `race3` maps untouched.
- **Why:** the race3 track changed; needed for the steering-map test (`~/data/system_id/steering_map`) and MPPI.
- **Tested:** md5 of both copies match; the map loads in the steering test's room check (best start on the right side: rear
  axle x 14.9, y 1.7, heading 105 deg). Needs `colcon build --symlink-install --packages-select particle_filter mppi_bringup`.
- **WARNING:** race3_final is NOT in race3's frame (walls 0.86 m apart at identity; best fit ~-3.6 deg, ~9.7 m shift).
  The race3 racelines/waypoints in `mppi_bringup/waypoints/race3/` are in the OLD frame: don't race them on race3_final.

## 2026-12-05: race3_final min-curvature raceline `race3_final/race3_final_s36_m40_mu35.csv`
- **What:** added `mppi_bringup/waypoints/race3_final/race3_final_s36_m40_mu35.csv`, the first raceline in race3_final's
  frame. Same settings as the 12-02 Houston line `race3/race3_s36_m40_mu35.csv` (max_steer 0.36, safety_margin 0.40,
  mu 0.35, a_x 3.2, a_brake 3.0, v_max 3, ds 0.3/0.1, sigma 0.06, 10 iterations). Made in `~/f1tenth_ws/src/min_curv_raceline`:
  seed `make_centerline/make_seed_from_map.py` (map alone, counter-clockwise = +x along the bottom straight) ->
  `make_centerline.py --track race2 --map <race3_final.yaml> --seed race3_final_seed.csv --name race3_final`
  (noise specks cleared; no openings to close: the free space is one loop around one island) ->
  `config/params_race3_final_s36_m40_mu35.yaml`.
- **Why:** the race3 lines are in the old frame (entry above); needed to drive MPPI on race3_final.
- **Line:** 65.9 m, predicted lap 23.7 s, 1.73-3.0 m/s, start/finish (0.63, -0.30) on the bottom straight. Wall clearance on
  the real map >= 0.559 m (= the 12-02 line). The tight S at the left end (s 45-53 m, short wall end + left hook) is at the
  0.36 rad curvature limit with kinks in kappa (max dkappa/ds 3.7 vs 1.2 on the 12-02 line); kappa is unused by MPPI with
  LAMBDA_KAPPA / STEER_STD_KAPPA / STEER_MEAN_FF = 0, it only makes the speed reference dip 2.0 -> 1.73 m/s there.
  9 columns (+ wall widths): MPPI, predictor and detector read by position, first 6 only.
- **Tested:** offline only (clearance, closure, heading, column format). Not built, not driven. Needs
  `colcon build --symlink-install --packages-select mppi_bringup` (new folder).

## 2026-12-05 ~14:00: speed command option `NODE_SPEED_ANCHOR` ('measured' default = unchanged, 'previous' = new)
- **Problem:** run 2026-12-05_12-24-14 (race3_final, st, v_max 3) entered the top-left hairpin 0.67-0.87 m/s above the
  raceline speed every lap (lap 2: 3.02 vs 2.15 m/s, ran 2.1 m wide, scraped the chicane wall tip). In laps 1/3 MPPI's plan
  braked to within 0.2-0.3 m/s of the line, but the car realised only ~1/3 of it (-0.47 vs -1.48 m/s^2 median, 35 cycles).
  Not a slow VESC: an output-error fit of wheel speed vs /drive (3-fold, held out) gives a = 11.5 (v_cmd - v) (tau 0.09 s);
  up/down gains, dead time, lag, clip/knee (1C form), cornering drag gave no better fit. Cause: v_cmd = v_meas + a * DT is
  published ~80 ms into an ~87 ms cycle, so at the next cycle v_meas is still +0.03 m/s above the previous command (+0.05
  more: the 1A speed reads high when braking), and each command undoes about half of the previous step.
- **Change:** `mppi_node.py`: node option `NODE_SPEED_ANCHOR` ('measured' | 'previous', default 'measured') and
  `NODE_SPEED_ANCHOR_GUARD` (0.8 m/s); pure function `anchored_speed_command()`; 'previous' sends
  v_cmd = previous v_cmd + a * (time since it), within +-guard of v_meas, back to the original rule after /teleop traffic
  (subscribed only in 'previous'), a gap > 0.3 s, or below 0.3 m/s; refuses NODE_SPEED_LOOKAHEAD > 1 with it. Logs
  `SPEED ANCHOR: ...` at start. `config/mppi_params.yaml` node_options: the two keys ('measured', 0.8).
- **Why this fix:** it removes the stale anchor instead of raising a gain (v_meas + a * 0.26 or NODE_SPEED_LOOKAHEAD 3
  compensate only at one acceleration and over-ask 25-40 % elsewhere). Simulated with the fitted car and the node's
  timing it realises the planned acceleration from -3 to +3 m/s^2 within 1 %; the original rule reproduces the car's
  -0.45 m/s^2 for -1.5 planned.
- **Files:** `mppi/scripts/mppi_node.py`, `mppi/config/mppi_params.yaml`, new `mppi/test/test_speed_anchor.py`. The same code
  and keys were also put in `RoboRacer_B_est_mf` (COLCON_IGNOREd), so the switch is there after the st_mf swap.
- **Tested:** `python3 mppi/test/test_speed_anchor.py` 10/10 OK. Real node + fake car on ROS_DOMAIN_ID 88 (fitted speed loop,
  0.12 s steering delay, +0.054 m/s braking bias), race3_final from s 37 m, mode switched in the config file: 'measured'
  reached s 44.8 at 2.73 m/s vs line 2.15 (+0.58, like the car), 'previous' at 2.12 (-0.03); no errors; same max lateral
  error (0.58 m) and closest wall (0.10 m, fake car) in both. NOT driven on the car yet.

## 2026-12-13: Magic Formula tyre model `DYN_MODEL: 'st_mf'` on the GPU branch (config switch; default unchanged)
- **Problem:** the `'st'` model's clipped linear tyre is not the tyre the raceline optimizer plans with, and its yaw
  prediction leaves room: 1-s heading error in corners (`tyre_fit.py`, open loop like an MPPI rollout) race3 12-02
  st 0.27 vs st_mf 0.20 rad; race3_final run 2026-12-05_12-24-14 st 0.18 vs st_mf 0.13 rad. `'st_mf'` existed only in
  `~/f1tenth_ws/src/RoboRacer_B_est_mf` (COLCON_IGNOREd, built on 0dee2e4), which has none of the later race code
  (opponent modes, GPU planner, race-day settings), so it could not run with the code the car races.
- **Change:** ported only the tyre model from `_mf` (entries 4-5 of its log; details in its `JETSON_HANDOFF_2026-12-05.md`):
  - `mppi_node.py`: `MF_*` config fields, the `'st_mf'` model (`mf_shape_poly`, `mf_forces`, `dynamics_st_mf`,
    `step_st_mf`, `mf_small_slip`, `st_mf_initial_state`, `simulate_st_mf`, `DYN_MODELS`), node parameter `dyn_model`,
    the `DYNAMICS MODEL: ...` start-up log line, and `_mf`'s steering post-map rule (table off with a tyre model; all
    current 'st' configs already have it null, so nothing changes for them). New for this branch: `'st_mf'` takes the
    measured yaw rate `r0` like `'st'` (`NODE_YAW_RATE_INIT 'measured'`, used by the race config); `_mf` predates it.
  - `race3_real_launch.py`: launch argument `dyn_model:=` (`kinematic` | `st` | `st_mf`; empty = the config file).
  - `mppi_params_opptrack_gpu.yaml`: `MF_*` block with tuning notes. `DYN_MODEL` stays `'st'`.
  - New `mppi/tools/tyre_fit.py` (model comparison / MF_MU, MF_B_F fit on a run), `mppi/tools/bench_dynamics.py`
    (`mppi_step` time per model; `--device gpu` default on this branch); `closed_loop_test.py` optional env
    `CONFIG`, `DYN`, `PLANT=mf`, `MAX_SPEED_PARAM`, `PERIOD` (default behaviour unchanged).
  - NOT ported from `_mf`: curvature scheduling of the cost/sampling (`KAPPA_SAT`, `STEER_CORR_*`, `KD/KV/KDS/KH_*`) and
    `NODE_WARM_SHIFT` (other experiments, never driven), its min-time racelines (old race3 map frame), its
    particle_filter config (levine_2nd).
- **Why this fix:** a config value is the smallest switch with the old behaviour one edit away; porting the model alone
  (not a merge of `_mf`) keeps `'st'` and `'kinematic'` exactly as raced.
- **Use:** `DYN_MODEL: 'st_mf'` in the config file (back: `'st'`), or one launch with `dyn_model:=st_mf`. Tune `MF_MU`
  and `MF_B_F` only (notes in the config). `'st_mf'` shares `ST_LF/LR/H/M/I` with `'st'`.
- **Files:** `mppi/scripts/mppi_node.py`, `mppi/launch/race3_real_launch.py`, `mppi/config/mppi_params_opptrack_gpu.yaml`,
  `mppi/tools/closed_loop_test.py`, new `mppi/tools/tyre_fit.py`, `mppi/tools/bench_dynamics.py`,
  `mppi/test/test_dynamics_mf.py`.
- **Tested:** offline, GPU venv on CPU: `test_dynamics_mf.py` 13/13 with `ORIG` = the committed node (kinematic and st
  rollouts bit-identical; + 2 new tests: st_mf starts from the measured yaw rate, not below ST_V_MIN);
  `test_speed_anchor.py` 10/10, `test_perception.py` 17/17. Full `mppi_step` with `mppi_params_opptrack_gpu.yaml`,
  'st' and 'kinematic', r0 none / 0.4 / -1.2: bit-identical to the committed node; st_mf rollouts bit-identical to
  `_mf`'s. Jetson GPU, T 4096: `mppi_step` median st 10.3-11.2 ms, st_mf 11.3 ms. Real node started alone on
  ROS_DOMAIN_ID 88 with the race config, once as-is and once with `dyn_model:=st_mf`: both start, log the right
  `DYNAMICS MODEL` line, otherwise identical start-up logs. NOT driven on the car: first st_mf run slow (v_max 3), spotter.
