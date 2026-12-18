# RoboRacer_B_est: MPPI with a state-estimator switch (pf | 1A)

Made 2026-12-04 18:19 as a COLCON_IGNOREd copy. `mppi/` is a copy of `RoboRacer_B/mppi` at that moment (including
the uncommitted working-tree edits, without `data/`). `state_estimation/`, `state_estimation_msgs/` and
`particle_filter/` come from branch `state-estimation` (78dc3b2, Jacob, 2026-11-24).
**Edits made to `RoboRacer_B/mppi` after 18:19 are NOT in this copy.**

## The switch

One line in the MPPI config file, `mppi/config/mppi_params.yaml` (also in `mppi_params_kinematic.yaml`):

    estimator: pf     # pf | 1A | 1C

| estimator | localization (estimation_launch.py) | MPPI pose | pose_offset | delay_comp | detector laser_x_offset |
|---|---|---|---|---|---|
| `pf` | particle filter alone, odom mode on raw `/odom` (`particle_filter/config/localize.yaml`, publish_tf false) | `/pf/pose/odom` (LiDAR) | 0.27 | 0.20 | 0.0 |
| `1A` | sensor_prep -> EKF ekf1 (wheel speed + gyro) -> particle filter (scan mode) -> state_assembler | `/state_estimate` (rear axle, predicted to now, 25 Hz) | 0.0 | 0.14 | 0.27 |
| `1C` (2026-12-17) | as 1A with ekf1 replaced by ekf1c (wheel speed + gyro + the commands the car received, fitted speed loop and tyre model, residual network; [state_estimation/README.md](../state_estimation/README.md#estimator-1c-ekf1c)) | `/state_estimate` | 0.0 | 0.14 | 0.27 |

- Both launch files read the line: `state_estimation estimation_launch.py` (starts the localization) and
  `mppi race3_real(_debug)_launch.py` (sets the four values). The values live in
  `state_estimation/config/estimators/<name>.yaml` (`mppi:` section).
- It is chosen at launch: after changing it, restart BOTH launches and set the initial pose again.
- `estimator:=1A` on the command line overrides the file for one run (give it to both launches).
- `config:=<file>`: give the same file to both launches.
- Safety check: before starting anything, the race launch looks at the ROS graph. If the running localization is the
  other estimator (or none), it stops with an error that says what to do. `check_estimator:=false` skips it.
- A missing `estimator:` key means `pf`. `1B` is selectable (as on the branch) but has never driven; `2A` stops
  with a message. `1C` has a live node since 2026-12-17 (not driven yet); the race launch's check also tells a 1C
  chain from a 1A/1B one (`/ekf1c/odometry`), since their MPPI settings are the same.
- `pf` runs the branch's particle filter fork, not `particle_filter_notf` (both are package `particle_filter`, only
  one can be built). Same filter and the same localize.yaml values, plus the fork's fixes (heading wrap-around in the
  motion step, NaN ranges, map-server retry), frame `map` instead of `/map`. A replay on 11-19 matched the car's
  race PF to 2.8 cm median; run R1 (11-19) drove with it.
- Foxglove: `estimation_launch.py` now starts `viz_tf` (map -> odom, display only) in both modes; don't also run
  the `~/stage1_ws` viz_tf. `viz_tf:=false` turns it off.
- 1A: keep the car still ~2 s when the estimation launch starts (gyro calibration). The 1B shadow EKF is off by
  default here (`shadow:=true` turns it on) to leave CPU for MPPI.

## Running (after switching the build, below)

    ros2 launch f1tenth_stack bringup_launch.py                 # as before (hold LB once so /odom starts)
    ros2 launch state_estimation estimation_launch.py           # replaces particle_filter localize_launch.py
    ros2 launch mppi race3_real_debug_launch.py map:=levine_2nd raceline:=levine/levine_race_raceline.csv v_max:=3 note:="..."

The map for localization is still `particle_filter/config/localize.yaml` `map` (now in THIS copy:
`RoboRacer_B_est/particle_filter/config/localize.yaml`, currently `levine_2nd`; `race3` map added).

## Switching the build (from ~/f1tenth_ws; not run by Claude)

To this copy:

    cd ~/f1tenth_ws
    touch src/RoboRacer_B/mppi/COLCON_IGNORE src/particle_filter_notf/COLCON_IGNORE
    rm src/RoboRacer_B_est/COLCON_IGNORE
    rm -rf build/mppi install/mppi build/particle_filter install/particle_filter \
           build/state_estimation install/state_estimation build/state_estimation_msgs install/state_estimation_msgs
    colcon build --symlink-install --packages-select state_estimation_msgs state_estimation particle_filter mppi
    source install/setup.bash
    readlink -f install/mppi/share/mppi/launch/race3_real_launch.py    # must print .../src/RoboRacer_B_est/mppi/...

`--symlink-install` makes config/launch edits apply at the next launch without a rebuild, and makes the debug
launch use this copy's recorder (run folders land in `RoboRacer_B_est/mppi/data/`, not `src/RoboRacer/mppi/data/`).
mppi_bringup (maps, racelines), mpc and the rest still build from `RoboRacer_B`.

Back to the old build:

    cd ~/f1tenth_ws
    touch src/RoboRacer_B_est/COLCON_IGNORE
    rm src/RoboRacer_B/mppi/COLCON_IGNORE src/particle_filter_notf/COLCON_IGNORE
    rm -rf build/mppi install/mppi build/particle_filter install/particle_filter \
           build/state_estimation install/state_estimation build/state_estimation_msgs install/state_estimation_msgs
    colcon build --symlink-install --packages-select particle_filter mppi
    source install/setup.bash

## Files changed in the copy (vs RoboRacer_B/mppi and the state-estimation branch)

| file | change |
|---|---|
| `mppi/config/mppi_params.yaml`, `mppi_params_kinematic.yaml` | `estimator: pf` + comment block (top level; mppi_node and the predictor ignore it) |
| `mppi/launch/race3_real_launch.py` | args `estimator`, `check_estimator`; detector/predictor/MPPI built in an OpaqueFunction with the estimator's pose topic, pose_offset, delay_comp, laser_x_offset; graph check |
| `mppi/launch/race3_real_debug_launch.py` | same check before the recorder starts; passes `--estimator=<name>` to the recorder |
| `mppi/tools/run_recorder_real.py` | `--estimator`; saved in meta.json; records `/state_estimate` + 1A topics; 1A runs scored on `/state_estimate` (raw `odom`, `est`); car_summary checks pose_offset / laser_x_offset per estimator and reports `/state_estimate` rate and jumps |
| `mppi/package.xml` | exec_depend state_estimation |
| `mppi/tools/run_analysis.py` | (fix 12-04 ~19:15) loads the shared helper from `RoboRacer_B/mpc/tools` when the copy has no `mpc/`; before the fix the copy's recorder saved no summary.txt/laps.csv/run.png (car_summary only). Reports of runs 19-01-18 and 19-06-52 were regenerated |
| `state_estimation/state_estimation/estimators.py` | names `pf` (alias `race`), 1A, 1B, 1C, 2A; reads `estimator:` from the MPPI config; `check_running()` graph check |
| `state_estimation/launch/estimation_launch.py` | estimator from the config file (no more ESTIMATOR constant); `config`, `viz_tf` args; `shadow` default false |
| `state_estimation/config/estimators/` | `race.yaml` -> `pf.yaml`; `mppi:` sections in pf, 1A, 1B |
| `particle_filter/config/localize.yaml` | = particle_filter_notf's (publish_tf false, map levine_2nd); `maps/race3.*` added |

## Tested (2026-12-04 evening, car off, ROS_DOMAIN_ID 77, Jetson)

- state_estimation unit tests: 43 passed. Scratch build of the 4 packages (`--symlink-install`): OK, 1 min.
- Replay of `src/RoboRacer/mppi/data/2026-12-04_16-21-19/bag` (Levine, up to 2.45 m/s; /scan, /odom, IMU, VESC,
  /tf, /initialpose only) through the new launches, with MPPI running on the replay:
  - pf: estimation launch -> map_server, particle_filter, viz_tf. MPPI with `estimator:=1A` refused (error names
    the fix). MPPI default (pf): pose_offset 0.27, delay_comp 0.20, detector laser_x_offset 0.0 and
    ego_odom_topic /pf/pose/odom, mppi_node subscribed to /pf/pose/odom; /drive 13.1 Hz.
  - 1A through a config file with `estimator: 1A` (config:= to both): chain up (sensor_prep, ekf1, particle_filter,
    state_assembler, viz_tf); /state_estimate 23.6 Hz, chain PF 11.4 Hz. MPPI with the default config (pf) refused.
    Debug launch with the 1A config: pose_offset 0.0, delay_comp 0.14, detector 0.27 and /state_estimate, mppi_node
    subscribed to /state_estimate; /drive 11.8 Hz (car run with pf: 11.3 Hz); recorder run folder in this copy with
    meta estimator 1A, raw odom from /state_estimate, car summary per estimator. /state_estimate 21.1 Hz median,
    longest gap 374 ms (car PF in the original run: 25 Hz, 186 ms) under replay load (bag play + chain + MPPI +
    recorder on one Jetson).
  - Jumps in that replay: 2 at the bag's /initialpose re-inits, 1 of 0.41 m at t = 50.2 s with wheel speed 0 while
    the PF pose drifted ~0.8 m (car apparently moved by hand near (-5.3, 23.1)): from the chain's PF, not the switch.
  - The test run folder `mppi/data/2026-12-04_18-29-24` (note "TEST bag replay ...") is not a car run: delete it.
- NOT tested: anything on the car; CPU/rates on the car with MPPI + 1A (stand check); 1A above 2.3 m/s; 1A on
  race3; a pf-mode replay comparison of the fork against particle_filter_notf on today's data.

## Next (from the plan)

1. Stand check on the car: both estimators with MPPI running (`controller:=true`, wheels off the ground or LB not
   held): /state_estimate 25 Hz, MPPI /drive rate and /mppi/stats callback time vs pf.
2. >= 3 laps each at v_max 3 on Levine, pf vs 1A, recorder on.
3. Saturday B0 on race3 (set `map: 'race3'` in this copy's localize.yaml).

## CHANGES_12_4.md entry (to add to RoboRacer_B/CHANGES_12_4.md once kept)

Problem: the MPPI car runs used the solo particle filter (/pf/pose/odom); on Levine with the MPC (11-18/19) the
1A estimator (EKF + PF) tracked better in all three same-day pairs (2.9-3.2 vs 4.1-4.9 cm, 6.2-6.4 vs 8.1-8.6 cm,
2.6-3.0 vs 3.1 cm) with far fewer pose jumps (0-3 vs 8-14) and less MPC-input jitter (p95 52-58 vs 75-83 mm).
Change: estimator switch (`estimator: pf | 1A` in the MPPI config) in RoboRacer_B_est (see this file).
Tested: see "Tested" above.
