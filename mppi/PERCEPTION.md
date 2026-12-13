# Real-car opponent detection and prediction

The race3 launches default to `opponent_lidar_detector_node_4_car` (C++).
`detector:=python` selects `opponent_4_car_detector.py`, which is now installed
by CMake. Both feed the existing `opponent_predictor_node.py`. Its three slots
use one shared path-prediction implementation.

## Controller interface




source ~/f1tenth_gpu_ws/gpu_env.sh

ros2 launch mppi race3_real_debug_launch.py map:=race3_final \
  raceline:=race3_final/race3_final_s36_m40_mu32_v375.csv v_max:=3.75 estimator:=1A \
  config:=$HOME/f1tenth_gpu_ws/src/RoboRacer_B_est/mppi/config/mppi_params_opptrack_gpu.yaml \
  note:="lower straight steering noise (U_STD 0.15, KAPPA 0.25)"


No controller changes are needed. These topics and message types are preserved:

| Producer | Topics | Message |
| --- | --- | --- |
| Detector | `/opponents/detection_odom_0`, `_1`, `_2` | `nav_msgs/msg/Odometry` |
| Predictor | `/opponents/predicted_path_0`, `_1`, `_2` | `nav_msgs/msg/Path` |

Detections remain in `map`, with estimated center position, raceline-tangent
heading, and forward progress speed. Their timestamp now represents the middle
of the scan after applying the configured beam-time correction. Predictions
remain in `map`, with the current pose followed by 20 future poses at 0.1 s
spacing by default. Empty paths still clear stale predictions. Existing legacy
single-opponent, aggregate, estimated-odometry, marker and debug topics remain.

## Timing and geometry fixes

Both detectors accept `scan_stamp_at_end` (default false when run directly) and
`beam_time_offset` (default 0 seconds). The real-car launch defaults to end-of-sweep
stamps, matching the earlier SICK setup documented in `mpc/`; the sim launch
keeps first-beam stamps. The current car driver's convention still needs
confirmation. Override it with `scan_stamp_at_end:=false` if it publishes
standard first-beam timestamps. Do not copy the older 0.04 s correction without
measuring it for this setup.

The Python detector now interpolates timestamped odometry for each beam rather
than using the latest pose for the whole scan. Both implementations reject
invalid timing and scans outside the available pose history (allowing the
existing configurable `max_pose_time_error`, default 0.10 s). Frame checks accept
`/map` and `map` as the same frame, but reject unrelated frames. The Python map
lookup also handles a rotated occupancy-grid origin and negative map bounds.

Stationary predictions preserve both track progress and lateral offset instead
of sliding toward the racing line. Moving opponents retain the existing
constant-progress-speed and lateral-decay model. Each predictor reinitializes
after a detection gap longer than `track_reset_timeout` (default 0.8 s, matching
the detector's slot expiry), so a reused slot does not inherit an old speed.
If detector `track_timeout` is changed, set the predictors' `track_reset_timeout`
to match. Duplicate and out-of-order measurements are ignored.

## Build and inspect on the car

Run from the ROS workspace containing `src/RoboRacer_B`, with ROS sourced:

```bash
colcon build --symlink-install --packages-select mppi
source install/setup.bash
```

Start the car stack and particle filter on the matching race3 map as usual.
Then run only detection and prediction, without starting this launch's MPPI:

```bash
ros2 launch mppi race3_real_launch.py detector:=cpp controller:=false
# Or test the Python implementation separately:
ros2 launch mppi race3_real_launch.py detector:=python controller:=false
```

Do not run both detectors together: they publish on the same topics. Confirm
that no other controller launch is running when doing perception-only checks.
Inspect the actual node names and parameter values with `ros2 node list` and
`ros2 param dump <node-name>`; do not infer the active implementation from a
source filename alone.

Place a stationary opponent/box ahead, then beside the racing line. Check the
detection markers against its measured map location and verify the predicted
path stays at the object. Remove it and confirm the path becomes empty after
the 1.5 s default stale timeout. Repeat while the ego car moves slowly, then
with a moving opponent, recording `/scan`, `/map`, `/pf/pose/odom`, the three
detection-odom topics and the three predicted-path topics for replay.

No real-car detection, overtaking, or collision-avoidance result is established
by the offline tests. Confirm scan timing and map alignment before tuning
passing behavior.

## Offline regression checks

With NumPy installed, from the repository root:

```bash
python3 -m unittest discover -s mppi/test -v
c++ -std=c++17 -Wall -Wextra -Werror -pedantic mppi/test/test_scan_timing.cpp -o /tmp/scan_timing_test
/tmp/scan_timing_test
```

The Python suite uses message/Node doubles around the actual callbacks and
checks detection-to-prediction messages for all three slots, scan deskew,
frame/map geometry, invalid and stale inputs, stationary/moving objects and
slot reuse. The C++ test covers the timing helper used by the active detector.
Both are registered for `colcon test --packages-select mppi` as well; that needs
the ROS test dependency `ament_cmake_pytest`. A full ROS build and real-car bag
replay remain separate validation steps.
