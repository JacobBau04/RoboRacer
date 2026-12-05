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
