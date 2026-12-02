# Race-ready copy B (2026-12-02): copy A + tonight's tested improvements

Made from copy A (itself the car copy 0ec7208 + the car's patch + last night's recommendation). No git commits.
Full analysis: ~/houston_night/RESULTS2.md (night 2), ~/houston_night/RESULTS.md (night 1).

## Same as copy A
MPPI "P" weighting (one weight per sample, temperature chosen for ESS 50), correlated steering noise 0.9, steering
post-map from the measured gain table, guarded minimum start command 0.45 m/s, MAX_STEER 0.38, max_steer / night_cfg
launch args, the 2026-11-30 behaviour one documented override away (checked bit-identical).

## New in B
| What | Default | Why (sim evidence, car-matched sim incl. the car's measured speed response) |
|---|---|---|
| Launch arg `v_max` = raceline top speed = MPPI MAX_SPEED (node param `max_speed`) | 8 | A (top speed 3): 25.95 s laps; B: 24.0 s (-7.4 %), 10/10 robustness runs clean |
| Raceline race3_s36_m40_mu30_ax20_v8.csv (v_max 8) / ..._v5 (v_max 5); v_max 3 = copy A's line | auto from v_max | grip 0.30 for margin + corner-exit acceleration 2.0 m/s^2: the 3.2 m/s^2 lines touched the T4 exit wall at -20 % grip (3-6 contacts/run); these are clean there |
| max_steer:=0.35 -> the car's race3_raceline at 3 m/s | | no faster line was tested at 0.35 rad |
| Extra options in mppi_node.py, all OFF by default: ACCEL_NOISE_CORR, NODE_SPEED_LOOKAHEAD, OPP_BODY (+OPP_BODY_R), NODE_MPC_SMOOTH, overridable HEADING/VELOCITY_PENALTY and OPPONENT_BUBBLE | off | tested tonight, none improved the car in sim (see RESULTS2.md) |
| sim only: bridge copy with the car's fitted speed loop (sim configs m38L*) | | the gym's speed controller was ~8x slower than the car's |

## How to run on the car
Build as usual (`colcon build --packages-select mppi mppi_bringup`), then:
- `ros2 launch mppi race3_real_debug_launch.py v_max:=3`  -> exactly copy A's driving (start here)
- `ros2 launch mppi race3_real_debug_launch.py v_max:=5`  -> top speed 5 on race3_s36_m40_mu30_ax20_v5
- `ros2 launch mppi race3_real_debug_launch.py`           -> top speed 8 (default) on race3_s36_m40_mu30_ax20_v8
- Faster option (fewer sim runs): `raceline:=race3/race3_s36_m40_mu35_ax20_v8.csv` (23.3 s in sim)
- `max_steer:=0.35` -> 0.35 rad on the car's raceline at 3 m/s
- Back to the 2026-11-30 behaviour: `max_steer:=0.35 v_max:=3 night_cfg:='<OLD_BEHAVIOUR_CFG in mppi_node.py>'`
Check the MPPI log line "HOUSTON NIGHT overrides ... MAX_STEER 0.38 MAX_SPEED 8.0 WEIGHTING ess".

## Sim validation
See RESULTS2.md "Copy B validation".
