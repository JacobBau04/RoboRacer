# Side patches (not in the code)

Each script patches a copy of a file in place: `python3 <patch>.py <file>`. Results are in `FRENET_REPORT.md` ("Session 3 update" and the side-experiment sections); runs are in `mppi/data/frenet_trials.csv` under the test label. To test one on the sim, use `mppi/data/frenet_work/side_test.sh` (node) or `side_test_launch.sh` (launch); both restore the install afterwards.

| Patch | Target | What it does | Test label(s) | Result (vs the final code) |
|---|---|---|---|---|
| `trimodal_patch.py` / `trimodal.diff` | `mppi/scripts/mppi_node.py` | behind / left / right sample modes near an opponent (`TRIMODAL`) | TRI-1, TRI-2 | passed 19/19 (hysteresis count), same pass time; +2.7 ms. TRI-2 (sticky) worse |
| `predictor_oos_patch.py` | `mppi/launch/sim_lev_blocked_launch.py` | predictor `out_of_sight_profile_speed_blend` 0 | SIDE-OOS | no measurable effect |
| `predictor_kf_patch.py` | `mppi/launch/sim_lev_blocked_launch.py` | predictor `kf_measurement_var_v` 1e6, `position_snap_alpha` 0 | SIDE-KF | prediction error at 1 s 0.43 → 0.33 m (p = 0.024); driving not distinguishable. **Recommended for the car after a bag check** |
| `oppcost_patch.py` | `mppi/scripts/mppi_node.py` | opponent cost shape (`OPP_COST_SHAPE` quadratic / inverse), `OPP_INV_EPS`, second ego point `OPP_FRONT_POINT_M`; defaults = current cost | OC-W150, OC-R045, OC-INV, OC-FRONT | inverse w 10: passes 2.7 vs 3.5 s but single wall touches; the rest worse |
| `speedup_patch.py` | `mppi/scripts/mppi_node.py` | exact Frenet split via the nearest reference vertex (`FRENET_EXACT_FAST`), skip the zero-weight progress term (`SPEED_SKIP_ZERO`) | SPEED-2048 (with `T` 2048) | same plans, `mppi_step` −17% at T 1024; T 2048 drove worse (wall hits 5/6 runs) |
| `tri_summary.py`, `tri_test.py` | – | trimodal per-run summary / offline checks | – | – |
| `wallnear_patch.py` | `mppi/scripts/mppi_node.py` | wall weight × up to `WALL_MULT_NEAR` (3) alongside an opponent, ramped with the d weight (float32 arg `w_wall`, logged as `w_wall`); against the "squeezed between the opponent and the wall" failure | WALL3-NEAR116, WALL3 | WALL3-NEAR116: much worse (wall hits 6/6 runs, 14 drops vs 2/6, 3 for D_NEAR 1.16 alone); WALL3 alone: see FRENET_PROGRESS.md |
