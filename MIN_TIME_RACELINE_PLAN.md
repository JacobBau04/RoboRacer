# Minimum-time raceline plan (later)

**Status:** planned 2026-11-29. Not started. Do this after `FRENET_PLAN.md` Part A (the `min_curv_raceline` line), so there's a line to compare against.
**Tool:** `~/sim_ws/src/global_racetrajectory_optimization`, a fork of TUM's `global_racetrajectory_optimization` with F1TENTH parameters.
**Environment:** already set up and tested (see "Python environment" below).

---

## What it is and why

- **Minimum curvature** (what `min_curv_raceline` does) chooses only the path, making it bend as little as possible. The speed profile is computed afterwards. It's quick, but it's a stand-in for "fast", not lap time itself.
- **Minimum time** chooses the path and how to drive it (steering, drive force, brake force) together, so that the lap time is as short as possible. It obeys a car model, the track edges, and grip, force, power and steering limits. It's one large nonlinear optimization: CasADi sets it up and the IPOPT solver solves it, in minutes rather than seconds.
- **Where they differ:** they're close in corners at the grip limit. They differ where the car is limited by acceleration or braking rather than grip.
- **"Optimal" only for its own model and parameters.** If those don't match the sim or the car, the line can be too fast to follow, or not actually the fastest.

---

## Python environment (done 2026-11-29)

**What it is:** a virtual environment (venv) is a folder with its own Python and its own packages.
- This repo was written for old package versions: numpy 1.18, scipy 1.3, casadi 3.5, matplotlib 3.3.
- `requirements.txt` **pins** them, meaning it lists exact `==` versions.
- Those versions don't install on Ubuntu 24.04's Python 3.12, so the venv uses Python 3.8.
- Keeping it separate means they can't break `~/sim_ws/.venv` (JAX, ROS tools), and the reverse.

**What was installed** (no sudo, nothing system-wide):

| Path | What |
|---|---|
| `~/.local/share/uv-bootstrap` | `uv`, a fast tool for creating venvs and installing packages |
| `~/.local/share/uv/python` | a self-contained Python 3.8.20 that `uv` downloaded |
| `~/venvs/gtraj38` | the venv, with the repo's pinned packages |

- `quadprog` was changed from 0.1.7 to **0.1.9**, as the README says. 0.1.7 installs but fails on import (`undefined symbol`), and that error was reproduced. pip/uv will warn that `trajectory-planning-helpers` asks for 0.1.7; that warning is safe to ignore.
- It's kept outside `~/sim_ws/src` so `colcon` doesn't scan it.
- **Tested:** all packages import, the repo's own modules import, and a small IPOPT problem solves correctly.
- **To remove it:** delete the 3 folders above.

**Run:**
```bash
source ~/venvs/gtraj38/bin/activate
cd ~/sim_ws/src/global_racetrajectory_optimization
python main_globaltraj.py        # results go to outputs/ (outputs/traj_race_cl.csv)
deactivate
```
If the plot windows crash, run it from a normal terminal instead of VS Code's (the snap GUI issue), or set `MPLBACKEND=TkAgg`.

---

## Steps in order

1. **Prepare the input track** (see "Input track").
2. **Set the parameters** (see "Parameters"), with one friction value for the whole map.
3. **Run the minimum-time optimization.** Check the predicted lap time and the plots.
4. **Convert the output to the `lev_blocked.csv` format** (see "Output conversion").
5. **Check the file** the same way as in `FRENET_PLAN.md` A1, plus the wall clearance on the map.
6. **Test it in the sim** against the `min_curv_raceline` line with the same limits (see "Tests").

---

## Input track

- **Don't use the repo's `inputs/tracks/levine.csv`.** It's from a different Levine map in a different frame (x −21…3, y −2.8…14.7), while the sim's maps span x −13.7…10, y −0.4…8.8.
- **Use the Lab 5 centerline:** `~/sim_ws/src/ese-6150-lab-5-pure-pursuit-group-12/pure_pursuit/waypoints/levine_centerline.csv`.
  - It's in the sim frame, counter-clockwise, and starts at `lev_blocked`'s s = 0 (0.03, −0.07). Its widths were measured from the map.
  - It's actually `lev_blocked`'s path, 61.78 m, used as a reference line. That's fine: the optimizer only needs a reference line with widths to each side.
  - Convert it from `,` to `;` (this fork reads `;`), and copy it into `inputs/tracks/` under a new name, e.g. `levine_blocked.csv`. Set `file_paths["track_name"]` in `main_globaltraj.py` to that name.
- **Width caveat.** The widths were measured straight sideways from the line. At 24 of 499 points the nearest wall is more than 10 cm closer than the listed width. The worst is 0.77 m at (−13.71, 3.62), the notch where the 2026-11-28 contact happened. The optimizer can't see those walls, so check the output line against the map (step 5). If it gets too close, shrink the widths at those points and run it again.

---

## Parameters (`params/racecar.ini` and `main_globaltraj.py`)

Values are compared with the sim's F1TENTH parameters (`f1tenth_gym/envs/dynamic_models/__init__.py`).

| Parameter | Fork value | Change to | Why |
|---|---|---|---|
| `veh_params.dragcoeff` | 0.75 | **0** | The sim has no air drag. Drag here is 0.75·v² N, which is 5 m/s² of braking at 5 m/s on a 3.74 kg car. |
| `vehicle_params_mintime.liftcoeff_front` / `_rear` | 0.45 / 0.75 | **0 / 0** | The sim has no downforce. These add 1.2·v² N, which nearly doubles the grip at 5 m/s. |
| `tire_params_mintime.c_roll` | 0.013 | **0** | The sim has no rolling resistance. |
| `veh_params.width` | 0.254 | **0.31** | The sim's car width |
| `veh_params.v_max` | 20 | **= MPPI `MAX_SPEED`** | Same reason as the `min_curv` line |
| `veh_params.curvlim` | 3.14 | **≈ 1.2** | tan(`MAX_STEER` 0.38) / wheelbase 0.33 |
| `vehicle_params_mintime.delta_max` | 0.42 | **0.38** | MPPI's `MAX_STEER` (the sim allows 0.4189) |
| `vehicle_params_mintime.t_delta` | 0.2 | **0.13** | Sets the steering rate limit to delta_max / t_delta. The sim's limit is 3.2 rad/s. |
| `vehicle_params_mintime.cog_z` | 0.084 | **0.074** | The sim's center-of-gravity height `h` |
| `vehicle_params_mintime.f_drive_max` | 70 N | **35.6 N** | m × a_max = 3.74 × 9.51 (the sim's acceleration limit) |
| `vehicle_params_mintime.f_brake_max` | 20 N | **35.6 N** | The sim brakes at up to −9.51 m/s² |
| `vehicle_params_mintime.power_max` | 230 W | **≈ 260 W** | Above 7.32 m/s the sim limits acceleration to 9.51 × 7.32 / v, which equals 3.74 × 9.51 × 7.32 ≈ 260 W |
| `optim_opts_mintime.mue` | 0.6 | **1.0489** | **The single friction value** (the sim's `mu`). The caps in the next row are what keep the line conservative. |
| `optim_opts_mintime.safe_traj` | false | **true**, with `ax_pos_safe` 3.2, `ax_neg_safe` −3.0, `ay_safe` 3.92 | Your car's limits. They're applied jointly, as an ellipse: braking and cornering hard at the same time aren't both allowed at full value. |
| `optim_opts_mintime.width_opt` | 0.8 | keep **0.8** (at least 0.72) | Keeps the line 0.4 m from each edge, which covers MPPI's 0.36 m wall bubble |
| `stepsize_opts.stepsize_prep` / `stepsize_reg` | 1.0 / 1.0 | **about 0.25** | Levine's tightest corner has a radius of about 0.9 m, so 1 m steps are too coarse |
| `stepsize_opts.stepsize_interp_after_opt` | 1.0 | **0.1** | Output point spacing |
| `mintime_opts.var_friction` (`main_globaltraj.py`) | None | keep **None** | One friction value for the whole map |
| `pwr_params_mintime.pwr_behavior` | false | keep **false** | No powertrain model |

**Leave these as they are:**
- `track_width_*` (the sim is single-track; it only affects load transfer here)
- `k_roll`, `k_brake_front`, `k_drive_front`, `t_drive`, `t_brake`
- the tire `B` / `C` / `E` / `eps` / `f_z0`. The sim's tires can't be matched (see the next section), and with the `safe_traj` caps well below grip they barely matter.

**Smoothing penalties** (`penalty_delta` 10, `penalty_F` 0.01): these trade lap time against smooth steering and forces. If the line looks over-smoothed or the predicted lap time is much worse than the `min_curv` line's, lower them.

---

## How the physics compares

| | This optimizer | f1tenth_gym sim | MPPI |
|---|---|---|---|
| Model | four wheels, with weight transfer | single-track (bicycle); kinematic below 0.5 m/s | kinematic bicycle, no slip |
| Tires | nonlinear; grip saturates at μ·F_z, braking and cornering share it | **linear**: force grows with slip angle and never saturates | none |
| Drag, downforce, rolling resistance | yes (set to 0, see above) | none | none |
| Acceleration limits | force and power limits | ±9.51 m/s², reduced above 7.32 m/s | `MAX_ACCEL` / `MIN_ACCEL` |

**Will it work in the sim?** It should, if the `safe_traj` caps are conservative:
- With the caps well below grip, the line's shape is set mostly by the caps, so the tire-model differences matter little.
- In the sim the car never runs out of grip, but it slips more as lateral acceleration rises. MPPI's model ignores slip, which is why a_y stays low (3.92). The earlier failure was a line at the grip limit (a_y 10.3) giving 23 wall hits.
- Expect results close to the `min_curv` line at the same limits, differing mainly where the car is limited by acceleration or braking rather than grip.

---

## Output conversion (to the `lev_blocked.csv` format)

The optimizer writes `outputs/traj_race_cl.csv` with 7 columns (`s; x; y; psi; kappa; vx; ax`), a `; ` delimiter and its own header.

**Use a separate converter script**, run with the sim's `.venv`, so the optimizer stays unchanged and the converter works with any generator. Reuse the `lev_blocked` writer you add to `min_curv_raceline` in `FRENET_PLAN.md` A1. The converter should:

1. Read `traj_race_cl.csv`.
2. **Check the heading convention.** TUM's convention is probably 0 = north (ROS yaw − π/2). On a straight along +x, psi should be about −π/2. Simplest: recompute psi and kappa from x/y.
3. **Resample to exactly even spacing,** about 0.1 m, with spacing = track length / number of points so the last-to-first segment matches too. Recompute s, and interpolate vx and ax.
4. **Rotate the rows so s = 0 is the point nearest (0.03, −0.07),** so lap times are measured from the same place as `lev_blocked`.
5. **Add `w_tr_right_m` / `w_tr_left_m`** measured from the map along each point's normal.
6. **Write the file:** 3 `#` header lines (put the optimizer settings and predicted lap time on line 1 or 2), `;` delimiter, 9 columns in `lev_blocked` order, no repeated closing point.

Then switch the stack to it exactly as in `FRENET_PLAN.md` A2.

---

## Tests

Use the `FRENET_PLAN.md` A-T3 setup (speeds matched) and the same test procedure, with both lines at the same limits (a_y 3.92, a_x 3.2, braking −3.0, same `v_max`):

1. **Solo:** 3 runs of 90 s each, for the `min_curv` line and the minimum-time line. Compare lap time, wall hits, lateral error, and each optimizer's predicted lap time with the actual one.
2. **With an opponent:** runs until at least 10 encounters per line. Compare overtakes per encounter, contacts and wall hits.

Keep whichever is faster with no extra wall hits. If you switch lines partway through `FRENET_PLAN.md` Part B, rerun its baseline tests first.

---

## Open questions

- How long the solve takes at 0.25 m steps on Levine, and whether `warm_start` helps on re-runs.
- Whether `reopt_mintime_solution` (smoothing with a minimum-curvature pass) helps MPPI track the line.
- Later: the powertrain model (`pwr_behavior`), and per-area friction (`var_friction`) for the real car.
