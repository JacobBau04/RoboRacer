# Sim-to-real notes

Things that work in the sim but need checking on the car. Each entry is something to check on the car:
**change, why, risk, how to check, status**. Update the status when it's been checked.

---

## 1. Detector `laser_x_offset`: 0.0 on the car, 0.275 only in the sim

- **Change:** `sim_lev_blocked_launch.py` sets `laser_x_offset: 0.275` on the 4-car detector. `lev_real_launch.py` keeps `laser_x_offset: 0.0`. Don't copy the sim value to the car.
- **Why:** the detector moves each LiDAR point into the map frame using the car's pose.
  - In the sim, the pose (`/ego_racecar/odom`) is at the rear axle, and the LiDAR is 0.275 m ahead of it. Without the offset, every point lands 0.275 m too far back, wall points miss the wall mask, and they show up as phantom opponents: 13 phantom events in 3 laps with 0, and 0 in 58 trials with 0.275 (2026-11-28).
  - On the car, the particle-filter pose (`/pf/pose/odom`) is already at the LiDAR, so no offset is needed.
- **Risk:** with 0.275 on the car, the points shift 0.275 m forward instead. You'd get phantoms near walls and opponent positions about 0.275 m off.
- **How to check:**
  1. Confirm the particle filter's pose frame is the LiDAR frame (its config, or `ros2 run tf2_ros tf2_echo`).
  2. Park a second car about 2 m straight ahead at a measured distance. Echo `/opponent/detection_odom` and compare the detected position with the measured one. They should agree within about 0.1 m.
  3. Do the solo phantom check in entry 3.
- **Status:** sim done (0.275). Car not checked.

---

## 2. `max_cluster_points` 600 must also go in `lev_real_launch.py` (single-opponent detector)

- **Change:** the sim launch sets `max_cluster_points: 600` on `opponent_lidar_detector_node_4_car`. But `lev_real_launch.py` runs a different detector, `opponent_lidar_detector_node`, the single-opponent version. That one has the same 80-point default (and a 0.9 m size limit instead of 0.78 m). So `max_cluster_points: 600` needs adding to its parameter dict in `lev_real_launch.py` too.
- **Why:**
  - The detector rejects clusters with more than `max_cluster_points` points. A car's rear face fills about 0.31 / (range × 0.0044 rad) beams: about 70 at 1 m and about 350 at 0.2 m.
  - With 80, the detector goes blind to a car closer than about 1 m.
  - Sim, one opponent, cap 2.5 (2026-11-28): opponent detected 35% → 82% of the time, and time spent pushing the opponent 193 s → 8.5 s.
- **Risk:**
  - A LiDAR with a similar angular resolution (about 0.25° per beam) has the same blindness, so the car needs this too.
  - It must go in together with the reachable reference (entry 4). With 600 alone, the car sees the opponent and swerves into the wall: wall-pinned time went from 35 s to 91 s in the sim.
  - Raising the limit also raises the phantom risk; see entry 3.
- **How to check:** put a car (or a box about 0.3 m wide) 2 m, 1 m, 0.5 m and 0.3 m in front of the stopped car. Echo `/opponent/detection_odom` at each distance: it should report a detection every time.
- **Status:** sim done (4-car detector). With the reachable reference and the weak-type fix (2026-11-28, 6 trials, opponent 1.5 / 1.85 / 2.2 m/s): detected 93–99% of the time, 0 wall hits, 5 short contacts (3.9 s in total), 0 phantoms. Not yet added to `lev_real_launch.py`. Car not checked.

---

## 3. Phantom risk from `max_cluster_points` 600 (untested)

- **Change:** none. This is a risk created by entry 2.
- **Why:** the 80-point limit also threw away leftover wall pieces: wall points that the wall mask didn't remove. Now only the size limit (0.78 m on the 4-car detector, 0.9 m on the single-opponent one) and the distance-from-raceline check reject them.
- **Risk:**
  - On the car, localization error can leave wall points that aren't masked, and those can now pass as an opponent.
  - The sim's pose is perfect, so this case never came up there: 0 phantoms in 30 opponent trials with 600.
  - A phantom ahead makes MPPI brake or swerve.
- **How to check:**
  1. Drive solo on the car with no opponent on the track. Every message on `/opponent/detection_odom` is then a phantom.
  2. Count them, and note where they are relative to the walls; record a bag and plot them on the map.
  3. If phantoms appear near walls, first try a larger wall mask (`wall_inflation_radius`) or a smaller `max_cluster_extent`. Don't lower `max_cluster_points` back to 80.
- **Status:** car not checked.

---

## 4. The reachable reference needs a real measured speed

- **Change:** `MPPIConfig.REF_MODE = 'reachable'` (in `mppi_node.py`; the function is `calc_reachable_ref_trajectory` in `mppi_utils.py`).
  - The reference keeps the same path along the raceline.
  - Its speed starts at the car's measured speed and changes by at most `MAX_ACCEL·DT` / `MIN_ACCEL·DT` per step (±0.3 m/s).
  - It aims for the raceline speed, capped at `MAX_SPEED`.
  - `REF_MODE = 'time'` is the original: the waypoints' own speed, 4.1–7.6 m/s on lev_blocked.
- **Why:** with the original, the reference ran far ahead of a car capped at 2.5 m/s. Behind a slower opponent, slowing down looked expensive, so MPPI squeezed past into the wall. With the reachable reference, sim with one opponent (2026-11-28), wall hits went 8–10 → 0.
- **Risk:**
  - The reference now starts at `twist.twist.linear.x` of the odometry MPPI receives. On the car that's `/pf/pose/odom` (remapped in `lev_real_launch.py`).
  - If that speed is 0, stale or very noisy, the reference starts from the wrong speed. At a stuck 0 it would ask for only +0.3 m/s per step from a standstill, every step.
  - It also uses `MAX_ACCEL` / `MIN_ACCEL` (3.0 / −3.0) as the car's limits. The car measured 3.2 / −3.0, but its braking response is slower than the sim's, so the reference may slow down faster than the car can.
- **How to check:**
  1. Drive at a steady known speed and run `ros2 topic echo /pf/pose/odom --field twist.twist.linear.x`. It should match the commanded and wheel speed (compare with the VESC `/odom`) and not sit at 0.
  2. With `publish_debug` on, compare `v` and `v_ref0` in `/mppi/stats`: `v_ref0` should equal `v`.
- **Status:** sim done (2026-11-28, cap 2.5): solo 3/3 laps, 0 wall hits, 25.19 s (24.88 s with the original); one opponent, 6 trials, 0 wall hits. The car follows rather than passes (0 overtakes in 25 encounters); passing needs a passing line on top. Car not checked.

---

## 5. JAX recompile stall when the first opponent appears (fixed; check only)

- **Change:** the "no opponent" placeholder arrays in `mppi_node.py` are `jnp.full(..., 1000.0, dtype=jnp.float32)`.
- **Why:** without `dtype`, the placeholder is "weakly typed" and a real prediction isn't. So `mppi_step` recompiled when the first opponent appeared: 0.9–2 s with no `/drive`, which caused a wall hit in the sim.
- **Risk:** on the Jetson the compile would be slower than on the VM, so the stall would be longer. It's fixed, but any new opponent-related input to `mppi_step` must also be plain float32.
- **How to check:** run `ros2 topic hz /drive` while an opponent first comes into view. The rate should stay steady, with no gap of about 1 s or more.
- **Status:** fixed in code. Sim (2026-11-28, 6 opponent trials): no MPPI freeze while driving; every `/drive` gap matched a sim pause at car contact. Car not checked.

---

## 6. Frenet split of the track cost uses the cheap approximation (planned)

- **Change (planned):** split the track cost into a sideways part (d) and an along-track part (lag, the s error), each with its own weight. They're computed the cheap way, from the reference point for each step:
  - e = plan position at step t − reference point t, and ψ_t = the reference heading at point t
  - lag = e · (cos ψ_t, sin ψ_t), d = e · (−sin ψ_t, cos ψ_t)
- **Why:** it's fast. Timed on its own on the VM (2026-11-29, 1024 samples × 20 steps; `mppi_step` itself takes 12–14 ms):
  - cheap: about 0.5 ms
  - exact, projecting onto all 20 reference segments: 5.5–6 ms
  - exact, projecting onto only the ±3 segments around point t: about 3.5 ms
- **Risk:**
  - The cheap version treats the raceline near point t as a straight line. In a corner, a car on the raceline but behind its reference point gets a false d of about κ·lag²/2: in the tightest corner (κ = 1.14), 0.3 m of lag gives about 0.05 m and 1 m gives about 0.5 m. Part of the lag is also counted as d.
  - Lag is largest when the car is slower than the reference: braking, or trailing an opponent (up to about 1.3 m at the end of the 2 s horizon at 1.85 vs 2.5 m/s).
  - On the car: the Jetson is slower than the VM, so the exact version would cost more there than the times above.
- **How to check (in the sim first):**
  1. With `publish_debug` on, log for the chosen plan both the cheap and the exact d and lag, and the largest difference per callback. Compute the exact one only for the chosen plan, in the debug code, so `mppi_step` doesn't slow down.
  2. Look at the difference in corners while trailing an opponent. If the false d is often more than about 0.1 m (for scale, the mean lateral error is about 0.16 m), switch to the exact version on the ±3 segments around point t.
  3. On the car, compare `mppi_ms` in `/mppi/stats` before and after the change.
- **Status:** planned (2026-11-29). Not implemented.

---

## 7. New raceline (`frenet/lev_blocked_mincurv.csv`) and `MAX_SPEED` 8 (FRENET_PLAN Part A)

- **Change:**
  - `min_curv_raceline` line: a_y 3.92 (mu 0.4), a_x 3.2, braking 3.0, v_max 8, `safety_margin` 0.40 (line at least 0.55 m from walls).
  - `MPPIConfig.MAX_SPEED` 2.5 → 8.0 and `MAX_ACCEL` 3.0 → 3.2.
  - `sim_lev_blocked_launch.py` passes the line (`raceline` argument) to MPPI, the detector and the predictor.
- **Why:** sim lap 25.3 → 17.7 s (−30%), 0 wall hits solo (2026-11-30). The 0.40 margin matches what MPPI actually keeps from walls (0.53+ m); with 0.25 the car ran 0.39 m off the line.
- **Risk:**
  - a_y 3.92 and 3.2 / −3.0 m/s² were measured or chosen for the car, but **never driven at these speeds on the car**. The no-slip MPPI model drifts more at speed.
  - The real-car launch (`lev_real_launch.py`) still uses its own raceline and detector settings.
  - The sim car never got above about 4.9 m/s; a faster car could behave differently.
- **How to check:**
  1. Start with a lower cap, e.g. `MAX_SPEED` 4, with a line regenerated at the same `v_max` (the speeds and the line must match), and raise it in steps.
  2. Watch the lateral error and the wall distance in the run recorder.
- **Status:** sim done (2026-11-30). Car not checked.

---

## 8. Follow cap (FRENET_PLAN A-T3 fix)

- **Change:** `MPPIConfig.FOLLOW_CAP`. While an opponent is ahead (bumper gap ≥ 0) within the distance needed to slow to its speed + `FOLLOW_MARGIN` (1 m/s) at `FOLLOW_DECEL` (2 m/s²), plus `FOLLOW_BUFFER_M` (1 m), the reference speed is capped at that speed. The opponent's speed = the mean step length of its prediction over the first 0.5 s.
- **Why:** at `MAX_SPEED` 8, following a 2.3 m/s car cost so much velocity and lag cost that MPPI squeezed past into walls. Sim (2026-11-30), 9 runs with the cap vs 5 without:
  - runs with wall hits 5/5 → 3/9
  - overtaken 14 → 7
  - overtakes 26% → 56%
- **Risk:**
  - It relies on the predicted opponent speed. On the car the predictor is noisier (it underestimated speed by 0.58 m/s in the sim on 2026-11-28), and an underestimate caps too low.
  - The cap is off once alongside, so it doesn't prevent squeezes that start alongside in a corner.
- **How to check:** with `publish_debug` on, compare `follow_cap_mps` in `/mppi/stats` with the opponent's real speed while following it.
- **Status:** sim done. Car not checked.

---

## 9. d/lag split and the d-weight ramp (FRENET_PLAN Part B)

- **Change:**
  - track cost = `w_d`·d² + `TRACK_LAG_PENALTY`·lag², measured from reference point t (cheap method, entry 6)
  - `w_d` passed into `mppi_step` as float32
  - d-weight ramp near an opponent (`D_RAMP`, `W_D_NEAR`, `D_FAR`, `D_NEAR`, `MERGE_START`, `MERGE_END`)
- **Risk:**
  - The cheap d/lag error was 0.16 m on average in the sim at speed (entry 6), because the reference runs ahead of the car.
  - The ramp depends on detecting the opponent early enough: about 3 m before the gap closes.
  - On the car, a detection dropout makes `w_d` jump back to full.
- **How to check:** `w_d` and `opp_gap_m` in `/mppi/stats` while following an opponent.
- **Exact split (`FRENET_EXACT` True, 2026-11-30):** projects each plan point onto the 20 reference segments. In the sim, `mppi_step` went 7 → 12–18 ms. **On the Jetson, time `mppi_step` first**; if it's too slow, set `FRENET_EXACT` False (the cheap split, 0.12–0.16 m error at speed) or restrict the projection to nearby segments.
- **Status:** sim done (B-T5, 12 opponent runs: 0 wall hits, 33 of 34 catches passed with the hysteresis count, entry 10). Car not checked.

---

## 10. Session 3 side tests (2026-11-30): what matters on the car

- **Measuring passes:** don't use the run analysis's "overtakes / encounters". It counts every re-entry into 3 m behind. Use `mppi/data/frenet_work/encounters.py` (hysteresis episodes: passed / dropped back / unfinished, plus the pass time). On car bags it needs the opponent's true pose, so a second car with its own localization, or count by hand.
- **Pass speed vs wall safety:** in the sim, every change that frees the car sideways near the opponent (1/dist opponent cost, `D_FAR` 5, `D_NEAR` 1.16) passed faster but touched walls "squeezed between the opponent and the wall" (9/24 runs vs 0/12). **On the car, keep the B-T5 values** (`D_NEAR` 0.58, `D_FAR` 3, quadratic cost 450, bubble 0.3) until wall clearance alongside an opponent has been checked.
- **Don't enlarge `OPPONENT_BUBBLE`** to cover the car's length (0.45 made the side gap look blocked: 1 pass in 16 catches). Pre-pass corner clips (front corner vs the opponent's rear corner) are the open contact problem.
- **Predictor filter (SIDE-KF, launch parameters `kf_measurement_var_v` 1e6, `position_snap_alpha` 0):** 1 s prediction error 0.43 → 0.33 m in the sim. Recommended for the car; first replay a car bag and compare `pred_err`, because the car's detections are noisier and a position-only speed estimate reacts more slowly.
- **Timing / Jetson:** the exact split costs about +3.3 ms per `mppi_step` on the VM; `side_patches/speedup_patch.py` gives the same plans 17% faster (nearest-vertex projection + skip the zero-weight progress term). **On the Jetson, time `mppi_step` with and without the patch first.** **Don't raise `T` to 2048:** in the sim it made wall squeezes much more frequent (5/6 runs vs 0/12), because a stronger optimizer finds the squeeze that the cost prefers.


---

## 11. Warm start shifts the plan by a full DT every callback (found 2026-11-30; not changed)

- **What:** `odom_callback` does `self.U = vstack(U[1:], U[-1])`, a shift of one horizon step (`DT` = 0.1 s) on every callback. But callbacks run every 20–25 ms in the sim (about 40–50 Hz). So the sampling mean runs 4–5× ahead of real time, and the command sent (`U[0]` after the update) comes from a mean that was planned for about 0.1 s later.
- **Why it matters on the car:**
  - The callback rate on the Jetson will differ (slower `mppi_step`, a different odometry rate), so the misalignment changes with it.
  - The speed command is `v + U[0,0]·DT`, sent every callback, which also assumes one command per `DT`.
- **Sim evidence so far:** no link found between the loop period and wall hits (2026-11-30 check, p = 0.82). MPPI re-optimizes every callback, which hides most of the error.
- **Possible fix (untested):** shift by the elapsed time (interpolate `U` at t + dt_elapsed), or run the control loop on a timer at 1/`DT` with the latest odometry.
