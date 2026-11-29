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
