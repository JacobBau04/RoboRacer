# State estimator 2 (EKF₂): plan

**Status:** planned, not started.

**Source:** section 17 ("Stage 2: EKF₂") of the stage-1 implementation plan *EKF₁ + Particle Filter, Stage 1*
(2026-11-14). Stage 1 of that plan became estimator `1A`, which drove the final race. The design below is section 17
as written. Everything added since is marked **(added 2026-12-17)**.

---

## Why a second EKF (added 2026-12-17)

Today (`1A`, and `1C` once it drives), the particle filter's pose goes to the state assembler unchecked. The assembler
moves it forward to "now" with the EKF's odometry, but nothing compares a pose update with what wheel speed and gyro
say. Three problems follow:

1. **Pose jumps reach the planner.** In one final-race-day run, six particle-filter updates in 0.3 s rotated the pose
   by 3–18° each, ending about 80° wrong, which the gyro rules out. MPPI steered correctly for the car it thought it had,
   and the car turned into the wall at the end of the long straight (README, engineering decision 7). In 24 other passes
   through the same corner, the heading stayed within 6° of the gyro. A gate on pose updates is meant to catch jumps
   like these.
2. **Late scans are predicted, not fused.** The assembler moves the latest pose forward. It does not fuse it at the time
   its scan was taken.
3. **Wheel speed and gyro share one link.** Both come from the VESC over USB, so one dropout loses both. `1C` predicts
   from the commands through up to 1 s of dropout, but no second sensor confirms it.

---

## Design (section 17 of the stage-1 plan)

**Entry criteria:** every stage 1 milestone checked including closed-loop MPC; B and C pass at
L5a and L5b; real-car bags recorded, the emulator refit, the bags replayed through C; the
A/B/C report reviewed by Jacob.

**Design summary:** a second robot_localization `ekf_node` with `world_frame: map` fuses
`/prep/wheel_twist`, `/prep/imu` and the PF pose (`/prep/pf_pose`, from a new `pose_prep` relay
that shifts the PF pose to the rear axle, stamps it at scan time and inflates its covariance
2 to 5×). It publishes `map → odom` and `/ekf2/odometry`, and replaces `state_assembler` as the
source of `/state_estimate`. EKF₁ stays unchanged and keeps feeding the PF. Settings:
`pose0_config` x, y, yaw; `pose0_rejection_threshold: 3.4`; `smooth_lagged_data: true`;
`history_length: 1.0`. Outlier recovery after about 0.5 s of rejected poses. Gyro bias stays in
`sensor_prep` for production and is estimated only in Jacob's shadow EKF₂ (reuse `update` with
`angle_idx=2`, add `mahalanobis_gate`, a rewind-update-repredict history, optional 6-state
version with bias).

**Stage 1 hooks for EKF₂ (the only stage 2 work allowed early):**

- `update` in `student_ekf.py` takes any C, R and an angle index
- `shadow_ekf1_node.py` stores a short history of (stamp, μ, Σ, input)
- `state_assembler` and EKF₂ publish the same `/state_estimate` interface
- The laser-to-rear-axle conversion lives in `se2.py`

### The design in plain words

| Part | What it does | Why |
|---|---|---|
| `pose_prep` relay | Moves the particle-filter pose from the LiDAR to the rear axle, stamps it at scan time, and inflates its covariance 2–5× | Every other state in the stack is at the rear axle. The particle filter's own covariance is too confident to fuse as it is |
| EKF₂ (`world_frame: map`) | Fuses wheel speed, gyro and the pose; publishes `map → odom`, `/ekf2/odometry` and `/state_estimate` | One filter weighs the pose against the motion sensors, instead of the assembler taking the pose as given |
| `pose0_rejection_threshold: 3.4` | Rejects a pose whose Mahalanobis distance from the prediction is above 3.4 | A pose the motion sensors contradict is dropped (problem 1 above) |
| Outlier recovery after ~0.5 s | Accepts poses again after about 0.5 s of rejections | If the filter itself is wrong, it must not reject the map forever |
| `smooth_lagged_data`, `history_length: 1.0` | Fuses a late pose at its scan time and re-predicts to now | Late scans are fused, not just predicted forward (problem 2) |
| EKF₁ unchanged | Keeps feeding the particle filter its motion prior | EKF₂'s output must not feed back into the particle filter that measures it |
| Shadow EKF₂ (hand-written) | Gyro-bias state, Mahalanobis gate, rewind-update-repredict | Learning and a check on robot_localization, as the shadow EKF₁ (`1B`) was for stage 1 |

---

## Redundant IMU (added 2026-12-17)

Add a second IMU that does not go through the VESC, with its own connection to the Jetson.

- **In EKF₂:** a second `imu` input (yaw rate), with noise from `sensor_prep`, calibrated for bias at standstill as
  the VESC gyro is today.
- **What it buys:**
  - The yaw rate survives a VESC dropout (problem 3).
  - Two gyros can be checked against each other, so a faulty or saturated one can be caught.
  - The pose gate gets a second, independent yaw reference.
- **To decide:** which IMU and where to mount it, how its messages are stamped (the gate and lagged fusion need correct
  stamps), and whether to use its accelerometer as well. The accelerometer was never used as a sensor in the
  stage-1 or `1C` work.

## Notes on the current stack (added 2026-12-17)

- **EKF₁ can be either filter.** It can be robot_localization's `ekf1` (`1A`) or the command-driven `ekf1c` (`1C`,
  [state_estimation/README.md](../state_estimation/README.md#estimator-1c-ekf1c)). Both publish odometry in the same
  format.
- **Which hooks exist in the repo.** `student_ekf.update` takes an `angle_idx`, and `se2.py` has the laser-to-rear-axle
  conversion. The stored history in `shadow_ekf1_node.py` is not there yet.
- **Test it on the race-day logs first.** Replay the run with the localization wall hit: EKF₂ should reject the six
  jumping poses. On the clean passes through the same corner it should reject none.
