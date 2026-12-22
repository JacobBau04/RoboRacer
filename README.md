

# RoboRacer: GPU MPPI racing on a 1/10-scale autonomous car

Penn ESE 6150 (F1TENTH / RoboRacer), Group 12, fall 2026. **4th of 14 teams overall in the class.**

This repository holds the autonomy software for our 1/10-scale race car. The car was tested at two checkpoints
(Oct 2026 and Nov 2026), and the season ended in the final race (Dec 2026), head-to-head against other cars. The
final controller is a **Model Predictive Path Integral (MPPI) planner that runs 4096 sampled trajectories per plan on
the car's Jetson GPU**. Around it are a state estimator (an EKF with fitted tire parameters, a residual dynamics neural
network and a particle filter), LiDAR opponent detection and prediction, a minimum-curvature raceline optimizer, a car
tuned from its own measured limits, and the recording and analysis tools used to tune all of it on the real car.

<p align="center">
  <img src="media/car_hero.jpg" alt="Our 1/10-scale RoboRacer car: SICK LiDAR at the front, Jetson Orin Nano in the middle" width="640">
</p>



**The full final race.** Our car has the green tail. (4 min 5 s, in three parts)

<table>
  <tr>
    <td align="center"><b>Part 1</b> (0:00–1:22)<br><video src="https://github.com/user-attachments/assets/122e9517-32c3-47d6-ae4b-7e26424eff33" width="200" controls></video></td>
    <td align="center"><b>Part 2</b> (1:22–2:43)<br><video src="https://github.com/user-attachments/assets/bc0600c8-3f3c-4535-a0b5-972a2b2eea3b" width="200" controls></video></td>
    <td align="center"><b>Part 3</b> (2:43–4:05)<br><video src="https://github.com/user-attachments/assets/d2e8afd2-399d-47d7-9084-2c453f73f96b" width="200" controls></video></td>
  </tr>
</table>



### What we built after checkpoint 2

At checkpoint 2 the car ran a linear MPC on the Jetson's CPU and a particle filter alone. Since then we replaced or
added:

- **GPU MPPI planner.** 4096 rollouts per plan in JAX on the Jetson's GPU. One plan takes 32 ms (CPU MPPI: 63–65 ms for
  1024), and pose-in to command-out fell from 79–83 ms to 53 ms median, with the worst case down from 473 to 97 ms
  ([decision 1](#1-run-mppis-rollouts-on-the-gpu)).
- **Planner changes driven by car data.** Effective-sample-size weighting and correlated steering noise, after MPPI
  drove straight through a hairpin ([decision 4](#4-weight-samples-by-effective-sample-size-and-correlate-steering-noise)).
  Speed commands anchored to the previous command, which raised braking from 42 % to 89 % of what the planner asked
  ([decision 2](#2-anchor-speed-commands-to-the-previous-command-not-the-measurement)). Steering noise scaled with
  curvature plus delay compensation, which stopped a ~1 Hz weave on the straight (heading error 11.1° → 5.4° RMS,
  [decision 3](#3-damp-the-weave-with-curvature-scaled-sampling-noise-not-a-more-accurate-delay-model)).
- **State estimator with learned dynamics.** Using recordings from race day, we built a new state estimator that cuts
  the heading error in corners by **77 %** compared with `1A`, its stepping stone. We've tested it on hardware and it
  works for solo laps, but we haven't raced with it yet. We will race with it in our next race. It combines an EKF that
  predicts from the drive commands with tire parameters fitted to our car, a small neural network that corrects what
  that physics misses (the residual dynamics), and a particle filter that places the car on the map from LiDAR scans.
  The heading error is 1.15° against 5.06°, 200 ms ahead, on held-out race-day recordings ([details](#state-estimator-ekf-with-fitted-tires-and-a-residual-dynamics-network)).
- **Opponent perception.** A C++ LiDAR detector tracks up to three cars, a predictor extends their paths, and MPPI
  keeps a bubble around each prediction.
- **Racelines built from measured limits.** A minimum-curvature [raceline optimizer](#raceline-optimizer) fast
  enough to regenerate a line between runs, which mattered once braking, not the path, was found to limit lap time
  ([decision 6](#6-get-every-subsystem-right-before-adding-speed)).
- **A tuned car.** Grip, acceleration, braking, top speed, steering and delay all measured; VESC tuned from those
  measurements; bigger tires with about 10 % more braking grip ([hardware](#changes-to-the-car)).
- **Vehicle model fitted to the car.** Single-track tire stiffnesses and yaw inertia fitted to 10 race-track runs,
  which halved the 1-second heading prediction error in corners ([decision 8](#8-fit-the-vehicle-model-to-logged-driving)).

Over the last two days, the best lap on the 66 m final-race track went from **24.6 s to 19.84 s** as top speed was
raised one measured step at a time from 3 to 5.2 m/s.

> File names keep the course's names for the events: `race3` is the final race, and `race1` / `race2` are the
> checkpoint 1 and 2 tracks.

## Contents

1. [Results](#results)
2. [System architecture](#system-architecture)
3. [Why each component is built this way](#why-each-component-is-built-this-way)
4. [Hardware](#hardware)
5. [How the controller works](#how-the-controller-works)
6. [Raceline optimizer](#raceline-optimizer)
7. [State estimator: EKF with fitted tires and a residual dynamics network](#state-estimator-ekf-with-fitted-tires-and-a-residual-dynamics-network)
8. [Engineering decisions](#engineering-decisions)
9. [What to work on next](#what-to-work-on-next)
10. [Build and run](#build-and-run)
11. [Configuration reference](#configuration-reference)
12. [Data and analysis](#data-and-analysis)
13. [Repository layout](#repository-layout)
14. [Detailed system architecture](#detailed-system-architecture)
15. [Team](#team)

---

## Results

### Checkpoints and the final race

The two checkpoints were the dates when the course tested each team's car on the track; the final race was the event
the season built toward.

| Event | Date | What the car ran |
|---|---|---|
| Checkpoint 1 | Oct 2026 | Pure pursuit on a raceline |
| Checkpoint 2 | Nov 2026 | Linear MPC (kinematic model) with LiDAR obstacle detection and detour planning; obstacles were moved every lap |
| **Final race** | Dec 2026 | Head-to-head against other cars: GPU MPPI, EKF + particle filter state estimation, LiDAR opponent detection and prediction, raceline top speed 5.4 m/s |

### CPU vs GPU MPPI on the car (Dec 2026, same map and raceline)

| | CPU, 1024 rollouts | GPU, 4096 rollouts |
|---|---|---|
| Time for one plan (median) | 63–65 ms | 32 ms |
| Pose in → command out (median / worst) | 79–83 / 141–473 ms | 53 / 97 ms |
| Planning rate | 10.8–11.3 Hz | 11.8 Hz (capped on purpose, see below) |
| Lap times | best 24.6–25.4 s | 23.8–25.3 s, 5 laps in a row |
| Operator takeovers | 12 / 21 | 3 |
| Distance from raceline (median / 95th percentile) | 0.17–0.20 / 0.76 m | 0.14 / 0.48 m |

One GPU run of 2.5 minutes against two CPU runs. The opponent bubble and the opponents' driving also differed, so only
the timing rows are certain to come from the GPU. Details: [mppi/GPU_README.md](mppi/GPU_README.md).

### Speed progression on the final-race track (`race3_final`, 66 m)

<p align="center">
  <img src="figures/track_and_laps.png" alt="Left: map of the final-race track with its corners named and the raceline colored by planned speed. Right: best lap falling from 24.6 s to 19.84 s as top speed was raised from 3.0 to 5.2 m/s" width="900">
  <br><em>The final-race track with the corner names used below, and the best lap at each step. After the planner moved from the CPU to the GPU, laps were about 1 s faster with the same raceline and top speed: 23.8 s on average (5 laps) against 24.8 s (11 laps). Traffic and a few settings also differed between those runs.</em>
</p>

The 5.0 m/s runs used raceline `race3_final_s36_m40_mu32_v50_b20.csv` and the single-track model. Each speed step was measured before the next ([decision 6](#6-get-every-subsystem-right-before-adding-speed)).

### Checkpoint 2: MPC and obstacle avoidance

**In simulation first.** On the Levine track the MPC went from 18.76 s (with wall hits) to a clean **8.31 s** lap over
15 measured steps:
cost-weight tuning, a minimum-curvature raceline, a prediction model changed from kinematic to a single-track slip
model with weight transfer, and a speed command that delivers the acceleration the MPC plans.

**Obstacle avoidance.** LiDAR points inside the track and away from the map's walls are each placed with the car's
pose at that beam's own time, clustered into boxes in track coordinates, and confirmed after two scans. A planner tries
smooth quintic swerves (and a corridor QP when none fits), checks each against the obstacle margin, the steering limit
and wall clearance, and picks the fastest; it falls back from normal to tight, crawl and stop. The MPC follows the
detour spliced into the raceline. Before the car, it was checked with 16 unit tests, an offline drive-by with synthetic
scans (41 boxes, 0 hits) and simulator batches with random obstacle layouts.

<p align="center">
  <img src="figures/r_avoidance_lap.png" alt="Map of one lap: the car leaves the raceline to pass two obstacle boxes and then returns to it" width="430">
  <br><em>One lap with obstacles on the real car: it leaves the raceline to pass each box (red), then returns.</em>
</p>

**On the real car (three days in Nov 2026):**

<p align="center">
  <img src="figures/r_paths_before_after.png" alt="Two maps: before the fixes the car drifts off the raceline and touches walls; after them it follows the line" width="760">
  <br><em>The driven path before the fixes, with wall contacts (red crosses), and after them.</em>
</p>

| | Start of tracking work | After the fixes |
|---|---|---|
| Mean distance from the raceline | 21.6 cm | **4.2 cm** |
| Largest distance | 53.6 cm | **12.8 cm** |
| Closest the car came to a wall | contact (3 wall hits) | **30 cm** |

With obstacles, the best run drove 11 laps without a takeover, 10 of them at 11.85–12.1 s; the fastest obstacle lap
was 10.96 s. How each problem was found is in [decision 10](#10-checkpoint-2-fix-tracking-errors-one-cause-at-a-time),
and every step, with figures, is in [TUNING_LOG.md](plans/TUNING_LOG.md).

![Tracking error and wall clearance after each fix](figures/r_tracking_progress.png)

### Measured car limits

| | Value | How |
|---|---|---|
| Grip (friction coefficient) | μ ≥ 0.40 | 3.96–4.17 m/s² held sideways for 0.5 s (wheel speed × gyro and accelerometer agree); circle tests gave μ ≥ 0.39 and were ended by the room, not the tires |
| Acceleration | 3.2 → 3.99 → 4.71 m/s² | as the VESC speed ramp was raised 14000 → 17500 → 21000 ERPM/s (wheel speed) |
| Braking from 4 m/s | 2.89 → 2.21 m (wheel speed) | the tires slip 12–15 % (wheel speed vs IMU), so the real distance is about 2.4–2.5 m |
| Top speed | peak 6.20 m/s at a 6.0 m/s command | still accelerating when the room ran out, after raising the VESC's ERPM limit start 0.8 → 0.95 (at 0.8 it held 5.18 m/s) |
| Steering | real angle = 1.03 × command + 0.003 rad | automated steering-map runs (forward arcs, rms 0.007 rad); left limit ≈ 0.38 rad at the servo clip, right ≈ 0.46 rad |
| Command → yaw-rate delay | about 0.12 s | cross-correlation of `/drive` and the gyro over 7 runs |

---

## System architecture

```mermaid
flowchart LR
    subgraph Sensors
        W["Odometry<br/>wheel speed"]
        I["IMU<br/>yaw rate"]
        L["LiDAR scans"]
    end
    C["Drive commands sent to the car<br/>steering + speed"]
    subgraph Estimation["State estimation"]
        N["Residual dynamics<br/>neural network"]
        E["EKF<br/>fitted tire parameters,<br/>predicts from the drive commands"]
        PF["Particle filter<br/>LiDAR scan matching"]
        A["state_assembler<br/>rear-axle pose, predicted to now"]
        N -->|corrects for unmodeled dynamics| E
        E -->|motion model| PF
        E --> A
        PF --> A
    end
    subgraph Perception
        D["Opponent state estimation<br/>(up to 3 opponents)"] --> PR["Opponent trajectory<br/>prediction"]
        D --- DT["/opponents/detection_odom_i"]
    end
    subgraph Offline["Before the run"]
        O["Minimum-curvature<br/>raceline optimizer"] --> R["Raceline<br/>path + speed profile"]
    end
    subgraph Control
        M["MPPI planner<br/>JAX on the GPU, 4096 rollouts"] -->|/drive| X["VESC<br/>motor + steering servo"]
    end
    W --> E
    I --> E
    C --> E
    C --> N
    L --> PF
    L --> D
    A -->|/state_estimate 25 Hz| M
    DT --> M
    PR -->|/opponents/predicted_path_i| M
    R --> M
    style DT fill:none,stroke:none
```

The neural network runs inside the EKF's prediction step. Both use the steering and speed commands that MPPI last sent
to the car, so the prediction knows what the car was just told to do. The nodes, topics and coordinate frames are in the
[detailed system architecture](#detailed-system-architecture).

| Component | What it does | Where |
|---|---|---|
| **Controller** | Checkpoint 1: pure pursuit. Checkpoint 2: linear MPC with obstacle detours. Final race: MPPI in JAX on the GPU, planning against the raceline, the map's walls and the opponents ([below](#how-the-controller-works)) | `mppi/`, `mpc/` |
| **State estimation** | An EKF with fitted tire parameters predicts the car's motion from the drive commands and corrects it with wheel speed and gyro. A residual dynamics neural network corrects the EKF's prediction. A particle filter matches LiDAR scans to the map, with the EKF as its motion model. `state_assembler` turns these into one rear-axle pose, predicted to the current time ([below](#state-estimator-ekf-with-fitted-tires-and-a-residual-dynamics-network)). Estimators are switched in one config line ([ESTIMATOR_SWITCH.md](plans/ESTIMATOR_SWITCH.md)) | `state_estimation/`, `particle_filter/`, `system_id/` |
| **Racelines** | Minimum-curvature path and speed profile from the map and the car's measured limits ([below](#raceline-optimizer)); a web raceline editor | [min_curv_raceline](https://github.com/JacobBau04/min_curv_raceline), `raceline_UI_f1tenth/`, `mppi_bringup/waypoints/` |
| **Opponent perception** | A C++ node finds LiDAR clusters that are not part of the map, tracks up to three cars and estimates each one's position and speed along the track; a predictor extends each path 2 s ahead ([mppi/PERCEPTION.md](mppi/PERCEPTION.md)) | `mppi/scripts/` |
| **Vehicle models and system ID** | Kinematic, single-track and Magic Formula tire models, fitted to logged race-track driving | `mppi/scripts/dynamics_models/`, `mppi/tools/tyre_fit*.py`, `system_id/` |
| **Car hardware and tuning** | VESC tuning, tires, suspension, steering calibration, measured limits ([below](#changes-to-the-car)) | car config (see [Build and run](#build-and-run)) |
| **ROS 2 integration and safety** | ROS 2 Jazzy nodes and launch files tying it together; every command passes through `ackermann_mux`, where the operator holds a joystick button for autonomy and any other input takes over | `mppi/launch/`, `mppi_bringup/` |
| **Testing and data tools** | Multi-car simulation, closed-loop and unit tests, a run recorder that saves the bag, config and code of every run, and analysis scripts | `mppi/tools/`, `mppi/test/` |

**Opponent overtakes.** Our car has the green tail.

<table>
  <tr>
    <td align="center"><b>Overtake 1</b><br><video src="https://github.com/user-attachments/assets/b7aa3d28-5bcc-4d9b-a3b0-176b68f3ea15" width="260" controls></video></td>
    <td align="center"><b>Overtake 2</b><br><video src="https://github.com/user-attachments/assets/59d8f59e-bffb-41ec-837a-2a9ecf9d31a9" width="260" controls></video></td>
  </tr>
</table>

---

## Why each component is built this way

- **Controller: MPPI instead of the checkpoint-2 MPC.** The linear MPC solves a convex problem around a linearized
  kinematic model. That is fast, and it was enough to follow a line past static boxes. Racing other cars needs costs
  that are not convex: walls read straight from the map, a bubble around each opponent's predicted path, and a
  nonlinear tire model. MPPI only simulates sampled control sequences and scores them, so any model and any cost fit.
  The price is compute, which is why the rollouts moved to the GPU. Tracking costs are measured in the track's Frenet
  frame (along and across the raceline). The planner starts from where the car will be once its command takes effect,
  not where it was last seen, because the car responds about 0.12 s after a steering command.
- **State estimation: physics first, learning only where it pays.** The particle filter places the car on the map, but
  only at the LiDAR's 15 Hz, and its answer is already old when it arrives. Wheel speed and gyro arrive at 50 Hz but
  drift. So an EKF fuses the fast sensors and serves as the particle filter's motion model, and the assembler moves the
  latest map pose forward to "now" with the EKF. The planner gets a current pose at 25 Hz. The EKF predicts from the
  drive commands with tire parameters fitted to our car, because our first version (`1A`) ignored the commands and its
  heading was 5° off after 200 ms in corners. A fitted physics model behaves sensibly outside the data it was fitted on;
  a network may not. So the network only corrects the physics, its output is bounded, and we kept it because it improves
  the heading inside the filter by more than the spread between training seeds ([details](#state-estimator-ekf-with-fitted-tires-and-a-residual-dynamics-network)).
- **Racelines: minimum curvature, regenerated in under a minute.** Cornering speed is limited by grip and curvature,
  so a convex QP finds the least-curved line the car can steer, and the speed profile uses the car's measured limits.
  A minimum-time line would have been more optimal but too slow to change between runs ([details](#raceline-optimizer)).
- **Opponent perception: whatever is not on the map.** LiDAR points that do not hit a known wall are clustered into
  cars. Up to three are tracked in fixed slots, each with a position and a speed along the track. The predictor assumes
  each car keeps its speed along the track and drifts back toward the raceline, and holds stopped cars where they are.
  MPPI gets a 2 s path per car and treats it as a moving obstacle. Scan times are corrected, because the car moves
  noticeably during one LiDAR sweep.
- **Vehicle models: three levels behind one switch.** Kinematic, single-track and Magic Formula tires can each be
  selected in the config and compared on the same logged data. Parameters are fitted on logs and checked on runs left
  out of the fit, and a richer model is used only if it predicts better there.
- **The car: measure before trusting the config.** MPPI's limits, the raceline's speed profile and the estimator's
  wheel speed all depend on the speed scale and the car's limits. So these were measured first, and measured again
  after every hardware change.
- **ROS 2: fixed interfaces, swappable parts.** Each part is a separate node behind a fixed topic (`/state_estimate`,
  `/opponents/...`, `/drive`), so estimators, detectors and planners are swapped by config without touching the
  others. The GPU planner builds in its own workspace, so CUDA JAX never touches the rest of the stack. Every command
  passes through `ackermann_mux`, and the deadman was rebuilt to fail closed ([decision 9](#9-make-the-deadman-fail-closed)).
- **Data tools: every run can be traced and replayed.** Each run saves its bag, config, code and git commit, so any
  result traces back to the exact setup and can be replayed offline. That is how the MPPI weighting bug was found
  ([decision 4](#4-weight-samples-by-effective-sample-size-and-correlate-steering-noise)).

---

## Hardware

| Part | What |
|---|---|
| Car | 1/10-scale RoboRacer (F1TENTH) platform; wheelbase 0.324 m (measured) |
| Computer | NVIDIA Jetson Orin Nano 8 GB (Super dev kit); 6 Arm cores, 1024-core Ampere GPU; run at 25 W |
| LiDAR | SICK TiM5xx over Ethernet, mounted 0.27 m ahead of the rear axle |
| Motor controller | VESC 6 MK6, firmware 6.06; drives the 3500 kV sensorless motor and the steering servo; its IMU gives the gyro |
| Battery | 3S LiPo |
| Software | Ubuntu, ROS 2 Jazzy, Python 3.12, JAX 0.7.2 with the CUDA 13 plugin |

<p align="center">
  <img src="media/car_labeled.jpg" alt="The car from above with labels: LiDAR at the front, Jetson Orin Nano, power board and VESC" width="640">
  <br><em>The car from above, front at the left.</em>
</p>

### Changes to the car

- **VESC replaced and retuned.** The original VESC died in the week of checkpoint 2 and was replaced, and a reversed
  motor direction was fixed at the source. The new unit's speed PID, motor detection, speed ramp and sensorless
  start-up were retuned with a scripted speed test: braking rose from 1.5 to 3.7–3.9 m/s² and hard launches stopped
  stalling. Before the final race the speed ramp was raised step by step (14000 → 17500 → 21000 ERPM/s) while measuring
  acceleration and wheel slip, then set just under the tires' braking grip. A script that reads back and diffs all 169
  VESC settings caught two settings that VESC Tool showed but had not written.
- **Speed scale measured.** A tape-measure test gave 4621 ERPM per m/s (±0.25 %); the config value had been 5.9 % off.
  It was measured again after the tire change (4288).
- **Bigger tires.** 4.0 in → 4.25 in diameter on race day. Braking from 4 m/s rose from 4.02 to 4.46 m/s² (IMU), about
  10 % more grip.
- **Lowered suspension.** <!-- TODO: how much, why, and any measured effect -->
- **Steering calibrated.** The new VESC turned the wheels 25 % further than commanded until its steering gain was
  corrected; trim and the wheelbase used by odometry were measured too. Later, automated circle-arc runs showed the
  steering limit is set by a driver clip and a servo pulse range in the VESC firmware.

All measured limits are in the [table above](#measured-car-limits); how they were measured is in
[decision 5](#5-measure-the-car-before-trusting-its-configuration).

---

## How the controller works

The planner is in [mppi/scripts/mppi_node.py](mppi/scripts/mppi_node.py). Each planning cycle:

1. **Predict through the delay.** The latest pose is moved forward by `delay_comp` seconds (0.17 s on the car) by
   replaying the commands already sent in that window. Steering takes about 0.12 s to show up in the car's yaw rate,
   and the node needs about 44 ms from pose to command, so planning from the raw pose steers too late.
2. **Sample.** 4096 control sequences (acceleration, steering) are drawn around the previous plan, shifted one step
   (warm start). Steering noise can scale with the raceline's curvature (`STEER_STD_KAPPA`), so the car is not
   shaken on straights but can still explore in corners.
3. **Roll out** every sequence on the GPU with one of three vehicle models, chosen in the config (`DYN_MODEL`):
   - `kinematic`: the bicycle model;
   - `st`: single-track with linear, clipped tires, starting from the measured yaw rate;
   - `st_mf`: single-track with a Magic Formula tire (added after the race, not yet driven).
4. **Score** each rollout: distance and heading error from the raceline (in the track's Frenet frame), speed error,
   wall clearance from the map, and a bubble around each opponent's predicted position.
5. **Weight and average.** The rollouts are weighted by cost, with the temperature set so a fixed number of samples
   count (effective sample size). The first command of the weighted average goes to `/drive`.

**The math.** Sample $k$ of $K = 4096$ is the shifted previous plan $\bar{u}$ plus random noise, clipped to what the
car can do. It covers $H = 20$ steps of 0.1 s:

```math
u_t^{k} = \mathrm{clip}\left(\bar{u}_t + \varepsilon_t^{k}\right), \qquad \varepsilon_t^{k} \sim \mathcal{N}(0, \Sigma_t)
```

The steering noise is correlated from one step to the next (0.9), so the samples are smooth curves and not jitter. The
cost of a sample adds up over the horizon:

```math
S_k = \sum_{t=1}^{H} \left( c_{\text{raceline}} + c_{\text{speed}} + c_{\text{wall}} + c_{\text{opponent}} + c_{\text{smoothness}} \right)
```

The opponent cost compares both cars at the same time step, so crossing a place the opponent has already left costs
nothing. Each sample then gets a weight, and the new plan is the weighted average:

```math
w_k = \frac{\exp\left(-(S_k - S_{\min}) / \lambda\right)}{\sum_{j=1}^{K} \exp\left(-(S_j - S_{\min}) / \lambda\right)}, \qquad u_t = \sum_{k=1}^{K} w_k \, u_t^{k}
```

**Adaptive temperature.** The temperature $\lambda$ sets how picky the average is. If it is too small, a single sample
decides the plan; if it is too large, bad samples get a say. No fixed value fits, because costs grow sharply near walls
and opponents. So every cycle solves for the $\lambda$ that gives an effective sample size of 50:

```math
\mathrm{ESS}(\lambda) = \frac{1}{\sum_{k=1}^{K} w_k^2} = 50
```

ESS grows with $\lambda$, so 24 bisection steps on $\log \lambda$ find it. Around the pass shown below, $\lambda$ moved
between 1.3 and 2.8 within two seconds. [Decision 4](#4-weight-samples-by-effective-sample-size-and-correlate-steering-noise)
explains what this replaced.

<p align="center">
  <img src="figures/mppi_pass_plan.png" alt="Map of one planning cycle in the hairpin: thousands of sampled paths colored by cost, our planned path on the inside of an opponent, the opponent's predicted path, both marked every 0.2 s up to 2 s" width="600">
  <br><em>MPPI planning a pass on the inside of the hairpin, from a race-day run before the final race. The times count from the start of the plan, and each thin black line joins our car and the opponent at the same moment. Our car (2.7 m/s) starts 1.9 m behind the opponent (2.1 m/s) and plans to be 1.0 m ahead after 2 s. It drew level 0.7 s later and was 1 m ahead after 1.5 s. A third car further ahead, which the planner also avoided, is not drawn. Each blue line is one of the 4,096 sampled paths; pale ones cost the most, for example because they hit a wall or a car. The map, the cars and our plan come from the log. The samples and the opponent's predicted path were recomputed with the same planner code and settings, because the log does not contain them.</em>
</p>

<p align="center">
  <img src="figures/mppi_corner_plan.png" alt="Map of one planning cycle in an S-bend: the fan of sampled paths bends around the end of a wall, and the chosen plan, marked every 0.2 s, follows the turn close to the raceline" width="620">
  <br><em>The same view in an S-bend, from another race-day run before the final race, with no opponent near. Our car enters at 2.9 m/s. Its plan turns 90° around the end of the wall in 2 s and stays within 16 cm of the raceline. The steering noise grows with the raceline's curvature, so the samples reach around the corner. The samples were recomputed here too.</em>
</p>

The node plans at most every 75 ms (`NODE_MIN_PERIOD_S`). The warm start shifts the previous plan by one 0.1 s model
step, so planning much faster than that would shift it by the wrong amount.

Everything the node does is set in one YAML file (`config:=`), and every run records the config it used.

---

## Raceline optimizer

Every raceline the car drove in the final race came from
[min_curv_raceline](https://github.com/JacobBau04/min_curv_raceline), a minimum-curvature path and speed-profile
generator. The `min_curv_raceline/` folder in this repo is an older snapshot; the current version, with its browser UI,
is in that repo.

<p align="center">
  <img src="media/raceline_optimizer_ui.png" alt="Browser UI of the raceline optimizer: the final-race track with the raceline colored by speed, the parameters on the right and the speed profile below" width="900">
  <br><em>The optimizer's browser UI on the final-race track. The line is colored by speed, from 1.7 m/s (red) to 5.4 m/s (blue). The thin teal lines bound where the car's center may go. Below: speed and acceleration along the lap.</em>
</p>

**Why minimum curvature: the dynamics.** In a corner the tires must supply the sideways acceleration
$a_y = v^2 \kappa$, and grip caps it at $\mu g$. So the fastest speed at a point on the line is
$v = \sqrt{\mu g / |\kappa|}$: halving the curvature raises the cornering speed by about 41 %. Where corners limit lap
time, the line with the least curvature is close to the fastest. The kinematic bicycle also gives the car's tightest
turn, $|\kappa| \le \tan\delta_{max} / L$, which becomes a hard constraint, so every line is drivable at the car's real
steering lock. A gentler line also keeps the tires nearer the range the planner's tire model was fitted on.

**How it works**

1. **Centerline.** Made from the SLAM map, with side openings closed and noise specks removed; smoothed and resampled
   every 0.3 m.
2. **Bounds.** Each point may move sideways along its normal. A distance transform of the map gives the distance to the
   nearest wall in any direction, and every point keeps half the car's width plus a safety margin (0.40 m on race day)
   from every wall.
3. **Path.** With the tangents frozen, the curvature is linear in the sideways offsets. Minimizing the squared
   curvature under the bounds and the steering limit is then a convex QP (cvxpy + OSQP). It is re-linearized and solved
   again until the offsets change by less than 5 mm. The finished spline is checked against the map at every output
   point; where it comes too close to a wall, the bounds are tightened and the QP is solved again.
4. **Speed.** A cornering cap $\sqrt{\mu g / |\kappa|}$, then a forward pass with the acceleration limit inside the
   friction ellipse and a backward pass with the braking limit, capped at the top speed. This gives the speed,
   the acceleration and the predicted lap time.

**Features**

- One line takes about 30 s on a laptop and 55 s on the Jetson.
- A browser UI: presets, charts of speed, curvature against the steering limit, and wall clearance, overlays of saved
  lines, a new centerline from a map, and copying a finished line into the race code's waypoints.
- Every raceline file records the settings that made it and its predicted lap time, and its name encodes them
  (`race3_final_s36_m40_mu32_v52_b20` = steering 0.36 rad, 0.40 m margin, μ 0.32, 5.2 m/s, braking 2.0 m/s²).
- Output in the MPPI, TUM and MPC / pure-pursuit formats.

**Problems it solved**

- **Walls in every direction.** Bounds measured only sideways from the centerline missed walls at hairpins and wall
  ends. With bounds from the distance transform, the closest approach on the simulator track went from 0.29 to 0.40 m.
- **Imperfect SLAM maps.** Side openings and noise specks are removed in a copy of the map used only for the bounds,
  and a wall that had wrapped around the image edge was fixed before any line was made from that map.
- **A braking-limited track.** When the car arrived at the hairpin too fast because it could not brake as hard as the
  line assumed, the same path was regenerated with braking 3.0 → 2.0 m/s² in under a minute. The car then lapped in
  20.36 s against 20.53 s predicted; at 3 m/s it lapped in 23.54 s against 23.72 s predicted.

**Why not minimum time.** A minimum-time optimizer picks the path and the speed together under a full vehicle model,
so it can beat minimum curvature where the car is limited by acceleration or braking. But it took at least 10 minutes
per line, and race day needed quick changes between runs to the safety settings: wall margin, friction, braking and
top speed. Over the last two days the lines went from 3.0 to 5.4 m/s top speed and from 3.0 to 2.0 m/s² braking, one
measured change per run. A faster minimum-time optimizer is in [What to work on next](#what-to-work-on-next).

---

## State estimator: EKF with fitted tires and a residual dynamics network

The car's position, heading and speed come from three parts: an EKF with fitted tire parameters, a residual dynamics
neural network that corrects the EKF's prediction, and a particle filter that matches LiDAR scans to the map. It is
called `1C` in the code. A simpler EKF, `1A`, was the stepping stone to it.

**Why 1A was not enough.** 1A's EKF assumes constant acceleration and constant yaw rate, and ignores the commands we
send. Between two 20 ms sensor readings that hardly matters. But the estimator often has to predict further ahead:
MPPI's delay compensation, the assembler's step to "now", and sensor dropouts (wheel speed and gyro both come from the
VESC, so one USB hiccup loses both).

<p align="center">
  <img src="figures/estimator_comparison.png" alt="Three state estimators compared in a tight S-bend of the final race and over the whole race: heading predicted 0.2 s ahead is off by 10.1 degrees for raw odometry, 5.1 for 1A and 2.2 for 1C" width="900">
  <br><em><b>Why 1C predicts better.</b> When the turn changes direction, raw odometry assumes the car turns the instant the steering is commanded, and 1A assumes it keeps turning as before. 1C knows the command and how long this car takes to respond. This S-bend was chosen because it shows the difference well; the bottom right chart covers all 130 s of racing. For the heading right now, 1A and 1C are equal. 0.2 s ahead, about the delay the planner has to cover, the errors are 10.1°, 5.1° and 2.2° (position: 24, 14.2 and 13.5 cm). All three were re-run on the race recording, which 1C was never fitted on. The reference aligns every LiDAR scan to the map, together with gyro and wheel speed, using past and future data. These errors include about 2° from the particle filter, which the table below leaves out.</em>
</p>

**How the new EKF predicts.** It uses the drive commands and a model of how this car responds to them. We built it
offline on race-day logs, one part at a time, and judged each part *inside the filter*:

1. **Speed model.** Chosen from a ladder of more than ten models by a rule fixed in advance: the simplest model within
   10 % of the best at 60 ms. The speed follows the command through the VESC's speed loop with an acceleration lag, plus
   a slowly drifting bias state for slope, drag and battery (`M6` + bias in the report).
2. **Fitted tire parameters.** MPPI's single-track tire model predicts the yaw rate. The front and rear cornering
   stiffness, yaw inertia, steering delay (87 ms) and steering trim were refit on the development runs. The values the
   team fitted on race day are within 3 %.
3. **Residual dynamics neural network.** A small multilayer perceptron (11 inputs, two hidden layers of 32) corrects the
   acceleration and yaw acceleration inside the EKF's prediction step. Its output starts at zero and is bounded (tanh).
   Its inputs include the command history and battery voltage. It is trained through 0.3 s simulations that start from
   the filter's own estimates, split by whole runs, over 3 seeds.

**Results** on the three locked test runs (including the final-race run), scored once after every choice had been
made on 23 development runs. Four-fold cross-validation by run on the development runs gives the same order.

| Estimator | Speed error, 60 ms ahead | Heading error, 200 ms ahead in corners | Position error, 200 ms ahead | 1 s without wheel speed and gyro: heading / position |
|---|---|---|---|---|
| `1A`, original noise settings | 80.9 mm/s | 5.06° | 3.67 cm | 49.0° / 152 cm |
| `1A`, noise settings retuned | 39.1 mm/s | 4.94° | 2.70 cm | 48.6° / 155 cm |
| New EKF, fitted tires, no network | 24.4 mm/s | 1.54° | 1.00 cm | 3.3° / 16 cm |
| **Current: new EKF, fitted tires, residual dynamics network (`1C`)** | 24.6 mm/s | **1.15°** | **0.85 cm** | **2.7° / 11 cm** |

**Key findings**

- **The fitted physics does most of the work.** Against the original 1A, the speed error 60 ms ahead falls by more than
  three times and the corner heading error by 70 %. After losing wheel speed and gyro for 1 s, the heading stays within
  3.3° instead of drifting 49°.
- **The network helps heading, not speed.** On top of the physics it cuts the corner heading error by another 25 %
  (better on all 23 development runs, with all 3 seeds), but it changes the 60 ms speed error by +0.1 %.
- **Score a learned model where it will be used.** The first network looked 19 % better in open-loop simulation but
  was 17 % worse inside the filter (200 ms ahead). Fed the commands that were really sent, it had learned to anticipate
  the next command, which a live filter cannot know. Training from the filter's own states, with the last command
  held, fixed it. The earlier open-loop study in [residual_dynamics/](residual_dynamics/) (−45 to −55 %) was flattered
  the same way; the in-filter numbers here replace it.
- **The gain is not just tuning.** 1A's original wheel-speed noise setting was about 10× the real noise, and
  correcting it halves 1A's speed error (second row). The new estimator still beats the retuned 1A on every column.

**Status.**
- It runs as a ROS node (`ekf1c`), selected with `estimator: 1C`.
- It has been tested on the car and works for solo laps. It has not raced yet; we will race with it in our next race.
- Offline, the node reproduces the evaluated filter to 1e-13 on all 724 development pieces, and all 35 race-day runs
  (174 min) replay through it without a failure.
- MPPI's own delay step still uses a kinematic model, so the 200 ms gains reach the controller only once that step uses
  this model.

**Limits.** The reference is wheel speed and the integrated gyro, so wheel slip is invisible to every score. The data
behind these numbers is from one day, one track and one set of tires.

Study, code and full report: [state estimator study](system_id/estimator_1c_2026-12-17/README.md).
The node: [state_estimation/README.md](state_estimation/README.md#estimator-1c-ekf1c).

---

## Engineering decisions

Each entry records a problem seen on the real car, the evidence used to find its cause, the decision taken, and the
measured result. Decisions 1–9 are from the final race; decision 10 is from checkpoint 2.

### 1. Run MPPI's rollouts on the GPU

- **Problem:** on the Jetson's CPU, MPPI managed 1024 rollouts in 63–65 ms. The car got a new command only every
  80 ms, with stalls up to 473 ms.
- **Decision:** run the rollouts and the cost in JAX on the Jetson's GPU (CUDA), with 4096 rollouts per plan.
- **Result:** 4× more samples, and one plan takes 32 ms on the car (15–20 ms on the bench) instead of 63–65 ms.
  Median pose-to-command latency fell by a third (79–83 → 53 ms) and the worst case from 473 to 97 ms ([table above](#cpu-vs-gpu-mppi-on-the-car-dec-2026-same-map-and-raceline)).
  With the GPU the planner no longer limited lap time; the raceline's speed cap did.

### 2. Anchor speed commands to the previous command, not the measurement

- **Problem:** the car reached the S-bends and the hairpin 0.6–0.9 m/s faster than the raceline and once scraped the
  chicane. It braked at only 42 % of what the planner asked.
- **Rejected hypothesis:** "the VESC's speed loop is slow" (τ ≈ 0.26 s). A model fitted on two laps and tested on a
  third showed the VESC is fast (τ ≈ 0.09 s).
- **Evidence:** each speed command was the measured speed plus a step, but it went out ~80 ms into an 87 ms cycle
  while the estimator read slightly high under braking, so every command undid about half of the previous one. A
  simulation of exactly this reproduced the measured braking (−0.45 vs −0.47 m/s²).
- **Decision:** anchor each command to the previous command instead of the measurement, with guards, behind a config
  switch; unit tests and a fake-car test before the car.
- **Result on the car:** braking **42 % → 89 %** of planned, acceleration 56 % → 96 %, hairpin overspeed
  +0.67 → +0.21 m/s.

### 3. Damp the weave with curvature-scaled sampling noise, not a more accurate delay model

- **Problem:** at 3.75 m/s the car fishtailed down the final-race track's long straight at about 1 Hz: steering nearly
  lock to lock and 5.5–5.7 m/s² sideways on a straight.
- **Evidence:** the gyro showed the same ~1 Hz oscillation as the steering, so the car really yawed and it was not a
  localization artifact. 75–90 % of the steering power was at 0.5–2 Hz, and the swing grew with the delay between pose
  and command (CPU worst). A "perfect car" bench test (a fake pose that follows the raceline exactly, on an isolated
  ROS domain) showed the planner alone still jittered; the car only amplified it.
- **Rejected alternatives, each measured on the car:** a more accurate delay prediction raised steering spread from
  0.11–0.14 to 0.19–0.20 rad; a "predicted" start state cut heading prediction error from 6.7° to 2.9° but raised the
  spread to 0.177 rad and brought the plan to 0.00 m from the wall. The old over-prediction had been damping the loop,
  so both changes were removed.
- **Decision:** scale the steering sampling noise with raceline curvature (`U_STD` steering 0.25 → 0.15 plus
  `STEER_STD_KAPPA` 0.25: 0.15 rad on straights, 0.33–0.43 rad in hairpins), and set delay compensation 0.14 → 0.17 s
  from the measured 0.12 s command → yaw lag plus the GPU plan time.
- **Result on the car:** steering change per cycle −60 %, yaw rate −46 %, heading error 11.1° → 5.4° RMS, sideways
  acceleration 3.1 → 1.7 m/s², same lap time; it held at 4.6 m/s.

### 4. Weight samples by effective sample size, and correlate steering noise

- **Problem:** on the first run on the final-race track the car went straight at the first sharp corner. Friction was
  the first suspect.
- **Evidence:** MPPI was replayed offline from the logged state (its steering matched the car's within ~0.01 rad). A
  full-lock plan that cleared the wall cost 4.1 and going straight cost 51.3, yet MPPI chose straight: about 40 % of the
  1024 samples hit the wall, and normalizing by the worst one made the weights nearly uniform (the 10 best samples got
  under 3 % of the weight). Independent noise at every 0.1 s step spread only ±0.05 rad over 1 s, while the hairpin
  needed −0.35 rad held for 1 s. The data showed no grip shortfall.
- **Decision:** set the weighting temperature so a fixed number of samples count (effective sample size), and
  correlate the steering noise over time.
- **Result:** the next version drove the track's best lap at the time, with no wall hits.

### 5. Measure the car before trusting its configuration

- **Speed:** 42 logged runs showed wheel odometry reading 5.9 % high. A tape-measure test gave 4621 ERPM per m/s
  (±0.25 %), within 0.2 % of the log estimate. After new tires on race day it was re-measured (−4288); later that day a
  mistaken revert to the old value was caught by the ratio of localized distance to wheel distance (1.08 instead of
  1.02).
- **Limits:** acceleration, braking and top speed were measured with an automated runner with safety checks (18+
  passes up to 6.2 m/s). Tire slip was found from the gap between wheel speed and the IMU (12–15 %) even though the
  VESC's skid flag stayed at 0. Twice a setting shown in VESC Tool had not been written to the VESC; a script that reads
  back and diffs all 169 settings caught both.
- **Steering:** an automated test measured the real wheel angle from circle arcs two independent ways. It showed the
  limit is a driver clip plus a servo pulse range fixed in the VESC firmware (so it can't be raised in VESC Tool) and
  that the right side is the short one.

### 6. Get every subsystem right before adding speed

- **Problem:** our first attempts to go faster each failed in a different way. At 3.5 m/s the car crashed twice, and at
  3.75 m/s it weaved down the long straight. Going faster exposed errors that slower laps had hidden.
- **Decision:** stop chasing speed. Measure, tune and fix each subsystem first, and change one thing per run. The crashes
  at 3.5 m/s came after four changes at once, so their cause could not be pinned down.

Some of these fixes were in place before the first fast runs; the others came out of them:

| Subsystem | What was wrong | What we did |
|---|---|---|
| State estimation | The particle filter's pose was about 60 ms old when the planner got it | Added an EKF on wheel speed and gyro, and predicted the pose to the current time |
| Planner timing | One plan took 63–65 ms on the CPU, and commands could be 473 ms late | Moved MPPI to the GPU: 32 ms per plan, 97 ms at worst ([decision 1](#1-run-mppis-rollouts-on-the-gpu)) |
| Planner sampling | The car drove straight on at a hairpin and weaved on the straight | Better sample weighting, smoother steering noise, less of it on straights (decisions [3](#3-damp-the-weave-with-curvature-scaled-sampling-noise-not-a-more-accurate-delay-model) and [4](#4-weight-samples-by-effective-sample-size-and-correlate-steering-noise)) |
| Steering delay | The planner allowed for 0.14 s of delay; steering lag plus computing time came to 0.17 s | Measured the lag on the car and corrected the setting ([decision 3](#3-damp-the-weave-with-curvature-scaled-sampling-noise-not-a-more-accurate-delay-model)) |
| Speed commands | The car braked at only 42 % of what the planner asked | Based each command on the previous one: 89 % ([decision 2](#2-anchor-speed-commands-to-the-previous-command-not-the-measurement)) |
| Speed and steering calibration | Wheel speed read 5.9 % high, and the wheels turned 25 % further than commanded | Tape-measure and steering tests, with the speed test repeated after the tire change ([decision 5](#5-measure-the-car-before-trusting-its-configuration)) |
| Motor controller | Its speed ramp capped acceleration and braking, and two settings had not been saved | Raised the ramp to just under the tires' grip, and checked all 169 settings with a script ([decision 5](#5-measure-the-car-before-trusting-its-configuration)) |
| Raceline | It assumed 2.7–3.0 m/s² of braking, but the car managed about 1.5, so it reached the hairpin 1.0–1.15 m/s too fast | Regenerated the line with 2.0 m/s² of braking ([raceline optimizer](#raceline-optimizer)) |

- **Result:** raising the speed then went much more smoothly. On race day, before the race, top speed went from 3.75 to
  5.2 m/s. The car drove more than 40 full autonomous laps at 5.0 m/s, and its best lap was 19.84 s. It was not
  flawless: [decision 7](#7-re-set-the-pose-before-re-engaging-and-gate-pose-updates-against-the-gyro) covers a wall hit
  at 5 m/s.

### 7. Re-set the pose before re-engaging, and gate pose updates against the gyro

- **Problem:** in one race-day run the car turned into the wall at the end of the long straight at about 5 m/s.
- **Evidence:** the speeds matched the raceline, so it was not overspeed. Comparing the estimator's heading with the
  heading integrated from the gyro showed six particle-filter updates in 0.3 s that rotated the pose by 3–18° each,
  ending more than 80° wrong, which is physically impossible given the gyro. MPPI was steering correctly for the car it
  thought it had. In 24 other passes through the same corner at about 5 m/s (three runs), the estimator's heading
  stayed within 6° of the gyro. A second hit followed because autonomy was handed back without resetting the pose.
- **Likely cause:** something that is not on the map blocked the LiDAR. On that pass only 48 % of the beams matched the
  map, against 80–94 % on 11 normal passes through the same spot, so the particle filter lost its position.
- **Decision:** an operating rule (always re-set the pose before re-engaging), which prevented the second kind of hit.
  The lasting fix is a filter that rejects pose updates the gyro contradicts: state estimator 2
  ([plan](docs/EKF2_PLAN.md)).

<p align="center">
  <img src="figures/localization_failure.png" alt="Left: the estimated heading swings right while the gyro shows the car turning left, until the wall hit. Right: dead reckoning curves toward the inner wall while the estimated path heads for the outer wall" width="860">
  <br><em>The last two seconds before the hit. The gyro shows the car turning left while the estimate swung right, so MPPI steered even further left. Right: the estimated path against dead reckoning from wheel speed and gyro.</em>
</p>

### 8. Fit the vehicle model to logged driving

- **Problem:** in corners MPPI's model predicted the car turning more than it did, so the car ran wide.
- **Evidence:** fitting the single-track model's tire stiffnesses and yaw inertia to 10 race-track runs cut the
  1-second heading prediction error in corners from 0.196 to 0.103 rad (the same in leave-one-run-out checks). A Magic
  Formula tire cut it further on held-out runs (0.27 → 0.20 rad and 0.18 → 0.13 rad).
- **Decision:** keep all three models behind one config switch (`DYN_MODEL`); tests show the other two models are
  bit-for-bit unchanged by the Magic Formula option.
- **Status:** the Magic Formula model was fitted on race-day data
  ([system_id/](system_id/mppi_mf_fit_2026-12-13/README.md)) but has not been driven yet.

### 9. Make the deadman fail closed

- **Problem:** the standard F1TENTH joystick setup blocks autonomy only by publishing "stop" while the joystick
  sends messages. In Dec 2026 the joystick went silent, and 1.1 s later the car drove off under MPPI with no button
  held. It ran for 63 s.
- **Decision:** a lock-based deadman (`ackermann_mux` lock topic with a 0.3 s timeout) that fails closed: no input means
  stop. A hold-SPACE keyboard version was built for driving without a controller.
- **Result:** tested on an isolated ROS domain against the real mux (not on the car): every stop path worked, and
  killing the process blocked `/drive` within 0.26 s.
  <!-- TODO: the scripts are in ~/f1tenth_ws/no_controller in the data archive; add them to this repo and link them here. -->

### 10. Checkpoint 2: fix tracking errors one cause at a time

Three days on the real car with the MPC before checkpoint 2, starting from a VESC that had to be replaced. One cause at
a time:

- **The VESC died** (no USB device on any port, cable or computer) and was replaced. The new one drove the car
  backwards under the MPC; two quick fixes had hidden a reversed motor direction, so it was fixed once at the source.
- **The particle filter wasted 5 of 6 CPU cores** on idle OpenBLAS threads. One environment variable raised its update
  rate from 16.7 to 27.7 Hz and halved the MPC's solve time.
- **Obstacle detection published nothing on the car.** Replaying the recorded data offline showed its coordinate
  transforms were being starved; a one-line fix took it from 0 to 14.6 detections per second. Later fixes: obstacle
  boxes that only ever grew, walls seen as obstacles because the map is up to 0.2 m off, and a car that could stop
  forever (now it stops and rescans).
- **The car cut inside every corner and hit walls.** The new VESC's steering calibration turned the wheels 25 % further
  than commanded. The MPC tracked the LiDAR as if it were the rear axle, 0.27 m too far forward; this was found by
  measuring how the pose point drifts into turns and confirmed in a closed-loop simulation running the real MPC code.
  The delay compensation was 0.26 s while the car's delay was 0.20 s. MPC weights and a too-coarse 0.1 s prediction step
  made it steer early.
- **The car's limits were measured** instead of guessed: grip μ ≈ 0.40, and an acceleration ceiling of 3.2 m/s² set by
  the VESC's ramp, not the motor. These measurements, and the run recorder and analysis tools built that week, carried
  over to the final race.

Every step is in [TUNING_LOG.md](plans/TUNING_LOG.md), with the run that proves it.

---

## What to work on next

1. **Region-dependent estimator noise and MPPI cost weights.** Today one set of EKF process and sensor noise, and one
   set of MPPI cost weights, covers the whole track. Splitting the track into regions (the long straight, the S-bends,
   the hairpin, places where passing is possible) would let each have its own settings. The estimator could trust the
   LiDAR pose more or less depending on how well each section's walls pin down position, and allow more yaw uncertainty
   in corners, where the model is weakest. MPPI could track the raceline tightly where there is no room and loosen it
   where it can pass. Curvature-scaled steering noise ([decision 3](#3-damp-the-weave-with-curvature-scaled-sampling-noise-not-a-more-accurate-delay-model))
   is a first step of this kind.
2. **State estimator 2, with a redundant IMU** ([full plan](docs/EKF2_PLAN.md)). A second EKF (robot_localization, in
   the map frame) fuses wheel speed, the gyro and the particle-filter pose. The pose is moved to the rear axle, stamped
   at scan time, and given 2–5× its reported covariance. EKF₂ replaces the assembler as the source of
   `/state_estimate`; the current EKF stays as it is and keeps feeding the particle filter.
   - A Mahalanobis gate (pose rejection threshold 3.4) throws out pose updates that the gyro and wheel speed
     contradict, which is the fix for the wall hit in
     [decision 7](#7-re-set-the-pose-before-re-engaging-and-gate-pose-updates-against-the-gyro). The filter recovers
     after about 0.5 s of rejected poses.
   - Late scans are fused at their own time (`smooth_lagged_data`, 1 s history) instead of predicted forward.
   - A second IMU, independent of the VESC: today wheel speed and gyro both come through the VESC, so one USB dropout
     loses both. A separate IMU keeps the yaw rate through a dropout and lets the filter catch a faulty gyro.
   - Gyro bias stays calibrated in `sensor_prep` (the small node that turns the raw wheel speed and gyro into filter
     inputs), and is estimated in a hand-written shadow EKF₂ (gating, rewind-update-repredict for late measurements, an
     optional bias state).
3. **A minimum-time raceline fast enough for race day.** A minimum-time optimizer gains most where the car is limited
   by acceleration or braking rather than grip, as on our track, but at 10 minutes or more per line it was too slow
   for the changes we made between runs ([raceline optimizer](#raceline-optimizer)). The plan is to start from
   [global_racetrajectory_optimization](https://github.com/AhmadAmine998/global_racetrajectory_optimization) for a
   more optimal, physics-based optimizer, and make it fast enough to rerun between runs. It needs system ID we do not
   have yet: mass and centre-of-gravity height (a tilt test), yaw inertia separately from the tire stiffnesses, the
   friction circle, and the power and braking limits at speed. The race-day logs cannot show these, because MPPI never
   asked for them.

---

## Build and run

The car used two ROS 2 workspaces: the normal one, and a second one that builds only the GPU planner against a Python
environment with CUDA JAX.

```
~/f1tenth_ws/src/
    f1tenth_system/     https://github.com/f1tenth/f1tenth_system (jazzy-devel): VESC, SICK LiDAR, joystick, mux
    range_libc/         https://github.com/f1tenth/range_libc: ray casting for the particle filter
    RoboRacer/          this repo: particle_filter, state_estimation, state_estimation_msgs are built from here
~/f1tenth_gpu_ws/
    src/RoboRacer/      this repo again: mppi and mppi_bringup are built from here
    venv/               Python with CUDA JAX
    gpu_env.sh
```

The car's tuned `f1tenth_system` files are not upstream and not in this repo yet: `f1tenth_stack/config/vesc.yaml`
(steering calibration, speed and current limits), `config/joy_teleop.yaml` (hold LB = autonomy, RB = manual) and
`launch/sick_tim_5xx.launch`.
<!-- TODO: commit them to this repo (e.g. car_config/) with instructions to copy them over the upstream files. -->

### 1. Base workspace

```bash
mkdir -p ~/f1tenth_ws/src && cd ~/f1tenth_ws/src
git clone --recursive -b jazzy-devel https://github.com/f1tenth/f1tenth_system.git
git clone -b humble-devel https://github.com/f1tenth/range_libc.git     # see its README if the build needs extra steps
git clone https://github.com/JacobBau04/RoboRacer.git
touch RoboRacer/mppi/COLCON_IGNORE RoboRacer/mppi_bringup/COLCON_IGNORE   # built in the GPU workspace
cd ~/f1tenth_ws && colcon build --symlink-install --packages-up-to f1tenth_stack particle_filter state_estimation
```

### 2. GPU workspace

```bash
mkdir -p ~/f1tenth_gpu_ws/src && cd ~/f1tenth_gpu_ws/src
git clone https://github.com/JacobBau04/RoboRacer.git
python3 -m venv --system-site-packages ~/f1tenth_gpu_ws/venv
~/f1tenth_gpu_ws/venv/bin/pip install "jax[cuda13]==0.7.2"
source /opt/ros/jazzy/setup.bash && source ~/f1tenth_ws/install/setup.bash
cd ~/f1tenth_gpu_ws && colcon build --symlink-install --packages-select mppi mppi_bringup
cat > ~/f1tenth_gpu_ws/gpu_env.sh <<'EOF'
source /opt/ros/jazzy/setup.bash
source ~/f1tenth_ws/install/setup.bash
source ~/f1tenth_gpu_ws/install/setup.bash
EOF
```

The race launch refuses to start without the venv (or `MPPI_GPU_PYTHON=/path/to/python3`), and the node refuses to
start without a GPU. It never quietly falls back to the CPU.

### 3. On the car (three terminals)

```bash
# every terminal
export ROS_DOMAIN_ID=12

# 1. drivers: VESC, LiDAR, joystick, mux. Hold LB about 1 s afterwards: /odom starts after the first steering command.
source ~/f1tenth_ws/install/setup.bash
ros2 launch f1tenth_stack sick_bringup_launch.py

# 2. state estimation. Keep the car still for about 2 s (gyro calibration), then set the pose with /initialpose.
source ~/f1tenth_ws/install/setup.bash
ros2 launch state_estimation estimation_launch.py estimator:=1C \
  config:=$HOME/f1tenth_gpu_ws/src/RoboRacer/mppi/config/mppi_params_opptrack_gpu.yaml

# 3. planner (the first plan takes about 3 s while the GPU compiles)
source ~/f1tenth_gpu_ws/gpu_env.sh
ros2 launch mppi race3_real_debug_launch.py map:=race3_final \
  raceline:=race3_final/race3_final_s36_m40_mu35.csv v_max:=3 estimator:=1C \
  config:=$HOME/f1tenth_gpu_ws/src/RoboRacer/mppi/config/mppi_params_opptrack_gpu.yaml \
  note:="what this run tests"
```

Before driving a new setup, go through the checks in
[state_estimation/README.md](state_estimation/README.md#estimator-1c-ekf1c). Once the car laps cleanly at 3 m/s, the
5 m/s line is `race3_final_s36_m40_mu32_v50_b20.csv` with `v_max:=5.0`.

Hold LB for autonomy; let go or press RB to take over. Start slow (`v_max:=3` with the `..._mu35.csv` raceline) on a new
track. If the car is handed back after a hit or a pose jump, set `/initialpose` again first.

`race3_real_debug_launch.py` also records the run (see [Data and analysis](#data-and-analysis)). `race3_real_launch.py`
is the same without recording.

### 4. Simulation

The sim uses [f1tenth_gym_ros](https://github.com/f1tenth/f1tenth_gym_ros) (`dev-jazzy`) with four cars: ours and three
opponents that follow a raceline.

```bash
ros2 launch f1tenth_gym_ros gym_bridge_launch.py config:=<repo>/mppi/config/sim_race3.yaml num_agents:=4
ros2 launch mppi sim_race3_launch.py          # or sim_race3_debug_launch.py to record
CSV=<repo>/mppi_bringup/waypoints/race3/race3_raceline.csv
for n in "" 2 3; do python3 <repo>/mppi/tools/opp_driver.py --speed 1.5 --csv $CSV \
  --ns /opp_racecar$n --drive /opp_drive$n & done; wait
```

### Tests (no ROS needed)

```bash
cd mppi && python3 -m pytest test -q        # dynamics models, speed command, perception
cd state_estimation && python3 -m pytest test -q
```

---

## Configuration reference

| File | Use |
|---|---|
| `mppi/config/mppi_params_opptrack_gpu.yaml` | **race configuration**: car, GPU, 4096 rollouts, opponent tracking |
| `mppi/config/mppi_params_opptrack_sim_gpu.yaml` | the same for the simulator |
| `mppi/config/mppi_params_opptrack_gpu_st1206.yaml` | single-track model refit on race-day data (not driven) |
| `mppi/config/mppi_params_opptrack.yaml`, `..._oppkin*.yaml` | CPU versions and other opponent modes |
| `mppi/config/mppi_params.yaml`, `..._kinematic.yaml`, `..._sim.yaml` | earlier configurations |
| `state_estimation/config/estimators/*.yaml` | per-estimator settings (pose topic, offsets, delay) |
| `state_estimation/config/ekf1c.yaml` | the current state estimator (`1C`): every model number, with where it came from |

Most-used switches:

| Setting | Where | Values |
|---|---|---|
| `estimator` | config file or launch | `1C` (current: EKF with fitted tires, residual dynamics network and particle filter), `1A` (the earlier EKF; the config files still select it, so pass `estimator:=1C`) or `pf` (particle filter alone). Give the same value to both launches |
| `delay_comp` | config file (top level) | 0.17 s on the GPU car config |
| `DYN_MODEL` / `dyn_model:=` | config / launch | `kinematic`, `st` (raced), `st_mf` (not driven yet) |
| `T`, `NODE_MIN_PERIOD_S` | config | 4096 rollouts; 0.075 s minimum period |
| `U_STD`, `STEER_STD_KAPPA` | config | sampling noise; steering noise grows with raceline curvature |
| `OPP_BUBBLE_GROW` | config | `false` (raced): fixed bubble; `true`: widens sideways with prediction time (not driven) |
| `map:=`, `raceline:=`, `v_max:=` | launch | map name, raceline CSV under `mppi_bringup/waypoints/`, top speed |
| `detector:=` | launch | `cpp` (default) or `python` opponent detector |
| `note:=` | debug launch | free text saved with the run |

Raceline file names encode the optimizer settings: `race3_final_s36_m40_mu32_v50_b20.csv` = maximum steering 0.36 rad,
0.40 m wall margin, friction 0.32, top speed 5.0 m/s, braking 2.0 m/s².

---

## Data and analysis

- Each debug-launch run is saved as `mppi/data/<date>_<time>/`: the rosbag (`bag/bag_0.mcap`), `meta.json` (git commit,
  config, launch arguments), the node source that ran, lap times (`laps.csv`), events, and a summary with plots
  (`run.png`) made by `mppi/tools/run_analysis.py`. The plots need `mpc/tools/run_analysis.py` too.
- Run data is **not** in git (`mppi/data/` is ignored). The exception is the race-day signals used for model fitting
  and the state estimator ([system_id/](system_id/mppi_mf_fit_2026-12-13/data/), one `raw.npz` per run). The full recorded dataset
  (about 11 GB of rosbags from Nov and Dec 2026, plus run folders) is archived separately.
  <!-- TODO: dataset link (e.g. Zenodo or Hugging Face). -->
- The bags are MCAP files and carry their message definitions, so they can be read without ROS, e.g. with
  `pip install rosbags` or `mcap-ros2-support`.
- Analysis tools: `mppi/tools/run_analysis.py`, `frenet_summary.py`, `tyre_fit.py` / `tyre_fit_st.py` (model fits),
  `bench_dynamics.py` (planner timing per model), `closed_loop_test.py` (the real node against a car-like simulated
  plant), `max_steer_test.py`; `state_estimation/tools/replay_1c.py` (the state estimator on recorded runs).

---

## Repository layout

| Folder | What |
|---|---|
| `mppi/` | MPPI planner node (JAX), configs, launch files, opponent detector and predictor, run recorder and analysis tools, tests |
| `mppi_bringup/` | maps and racelines (`waypoints/race3_final/` = final-race track), sim launch files |
| `state_estimation/`, `state_estimation_msgs/` | the state estimator: EKF with fitted tires and residual dynamics network (`ekf1c`), `state_assembler`, and the switch to the earlier estimators (`1A`, `pf`) |
| `particle_filter/` | fork of the F1TENTH particle filter used by every estimator |
| `system_id/` | model fits on race-day data: Magic Formula tires (`st_mf`), the state estimator study, and the race-day signals they use |
| `residual_dynamics/` | the first residual dynamics study (open loop), a stepping stone to the current network |
| `mpc/` | the checkpoint-2 linear MPC with obstacle avoidance, and its tools (`run_analysis.py` is shared with MPPI) |
| `min_curv_raceline/` | older snapshot of the raceline optimizer; the current version is [min_curv_raceline](https://github.com/JacobBau04/min_curv_raceline) |
| `raceline_UI_f1tenth/` | Raceline Studio: web raceline editor that can push a line live to a running node |
| `mppi_debug/`, `side_patches/` | debugging tools and small patches |
| `figures/` | figures used in the docs |
| `media/` | photos of the car and videos of the final race |
| `docs/` | the EKF₂ plan and the original course lab handout |
| `plans/` | working notes from the season: tuning log, change logs, plans, reports and old run instructions |

More documentation:
- [docs/EKF2_PLAN.md](docs/EKF2_PLAN.md): state estimator 2 (EKF₂ with a redundant IMU), planned
- [plans/TUNING_LOG.md](plans/TUNING_LOG.md): checkpoint-2 MPC tuning log (sim, then the checkpoint 1 and 2 tracks); every milestone with its evidence
- [Final-race change log](plans/CHANGES_12_4.md): code changes in Dec 2026 (problem, change, why, test)
- [mppi/GPU_README.md](mppi/GPU_README.md): GPU setup and results
- [plans/ESTIMATOR_SWITCH.md](plans/ESTIMATOR_SWITCH.md), [state_estimation/README.md](state_estimation/README.md): estimators
- [mppi/PERCEPTION.md](mppi/PERCEPTION.md): opponent detection and prediction
- [plans/FRENET_REPORT.md](plans/FRENET_REPORT.md), [plans/SIM_TO_REAL_NOTES.md](plans/SIM_TO_REAL_NOTES.md),
  [plans/MIN_TIME_RACELINE_PLAN.md](plans/MIN_TIME_RACELINE_PLAN.md)

---

## Detailed system architecture

The nodes that drive the car, the topics between them, and the coordinate frame of each message. Helper nodes, such as
the recorder and the display tools, are left out.

<p align="center">
  <img src="figures/system_architecture_detailed.png" alt="Detailed node diagram: the VESC and LiDAR drivers feed state estimation (sensor prep, EKF with residual network, particle filter, state assembler), opponent detection and prediction, then the MPPI planner, the command mux and the motor and servo commands. Arrows are colored by coordinate frame" width="1000">
</p>

### Coordinate frames

| Frame | Where it is | What is given in it |
|---|---|---|
| `map` | Fixed to the track. It belongs to the SLAM map, which has 5 cm cells and its lower-left corner at (−15.90, −2.79) m | Raceline, walls, opponents, the car's pose in `/state_estimate`, MPPI's rollouts |
| `odom` | Fixed where the odometry started. Smooth, but it drifts away from `map` | `/odom` and `/ekf1c/odometry`. Each drifts in its own way, so their poses can't be mixed |
| `base_link` | Center of the rear axle, x forward, y left | Speed, yaw rate, steering angle, drive commands |
| `laser` | The LiDAR, 0.27 m ahead of `base_link` and 0.11 m above it, facing the same way | `/scan`. The particle filter's pose is the pose of this frame |
| Raceline (s, d) | s is the distance along the raceline, d the offset to its left. Not a ROS frame | MPPI's tracking cost, the opponents' predicted motion |

<p align="center">
  <img src="figures/coordinate_frames.png" alt="The map, odom, base_link, laser and raceline frames drawn on the real track and on the car, and the node that publishes each transform" width="900">
  <br><em>The frames at one moment of a race-day run. The odom frame shown is the wheel odometry's: in 4 s and 12.7 m of driving it moved 3.1 m and turned 36° on the map.</em>
</p>

**From a LiDAR scan to the pose MPPI uses.** The particle filter gives the LiDAR's pose at the time of the scan, $t_s$.
The state assembler shifts it to the rear axle and adds the motion the EKF measured since the scan:

```math
T_{\text{map}}^{\text{base}}(t) = \underbrace{T_{\text{map}}^{\text{laser}}(t_s)}_{\text{particle filter}} \cdot T_{\text{laser}}^{\text{base}} \cdot \underbrace{T_{\text{odom}}^{\text{base}}(t_s)^{-1} \cdot T_{\text{odom}}^{\text{base}}(t)}_{\text{EKF motion since the scan}}
```

Only the motion since the last scan comes from `odom`, so its long-term drift cancels out. The driving nodes do not read
the TF tree. They use the poses in the messages and the fixed 0.27 m offset, and TF is there for display.

---

## Team

<!-- TODO: confirm names and roles. -->

| Member | Main contributions |
|---|---|
| Jacob Bauman | Real-car bring-up and race code: checkpoint-2 MPC and obstacle avoidance; MPPI on the real car (pose offset, delay compensation, steering limits); GPU MPPI; state estimation (EKF with fitted tire parameters, residual dynamics neural network, particle filter); vehicle model fits and car-limit measurements; minimum-curvature raceline optimizer, Frenet costs and racelines; run recorder and analysis tools |
| Simon Higgins | Original MPPI controller in JAX, bring-up packages and Raceline Studio; multi-car simulation; opponent cost modes and kinematic opponent predictor; single-track tire model option; tuned configurations; two-stage MPPI (on branch `project`) |
| Shafaa Munjal | Real-car opponent detection and prediction: scan timing and stationary-object fixes |
