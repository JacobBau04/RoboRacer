# State estimator 1C: fitted dynamics and a residual network (2026-12-17)

**Question.** The car's estimator (1A) predicts with constant acceleration and constant yaw rate: it does not know
what the car was told to do. Does an estimator that knows the speed and steering commands, and how this car responds
to them, predict the car better? Which speed and yaw models, and does a small residual neural network add anything on
top of the physics?

**Answer.** Yes, by a wide margin, and it holds on locked test runs. Estimator **1C** is an EKF whose prediction uses
the commands, a fitted speed loop (acceleration lag + a drifting bias) and the single-track tyre model refit to
race-day data. A residual network on top cuts the heading error another 25 % but does nothing for speed 60 ms ahead.
1C with the tyre model and the network now runs on the car as estimator `1C`
([state_estimation/README.md](../../state_estimation/README.md#estimator-1c-ekf1c)).

| | speed 60 ms ahead | heading 200 ms ahead, in corners | position 200 ms ahead | heading after 1 s with no wheel speed or gyro |
|---|---|---|---|---|
| 1A, as configured on the car | 75.9 mm/s | 5.47° | 3.61 cm | 49° |
| 1A, noise retuned | 36.6 mm/s | 5.34° | 2.75 cm | 49° |
| 1C + tyre model | 22.8 mm/s | 1.62° | 1.00 cm | 4.7° |
| **1C + tyre model + network (on the car)** | **22.8 mm/s** | **1.21°** | **0.84 cm** | **3.3°** |
| *locked test runs, scored once:* 1A / 1C + tyre / + network | 39.1 / 24.4 / 24.6 mm/s | 4.94 / 1.54 / 1.15° | 2.70 / 1.00 / 0.85 cm | 49 / 3.3 / 2.7° |

Development rows: cross-validated over whole runs (4 folds), networks averaged over 3 seeds. "Ahead" = predicted from
the filter's own estimate with the last command it has held, as a live filter must. Truth = wheel speed and integrated
gyro. The 1-s dropout is a stress test of the model alone: on race day wheel speed and gyro dropped out together twice in
41 minutes, for about 0.35 s each (1A 8.5-17°, 1C + tyre 1.8-2.6° at 0.25-0.5 s).

![Error against prediction time](results/figures/horizon.png)

![Sensor dropout: wheel speed and gyro lost, commands keep coming](results/figures/dropout.png)

## Data

Race day 2026-12-06 on `race3_final`, the runs in [../mppi_mf_fit_2026-12-13/data](../mppi_mf_fit_2026-12-13/data)
(MPPI driving, up to 5.6 m/s).
- **Development:** 23 runs, cut into 724 pieces of 3 s of clean driving (30 minutes). Clean = MPPI driving: joystick,
  wall hits, pins, launches and `/drive` gaps are cut.
- **Locked test:** 11-26-53, 16-43-42 and the race itself, 19-07-41. Scored once, at the end; nothing was chosen from them.
- **Dropped:** 12-48-42 (an orphan recorder that duplicates other runs), 11-50-15 (the car slid), 18-50-35 (full-lock
  steering gave almost no yaw: the steering was not acting).

## Method

- **One filter for every candidate** ([code/jf.py](code/jf.py)): 1A or 1C with any speed model, any yaw model and an
  optional network. Every wheel-speed and gyro sample at its own time stamp, Jacobians by finite differences, batched
  over all pieces. Each candidate gets its own noise settings by maximum likelihood, so none loses on tuning.
- **Speed models** ([code/models.py](code/models.py)): a ladder from "speed constant" to second-order speed loops with
  delays, limits and drag. Rule fixed in advance: the simplest model within 10 % of the best 60 ms ahead. Winner: M6
  (speed loop with an acceleration lag, `ku` 5.14 1/s, `ta` 87 ms) plus a random-walk acceleration bias.
- **Yaw models** ([code/yaw_models.py](code/yaw_models.py)): constant yaw rate (1A), the kinematic bicycle, a fitted
  kinematic model with understeer, and MPPI's single-track tyre model with the team's 12-06 values or refit here
  (`C_SF` 9.34, `C_SR` 32.4, `I` 0.112 kg m², steering delay 87 ms, trim 0.011 rad).
- **Residual network** ([code/nn2.py](code/nn2.py)): adds a bounded correction to the speed and yaw-rate derivatives.
  11 inputs (speed, yaw rate, commands, the model's own prediction, steering and speed-command history, battery
  voltage), two tanh layers of 32, last layer started at zero. Trained through 0.3-s simulations that start from the
  filter's own estimates, half of them with the commands held, because that is how the filter uses it. Rule: it must
  beat its base by more than the seed-to-seed spread, on most runs.

## What the network does and doesn't do

- Heading 200 ms ahead in corners: −25 % on 23 of 23 runs for every seed. **Passes.**
- Speed 60 ms ahead: +0.1 %, better on only 8-11 of 23 runs. **Fails.** It helps speed at 200 ms (−9.5 %).
- A first network, trained on open-loop rollouts with the commands that were really sent, was 19 % better in
  simulation and 17 % *worse* inside the filter: it had learned the next command, which a live filter does not have.

![What the network changes, in simulation and inside the filter](results/figures/nn_sim_vs_filter.png)

## On the car

The car runs [state_estimation/state_estimation/ekf1c_core.py](../../state_estimation/state_estimation/ekf1c_core.py)
(one message at a time). [code/check_port.py](code/check_port.py) feeds it the same messages as `jf.py`: the
estimates agree to 1e-13 after every one of 215,747 messages, with and without the network. Two additions for live
use, both inactive on the scored data:
- the speed loop is capped at the car's measured acceleration and braking (4.7 / 4.5 m/s²); a joystick takeover
  (5 → 0 m/s) otherwise asks the model for 26 m/s² of braking;
- Euler sub-steps are never longer than 10 ms (the tyre model is stiff just above 1 m/s).

## What the data could not tell

- **Wheel slip.** The truth is wheel speed; the 12-06 bags (LiDAR, accelerometer) were not available to check it.
- **Limits.** MPPI never asked for more than it allowed itself, so acceleration and braking limits, power limits and
  grip (μ fixed at 0.45) are untested; the tyre model is only exercised in its near-linear range.
- **Another day.** One day, one track, one set of tyres.
- **The car.** Nothing here has driven yet.

## Reproduce

In `code/` (about 2 hours on 6 cores; the networks in `results/nn/` are not in git and are retrained by `nn2.py`):

```
python -m pytest test_pack.py test_jf.py -q
python fit_ladder.py --data ../../mppi_mf_fit_2026-12-13/data
python fit_yaw.py --data ../../mppi_mf_fit_2026-12-13/data
python compare.py --data ../../mppi_mf_fit_2026-12-13/data ladder
python compare.py --data ../../mppi_mf_fit_2026-12-13/data yaw
python nn2.py --data ../../mppi_mf_fit_2026-12-13/data
python compare.py --data ../../mppi_mf_fit_2026-12-13/data methods
python compare.py --data ../../mppi_mf_fit_2026-12-13/data final        # once
python make_report.py; python make_figs.py; python make_report.py
python check_port.py --data ../../mppi_mf_fit_2026-12-13/data           # the car's code against jf.py
```

[results/REPORT.md](results/REPORT.md) is the full report: all 12 estimators on development and test runs, every stage,
and what did not work. `reference/` holds unchanged copies of the repo's older filter files that `test_pack.py` checks
against.
