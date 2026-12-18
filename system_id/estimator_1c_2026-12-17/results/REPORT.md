# 1C with fitted dynamics, and a residual network: report

**Best estimator: 1C with M6 + bias for speed and the single-track tyre model for yaw** (tyres refit on the development runs). Against 1A it cuts the speed error 60 ms ahead by 38 %, the heading error 200 ms ahead in corners by 70 %, and the heading error after 1 s without wheel speed and gyro from 49° to 4.7°.  
**The residual network passes the rule for heading, not for speed:** inside the filter it changes the speed error 60 ms ahead by +0.1 % and the heading error 200 ms ahead in corners by -25.4 % (mean of 3 seeds; seed spread 1.1 and 1.1 points). The brief's rule needs a gain larger than the seed spread, on most runs, on both outputs.  
**Locked test runs (scored once):** 1A 39.1 mm/s and 4.94°, 1C + tyre 24.4 mm/s and 1.54° (speed 60 ms, heading 200 ms in corners).

## The table

Development runs, cross-validated over whole runs (4 folds): everything used on a fold (physics parameters, networks) was fitted without its runs. Each estimator has its own maximum-likelihood noise settings, except "1A (car)" and "1C (repo)", which keep the settings they have today. Networks: mean of 3 seeds.

| estimator | speed 60 ms [mm/s] | speed 200 ms [mm/s] | heading in corners 60 / 200 ms [deg] | position 200 ms [cm] | 1 s without wheel speed and gyro: heading [deg] / position [cm] |
|---|---|---|---|---|---|
| 1A (car) | 75.9 | 272 | 0.70 / 5.47 | 3.61 | 49.4 / 120 |
| 1A | 36.6 | 157 | 0.65 / 5.34 | 2.75 | 49.1 / 122 |
| 1A + tyre | 36.3 | 156 | 0.33 / 1.66 | 1.52 | 8.4 / 71 |
| 1A + NN | 29.9 | 133 | 0.30 / 1.35 | 1.32 | 5.9 / 29 |
| 1A + NN + tyre | 29.4 | 129 | 0.25 / 1.22 | 1.24 | 4.2 / 26 |
| 1C (repo) | 109.7 | 107 | 0.78 / 4.54 | 2.53 | 20.2 / 58 |
| 1C | 22.8 | 80 | 0.38 / 1.89 | 1.16 | 4.8 / 16 |
| 1C + tyre | 22.8 | 80 | 0.32 / 1.62 | 1.00 | 4.7 / 15 |
| 1C + NN | 22.8 | 73 | 0.27 / 1.25 | 0.86 | 3.7 / 13 |
| 1C + NN + tyre | 22.8 | 72 | 0.25 / 1.21 | 0.84 | 3.3 / 12 |
| 1C + tyre (team values) | 22.8 | 80 | 0.33 / 1.67 | 1.06 | 5.6 / 19 |
| 1C + tyre + current | 24.5 | 80 | 0.32 / 1.61 | 0.98 | 4.7 / 15 |

Locked test runs (11-26-53, 16-43-42 and the race 19-07-41), scored once, nothing chosen from them:

| estimator | speed 60 ms [mm/s] | speed 200 ms [mm/s] | heading in corners 60 / 200 ms [deg] | position 200 ms [cm] | 1 s without wheel speed and gyro: heading [deg] / position [cm] |
|---|---|---|---|---|---|
| 1A (car) | 80.9 | 290 | 0.63 / 5.06 | 3.67 | 49.0 / 152 |
| 1A | 39.1 | 168 | 0.58 / 4.94 | 2.70 | 48.6 / 155 |
| 1A + tyre | 38.8 | 167 | 0.29 / 1.58 | 1.57 | 6.5 / 74 |
| 1A + NN | 31.6 | 143 | 0.26 / 1.23 | 1.33 | 4.3 / 26 |
| 1A + NN + tyre | 30.9 | 136 | 0.22 / 1.18 | 1.27 | 2.8 / 24 |
| 1C (repo) | 118.1 | 117 | 0.69 / 4.12 | 2.54 | 15.3 / 54 |
| 1C | 24.5 | 87 | 0.35 / 1.76 | 1.19 | 3.5 / 18 |
| 1C + tyre | 24.4 | 87 | 0.29 / 1.54 | 1.00 | 3.3 / 16 |
| 1C + NN | 24.8 | 81 | 0.24 / 1.17 | 0.88 | 2.7 / 12 |
| 1C + NN + tyre | 24.6 | 80 | 0.23 / 1.15 | 0.85 | 2.7 / 11 |
| 1C + tyre (team values) | 24.5 | 87 | 0.30 / 1.58 | 1.08 | 5.5 / 23 |
| 1C + tyre + current | 26.1 | 88 | 0.29 / 1.53 | 0.99 | 3.4 / 16 |

Truth: wheel speed and the integrated gyro. "Ahead": from the filter's own estimate, with the last command it knows held (as on the car). Corners: yaw rate above 1 rad/s within the 200 ms. Position: the error in the car's own start frame, from the predicted speed and heading.

## Plots

![Error against prediction time.](figures/horizon.png)
*Error against prediction time.*

![Sensor dropout: wheel speed and gyro lost, commands keep coming.](figures/dropout.png)
*Sensor dropout: wheel speed and gyro lost, commands keep coming.*

![What the network changes: in simulation, and inside the filter.](figures/nn_sim_vs_filter.png)
*What the network changes: in simulation, and inside the filter.*

![Speed models inside the filter, and the selection rule.](figures/ladder.png)
*Speed models inside the filter, and the selection rule.*

![Yaw models inside the filter.](figures/yaw.png)
*Yaw models inside the filter.*

![All estimators: development (filled) and locked test runs (open).](figures/methods.png)
*All estimators: development (filled) and locked test runs (open).*

Wheel slip: not plotted, because it was not checked (stage 0, below).

## Stage by stage, and why

**Stage 0, ground speed from the bags: not done.** The 2026-12-06 bags are not on this laptop (only 12-04 and 12-05 bags are, in Downloads). Every score below therefore uses the wheel speed as the truth; if the wheels slip, all models are wrong in the same way and no score shows it. This is the first thing to do when the bags are back.

**Stage 1, the ladder.** `fit_ladder.py`, `ekf_score.py`, `yaw_check.py` and `residual_nn.py --base M6` reproduce the VM's numbers exactly (M6: 63 mm/s simulated at 0.2 s, 25.5 mm/s in the filter at 60 ms; network 51 mm/s, better on 21 of 22 runs). Then one change to the data: run 18-50-35 is dropped. Full-lock steering at 2-3 m/s gave almost no yaw there (gyro / kinematic yaw rate 0.04, every other run 0.5-0.65): the steering was not acting.

Added, one physical effect at a time:
- `jf.py`, a joint filter: 1A or 1C with any speed model, any yaw model and an optional network, every wheel and gyro sample at its own time stamp, batched over 724 pieces of driving. A test checks it against `ekf_score.py` (itself checked against the repo's 1C). It also predicts heading and position, and runs the dropout test.
- A drifting bias state on M6 and M7 (the brief's "classical rival"): 25.5 → 22.8 mm/s at 60 ms.
- Yaw models (`yaw_models.py`, `fit_yaw.py`): 1C's own, a fitted kinematic model (understeer K 0.0225, steering delay 87 ms, steering trim 0.0109 rad, time constant 53 ms), and the MPPI single-track tyre model with the team's 12-06 values and refit here (C_SF 9.34, C_SR 32.4, I 0.112, delay 87 ms, trim 0.0110 rad; mu fixed at 0.45). The fold-to-fold spread is small (see `yaw.json`).
- Motor current as a third sensor: I = 9.35 a + 0.56 v + 8.55 A (R² 0.94 on the development runs).

**Stage 2, the choice.** Rule fixed in advance: the simplest speed model within 10 % of the best at 60 ms. Best: M6 + bias (22.8 mm/s). M6 alone is 12 % worse, just outside. So the bias state is part of the base, and the network has to beat it (stage 3.6).

**Stage 3, the network** (`nn2.py`). Two outputs (acceleration and yaw acceleration), zero start, bounded, trained through 0.3-s simulations, split by run, 3 seeds. Changed from `residual_nn.py`: rollouts start from the filter's own estimate and half of them hold the commands (stage 3.4), which is how the filter uses it; command history and battery voltage as inputs (Jacob's residual_dynamics study); tanh, because the filter differentiates the network every step. Simulated, cross-validated, at 200 ms: speed -6 % / heading -31 % with the commands really sent, -11 % / -19 % with them held. Inside the filter: -9.5 % / -25.4 % (heading in corners). 

Rule check (speed 60 ms; heading 200 ms in corners):

- v60: change +0.1 %, seed spread 1.1 points, runs improved per seed 8/23, 11/23, 10/23 → fails
- psi200_c: change -25.4 %, seed spread 1.1 points, runs improved per seed 23/23, 23/23, 23/23 → passes

**Stage 4, the final check, once.** M0 94.7 mm/s, CA 39.1 mm/s, M6 27.4 mm/s, M6 + bias 24.5 mm/s at 60 ms (speed models alone, yaw held): the same order as on the development runs. In the estimator table, 1A < 1C < 1C + tyre < 1C + tyre + network keeps its order for heading and position; estimators within about 2 % of each other swap places. Nothing was re-tuned.

## What the data could not tell

- **Wheel slip.** The truth is the wheel speed. Without the bags (stage 0) nothing here can see slip.
- **The limits.** MPPI never asked for more than it allowed itself, so acceleration and braking limits, the power limit and the friction circle (M2, M3, M5) are untestable, and the tyre grip mu stays fixed at 0.45. The tyre model is only tested in its near-linear range.
- **Mass, centre of gravity and inertia separately.** The tyre fit identifies ratios; its inertia is an effective value.
- **Another day.** One day, one track, one set of tyres and batteries. The fold-to-fold spread is small, but all folds share the day.
- **Wheel-speed and gyro noise.** The likelihood pushes the wheel-speed noise to the bottom of the grid (0.25 mm/s) and, for the weaker yaw models, the gyro noise too: it prefers to put the uncertainty in the model. The scores do not change across those settings.

## Recommendation

1. **Port 1C + tyre to the car** (M6 + bias, single-track tyre model; five fitted physical numbers plus the bias state). Offline it beats 1A on every scored run for speed, heading and position (23/23 runs for heading), and it is physics: it fails gracefully. Porting is a separate job: ask first (brief). Do stage 0 before or alongside.
2. **Even if 1A stays, retune it.** Its wheel-speed noise on the car (0.025 m/s) is far above the real one; tuned, 1A's 60-ms speed error drops from 76 to 37 mm/s with no new model. That is a one-line change in prep.yaml.
3. **The network's yaw output is the next step**, after the physics filter is validated on the car: it passed the rule for heading. Its speed output did not; a yaw-only network is the simpler thing to try.
4. **Not the motor current**: it makes the 60-ms prediction worse.

## What did not work, plainly

- **The pack's first network** (raw-sample starts, recorded commands): 19 % better in simulation, 17 % worse inside the filter at 200 ms (reproduced: `ekf_pack_residual.json`). It learned the next command.
- **The network's speed output at 60 ms**: +0.1 %. It helps at 200 ms (-9.5 %), not at the decision horizon.
- **Motor current as a sensor**: next-sample innovation -2.3 %, but the 60-ms prediction +7.5 %. Its noise went to the bottom of its grid (0.5 A).
- **1C as in the repo**: with the simulator's speed controller it predicts speed 3.0x worse than 1A at 60 ms.
- **Not checked**: stage 0 (bags); the accelerometer as a sensor (bags); anything on the car. The networks were trained from the base filter's estimates; once a network is inside the filter those estimates shift a little (retraining from the network-filter's own states was not tried). The noise settings were tuned once on all development runs (a few numbers per method), not per fold; the network rows used a 3x3x3 grid around the same filter's settings without the network, because the full grid with a network in the loop takes hours.

## Relation to the residual_dynamics study (RoboRacer/residual_dynamics)

That study's headline numbers (network −45 % to −55 % at 0.5 s) come from open-loop rollouts driven by the commands that were really sent. This study shows why that flatters a network in a live filter, and replaces it with the in-filter numbers above. Its ideas that carried over: command history and battery voltage as inputs, multi-step training, run-grouped validation.

## Reproduce (in `code/`, about 2 hours on 6 cores)

```
python -m pytest test_pack.py test_jf.py -q
python fit_ladder.py --data <data>
python fit_yaw.py --data <data>
python compare.py --data <data> ladder
python compare.py --data <data> yaw
python nn2.py --data <data>
python compare.py --data <data> methods
python compare.py --data <data> final        # once
python make_report.py; python make_figs.py; python make_report.py; python make_page.py
```

New files: `yaw_models.py`, `fit_yaw.py`, `jf.py` (joint filter), `compare.py`, `nn2.py`, `test_jf.py`, `make_figs.py`, `make_report.py`, `make_page.py`. Changed: `data.py` (drops 18-50-35). Results: `results/*.json`, `results/nn/*.npz`, `results/figures/`, the website page in `web/`.
