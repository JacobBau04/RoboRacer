# FRENET_PLAN report (overnight 2026-11-29 → 30, plus session 3 on 2026-11-30)

## Latest summary (session 3, 2026-11-30 afternoon)

**The code now = the final Frenet code + the exact Frenet split** (`FRENET_EXACT` True; B-T5). Every other session 3 change is a side patch in `side_patches/`. The install was checked identical to the source at the end, with no sims running.

| Metric (opponent at 2.3 m/s, 150 s runs) | A-T1 baseline (cap 2.5) | B-T4 (overnight final) | **B-T5 = code now (12 runs)** |
|---|---|---|---|
| Solo lap (sim time) | 25.40 s | 18.11 s | **18.12 s** |
| Passed / dropped back (hysteresis count, P10) | 4 / 0 (opp 1.85 m/s) | 16 / 1 | **33 / 1** |
| Pass time median / max | 54.9 / 105 s | 3.4 / 18.2 s | **3.5 / 16.4 s** |
| Wall hits with an opponent (runs) | 0 | 3 (3/6) | **0 (0/12)** |
| Car contacts (runs) | 4 (2/5) | 4 (2/6) | 6 (3/12), 3.2 s total |
| Overtaken by the opponent | 1 | 1 | **0** |
| `mppi_step` in the sim | – | 7 ms | 11–18 ms (exact split; speed patch −17%) |

**The five things to know from session 3:**
1. **The overtake rate understated passing (P10).** Counted with hysteresis, the final code passes the opponent **33 times in 34 catches**. What's left to improve is the rare contact and the slow tail (11–16 s): catching it late in S3 means following through C3–S4–C4 (P9). The overnight "trimodal 86% vs 62%" advantage mostly disappears under this count.
2. **The exact Frenet split went in** (the user's rule: in if not worse). It gave 0 wall hits in 12 runs vs 3 in 6 for B-T4 (p = 0.025 on runs). It costs +3.3 ms, and the fast-projection speed patch takes back 1.8 ms with identical results.
3. **Pass speed trades against wall safety.** Every variant that frees the car sideways near the opponent made passes faster (median 2.7–3.1 s vs 3.5 s, no slow tail) but brought back "squeezed between the opponent and the wall" (9/24 runs vs 0/12, p = 0.016). This covers a 1/dist opponent cost, `D_FAR` 5 and `D_NEAR` 1.16. A larger opponent radius (0.45) was much worse (1 pass in 16 catches); a lower weight (150) and a second front cost point were worse too.
4. **The predictor filter fix (SIDE-KF) improves prediction** (1 s error 0.43 → 0.33 m, p = 0.024). It's a launch parameter and recommended for the car after checking a bag; no driving benefit was visible in 6 runs.
5. **More samples made it worse (SPEED-2048):** wall hits in 5/6 runs vs 0/12 (p = 0.0007), two runs pinned. With the speed patch, T 2048 costs only +2.5 ms in the sim, but a stronger optimizer finds the squeeze plans this cost already prefers. Item 3 makes the same point: **the remaining problem is in the cost (wall vs being alongside an opponent), not in the sampler or the weights tried.** Keep T 1024.

**Contacts** happen mostly 1.5–9 s before a pass: the front corner clips the opponent's rear corner while getting alongside (P5).

**Left for later:** `FRENET_PLAN.md`, "Deferred tasks" (FM15 follow margin 1.5, 6 more runs for the best ideas, the faster-loop test, ideas). Details: "Session 3 update" below and `FRENET_PROGRESS.md`.

---

## Morning summary (overnight, 08:10; the overtake percentages are superseded by P10)

**The code now:** the Frenet plan is done (steps 1–11) plus one fix the plan required at step 5 (the **follow cap**). Your source and the installed workspace contain only the Frenet changes; I checked at the end that they're identical. The side experiments are patches in `side_patches/`.

| Metric | Baseline A-T1 (old line, cap 2.5) | **Final Frenet (B-T4)** | + Trimodal (TRI-1, side patch) |
|---|---|---|---|
| Solo lap (sim time) | 25.40 s | **18.11 s (−29%)** | 18.15 s |
| Overtakes / encounters | 18% (4/22, opponent 1.85 m/s) | **62%** (16/26, opponent 2.3 m/s) | **86%** (19/22) |
| Wall hits with an opponent (6 runs) | 0 (at 2.5 m/s) | 3 single touches | 1 |
| Overtaken by the opponent | 1 | 1 | 1 |
| Contacts | 4 (4.1 s) | 4 (8.9 s) | 1 (0.9 s) |
| `mppi_step` (VM) | 9.7 ms (busy VM) | 7.0 ms | 9.7 ms |

The A-T1 and B-T4 opponent numbers come from different speeds (cap 2.5 with the opponent at 1.85, against cap 8 with the opponent at 2.3), so compare them loosely.

**The five things to know:**
1. **Speed is the big lap-time win** (−30%): the new min-curvature line (a_y 3.92) plus `MAX_SPEED` 8. But it **breaks racing against an opponent unless following is cheap.** Without the follow cap: 82 wall hits in 5 runs, and the opponent passed the ego 14 times.
2. **The follow cap fixes most of that:** the reference speed is capped at the opponent's speed + 1 m/s while it's close ahead. Runs with wall hits went from 5/5 to 3/9, overtaken from 14 to 7. **What's left** are squeezes that start alongside the opponent in or just before a corner.
3. **Runs with an opponent vary a lot, even for identical controllers** (5/5 clean vs 2/4 clean for the same cost). Single 5–6-run tests only detect large effects. I give p-values everywhere; most Part B differences are **not significant**.
4. **Part B (d/lag split, ramp, weights) had small, mostly non-significant effects.**
   - The best setting found is the full d weight 0.5 (B-T4): best opponent numbers and line-following, at the cost of a 0.45 s slower solo lap.
   - A lag weight of 0.5 is 0.28 s faster solo, but its opponent wall time trended worse, so I reverted it.
5. **Trimodal (side patch) gave the best passing of the night:** 86% vs 62% (p = 0.10), 1 wall hit, 1 contact. It costs +2.7 ms per step, and the mode switches a lot. Making the mode stickier (TRI-2) made it worse. **Recommended to add, after more runs and a Jetson timing check.**

**Not done (time; the session was cut off from 00:35 to 05:00):**
- the exact Frenet split (the cheap one has 0.16 m mean error at speed; P7)
- tuning `W_D_NEAR`, `D_NEAR` / `D_FAR` and the merge distances
- side experiments: the predictor filter settings, a longer opponent cost, and the MPPI speed-up

**Where the details are:** `FRENET_PROGRESS.md` (step log with a write-up per test), `mppi/data/frenet_trials.csv` (one row per run), `mppi/data/<run>/` (`summary.txt`, `run.png`, `hits/`), `mppi/tools/frenet_summary.py <TEST>`.

---

**Status:** final (2026-11-30 about 08:10). Full details: `FRENET_PROGRESS.md` (step log, per-test write-ups), `mppi/data/frenet_trials.csv` (one row per run), `mppi/data/<run>/` (`summary.txt`, `run.png`, hit pictures). Summary per test: `~/sim_ws/.venv/bin/python mppi/tools/frenet_summary.py <TEST>`.

**Test procedure:**
- Solo: 3 runs of 90 s.
- With an opponent: runs of 150 s until there are at least 10 encounters.
- Lap times are in **sim time** (corrected for the sim's realtime factor).
- **Overtake rate** = overtakes / encounters (an encounter = closing to within 3 m behind), with 95% Wilson intervals.

---

## Session 3 update (2026-11-30, daytime)

**Base for every test:** the final Frenet code. Everything except the exact split is a side patch in `side_patches/`. Comparisons use `mppi/data/frenet_work/compare.py BASE TEST...`.

### 1. Measurement correction: the overtake rate understated passing (important)

- **Why "overtakes / encounters" (62–65%) is misleading:** the analysis counts a new encounter every time the gap re-enters 3 m behind, so hovering near 3 m behind counts several times. It also counts approaches that the 150 s run end cut off.
- **New metric** (`frenet_work/encounters.py`, with hysteresis): an episode starts at 3 m behind and ends as one of:
  - **passed:** more than 0.3 m ahead
  - **dropped back:** more than 6 m behind
  - **unfinished:** the run ended first

  Pass time is measured from the first time within 3 m to passed.
- **At most about 3 passes per 150 s run** are possible (ego lap 18 s, opponent lap 27 s).

| Test | Passed | Dropped back | Pass time median / p90 / max | Old "rate" |
|---|---|---|---|---|
| A-T1 (cap 2.5, opp 1.85) | 4 | 0 | 54.9 / 96.6 / 105 s | 18% |
| A-T3 (v 8, no cap) | 7 | **18** | 4.0 / 6.3 / 9.2 s | 26% |
| A-T3b (follow cap) | 15 | 0 | 6.9 / 9.7 / 21.0 s | 79% |
| B-T1 / B-T2 / B-T3 | 7 / 14 / 13 | 9 / 7 / 9 | 4.3 / 6.7 / 8.3 s (median) | 35 / 45 / 54% |
| B-T4 (d 0.5) | 16 | 1 | 3.4 / 4.2 / 18.2 s | 62% |
| **B-T5 = final code (12 runs)** | **33** | **1** | **3.5 / 10.3 / 16.4 s** | 69% |
| TRI-1 (trimodal) | 19 | 0 | 3.5 / 5.2 / 12.5 s | 86% |

**What this means:**
- **The final code passes essentially every time it catches the opponent (33 of 34).** What's left to improve: (a) rare contacts and wall touches, (b) pass time, especially the slow tail of 10–16 s.
- **Trimodal's earlier "86% vs 62%" advantage mostly disappears:** both pass every time, with the same median pass time.
- **Certainty: high.** It's a direct recount of the same recordings.

### 2. Exact Frenet split: kept in the code (B-T5)

- Same solo lap (18.12 s).
- Opponent (12 runs): 33 passed / 1 dropped back, **0 wall hits**, 6 car contacts in 3/12 runs (3.2 s), overtaken 0.
- Cost: `mppi_step` +3.3 ms (offline 7.5 → 10.8 ms); the speed-up patch below takes back 1.8 ms.

### 3. Opponent avoidance cost (6 runs each vs B-T5; OC-INV 12)

| Test | Change | Passed / dropped | Pass time median | Car contacts (runs) | Wall hits (runs) | Verdict |
|---|---|---|---|---|---|---|
| B-T5 (base, 12 runs) | quadratic, weight 450, bubble 0.3 (R 0.46 m) | 33 / 1 | 3.5 s | 6 (3/12) | 0 | – |
| OC-W150 | weight 450 → 150 | 17 / 1 | 3.4 s | 6 (3/6), 10.2 s | 0 | **worse**: more contacts, closer (closest center 0.43 vs 0.52 m) |
| OC-R045 | bubble 0.3 → 0.45 (R 0.61 m) | **1 / 15** | – | 7 (5/6) | 16 (6/6) | **much worse**: the gap beside the opponent looks blocked, so it squeezes into walls and gets passed (9×) |
| **OC-INV (12 runs)** | 1/dist − 1/R inside R, weight 10 | 32 / 4 (all 4 in run 1) | **2.7 s (p = 0.01)** | 5 (2/12); 1 outside run 1 | 33 (5/12); **4 single touches** outside run 1 | **mixed**: faster passes, fewer car contacts, but single wall touches (4/11 runs vs 0/12, p = 0.04) |
| OC-FRONT | + a second ego point 0.35 m ahead | 6 / 7 | 3.4 s | 9 (6/6) | 13 (6/6) | worse |

- **OC-INV run 1 crashed at its first encounter and was stuck for 25 s.** It ran while the VM was slow (realtime factor 0.58, `mppi_step` 17 ms vs 12). I ran nothing at that time, so it was other VM load. **Medium certainty** that the load caused it.
- **Where contacts happen:** mostly **1.5–9 s before the pass**, on S3 at 2–4 m/s, with the ego 0.3–0.4 m off the line. It clips the opponent's rear corner while getting alongside. The cost point is the rear axle, so a nose-to-corner overlap costs nothing.
- **Recommendation:** OC-INV is the one to use if pass time matters. Pair it with a check of the wall touches (all "squeezed between the opponent and the wall") before the car. The radius should not grow.

### 4. d-weight ramp tuning (6 runs each vs B-T5)

| Test | Change | Passed / dropped | Pass time median / max | Car contacts (runs) | Wall hits (runs) | Verdict |
|---|---|---|---|---|---|---|
| B-T5 (base, 12 runs) | `D_FAR` 3, `D_NEAR` 0.58 | 33 / 1 | 3.5 / 16.4 s | 6 (3/12) | **0 (0/12)** | – |
| RAMP-FAR5 | `D_FAR` 3 → 5 (move aside earlier) | 18 / 3 | 3.1 / 9.4 s (p = 0.13) | 3 (3/6), 7.4 s | 3 (2/6) | mixed: not kept |
| RAMP-NEAR116 | `D_NEAR` 0.58 → 1.16 (lowest weight from 2 car lengths) | 16 / 3 | **2.7 / 5.0 s (p = 0.02)** | **0** | 3 (2/6; one pinned 86 s) | mixed: not kept |

- **Merge distances: not tested.** The contacts happen before the pass, not at the merge.
- **The finding across the three "faster pass" variants** (OC-INV, RAMP-FAR5, RAMP-NEAR116):
  - Each one makes passes faster (median 2.7–3.1 s vs 3.5 s), and none has the slow 11–16 s tail.
  - Each one brings back wall touches "squeezed between the opponent and the wall": **9/24 runs vs 0/12 for B-T5 (Fisher p = 0.016)**.
  - **Moderate certainty: with this cost structure, pass speed trades against wall safety.** B-T5 is the safe end of that trade.

### 5. Predictor filter settings (SIDE-KF; patch `side_patches/predictor_kf_patch.py`, launch parameters only)

- **Change:** predictor `kf_measurement_var_v` 0.6 → 1e6 and `position_snap_alpha` 1 → 0. The speed is estimated from positions only, without the biased per-pair ds/dt speed, and without snapping.

| | B-T5 (12 runs) | SIDE-KF (6 runs) |
|---|---|---|
| Prediction error at 1 s, median per run | 0.43 m (0.395–0.54) | **0.33 m (0.28–0.68), MW p = 0.024** |
| Passed / dropped back | 33 / 1 | 15 / 4 (all in runs 1–2) |
| Pass time median / max | 3.5 / 16.4 s | 3.1 / 5.1 s (p = 0.08) |
| Wall hits (runs) | 0 (0/12) | 21 (2/6; 20 in run 1), p = 0.098 |
| Car contacts (runs) | 6 (3/12) | 5 (2/6) |

- **Verdict:** **the prediction is clearly better** (fairly certain; it matches the 2026-11-28 offline replay, 0.76 → 0.27 m). 6 runs can't show a driving benefit, and the 2 bad runs aren't significant.
- **Recommendation:** worth using on the car (it's a launch parameter). Check `pred_err` on recorded car bags first.

### 6. MPPI speed-up (SPEED-2048; patch `side_patches/speedup_patch.py`)

| | B-T5 (T 1024, 12 runs) | SPEED-2048 (patch + T 2048, 6 runs) |
|---|---|---|
| `mppi_step` / control period in the sim (median) | 13.4 / 25.5 ms | 15.9 / 26.9 ms |
| Effective sample size | 157 | 385 |
| Passed / dropped back | 33 / 1 | 13 / **5 (p = 0.02)** |
| Pass time median / max | 3.5 / 16.4 s | 2.8 / 8.2 s |
| Wall hits (runs) | 0 (0/12) | **5 (5/6), p = 0.0007**; 2 runs pinned (84 s, 24 s) |
| Car contacts (runs) / overtaken | 6 (3/12) / 0 | 1 (1/6) / 2 |

- **Verdict: more samples are worse here** (high certainty on the wall-hit difference).
- **Interpretation (moderate certainty):** better sampling finds the cheapest plan more reliably, and near an opponent that plan is often the squeeze (the hit diagnosis is "the plan accepted the wall cost"). The T 1024 sampling noise acts as conservatism.
- **Keep T 1024.** The speed patch at T 1024 gives the same plans with a 17% faster `mppi_step`, which is useful on the Jetson.
- **Not tested:** a faster loop alone (deferred).

- **Speed-up patch** (`side_patches/speedup_patch.py`, offline):
  - **Fast exact split:** project onto the 2 segments next to the nearest reference vertex instead of all 20. Identical results on 2136 sampled and realistic plans.
  - **Skip the progress term** when its weight is 0.
  - **`mppi_step`:** 10.4 → **8.6 ms (−17%)**; T 2048: 15.7 → 12.7 ms.

---

## Important ideas

1. **Raising the speed is the biggest lap-time gain:** 25.3 → 17.7 s (−30%), with 0 wall hits solo. But it **breaks racing against an opponent** unless following is made cheap. At 8 m/s, MPPI preferred squeezing into the wall over slowing behind a 2.3 m/s car (82 wall hits in 5 runs).
2. **The "follow cap" fixes that:** while an opponent is close ahead, the reference speed is capped at its speed + 1 m/s.
   - wall hits 82 → 0
   - overtakes 26% → 79%
   - overtaken by the opponent 14 → 0
   - contacts 9.5 s → 1.1 s

   It's the same idea as the reachable reference: **don't make the cost demand something the car can't safely do.**
3. **MPPI keeps about 0.55–0.8 m from walls whatever the line says.** Its noisy samples pay the wall cost near both walls, so a line closer than about 0.55 m to a wall isn't followed. The raceline's safety margin has to match what MPPI actually does (0.40, not 0.25).
4. **The d/lag split (Part B) is a pure rotation** of the old error vector. With equal weights it gives exactly the same cost (tested: difference 2e-6), so every Part B change can be measured against A-T3b alone.
5. **Results vary a lot between runs with an opponent, even for identical controllers.** A-T3b had 5/5 clean runs; B-T1, with the same cost, had 2 of 4 runs pinned. Whether a run fails depends on where the first catch-up happens: getting alongside in or just before a corner leads to a squeeze into the wall. **Single 5-run tests can't tell differences of about ±20% in overtake rate apart.** I pooled identical configurations and report Fisher / Mann-Whitney p-values.
7. **A heavier full d weight (0.5) gave the best opponent results** (62% overtakes, overtaken once, 3 single wall touches in 6 runs) and the best line-following (0.143 m), but a 0.45 s slower solo lap. None of the opponent gains is significant on its own, but all point the same way, so I kept it.
6. **The d/lag split and the d-weight ramp had no measurable effect** on overtakes (56% → 45%, p = 0.47) or wall time (20.1 → 18.4 s per run, p = 0.28). The remaining failure (alongside in a narrow corner) is geometric, not a weighting problem.

---

## Results per test

Opponent tests: A-T1 / A-T2 at 1.85 m/s (cap 2.5); A-T3 onward at 2.3 m/s (66% of the solo average speed, cap 8).

| Test | Change | Solo sim lap | Wall hits (solo / opp) | Overtakes | Overtaken | Contacts | Lateral error |
|---|---|---|---|---|---|---|---|
| A-T1 | baseline: `lev_blocked`, cap 2.5 | 25.40 s (sd 0.17) | 0 / 0 | 4/22 = 18% (7–39%) | 1 | 4 (4.1 s) | 0.134 m |
| A-T2a | new min-curv line, margin 0.25 (2 opponent runs only) | 25.37 s | 0 / 0 | 3/3 | 0 | 0 | **0.302 m** |
| A-T2 | new line, **margin 0.40** | 25.26 s (sd 0.13) | 0 / 0 | 6/13 = 46% (23–71%) | 0 | 3 (2.2 s) | 0.170 m |
| A-T3 | + `MAX_SPEED` 8, `MAX_ACCEL` 3.2 | **17.68 s** (sd 0.05) | 0 / **82** | 7/27 = 26% (13–45%) | **14** | 15 (9.5 s) | 0.156 m |
| A-T3b | + **follow cap** | 17.68 s | 0 / **0** | **15/19 = 79% (57–91%)** | **0** | 3 (1.1 s) | 0.155 m |
| B-T1 | + d/lag split (0.25 / 0.25), the same cost as A-T3b | 17.65 s (sd 0.02) | 0 / 48 (2 runs pinned) | 7/20 = 35% | 7 | 8 (9.8 s) | 0.157 m |
| **A-T3b + B-T1 pooled** | follow-cap baseline (identical cost, 9 runs) | 17.66 s | 0 / 48 (3/9 runs) | **22/39 = 56% (41–71%)** | 7 | 11 (10.9 s) | 0.156 m |
| B-T2 | + d-weight ramp (6 runs) | 17.66 s (sd 0.01) | 0 / 11 (4/6 runs, 18.4 s/run) | 14/31 = 45% (29–62%) | 5 | 5 (1.7 s) | 0.156 m |
| B-T3 | + `TRACK_LAG_PENALTY` 0.5 (6 runs; **reverted**) | **17.38 s** (sd 0.02) | 0 / 31 (5/6 runs, 31.3 s/run) | 13/24 = 54% (35–72%) | 6 | 4 (1.0 s) | 0.164 m |
| B-T4 | lag back to 0.25, full `TRACK_D_PENALTY` 0.5 (6 runs) | 18.11 s (sd 0.01) | 0 / 3 (single touches, 3/6 runs, 5.0 s/run) | 16/26 = 62% (43–78%) | 1 | 4 (8.9 s) | 0.143 m |
| **B-T5 (final, session 3)** | + **exact Frenet split** (`FRENET_EXACT`), 6 runs | 18.12 s (sd 0.13) | 0 / **0** | **17/26 = 65% (46–81%)** | **0** | **1 (0.2 s)** | 0.155 m |

---

## Problems and solutions

Effectiveness score: 0 = no effect, 5 = problem fully solved. The justification gives the evidence and how certain it is.

### P1. The car didn't follow the new raceline (lateral error 0.30 m)

| Solution | Before → after | Score | Justification |
|---|---|---|---|
| Full d weight 0.25 → 0.5 (B-T4) | 0.156 → 0.143 m; offset on straights +0.22 → +0.18 m | 1/5 | 3 solo runs each, consistent but small. Costs 0.45 s per lap solo. |
| Regenerate the line with `safety_margin` 0.25 → 0.40 (line about 0.55 m from walls) | lateral error 0.302 → 0.170 m; offset on straights +0.39 → +0.22 m | 3/5 | 3 solo runs each, consistent. The car still sits at a median 0.80 m from walls on every line (it settles near the corridor's middle), so a residual 0.22 m offset remains on straights. Medium confidence in the cause (the sample cloud's wall cost). Untested idea: a heavier full d weight (Part B). |

### P2. Lap time limited by the 2.5 m/s cap

| Solution | Before → after | Score | Justification |
|---|---|---|---|
| `MAX_SPEED` 8 + `MAX_ACCEL` 3.2, matched to the new line's speed profile (a_y 3.92) | 25.26 → **17.68 s (−30%)**, 0 wall hits solo | 4/5 | High confidence (12 laps, sd 0.05 s). The line's prediction is 13.6 s: the car tops out at 4.94 m/s of the allowed 8, because the wall cost on wide high-speed samples holds the speed down (66% of the chosen plan's cost is wall cost). Unsolved. |

### P3. Wall hits and being overtaken when racing an opponent at speed

| Solution | Before → after | Score | Justification |
|---|---|---|---|
| **Follow cap** (reference speed ≤ opponent speed + 1 m/s while it is within stopping distance + 1 m ahead) | wall hits 82 → **0**; overtaken 14 → **0**; overtakes 26% → **79%** (Fisher p = 7.7e-4); contacts 9.5 → 1.1 s | 5/5 | 5 opponent runs each. The hit pictures show the mechanism (plans squeezing past into the inner wall at the corner). Caveat: A-T3's encounter count was inflated by re-encounters after it was passed while pinned. |

### P4. Few overtakes at the baseline (18%)

| Solution | Before → after | Score | Justification |
|---|---|---|---|
| New min-curvature line (A-T2) | 18% → 46% (cap 2.5) | 2/5 | **Suggestive only:** p = 0.12, and the opponent also switched to the new line, so two things changed. |
| Follow cap at speed (A-T3b) | 26% → 79% (cap 8) | 4/5 | See P3. |
| Full d weight 0.5 with the ramp (B-T4) | 45% → 62%; overtaken 5 → 1; wall hits 11 → 3 | 2/5 | p = 0.29 (overtakes) and p = 0.56 (wall time): all in the right direction, none significant. |
| d-weight ramp (B-T2, w_d 0.25 → 0.05 near the opponent) | 56% → 45% | 0/5 | p = 0.47 (31 vs 39 encounters): no measurable change. Kept because it's the plan's design and doesn't hurt. |
| **Session 3 recount with hysteresis (P10)** | A-T1 actually passed 4/4 but slowly (median 55 s); the final code passes 33/34 | – | The "18%" was mostly slow passing at the 2.5 m/s cap, plus the encounter-counting artifact. **Problem solved by the speed increase + follow cap**, not by the Part B weights. |

### P8. Lap time with the Part B weights

| Solution | Before → after | Score | Justification |
|---|---|---|---|
| `TRACK_LAG_PENALTY` 0.25 → 0.5 | solo 17.66 → **17.38 s (−1.6%)** | 2/5 | High confidence for solo (sd 0.02 s, 12 laps each). But opponent wall time went 18.4 → 31.3 s/run (p = 0.52, not significant), so I **reverted it** to stay conservative. An option if wall touches get fixed another way. |

### P6. Squeezed into the wall alongside an opponent in a corner (still open)

| Solution | Before → after | Score | Justification |
|---|---|---|---|
| Follow cap | runs with wall hits 5/5 → 3/9 | 3/5 | It only acts while the opponent is ahead. Once alongside in C1 / C2, the plans can run into the wall (`2026-11-30_05-38-44/hits/hit_1.png`). |
| d-weight ramp | wall-hit seconds per run 20.1 → 18.4 | 0/5 | p = 0.28 |
| Exact Frenet split (B-T5, session 3) | wall hits with an opponent 3 → **0 in 12 runs** | 4/5 | B-T4 3/6 runs vs B-T5 0/12 (p = 0.03 on runs). Medium-high certainty. |
| Faster-pass variants (OC-INV, RAMP-FAR5, RAMP-NEAR116; side tests) | wall-hit runs 0/12 → 9/24 (p = 0.016) | −2/5 | **They make it worse.** Lower lateral restraint near the opponent gives faster passes (2.7–3.1 vs 3.5 s) but brings the squeeze back. |
| (candidates) trimodal "behind" mode, speed cap alongside in corners | – | – | not retested in session 3 |

### P7. The cheap Frenet split is inaccurate at speed (step 8)

| Solution | Before → after | Score | Justification |
|---|---|---|---|
| **Exact split (session 3, B-T5, kept)** | vs B-T4: wall hits 3 → 0 (wall time p = 0.07), contacts 8.9 → 0.2 s, overtaken 1 → 0, overtakes 62 → 65% (p = 1.0); solo the same | 3/5 | Offline it recovers the true d and lag (the cheap split halved d and inflated lag on a 1.6 m arc). Cost: `mppi_step` 7 → 12–18 ms in the sim (+3.3 ms offline); check the Jetson. |
| Fast exact split (side patch `speedup_patch.py`): nearest reference vertex + its 2 segments | identical d/lag on 2136 sampled and realistic plans; `mppi_step` −1.8 ms (with the progress skip −1.8 → 8.6 ms total, −17%) | 4/5 (cost) | Offline, high certainty. Differs only on unrealistic geometry (10 m segment then a U-turn). |
| (night: kept cheap, time-limited) | mean false d 0.16 m, p95 0.5 m (threshold 0.1) | – | The reference runs ahead of the car at speed (the car tops out at 4.9 m/s), so the lag within the horizon is large and in corners part of it shows up as d. It only matters when w_d ≠ w_lag. **Recommended:** measure each plan point from its nearest reference point (21-way argmin + 2 dot products, about 0.01 m error). Not implemented. |

### P5. Nose-to-tail contacts

| Solution | Before → after | Score | Justification |
|---|---|---|---|
| (none yet) | 3 contacts / 1.1 s in A-T3b | – | The opponent bubble (0.46 m, rear axle to the opponent's center) is shorter than nose-to-tail contact (0.75 m). |
| **Diagnosis (session 3)** | – | – | Most contacts happen **1.5–9 s before the pass**, on S3, with the ego 0.3–0.4 m off the line: its front corner clips the opponent's rear corner while getting alongside. |
| Second cost point 0.35 m ahead (OC-FRONT) | contact runs 3/12 → 6/6; passes 33/34 → 6/13 | −3/5 | Worse on every metric. It also penalizes the side-by-side phase, so the ego hesitates alongside. |
| 1/dist opponent cost (OC-INV) | contacts 6 (3/12 runs) → 1 (1/11 runs, without the slow-VM run) | 2/5 | Not significant; costs wall touches (P6). |
| `D_NEAR` 1.16 (RAMP-NEAR116) | contact runs 3/12 → 0/6 | 1/5 | p = 0.52; costs wall touches (P6). |
| Lower opponent weight 150 (OC-W150) | contact runs 3/12 → 3/6, closest center 0.52 → 0.43 m | −1/5 | Worse. |

### P9. Slow passes (11–16 s, about 1 in 8 catches; session 3)

| Solution | Before → after | Score | Justification |
|---|---|---|---|
| **Diagnosis** | – | – | All slow passes catch the opponent late in S3, follow it through C3–S4–C4 at the follow cap (opponent + 1 m/s, gap about 1.3–2.3 m) and pass on S1. That's safe, intended behavior; S4 is too short to close at +1 m/s. |
| OC-INV / RAMP-NEAR116 / RAMP-FAR5 | max pass time 16.4 → 5.0–9.4 s | 3/5 (speed) | No slow tail in those tests, but wall touches came back (P6). |
| `FOLLOW_MARGIN` 1.0 → 1.5 (FM15) | – | – | **Deferred** (`FRENET_PLAN.md` "Deferred tasks"). |

### P10. The overtake-rate metric misleads (session 3)

| Solution | Before → after | Score | Justification |
|---|---|---|---|
| Episodes with hysteresis (`frenet_work/encounters.py`, used by `compare.py`): from 3 m behind to passed, dropped back (> 6 m) or unfinished | the final code: "65–69%" → **33/34 passed** | 5/5 | The old count added a new encounter at every re-entry into 3 m and counted approaches cut off by the run end. A direct recount of the same data, so high certainty. **Use this metric from now on**, plus the pass time and its tail. |

---

## What's in the code now (Frenet plan only; installed after the side test is restored)

**`mppi/scripts/mppi_node.py` (`MPPIConfig`):**
- `MAX_SPEED` 8.0, `MAX_ACCEL` 3.2
- **follow cap:** `FOLLOW_CAP` True, `FOLLOW_MARGIN` 1.0, `FOLLOW_DECEL` 2.0, `FOLLOW_BUFFER_M` 1.0
- **d/lag split:** `TRACK_D_PENALTY` **0.5** (full d weight), `TRACK_LAG_PENALTY` 0.25; w_d passed to `mppi_step` as float32
- **d-weight ramp:** `D_RAMP` True, `W_D_NEAR` 0.05, `D_FAR` 3.0, `D_NEAR` 0.58, `MERGE_START` 0.58, `MERGE_END` 1.16
- car geometry: `EGO_REAR_M` 0.12, `EGO_FRONT_M` 0.46, `OPP_HALF_M` 0.29
- the loader detects the raceline format from the file's content
- **exact Frenet split** `FRENET_EXACT` True (session 3, B-T5)
- `/mppi/stats` adds `follow_cap_mps`, `cost_d`, `cost_lag`, `w_d`, `opp_gap_m`, `frenet_d_err_max`, `frenet_lag_err_max`
- a copy of the final file: `mppi/data/frenet_work/mppi_node_FRENET_FINAL.py`

**Other files:**
- **`mppi/launch/sim_lev_blocked_launch.py`:** `raceline` argument (default `frenet/lev_blocked_mincurv.csv`), passed to MPPI, the detector and the predictor.
- **`mppi/scripts/pure_pursuit.py`:** the opponent drives the new line.
- **`mppi_bringup/waypoints/frenet/`:** `lev_blocked_mincurv.csv` (margin 0.40) and `lev_blocked_mincurv_m025.csv` (the A-T2a line).
- **`min_curv_raceline`** (separate repo): `write_lev_blocked_csv`, the `lev_blocked_csv` / `write_mpc_csv` parameters, `config/params_mppi_lev_blocked.yaml`.
- **Tools:** `mppi/tools/frenet_trial.py`, `opp_driver.py`, `frenet_summary.py`; recorder and analysis additions (sim-time laps, encounters, sim-pause diagnosis, Frenet fields).
- **Notes:** `SIM_TO_REAL_NOTES.md` entries 6–9.

**Done in session 3:**
- the exact split (in the code)
- the tuning of `D_FAR` / `D_NEAR` (no change kept)
- side tests of the opponent cost, the predictor filter and the speed-up

**Left for later:** `FRENET_PLAN.md`, "Deferred tasks".

## Real-car notes (to be added to `SIM_TO_REAL_NOTES.md`)

- **The follow cap needs a usable opponent speed** from the prediction (mean step length over the first 0.5 s). On the car the predictor is noisier, so check `follow_cap_mps` in `/mppi/stats`.
- **The a_y 3.92 and v_max 8 line is untested on the car.** Start with a lower `MAX_SPEED` (and regenerate the line with the same `v_max`).

---

## Side experiment: TRIMODAL MPPI (not in the code; patch ready)

**How to add it:**
- `cd ~/sim_ws/src/RoboRacer && git apply side_patches/trimodal.diff`, then rebuild `mppi`.
- Or: `python3 side_patches/trimodal_patch.py mppi/scripts/mppi_node.py`.
- Everything is gated by `MPPIConfig.TRIMODAL`; with `False` it behaves exactly as without the patch.
- Extra `/mppi/stats` fields: `tri_on`, `tri_mode`, `tri_score_*`, `tri_n_*`. Per-run summary: `side_patches/tri_summary.py <run_dir>`.

**What it does (`TRIMODAL_MPPI_PLAN.md`):**
- Near an opponent ahead (bumper gap −0.58 … +3 m), each sample is labelled **behind / left / right**.
- Each mode is scored by the mean total cost of its cheapest 10% (modes with fewer than 20 samples don't count).
- Last callback's mode is kept unless another is more than 10% cheaper.
- Only the chosen mode's samples are averaged, with the normalization done within that mode.

| Version | Overtakes | Overtaken | Wall hits (opp) | Contacts | Solo lap | `mppi_step` | Mode switches per encounter |
|---|---|---|---|---|---|---|---|
| B-T4 (final Frenet, no trimodal), 6 runs | 16/26 = 62% (43–78%) | 1 | 3 (3/6 runs) | 4 (8.9 s) | 18.11 s | 7.0 ms | – |
| **TRI-1** (defaults), 6 runs | **19/22 = 86% (67–95%)** | 1 | **1 (1/6 runs)** | **1 (0.9 s)** | 18.15 s | 9.7 ms | 5–16 |
| TRI-2 (`TRI_MARGIN` 0.3, stronger hysteresis), 6 runs | 15/23 = 65% (45–81%) | 4 | 13 (1/6 runs) | 2 (0.5 s) | (= TRI-1) | 9.9 ms | 0.2–4.8 |

**Assessment:**
- **Best opponent results of the night on every metric.** The overtake gain over B-T4 has p = 0.10 (suggestive, not proven, at n = 6 runs each). Wall and contact numbers are small counts.
- **Costs:**
  - +2.7 ms per step (+38%). On the Jetson this matters more.
  - **Frequent mode switching** (5–16 per encounter): the 10% hysteresis is too weak. It didn't cause hits in the sim, but on the car, switching sides mid-pass is a swerving risk.
- **TRI-2 (stronger hysteresis) cut the switching but did worse:** 65% overtakes (vs TRI-1 p = 0.17), overtaken 4. All 13 wall hits came in the one run that locked into "right" (the outside of this counter-clockwise track) for 71% of its active time. Sticky hysteresis can lock in a bad side; TRI-1's fast re-choosing may be part of why it worked.
- **Certainty:** moderate that trimodal (TRI-1) helps passing (86% vs 62%, p = 0.10; vs the pooled Frenet runs even more). Low on its safety effect (few events).
- **Recommendation:** worth adding (TRI-1 settings), with these checks:
  1. more runs to confirm
  2. a per-side cost bias toward the inside of corners, or a "no outside passes in corners" rule, instead of stronger hysteresis
  3. the +2.7 ms timing on the Jetson before it goes on the car

---

## Side experiment: predictor out-of-sight speed (SIDE-OOS; not in the code; patch ready)

- **Change:** the opponent predictor's `out_of_sight_profile_speed_blend` 1.0 → 0.0. When the opponent is out of sight it keeps its last estimated speed instead of the raceline's speed, which is up to 8 m/s on the new line.
- **Patch:** `side_patches/predictor_oos_patch.py <mppi/launch/sim_lev_blocked_launch.py>`, a launch parameter only.

| Version (6 runs each, opponent 2.3 m/s) | Overtakes | Overtaken | Wall hits | Contacts | Prediction error at 1 s |
|---|---|---|---|---|---|
| B-T4 (final Frenet) | 16/26 = 62% | 1 | 3 (3/6 runs) | 4 (8.9 s) | 0.39–0.55 m |
| SIDE-OOS | 16/25 = 64% (45–80%) | 2 | 2 (1/6 runs) | 1 (0.3 s) | 0.31–0.49 m |

- **Assessment: no measurable effect** (overtakes p = 1.0; wall hits and contacts are small counts).
- **Recommendation:** optional. It's sound in principle, and safer on the car when the opponent goes around a corner and out of view. Low risk.

## Not tested yet

Saved in `FRENET_PLAN.md`, "Deferred tasks":
- FM15 (`FOLLOW_MARGIN` 1.5)
- 6 more runs for the best session 3 ideas
- the faster loop alone (speed-up at T 1024)
- ideas: OC-INV plus a fix for its wall touches; front-corner cost coverage; re-running TRI-1 with the hysteresis metric

(The predictor filter, the longer opponent cost (OC-FRONT) and the speed-up were tested in session 3; see "Session 3 update".)

