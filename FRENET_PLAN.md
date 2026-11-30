# Frenet (s/d) track cost plan

**Status:** planned 2026-11-29. Not implemented.
**Order:** Part A (new raceline) → Part B (s/d split) → `TRIMODAL_MPPI_PLAN.md`.

## Steps in order

1. **A-T1 baseline runs.** Do these first, with the code as it is now, before changing anything.
2. **A1 generator:** add the `lev_blocked` format writer, set the parameters, generate the line, and check the file.
3. **A2 switch the stack:** MPPI loader, launch file `waypoint_path`s, the opponent's `pure_pursuit.py`, rebuild `mppi_bringup`, then check that all 3 nodes load the file.
4. **A-T2:** new line, still capped at 2.5.
5. **A-T3:** new line with speeds matched (`MAX_SPEED` = raceline `v_max`, `MAX_ACCEL` 3.2). Fix any problems before going on.
6. **B1 + B3:** the d/lag split with fixed weights (w_d = w_lag = 0.25, no ramp), plus its logging, including the cheap-vs-exact error.
7. **B-T1:** must drive the same as A-T3.
8. **Check the cheap-vs-exact error** in the logs (`SIM_TO_REAL_NOTES.md` entry 6). Switch to the exact ±3-segment version only if needed.
9. **B2:** the w_d ramp and its logging (w_d, gap). Test.
10. **Heavier w_lag.** Test.
11. **Tune** w_near, D_near / D_far, and the merge distances (1 → 2 car lengths). Test after each change.
12. **Then `TRIMODAL_MPPI_PLAN.md`, only once you explicitly decide to start it.** Finishing step 11 doesn't start it.

The "Related fixes" at the end (opponent bubble, analysis hints) are separate. If you do one, make it its own step with its own test, not part of another step, so you can tell what changed the results.

---

## Why

- **The track cost uses one weight for two different things.** It's 0.25 × (straight-line distance to reference point t)². That one weight covers both staying on the line (d) and keeping up with the reference point (lag in s). Splitting them lets you:
  - keep a strong pull back to the raceline when there's no opponent
  - make sideways moves cheap near an opponent, so the car can get around it
  - set the push to keep up separately
- **The car follows instead of overtaking.** Run 2026-11-28_22-48-50 trailed the opponent for about 65 s, about 2.1 m back. While trailing, the opponent cost was 81% of the total and nothing rewarded getting past.
- **The current raceline (`lev_blocked.csv`) makes a lag term meaningless:**
  - Its speeds (4.1–7.6 m/s) are all above `MAX_SPEED` 2.5, so the reference speed is a flat 2.5 m/s everywhere.
  - Its point spacing is uneven (0.096–0.134 m), but the reachable reference assumes even spacing. Its points therefore move at 0.77–1.08× their stated speed depending on where you are, which would show up as false lag.

So the raceline comes first.

---

## Part A: new raceline

### A1. Generator (`min_curv_raceline`)

The minimum-time optimizer is a separate, later plan: `MIN_TIME_RACELINE_PLAN.md`. This plan uses `min_curv_raceline`.

Most of the settings below already exist as parameters. The main new piece is a writer for the `lev_blocked.csv` format.

**Settings:**

| Setting | Value | Why |
|---|---|---|
| `mu` | **0.4**, so a_y = 0.4 × 9.81 = **3.92 m/s²** | Conservative. 4.9 worked with a kinematic model in Lab 7. |
| `a_x_max` | 3.2 m/s² | Measured on the car |
| `a_brake_max` | 3.0 m/s² | Measured on the car |
| `v_max` | Same number as MPPI's `MAX_SPEED` in test A3 | Otherwise the cap flattens the speed profile again. The line's actual top speed can be lower if the straights are too short to reach it. |
| `safety_margin` | **0.25 m** (at least about 0.21) | MPPI's wall cost starts 0.36 m from a wall (car radius 0.16 + `WALL_BUBBLE` 0.2). The line's clearance is half the car width (0.155) + `safety_margin`. With less, the wall cost and the track cost fight all along the line. |
| `map_yaml` | `levine_blocked.yaml` | The map the sim drives on |
| `ds_out` | 0.1 m, exactly even | See below |

**File format** (must match `lev_blocked.csv`):
- **9 columns in this order:** `s_m; x_m; y_m; psi_rad; kappa_radpm; vx_mps; ax_mps2; w_tr_right_m; w_tr_left_m`.
- **Exactly 3 header lines** starting with `#`, with the column names last. Raceline Studio skips exactly 3 lines. Put the generator settings on line 1 or 2 so each file records how it was made.
- **`;` as the delimiter.**
- **psi in ROS convention** (0 = +x, counter-clockwise positive), and the **same direction as now** (counter-clockwise).
- **s = 0 at the same spot as `lev_blocked`** (x 0.03, y −0.07). The run analysis times laps at s = 0 crossings.
- **Don't repeat the first point at the end.** Make the spacing exactly even, including the last-to-first segment: spacing = track length / number of points.
- **Real track widths** (distance to the left and right walls, from `track_map.py`'s distance field) instead of 1.0 placeholders. Nothing reads them yet, but a "side with more room" passing choice could.

**Check before driving:**
- max v²·|κ| ≤ 3.92, and the speed-up/braking limits are respected
- spacing is even, including the seam
- the minimum wall clearance is what you set
- plot the line on the map

### A2. Switching the stack to it

- **`mppi_node.py`:** the loader only reads the `;` format if the file is named exactly `lev_blocked.csv`. Change the check to detect the format from the file's content.
- **Detector and predictor:** add `waypoint_path` to their parameters in the launch file. They currently use their default, `lev_blocked.csv`.
- **Opponent driver (`pure_pursuit.py`):** `lev_blocked.csv` is hardcoded. Point it at the new line so the opponent drives the line the predictor assumes.
- **Rebuild `mppi_bringup` after adding the CSV.** The launch files load it from `install/share`.
- **Check that all 3 nodes load the file without errors.**
- **The predictor's out-of-sight speed comes from the `vx` column** (`out_of_sight_profile_speed_blend` 1.0). The sim opponent drives at a constant speed, so its out-of-sight prediction will be wrong in a different way than before. Keep an eye on it.

### A3. Tests (see "Test procedure" below for runs and laps)

| Test | Raceline | `MAX_SPEED` | `MAX_ACCEL` / `MIN_ACCEL` | Opponent speed | Purpose |
|---|---|---|---|---|---|
| A-T1 baseline | `lev_blocked` | 2.5 | 3.0 / −3.0 | 1.85 m/s | Today's controller. Not matched on purpose: `lev_blocked`'s speeds need 19.3 m/s² and hit the first corner at any constant cap above 2.5. |
| A-T2 | new | 2.5 | 3.0 / −3.0 | 1.85 m/s | Changes only the line's shape and spacing |
| A-T3 | new | **= raceline `v_max`** | **3.2** / −3.0 (= raceline) | 60–75% of your average speed | The real setup, speeds matched |

`MAX_ACCEL` / `MIN_ACCEL` are also MPPI's input limits for the sampled controls, not just the reference's. A-T3 changes both.

Fix any problems from A-T3 before Part B. Every Part B test uses the A-T3 setup.

---

## Part B: split the track cost into d and lag

### B1. Cost terms

- **Cheap method**, at each step t of each sample:
  - e = plan position − reference point t, and ψ_t = the reference heading at point t
  - lag = e · (cos ψ_t, sin ψ_t), d = e · (−sin ψ_t, cos ψ_t)
- **Cost:** w_d · d² + w_lag · lag², replacing 0.25 · |e|².
- **No progress term.** It mostly overlaps the lag term, the velocity term and the reachable reference.
- **w_lag:** heavier than w_d to encourage keeping up, but not so heavy that the "squeeze into the wall" crashes come back.
- **Accuracy:** the cheap method treats the raceline near point t as straight. In corners with large lag it adds a false d of about κ·lag²/2. Log the error to decide whether you need the exact version (`SIM_TO_REAL_NOTES.md` entry 6).
- **Timings** (VM, on their own, 1024 × 20; `mppi_step` takes 12–14 ms): cheap about 0.5 ms; exact on all 20 segments 5.5–6 ms; exact on ±3 segments about 3.5 ms.

### B2. d-weight ramp near an opponent

**One weight per callback**, the same for all samples and steps. A per-sample weight would make getting close to the opponent cheaper and reduce the incentive to finish the pass.

**Gaps between the cars, along the raceline.** The code has positions, not bumpers: your rear axle and the opponent's center. Car length is 0.58 m. Your rear bumper is about 0.12 m behind your rear axle and your front bumper about 0.46 m ahead of it. The opponent's bumpers are 0.29 m from its center. Check these against the sim's vehicle parameters.

- **Behind:** gap = (s_opp − s_ego) − 0.75 m, from your front bumper to its rear bumper
- **Ahead:** gap = (s_ego − s_opp) − 0.41 m, from your rear bumper to its front bumper
- **Wrap s_opp − s_ego into [−L/2, L/2]** (L = track length) so the gap is right across the s = 0 seam.

**Ramp (linear):**

| Where | w_d |
|---|---|
| Behind, gap ≥ D_far (3 m) | full (w_far, 0.25 to start) |
| Behind, gap from D_far down to D_near (1 car length, 0.58 m) | linear down to w_near |
| Behind with gap < D_near, alongside, or ahead with gap < 1 car length (0.58 m) | w_near (to tune, e.g. 0.05) |
| Ahead, gap 1 → 2 car lengths (0.58 → 1.16 m) | linear back up to full |
| Ahead, gap ≥ 2 car lengths | full |

- **Why D_near = 1 car length works at today's speeds:** a 0.45 m sideways move (car width 0.31 + margin) takes about π·√(0.45 / (2·a_y)) ≈ 0.75 s at a_y 3.92, whatever your speed. At a closing speed of 0.65 m/s (2.5 vs 1.85), the gap shrinks by about 0.5 m during the move. The pull-out therefore has to start at about a 0.5 m gap, and the weight is already mostly lowered by then because the ramp starts at 3 m.
- **At higher closing speeds (A-T3), D_near must be at least the closing speed × 0.75 s,** for example 1.1 m at 1.5 m/s. Log the gap at which the car starts pulling out.
- **Merging back in front:** start with 1 → 2 car lengths, and shrink it if the logs show no contacts after passes.
- **3 opponent slots:** compute a weight for each opponent and use the lowest. Placeholder slots (1000, 1000) are far away, so they give full weight.
- **Opponent s:** project its predicted position at step 0 onto the raceline in numpy, once per callback. `mppi_utils.py` already has a nearest-point function.
- **JIT:** pass w_d into `mppi_step` as a `jnp.float32` array, including in the startup warm-up call. Don't put it in `MPPIConfig`: `cfg` is a static argument, so every new value would recompile (1–2 s with no `/drive`). Changing the value of a `jnp.float32` argument doesn't recompile (tested: 4 values, 1 compile).

### B3. Logging (`publish_debug`)

Append these at the **end** of `STATS_FIELDS` so old recordings stay readable:
- `cost_lag`, `cost_d` (keep `cost_track` = their sum)
- `w_d` and the gap used for it (`opp_gap_m`)
- the largest cheap-vs-exact difference in d and in lag for the chosen plan. Compute the exact one only for the chosen plan, in the debug code, so `mppi_step` doesn't slow down.

Update `run_analysis.py` to show them: the cost split, w_d over time, the gap when pulling out, and contacts after passes.

### B4. Tests

1. **B-T1 reproduce:** w_d = w_lag = 0.25, no ramp. On straights this equals today's cost exactly, so it should drive the same as A-T3.
2. **Then one change at a time,** each compared with the previous test: the w_d ramp; then a heavier w_lag; then w_near.

---

## Test procedure (all tests)

- **Solo: 3 runs of 90 s** (3 laps at 2.5 m/s, about 5 at faster speeds). In the overnight study, lap times repeated within 0.06 s between runs and varied 0.0–0.15 s between laps of one run. So a lap-time difference above about 0.2 s is real. Also count wall hits.
- **With an opponent: runs of 150 s until there are at least 10 encounters per test** (about 4–5 runs; the overnight study saw 1–7 per run). An encounter means closing to within 3 m behind. Report overtakes per encounter, contacts (count and seconds), and wall hits. Fewer than 10 encounters can't separate, for example, 4/7 from 6/7.
- Use the run recorder (`sim_lev_blocked_debug_launch.py note:="..."`).
- Don't reset the pose from Foxglove mid-run.
- Note the sim speed (real-time factor) from each summary. Close Foxglove tabs and other programs, because a slow sim makes runs harder to compare.

---

## Related fixes (separate from this plan)

- **The opponent bubble is shorter than a car.** The opponent cost starts 0.46 m from your rear axle to the opponent's center, but nose-to-tail contact happens at about 0.75 m. It protects the sides but not the front or back. For example, use an ellipse that is longer along the opponent's heading.
- **One of `run_analysis.py`'s hints is out of date.** It says the reference "runs ahead" when raceline speeds are above `MAX_SPEED`, which isn't true with `REF_MODE: reachable`.
- **The run analysis blames a "controller stalled" when `/drive` stops.** In run 2026-11-28_22-48-50 the sim had paused odometry instead. It should check for odometry gaps before blaming MPPI.

## Deferred tasks (saved 2026-11-30 ~12:45, for a later session)

The user asked to save these for later. Base = the final code (Frenet + exact split). Same rules as session 3:
- every change is a side patch in `side_patches/` unless the user says otherwise
- 6 opponent runs per test, then 6 more for the best 1–2 (alternated with base runs when the effect is small)

Results so far: `FRENET_REPORT.md` "Session 3 update" and `FRENET_PROGRESS.md`. Tools:
- `mppi/data/frenet_work/side_test.sh LABEL N "PATCHES" "NAME=VALUE;..."`: node variants; it restores the install on exit
- `side_test_launch.sh`: launch-file variants
- `interleave.sh N LABEL "PATCHES" "SETS" BASE`: alternates a variant with base runs
- `compare.py BASE TEST...`: includes the hysteresis episodes from `encounters.py`

1. **FM15: `FOLLOW_MARGIN` 1.0 → 1.5** (`side_test.sh FM15 6 "" "FOLLOW_MARGIN=1.5"`).
   - **Goal:** faster passes. The slow passes (11–16 s, about 1 in 8) catch the opponent late in S3, then follow it through C3–S4–C4 at the cap (opponent + 1 m/s) and pass on S1.
   - **Watch:** wall squeezes coming back (the A-T3 failure).
   - **Est.** 20–25 min of runs + 5–15 min of analysis.
2. **6 more runs for the best 1–2 of session 3's new ideas.** Results by 13:10: none of RAMP-FAR5, RAMP-NEAR116, SPEED-2048 beat B-T5 on safety. SIDE-KF improved prediction, but driving was unclear (2 bad runs of 6). So the candidates are **SIDE-KF** (to see whether the 2 bad runs were chance) and **FM15** if it looks good. Use `interleave.sh` with B-T5 as base. **Est.** 20–90 min.
3. *(optional)* **Faster loop alone:** `side_patches/speedup_patch.py` at T 1024 (same plans as the base, `mppi_step` −1.8 ms). Expected effect: small. **Est.** 25–35 min.
4. *(ideas, not planned)*
   - OC-INV (1/dist opponent cost) combined with something against its single wall touches ("squeezed between the opponent and the wall")
   - a cost point or ellipse covering the ego's front corners for the pre-pass corner clips (OC-FRONT's second circle made things worse)
   - re-run TRI-1 vs the final code with the hysteresis metric
   - **(most promising, from session 3)** fix the squeeze in the cost, not the sampler. Every faster-pass variant and T 2048 brought back "plan accepted the wall cost" squeezes beside the opponent. Options:
     - a steeper or wider wall cost while an opponent is alongside
     - a hard penalty for plans whose wall clearance < X while the opponent gap is in [−car, +car]
     - a corridor-width check before committing to a side

**Status 2026-11-30 14:56 (paused):**
- Done: FM15, SPEED-1024, WALL3-NEAR116 (results in `FRENET_PROGRESS.md` "Session 3b").
- Still to do:
  1. more B-T5 control runs alternated with SIDE-KF (5 + 5 left)
  2. WALL3 alone
  3. the report update for session 3b
- Resume steps are at the end of `FRENET_PROGRESS.md`.

