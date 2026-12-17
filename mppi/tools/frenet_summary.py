#!/usr/bin/env python3
"""Summary of mppi/data/frenet_trials.csv per test label (FRENET_PLAN.md), with uncertainty.

    ~/sim_ws/.venv/bin/python frenet_summary.py [TEST ...]

Solo: sim-time lap mean, run-to-run spread, wall hits, lateral error.
Opponent: encounters, overtakes, overtake rate with a 95% Wilson interval, contacts, wall hits,
time close behind, sim lap time.
"""
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / 'data' / 'frenet_trials.csv'


def f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def wilson(k, n, z=1.96):
    if n == 0:
        return math.nan, math.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def mean_sd(xs):
    xs = [x for x in xs if not math.isnan(x)]
    if not xs:
        return math.nan, math.nan
    m = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) if len(xs) > 1 else math.nan
    return m, sd


def main():
    rows = list(csv.DictReader(open(RESULTS)))
    want = sys.argv[1:]
    by = defaultdict(list)
    for r in rows:
        if not want or r['test'] in want:
            by[r['test']].append(r)
    for test, rs in by.items():
        solo = [r for r in rs if r['agents'] == '1']
        opp = [r for r in rs if r['agents'] != '1']
        print(f'== {test}')
        if solo:
            m, sd = mean_sd([f(r['lap_sim_mean']) for r in solo])
            laps = sum(int(f(r['laps'])) for r in solo)
            print(f'  solo  {len(solo)} runs, {laps} laps: sim lap {m:.2f} s (run-to-run sd {sd:.2f}), '
                  f'wall hits {sum(int(f(r["wall_hits"])) for r in solo)}, '
                  f'lateral error {mean_sd([f(r["e_mean"]) for r in solo])[0]:.3f} m, '
                  f'avg speed {mean_sd([f(r["avg_speed"]) for r in solo])[0]:.2f} m/s, '
                  f'mppi {mean_sd([f(r["mppi_ms"]) for r in solo])[0]:.1f} ms, '
                  f'rtf {mean_sd([f(r["rtf"]) for r in solo])[0]:.2f}')
        if opp:
            enc = sum(int(f(r['encounters'])) for r in opp if not math.isnan(f(r['encounters'])))
            ovt = sum(int(f(r['overtakes'])) for r in opp if not math.isnan(f(r['overtakes'])))
            lo, hi = wilson(ovt, enc)
            con = sum(int(f(r['opp_contacts'])) for r in opp)
            con_s = sum(f(r['contact_s']) for r in opp if not math.isnan(f(r['contact_s'])))
            runs_with = sum(1 for r in opp if f(r['overtakes']) > 0)
            print(f'  opp   {len(opp)} runs ({opp[0]["opp_speed"]} m/s): encounters {enc}, overtakes {ovt} '
                  f'= {100 * ovt / enc if enc else math.nan:.0f}% (95% CI {100 * lo:.0f}-{100 * hi:.0f}%), '
                  f'runs with an overtake {runs_with}/{len(opp)}, overtaken {sum(int(f(r["overtaken"])) for r in opp)}')
            print(f'        contacts {con} ({con_s:.1f} s), wall hits {sum(int(f(r["wall_hits"])) for r in opp)}, '
                  f'close behind {mean_sd([f(r["close_behind_s"]) for r in opp])[0]:.1f} s/run, '
                  f'sim lap {mean_sd([f(r["lap_sim_mean"]) for r in opp])[0]:.2f} s, '
                  f'rtf {mean_sd([f(r["rtf"]) for r in opp])[0]:.2f}')


if __name__ == '__main__':
    main()
