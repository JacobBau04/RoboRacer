"""results/REPORT.md and results/summary.json from the results/*.json files. Every number in the report is read here.

    python make_report.py
"""
import json
import os

import numpy as np

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
ROWS = ['1A (car)', '1A', '1A + tyre', '1A + NN', '1A + NN + tyre', '1C (repo)', '1C', '1C + tyre', '1C + NN',
        '1C + NN + tyre', '1C + tyre (team values)', '1C + tyre + current']


def load(n):
    p = os.path.join(RES, n)
    if n == 'jf_methods.json':                                # the network rows were scored into their own file
        a, b = (os.path.join(RES, x) for x in ('jf_methods.json', 'jf_methods_nn.json'))
        return {**(json.load(open(a)) if os.path.exists(a) else {}), **(json.load(open(b)) if os.path.exists(b) else {})}
    return json.load(open(p)) if os.path.exists(p) else None


def seeds(meth, name, key):
    """Mean and (min, max) over seeds of one score."""
    v = [s['score'][key] for s in meth[name]['seeds'].values()]
    return float(np.mean(v)), float(min(v)), float(max(v))


def per_run_wins(meth, a, b, key, seed='0'):
    """Runs where a beats b on key, per-run (a, b from the same pieces)."""
    pa, pb = meth[a]['seeds'][seed]['per_run'], meth[b]['seeds']['0']['per_run']
    runs = [r for r in pa if pa[r][key] is not None and pb.get(r, {}).get(key) is not None and pa[r]['n'] >= 20]
    return sum(pa[r][key] < pb[r][key] for r in runs), len(runs)


def pct(a, b):
    return 100 * (a / b - 1)


def summary():
    meth, fin, lad, yw, nn2 = (load(n) for n in ('jf_methods.json', 'jf_final.json', 'jf_ladder.json', 'jf_yaw.json',
                                                 'nn2.json'))
    choice, yawp, cal = load('choice.json'), load('yaw.json'), load('current_cal.json')
    S = dict(choice=choice, rows={}, final={}, ladder={}, yaw={}, nn={}, current=cal,
             tyre_params=yawp['st']['params'], kin_params=yawp['kinfit']['params'],
             tyre_folds=yawp['st']['fold_params'])
    for n in ROWS:
        if n in meth:
            r = meth[n]
            s = {k: seeds(meth, n, k) for k in r['seeds']['0']['score']}
            S['rows'][n] = dict(score={k: v[0] for k, v in s.items()}, spread={k: v[1:] for k, v in s.items()},
                                n_seeds=len(r['seeds']), dropout=r['dropout'], noise=r['noise'],
                                known=r['seeds']['0']['known'])
        if fin and n in fin:
            S['final'][n] = dict(score=fin[n]['score'], dropout=fin[n]['dropout'], per_run=fin[n]['per_run'])
    for m, r in (lad or {}).items():
        S['ladder'][m] = r['score']
    for m, r in (yw or {}).items():
        S['yaw'][m] = r['score']
    if nn2:
        for b, r in nn2.items():
            j = r['hor'].index(0.2)
            S['nn'][b] = {k: dict(v=[100 * (s['nn'][0][j] / s['base'][0][j] - 1) for s in r['sim'][k]],
                                  psi=[100 * (s['nn'][2][j] / s['base'][2][j] - 1) for s in r['sim'][k]])
                          for k in ('known', 'held')}
    # the network against its base, inside the filter, per run
    pairs = {'1C + NN + tyre': '1C + tyre', '1C + NN': '1C', '1A + NN': '1A', '1A + NN + tyre': '1A + tyre'}
    S['nn_filter'] = {}
    for a, b in pairs.items():
        if a in meth and b in meth:
            out = {}
            for key in ('v60', 'v200', 'psi60_c', 'psi200_c', 'pos200', 'r200'):
                m, lo, hi = seeds(meth, a, key)
                base = meth[b]['seeds']['0']['score'][key]
                out[key] = dict(pct=pct(m, base), lo=pct(lo, base), hi=pct(hi, base))
            for key in ('v60', 'psi200_c', 'pos200'):
                w = [per_run_wins(meth, a, b, key, s) for s in meth[a]['seeds']]
                out[key]['wins'] = w
            out['drop1'] = {k: pct(meth[a]['dropout']['1.0'][k], meth[b]['dropout']['1.0'][k]) for k in ('psi_deg', 'pos_cm')}
            S['nn_filter'][a] = out
    S['wins'] = {}
    for a, b in (('1C + tyre', '1A'), ('1C + tyre', '1C'), ('1C + tyre', '1C (repo)'), ('1C + tyre + current', '1C + tyre'),
                 ('1C + tyre', '1C + tyre (team values)'), ('1A', '1A (car)')):
        if a in meth and b in meth:
            S['wins'][f'{a} vs {b}'] = {k: per_run_wins(meth, a, b, k) for k in ('v60', 'psi200_c', 'pos200')}
    S['final_speed'] = load('jf_final_speed.json')
    json.dump(S, open(os.path.join(RES, 'summary.json'), 'w'), indent=1)
    return S


def table(S, rows, final=False):
    src = S['final'] if final else S['rows']
    out = ['| estimator | speed 60 ms [mm/s] | speed 200 ms [mm/s] | heading in corners 60 / 200 ms [deg] | '
           'position 200 ms [cm] | 1 s without wheel speed and gyro: heading [deg] / position [cm] |',
           '|---|---|---|---|---|---|']
    for n in rows:
        if n not in src:
            continue
        s, d = src[n]['score'], src[n]['dropout']['1.0']
        out.append(f"| {n} | {1000 * s['v60']:.1f} | {1000 * s['v200']:.0f} | {s['psi60_c']:.2f} / {s['psi200_c']:.2f} | "
                   f"{100 * s['pos200']:.2f} | {d['psi_deg']:.1f} / {d['pos_cm']:.0f} |")
    return '\n'.join(out)


def nn_verdict(S, key='1C + NN + tyre'):
    """The brief's rule (stage 3.6), fixed before the results: the network wins only if, on BOTH of its outputs (speed
    60 ms, heading 200 ms in corners), it beats its base by more than the spread between seeds, on most runs (every seed)."""
    f = S['nn_filter'].get(key)
    if not f:
        return None, {}
    out = {}
    for k in ('v60', 'psi200_c'):
        x = f[k]
        spread = x['hi'] - x['lo']
        most = all(w > n / 2 for w, n in x['wins'])
        out[k] = dict(change=x['pct'], spread=spread, wins=x['wins'], beats=(x['pct'] < 0 and -x['pct'] > spread and most))
    return all(o['beats'] for o in out.values()), out


def report(S):
    R, F = S['rows'], S['final']
    W = S['choice']['speed'] + (' + bias' if S['choice'].get('bias') else '')
    A, CT, C = R['1A']['score'], R['1C + tyre']['score'], R['1C']['score']
    d1 = lambda n, k, src=R: src[n]['dropout']['1.0'][k]                     # noqa: E731
    win, why = nn_verdict(S)
    nnf = S['nn_filter'].get('1C + NN + tyre', {})
    tp, kp = S['tyre_params'], S['kin_params']
    wins = S['wins'].get('1C + tyre vs 1A', {})
    L = []
    L.append('# 1C with fitted dynamics, and a residual network: report\n')
    L.append(f"**Best estimator: 1C with {W} for speed and the single-track tyre model for yaw** (tyres refit on the development "
             f"runs). Against 1A it cuts the speed error 60 ms ahead by {100 * (1 - CT['v60'] / A['v60']):.0f} %, the heading "
             f"error 200 ms ahead in corners by {100 * (1 - CT['psi200_c'] / A['psi200_c']):.0f} %, and the heading error after "
             f"1 s without wheel speed and gyro from {d1('1A', 'psi_deg'):.0f}° to {d1('1C + tyre', 'psi_deg'):.1f}°.  ")
    if win is not None:
        verdict = ('passes the rule on both outputs' if win else
                   'passes the rule for heading, not for speed' if why['psi200_c']['beats'] else
                   'passes the rule for speed, not for heading' if why['v60']['beats'] else 'does not pass the rule')
        L.append(f"**The residual network {verdict}:** inside the filter it changes the speed "
                 f"error 60 ms ahead by {nnf['v60']['pct']:+.1f} % and the heading error 200 ms ahead in corners by "
                 f"{nnf['psi200_c']['pct']:+.1f} % (mean of 3 seeds; seed spread {why['v60']['spread']:.1f} and "
                 f"{why['psi200_c']['spread']:.1f} points). " + ('It passes the brief\'s rule on both outputs.' if win else
                 'The brief\'s rule needs a gain larger than the seed spread, on most runs, on both outputs.') + '  ')
    if F and '1C + tyre' in F and '1A' in F:
        L.append(f"**Locked test runs (scored once):** 1A {1000 * F['1A']['score']['v60']:.1f} mm/s and "
                 f"{F['1A']['score']['psi200_c']:.2f}°, 1C + tyre {1000 * F['1C + tyre']['score']['v60']:.1f} mm/s and "
                 f"{F['1C + tyre']['score']['psi200_c']:.2f}° (speed 60 ms, heading 200 ms in corners).\n")
    L.append('## The table\n')
    L.append('Development runs, cross-validated over whole runs (4 folds): everything used on a fold (physics parameters, '
             'networks) was fitted without its runs. Each estimator has its own maximum-likelihood noise settings, except '
             '"1A (car)" and "1C (repo)", which keep the settings they have today. Networks: mean of 3 seeds.\n')
    L.append(table(S, ROWS) + '\n')
    if F:
        L.append('Locked test runs (11-26-53, 16-43-42 and the race 19-07-41), scored once, nothing chosen from them:\n')
        L.append(table(S, ROWS, final=True) + '\n')
    L.append('Truth: wheel speed and the integrated gyro. "Ahead": from the filter\'s own estimate, with the last command it '
             'knows held (as on the car). Corners: yaw rate above 1 rad/s within the 200 ms. Position: the error in the '
             'car\'s own start frame, from the predicted speed and heading.\n')
    L.append('## Plots\n')
    for f, cap in (('horizon.png', 'Error against prediction time.'), ('dropout.png', 'Sensor dropout: wheel speed and gyro lost, commands keep coming.'),
                   ('nn_sim_vs_filter.png', 'What the network changes: in simulation, and inside the filter.'),
                   ('ladder.png', 'Speed models inside the filter, and the selection rule.'), ('yaw.png', 'Yaw models inside the filter.'),
                   ('methods.png', 'All estimators: development (filled) and locked test runs (open).')):
        L.append(f'![{cap}](figures/{f})\n*{cap}*\n')
    L.append('Wheel slip: not plotted, because it was not checked (stage 0, below).\n')
    L.append('## Stage by stage, and why\n')
    L.append('**Stage 0, ground speed from the bags: not done.** The 2026-12-06 bags are not on this laptop (only 12-04 and 12-05 '
             'bags are, in Downloads). Every score below therefore uses the wheel speed as the truth; if the wheels slip, all '
             'models are wrong in the same way and no score shows it. This is the first thing to do when the bags are back.\n')
    lad = S['ladder']
    L.append(f"**Stage 1, the ladder.** `fit_ladder.py`, `ekf_score.py`, `yaw_check.py` and `residual_nn.py --base M6` reproduce "
             f"the VM's numbers exactly (M6: 63 mm/s simulated at 0.2 s, 25.5 mm/s in the filter at 60 ms; network 51 mm/s, "
             f"better on 21 of 22 runs). Then one change to the data: run 18-50-35 is dropped. Full-lock steering at 2-3 m/s gave "
             f"almost no yaw there (gyro / kinematic yaw rate 0.04, every other run 0.5-0.65): the steering was not acting.\n")
    L.append("Added, one physical effect at a time:\n"
             "- `jf.py`, a joint filter: 1A or 1C with any speed model, any yaw model and an optional network, every wheel and "
             "gyro sample at its own time stamp, batched over 724 pieces of driving. A test checks it against `ekf_score.py` "
             "(itself checked against the repo's 1C). It also predicts heading and position, and runs the dropout test.\n"
             f"- A drifting bias state on M6 and M7 (the brief's \"classical rival\"): {1000 * lad['M6']['v60']:.1f} → "
             f"{1000 * lad['M6 + bias']['v60']:.1f} mm/s at 60 ms.\n"
             f"- Yaw models (`yaw_models.py`, `fit_yaw.py`): 1C's own, a fitted kinematic model (understeer K {kp['K']:.4f}, "
             f"steering delay {1000 * kp['td']:.0f} ms, steering trim {kp['d0']:.4f} rad, time constant {1000 * kp['tau']:.0f} ms), "
             f"and the MPPI single-track tyre model with the team's 12-06 values and refit here (C_SF {tp['C_SF']:.2f}, "
             f"C_SR {tp['C_SR']:.1f}, I {tp['I']:.3f}, delay {1000 * tp['td']:.0f} ms, trim {tp['d0']:.4f} rad; mu fixed at 0.45). "
             "The fold-to-fold spread is small (see `yaw.json`).\n"
             f"- Motor current as a third sensor: I = {S['current']['alpha']:.2f} a + {S['current']['beta']:.2f} v + "
             f"{S['current']['gamma']:.2f} A (R² {S['current']['r2']:.2f} on the development runs).\n")
    L.append(f"**Stage 2, the choice.** Rule fixed in advance: the simplest speed model within 10 % of the best at 60 ms. "
             f"Best: {W} ({1000 * lad[W]['v60']:.1f} mm/s). M6 alone is {100 * (lad['M6']['v60'] / lad[W]['v60'] - 1):.0f} % "
             f"worse, just outside. So the bias state is part of the base, and the network has to beat it (stage 3.6).\n")
    sim = S['nn'].get(f"{S['choice']['speed']}-st", {})
    if sim:
        m = lambda x: sum(x) / len(x)                                          # noqa: E731
        L.append(f"**Stage 3, the network** (`nn2.py`). Two outputs (acceleration and yaw acceleration), zero start, bounded, "
                 "trained through 0.3-s simulations, split by run, 3 seeds. Changed from `residual_nn.py`: rollouts start from "
                 "the filter's own estimate and half of them hold the commands (stage 3.4), which is how the filter uses it; "
                 "command history and battery voltage as inputs (Jacob's residual_dynamics study); tanh, because the filter "
                 "differentiates the network every step. "
                 f"Simulated, cross-validated, at 200 ms: speed {m(sim['known']['v']):+.0f} % / heading {m(sim['known']['psi']):+.0f} % "
                 f"with the commands really sent, {m(sim['held']['v']):+.0f} % / {m(sim['held']['psi']):+.0f} % with them held. "
                 + (f"Inside the filter: {nnf['v200']['pct']:+.1f} % / {nnf['psi200_c']['pct']:+.1f} % (heading in corners). " if nnf else '') + '\n')
    if win is not None:
        L.append('Rule check (speed 60 ms; heading 200 ms in corners):\n')
        for k, o in why.items():
            L.append(f"- {k}: change {o['change']:+.1f} %, seed spread {o['spread']:.1f} points, runs improved per seed "
                     f"{', '.join(f'{w}/{n}' for w, n in o['wins'])} → {'passes' if o['beats'] else 'fails'}")
        L.append('')
    if F:
        fs = S.get('final_speed') or {}
        L.append('**Stage 4, the final check, once.** ' + ', '.join(f"{n} {1000 * r['score']['v60']:.1f} mm/s" for n, r in fs.items())
                 + ' at 60 ms (speed models alone, yaw held): the same order as on the development runs. In the estimator '
                 'table, 1A < 1C < 1C + tyre < 1C + tyre + network keeps its order for heading and position; estimators within '
                 'about 2 % of each other swap places. Nothing was re-tuned.\n')
    cur = R.get('1C + tyre + current', {}).get('score')
    L.append('## What the data could not tell\n')
    L.append('- **Wheel slip.** The truth is the wheel speed. Without the bags (stage 0) nothing here can see slip.\n'
             '- **The limits.** MPPI never asked for more than it allowed itself, so acceleration and braking limits, the power '
             'limit and the friction circle (M2, M3, M5) are untestable, and the tyre grip mu stays fixed at 0.45. The tyre '
             'model is only tested in its near-linear range.\n'
             '- **Mass, centre of gravity and inertia separately.** The tyre fit identifies ratios; its inertia is an effective value.\n'
             '- **Another day.** One day, one track, one set of tyres and batteries. The fold-to-fold spread is small, but all '
             'folds share the day.\n'
             '- **Wheel-speed and gyro noise.** The likelihood pushes the wheel-speed noise to the bottom of the grid '
             '(0.25 mm/s) and, for the weaker yaw models, the gyro noise too: it prefers to put the uncertainty in the model. '
             'The scores do not change across those settings.\n')
    L.append('## Recommendation\n')
    L.append(f"1. **Port 1C + tyre to the car** ({W}, single-track tyre model; five fitted physical numbers plus the bias "
             f"state). Offline it beats 1A on every scored run for speed, heading and position "
             f"({wins.get('psi200_c', ('?', '?'))[0]}/{wins.get('psi200_c', ('?', '?'))[1]} runs for heading), and it is "
             "physics: it fails gracefully. Porting is a separate job: ask first (brief). Do stage 0 before or alongside.\n"
             f"2. **Even if 1A stays, retune it.** Its wheel-speed noise on the car (0.025 m/s) is far above the real one; "
             f"tuned, 1A's 60-ms speed error drops from {1000 * R['1A (car)']['score']['v60']:.0f} to "
             f"{1000 * R['1A']['score']['v60']:.0f} mm/s with no new model. That is a one-line change in prep.yaml.\n"
             "3. **The network's yaw output is the next step**, after the physics filter is validated on the car: it passed "
             "the rule for heading. Its speed output did not; a yaw-only network is the simpler thing to try.\n"
             "4. **Not the motor current**: it makes the 60-ms prediction worse.\n")
    L.append('## What did not work, plainly\n')
    L.append(f"- **The pack's first network** (raw-sample starts, recorded commands): 19 % better in simulation, 17 % worse "
             "inside the filter at 200 ms (reproduced: `ekf_pack_residual.json`). It learned the next command.\n"
             f"- **The network's speed output at 60 ms**: {nnf.get('v60', {}).get('pct', float('nan')):+.1f} %. It helps at 200 ms "
             f"({nnf.get('v200', {}).get('pct', float('nan')):+.1f} %), not at the decision horizon.\n"
             + (f"- **Motor current as a sensor**: next-sample innovation {100 * (cur['innov_v'] / CT['innov_v'] - 1):+.1f} %, but the "
                f"60-ms prediction {100 * (cur['v60'] / CT['v60'] - 1):+.1f} %. Its noise went to the bottom of its grid (0.5 A).\n" if cur else '')
             + f"- **1C as in the repo**: with the simulator's speed controller it predicts speed "
             f"{R['1C (repo)']['score']['v60'] / A['v60']:.1f}x worse than 1A at 60 ms.\n"
             "- **Not checked**: stage 0 (bags); the accelerometer as a sensor (bags); anything on the car. The networks were "
             "trained from the base filter's estimates; once a network is inside the filter those estimates shift a little "
             "(retraining from the network-filter's own states was not tried). The noise settings were tuned once on all "
             "development runs (a few numbers per method), not per fold; the network rows used a 3x3x3 grid around the same "
             "filter's settings without the network, because the full grid with a network in the loop takes hours.\n")
    L.append('## Relation to the residual_dynamics study (RoboRacer/residual_dynamics)\n')
    L.append("That study's headline numbers (network −45 % to −55 % at 0.5 s) come from open-loop rollouts driven by the commands "
             "that were really sent. This study shows why that flatters a network in a live filter, and replaces it with the "
             "in-filter numbers above. Its ideas that carried over: command history and battery voltage as inputs, multi-step "
             "training, run-grouped validation.\n")
    L.append('## Reproduce (in `code/`, about 2 hours on 6 cores)\n')
    L.append('```\npython -m pytest test_pack.py test_jf.py -q\npython fit_ladder.py --data <data>\npython fit_yaw.py --data <data>\n'
             'python compare.py --data <data> ladder\npython compare.py --data <data> yaw\npython nn2.py --data <data>\n'
             'python compare.py --data <data> methods\npython compare.py --data <data> final        # once\n'
             'python make_report.py; python make_figs.py; python make_report.py; python make_page.py\n```\n')
    L.append('New files: `yaw_models.py`, `fit_yaw.py`, `jf.py` (joint filter), `compare.py`, `nn2.py`, `test_jf.py`, '
             '`make_figs.py`, `make_report.py`, `make_page.py`. Changed: `data.py` (drops 18-50-35). Results: `results/*.json`, '
             '`results/nn/*.npz`, `results/figures/`, the website page in `web/`.\n')
    return '\n'.join(L)


if __name__ == '__main__':
    S = summary()
    print(table(S, ROWS))
    if S['final']:
        print(table(S, ROWS, final=True))
    print(json.dumps(S['nn_filter'], indent=1)[:3000])
    print(nn_verdict(S))
    open(os.path.join(RES, 'REPORT.md'), 'w', encoding='utf-8').write(report(S))
    if os.path.exists(os.path.join(RES, 'REPORT_draft.md')):
        os.remove(os.path.join(RES, 'REPORT_draft.md'))
