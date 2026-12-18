"""Stage 1: fit every model in models.LADDER and score it on runs it was not fitted on.

    python fit_ladder.py --data <folder with <run>/raw.npz> [--models M1 M6 ...] [--jobs 4]

Fit: simulate v over 0.5 s from the measured start speed and least-squares match the measured speed (soft L1), not
the differentiated speed. Cross-validation over whole runs (data.N_FOLDS). The test runs are never touched here.
Writes results/ladder.json: cross-validated errors, and the parameters fitted on all development runs.
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')                            # one thread per process: faster here, and fair to the PC
import numpy as np                                            # noqa: E402
from scipy.optimize import least_squares                      # noqa: E402

import data                                                   # noqa: E402
from data import DT, N_HOR, N_LEAD                            # noqa: E402
from models import BOUNDS, LADDER                             # noqa: E402

HORIZONS = (0.02, 0.06, 0.1, 0.2, 0.5)                        # s; 0.06 = localization delay, 0.2 = whole loop delay
FIT_COLS = np.arange(2, N_HOR + 1, 4)


def delayed(U, j, td):
    """Command in effect at grid column j, td seconds ago (linear between grid columns)."""
    s = td / DT
    lo = int(s)
    f = s - lo
    return (1 - f) * U[:, j - lo] + f * U[:, j - lo - 1]


def rollout(spec, p, w, extra=None, n=N_HOR):
    """Predicted speed, (windows, n + 1) columns from tau = 0. The internal state is warmed up on the measured
    history first, so it starts where a filter's would. extra(j, v, a) -> added acceleration (the residual)."""
    td, v = p.get('td', 0.0), None
    z = None
    if spec.z0 is not None:
        j0 = N_LEAD - 30                                      # 0.3 s warm-up; leaves 0.3 s of history for the delay
        z = np.zeros(len(w)) if spec.z0 == 'accel' else w.V[:, j0].copy()
        for j in range(j0, N_LEAD):
            z = z + DT * spec.rhs(p, w.V[:, j], z, delayed(w.CMD, j, td), w.W[:, j], w.STEER[:, j])[1]
    v = w.V[:, N_LEAD].copy()
    out = np.empty((len(w), n + 1))
    out[:, 0] = v
    for i in range(n):
        j = N_LEAD + i
        a, dz = spec.rhs(p, v, z, delayed(w.CMD, j, td), w.W[:, j], w.STEER[:, j])
        if extra is not None:
            a = a + extra(j, v, a)
        v = v + DT * a
        if z is not None:
            z = z + DT * dz
        out[:, i + 1] = v
    return out


def target(w, n=N_HOR):
    return w.V[:, N_LEAD:N_LEAD + n + 1]


def fit(spec, w):
    names = list(spec.p0)
    if not names:
        return dict(spec.fixed)
    lo, hi = np.array([BOUNDS[k] for k in names], float).T
    tgt = target(w)[:, FIT_COLS]

    def res(q):
        r = rollout(spec, {**spec.fixed, **dict(zip(names, q))}, w)[:, FIT_COLS] - tgt
        return np.nan_to_num(r, nan=10.0, posinf=10.0, neginf=-10.0).ravel()
    x0 = np.array([spec.p0[k] for k in names], float)
    s = least_squares(res, x0, bounds=(lo, hi), x_scale=np.maximum(np.abs(x0), 0.05), loss='soft_l1', f_scale=0.1,
                      max_nfev=40, diff_step=1e-3)
    return {**spec.fixed, **{k: float(x) for k, x in zip(names, s.x)}}


def errors(spec, p, w, extra=None):
    """Squared error per window at each horizon."""
    e = rollout(spec, p, w, extra) - target(w)
    return e[:, [int(round(h / DT)) for h in HORIZONS]] ** 2


_W = {}


def _init(data_dir, runs):
    _W['all'] = data.windows(data_dir, runs, every=0.1)
    _W['fold'] = data.folds(_W['all'])


def _job(a):
    name, f = a
    w, fold, spec = _W['all'], _W['fold'], LADDER[name]
    tr = w.take(np.flatnonzero((fold != f) if f >= 0 else np.ones(len(w), bool))[::3])   # every third: 0.3 s apart
    p = fit(spec, tr)
    if f < 0:
        return name, f, p, None, None
    te = np.flatnonzero(fold == f)
    return name, f, p, te, errors(spec, p, w.take(te))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True)
    ap.add_argument('--models', nargs='+', default=list(LADDER))
    ap.add_argument('--jobs', type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'))
    a = ap.parse_args()
    dev, test = data.split(a.data)
    _init(a.data, dev)
    w = _W['all']
    print(f'{len(dev)} development runs, {len(w)} windows. Locked test runs, not used: {", ".join(test)}')
    jobs = [(m, f) for m in a.models for f in list(range(data.N_FOLDS)) + [-1]]
    with ProcessPoolExecutor(a.jobs, initializer=_init, initargs=(a.data, dev)) as ex:
        done = list(ex.map(_job, jobs))
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, 'ladder.json')
    rep = json.load(open(path)) if os.path.exists(path) else {}
    runs = np.array([w.names[i] for i in w.run])
    print(f'\ncross-validated RMS speed error [m/s] after {HORIZONS} s')
    for m in a.models:
        E, ps = np.full((len(w), len(HORIZONS)), np.nan), []
        for name, f, p, te, e2 in done:
            if name == m and f < 0:
                final = p
            elif name == m:
                E[te] = e2
                ps.append(p)
        rms = np.sqrt(E.mean(0))
        per_run = {r: float(np.sqrt(E[runs == r, 3].mean())) for r in np.unique(runs)}
        spread = {k: [min(q[k] for q in ps), max(q[k] for q in ps)] for k in LADDER[m].p0}
        rep[m] = dict(note=LADDER[m].note, horizons=HORIZONS, cv_rms=rms.tolist(), params=final, fold_range=spread,
                      per_run_rms_0p2=per_run)
        print(f'{m:4s}', ' '.join(f'{x:.4f}' for x in rms), '|',
              ', '.join(f'{k} {final[k]:.3g} ({lo:.3g}..{hi:.3g})' for k, (lo, hi) in spread.items()))
    json.dump(rep, open(path, 'w'), indent=1)
    print('->', os.path.normpath(path))


if __name__ == '__main__':
    main()
