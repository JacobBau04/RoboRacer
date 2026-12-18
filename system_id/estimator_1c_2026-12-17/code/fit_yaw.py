"""Fit the yaw models of yaw_models.py, cross-validated over whole runs (data.N_FOLDS), development runs only.

    python fit_yaw.py --data <data> [--jobs 5]

Fit: from every window start, simulate the yaw rate 0.5 s ahead from the measured gyro, with the recorded steering and
the measured wheel speed, and least-squares match the HEADING (integrated gyro) and the yaw rate. Same idea as
fit_ladder.py: match what the model is used for, not a differentiated signal.
Score: RMS heading error after 60 / 100 / 200 ms, all windows and corners (|yaw rate| > 1 rad/s), with the steering
held at its last known value (as a live filter must predict) and with the recorded steering.
Writes results/yaw.json: per-fold and all-development parameters, cross-validated errors.
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
import numpy as np                                            # noqa: E402
from scipy.optimize import least_squares                      # noqa: E402

import data                                                   # noqa: E402
import fit_ladder as fl                                       # noqa: E402
from data import DT, N_HOR, N_LEAD                            # noqa: E402
from yaw_models import BOUNDS, YAW, beta_start, params        # noqa: E402

COLS = (6, 10, 20)                                            # 60 / 100 / 200 ms
FIT_COLS = np.array([2, 6, 10, 20, 30, 50])
SUB = 2


def accel(w):
    a = np.gradient(w.V, DT, axis=1)
    k = np.ones(5) / 5
    return np.apply_along_axis(lambda x: np.convolve(x, k, 'same'), 1, a)


def held_steer(w):
    return np.concatenate([w.STEER[:, :N_LEAD + 1], np.repeat(w.STEER[:, N_LEAD:N_LEAD + 1], N_HOR, 1)], 1)


def rollout(name, q, w, held=False, n=N_HOR, A=None):
    """Heading change and yaw rate after 1..n grid steps, (windows, n) each."""
    s = YAW[name]
    S = held_steer(w) if held else w.STEER
    A = accel(w) if A is None else A
    r = w.W[:, N_LEAD].copy()
    beta = beta_start(q, r, w.V[:, N_LEAD]) if s.beta else None
    psi, P, R, h = np.zeros(len(w)), [], [], DT / SUB
    for i in range(n):
        j = N_LEAD + i
        d = fl.delayed(S, j, q.get('td', 0.0)) + q.get('d0', 0.0)
        for _ in range(SUB):
            dr, db = s.rhs(q, r, beta, w.V[:, j], A[:, j], d)
            psi = psi + h * r
            r = r + h * dr
            if beta is not None:
                beta = beta + h * db
        P.append(psi)
        R.append(r)
    return np.stack(P, 1), np.stack(R, 1)


def truth(w, n=N_HOR):
    return np.cumsum(w.W[:, N_LEAD:N_LEAD + n], 1) * DT, w.W[:, N_LEAD + 1:N_LEAD + n + 1]


def fit(name, w):
    s = YAW[name]
    names = list(s.p0)
    if not names:
        return params(name)
    lo, hi = np.array([BOUNDS[k] for k in names], float).T
    psi_t, r_t = truth(w)
    A = accel(w)

    def res(x):
        q = {**s.fixed, **dict(zip(names, x))}
        psi, r = rollout(name, q, w, A=A)
        e = np.concatenate([(psi - psi_t)[:, FIT_COLS - 1], 0.05 * (r - r_t)[:, FIT_COLS - 1]], 1)
        return np.nan_to_num(e, nan=1.0, posinf=1.0, neginf=-1.0).ravel()
    x0 = np.array([s.p0[k] for k in names], float)
    sol = least_squares(res, x0, bounds=(lo, hi), x_scale=np.maximum(np.abs(x0), 0.02), loss='soft_l1', f_scale=0.03,
                        max_nfev=60, diff_step=1e-3)
    return {**s.fixed, **{k: float(x) for k, x in zip(names, sol.x)}}


_W = {}


def _init(data_dir, runs):
    _W['all'] = data.windows(data_dir, runs, every=0.1)
    _W['fold'] = data.folds(_W['all'])


def _job(a):
    name, f = a
    w, fold = _W['all'], _W['fold']
    tr = w.take(np.flatnonzero((fold != f) if f >= 0 else np.ones(len(w), bool))[::3])
    q = fit(name, tr)
    if f < 0:
        return name, f, q, None, None
    te = np.flatnonzero(fold == f)
    x = w.take(te)
    psi_t, _ = truth(x)
    out = {}
    for held in (True, False):
        psi, _ = rollout(name, q, x, held=held)
        out['held' if held else 'recorded'] = (psi - psi_t)[:, np.array(COLS) - 1]
    return name, f, q, te, out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True)
    ap.add_argument('--models', nargs='+', default=list(YAW))
    ap.add_argument('--jobs', type=int, default=min(5, os.cpu_count() or 1))
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'))
    a = ap.parse_args()
    dev, _ = data.split(a.data)
    _init(a.data, dev)
    w = _W['all']
    corner = np.abs(w.W[:, N_LEAD:N_LEAD + 21]).max(1) > 1.0
    jobs = [(m, f) for m in a.models for f in list(range(data.N_FOLDS)) + [-1]]
    with ProcessPoolExecutor(a.jobs, initializer=_init, initargs=(a.data, dev)) as ex:
        done = list(ex.map(_job, jobs))
    path = os.path.join(a.out, 'yaw.json')
    rep = json.load(open(path)) if os.path.exists(path) else {}
    runs = np.array([w.names[i] for i in w.run])
    print(f'{len(w)} windows, {corner.sum()} in corners. RMS heading error [deg] after 60 / 100 / 200 ms\n'
          f'{"":8s} {"steering held":>26s}   {"recorded steering":>22s}\n'
          f'{"model":8s} {"all":>12s} {"corners":>13s}   {"all":>10s} {"corners":>13s}')
    for m in a.models:
        E = {k: np.full((len(w), len(COLS)), np.nan) for k in ('held', 'recorded')}
        folds = {}
        for name, f, q, te, out in done:
            if name != m:
                continue
            if f < 0:
                final = q
            else:
                folds[f] = q
                for k in E:
                    E[k][te] = out[k]
        deg = lambda e: np.rad2deg(np.sqrt(np.nanmean(e ** 2, 0)))        # noqa: E731
        res = {k: dict(all=deg(E[k]).tolist(), corners=deg(E[k][corner]).tolist()) for k in E}
        per_run = {r: float(np.rad2deg(np.sqrt(np.nanmean(E['held'][(runs == r) & corner, 2] ** 2))))
                   for r in np.unique(runs) if ((runs == r) & corner).sum() > 20}
        rep[m] = dict(note=YAW[m].note, cols_ms=[10 * c for c in COLS], params=final,
                      fold_params={str(k): v for k, v in sorted(folds.items())}, cv=res, per_run_corner_held_200=per_run)
        f2 = lambda x: ' '.join(f'{y:4.2f}' for y in x)                    # noqa: E731
        print(f'{m:8s} {f2(res["held"]["all"])} | {f2(res["held"]["corners"])}   '
              f'{f2(res["recorded"]["all"])} | {f2(res["recorded"]["corners"])}   ',
              ', '.join(f'{k} {final[k]:.3g}' for k in YAW[m].p0))
    json.dump(rep, open(path, 'w'), indent=1)
    print('->', os.path.normpath(path))


if __name__ == '__main__':
    main()
