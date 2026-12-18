"""How well is the HEADING predicted ahead? 1C's bicycle yaw model against simpler and better ones.

    python yaw_check.py --data <data>

Start: the last gyro sample. Steering: the command known at the start, held. Truth: the integrated gyro. Development
runs only, cross-validated. Prints the RMS heading error in degrees after 60 / 100 / 200 ms, in corners (> 1 rad/s),
and the sideways position error it causes."""
import argparse

import numpy as np
from scipy.optimize import least_squares

import data
from data import DT, N_LEAD
from fit_ladder import delayed

L, N, COLS = 0.324, 20, (6, 10, 20)


def heading(q, w, held=True):
    """q = (tau, K, delay): yaw rate relaxes toward v tan(steer) / (L + K v^2) with time constant tau."""
    tau, K, td = q
    S = w.STEER if not held else np.concatenate([w.STEER[:, :N_LEAD + 1],
                                                 np.repeat(w.STEER[:, N_LEAD:N_LEAD + 1], N + 1, 1)], 1)
    r, v, psi, out = w.W[:, N_LEAD].copy(), w.V[:, N_LEAD], 0.0, []
    for i in range(N):
        psi = psi + DT * r
        r = r + DT / tau * (v * np.tan(delayed(S, N_LEAD + i, td)) / (L + K * v ** 2) - r)
        out.append(psi)
    return np.stack(out, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True)
    w = data.windows(ap.parse_args().data, data.split(ap.parse_args().data)[0], every=0.1)
    fold = data.folds(w)
    truth = lambda x: np.cumsum(x.W[:, N_LEAD:N_LEAD + N], 1) * DT      # noqa: E731
    c = np.array(COLS) - 1
    corner = np.abs(w.W[:, N_LEAD:N_LEAD + N]).max(1) > 1.0
    fitted, qs = np.empty((len(w), N)), []
    for f in range(data.N_FOLDS):
        tr = w.take(np.flatnonzero((fold != f) & corner)[::3])
        q = least_squares(lambda q: ((heading(q, tr) - truth(tr))[:, c]).ravel(), (0.1, 0.03, 0.08),
                          bounds=((0.02, 0, 0), (2, 0.3, 0.25)), loss='soft_l1', f_scale=0.03, diff_step=1e-3).x
        qs.append(q)
        te = np.flatnonzero(fold == f)
        fitted[te] = heading(q, w.take(te))
    rows = {'gyro held (1A, constant yaw rate)': np.outer(w.W[:, N_LEAD], np.arange(1, N + 1) * DT),
            '1C as it is (tau 0.1, K 0, no delay)': heading((0.1, 0.0, 0.0), w),
            'understeer + delay, fitted': fitted}
    v = w.V[:, N_LEAD]
    print(f'{corner.sum()} corner windows. RMS heading error [deg] after 60 / 100 / 200 ms | sideways error at 200 ms')
    for k, h in rows.items():
        e = (h - truth(w))[corner]
        side = np.sum(e, 1) * DT * v[corner]
        print(f'{k:38s}', ' '.join(f'{np.rad2deg(np.sqrt(np.mean(e[:, i] ** 2))):6.2f}' for i in c),
              f'| {100 * np.sqrt(np.mean(side ** 2)):.1f} cm')
    print('fitted tau, K, delay per fold:', np.round(qs, 3).tolist())


if __name__ == '__main__':
    main()
