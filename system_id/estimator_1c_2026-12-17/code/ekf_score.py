"""Stage 2: score 1C's speed estimate with every model, on the development runs.

    python ekf_score.py --data <data> [--models ...] [--residual ../results/residual_M7.npz]

The speed part of 1C (states v and z; yaw rate = the last gyro sample) on thousands of 3 s pieces at once. Yaw does not
depend on the choice of speed model, so nothing is lost for comparing them. Every model gets its own best noise
settings (sigma_v, q_v, q_z) by maximum likelihood of the innovations: one fixed setting would favour whichever
model it happened to suit.

Printed, RMS in m/s:  innov = next wheel sample, predicted 20 ms ahead;  p60 / p100 / p200 = predicted further ahead
with the command known at that moment held constant, as a live filter must;  NIS should be about 1;
nll = mean negative log-likelihood of the innovations (lower is better, comparable between models).
"""
import argparse
import itertools
import json
import os

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np                                            # noqa: E402

import data                                                   # noqa: E402
from models import LADDER                                     # noqa: E402

BURN, KEEP, SUB = 25, 125, 2                                  # wheel samples; model steps per 20 ms
AHEAD = (0.06, 0.1, 0.2)
N_AHEAD = int(round(AHEAD[-1] / data.DT))
SIGMA = (0.002, 0.004, 0.008, 0.015)
Q_V = (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3)
Q_Z = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0)


class Pieces:
    """Clean driving cut into pieces of BURN + KEEP wheel samples. Commands are looked up per delay."""

    def __init__(self, data_dir, runs):
        self.runs, self.t, self.y, self.src, self.tgt = [], [], [], [], []
        for name in runs:
            r = data.load_run(data_dir, name)
            w, n = r['wheel'], BURN + KEEP
            bad = np.r_[0, np.cumsum(~r['ok_m'])]
            at = lambda t: np.clip(((t - r['ok_t'][0]) / data.DT).astype(int), 0, len(r['ok_m']))   # noqa: B023,E731
            i = np.arange(0, len(w) - n - 20, KEEP)
            if not len(i):
                continue
            ok = (bad[at(w[i + n, 0] + 0.25)] == bad[at(w[i, 0] - 0.3)]) & (w[i, 0] > r['ok_t'][0] + 0.4)
            ok &= np.array([w[k:k + n, 1].min() > 0.5 and np.diff(w[k:k + n, 0]).max() < 0.1 for k in i])
            i = i[ok]
            if not len(i):
                continue
            k = i[:, None] + np.arange(n)
            self.runs.append(r)
            self.src += [len(self.runs) - 1] * len(i)
            self.t.append(w[k, 0])
            self.y.append(w[k, 1])
            self.tgt.append(np.stack([np.interp(w[k, 0] + h, w[:, 0], w[:, 1]) for h in AHEAD], -1))
        self.t, self.y, self.tgt = (np.concatenate(x) for x in (self.t, self.y, self.tgt))
        self.src = np.array(self.src)

    def look(self, what, col, t):
        out = np.empty(t.shape)
        for k, r in enumerate(self.runs):
            m = self.src == k
            out[m] = data.hold(r[what], t[m], col)
        return out


def run(spec, p, d, sigma, q_v, q_z, residual=None, idx=None, ahead=True):
    """sigma, q_v, q_z: 1-D arrays of H noise settings, tried side by side. Returns innov, S (H, pieces, KEEP) and the
    look-ahead errors (pieces, samples, horizons) of setting 0."""
    idx = np.arange(len(d.t)) if idx is None else idx
    t, y, n = d.t[idx], d.y[idx], d.t.shape[1]
    sub = d if len(idx) == len(d.t) else _take(d, idx)
    td, has_z = p.get('td', 0.0), spec.z0 is not None
    h = np.diff(t, axis=1) / SUB
    ts = t[:, :-1, None] + h[..., None] * np.arange(SUB)
    U, ST, W = sub.look('drive', 1, ts - td), sub.look('drive', 2, ts), sub.look('gyro', 1, ts)
    H = len(sigma)
    R, qv, qz = (np.asarray(x, float)[:, None] for x in (np.square(sigma), q_v, q_z))
    v = np.broadcast_to(y[:, 0], (H, len(idx))).copy()
    z = np.zeros_like(v) if spec.z0 != 'speed' else v.copy()
    P11, P12, P22 = np.full_like(v, 0.01), np.zeros_like(v), np.full_like(v, 1.0)
    e, nu, S = 1e-4, [], []
    EV, EZ = np.array([0, e, -e, 0, 0])[:, None, None], np.array([0, 0, 0, e, -e])[:, None, None]
    m = 5 if has_z else 3
    ah = []
    if ahead:
        ta = t[:, BURN::5, None] + data.DT * np.arange(N_AHEAD)
        now = t[:, BURN::5, None]
        UA = sub.look('drive', 1, np.minimum(ta - td, now))   # nothing sent after `now` is used
        SA, WA = sub.look('drive', 2, now)[..., 0], sub.look('gyro', 1, now)[..., 0]

    def f(v, z, u, w, s):
        a, dz = spec.rhs(p, v, z if has_z else None, u, w, s)
        if residual is not None:
            a = a + residual(v, u, w, s, a)
        return a, dz
    for k in range(1, n):
        for j in range(SUB):
            hk, u, w, s = h[:, k - 1], U[:, k - 1, j], W[:, k - 1, j], ST[:, k - 1, j]
            a, dz = f(v + EV[:m], z + EZ[:m], u, w, s)
            F11 = 1 + hk * (a[1] - a[2]) / (2 * e)
            v = v + hk * a[0]
            if has_z:
                F12 = hk * (a[3] - a[4]) / (2 * e)
                F21, F22 = hk * (dz[1] - dz[2]) / (2 * e), 1 + hk * (dz[3] - dz[4]) / (2 * e)
                z = z + hk * dz[0]
                A, B = F11 * P11 + F12 * P12, F11 * P12 + F12 * P22
                C, D = F21 * P11 + F22 * P12, F21 * P12 + F22 * P22
                P11, P12, P22 = A * F11 + B * F12 + qv * hk, A * F21 + B * F22, C * F21 + D * F22 + qz * hk
            else:
                P11 = F11 ** 2 * P11 + qv * hk
        s_, inn = P11 + R, y[:, k] - v
        if k >= BURN:
            nu.append(inn)
            S.append(s_)
        K1, K2 = P11 / s_, (P12 / s_ if has_z else 0.0)
        v, z = v + K1 * inn, z + K2 * inn
        P22, P12, P11 = P22 - K2 * P12 * has_z, P12 * (1 - K1), P11 * (1 - K1)
        if ahead and k >= BURN and (k - BURN) % 5 == 0:
            i, va, za, row = (k - BURN) // 5, v[0], z[0], []
            for q in range(N_AHEAD):
                a, dz = f(va, za, UA[:, i, q], WA[:, i], SA[:, i])
                va = va + data.DT * a
                za = za + data.DT * dz if has_z else za
                if any(abs((q + 1) * data.DT - x) < 1e-6 for x in AHEAD):
                    row.append(va)
            ah.append(np.stack(row, -1) - d.tgt[idx][:, k])
    return np.stack(nu, -1), np.stack(S, -1), (np.stack(ah, 1) if ahead else None)


def _take(d, idx):
    s = object.__new__(Pieces)
    s.runs, s.src, s.t, s.y, s.tgt = d.runs, d.src[idx], d.t[idx], d.y[idx], d.tgt[idx]
    return s


def nll(nu, S):
    return 0.5 * (np.log(2 * np.pi * S) + nu ** 2 / S)


def tune(spec, p, d, residual=None, n=150):
    """Maximum-likelihood noise settings on a spread-out sample of pieces."""
    idx = np.unique(np.linspace(0, len(d.t) - 1, n).astype(int))
    g = np.array(list(itertools.product(SIGMA, Q_V, Q_Z if spec.z0 is not None else (1.0,))))
    nu, S, _ = run(spec, p, d, g[:, 0], g[:, 1], g[:, 2], residual, idx, ahead=False)
    return g[np.argmin(nll(nu, S).mean((1, 2)))]


def score(spec, p, d, noise, residual=None):
    nu, S, ah = run(spec, p, d, *[[x] for x in noise], residual)
    rms = np.sqrt(np.mean(ah ** 2, (0, 1)))
    return dict(innov=float(np.sqrt(np.mean(nu ** 2))), **{f'p{int(h * 1000)}': float(x) for h, x in zip(AHEAD, rms)},
                nis=float(np.mean(nu ** 2 / S)), nll=float(np.mean(nll(nu, S))), sigma_v=float(noise[0]),
                q_v=float(noise[1]), q_z=float(noise[2]))


def show(name, s):
    print(f"{name:10s} {s['innov']:.4f} {s['p60']:.4f} {s['p100']:.4f} {s['p200']:.4f}  {s['nis']:.2f} {s['nll']:7.3f}"
          f"   sigma_v {s['sigma_v']:g} q_v {s['q_v']:g} q_z {s['q_z']:g}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True)
    ap.add_argument('--models', nargs='+', default=list(LADDER))
    ap.add_argument('--residual', help='.npz from residual_nn.py: also score its base model with the network on top')
    ap.add_argument('--final', action='store_true', help='score on the LOCKED test runs. Once, after every choice is made')
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'))
    a = ap.parse_args()
    lad = json.load(open(os.path.join(a.out, 'ladder.json')))
    dev, test = data.split(a.data)
    d = Pieces(a.data, dev)                                   # the noise settings always come from these
    ds = Pieces(a.data, test) if a.final else d
    print(f'{"LOCKED TEST RUNS" if a.final else "development runs"}: {len(ds.t)} pieces, '
          f'{len(ds.t) * KEEP * 0.02:.0f} s of clean driving\n'
          'model      innov  p60    p100   p200    NIS     nll')
    path, rep = os.path.join(a.out, 'ekf_final.json' if a.final else 'ekf.json'), {}
    jobs = [(m, m, None) for m in a.models]
    if a.residual:
        from residual_nn import Residual
        r = Residual.load(a.residual)
        jobs.append((r.base + '+NN', r.base, r))
    for name, m, res in jobs:
        p = res.params if res is not None else lad[m]['params']
        rep[name] = score(LADDER[m], p, ds, tune(LADDER[m], p, d, res), res)
        show(name, rep[name])
    old = json.load(open(path)) if os.path.exists(path) else {}
    json.dump({**old, **rep}, open(path, 'w'), indent=1)


if __name__ == '__main__':
    main()
