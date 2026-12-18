"""Stage 3: a small neural network that learns what the best speed model gets wrong.

    pip install torch
    python residual_nn.py --data <data> --base M7 [--jobs 4]

    dv/dt = base model + MAX_RES * tanh(network(features))

- The last layer starts at zero, so training starts exactly at the base model and can only move away if it pays off.
- The output is bounded (MAX_RES) and penalised, so off the training data the filter falls back to the physics.
- Trained through the 0.5 s rollout, the same loss as the base fit. Never on differentiated speed: the derivative of a
  50 Hz wheel speed is mostly noise.
- Features use only what a live filter has: v, command - v, yaw rate, steering, v * yaw rate, base acceleration.
Cross-validated like the base models: for each fold the base is refitted AND the network trained without that fold's
runs. Early stopping uses a run held out from the training folds, not the scored fold.
Writes results/residual.json and results/residual_<base>.npz (trained on all development runs; numpy only to use it).
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
import numpy as np                                            # noqa: E402

import data                                                   # noqa: E402
import fit_ladder as fl                                       # noqa: E402
from data import DT, N_HOR, N_LEAD                            # noqa: E402
from models import LADDER                                     # noqa: E402

MAX_RES = 2.0                                                 # m/s^2
HIDDEN, BATCH, EPOCHS, PATIENCE, LR = 32, 1024, 25, 5, 5e-3
PENALTY = 1e-4                                                # on the mean squared residual acceleration
NAMES = ('v', 'u - v', 'yaw rate', 'steer', 'v * yaw rate', 'base accel')


def features(v, u, w, steer, a, stack):
    return stack([v, u - v, w, steer, v * w, a], -1)


class Residual:
    """The trained network in numpy: residual(v, u, w, steer, a) -> added acceleration. Fits ekf.Filter1C(residual=...)."""

    def __init__(self, base, params, mean, std, layers):
        self.base, self.params, self.mean, self.std, self.layers = base, params, mean, std, layers

    def __call__(self, v, u, w, steer, a):
        x = (features(*np.broadcast_arrays(v, u, w, steer, a), np.stack) - self.mean) / self.std
        for W, b in self.layers[:-1]:
            x = np.tanh(x @ W.T + b)
        W, b = self.layers[-1]
        return MAX_RES * np.tanh(x @ W.T + b)[..., 0]

    def save(self, path):
        np.savez(path, base=self.base, params=json.dumps(self.params), mean=self.mean, std=self.std,
                 **{f'{k}{i}': x for i, l in enumerate(self.layers) for k, x in zip('Wb', l)})

    @staticmethod
    def load(path):
        z = np.load(path)
        n = sum(k.startswith('W') for k in z.files)
        return Residual(str(z['base']), json.loads(str(z['params'])), z['mean'], z['std'],
                        [(z[f'W{i}'], z[f'b{i}']) for i in range(n)])


def train(base, w, seed, stop_runs):
    """Returns a Residual. stop_runs: run indices used only to decide when to stop."""
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    spec = LADDER[base]
    hold = np.isin(w.run, stop_runs)
    tr, va = w.take(np.flatnonzero(~hold)[::3]), w.take(np.flatnonzero(hold)[::3])
    p = fl.fit(spec, w.take(np.flatnonzero(~hold)[::3]))
    td = p.get('td', 0.0)
    # standardise the features on states the base model really visits
    j = N_LEAD + np.arange(0, N_HOR, 10)
    u = np.stack([fl.delayed(tr.CMD, k, td) for k in j], 1)
    a = spec.rhs(p, tr.V[:, j], np.zeros_like(u) if spec.z0 else None, u, tr.W[:, j], tr.STEER[:, j])
    a = a[1] * p['ta'] if spec.z0 == 'accel' else a[0]
    X = features(tr.V[:, j], u, tr.W[:, j], tr.STEER[:, j], a, np.stack).reshape(-1, len(NAMES))
    mean, std = X.mean(0), X.std(0) + 1e-6
    net = torch.nn.Sequential(torch.nn.Linear(len(NAMES), HIDDEN), torch.nn.Tanh(), torch.nn.Linear(HIDDEN, HIDDEN),
                              torch.nn.Tanh(), torch.nn.Linear(HIDDEN, 1))
    torch.nn.init.zeros_(net[-1].weight)
    torch.nn.init.zeros_(net[-1].bias)
    T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32)      # noqa: E731
    mt, st = T(mean), T(std)

    def pack(w):
        z = None
        if spec.z0 is not None:                               # internal state at tau = 0, as in fit_ladder.rollout
            z = np.zeros(len(w)) if spec.z0 == 'accel' else w.V[:, N_LEAD - 30].copy()
            for k in range(N_LEAD - 30, N_LEAD):
                z = z + DT * spec.rhs(p, w.V[:, k], z, fl.delayed(w.CMD, k, td), w.W[:, k], w.STEER[:, k])[1]
        cols = N_LEAD + np.arange(N_HOR)
        return (T(w.V[:, N_LEAD]), T(z if z is not None else np.zeros(len(w))),
                T(np.stack([fl.delayed(w.CMD, k, td) for k in cols], 1)), T(w.W[:, cols]), T(w.STEER[:, cols]),
                T(fl.target(w)[:, fl.FIT_COLS]))

    def loss(b):
        v, z, U, W, S, y = b
        z = z if spec.z0 is not None else None
        out, pen, want = [], 0.0, set(fl.FIT_COLS.tolist())
        for i in range(N_HOR):
            a, dz = spec.rhs(p, v, z, U[:, i], W[:, i], S[:, i])
            r = MAX_RES * torch.tanh(net((features(v, U[:, i], W[:, i], S[:, i], a, torch.stack) - mt) / st))[:, 0]
            pen = pen + (r ** 2).mean() / N_HOR
            v = v + DT * (a + r)
            z = z + DT * dz if z is not None else None
            if i + 1 in want:
                out.append(v)
        return torch.nn.functional.huber_loss(torch.stack(out, 1), y, delta=0.1) + PENALTY * pen
    A, B = pack(tr), pack(va)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-3)
    with torch.no_grad():
        best, keep, bad = float(loss(B)), {k: x.clone() for k, x in net.state_dict().items()}, 0
    for _ in range(EPOCHS):
        for i in torch.randperm(len(A[0])).split(BATCH):
            opt.zero_grad()
            loss([x[i] for x in A]).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        with torch.no_grad():
            now = float(loss(B))
        if now < best * 0.999:
            best, keep, bad = now, {k: x.clone() for k, x in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    net.load_state_dict(keep)
    L = [(m.weight.detach().numpy().astype(float), m.bias.detach().numpy().astype(float)) for m in net if hasattr(m, 'weight')]
    return Residual(base, p, mean, std, L)


def as_extra(res, w):
    td = res.params.get('td', 0.0)
    return lambda j, v, a: res(v, fl.delayed(w.CMD, j, td), w.W[:, j], w.STEER[:, j], a)


_W = {}


def _init(data_dir, runs):
    _W['all'] = data.windows(data_dir, runs, every=0.1)
    _W['fold'] = data.folds(_W['all'])


def _job(a):
    base, f, seed = a
    w, fold = _W['all'], _W['fold']
    tr = w.take(np.flatnonzero(fold != f))                    # f = -1: everything
    runs = np.flatnonzero(np.bincount(tr.run) > 300)
    stop = np.random.default_rng(seed).choice(runs, 3, replace=False)
    res = train(base, tr, seed, stop)
    if f < 0:
        return f, seed, res, None, None, None
    te = np.flatnonzero(fold == f)
    x, spec = w.take(te), LADDER[base]
    p = fl.fit(spec, tr.take(np.arange(len(tr))[::3]))        # the base alone gets all the training runs
    return f, seed, res, te, fl.errors(spec, p, x), fl.errors(spec, res.params, x, as_extra(res, x))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True)
    ap.add_argument('--base', default='M7')
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--jobs', type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'))
    a = ap.parse_args()
    dev, _ = data.split(a.data)
    _init(a.data, dev)
    w = _W['all']
    jobs = [(a.base, f, s) for s in range(a.seeds) for f in range(data.N_FOLDS)] + [(a.base, -1, 0)]
    with ProcessPoolExecutor(a.jobs, initializer=_init, initargs=(a.data, dev)) as ex:
        done = list(ex.map(_job, jobs))
    os.makedirs(a.out, exist_ok=True)
    E0, E1 = np.zeros((len(w), len(fl.HORIZONS))), np.zeros((a.seeds, len(w), len(fl.HORIZONS)))
    for f, s, res, te, e0, e1 in done:
        if f < 0:
            res.save(os.path.join(a.out, f'residual_{a.base}.npz'))
        else:
            E0[te], E1[s][te] = e0, e1
    print(f'cross-validated RMS speed error [m/s] after {fl.HORIZONS} s')
    print(f'{a.base:8s}', ' '.join(f'{x:.4f}' for x in np.sqrt(E0.mean(0))))
    for s in range(a.seeds):
        print(f'+NN s{s}  ', ' '.join(f'{x:.4f}' for x in np.sqrt(E1[s].mean(0))))
    # per run: a real gain shows up on most runs, not on one
    k = fl.HORIZONS.index(0.2)
    runs = [r for r in np.unique(w.run) if (w.run == r).sum() > 100]
    gain = [1 - np.sqrt(E1[:, w.run == r, k].mean() / E0[w.run == r, k].mean()) for r in runs]
    print(f'at 0.2 s the network helps on {sum(g > 0 for g in gain)} of {len(runs)} runs; '
          f'median change {-100 * np.median(gain):+.1f} %')
    json.dump(dict(base=a.base, horizons=fl.HORIZONS, base_rms=np.sqrt(E0.mean(0)).tolist(),
                   nn_rms=np.sqrt(E1.mean(1)).tolist(), gain_per_run={w.names[r]: float(g) for r, g in zip(runs, gain)}),
              open(os.path.join(a.out, 'residual.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
