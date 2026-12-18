"""Stage 3: a residual network inside the filter, with two outputs (added acceleration, added yaw acceleration).

    python nn2.py --data <data> [--bases ...] [--seeds 3] [--jobs 6]

    dv/dt = speed model + MAX_V tanh(net)[0]          dr/dt = yaw model + MAX_R tanh(net)[1]

Kept from residual_nn.py and from Jacob's residual_dynamics study, and why:
- zero start: the last layer starts at zero, so training starts exactly at the physics and moves only if it pays off;
- bounded output: off the training data the filter falls back to the physics;
- trained through the simulation (0.3 s ahead), never on differentiated wheel speed or gyro (mostly noise);
- command history and battery voltage as inputs (Jacob's study): steering rate, the trend of the speed command, and
  the battery, which sets the motor's top speed;
- split by whole runs, early stopping on held-out runs, several seeds.
New, and why:
- a second output for the yaw rate: grip effects live there (brief, stage 3.3);
- trained the way it is used: every rollout starts from the FILTER's own estimate, and in half of them the commands are
  held at the last known value, as when the filter predicts ahead (brief, stage 3.4 / VM finding 4);
- tanh, not ReLU: the filter differentiates the network for its Jacobian at every step; tanh is smooth.
Writes results/nn/<base>_<fold>_s<seed>.npz (numpy only to use) and results/nn2.json (simulated, cross-validated).
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
import numpy as np                                            # noqa: E402

import compare as C                                           # noqa: E402
import data                                                   # noqa: E402
import jf                                                     # noqa: E402

FEATS = ('v', 'u - v', 'r', 'd', 'v r', 'a base', 'dr base', 'd - d(-40 ms)', 'd - d(-80 ms)', 'u - u(-80 ms)', 'vbat')
HOR = (0.02, 0.06, 0.1, 0.2, 0.3)
H = 0.005
NST = int(round(HOR[-1] / H))
HIDDEN, BATCH, EPOCHS, PATIENCE, LR, PENALTY = 32, 512, 30, 5, 3e-3, 1e-3
KEYS = ('u', 'd', 'd1', 'd2', 'u2', 'vb')


def features(v, u, r, d, a, dr, inp, xp):
    parts = [v, u - v, r, d, v * r, a, dr, d - inp['d1'], d - inp['d2'], u - inp['u2'], inp['vb']]
    parts = np.broadcast_arrays(*parts) if xp is np else xp.broadcast_tensors(*parts)
    return xp.stack(parts, -1)


class Residual:
    """The trained network in numpy: residual(v, u, r, d, a, dr, inp) -> (added dv/dt, added dr/dt)."""

    def __init__(self, mean, std, layers, max_v, max_r, base=''):
        self.mean, self.std, self.layers, self.max_v, self.max_r, self.base = mean, std, layers, max_v, max_r, base

    def __call__(self, v, u, r, d, a, dr, inp):
        x = (features(v, u, r, d, a, dr, inp, np) - self.mean) / self.std
        for W, b in self.layers[:-1]:
            x = np.tanh(x @ W.T + b)
        W, b = self.layers[-1]
        o = np.tanh(x @ W.T + b)
        return self.max_v * o[..., 0], self.max_r * o[..., 1]

    def save(self, path):
        np.savez(path, mean=self.mean, std=self.std, max_v=self.max_v, max_r=self.max_r, base=self.base,
                 **{f'{k}{i}': x for i, l in enumerate(self.layers) for k, x in zip('Wb', l)})

    @staticmethod
    def load(path):
        z = np.load(path)
        n = sum(k.startswith('W') for k in z.files)
        return Residual(z['mean'], z['std'], [(z[f'W{i}'], z[f'b{i}']) for i in range(n)], float(z['max_v']),
                        float(z['max_r']), str(z['base']))


def base_method(key):
    speed, yaw = key.split('-')
    W, B = C.winner()
    return C.Method(key, speed, yaw, bias=B and speed == W)


def base_noise(key):
    speed, yaw = key.split('-')
    W, B = C.winner()
    lad, yw = C.load('jf_ladder.json'), C.load('jf_yaw.json')
    n = dict(lad[speed + (' + bias' if B and speed == W else '')]['noise'])
    n.update({k: v for k, v in yw[yaw]['noise'].items() if k in ('sigma_w', 'q_r', 'q_beta')})
    return n


def bounds(key):
    speed, yaw = key.split('-')
    return (6.0 if speed == 'CA' else 2.0), (60.0 if yaw == 'hold' else 10.0)


def starts(m, d, noise, rng, every=5):
    """Rollout starts from the base filter's own estimates: every 5th (10th) wheel sample after the warm-up."""
    o = jf.run(m, d, {k: [x] for k, x in noise.items()}, 'post')
    rows, cols = np.nonzero((d.WI >= jf.BURN) & ((d.WI - jf.BURN) % every == 0))
    X0 = o['post'][rows, cols].copy()
    X0[:, [m.i['psi'], m.i['x'], m.i['y']]] = 0.0
    t0 = d.T[rows, cols]
    sub = d.take(rows)
    tt = t0[:, None] + H * np.arange(NST)
    known = m.inputs(sub, tt, hist=True)
    held = m.inputs(sub, tt, now=t0[:, None], hist=True)
    tr = jf.truth_ahead(sub, t0, HOR)
    flag = rng.random(len(t0)) < 0.5
    return dict(X0=X0, t0=t0, rows=rows, run=d.src[rows], flag=flag,
                known={k: known[k] for k in KEYS}, held={k: held[k] for k in KEYS},
                Y=np.stack([tr['v'], tr['r'], tr['psi']], 1))


def _mix(S):
    return {k: np.where(S['flag'][:, None], S['held'][k], S['known'][k]) for k in KEYS}


def rollout_np(m, X0, I, res=None):
    """numpy rollout, (n, 3 channels, horizons). res=None: the base model alone."""
    X, out = X0.copy(), []
    cols = {int(round(h / H)) for h in HOR}
    mm = m.with_(residual=res)
    for k in range(NST):
        X = X + H * mm.deriv(X, {q: x[:, k] for q, x in I.items()})
        if k + 1 in cols:
            out.append(X[:, [m.i['v'], m.i['r'], m.i['psi']]])
    return np.stack(out, -1)


def train(m, S, val, seed, max_v, max_r):
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32)          # noqa: E731
    spy = []

    def look(v, u, r, d, a, dr, inp):
        spy.append(features(v, u, r, d, a, dr, inp, np))
        return 0 * v, 0 * v
    I0 = _mix(S)
    for k in range(0, NST, 10):
        m.deriv(S['X0'], {q: x[:, k] for q, x in I0.items()}, residual=look)
    Fx = np.concatenate(spy)
    mean, std = Fx.mean(0), Fx.std(0) + 1e-6
    net = torch.nn.Sequential(torch.nn.Linear(len(FEATS), HIDDEN), torch.nn.Tanh(), torch.nn.Linear(HIDDEN, HIDDEN),
                              torch.nn.Tanh(), torch.nn.Linear(HIDDEN, 2))
    torch.nn.init.zeros_(net[-1].weight)
    torch.nn.init.zeros_(net[-1].bias)
    mt, st = T(mean), T(std)
    pen = []

    def netfn(v, u, r, d, a, dr, inp):
        o = torch.tanh(net((features(v, u, r, d, a, dr, inp, torch) - mt) / st))
        pen.append((o ** 2).mean())
        return max_v * o[:, 0], max_r * o[:, 1]
    cols = {int(round(h / H)) for h in HOR}
    idx = [m.i['v'], m.i['r'], m.i['psi']]

    def pack(S, i):
        I = _mix(S)
        return T(S['X0'][i]), {k: T(I[k][i]) for k in KEYS}, T(S['Y'][i])

    def roll(X, I):
        out = []
        for k in range(NST):
            X = X + H * m.deriv(X, {q: x[:, k] for q, x in I.items()}, residual=netfn)
            if k + 1 in cols:
                out.append(X[:, idx])
        return torch.stack(out, -1)
    tr_i, va_i = np.flatnonzero(~val), np.flatnonzero(val)
    A, B = pack(S, tr_i), pack(S, va_i)
    with torch.no_grad():
        scale = torch.sqrt(((roll(A[0], A[1]) - A[2]) ** 2).mean(0)) + 1e-6       # base model's error: (3, hor)

    def loss(X, I, Y):
        pen.clear()
        e = (roll(X, I) - Y) / scale
        return torch.nn.functional.huber_loss(e, torch.zeros_like(e), delta=1.0) + PENALTY * torch.stack(pen).mean()
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    with torch.no_grad():
        best, keep, bad = float(loss(*B)), {k: x.clone() for k, x in net.state_dict().items()}, 0
    curve = [best]
    for _ in range(EPOCHS):
        for i in torch.randperm(len(tr_i)).split(BATCH):
            opt.zero_grad()
            loss(A[0][i], {k: x[i] for k, x in A[1].items()}, A[2][i]).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        with torch.no_grad():
            now = float(loss(*B))
        curve.append(now)
        if now < best * 0.999:
            best, keep, bad = now, {k: x.clone() for k, x in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    net.load_state_dict(keep)
    L = [(x.weight.detach().numpy().astype(float), x.bias.detach().numpy().astype(float)) for x in net
         if hasattr(x, 'weight')]
    return Residual(mean, std, L, max_v, max_r), curve


_G = {}


def _init(data_dir):
    C._init(data_dir)
    _G.update(C._G)


def _job(a):
    key, f, seed = a
    d, pf = _G['dev'], _G['pfold']
    fold = f if f >= 0 else 'all'
    m = base_method(key).model(fold)
    noise = base_noise(key)
    rng = np.random.default_rng(1000 + seed)
    rows = np.flatnonzero(pf != f) if f >= 0 else np.arange(len(pf))
    S = starts(m, d.take(rows), noise, rng, every=10)
    runs = np.unique(S['run'])
    stop = np.random.default_rng(seed).choice(runs, 3, replace=False)
    res, curve = train(m, S, np.isin(S['run'], stop), seed, *bounds(key))
    res.base = key
    os.makedirs(os.path.join(C.RES, 'nn'), exist_ok=True)
    res.save(os.path.join(C.RES, 'nn', f'{key}_{fold}_s{seed}.npz'))
    out = dict(key=key, fold=f, seed=seed, curve=curve, epochs=len(curve) - 1)
    if f >= 0:                                                # simulated, cross-validated: the scored fold's runs
        te = np.flatnonzero(pf == f)
        Q = starts(m, d.take(te), noise, rng)
        for k in ('held', 'known'):
            e0 = rollout_np(m, Q['X0'], Q[k]) - Q['Y']
            e1 = rollout_np(m, Q['X0'], Q[k], res) - Q['Y']
            out[k] = dict(base=np.mean(e0 ** 2, 0).tolist(), nn=np.mean(e1 ** 2, 0).tolist(), n=len(e0))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True)
    W, _ = C.winner()
    ap.add_argument('--bases', nargs='+', default=[f'{W}-st', f'{W}-kinfit', 'CA-hold', 'CA-st'])
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--jobs', type=int, default=min(6, os.cpu_count() or 1))
    a = ap.parse_args()
    jobs = [(b, f, s) for b in a.bases for s in range(a.seeds) for f in range(data.N_FOLDS)] + \
        [(b, -1, 0) for b in a.bases]
    with ProcessPoolExecutor(a.jobs, initializer=_init, initargs=(a.data,)) as ex:
        done = list(ex.map(_job, jobs))
    rep = C.load('nn2.json', {})
    for b in a.bases:
        r = [x for x in done if x['key'] == b and x['fold'] >= 0]
        summ = {}
        for k in ('held', 'known'):
            per_seed = []
            for s in range(a.seeds):
                rs = [x for x in r if x['seed'] == s]
                n = sum(x[k]['n'] for x in rs)
                base = np.sqrt(sum(np.array(x[k]['base']) * x[k]['n'] for x in rs) / n)
                nn = np.sqrt(sum(np.array(x[k]['nn']) * x[k]['n'] for x in rs) / n)
                per_seed.append(dict(base=base.tolist(), nn=nn.tolist()))
            summ[k] = per_seed
        rep[b] = dict(hor=HOR, channels=('v [m/s]', 'r [rad/s]', 'psi [rad]'), sim=summ,
                      epochs=[x['epochs'] for x in done if x['key'] == b])
        for k in ('held', 'known'):
            p = summ[k][0]
            print(f"{b:10s} {k:5s} simulated, cross-validated (seed 0), at {HOR} s:\n"
                  f"   speed [mm/s] base {np.round(1000 * np.array(p['base'][0]), 1)} -> NN {np.round(1000 * np.array(p['nn'][0]), 1)}\n"
                  f"   heading [deg] base {np.round(np.rad2deg(p['base'][2]), 2)} -> NN {np.round(np.rad2deg(p['nn'][2]), 2)}",
                  flush=True)
    C.save('nn2.json', rep)


if __name__ == '__main__':
    main()
