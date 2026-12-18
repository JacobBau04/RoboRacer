"""Joint filter: state estimators 1A / 1C with any speed model (models.py), any yaw model (yaw_models.py) and an
optional residual network, run on hundreds of 3-s pieces of clean driving at once (numpy, batched).

State   [v, z (speed model's internal state, if any), b (acceleration bias, optional), r, beta (tyre model only),
         psi, x, y (dead-reckoned, optional)]
Sensors every sample at its own time stamp: wheel speed -> v, gyro -> r. Nothing measures psi, x, y here: they are
used for the heading and position checks (in the car, the particle filter corrects them).
Inputs  /drive speed and steering, zero-order hold, each delayed by its model's delay.
Predict Euler, SUB sub-steps per sensor interval, Jacobian by central differences (works for any model, network too).

Three kinds of run:
  score    innovations (next sample) + predictions AHEAD 60 / 100 / 200 ms with the commands known at that moment held
           (as a live filter must), and with the commands that were really sent (what the model could do if it knew them)
  tune     innovations only, many noise settings side by side: maximum likelihood picks each method's noise
  dropout  wheel speed and gyro lost for 0.1 / 0.25 / 0.5 / 1 s (commands keep coming): error at the end of the gap
"""
import itertools
import os

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np                                            # noqa: E402

import data                                                   # noqa: E402
from models import LADDER, Spec, clip, lower, upper           # noqa: E402
from yaw_models import YAW, beta_start                        # noqa: E402

SUB = 2
BURN, KEEP = 25, 125                                          # wheel samples per piece: warm-up, scored
AHEAD = (0.06, 0.1, 0.2)
H_AH = 0.005
N_AH = int(round(AHEAD[-1] / H_AH))
DROPS = (0.1, 0.25, 0.5, 1.0)
EPS = 1e-4
LAG1, LAG2, ULAG = 0.04, 0.08, 0.08                           # command history for the network [s]


def rhs_gym(p, v, z, u, w, steer):
    """f1tenth_gym's speed controller (reference/shadow_accel.gym_accel, v > 0): filter 1C as it is in the repo."""
    a_max, v_max, v_min, v_sw = 9.51, 20.0, -5.0, 7.319
    e = u - v
    up = (e > 0) * 1.0
    kp = up * 10 * a_max / v_max + (1 - up) * 10 * a_max / (-v_min)
    return clip(kp * e, -a_max, a_max * lower(v_sw / upper(v, 0.1), 1.0)), None


SPEED = dict(LADDER, gym=Spec(rhs_gym, {}, note="the simulator's speed controller (1C as it is in the repo)"))


def _xp(x):
    if type(x).__module__.startswith('torch'):
        import torch
        return torch
    return np


class Model:
    """speed model + yaw model (+ bias state) (+ residual network). residual(v, u, r, d, a, dr, inp) -> (dv, dr)."""

    def __init__(self, speed, p, yaw, q, bias=False, pose=True, residual=None, name='', cur=None):
        self.name, self.speed, self.yaw, self.p, self.q = name, speed, yaw, dict(p), dict(q)
        self.s, self.y, self.bias, self.pose, self.residual = SPEED[speed], YAW[yaw], bias, pose, residual
        self.cur = cur                                        # motor current as a sensor: I = alpha a + beta v + gamma
        names = ['v'] + (['z'] if self.s.z0 else []) + (['b'] if bias else []) + ['r'] + \
            (['beta'] if self.y.beta else []) + (['psi', 'x', 'y'] if pose else [])
        self.names, self.i, self.n = names, {k: j for j, k in enumerate(names)}, len(names)
        self.td_s, self.td_y, self.d0 = self.p.get('td', 0.0), self.q.get('td', 0.0), self.q.get('d0', 0.0)

    def with_(self, **kw):
        a = dict(speed=self.speed, p=self.p, yaw=self.yaw, q=self.q, bias=self.bias, pose=self.pose,
                 residual=self.residual, name=self.name, cur=self.cur)
        return Model(**{**a, **kw})

    def deriv(self, X, inp, residual='own'):
        xp = _xp(X)
        g = lambda k: X[..., self.i[k]]                       # noqa: E731
        v, r = g('v'), g('r')
        z = g('z') if 'z' in self.i else None
        a, dz = self.s.rhs(self.p, v, z, inp['u'], r, inp['d'])
        a = a + 0 * v
        if self.bias:
            a = a + g('b')
        beta = g('beta') if 'beta' in self.i else None
        dr, db = self.y.rhs(self.q, r, beta, v, a, inp['d'])
        dr = dr + 0 * v
        res = self.residual if residual == 'own' else residual
        if res is not None:
            rv, rr = res(v, inp['u'], r, inp['d'], a, dr, inp)
            a, dr = a + rv, dr + rr
        out = [a]
        if z is not None:
            out.append(dz + 0 * v)
        if self.bias:
            out.append(0 * v)
        out.append(dr)
        if beta is not None:
            out.append(db + 0 * v)
        if self.pose:
            psi = g('psi')
            out += [r, v * xp.cos(psi), v * xp.sin(psi)]
        return xp.stack(out, -1)

    def x0(self, v, r):
        """Start state from the first wheel speed and gyro sample."""
        X = np.zeros(v.shape + (self.n,))
        X[..., self.i['v']], X[..., self.i['r']] = v, r
        if self.s.z0 == 'speed':
            X[..., self.i['z']] = v
        if 'beta' in self.i:
            X[..., self.i['beta']] = beta_start(self.q, r, v)
        return X

    def p0(self):
        d = dict(v=0.01, z=1.0, b=0.25, r=0.01, beta=1e-3, psi=1e-6, x=1e-6, y=1e-6)
        return np.diag([d[k] for k in self.names])

    def inputs(self, d, t, now=None, hist=None):
        """Inputs at times t (pieces x ...). now: commands sent after it are unknown (held at the last one)."""
        cap = (lambda x: x) if now is None else (lambda x: np.minimum(x, now))     # noqa: E731
        out = dict(u=d.look('drive', 1, cap(t - self.td_s)), d=d.look('drive', 2, cap(t - self.td_y)) + self.d0)
        if hist is None:
            hist = self.residual is not None
        if hist:
            out.update(d1=d.look('drive', 2, cap(t - self.td_y - LAG1)) + self.d0,
                       d2=d.look('drive', 2, cap(t - self.td_y - LAG2)) + self.d0,
                       u2=d.look('drive', 1, cap(t - self.td_s - ULAG)),
                       vb=d.look('vesc', 1, t if now is None else np.minimum(t, now)))
        return out


class EvPieces:
    """Clean driving cut into pieces of BURN + KEEP wheel samples, with every gyro sample in between, in time order.
    T, E, Y: (pieces, events) time, kind (0 wheel, 1 gyro, 2 motor current if current=True, -1 padding), value;
    WI: wheel sample number (-1 if not). The pieces are the same with or without the current samples."""

    def __init__(self, data_dir=None, runs=(), every=KEEP, current=False):
        self.runs, self.names, T, E, Y, src = [], [], [], [], [], []
        for name in runs:
            r = data.load_run(data_dir, name)
            w, g, n = r['wheel'], r['gyro'], BURN + KEEP
            bad = np.r_[0, np.cumsum(~r['ok_m'])]
            at = lambda t: np.clip(((t - r['ok_t'][0]) / data.DT).astype(int), 0, len(r['ok_m']))   # noqa: B023,E731
            i = np.arange(0, len(w) - n - 20, every)
            if not len(i):
                continue
            ok = (bad[at(w[i + n, 0] + 0.25)] == bad[at(w[i, 0] - 0.3)]) & (w[i, 0] > r['ok_t'][0] + 0.4)
            ok &= np.array([w[k:k + n, 1].min() > 0.5 and np.diff(w[k:k + n, 0]).max() < 0.1 for k in i])
            i = i[ok]
            if not len(i):
                continue
            self.runs.append(r)
            self.names.append(name)
            for k in i:
                tw = w[k:k + n]
                gg = g[(g[:, 0] >= tw[0, 0]) & (g[:, 0] <= tw[-1, 0])]
                ev = [np.column_stack([tw[:, 0], np.zeros(n), tw[:, 1]]),
                      np.column_stack([gg[:, 0], np.ones(len(gg)), gg[:, 1]])]
                if current:
                    vv = r['vesc'][(r['vesc'][:, 0] > tw[0, 0]) & (r['vesc'][:, 0] <= tw[-1, 0])]
                    ev.append(np.column_stack([vv[:, 0], np.full(len(vv), 2.0), vv[:, 2]]))
                ev = np.concatenate(ev)
                ev = ev[np.lexsort((ev[:, 1], ev[:, 0]))]
                T.append(ev[:, 0])
                E.append(ev[:, 1])
                Y.append(ev[:, 2])
                src.append(len(self.runs) - 1)
        if not T:
            return
        N = max(len(x) for x in T)
        pad = lambda x, v: np.array([np.r_[a, np.full(N - len(a), v if v is not None else a[-1])] for a in x])  # noqa
        self.T, self.E, self.Y = pad(T, None), pad(E, -1).astype(int), pad(Y, 0.0)
        self.src = np.array(src)
        self.WI = np.where(self.E == 0, np.cumsum(self.E == 0, 1) - 1, -1)

    @property
    def run_names(self):
        return np.array([self.names[s] for s in self.src])

    def take(self, idx):
        s = object.__new__(EvPieces)
        s.runs, s.names = self.runs, self.names
        s.T, s.E, s.Y, s.src, s.WI = self.T[idx], self.E[idx], self.Y[idx], self.src[idx], self.WI[idx]
        return s

    def look(self, what, col, t):
        """Zero-order hold of a run's stream at times t, rows = pieces."""
        key = 'gyro' if what == 'gyro' else what
        out = np.empty(t.shape)
        for k in np.unique(self.src):
            m = self.src == k
            out[m] = data.hold(self.runs[k][key], t[m], col)
        return out

    def interp(self, what, t):
        out = np.empty(t.shape)
        for k in np.unique(self.src):
            m = self.src == k
            a = self.runs[k][what]
            out[m] = np.interp(t[m], a[:, 0], a[:, 1])
        return out


def _noise(m, noise):
    """(H, n) process noise per second and the two measurement variances, from a dict of equal-length lists."""
    H = len(noise['sigma_v'])
    d = dict(v='q_v', z='q_z', b='q_b', r='q_r', beta='q_beta')
    Q = np.full((H, m.n), 1e-6)
    for k, j in m.i.items():
        if k in d:
            Q[:, j] = noise.get(d[k], [1e-6] * H)
    return Q, np.square(noise['sigma_v']), np.square(noise['sigma_w'])


def predict(m, X, P, h, inp, Q):
    """One Euler step of length h (pieces,) for states X (H, pieces, n), covariances P (H, pieces, n, n)."""
    n = m.n
    E = np.eye(n) * EPS
    Xs = np.concatenate([X[None], X[None] + E[:, None, None, :], X[None] - E[:, None, None, :]])
    F = m.deriv(Xs, inp)
    J = np.moveaxis((F[1:n + 1] - F[n + 1:]) / (2 * EPS), 0, -1)      # (H, pieces, out, in)
    A = np.eye(n) + h[None, :, None, None] * J
    X = X + h[None, :, None] * F[0]
    P = A @ P @ np.swapaxes(A, -1, -2) + Q[:, None, None, :] * np.eye(n) * h[None, :, None, None]
    return X, P


def run(m, d, noise, mode='score'):
    """mode: 'score' | 'tune' | 'dropout'. noise: dict of lists (one entry per setting; 'score' / 'dropout': one)."""
    Np, N = d.T.shape
    Q, Rv, Rw = _noise(m, noise)
    Ri = np.square(noise.get('sigma_i', [4.0] * len(Rv)))
    Hn = len(Rv)
    T, E, Y = d.T, d.E, d.Y
    h = np.diff(T, axis=1) / SUB
    ts = T[:, :-1, None] + h[..., None] * np.arange(SUB)
    inp = m.inputs(d, ts)
    X = np.broadcast_to(m.x0(Y[:, 0], d.look('gyro', 1, T[:, 0])), (Hn, Np, m.n)).copy()
    P = np.broadcast_to(m.p0(), (Hn, Np, m.n, m.n)).copy()
    iv, ir = m.i['v'], m.i['r']
    rec = (np.maximum.accumulate(d.WI, 1) >= BURN) & (E >= 0)
    nu = np.full((Hn, Np, N), np.nan)
    S = np.full((Hn, Np, N), np.nan)
    keep = mode in ('score', 'post')
    Xpost = np.zeros((Np, N, m.n)) if keep else None
    if mode == 'dropout':
        D = np.array(DROPS)[np.arange(Np) % len(DROPS)]
        kg = np.argmax(d.WI == BURN + 10, 1)
        tg = T[np.arange(Np), kg]
        gap = (T > tg[:, None]) & (T <= (tg + D)[:, None])
        ke = np.argmax(T > (tg + D)[:, None], 1)
        Xe, Pe = np.zeros((Np, m.n)), np.zeros((Np, m.n, m.n))
        pose = [m.i[k] for k in ('psi', 'x', 'y')]
    for k in range(1, N):
        for j in range(SUB):
            X, P = predict(m, X, P, h[:, k - 1], {q: x[:, k - 1, j] for q, x in inp.items()}, Q)
        ok = E[:, k] >= 0
        if mode == 'dropout':
            sel = ke == k
            Xe[sel], Pe[sel] = X[0, sel], P[0, sel]
            ok &= ~gap[:, k]
        gy, cu = E[:, k] == 1, E[:, k] == 2
        PH = np.where(gy[None, :, None], P[..., :, ir], P[..., :, iv])
        s = np.where(gy[None], P[..., ir, ir] + Rw[:, None], P[..., iv, iv] + Rv[:, None])
        e = Y[:, k][None] - np.where(gy[None], X[..., ir], X[..., iv])
        if m.cur is None:
            ok &= ~cu
        elif cu.any():                                        # motor current: h(x) = alpha dv/dt + beta v + gamma
            n = m.n
            Ee = np.eye(n) * EPS
            Xs = np.concatenate([X[None], X[None] + Ee[:, None, None, :], X[None] - Ee[:, None, None, :]])
            F = m.deriv(Xs, {q: x[:, k - 1, SUB - 1] for q, x in inp.items()})
            hI = m.cur['alpha'] * F[..., iv] + m.cur['beta'] * Xs[..., iv] + m.cur['gamma']
            Hc = np.moveaxis((hI[1:n + 1] - hI[n + 1:]) / (2 * EPS), 0, -1)        # (H, pieces, n)
            PHc = np.einsum('hpij,hpj->hpi', P, Hc)
            sc = np.einsum('hpi,hpi->hp', Hc, PHc) + Ri[:, None]
            PH = np.where(cu[None, :, None], PHc, PH)
            s = np.where(cu[None], sc, s)
            e = np.where(cu[None], Y[:, k][None] - hI[0], e)
        K = PH / s[..., None] * ok[None, :, None]
        X = X + K * e[..., None]
        P = P - K[..., :, None] * PH[..., None, :]
        P = 0.5 * (P + np.swapaxes(P, -1, -2))
        if mode == 'dropout':
            sel = kg == k                                     # gap starts: heading and position from here
            Xs = X[:, sel]
            Xs[..., pose] = 0.0
            X[:, sel] = Xs
            Ps = P[:, sel]
            Ps[..., pose, :] = 0.0
            Ps[..., :, pose] = 0.0
            P[:, sel] = Ps
        r_ = rec[:, k] & ok
        nu[:, r_, k], S[:, r_, k] = e[:, r_], s[:, r_]
        if keep:
            Xpost[:, k] = X[0]
    out = dict(nu=nu, S=S, kind=E)
    if mode == 'post':
        out['post'] = Xpost
    if mode == 'score':
        out['ahead'] = ahead(m, d, Xpost)
    if mode == 'dropout':
        out['dropout'] = dropout_errors(m, d, Xe, Pe, T[np.arange(Np), ke], tg, D)
    return out


def truth_ahead(d, t0, hor):
    """Wheel speed, gyro, integrated heading and dead-reckoned position (start frame) at t0 + hor, from the sensors."""
    tt = t0[..., None] + H_AH * np.arange(int(round(max(hor) / H_AH)) + 1)
    V, W = d.interp('wheel', tt), d.interp('gyro', tt)
    psi = np.concatenate([np.zeros(tt.shape[:-1] + (1,)), np.cumsum(0.5 * (W[..., 1:] + W[..., :-1]) * H_AH, -1)], -1)
    vx, vy = V * np.cos(psi), V * np.sin(psi)
    x = np.concatenate([np.zeros(tt.shape[:-1] + (1,)), np.cumsum(0.5 * (vx[..., 1:] + vx[..., :-1]) * H_AH, -1)], -1)
    y = np.concatenate([np.zeros(tt.shape[:-1] + (1,)), np.cumsum(0.5 * (vy[..., 1:] + vy[..., :-1]) * H_AH, -1)], -1)
    c = [int(round(x_ / H_AH)) for x_ in hor]
    return dict(v=V[..., c], r=W[..., c], psi=psi[..., c], x=x[..., c], y=y[..., c], rmax=np.abs(W).max(-1))


def simulate(m, d, X0, t0, rows, held=True, n=N_AH, h=H_AH):
    """Open-loop prediction from states X0 (k, n) at times t0 (k,), pieces `rows` (k,). Returns states at each step."""
    sub = d.take(rows)
    tt = t0[:, None] + h * np.arange(n)
    inp = m.inputs(sub, tt, now=t0[:, None] if held else None)
    X, out = X0.copy(), []
    hh = np.full(len(t0), h)
    for k in range(n):
        F = m.deriv(X, {q: x[:, k] for q, x in inp.items()})
        X = X + hh[:, None] * F
        out.append(X)
    return np.stack(out, 1)


def ahead(m, d, Xpost):
    """Prediction errors from every 5th wheel sample after the warm-up (pieces, starts, horizons)."""
    Np, N = d.T.shape
    st = (d.WI >= BURN) & ((d.WI - BURN) % 5 == 0)
    rows, cols = np.nonzero(st)
    t0 = d.T[rows, cols]
    X0 = Xpost[rows, cols].copy()
    X0[:, [m.i['psi'], m.i['x'], m.i['y']]] = 0.0
    tr = truth_ahead(d.take(rows), t0, AHEAD)
    c = [int(round(x / H_AH)) - 1 for x in AHEAD]
    res = dict(rows=rows, t0=t0, rmax=tr['rmax'], r0=Xpost[rows, cols, m.i['r']], v0=Xpost[rows, cols, m.i['v']])
    for held in (True, False):
        Z = simulate(m, d, X0, t0, rows, held)[:, c]
        g = lambda k: Z[..., m.i[k]]                          # noqa: E731
        k = 'held' if held else 'known'
        res[k] = dict(v=g('v') - tr['v'], r=g('r') - tr['r'], psi=g('psi') - tr['psi'],
                      pos=np.hypot(g('x') - tr['x'], g('y') - tr['y']),
                      lat=-np.sin(tr['psi']) * (g('x') - tr['x']) + np.cos(tr['psi']) * (g('y') - tr['y']))
    return res


def dropout_errors(m, d, Xe, Pe, te, tg, D):
    tt = tg[:, None] + np.linspace(0, 1, 201)[None] * (te - tg)[:, None]
    V, W = d.interp('wheel', tt), d.interp('gyro', tt)
    dt = (te - tg)[:, None] / 200
    psi = np.concatenate([np.zeros((len(tg), 1)), np.cumsum(0.5 * (W[:, 1:] + W[:, :-1]) * dt, 1)], 1)
    vx, vy = V * np.cos(psi), V * np.sin(psi)
    x, y = (np.sum(0.5 * (a[:, 1:] + a[:, :-1]) * dt, 1) for a in (vx, vy))
    e = np.column_stack([Xe[:, m.i['v']] - V[:, -1], Xe[:, m.i['r']] - W[:, -1], Xe[:, m.i['psi']] - psi[:, -1]])
    j = [m.i['v'], m.i['r'], m.i['psi']]
    Ps = Pe[:, j][:, :, j]
    nees = np.einsum('ni,nij,nj->n', e, np.linalg.inv(Ps + 1e-12 * np.eye(3)), e)
    return dict(D=D, v=e[:, 0], r=e[:, 1], psi=e[:, 2], pos=np.hypot(Xe[:, m.i['x']] - x, Xe[:, m.i['y']] - y),
                nees=nees, rows=np.arange(len(D)))


def nll(nu, S):
    return 0.5 * (np.log(2 * np.pi * S) + nu ** 2 / S)


# ------------------------------------------------------------------------------------------------- noise tuning
SIGMA_V = (0.00025, 0.0005, 0.001, 0.002, 0.004, 0.008)
Q_V = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3)
Q_Z = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
Q_B = (0.003, 0.01, 0.03, 0.1, 0.3)
SIGMA_W = (0.0025, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08)
Q_R = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
Q_BETA = (1e-4, 1e-3, 1e-2)
SIGMA_I = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
DEFAULT = dict(sigma_v=0.002, q_v=0.01, q_z=3.0, q_b=0.03, sigma_w=0.03, q_r=1.0, q_beta=1e-3, sigma_i=4.0)


def tune(m, d, n=160, base=None, parts=('speed', 'yaw'), local=False):
    """Maximum-likelihood noise: speed settings first (scored on wheel innovations), then yaw settings (gyro).
    local=True: a 3 x 3 x 3 grid around `base` (x 1/3, 1, 3) instead of the full grids, for the slow network filters."""
    idx = np.unique(np.linspace(0, len(d.T) - 1, n).astype(int))
    sub = d.take(idx)
    mm = m.with_(pose=False)
    best = dict(DEFAULT, **(base or {}))
    if local:
        g3 = lambda k, f=3.0: (best[k] / f, best[k], best[k] * f)            # noqa: E731
        grids = dict(speed=(0, dict(q_v=g3('q_v'), q_z=g3('q_z') if 'z' in mm.i else (best['q_z'],),
                                    q_b=g3('q_b') if mm.bias else (best['q_b'],))),
                     yaw=(1, dict(sigma_w=g3('sigma_w', 2.0), q_r=g3('q_r'),
                                  q_beta=g3('q_beta', 10.0) if 'beta' in mm.i else (best['q_beta'],))))
    else:
        grids = dict(speed=(0, dict(sigma_v=SIGMA_V, q_v=Q_V, q_z=Q_Z if 'z' in mm.i else (best['q_z'],),
                                    q_b=Q_B if mm.bias else (best['q_b'],))),
                     yaw=(1, dict(sigma_w=SIGMA_W, q_r=Q_R, q_beta=Q_BETA if 'beta' in mm.i else (best['q_beta'],))),
                     current=(2, dict(sigma_i=SIGMA_I)))
    for kind, grid in (grids[p] for p in parts):
        keys = list(grid)
        combos = list(itertools.product(*[grid[k] for k in keys]))
        noise = {k: [best[k]] * len(combos) for k in best}
        for j, k in enumerate(keys):
            noise[k] = [c[j] for c in combos]
        o = run(mm, sub, noise, 'tune')
        L = np.where(o['kind'][None] == kind, nll(o['nu'], o['S']), np.nan)
        score = np.nanmean(L.reshape(len(combos), -1), 1)
        b = combos[int(np.nanargmin(score))]
        best.update(dict(zip(keys, b)))
    return best


def summary(o, which='held'):
    """RMS numbers from a 'score' run (one noise setting)."""
    nu, S, kind = o['nu'][0], o['S'][0], o['kind']
    a = o['ahead'][which]
    corner = o['ahead']['rmax'] > 1.0
    out = {}
    for k, name in ((0, 'v'), (1, 'r')):
        m = (kind == k) & np.isfinite(nu)
        out[f'innov_{name}'] = float(np.sqrt(np.mean(nu[m] ** 2)))
        out[f'nis_{name}'] = float(np.mean(nu[m] ** 2 / S[m]))
        out[f'nll_{name}'] = float(np.mean(nll(nu[m], S[m])))
    for j, hz in enumerate(AHEAD):
        ms = int(round(1000 * hz))
        out[f'v{ms}'] = float(np.sqrt(np.mean(a['v'][:, j] ** 2)))
        out[f'r{ms}'] = float(np.sqrt(np.mean(a['r'][:, j] ** 2)))
        out[f'psi{ms}'] = float(np.rad2deg(np.sqrt(np.mean(a['psi'][:, j] ** 2))))
        out[f'psi{ms}_c'] = float(np.rad2deg(np.sqrt(np.mean(a['psi'][corner, j] ** 2))))
        out[f'pos{ms}'] = float(np.sqrt(np.mean(a['pos'][:, j] ** 2)))
        out[f'lat{ms}_c'] = float(np.sqrt(np.mean(a['lat'][corner, j] ** 2)))
    return out
