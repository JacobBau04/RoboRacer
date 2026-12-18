"""Filter 1C with any model from models.py: the filter as it would run on the car, and its replay on a recorded run.

State [x, y, theta, v, omega] as in the repo's student_ekf.py, plus the model's internal state z if it has one
(for M6 / M7 z is the acceleration: wheel-speed updates then correct it, like ax in filter 1A).
Dynamics: x, y, theta, omega exactly as 1C (bicycle yaw target v tan(steer) / L, time constant tau); v and z from the
model. With the sim's speed controller as the model it reproduces the repo's ShadowFilterAccel (test_pack.py).
Sensors: wheel speed -> v, gyro -> omega, every sample in time order. Inputs: /drive speed and steering, held.

This is the slow, complete version (about 1 s per minute of driving). ekf_score.py scores many models and noise
settings quickly on the speed part alone; test_pack.py checks that the two agree.
"""
import math

import numpy as np

import data
from models import Spec

AHEAD = (0.06, 0.1, 0.2)
SIGMA_V, SIGMA_W = 0.025, 0.03                                # the car's prep.yaml


class Filter1C:
    def __init__(self, spec: Spec, p, q_v, q_w=0.3, q_z=4.0, L=0.324, tau=0.1, residual=None, max_step=0.01,
                 sigma_v=SIGMA_V):
        """residual(v, u, w, steer, a) -> added acceleration, for arrays (the neural network, stage 3)."""
        self.spec, self.p, self.residual = spec, p, residual
        self.L, self.tau, self.max_step, self.sigma_v = L, tau, max_step, sigma_v
        self.n = 5 + (spec.z0 is not None)
        self.Q = np.diag([1e-6, 1e-6, 1e-6, q_v, q_w, q_z][:self.n])
        self.mu = self.S = self.t = None
        self.cmd_t, self.cmd = [], []                         # (speed, steering) history

    def command(self, t, speed, steer):
        self.cmd_t.append(t)
        self.cmd.append((speed, steer))
        if len(self.cmd_t) > 400:
            del self.cmd_t[:200], self.cmd[:200]

    def cmd_at(self, t):
        i = np.searchsorted(self.cmd_t, t, side='right') - 1
        return self.cmd[i] if i >= 0 else (float(self.mu[3]), 0.0)

    def reset(self, t, v=0.0, w=0.0):
        self.mu = np.zeros(self.n)
        self.mu[3], self.mu[4] = v, w
        self.S = np.diag([1e-4, 1e-4, 1e-4, 0.01, 0.01, 1.0][:self.n])
        if self.spec.z0 == 'speed':
            self.mu[5] = v
        self.t = t

    def _vz(self, v, w, z, u, steer, h):
        """Next (v, z) for arrays."""
        a, dz = self.spec.rhs(self.p, v, z, u, w, steer)
        if self.residual is not None:
            a = a + self.residual(v, u, w, steer, a)
        return v + h * a, (None if z is None else z + h * dz)

    def step(self, mu, h, t, with_A=True):
        u, _ = self.cmd_at(t - self.p.get('td', 0.0))
        steer = self.cmd_at(t)[1]
        x, y, th, v, w = mu[:5]
        k = h / self.tau
        new = mu.copy()
        new[0], new[1] = x + v * math.cos(th) * h, y + v * math.sin(th) * h
        new[2] = (th + w * h + math.pi) % (2 * math.pi) - math.pi
        new[4] = w + k * (v * math.tan(steer) / self.L - w)
        e = 1e-4                                              # central differences in v, w, z: 6 extra evaluations
        dv = np.array([0, e, -e, 0, 0, 0, 0])
        dw = np.array([0, 0, 0, e, -e, 0, 0])
        dz = np.array([0, 0, 0, 0, 0, e, -e])
        has_z = self.n > 5
        nv, nz = self._vz(v + dv, w + dw, mu[5] + dz if has_z else None, u, steer, h)
        new[3] = nv[0]
        if has_z:
            new[5] = nz[0]
        if not with_A:
            return new, None
        A = np.eye(self.n)
        A[0, 2], A[0, 3] = -v * math.sin(th) * h, math.cos(th) * h
        A[1, 2], A[1, 3] = v * math.cos(th) * h, math.sin(th) * h
        A[2, 4] = h
        A[4, 3], A[4, 4] = k * math.tan(steer) / self.L, 1 - k
        cols = ((3, 1), (4, 3)) + (((5, 5),) if has_z else ())
        for c, i in cols:
            A[3, c] = (nv[i] - nv[i + 1]) / (2 * e)
            if has_z:
                A[5, c] = (nz[i] - nz[i + 1]) / (2 * e)
        return new, A

    def predict_to(self, t):
        n = max(1, int(math.ceil((t - self.t) / self.max_step - 1e-9)))
        h = (t - self.t) / n
        for i in range(n):
            self.mu, A = self.step(self.mu, h, self.t + i * h)
            S = A @ self.S @ A.T + self.Q * h
            self.S = 0.5 * (S + S.T)
        self.t = t

    def ahead(self, horizons, h=0.01):
        """Speed predicted at t + each horizon, without changing the filter (commands held)."""
        mu, out, t = self.mu.copy(), [], self.t
        for i in range(1, int(round(horizons[-1] / h)) + 1):
            mu, _ = self.step(mu, h, t + (i - 1) * h, with_A=False)
            if any(abs(i * h - x) < 1e-6 for x in horizons):
                out.append(mu[3])
        return out

    def measure(self, t, i, y, R):
        """Scalar measurement y of state i. Returns (innovation, S) or None (first sample, or older than the filter)."""
        if self.mu is None or t - self.t > 1.0:
            self.reset(t, **({'v': y} if i == 3 else {'w': y}))
            return None
        if t < self.t:
            return None
        if t > self.t:
            self.predict_to(t)
        nu, s = y - self.mu[i], self.S[i, i] + R
        K = self.S[:, i] / s
        self.mu = self.mu + K * nu
        IK = np.eye(self.n)
        IK[:, i] -= K
        S = IK @ self.S @ IK.T + R * np.outer(K, K)
        self.S = 0.5 * (S + S.T)
        return nu, s


def replay(r, f, t_max=None, every=5):
    """Run filter f over a loaded run. Returns dict: innov (t, nu, S), ahead (t, error per horizon), track (t, v)."""
    w, g, d = r['wheel'], r['gyro'], r['drive']
    ev = np.concatenate([np.column_stack([d[:, 0], np.zeros(len(d)), d[:, 1:3]]),
                         np.column_stack([w[:, 0], np.ones(len(w)), w[:, 1], w[:, 1] * 0]),
                         np.column_stack([g[:, 0], np.full(len(g), 2), g[:, 1], g[:, 1] * 0])])
    ev = ev[np.lexsort((ev[:, 1], ev[:, 0]))]
    ot, om = r['ok_t'], r['ok_m']
    far = data.DT * int(round(AHEAD[-1] / data.DT))
    clean = np.convolve(~om, np.ones(80), 'full')[:len(om)] == 0        # clean for the last 0.8 s ...
    nxt = int(round((far + 0.05) / data.DT))
    clean &= np.r_[np.convolve(~om, np.ones(nxt), 'full')[nxt - 1:][:len(om)] == 0]   # ... and through the horizon
    inn, ah, tr, n = [], [], [], 0
    live = np.interp(ev[:, 0], ot, np.convolve(om, np.ones(200), 'same') > 0) > 0     # skip long idle stretches
    for (t, kind, a, b), go in zip(ev, live):
        if t_max is not None and t > t_max:
            break
        if kind == 0:
            f.command(t, a, b)
            continue
        if not go:
            f.mu = None
            continue
        if kind == 2:
            f.measure(t, 4, a, SIGMA_W ** 2)
            continue
        m = f.measure(t, 3, a, f.sigma_v ** 2 * (4.0 if abs(a) < 0.5 else 1.0))
        k = min(int((t - ot[0]) / data.DT), len(ot) - 1)
        if m is None or not clean[k] or a < 0.5:
            continue
        inn.append((t, *m))
        tr.append((t, f.mu[3]))
        n += 1
        if every and n % every == 0:
            ah.append((t, *[p - np.interp(t + h, w[:, 0], w[:, 1]) for p, h in zip(f.ahead(AHEAD), AHEAD)]))
    return dict(innov=np.array(inn).reshape(-1, 3), ahead=np.array(ah).reshape(-1, 1 + len(AHEAD)),
                track=np.array(tr).reshape(-1, 2))
