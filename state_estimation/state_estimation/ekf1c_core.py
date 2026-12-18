"""Estimator 1C, filter logic (no ROS): an event-driven EKF on the model in model_1c.py.
Used by ekf1c_node.py (live), tools/replay_1c.py (offline, from a recorded run) and the tests, so all three run the
same code. It is the joint filter of the 2026-12-17 comparison (jf.py there), rewritten to take one message at a time.

Sensors (each at its own stamp, the noise is the filter's own, tuned by maximum likelihood on the development runs;
the covariances sensor_prep writes are not used):
    wheel speed -> v (sigma_v)          gyro yaw rate -> r (sigma_w)
Inputs: the speed and steering commands the car received, and the battery voltage, kept with their times; each model
    input is looked up at its own delay (zero-order hold).
Predict: Euler in sub-steps (2 per interval between measurements, as in the comparison, and never longer than h_max),
    Jacobian by central differences of the model (works the same with and without the network).
Update: one scalar Kalman update per measurement.

Message timing on a live car:
    measurement newer than the filter            predict to it, then update
    older by at most late_tolerance              update at the filter time (wheel and gyro come on two topics and
                                                 can arrive a few ms out of stamp order)
    older than that                              dropped and counted
    newer by more than reset_gap                 speed, yaw rate and their internal states restart from the sensors;
                                                 the pose (psi, x, y) is kept, so the odometry does not jump
Commands: none yet, or the newest one older than cmd_timeout (the VESC holds a command for up to about 1 s, then stops
    following it): the model's no-command fallback, with the yaw-rate process noise of 1A (q_r_fallback).
"""
import bisect
import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from . import model_1c as m

EPS = 1e-4


@dataclass
class Noise1C:
    """Measurement noise [std] and process noise [variance per second]. Defaults: the maximum-likelihood tuning of
    '1C + NN + tyre' (results/jf_methods_nn.json). sigma_v is the grid's floor: the filter treats wheel speed as
    nearly exact, which the data supported (the VESC reports speed in steps of ~0.2 mm/s)."""
    sigma_v: float = 0.00025
    sigma_w: float = 0.05
    q_v: float = 0.01
    q_z: float = 0.01
    q_b: float = 0.1
    q_r: float = 0.3
    q_beta: float = 0.001
    q_pose: float = 1e-6
    q_r_fallback: float = 1.0          # 1A's tuned value (constant yaw rate), used without commands
    p0: tuple = (0.01, 1.0, 0.25, 0.01, 1e-3, 1e-6, 1e-6, 1e-6)

    def Q(self, fallback=False):
        q = [self.q_v, self.q_z, self.q_b, self.q_r_fallback if fallback else self.q_r, self.q_beta,
             self.q_pose, self.q_pose, self.q_pose]
        return np.diag(q)


@dataclass
class Counters:
    updates: int = 0
    predicts: int = 0
    late: int = 0
    dropped_old: int = 0
    resets: int = 0
    no_command: int = 0                # predict steps run with the no-command fallback
    extra: dict = field(default_factory=dict)


class Stream:
    """Time-stamped values with zero-order-hold lookup. Keeps `keep` seconds (plus one older sample, so every lookup
    inside that span finds the value that was in effect)."""

    def __init__(self, keep=2.0):
        self.keep = float(keep)
        self.t, self.v = deque(), deque()

    def __len__(self):
        return len(self.t)

    def add(self, t, value):
        if self.t and t < self.t[-1]:
            return False
        self.t.append(float(t))
        self.v.append(value)
        while len(self.t) > 2 and self.t[1] <= self.t[-1] - self.keep:
            self.t.popleft()
            self.v.popleft()
        return True

    def clear(self):
        self.t.clear()
        self.v.clear()

    def newest_time(self):
        return self.t[-1] if self.t else None

    def at(self, t):
        """Value in effect at time t: the newest with stamp <= t, else the oldest (as the comparison's data.hold)."""
        i = bisect.bisect_right(self.t, t) - 1
        return self.v[max(i, 0)]

    def time_at(self, t):
        """Stamp of the newest value with stamp <= t, or None."""
        i = bisect.bisect_right(self.t, t) - 1
        return self.t[i] if i >= 0 else None


class Filter1C:

    def __init__(self, params=None, noise=None, net=None, sub=2, h_max=0.01, cmd_timeout=1.0, late_tolerance=0.03,
                 reset_gap=1.0, vbat_default=None):
        self.p = params or m.Params1C()
        self.noise = noise or Noise1C()
        self.net = net
        self.sub, self.h_max = int(sub), float(h_max)
        self.cmd_timeout, self.late_tolerance, self.reset_gap = float(cmd_timeout), float(late_tolerance), float(reset_gap)
        self.Rv, self.Rw = self.noise.sigma_v ** 2, self.noise.sigma_w ** 2
        self.Q, self.Q_fallback = self.noise.Q(False), self.noise.Q(True)
        # battery voltage before the first /sensors/core message: the training mean (the network's neutral input)
        self.vbat_default = float(vbat_default if vbat_default is not None
                                  else (net.mean[-1] if net is not None else 12.3))
        self.cmd = Stream(2.0)              # (speed, steering) as received
        self.vbat = Stream(2.0)
        self.X = None
        self.P = None
        self.t = None
        self.last = {'wheel': None, 'gyro': None}
        self.c = Counters()
        self._E = np.eye(m.N) * EPS

    # ------------------------------------------------------------------ inputs
    def add_command(self, t, speed, steering):
        newest = self.cmd.newest_time()
        if newest is not None and t - newest > self.cmd_timeout:
            self.cmd.clear()                # history from before a long pause would be wrong right after it
        self.cmd.add(t, (float(speed), float(steering)))

    def add_battery(self, t, volts):
        if np.isfinite(volts) and volts > 1.0:
            self.vbat.add(t, float(volts))

    def commands_ok(self, s):
        """True if the car is following commands at time s (one arrived within cmd_timeout before s)."""
        tc = self.cmd.time_at(s)
        return tc is not None and s - tc <= self.cmd_timeout

    def inputs(self, s):
        """Model inputs at time s, or None (no-command fallback)."""
        if not self.commands_ok(s):
            return None
        p = self.p
        ts, ty = s - p.td_speed, s - p.td_steer
        inp = dict(u=self.cmd.at(ts)[0], d=self.cmd.at(ty)[1] + p.d0)
        if self.net is not None:
            inp.update(d1=self.cmd.at(ty - 0.04)[1] + p.d0, d2=self.cmd.at(ty - 0.08)[1] + p.d0,
                       u2=self.cmd.at(ts - 0.08)[0], vb=self.vbat.at(s) if len(self.vbat) else self.vbat_default)
        return inp

    # ------------------------------------------------------------------ filter
    @property
    def ready(self):
        return self.X is not None

    def init(self, t, v, r, keep_pose=True):
        """(Re)start speed, yaw rate and the model's internal states from the sensors; keep the pose if there is one."""
        X = np.zeros(m.N)
        X[m.IV], X[m.IR] = v, r
        X[m.IBETA] = m.beta_start(self.p, r, v)
        P = np.diag(self.noise.p0).astype(float)
        if keep_pose and self.X is not None:
            pose = [m.IPSI, m.IX, m.IY]
            X[pose] = self.X[pose]
            P[np.ix_(pose, pose)] = self.P[np.ix_(pose, pose)]
        self.X, self.P, self.t = X, P, float(t)

    def _step(self, h, s):
        """One Euler step of length h from time s, with the covariance."""
        inp = self.inputs(s)
        ok = inp is not None
        if not ok:
            self.c.no_command += 1
        Xs = np.concatenate([self.X[None], self.X[None] + self._E, self.X[None] - self._E])
        F = m.deriv(Xs, inp, self.p, self.net if ok else None, commands=ok)
        J = ((F[1:m.N + 1] - F[m.N + 1:]) / (2 * EPS)).T          # J[i, j] = d f_i / d x_j
        A = np.eye(m.N) + h * J
        self.X = self.X + h * F[0]
        self.P = A @ self.P @ A.T + (self.Q if ok else self.Q_fallback) * h
        self.c.predicts += 1

    def predict_to(self, t):
        """Advance the filter to time t (no measurement)."""
        dt = t - self.t
        if dt <= 0.0:
            return 0.0
        n = self.sub if dt <= self.sub * self.h_max else int(math.ceil(dt / self.h_max))
        h = dt / n
        t0 = self.t
        for j in range(n):
            self._step(h, t0 + j * h)
        self.t = float(t)
        return dt

    def measure(self, t, sensor, y):
        """Process one measurement. sensor: 'wheel' (speed [m/s]) or 'gyro' (yaw rate [rad/s]).
        Returns a dict for diagnostics, or None (used to start the filter, or dropped)."""
        y = float(y)
        if not np.isfinite(y):
            return None
        self.last[sensor] = y
        if self.X is None:
            if sensor == 'wheel':
                self.init(t, y, self.last['gyro'] or 0.0)
            return None
        dt = t - self.t
        status = 'ok'
        if dt < 0.0:
            if -dt > self.late_tolerance:
                self.c.dropped_old += 1
                return None
            self.c.late += 1
            status = 'late'
        elif dt > self.reset_gap:
            self.c.resets += 1
            self.init(t, self.last['wheel'] if self.last['wheel'] is not None else 0.0, self.last['gyro'] or 0.0)
            return dict(t=t, sensor=sensor, y=y, status='reset', dt=dt)
        else:
            self.predict_to(t)
        i, R = (m.IV, self.Rv) if sensor == 'wheel' else (m.IR, self.Rw)
        S = self.P[i, i] + R
        e = y - self.X[i]
        K = self.P[:, i] / S
        self.X = self.X + K * e
        self.P = self.P - np.outer(K, self.P[i, :])
        self.P = 0.5 * (self.P + self.P.T)
        self.c.updates += 1
        return dict(t=t, sensor=sensor, y=y, innovation=float(e), S=float(S), nis=float(e * e / S), dt=max(dt, 0.0),
                    status=status)

    # ------------------------------------------------------------------ output
    def pose(self):
        """(x, y, heading in [-pi, pi)) in the odom frame (rear axle)."""
        return float(self.X[m.IX]), float(self.X[m.IY]), float(m.wrap(self.X[m.IPSI]))
