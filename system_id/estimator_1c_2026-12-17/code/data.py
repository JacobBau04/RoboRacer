"""Load race-day raw.npz files, clean them, and cut them into prediction windows.

raw.npz arrays (time = bag RECEIVE time in seconds, 0 = first /drive message):
    drive   t, speed [m/s], steering [rad]          /drive, the controller's command, about 12.5 Hz
    wheel   t, vx [m/s]                             /odom, VESC wheel speed, 50 Hz
    imu     t, gyro z [DEG/s]                       50 Hz
    vesc    t, V_in, I_motor, I_in, duty, ERPM, fault   50 Hz (ERPM is negative going forward: gain -4288)
    teleop  t, speed, steering                      joystick; while it is published it OVERRIDES /drive
    pf      t, x, y, yaw, vx, sx, sy, syaw          particle filter, LiDAR pose; vx is copied from /odom
    est     t, x, y, yaw, v                         1A's /state_estimate (rear axle), not in every run

A window starts at a real wheel-speed sample (tau = 0) and lives on a 10 ms grid from -LEAD to +HORIZON.
Everything at tau <= 0 is causal: it only uses samples received by the window start. Commands are held
(zero-order hold), as the VESC holds them.
"""
import os
from dataclasses import dataclass

import numpy as np

DT = 0.01
LEAD = 0.6                # s of history in each window (delays, internal model states)
HORIZON = 0.5             # s of prediction
N_LEAD, N_HOR = int(round(LEAD / DT)), int(round(HORIZON / DT))

# 12-48-42 is an orphan recorder that duplicates 12-49-01 .. 13-29-28: keeping it leaks test data into training.
# 11-50-15 is the yaw-K 0.025 weave run, where the car slid.
# 18-50-35 (added on the laptop, 2026-12-17): full-lock steering at 2-3 m/s gives almost no yaw (gyro / kinematic
# yaw rate 0.04, every other run 0.5-0.65): the steering was not acting (car carried or servo off).
DROP_RUNS = {'2026-12-06_12-48-42', '2026-12-06_11-50-15', '2026-12-06_18-50-35'}
EXCLUDE = {'2026-12-06_12-08-03': [(61.0, 77.0)]}            # wall hit and pin
# Locked: score once, at the very end, with the final choice of model. 19-07-41 is the race itself.
TEST_RUNS = ('2026-12-06_11-26-53', '2026-12-06_16-43-42', '2026-12-06_19-07-41')
N_FOLDS = 4


def list_runs(data_dir):
    return sorted(d for d in os.listdir(data_dir)
                  if os.path.isfile(os.path.join(data_dir, d, 'raw.npz')) and d not in DROP_RUNS)


def split(data_dir):
    """(development runs, test runs). Split by whole run, never by sample."""
    runs = list_runs(data_dir)
    return [r for r in runs if r not in TEST_RUNS], [r for r in runs if r in TEST_RUNS]


def stream_mask(t, ts, gap):
    """True where a message stream with stamps ts is alive (pauses longer than gap end a span)."""
    m = np.zeros(len(t), bool)
    if len(ts):
        br = np.flatnonzero(np.diff(ts) > gap)
        for a, b in zip(np.r_[ts[0], ts[br + 1]], np.r_[ts[br], ts[-1]]):
            m |= (t >= a) & (t <= b + gap)
    return m


def hold(a, t, col):
    """Zero-order hold of a[:, col] at times t."""
    return a[np.clip(np.searchsorted(a[:, 0], t, side='right') - 1, 0, None), col]


def load_run(data_dir, run):
    """Raw arrays plus: gyro in rad/s with the at-rest bias removed, and `ok(t)`, the clean-driving mask."""
    z = np.load(os.path.join(data_dir, run, 'raw.npz'))
    r = {k: z[k] for k in ('drive', 'wheel', 'imu', 'vesc', 'teleop', 'pf', 'initialpose')}
    r['est'] = z['est'] if 'est' in z.files else np.zeros((0, 5))
    r['name'] = run
    w, im = r['wheel'], r['imu']
    for k in ('drive', 'wheel', 'imu', 'vesc'):
        r[k] = r[k][np.argsort(r[k][:, 0], kind='stable')]
    rest = np.abs(np.interp(im[:, 0], w[:, 0], w[:, 1])) < 0.02
    quiet = rest & (np.abs(im[:, 1]) < 5.0)                   # standing still, not being carried
    r['gyro_bias'] = float(np.median(im[quiet, 1])) if quiet.sum() > 50 else 0.0
    r['gyro'] = np.column_stack([im[:, 0], np.deg2rad(im[:, 1] - r['gyro_bias'])])

    bad = [tuple(x) for x in EXCLUDE.get(run, [])]
    hits = im[np.flatnonzero(np.abs(np.diff(im[:, 1])) > 60.0) + 1, 0]      # gyro jump = impact
    bad += [(x - 0.5, x + 2.5) for x in hits]
    ve = r['vesc']
    v_ve = np.interp(ve[:, 0], w[:, 0], w[:, 1])
    bad += [(x - 1.0, x + 1.5) for x in ve[(np.abs(ve[:, 2]) > 35.0) & (v_ve < 1.5), 0]]   # pinned / launch
    t = np.arange(w[0, 0], w[-1, 0], DT)
    ok = stream_mask(t, r['drive'][:, 0], 0.25) & ~stream_mask(t, r['teleop'][:, 0], 0.25)
    for a, b in bad:
        ok &= ~((t >= a) & (t <= b))
    r['ok_t'], r['ok_m'] = t, ok
    return r


@dataclass
class Windows:
    """n windows x k grid columns (column N_LEAD is tau = 0)."""
    V: np.ndarray        # measured wheel speed
    CMD: np.ndarray      # /drive speed
    STEER: np.ndarray    # /drive steering
    W: np.ndarray        # gyro yaw rate [rad/s]
    CUR: np.ndarray      # motor current magnitude with the sign of forward torque [A]
    VIN: np.ndarray      # battery voltage [V]
    run: np.ndarray      # index into names
    t0: np.ndarray
    names: list

    def __len__(self):
        return len(self.t0)

    def take(self, m):
        return Windows(*[getattr(self, k)[m] for k in ('V', 'CMD', 'STEER', 'W', 'CUR', 'VIN', 'run', 't0')], self.names)


def windows(data_dir, runs, every=0.1, min_v=0.5):
    parts, tau = [], (np.arange(N_LEAD + N_HOR + 1) - N_LEAD) * DT
    for k, name in enumerate(runs):
        r = load_run(data_dir, name)
        w, ot, om = r['wheel'], r['ok_t'], r['ok_m']
        if len(ot) < len(tau) + 10:
            continue
        starts = np.arange(w[0, 0] + LEAD + 0.1, w[-1, 0] - HORIZON - 0.1, every)
        i0 = np.unique(np.searchsorted(w[:, 0], starts))
        bad_cum = np.r_[0, np.cumsum(~om)]
        a = np.clip(np.searchsorted(ot, w[i0, 0] - LEAD), 0, len(ot))
        b = np.clip(np.searchsorted(ot, w[i0, 0] + HORIZON), 0, len(ot))
        i0 = i0[(bad_cum[b] - bad_cum[a] == 0) & (w[i0, 1] > min_v)]
        if not len(i0):
            continue
        t = w[i0, 0][:, None] + tau
        lin = lambda s, c: np.interp(t, s[:, 0], s[:, c])     # noqa: E731
        parts.append(dict(V=lin(w, 1), CMD=hold(r['drive'], t, 1), STEER=hold(r['drive'], t, 2), W=lin(r['gyro'], 1),
                          CUR=lin(r['vesc'], 2), VIN=lin(r['vesc'], 1), run=np.full(len(i0), k), t0=w[i0, 0]))
    cat = {f: np.concatenate([p[f] for p in parts]) for f in parts[0]}
    return Windows(**cat, names=list(runs))


def folds(win):
    """Fold number of every window: whole runs, dealt out so the folds are about the same size."""
    n = np.bincount(win.run, minlength=len(win.names))
    load, f = np.zeros(N_FOLDS), np.zeros(len(win.names), int)
    for r in np.argsort(-n):
        f[r] = np.argmin(load)
        load[f[r]] += n[r]
    return f[win.run]
