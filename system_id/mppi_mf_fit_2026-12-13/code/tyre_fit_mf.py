#!/usr/bin/env python3
"""Fit the Magic Formula single-track model (DYN_MODEL 'st_mf', RoboRacer_B_est_mf mppi_node.py) to recorded runs.
(2026-12-13, lateral_grip/studies/2026-12-13_mppi_mf_fit)

Replay and score are those of the 12-06 'st' refit (studies/2026-12-06_mppi_st_refit/code/tyre_fit_st_r0.py): from
every start time (every 0.1 s, wheel speed > 1 m/s, no joystick, no impact / pin / launch / /drive gap), the model is
driven open loop for HORIZON seconds by the steering the car really got (/drive, delayed by LAG) and the measured
wheel speed and acceleration, starting the way MPPI starts a rollout. Score: RMS error of the predicted heading change
against the IMU gyro at HORIZON in corners (windows with |yaw rate| > 1 rad/s), plus the corner bias (> 0 = the model
turns MORE than the car).

Model: mppi_node.mf_forces + dynamics_st_mf, in numpy (checked against the node's JAX code, see README):
  per axle F_y = D sin(C atan(B a - E (B a - atan(B a)))),  D = 2 MF_MU fz (1 + EPS fz / MF_FZ0),  fz = load per tyre,
  longitudinal load transfer (ST_H), F_x = m a split MF_KF_X front, MF_COMBINED off.
  Default: MF_FAST slip angles (small angles, the node's default); --exact = the atan slip angles of MF_FAST false.
  The Magic Formula itself is always exact (MF_FAST's polynomial is within 1 % of it).
  Integration: RK4 with step --dt (default 0.025 s = the node's DT 0.1 / ST_SUBSTEPS 4), so a stiff tyre set that
  would make the node's rollouts blow up at low speed also fails here.
  Start: --start steady = st_mf_initial_state (the _mf node); --start gyro = the measured gyro yaw rate as the GPU
  node's NODE_YAW_RATE_INIT 'measured' (taken callback 0.045 s + lag before the first command acts), slip from it.

Fitted (coordinate search on grids, restarted until nothing moves), in a form that separates what the data can tell:
  P_F = MF_MU * MF_B_F, P_R = MF_MU * MF_B_R   small-slip stiffness: the axle's force per load per rad is
                                               P * MF_C * (1 + EPS fz/FZ0) ~ 2.44 P. Fixed P = fixed linear tyres.
  MF_MU                                        grip at FIXED P_F, P_R: changes only where the tyres saturate. A flat
                                               MF_MU profile = the laps never reached the limit (MF_MU unknown).
  ST_I                                         yaw inertia. The yaw response depends on M / I: ST_I absorbs a mass error.
  lag                                          /drive -> wheels as seen by the gyro.
  MF_B_F = P_F / MF_MU and MF_B_R = P_R / MF_MU are printed for the config.
Fixed: MF_C 2.5, MF_E 1.0, MF_EPS -0.1, MF_FZ0 39.24, ST_M 3.74, ST_LF 0.155, ST_LR 0.169, ST_H 0.074, steering gain 1.
  (C, E, EPS need sliding / big load changes to identify; mass and CG need a scale.)

Also, model-free (--grip): lateral acceleration v * yaw rate by speed (held 0.5 s peaks: a lower bound on grip if no
plateau), and the understeer curve (steering - L r / v against a_y in quasi-steady corners) with the steady-state
curves of the config and the fitted tyres.

    python3 tyre_fit_mf.py <run folders with raw.npz> [--start steady|gyro] [--horizon 1.0] [--loro] [--pair]
        [--grip] [--png fit.png] [--json fit.json] [--exclude-window RUN:T0-T1 ...] [--exact]
        grids: --mu --pf --pr --inertia --lags (comma lists)
"""
import argparse
import json
import os
import time
from dataclasses import asdict, dataclass, replace

import numpy as np

G = 9.81

GRIDS = {
    'lag': [0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22],
    'P_F': [0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.35, 2.7, 3.2, 4.0, 5.0],
    'P_R': [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.7, 5.5, 6.5, 8.0, 10.0, 14.0, 20.0, 30.0],
    'ST_I': [0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.10, 0.12, 0.15, 0.18, 0.22],
    'MF_MU': [0.35, 0.40, 0.45, 0.47, 0.50, 0.55, 0.60, 0.65, 0.70, 0.80, 0.90, 1.00],
}
NAMES = ['lag', 'P_F', 'P_R', 'ST_I', 'MF_MU']

# reference rows (all scored on the same windows)
REFS = {
    'mf config': dict(model='mf', MF_MU=0.47, P_F=0.47 * 5.0, P_R=0.47 * 10.0, ST_I=0.06, lag=0.14),
    'mf B_F 3.5': dict(model='mf', MF_MU=0.47, P_F=0.47 * 3.5, P_R=0.47 * 10.0, ST_I=0.06, lag=0.14),
    'st car 12-03': dict(model='st', ST_MU=0.45, ST_C_SF=6.0, ST_C_SR=9.0, ST_I=0.06, lag=0.14),
    'st refit 12-06': dict(model='st', ST_MU=0.45, ST_C_SF=8.0, ST_C_SR=25.0, ST_I=0.12, lag=0.08),
}


@dataclass(frozen=True)
class Car:                      # RoboRacer_B_est_mf mppi_params.yaml (ST_*, MF_*)
    LF: float = 0.155
    LR: float = 0.169
    H: float = 0.074
    M: float = 3.74
    I: float = 0.06
    V_MIN: float = 1.0
    DT: float = 0.1             # node DT: time constant of the low-speed blend
    MF_MU: float = 0.47
    MF_B_F: float = 5.0
    MF_B_R: float = 10.0
    MF_C_F: float = 2.5
    MF_C_R: float = 2.5
    MF_E_F: float = 1.0
    MF_E_R: float = 1.0
    MF_EPS_F: float = -0.1
    MF_EPS_R: float = -0.1
    MF_FZ0: float = 39.24
    MF_KF_X: float = 0.5
    ST_MU: float = 0.45         # 'st' reference rows only
    ST_C_SF: float = 6.0
    ST_C_SR: float = 9.0


def make_car(p, base=Car()):
    if p['model'] == 'mf':
        mu = p['MF_MU']
        return replace(base, MF_MU=mu, MF_B_F=p['P_F'] / mu, MF_B_R=p['P_R'] / mu, I=p['ST_I'])
    return replace(base, ST_MU=p['ST_MU'], ST_C_SF=p['ST_C_SF'], ST_C_SR=p['ST_C_SR'], I=p['ST_I'])


# ----------------------------------------------------------------------------------------------- models
def mf_shape(x, C, E):
    return np.sin(C * np.arctan(x - E * (x - np.arctan(x))))


def f_mf(r, beta, v, a, d, cd, sd, c, exact=False):
    """mppi_node.mf_forces + dynamics_st_mf (MF_COMBINED off): returns r_dot, beta_dot."""
    L = c.LF + c.LR
    m = c.M
    vs = np.maximum(v, c.V_MIN)
    fz_f = m * (G * c.LR - a * c.H) / L
    fz_r = m * (G * c.LF + a * c.H) / L
    if exact:                                   # MF_FAST false (opt_mintime.py)
        cb, sb = np.cos(beta), np.sin(beta)
        vx, vy = vs * cb, vs * sb
        alpha_f = d - np.arctan2(vy + c.LF * r, vx)
        alpha_r = np.arctan2(c.LR * r - vy, vx)
    else:                                       # MF_FAST true (node default)
        cb, sb = 1.0, beta
        alpha_f = d - beta - c.LF * r / vs
        alpha_r = -beta + c.LR * r / vs
    fzw_f, fzw_r = 0.5 * fz_f, 0.5 * fz_r
    d_f = 2.0 * c.MF_MU * fzw_f * (1.0 + c.MF_EPS_F * fzw_f / c.MF_FZ0)
    d_r = 2.0 * c.MF_MU * fzw_r * (1.0 + c.MF_EPS_R * fzw_r / c.MF_FZ0)
    f_f = d_f * mf_shape(c.MF_B_F * alpha_f, c.MF_C_F, c.MF_E_F)
    f_r = d_r * mf_shape(c.MF_B_R * alpha_r, c.MF_C_R, c.MF_E_R)
    fx_f = c.MF_KF_X * m * a
    fx_r = (1.0 - c.MF_KF_X) * m * a
    c_db = cd * cb + sd * sb
    s_db = sd * cb - cd * sb
    r_dot = (c.LF * (f_f * cd + fx_f * sd) - c.LR * f_r) / c.I
    beta_dot = (f_f * c_db + f_r * cb + fx_f * s_db - fx_r * sb) / (m * vs) - r
    return r_dot, beta_dot


def f_st(r, beta, v, a, d, cd, sd, c, exact=False):
    """'st' as in mppi_node.dynamics_st (clipped linear tyres), as tyre_fit_st_r0.py: returns r_dot, beta_dot."""
    L = c.LF + c.LR
    vs = np.maximum(v, c.V_MIN)
    fz_f = c.M * (G * c.LR - a * c.H) / L
    fz_r = c.M * (G * c.LF + a * c.H) / L
    y_f = np.clip(c.ST_C_SF * (d - beta - c.LF * r / vs), -1, 1)
    y_r = np.clip(c.ST_C_SR * (-beta + c.LR * r / vs), -1, 1)
    f_f, f_r = c.ST_MU * fz_f * y_f, c.ST_MU * fz_r * y_r
    return (c.LF * f_f - c.LR * f_r) / c.I, (f_f + f_r) / (c.M * vs) - r


def mf_small_slip(c):
    """mppi_node.mf_small_slip: per-load stiffness front, rear [1/rad] and peak a_y [m/s^2] at static load."""
    L = c.LF + c.LR
    fzw_f = 0.5 * c.M * G * c.LR / L
    fzw_r = 0.5 * c.M * G * c.LF / L
    kf = 1.0 + c.MF_EPS_F * fzw_f / c.MF_FZ0
    kr = 1.0 + c.MF_EPS_R * fzw_r / c.MF_FZ0
    return c.MF_MU * kf * c.MF_B_F * c.MF_C_F, c.MF_MU * kr * c.MF_B_R * c.MF_C_R, c.MF_MU * G * min(kf, kr)


def start_state(model, v, d, c, r0=None):
    """mppi_node.st_mf_initial_state / st_initial_state; r0 given = NODE_YAW_RATE_INIT 'measured' (clip +-4)."""
    L = c.LF + c.LR
    vs = np.maximum(v, c.V_MIN)
    if model == 'mf':
        cf, cr, aymax = mf_small_slip(c)
        cr_g = G * cr
    else:
        cf, cr, aymax = c.ST_MU * c.ST_C_SF, c.ST_MU * c.ST_C_SR, c.ST_MU * G
        cr_g = c.ST_MU * G * c.ST_C_SR
    if r0 is None:
        k_us = (1 / cf - 1 / cr) / (L * G)
        r = np.clip(v * np.tan(d) / (L * (1 + k_us * v ** 2)), -aymax / vs, aymax / vs)
    else:
        r = np.clip(r0, -4.0, 4.0)
    beta = c.LR * r / vs - vs * r / cr_g
    low = v < c.V_MIN
    return np.where(low, v * np.tan(d) / L, r), np.where(low, np.arctan(c.LR * np.tan(d) / L), beta)


def predict_heading(model, c, V, A, D, CD, SD, dt, R0=None, exact=False):
    """Heading change [rad] at every step for every window. V, A, D: (n, k) speed, accel, wheel angle; CD, SD = cos,
    sin of D. One RK4 step of dt per input sample (the node: RK4, DT / ST_SUBSTEPS = 0.025 s)."""
    n, k = V.shape
    L = c.LF + c.LR
    f = f_mf if model == 'mf' else f_st
    psi = np.zeros((n, k + 1))
    r, beta = start_state(model, V[:, 0], D[:, 0], c, R0)
    h = dt
    for j in range(k):
        v, a, d, cd, sd = V[:, j], A[:, j], D[:, j], CD[:, j], SD[:, j]
        low = v < c.V_MIN
        r_kin, b_kin = v * np.tan(d) / L, np.arctan(c.LR * np.tan(d) / L)

        def deriv(r_, b_):
            rd, bd = f(r_, b_, v, a, d, cd, sd, c, exact)
            return np.where(low, (r_kin - r_) / c.DT, rd), np.where(low, (b_kin - b_) / c.DT, bd)
        k1r, k1b = deriv(r, beta)
        r2, b2 = r + 0.5 * h * k1r, beta + 0.5 * h * k1b
        k2r, k2b = deriv(r2, b2)
        r3, b3 = r + 0.5 * h * k2r, beta + 0.5 * h * k2b
        k3r, k3b = deriv(r3, b3)
        r4, b4 = r + h * k3r, beta + h * k3b
        k4r, k4b = deriv(r4, b4)
        psi[:, j + 1] = psi[:, j] + h / 6 * (r + 2 * r2 + 2 * r3 + r4)
        r = r + h / 6 * (k1r + 2 * k2r + 2 * k3r + k4r)
        beta = beta + h / 6 * (k1b + 2 * k2b + 2 * k3b + k4b)
        bad = ~np.isfinite(r) | ~np.isfinite(beta) | (np.abs(r) > 50)
        r, beta = np.where(bad, 0.0, r), np.where(bad, 0.0, beta)
        psi[:, j + 1] = np.where(np.isfinite(psi[:, j + 1]), psi[:, j + 1], 0.0)
    return psi


# ----------------------------------------------------------------------------------------------- data
def interval_mask(t, ts, gap=0.25):
    m = np.zeros(len(t), bool)
    if len(ts) == 0:
        return m
    br = np.flatnonzero(np.diff(ts) > gap)
    starts, ends = np.r_[ts[0], ts[br + 1]], np.r_[ts[br], ts[-1]]
    for a, b in zip(starts, ends):
        m |= (t >= a) & (t <= b + gap)
    return m


def smooth(x, n):
    if n <= 1:
        return x
    k = np.ones(n) / n
    return np.convolve(np.pad(x, (n // 2, n - 1 - n // 2), mode='edge'), k, mode='valid')


def auto_excludes(raw, t, v):
    """As tyre_fit_st_r0.py: impacts (gyro jump > 60 deg/s between IMU samples: -0.5 .. +2.5 s), pins / launches
    (|motor current| > 35 A below 1.5 m/s: -1 .. +1.5 s). Returns [(t0, t1)] and the impact times."""
    out = []
    imu = raw['imu']
    jump = np.flatnonzero(np.abs(np.diff(imu[:, 1])) > 60.0)
    impacts = imu[jump + 1, 0]
    out += [(x - 0.5, x + 2.5) for x in impacts]
    if 'vesc' in raw.files and len(raw['vesc']) > 10:
        ve = raw['vesc']
        im = np.interp(t, ve[:, 0], ve[:, 2])
        pin = (np.abs(im) > 35.0) & (v < 1.5)
        out += [(x - 1.0, x + 1.5) for x in t[pin]]
    return out, impacts


def battery(raw, wheel):
    """Battery voltage: 5th percentile at rest (input current < 0.5 A, standing) and the 1-s minimum under load."""
    if 'vesc' not in raw.files or len(raw['vesc']) < 50:
        return None
    ve = raw['vesc']
    tv, volt, i_in = ve[:, 0], ve[:, 1], ve[:, 3]
    vw = np.interp(tv, wheel[:, 0], wheel[:, 1])
    rest = (np.abs(i_in) < 0.5) & (np.abs(vw) < 0.05) & (volt > 5)
    load = (np.abs(ve[:, 2]) > 5.0) & (volt > 5)
    n1 = max(1, int(round(1.0 / max(np.median(np.diff(tv)), 1e-3))))
    vs = smooth(volt, n1)
    return dict(rest=float(np.percentile(volt[rest], 5)) if rest.sum() > 20 else None,
                load_min=float(vs[load].min()) if load.sum() > 20 else None)


def load_run(path, dt, excludes=(), auto=True):
    raw = np.load(os.path.join(path, 'raw.npz'))
    drive, wheel, imu = raw['drive'], raw['wheel'], raw['imu']
    if len(imu) < 100 or len(wheel) < 100 or len(drive) < 100:
        raise ValueError(f'{path}: missing imu / wheel / drive')
    t = np.arange(max(drive[0, 0], imu[0, 0], wheel[0, 0]) + 1.0, min(drive[-1, 0], imu[-1, 0], wheel[-1, 0]) - 1.0, dt)
    v = np.interp(t, wheel[:, 0], wheel[:, 1])
    gz_raw = np.interp(t, imu[:, 0], imu[:, 1])
    rest = np.abs(v) < 0.02
    bias = float(np.median(gz_raw[rest])) if rest.sum() > 50 else 0.0
    scale = np.pi / 180.0
    ns = max(1, int(round(0.14 / dt)))          # ~7 samples at 0.02 s, as before
    check = float('nan')
    if 'pf' in raw.files and len(raw['pf']) > 100:
        pf = raw['pf']
        yr = np.gradient(smooth(np.interp(t, pf[:, 0], np.unwrap(pf[:, 3])), ns), dt)
        gs = smooth(gz_raw - bias, ns)
        m = (v > 0.8) & (np.abs(yr) > 0.3) & (np.abs(yr) < 6)
        if m.sum() > 50:
            check = float(np.sum(gs[m] * yr[m]) / np.sum(gs[m] ** 2)) / scale
    gz = (gz_raw - bias) * scale
    acc = np.gradient(smooth(v, max(1, int(round(0.18 / dt)))), dt)
    ok = np.ones(len(t), bool)
    if 'teleop' in raw.files:
        ok &= ~interval_mask(t, raw['teleop'][:, 0])
    if 'initialpose' in raw.files:
        for t0 in raw['initialpose'][:, 0]:
            ok &= ~((t > t0 - 3) & (t < t0 + 5))
    n_excl = 0
    for t0, t1 in excludes:
        m = (t >= t0) & (t <= t1)
        n_excl += int(m.sum())
        ok &= ~m
    n_auto, impacts = 0, np.array([])
    if auto:
        bad = np.zeros(len(t), bool)
        spans, impacts = auto_excludes(raw, t, v)
        for t0, t1 in spans:
            bad |= (t >= t0) & (t <= t1)
        ok_before = ok.copy()
        ok &= ~bad
        n_auto = int((ok_before & ~ok & (v > 1.0)).sum())
        ok &= interval_mask(t, drive[:, 0])
    return dict(name=os.path.basename(os.path.normpath(path)), t=t, v=v, gz=gz, drive=drive[:, [0, 2]], acc=acc,
                ok=ok, gyro_check=check, gyro_bias=bias, excluded_s=n_excl * dt, auto_excluded_s=n_auto * dt,
                impacts=impacts, battery=battery(raw, wheel))


def windows(run, horizon, dt, every, min_v):
    k = int(round(horizon / dt))
    step = max(1, int(round(every / dt)))
    idx = np.arange(0, len(run['t']) - k - 1, step)
    good = np.array([run['ok'][i:i + k + 1].all() and run['v'][i] > min_v for i in idx], bool)
    idx = idx[good]
    sl = idx[:, None] + np.arange(k)[None, :]
    meas = np.concatenate([np.zeros((len(idx), 1)), np.cumsum(run['gz'][sl] * dt, axis=1)], axis=1)
    return dict(V=run['v'][sl], A=np.clip(run['acc'][sl], -4, 4), T=run['t'][sl], meas=meas, T0=run['t'][idx],
                corner=np.abs(run['gz'][sl]).max(axis=1) > 1.0,
                peak_ay=(np.abs(run['gz'][sl]) * run['v'][sl]).max(axis=1))


def steer_at(drive, T, lag):
    i = np.searchsorted(drive[:, 0], T - lag, side='right') - 1
    return drive[np.clip(i, 0, None), 1]


# ----------------------------------------------------------------------------------------------- fit
def pkey(p):
    return tuple((k, round(v, 5) if isinstance(v, float) else v) for k, v in sorted(p.items()))


class Evaluator:
    """Evaluates a parameter set once on ALL windows and caches per-run sums, so any subset of runs can be scored."""

    def __init__(self, w, run_id, drives, gyros, n_runs, dt, horizon, start, cb=0.045, exact=False):
        self.w, self.run_id, self.drives, self.gyros, self.n_runs = w, run_id, drives, gyros, n_runs
        self.dt, self.j, self.j5 = dt, int(round(horizon / dt)), int(round(0.5 / dt))
        self.start, self.cb, self.exact = start, cb, exact
        self.cache, self._steer, self._r0 = {}, {}, {}
        self.n_eval, self.t_eval = 0, 0.0

    def steer(self, lag):
        key = round(lag, 4)
        if key not in self._steer:
            S = np.empty_like(self.w['V'])
            for r in range(self.n_runs):
                m = self.run_id == r
                S[m] = steer_at(self.drives[r], self.w['T'][m], lag)
            self._steer[key] = (S, np.cos(S), np.sin(S))
        return self._steer[key]

    def r0(self, lag):
        key = round(self.cb + lag, 4)
        if key not in self._r0:
            R = np.empty(len(self.w['T0']))
            for r in range(self.n_runs):
                m = self.run_id == r
                tg, gz = self.gyros[r]
                R[m] = np.interp(self.w['T0'][m] - key, tg, gz)
            self._r0[key] = R
        return self._r0[key]

    def stats(self, p):
        """Per-run [n_corner, sse_corner, signed err corner, n_all, sse_all, sse_0.5_corner]."""
        key = pkey(p)
        if key not in self.cache:
            t0 = time.time()
            c = make_car(p)
            D, CD, SD = self.steer(p['lag'])
            R0 = self.r0(p['lag']) if self.start == 'gyro' else None
            psi = predict_heading(p['model'], c, self.w['V'], self.w['A'], D, CD, SD, self.dt, R0=R0, exact=self.exact)
            e = psi[:, self.j] - self.w['meas'][:, self.j]
            e5 = psi[:, self.j5] - self.w['meas'][:, self.j5]
            sgn = np.sign(self.w['meas'][:, self.j])
            cn = self.w['corner']
            out = np.zeros((self.n_runs, 6))
            for r in range(self.n_runs):
                m = self.run_id == r
                mc = m & cn
                out[r] = [mc.sum(), np.sum(e[mc] ** 2), np.sum(sgn[mc] * e[mc]), m.sum(), np.sum(e[m] ** 2),
                          np.sum(e5[mc] ** 2)]
            self.cache[key] = out
            self.n_eval += 1
            self.t_eval += time.time() - t0
        return self.cache[key]

    def score(self, p, runs):
        s = self.stats(p)[list(runs)].sum(axis=0)
        nc = max(s[0], 1)
        return dict(rms_corner=float(np.sqrt(s[1] / nc)), bias_corner=float(s[2] / nc),
                    rms_all=float(np.sqrt(s[4] / max(s[3], 1))), rms_05_corner=float(np.sqrt(s[5] / nc)),
                    n_corner=int(s[0]))


def coord_search(ev, start, grids, runs, max_sweeps=10):
    """Cyclic coordinate search on the grids, then diagonal steps in (P_F, P_R): the understeer balance makes a
    diagonal valley there that one-parameter steps can't follow."""
    p = dict(start)
    f = lambda q: ev.score(q, runs)['rms_corner']
    gf, gr = grids['P_F'], grids['P_R']
    for _ in range(max_sweeps):
        moved = False
        for n in NAMES:
            best_v, best_s = p[n], f(p)
            for v in grids[n]:
                s = f({**p, n: v})
                if s < best_s - 1e-9:
                    best_v, best_s = v, s
            if best_v != p[n]:
                p[n], moved = best_v, True
        while p['P_F'] in gf and p['P_R'] in gr:
            i, j = gf.index(p['P_F']), gr.index(p['P_R'])
            cand = [(gf[i + a], gr[j + b]) for a in (-1, 1) for b in (-1, 1)
                    if 0 <= i + a < len(gf) and 0 <= j + b < len(gr)]
            best_c, best_s = None, f(p)
            for cf, cr in cand:
                s = f({**p, 'P_F': cf, 'P_R': cr})
                if s < best_s - 1e-9:
                    best_c, best_s = (cf, cr), s
            if best_c is None:
                break
            p['P_F'], p['P_R'] = best_c
            moved = True
        if not moved:
            break
    return p


def describe(p):
    """Config values and derived numbers of a parameter set."""
    c = make_car(p)
    L = c.LF + c.LR
    if p['model'] == 'mf':
        cf, cr, aymax = mf_small_slip(c)
        return dict(MF_MU=c.MF_MU, MF_B_F=c.MF_B_F, MF_B_R=c.MF_B_R, ST_I=c.I, lag=p['lag'], c_f=cf, c_r=cr,
                    K_us=(1 / cf - 1 / cr) / (L * G), ay_max=aymax, I_over_M=c.I / c.M)
    cf, cr = c.ST_MU * c.ST_C_SF, c.ST_MU * c.ST_C_SR
    return dict(ST_MU=c.ST_MU, ST_C_SF=c.ST_C_SF, ST_C_SR=c.ST_C_SR, ST_I=c.I, lag=p['lag'], c_f=cf, c_r=cr,
                K_us=(1 / cf - 1 / cr) / (L * G), ay_max=c.ST_MU * G, I_over_M=c.I / c.M)


HDR = (f"{'':16s} {'mu':>5s} {'B_F':>6s} {'B_R':>6s} {'I':>6s} {'lag':>5s} {'c_f':>6s} {'c_r':>6s} {'K':>6s} | "
       f"{'0.5 cnr':>7s} {'H all':>7s} {'H cnr':>7s} {'bias':>7s}")


def fmt_row(name, p, s):
    d = describe(p)
    if p['model'] == 'mf':
        a, b, cc = d['MF_MU'], d['MF_B_F'], d['MF_B_R']
    else:
        a, b, cc = d['ST_MU'], d['ST_C_SF'], d['ST_C_SR']
    tag = '' if p['model'] == 'mf' else ' (st: C_SF, C_SR)'
    return (f"{name:16s} {a:5.2f} {b:6.2f} {cc:6.2f} {d['ST_I']:6.3f} {d['lag']:5.2f} {d['c_f']:6.2f} {d['c_r']:6.2f} "
            f"{d['K_us']:6.3f} | {s['rms_05_corner']:7.3f} {s['rms_all']:7.3f} {s['rms_corner']:7.3f} "
            f"{s['bias_corner']:+7.3f}{tag}")


# ----------------------------------------------------------------------------------------------- model-free grip
def mf_inverse_slip(c, fz_w, B, C, E, EPS, f_need):
    """Slip angle at which one axle (2 tyres at fz_w) gives f_need [N], on the rising side; nan past the peak."""
    a = np.linspace(0.0, 0.6, 6001)
    D = 2.0 * c.MF_MU * fz_w * (1.0 + EPS * fz_w / c.MF_FZ0)
    F = D * mf_shape(B * a, C, E)
    ipk = int(np.argmax(F))
    out = np.interp(np.abs(f_need), F[:ipk + 1], a[:ipk + 1], right=np.nan)
    return out


def steady_understeer(c, ay):
    """Steady-state steering - L r / v = alpha_f - alpha_r [rad] of the MF car at lateral acceleration ay."""
    L = c.LF + c.LR
    fzw_f, fzw_r = 0.5 * c.M * G * c.LR / L, 0.5 * c.M * G * c.LF / L
    af = mf_inverse_slip(c, fzw_f, c.MF_B_F, c.MF_C_F, c.MF_E_F, c.MF_EPS_F, c.M * ay * c.LR / L)
    ar = mf_inverse_slip(c, fzw_r, c.MF_B_R, c.MF_C_R, c.MF_E_R, c.MF_EPS_R, c.M * ay * c.LF / L)
    return af - ar


def grip_report(runs, lag, cars, dt):
    """Lateral acceleration by speed and the understeer curve from quasi-steady cornering."""
    L = Car.LF + Car.LR
    AY, V, U, Q = [], [], [], []
    held = []
    n_hold = max(1, int(round(0.5 / dt)))
    for r in runs:
        ok = r['ok'] & (r['v'] > 1.0)
        gz = smooth(r['gz'], max(1, int(round(0.25 / dt))))
        ay = r['v'] * gz
        d = steer_at(r['drive'], r['t'], lag)
        ds = smooth(d, max(1, int(round(0.3 / dt))))
        drdt = np.gradient(gz, dt)
        q = ok & (np.abs(gz) > 0.3) & (np.abs(drdt) < 1.5) & (np.abs(r['acc']) < 1.5) & (np.abs(d - ds) < 0.02)
        AY.append(np.abs(ay[ok]))
        V.append(r['v'][ok])
        U.append((np.sign(gz) * (d - L * gz / np.maximum(r['v'], 0.1)))[q])
        Q.append(np.abs(ay[q]))
        # held peak: min |a_y| over a 0.5 s window, windows fully ok
        aa = np.where(ok, np.abs(ay), 0.0)
        if len(aa) > n_hold:
            from numpy.lib.stride_tricks import sliding_window_view
            mn = sliding_window_view(aa, n_hold).min(axis=1)
            vv = sliding_window_view(r['v'], n_hold).mean(axis=1)
            held.append(np.c_[mn, vv])
    AY, V, U, Q = (np.concatenate(x) for x in (AY, V, U, Q))
    held = np.concatenate(held)
    out = dict(speed_bins=[], understeer=[])
    lines = ['', 'MODEL-FREE GRIP (a_y = wheel speed x gyro yaw rate, 0.25 s smoothing; wheel speed may read a few % high)',
             f"  {'speed [m/s]':12s} {'n [s]':>7s} {'a_y p99':>8s} {'p99.9':>7s} {'held 0.5 s max':>15s}"]
    edges = [1, 2, 3, 4, 5, 9]
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (V >= lo) & (V < hi)
        mh = (held[:, 1] >= lo) & (held[:, 1] < hi)
        if m.sum() < 20:
            continue
        row = dict(lo=lo, hi=hi, n_s=float(m.sum() * dt), p99=float(np.percentile(AY[m], 99)),
                   p999=float(np.percentile(AY[m], 99.9)), held=float(held[mh, 0].max()) if mh.any() else float('nan'))
        out['speed_bins'].append(row)
        lines.append(f"  {lo:>3.0f}-{hi:<8.0f} {row['n_s']:7.0f} {row['p99']:8.2f} {row['p999']:7.2f} {row['held']:15.2f}")
    hmax = float(held[:, 0].max())
    out['held_max'] = hmax
    lines.append(f"  held 0.5 s peak {hmax:.2f} m/s^2 -> grip lower bound MF_MU >= {hmax / (G * 0.976):.2f} "
                 f"(peak a_y of the model = 0.976 MF_MU g at these loads); a plateau across speed bins = the limit")
    lines += ['', f"UNDERSTEER CURVE (quasi-steady corners: |d yaw rate/dt| < 1.5, |accel| < 1.5, steady steering; lag "
              f"{lag:.2f} s): steering - L r / v [deg] = alpha_f - alpha_r; '-' = model past its peak",
              f"  {'a_y bin':10s} {'n [s]':>6s} {'data p25':>9s} {'median':>7s} {'p75':>6s}"
              + ''.join(f" {nm[:12]:>12s}" for nm in cars)]
    bins = np.arange(0.0, 8.01, 0.5)
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (Q >= lo) & (Q < hi)
        if m.sum() < 25:
            continue
        ay_mid = Q[m].mean()
        p25, med, p75 = (float(np.degrees(np.percentile(U[m], x))) for x in (25, 50, 75))
        mods = {nm: float(np.degrees(steady_understeer(c, ay_mid))) for nm, c in cars.items()}
        out['understeer'].append(dict(lo=float(lo), hi=float(hi), ay_mean=float(ay_mid), n_s=float(m.sum() * dt),
                                      p25=p25, median=med, p75=p75, models=mods))
        lines.append(f"  {lo:4.1f}-{hi:<4.1f} {m.sum() * dt:6.0f} {p25:9.2f} {med:7.2f} {p75:6.2f}"
                     + ''.join(f" {mods[nm]:12.2f}" if np.isfinite(mods[nm]) else f" {'-':>12s}" for nm in cars))
    out['_arrays'] = dict(AY=AY, V=V, U=U, Q=Q, held=held)
    return out, lines


def plot(png, grip, cars, best, ev, all_runs, prof):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    A = grip['_arrays']
    sub = np.random.default_rng(0).choice(len(A['V']), min(len(A['V']), 40000), replace=False)
    ax[0].plot(A['V'][sub], A['AY'][sub], '.', ms=1, alpha=0.25, color='0.4', label='samples')
    ax[0].plot(A['held'][:, 1], A['held'][:, 0], '.', ms=1, alpha=0.3, color='C0', label='held 0.5 s')
    for nm, c in cars.items():
        ax[0].axhline(mf_small_slip(c)[2], ls='--', lw=1, label=f'{nm}: peak a_y', color='C1' if 'BEST' in nm else 'C3')
    ax[0].set_xlabel('wheel speed [m/s]')
    ax[0].set_ylabel('|v x yaw rate| [m/s^2]')
    ax[0].set_title('lateral acceleration')
    ax[0].legend(fontsize=7)
    us = grip['understeer']
    if us:
        x = [u['ay_mean'] for u in us]
        ax[1].fill_between(x, [u['p25'] for u in us], [u['p75'] for u in us], alpha=0.25, color='0.5', label='data IQR')
        ax[1].plot(x, [u['median'] for u in us], 'ko-', ms=3, label='data median')
    ayg = np.linspace(0.05, 8, 200)
    for i, (nm, c) in enumerate(cars.items()):
        ax[1].plot(ayg, np.degrees(steady_understeer(c, ayg)), lw=1.5, label=nm, color=f'C{i + 1}')
    ax[1].set_xlabel('|a_y| [m/s^2]')
    ax[1].set_ylabel('steering - L r / v [deg]')
    ax[1].set_title('understeer curve (quasi-steady)')
    ax[1].legend(fontsize=7)
    for n, vals in prof.items():
        xs = np.arange(len(vals))
        ax[2].plot(xs, [s for _, s in vals], 'o-', ms=3, label=n)
    ax[2].set_xlabel('grid index (see the text profile)')
    ax[2].set_ylabel('corner heading RMS [rad]')
    ax[2].set_title('profile at the best point')
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(png, dpi=110)
    print('png', png)


# ----------------------------------------------------------------------------------------------- main
def parse_excludes(items):
    out = {}
    for it in items or []:
        try:
            run, rng = it.rsplit(':', 1)
            t0, t1 = (float(x) for x in rng.split('-', 1))
        except ValueError:
            raise SystemExit(f'--exclude-window {it!r}: expected <run name>:<t0>-<t1>')
        out.setdefault(os.path.basename(os.path.normpath(run)), []).append((t0, t1))
    return out


def grid_arg(s, default):
    return [float(x) for x in s.split(',')] if s else default


def jsonable(x):
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items() if not k.startswith('_')}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', nargs='+', help='run folders with raw.npz')
    ap.add_argument('--start', choices=['steady', 'gyro'], default='steady')
    ap.add_argument('--cb', type=float, default=0.045, help='--start gyro: MPPI pose -> /drive time [s]')
    ap.add_argument('--horizon', type=float, default=1.0)
    ap.add_argument('--every', type=float, default=0.1)
    ap.add_argument('--dt', type=float, default=0.025, help='replay / RK4 step [s] (node: DT / ST_SUBSTEPS)')
    ap.add_argument('--min-v', type=float, default=1.0)
    ap.add_argument('--exact', action='store_true', help='MF_FAST false slip angles')
    ap.add_argument('--exclude-window', action='append', metavar='RUN:T0-T1')
    ap.add_argument('--no-auto-exclude', action='store_true')
    ap.add_argument('--mu', default='')
    ap.add_argument('--pf', default='')
    ap.add_argument('--pr', default='')
    ap.add_argument('--inertia', default='')
    ap.add_argument('--lags', default='')
    ap.add_argument('--loro', action='store_true', help='leave-one-run-out check')
    ap.add_argument('--pair', action='store_true', help='P_F x P_R table at the best point')
    ap.add_argument('--grip', action='store_true', help='model-free grip and understeer curve')
    ap.add_argument('--png', default='')
    ap.add_argument('--json', default='')
    a = ap.parse_args()
    dt = a.dt
    t_start = time.time()
    grids = dict(GRIDS)
    for k, s in (('MF_MU', a.mu), ('P_F', a.pf), ('P_R', a.pr), ('ST_I', a.inertia), ('lag', a.lags)):
        grids[k] = grid_arg(s, grids[k])

    excl = parse_excludes(a.exclude_window)
    runs = [load_run(p, dt, excl.get(os.path.basename(os.path.normpath(p)), ()), auto=not a.no_auto_exclude)
            for p in a.runs]
    unknown = set(excl) - {r['name'] for r in runs}
    if unknown:
        raise SystemExit(f'--exclude-window names runs that were not given: {sorted(unknown)}')
    W = [windows(r, a.horizon, dt, a.every, a.min_v) for r in runs]
    low_batt = []
    for r, x in zip(runs, W):
        b = r['battery'] or {}
        bt = (f", batt rest {b['rest']:.2f} V" if b.get('rest') else '') + \
             (f", load min {b['load_min']:.2f} V" if b.get('load_min') else '')
        if (b.get('rest') or 99) < 11.6 or (b.get('load_min') or 99) < 11.6:
            low_batt.append((r['name'], b))
        ev_t = [x for i, x in enumerate(r['impacts']) if i == 0 or x - r['impacts'][i - 1] > 1.0]   # 1 s = one event
        imp = ', impacts at ' + ' '.join(f'{x:.1f}' for x in ev_t) + ' s' if len(ev_t) else ''
        print(f"{r['name']}: {len(x['V'])} windows ({int(x['corner'].sum())} corner), PF/gyro {r['gyro_check']:.3f}, "
              f"v max {r['v'].max():.2f}" + (f", {r['excluded_s']:.1f} s excluded" if r['excluded_s'] else '')
              + (f", {r['auto_excluded_s']:.1f} s moving auto-excluded" if r['auto_excluded_s'] else '') + imp + bt
              + ('  -> NO WINDOWS, dropped' if len(x['V']) == 0 else ''))
    for nm, b in low_batt:
        print(f"BATTERY BELOW 11.6 V in {nm}: rest {b.get('rest')}, under load {b.get('load_min')} (3S)")
    keep = [i for i, x in enumerate(W) if len(x['V']) > 0]
    runs, W = [runs[i] for i in keep], [W[i] for i in keep]
    if not runs:
        raise SystemExit('no usable windows')
    w = {k: np.concatenate([x[k] for x in W]) for k in W[0]}
    run_id = np.concatenate([np.full(len(x['V']), i) for i, x in enumerate(W)])
    print(f"total {len(w['V'])} windows, {int(w['corner'].sum())} in corners; peak |gyro| x v per window: 99th pct "
          f"{np.percentile(w['peak_ay'], 99):.2f} m/s^2")
    print(f"start {a.start}, horizon {a.horizon} s, dt {dt} s, slip angles {'exact' if a.exact else 'MF_FAST'}")

    ev = Evaluator(w, run_id, [r['drive'] for r in runs], [(r['t'], r['gz']) for r in runs], len(runs), dt,
                   a.horizon, a.start, cb=a.cb, exact=a.exact)
    all_runs = range(len(runs))
    t_fit = time.time()
    best = coord_search(ev, REFS['mf config'], grids, all_runs)
    print(f"fit: {ev.n_eval} evaluations, {time.time() - t_fit:.0f} s")

    print(f"\nheading error RMS [rad] at {a.horizon} s (H) and 0.5 s; cnr = corner windows (|yaw rate| > 1 rad/s); "
          f"bias > 0 = model turns MORE than the car")
    print("c_f, c_r = small-slip axle stiffness per load [1/rad]; K = understeer gradient [rad s^2/m]")
    print(HDR)
    rows = {}
    for nm, p in REFS.items():
        rows[nm] = ev.score(p, all_runs)
        print(fmt_row(nm, p, rows[nm]))
    sb = ev.score(best, all_runs)
    print(fmt_row('BEST mf', best, sb))
    d = describe(best)
    print(f"\nBEST for mppi_params.yaml (DYN_MODEL 'st_mf'): MF_MU {d['MF_MU']:.2f}  MF_B_F {d['MF_B_F']:.2f}  "
          f"MF_B_R {d['MF_B_R']:.2f}  ST_I {d['ST_I']:.3f}   (steering lag {d['lag']:.2f} s; ST_I / ST_M "
          f"{d['I_over_M']:.4f} m^2 if the car is not 3.74 kg)")

    print(f"\nprofile at the best point: corner RMS at {a.horizon} s for each grid value (* = best); MF_MU is varied at "
          f"FIXED P_F, P_R (only saturation changes). spread < 0.005 rad = flat = not identified by these laps")
    prof = {}
    for n in NAMES:
        vals = [(v, ev.score({**best, n: v}, all_runs)['rms_corner']) for v in grids[n]]
        prof[n] = vals
        spread = max(s for _, s in vals) - min(s for _, s in vals)
        edge = '  EDGE OF GRID: widen it' if best[n] in (grids[n][0], grids[n][-1]) else ''
        print(f"  {n:6s} spread {spread:.3f}{' FLAT' if spread < 0.005 else ''}{edge}\n      "
              + '  '.join(f"{v:g}{'*' if v == best[n] else ''}:{s:.3f}" for v, s in vals))
    mu_vals = prof['MF_MU']
    s_best = min(s for _, s in mu_vals)
    ok_mu = [v for v, s in mu_vals if s <= s_best + 0.002]
    print(f"  MF_MU within 0.002 rad of the best: {min(ok_mu):g} .. {max(ok_mu):g}")

    pair = None
    if a.pair:
        print(f"\nP_F x P_R corner RMS at {a.horizon} s (MF_MU {best['MF_MU']}, I {best['ST_I']}, lag {best['lag']}); "
              f"B = P / MF_MU. A diagonal valley = only the understeer balance is identified")
        pair = np.array([[ev.score({**best, 'P_F': f, 'P_R': r}, all_runs)['rms_corner'] for r in grids['P_R']]
                         for f in grids['P_F']])
        print('  P_F\\P_R ' + ''.join(f'{r:7.2f}' for r in grids['P_R']))
        for f, row in zip(grids['P_F'], pair):
            print(f'  {f:6.2f}  ' + ''.join(f'{x:7.3f}' for x in row))

    folds = []
    if a.loro and len(runs) >= 3:
        print("\nleave-one-run-out: fit on the other runs, score the held-out run (vs 'mf config' and 'st car 12-03')")
        print(f"  {'held out':22s} {'mu':>5s} {'B_F':>6s} {'B_R':>6s} {'I':>6s} {'lag':>5s} | {'fit':>6s} "
              f"{'mf cfg':>6s} {'st car':>6s} {'n cnr':>6s}")
        for i in all_runs:
            tr = [j for j in all_runs if j != i]
            p = coord_search(ev, best, grids, tr)
            s_fit, s_cfg, s_st = ev.score(p, [i]), ev.score(REFS['mf config'], [i]), ev.score(REFS['st car 12-03'], [i])
            dd = describe(p)
            folds.append(dict(held_out=runs[i]['name'], params=dd, fit=s_fit, mf_config=s_cfg, st_car=s_st))
            print(f"  {runs[i]['name']:22s} {dd['MF_MU']:5.2f} {dd['MF_B_F']:6.2f} {dd['MF_B_R']:6.2f} {dd['ST_I']:6.3f} "
                  f"{dd['lag']:5.2f} | {s_fit['rms_corner']:6.3f} {s_cfg['rms_corner']:6.3f} {s_st['rms_corner']:6.3f} "
                  f"{s_fit['n_corner']:6d}")
        print('  spread across folds (min .. max):')
        for n in ('MF_MU', 'MF_B_F', 'MF_B_R', 'ST_I', 'lag', 'K_us'):
            vs = [f['params'][n] for f in folds]
            print(f"    {n:7s} {min(vs):.3f} .. {max(vs):.3f}")
        for ref in ('mf_config', 'st_car'):
            nb = sum(f['fit']['rms_corner'] < f[ref]['rms_corner'] for f in folds)
            print(f"  held-out run better than {ref}: {nb} of {len(folds)} folds")

    grip, cars = None, None
    if a.grip or a.png:
        cars = {'mf config': make_car(REFS['mf config']), 'BEST mf': make_car(best)}
        grip, lines = grip_report(runs, best['lag'], cars, dt)
        print('\n'.join(lines))
    if a.png:
        plot(a.png, grip, cars, best, ev, all_runs, prof)

    print(f"\n{ev.n_eval} model evaluations, {ev.t_eval:.0f} s in the model, {time.time() - t_start:.0f} s total")
    if a.json:
        json.dump(jsonable(dict(
            runs=[r['name'] for r in runs], start=a.start, horizon=a.horizon, dt=dt, exact=a.exact,
            n_windows=int(len(w['V'])), n_corner=int(w['corner'].sum()), grids=grids, excludes=excl,
            fixed={k: v for k, v in asdict(Car()).items() if k not in ('MF_MU', 'MF_B_F', 'MF_B_R', 'I')},
            refs={nm: dict(params=p, describe=describe(p), score=rows[nm]) for nm, p in REFS.items()},
            best=dict(params=best, describe=d, score=sb),
            profiles={n: [[v, s] for v, s in vals] for n, vals in prof.items()},
            pair=None if pair is None else dict(P_F=grids['P_F'], P_R=grids['P_R'], rms=pair.tolist()),
            loro=folds, grip=grip,
            battery={r['name']: r['battery'] for r in runs})), open(a.json, 'w'), indent=1)
        print('json', a.json)


if __name__ == '__main__':
    main()
