#!/usr/bin/env python3
"""Fit the clipped-linear single-track model ('st', DYN_MODEL 'st' in mppi_node.py) to recorded runs.  (2026-12-05)

Same replay and score as tyre_fit.py (RoboRacer_B_est_mf/mppi/tools, 2026-12-04; its loading, windowing, scoring
and model code are copied here unchanged, except that the steering lag is applied per candidate instead of at load):
from every start time (every 0.1 s, speed > 1 m/s, no joystick), the model is driven open loop for HORIZON seconds
by the steering the car really got (/drive, delayed by LAG, times STEER_GAIN) and the measured wheel speed, starting
at the model's steady state (as MPPI starts a rollout). Score: RMS error of the predicted heading change against the
IMU gyro at 1.0 s in corners (windows with |yaw rate| > 1 rad/s), plus the corner bias (> 0 = model turns MORE).

Fitted (coordinate search on grids, restarted until nothing moves): ST_C_SF, ST_C_SR, ST_I, steering lag, steering
gain. ST_MU is FIXED (--mu, e.g. from the circle test): in the linear range only mu*C_SF and mu*C_SR matter, and the
race laps say almost nothing about mu itself (tyre_fit.py: flat). --fit-mu searches it too.
Mass, CG and CG height stay at the mppi_params.yaml values: the yaw response depends on M/I, so ST_I absorbs a
mass error.

    python3 mppi/tools/tyre_fit_st.py mppi/data/<run1> mppi/data/<run2> ... [--mu 0.45] [--loro] [--json fit.json]
        --exclude-window <run name>:<t0>-<t1>   drop seconds (raw.npz time: 0 = first /drive), repeatable
        --pair                                   also print the C_SF x C_SR table at the best I / lag / gain

Output: the 12-03 car values as the baseline row, the best values, the implied understeer gradient
K = (1/C_SF - 1/C_SR) / (L mu g), the error profile along each parameter at the best point (flat = not
identifiable from these laps), and with --loro the leave-one-run-out fits (fit on all runs but one, score on that
one) with the spread of each parameter across folds. Every candidate is evaluated once on all windows and cached
per run, so --loro mostly reuses work.

MPPI note: the steering gain has no parameter in mppi_node.py (a gain other than 1.0 needs a code change), and the
lag here is command -> wheels as seen by the gyro; MPPI's delay_comp also covers pose latency and its own callback.
"""
import argparse
import json
import os
import time
from dataclasses import dataclass, replace

import numpy as np

G = 9.81

GRIDS = {
    'ST_C_SF': [3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 8.0, 10.0, 12.0],   # fine near 4-7: the error is steep there
    'ST_C_SR': [6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 14.0, 17.0, 20.0, 30.0, 50.0],
    'ST_I': [0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.10, 0.12, 0.15],
    'lag': [0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.24],
    'gain': [1.0, 1.03],
    'ST_MU': [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70],
}
BASELINE = dict(ST_C_SF=6.0, ST_C_SR=9.0, ST_I=0.06, lag=0.14, gain=1.0)   # car values 2026-12-03


@dataclass(frozen=True)
class Car:                      # mppi_params.yaml values (ST_*)
    LF: float = 0.155
    LR: float = 0.169
    H: float = 0.074
    M: float = 3.74
    I: float = 0.06
    V_MIN: float = 1.0
    ST_MU: float = 0.45
    ST_C_SF: float = 6.0
    ST_C_SR: float = 9.0


# ----------------------------------------------------------------------------------------------- model (as tyre_fit.py)
def f_st(r, beta, v, a, d, c):
    """'st' as in mppi_node.dynamics_st (clipped linear tyres): returns r_dot, beta_dot."""
    L = c.LF + c.LR
    vs = np.maximum(v, c.V_MIN)
    fz_f = c.M * (G * c.LR - a * c.H) / L
    fz_r = c.M * (G * c.LF + a * c.H) / L
    y_f = np.clip(c.ST_C_SF * (d - beta - c.LF * r / vs), -1, 1)
    y_r = np.clip(c.ST_C_SR * (-beta + c.LR * r / vs), -1, 1)
    f_f, f_r = c.ST_MU * fz_f * y_f, c.ST_MU * fz_r * y_r
    return (c.LF * f_f - c.LR * f_r) / c.I, (f_f + f_r) / (c.M * vs) - r


def steady_state(v, d, c):
    """MPPI's start: st_initial_state (yaw rate and slip at steady state)."""
    L = c.LF + c.LR
    vs = np.maximum(v, c.V_MIN)
    cf, cr, aymax = c.ST_MU * c.ST_C_SF, c.ST_MU * c.ST_C_SR, c.ST_MU * G
    k_us = (1 / cf - 1 / cr) / (L * G)
    r = np.clip(v * np.tan(d) / (L * (1 + k_us * v ** 2)), -aymax / vs, aymax / vs)
    beta = c.LR * r / vs - vs * r / (G * cr)
    low = v < c.V_MIN
    return np.where(low, v * np.tan(d) / L, r), np.where(low, np.arctan(c.LR * np.tan(d) / L), beta)


def predict_heading(c, V, A, D, dt, sub=4):
    """Heading change over the horizon for every start. V, A, D: (n_starts, n_steps) speed, accel, wheel angle."""
    n, k = V.shape
    L = c.LF + c.LR
    psi = np.zeros((n, k + 1))
    r, beta = steady_state(V[:, 0], D[:, 0], c)
    h = dt / sub
    for j in range(k):
        v, a, d = V[:, j], A[:, j], D[:, j]
        low = v < c.V_MIN
        r_kin, b_kin = v * np.tan(d) / L, np.arctan(c.LR * np.tan(d) / L)

        def deriv(r_, b_):
            rd, bd = f_st(r_, b_, v, a, d, c)
            return np.where(low, (r_kin - r_) / 0.1, rd), np.where(low, (b_kin - b_) / 0.1, bd)
        dpsi = 0.0
        for _ in range(sub):                      # RK4, as MPPI (yaw integrates r)
            k1r, k1b = deriv(r, beta)
            k2r, k2b = deriv(r + 0.5 * h * k1r, beta + 0.5 * h * k1b)
            k3r, k3b = deriv(r + 0.5 * h * k2r, beta + 0.5 * h * k2b)
            k4r, k4b = deriv(r + h * k3r, beta + h * k3b)
            dpsi = dpsi + h / 6 * (r + 2 * (r + 0.5 * h * k1r) + 2 * (r + 0.5 * h * k2r) + (r + h * k3r))
            r = r + h / 6 * (k1r + 2 * k2r + 2 * k3r + k4r)
            beta = beta + h / 6 * (k1b + 2 * k2b + 2 * k3b + k4b)
            bad = ~np.isfinite(r) | ~np.isfinite(beta)
            r, beta = np.where(bad, 0.0, r), np.where(bad, 0.0, beta)
        psi[:, j + 1] = psi[:, j] + dpsi
    return psi


# ----------------------------------------------------------------------------------------------- data (as tyre_fit.py)
def interval_mask(t, ts, gap=0.25):
    """True where t is within an interval covered by samples ts (gaps > gap split intervals)."""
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


def load_run(path, dt, excludes=()):
    """tyre_fit.load_run without the lag (the /drive table is kept; steer_at() applies a lag) + excluded seconds."""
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
    check = float('nan')
    if 'pf' in raw.files and len(raw['pf']) > 100:
        pf = raw['pf']
        yr = np.gradient(smooth(np.interp(t, pf[:, 0], np.unwrap(pf[:, 3])), 7), dt)
        gs = smooth(gz_raw - bias, 7)
        m = (v > 0.8) & (np.abs(yr) > 0.3) & (np.abs(yr) < 6)
        if m.sum() > 50:
            check = float(np.sum(gs[m] * yr[m]) / np.sum(gs[m] ** 2)) / scale
            if not 0.9 < check < 1.1:
                print(f'WARNING {path}: particle-filter heading rate / (gyro in deg/s) = {check:.3f}, expected ~1')
    gz = (gz_raw - bias) * scale
    acc = np.gradient(smooth(v, 9), dt)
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
    return dict(name=os.path.basename(os.path.normpath(path)), t=t, v=v, gz=gz, drive=drive[:, [0, 2]], acc=acc,
                ok=ok, gyro_check=check, gyro_bias=bias, excluded_s=n_excl * dt)


def windows(run, horizon, dt, every, min_v):
    """tyre_fit.windows, keeping the window start times so the steering can be re-sampled for every lag."""
    k = int(round(horizon / dt))
    step = max(1, int(round(every / dt)))
    idx = np.arange(0, len(run['t']) - k - 1, step)
    good = np.array([run['ok'][i:i + k + 1].all() and run['v'][i] > min_v for i in idx], bool)
    idx = idx[good]
    sl = idx[:, None] + np.arange(k)[None, :]
    meas = np.concatenate([np.zeros((len(idx), 1)), np.cumsum(run['gz'][sl] * dt, axis=1)], axis=1)
    return dict(V=run['v'][sl], A=np.clip(run['acc'][sl], -4, 4), T=run['t'][sl], meas=meas,
                corner=np.abs(run['gz'][sl]).max(axis=1) > 1.0, peak_ay=(np.abs(run['gz'][sl]) * run['v'][sl]).max(axis=1))


def steer_at(drive, T, lag):
    """The /drive steering in force at T - lag (zero-order hold), as tyre_fit.load_run."""
    i = np.searchsorted(drive[:, 0], T - lag, side='right') - 1
    return drive[np.clip(i, 0, None), 1]


# ----------------------------------------------------------------------------------------------- fit
class Evaluator:
    """Evaluates a parameter set once on ALL windows and caches per-run sums, so any subset of runs can be scored."""

    def __init__(self, w, run_id, drives, n_runs, base_car, dt, horizon):
        self.w, self.run_id, self.drives, self.n_runs = w, run_id, drives, n_runs
        self.car, self.dt, self.j = base_car, dt, int(round(horizon / dt))
        self.j5 = int(round(0.5 / dt))
        self.cache = {}
        self.n_eval, self.t_eval = 0, 0.0
        self._steer = {}

    def steer(self, lag):
        key = round(lag, 4)
        if key not in self._steer:
            S = np.empty_like(self.w['V'])
            for r in range(self.n_runs):
                m = self.run_id == r
                S[m] = steer_at(self.drives[r], self.w['T'][m], lag)
            self._steer[key] = S
        return self._steer[key]

    def stats(self, p):
        """Per-run [n_corner, sse_corner, sum signed err corner, n_all, sse_all, sse_0.5_corner] for params p."""
        key = tuple(round(p[k], 5) for k in sorted(p))
        if key not in self.cache:
            t0 = time.time()
            c = replace(self.car, ST_C_SF=p['ST_C_SF'], ST_C_SR=p['ST_C_SR'], I=p['ST_I'], ST_MU=p['ST_MU'])
            D = self.steer(p['lag']) * p['gain']
            psi = predict_heading(c, self.w['V'], self.w['A'], D, self.dt)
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
        return dict(rms_1_corner=float(np.sqrt(s[1] / nc)), bias_1_corner=float(s[2] / nc),
                    rms_1=float(np.sqrt(s[4] / max(s[3], 1))), rms_05_corner=float(np.sqrt(s[5] / nc)),
                    n_corner=int(s[0]))


def coord_search(ev, start, names, grids, runs, max_sweeps=8):
    """Cyclic coordinate search: each parameter in turn takes the grid value with the lowest corner RMS. After each
    sweep, diagonal steps in (C_SF, C_SR) grid neighbours: the understeer balance makes a diagonal valley there,
    which one-parameter-at-a-time steps can't follow."""
    p = dict(start)
    f = lambda q: ev.score(q, runs)['rms_1_corner']
    gf, gr = grids['ST_C_SF'], grids['ST_C_SR']
    for _ in range(max_sweeps):
        moved = False
        for n in names:
            best_v, best_s = p[n], f(p)
            for v in grids[n]:
                s = f({**p, n: v})
                if s < best_s - 1e-9:
                    best_v, best_s = v, s
            if best_v != p[n]:
                p[n], moved = best_v, True
        while p['ST_C_SF'] in gf and p['ST_C_SR'] in gr:
            i, j = gf.index(p['ST_C_SF']), gr.index(p['ST_C_SR'])
            cand = [(gf[i + di], gr[j + dj]) for di in (-1, 1) for dj in (-1, 1)
                    if 0 <= i + di < len(gf) and 0 <= j + dj < len(gr)]
            best_c, best_s = None, f(p)
            for cf, cr in cand:
                s = f({**p, 'ST_C_SF': cf, 'ST_C_SR': cr})
                if s < best_s - 1e-9:
                    best_c, best_s = (cf, cr), s
            if best_c is None:
                break
            p['ST_C_SF'], p['ST_C_SR'] = best_c
            moved = True
        if not moved:
            break
    return p


def k_us(p, car):
    return (1 / p['ST_C_SF'] - 1 / p['ST_C_SR']) / ((car.LF + car.LR) * p['ST_MU'] * G)


def fmt_row(name, p, s, car):
    return (f"{name:16s} {p['ST_MU']:5.2f} {p['ST_C_SF']:6.1f} {p['ST_C_SR']:6.1f} {p['ST_I']:6.3f} {p['lag']:5.2f} "
            f"{p['gain']:5.2f} {k_us(p, car):7.3f} | {s['rms_05_corner']:7.3f} {s['rms_1']:7.3f} {s['rms_1_corner']:8.3f} "
            f"{s['bias_1_corner']:+8.3f}")


HDR = (f"{'':16s} {'mu':>5s} {'C_SF':>6s} {'C_SR':>6s} {'I':>6s} {'lag':>5s} {'gain':>5s} {'K':>7s} | "
       f"{'0.5cnr':>7s} {'1.0all':>7s} {'1.0 cnr':>8s} {'bias cnr':>8s}")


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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', nargs='+', help='run folders with raw.npz')
    ap.add_argument('--mu', type=float, default=0.45, help='ST_MU, fixed (unless --fit-mu)')
    ap.add_argument('--fit-mu', action='store_true', help='also search ST_MU (grid --mu-grid)')
    ap.add_argument('--horizon', type=float, default=1.0)
    ap.add_argument('--every', type=float, default=0.1, help='start spacing [s]')
    ap.add_argument('--min-v', type=float, default=1.0)
    ap.add_argument('--exclude-window', action='append', metavar='RUN:T0-T1',
                    help='drop these seconds of a run (raw.npz time, 0 = first /drive); repeatable')
    ap.add_argument('--csf', default='', help='ST_C_SF grid (comma list)')
    ap.add_argument('--csr', default='', help='ST_C_SR grid')
    ap.add_argument('--inertia', default='', help='ST_I grid')
    ap.add_argument('--lags', default='', help='steering lag grid [s]')
    ap.add_argument('--gains', default='', help='steering gain grid (wheel angle / command)')
    ap.add_argument('--mu-grid', default='', help='ST_MU grid for --fit-mu')
    ap.add_argument('--loro', action='store_true', help='leave-one-run-out check')
    ap.add_argument('--pair', action='store_true', help='C_SF x C_SR table at the best I / lag / gain')
    ap.add_argument('--json', default='')
    a = ap.parse_args()
    dt = 0.02
    t_start = time.time()

    grids = dict(GRIDS)
    grids['ST_C_SF'] = grid_arg(a.csf, grids['ST_C_SF'])
    grids['ST_C_SR'] = grid_arg(a.csr, grids['ST_C_SR'])
    grids['ST_I'] = grid_arg(a.inertia, grids['ST_I'])
    grids['lag'] = grid_arg(a.lags, grids['lag'])
    grids['gain'] = grid_arg(a.gains, grids['gain'])
    grids['ST_MU'] = grid_arg(a.mu_grid, grids['ST_MU'])
    names = ['lag', 'gain', 'ST_C_SF', 'ST_C_SR', 'ST_I'] + (['ST_MU'] if a.fit_mu else [])

    excl = parse_excludes(a.exclude_window)
    runs = []
    for pth in a.runs:
        nm = os.path.basename(os.path.normpath(pth))
        runs.append(load_run(pth, dt, excl.get(nm, ())))
    unknown = set(excl) - {r['name'] for r in runs}
    if unknown:
        raise SystemExit(f'--exclude-window names runs that were not given: {sorted(unknown)}')
    W = [windows(r, a.horizon, dt, a.every, a.min_v) for r in runs]
    keep = [i for i, x in enumerate(W) if len(x['V']) > 0]
    for r, x in zip(runs, W):
        print(f"{r['name']}: {len(x['V'])} windows ({int(x['corner'].sum())} in corners), PF heading rate / gyro "
              f"{r['gyro_check']:.3f} (expect ~1), v max {r['v'].max():.2f}"
              + (f", {r['excluded_s']:.1f} s excluded" if r['excluded_s'] else '')
              + ('  -> NO WINDOWS, dropped' if len(x['V']) == 0 else ''))
    runs, W = [runs[i] for i in keep], [W[i] for i in keep]
    if not runs:
        raise SystemExit('no usable windows (speed > --min-v, no joystick)')
    w = {k: np.concatenate([x[k] for x in W]) for k in W[0]}
    run_id = np.concatenate([np.full(len(x['V']), i) for i, x in enumerate(W)])
    print(f"total {len(w['V'])} windows, {int(w['corner'].sum())} in corners; peak |gyro| x v (99th pct) "
          f"{np.percentile(w['peak_ay'], 99):.2f} m/s^2")

    car = Car()
    ev = Evaluator(w, run_id, [r['drive'] for r in runs], len(runs), car, dt, a.horizon)
    all_runs = range(len(runs))
    base = dict(BASELINE, ST_MU=a.mu)
    base_car = dict(BASELINE, ST_MU=Car.ST_MU)       # the car's values exactly (mu 0.45 as in mppi_params.yaml)
    best = coord_search(ev, base, names, grids, all_runs)

    print(f"\nheading error RMS [rad]; corner = |yaw rate| > 1 rad/s; bias > 0 = model turns MORE than the car; "
          f"K = understeer gradient [s^2/m]")
    print(HDR)
    print(fmt_row('car 12-03', base_car, ev.score(base_car, all_runs), car))
    if a.mu != Car.ST_MU:
        print(fmt_row('12-03 @ --mu', base, ev.score(base, all_runs), car))
    sb = ev.score(best, all_runs)
    print(fmt_row('BEST', best, sb, car))
    print(f"identifiable in the linear range: mu*C_SF = {best['ST_MU'] * best['ST_C_SF']:.2f}, "
          f"mu*C_SR = {best['ST_MU'] * best['ST_C_SR']:.2f} [1/rad]: keep these products if ST_MU changes later")

    # profile along each parameter at the best point
    print(f"\nprofile at the best point: corner RMS at {a.horizon} s for each grid value (* = best); "
          f"spread < 0.005 rad = flat, not identifiable here")
    profiles = {}
    for n in names:
        vals = [(v, ev.score({**best, n: v}, all_runs)['rms_1_corner']) for v in grids[n]]
        profiles[n] = vals
        spread = max(s for _, s in vals) - min(s for _, s in vals)
        cells = '  '.join(f"{v:g}{'*' if v == best[n] else ''}:{s:.3f}" for v, s in vals)
        edge = '  EDGE OF GRID: widen it' if best[n] in (grids[n][0], grids[n][-1]) and len(grids[n]) > 2 else ''
        print(f"  {n:8s} spread {spread:.3f}{' FLAT' if spread < 0.005 else ''}{edge}\n      {cells}")

    pair = None
    if a.pair:
        print(f"\nC_SF x C_SR corner RMS at {a.horizon} s (I {best['ST_I']}, lag {best['lag']}, gain {best['gain']}, "
              f"mu {best['ST_MU']}): a diagonal valley = only the understeer balance is identified")
        pair = np.array([[ev.score({**best, 'ST_C_SF': f, 'ST_C_SR': r}, all_runs)['rms_1_corner']
                          for r in grids['ST_C_SR']] for f in grids['ST_C_SF']])
        print('  C_SF\\C_SR ' + ''.join(f'{r:7.1f}' for r in grids['ST_C_SR']))
        for f, row in zip(grids['ST_C_SF'], pair):
            print(f'  {f:8.1f}  ' + ''.join(f'{x:7.3f}' for x in row))

    folds = []
    if a.loro:
        if len(runs) < 3:
            print('\n--loro needs at least 3 runs: skipped')
        else:
            print(f"\nleave-one-run-out: fit on the other runs, score on the held-out run (baseline = car 12-03)")
            print(f"  {'held out':22s} {'C_SF':>6s} {'C_SR':>6s} {'I':>6s} {'lag':>5s} {'gain':>5s}"
                  + (f" {'mu':>5s}" if a.fit_mu else '') + f" | {'fit cnr':>8s} {'base cnr':>8s} {'bias fit':>8s}")
            for i in all_runs:
                tr = [j for j in all_runs if j != i]
                p = coord_search(ev, best, names, grids, tr)
                s_fit, s_base = ev.score(p, [i]), ev.score(base_car, [i])
                folds.append(dict(held_out=runs[i]['name'], params=p, held_out_score=s_fit, held_out_baseline=s_base))
                print(f"  {runs[i]['name']:22s} {p['ST_C_SF']:6.1f} {p['ST_C_SR']:6.1f} {p['ST_I']:6.3f} {p['lag']:5.2f} "
                      f"{p['gain']:5.2f}" + (f" {p['ST_MU']:5.2f}" if a.fit_mu else '')
                      + f" | {s_fit['rms_1_corner']:8.3f} {s_base['rms_1_corner']:8.3f} {s_fit['bias_1_corner']:+8.3f}")
            print('  spread across folds (min .. max):')
            for n in names:
                vs = [f['params'][n] for f in folds]
                print(f"    {n:8s} {min(vs):g} .. {max(vs):g}{'  (same in every fold)' if min(vs) == max(vs) else ''}")
            n_better = sum(f['held_out_score']['rms_1_corner'] < f['held_out_baseline']['rms_1_corner'] for f in folds)
            print(f"  held-out run better than the 12-03 values in {n_better} of {len(folds)} folds")

    print(f"\n{ev.n_eval} model evaluations, {ev.t_eval:.0f} s in the model, {time.time() - t_start:.0f} s total")
    if a.json:
        json.dump(dict(runs=[r['name'] for r in runs], horizon=a.horizon, mu_fixed=None if a.fit_mu else a.mu,
                       n_windows=int(len(w['V'])), n_corner=int(w['corner'].sum()), grids=grids,
                       excludes={k: v for k, v in excl.items()},
                       baseline=dict(params=base_car, score=ev.score(base_car, all_runs)),
                       best=dict(params=best, score=sb, K_us=k_us(best, car),
                                 mu_C_SF=best['ST_MU'] * best['ST_C_SF'], mu_C_SR=best['ST_MU'] * best['ST_C_SR']),
                       profiles={n: [[v, s] for v, s in vals] for n, vals in profiles.items()},
                       pair=None if pair is None else dict(C_SF=grids['ST_C_SF'], C_SR=grids['ST_C_SR'],
                                                           rms_1_corner=pair.tolist()),
                       loro=folds), open(a.json, 'w'), indent=1)
        print('json', a.json)


if __name__ == '__main__':
    main()
