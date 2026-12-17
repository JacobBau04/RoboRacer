#!/usr/bin/env python3
"""Which dynamics model predicts the car best, and which MF_MU / MF_B_F fit it?  (2026-12-04, RoboRacer_B_est_mf)

Replays recorded runs (mppi/data/<run>/raw.npz from race3_real_debug_launch.py) open loop: from every start time
(every 0.1 s, speed > 1 m/s, no joystick), each model is driven for HORIZON seconds by the steering the car
really got (/drive, delayed by LAG) and the measured wheel speed, and starts the way MPPI starts a rollout
(yaw rate and slip at the model's steady state for that steering: MPPI has no yaw-rate measurement).
Score: RMS error of the predicted heading change against the IMU gyro (bias removed, scale calibrated on the
particle filter heading), at 0.5 s and 1.0 s, overall and in corners (|gyro| > 1 rad/s). MPPI plans 2 s, so
heading error over the first second is what matters most for where it thinks the car goes.

Models: 'kinematic' (bicycle, steering as sent), 'st' (linear tyres, the car's 12-03 values), 'st_mf' (Magic
Formula, a grid of MF_MU x MF_B_F). numpy only, so it runs on the Jetson too:

    python3 mppi/tools/tyre_fit.py mppi/data/<run1> mppi/data/<run2> ... [--png fit.png] [--json fit.json]
    options: --lag 0.14 (steering delay [s]) --horizon 1.0 --mu 0.40,0.47,... --bf 2.5,3.5,... --min-v 1.0

How to use the answer: the MF_MU / MF_B_F pair with the lowest corner error goes into the config (mppi_config:
MF_MU, MF_B_F). If the best MF_MU is at the edge of the grid, widen the grid. Laps at the speeds you will race
fit best; laps far below the limit say little about MF_MU (the error surface is flat in MF_MU: the script says so).
"""
import argparse
import json
import os
from dataclasses import dataclass, replace

import numpy as np

G = 9.81


@dataclass(frozen=True)
class Car:                      # mppi_params.yaml values (ST_*) and the MF defaults of mppi_node.py
    LF: float = 0.155
    LR: float = 0.169
    H: float = 0.074
    M: float = 3.74
    I: float = 0.06
    V_MIN: float = 1.0
    ST_MU: float = 0.45
    ST_C_SF: float = 6.0
    ST_C_SR: float = 9.0
    MF_MU: float = 0.47
    MF_B_F: float = 5.0
    MF_B_R: float = 10.0
    MF_C: float = 2.5
    MF_E: float = 1.0
    MF_EPS: float = -0.1
    MF_FZ0: float = 39.24
    STEER_GAIN: float = 1.0     # wheel angle / command


# ----------------------------------------------------------------------------------------------- models (numpy)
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


def mf_axle(alpha, fzw, mu, B, c):
    Ba = B * alpha
    D = 2.0 * mu * fzw * (1.0 + c.MF_EPS * fzw / c.MF_FZ0)
    return D * np.sin(c.MF_C * np.arctan(Ba - c.MF_E * (Ba - np.arctan(Ba))))


def f_mf(r, beta, v, a, d, c):
    """'st_mf' as in mppi_node.dynamics_st_mf (MF_COMBINED off, MF_KF_X 0.5): returns r_dot, beta_dot."""
    L = c.LF + c.LR
    vs = np.maximum(v, c.V_MIN)
    fz_f = c.M * (G * c.LR - a * c.H) / L
    fz_r = c.M * (G * c.LF + a * c.H) / L
    vx, vy = vs * np.cos(beta), vs * np.sin(beta)
    f_f = mf_axle(d - np.arctan2(vy + c.LF * r, vx), 0.5 * fz_f, c.MF_MU, c.MF_B_F, c)
    f_r = mf_axle(np.arctan2(c.LR * r - vy, vx), 0.5 * fz_r, c.MF_MU, c.MF_B_R, c)
    fx_f = fx_r = 0.5 * c.M * a
    r_dot = (c.LF * (f_f * np.cos(d) + fx_f * np.sin(d)) - c.LR * f_r) / c.I
    beta_dot = (f_f * np.cos(d - beta) + f_r * np.cos(beta) + fx_f * np.sin(d - beta) - fx_r * np.sin(beta)) / (c.M * vs) - r
    return r_dot, beta_dot


def steady_state(v, d, model, c):
    """MPPI's start: st_initial_state / st_mf_initial_state (yaw rate and slip at steady state)."""
    L = c.LF + c.LR
    vs = np.maximum(v, c.V_MIN)
    if model == 'st':
        cf, cr, aymax = c.ST_MU * c.ST_C_SF, c.ST_MU * c.ST_C_SR, c.ST_MU * G
    else:
        fzw_f, fzw_r = 0.5 * c.M * G * c.LR / L, 0.5 * c.M * G * c.LF / L
        kf, kr = 1 + c.MF_EPS * fzw_f / c.MF_FZ0, 1 + c.MF_EPS * fzw_r / c.MF_FZ0
        cf, cr = c.MF_MU * kf * c.MF_B_F * c.MF_C, c.MF_MU * kr * c.MF_B_R * c.MF_C
        aymax = c.MF_MU * G * min(kf, kr)
    k_us = (1 / cf - 1 / cr) / (L * G)
    r = np.clip(v * np.tan(d) / (L * (1 + k_us * v ** 2)), -aymax / vs, aymax / vs)
    beta = c.LR * r / vs - vs * r / (G * cr)
    low = v < c.V_MIN
    return np.where(low, v * np.tan(d) / L, r), np.where(low, np.arctan(c.LR * np.tan(d) / L), beta)


def predict_heading(model, c, V, A, D, dt, sub=4):
    """Heading change over the horizon for every start. V, A, D: (n_starts, n_steps) speed, accel, wheel angle."""
    n, k = V.shape
    L = c.LF + c.LR
    psi = np.zeros((n, k + 1))
    if model == 'kinematic':
        psi[:, 1:] = np.cumsum(V * np.tan(D) / L * dt, axis=1)
        return psi
    f = f_st if model == 'st' else f_mf
    r, beta = steady_state(V[:, 0], D[:, 0], model, c)
    h = dt / sub
    for j in range(k):
        v, a, d = V[:, j], A[:, j], D[:, j]
        low = v < c.V_MIN
        r_kin, b_kin = v * np.tan(d) / L, np.arctan(c.LR * np.tan(d) / L)

        def deriv(r_, b_):
            rd, bd = f(r_, b_, v, a, d, c)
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


# ----------------------------------------------------------------------------------------------- data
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


def load_run(path, lag, dt):
    raw = np.load(os.path.join(path, 'raw.npz'))
    drive, wheel, imu = raw['drive'], raw['wheel'], raw['imu']
    if len(imu) < 100 or len(wheel) < 100 or len(drive) < 100:
        raise ValueError(f'{path}: missing imu / wheel / drive')
    t = np.arange(max(drive[0, 0], imu[0, 0], wheel[0, 0]) + 1.0, min(drive[-1, 0], imu[-1, 0], wheel[-1, 0]) - 1.0, dt)
    v = np.interp(t, wheel[:, 0], wheel[:, 1])
    gz_raw = np.interp(t, imu[:, 0], imu[:, 1])
    # gyro: /sensors/imu/raw is in deg/s (VESC BMI160). Bias from standstill; the particle filter's heading
    # rate is only a sanity check of the scale (the plan quotes +-2 %): a big mismatch = wrong units / topic.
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
    i = np.searchsorted(drive[:, 0], t - lag, side='right') - 1
    steer = drive[np.clip(i, 0, None), 2]
    acc = np.gradient(smooth(v, 9), dt)
    ok = np.ones(len(t), bool)
    if 'teleop' in raw.files:
        ok &= ~interval_mask(t, raw['teleop'][:, 0])
    if 'initialpose' in raw.files:
        for t0 in raw['initialpose'][:, 0]:
            ok &= ~((t > t0 - 3) & (t < t0 + 5))
    return dict(name=os.path.basename(os.path.normpath(path)), t=t, v=v, gz=gz, steer=steer, acc=acc, ok=ok,
                gyro_check=check, gyro_bias=bias)


def windows(run, horizon, dt, every, min_v):
    k = int(round(horizon / dt))
    step = max(1, int(round(every / dt)))
    idx = np.arange(0, len(run['t']) - k - 1, step)
    good = np.array([run['ok'][i:i + k + 1].all() and run['v'][i] > min_v for i in idx], bool)
    idx = idx[good]
    sl = idx[:, None] + np.arange(k)[None, :]
    meas = np.concatenate([np.zeros((len(idx), 1)), np.cumsum(run['gz'][sl] * dt, axis=1)], axis=1)
    return dict(V=run['v'][sl], A=np.clip(run['acc'][sl], -4, 4), S=run['steer'][sl], meas=meas,
                corner=np.abs(run['gz'][sl]).max(axis=1) > 1.0, peak_ay=(np.abs(run['gz'][sl]) * run['v'][sl]).max(axis=1))


def score(pred, w, dt):
    out = {}
    for tau in (0.5, 1.0):
        j = int(round(tau / dt))
        if j >= pred.shape[1]:
            continue
        e = pred[:, j] - w['meas'][:, j]
        out[f'rms_{tau}'] = float(np.sqrt(np.mean(e ** 2)))
        out[f'rms_{tau}_corner'] = float(np.sqrt(np.mean(e[w['corner']] ** 2))) if w['corner'].any() else float('nan')
        out[f'bias_{tau}_corner'] = float(np.mean(np.sign(w['meas'][w['corner'], j]) * e[w['corner']])) if w['corner'].any() else float('nan')
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', nargs='+', help='run folders with raw.npz')
    ap.add_argument('--lag', type=float, default=0.14, help='steering delay command -> wheels [s]')
    ap.add_argument('--horizon', type=float, default=1.0)
    ap.add_argument('--every', type=float, default=0.1, help='start spacing [s]')
    ap.add_argument('--min-v', type=float, default=1.0)
    ap.add_argument('--mu', default='0.35,0.40,0.45,0.47,0.50,0.55,0.60,0.70')
    ap.add_argument('--bf', default='2.0,2.5,3.0,3.5,4.0,5.0,6.0,8.0')
    ap.add_argument('--steer-gain', type=float, default=1.0, help='wheel angle / command')
    ap.add_argument('--png', default='')
    ap.add_argument('--json', default='')
    a = ap.parse_args()
    dt = 0.02
    car = Car(STEER_GAIN=a.steer_gain)

    runs = [load_run(p, a.lag, dt) for p in a.runs]
    W = [windows(r, a.horizon, dt, a.every, a.min_v) for r in runs]
    w = {k: np.concatenate([x[k] for x in W]) for k in W[0]}
    for r, x in zip(runs, W):
        print(f"{r['name']}: {len(x['V'])} windows ({int(x['corner'].sum())} in corners), PF heading rate / gyro "
              f"{r['gyro_check']:.3f} (expect ~1), gyro bias {r['gyro_bias']:.3f}, v max {r['v'].max():.2f}")
    if len(w['V']) == 0:
        raise SystemExit('no usable windows (speed > --min-v, no joystick)')
    print(f"total {len(w['V'])} windows, {int(w['corner'].sum())} in corners; peak |gyro| x v in the data: "
          f"{np.percentile(w['peak_ay'], 99):.2f} m/s^2 (99th pct) -> MF_MU is only identifiable up to about "
          f"{np.percentile(w['peak_ay'], 99) / G:.2f}")
    D = w['S'] * car.STEER_GAIN
    res = {}
    for model in ('kinematic', 'st'):
        res[model] = score(predict_heading(model, car, w['V'], w['A'], D, dt), w, dt)
    mus = [float(x) for x in a.mu.split(',')]
    bfs = [float(x) for x in a.bf.split(',')]
    grid = np.full((len(mus), len(bfs)), np.nan)
    grid_all = np.full_like(grid, np.nan)
    for i, mu in enumerate(mus):
        for j, bf in enumerate(bfs):
            s = score(predict_heading('st_mf', replace(car, MF_MU=mu, MF_B_F=bf), w['V'], w['A'], D, dt), w, dt)
            grid[i, j] = s[f'rms_{a.horizon}_corner']
            grid_all[i, j] = s[f'rms_{a.horizon}']
            res[f'st_mf mu={mu} bf={bf}'] = s
    bi, bj = np.unravel_index(np.nanargmin(grid), grid.shape)
    best = dict(MF_MU=mus[bi], MF_B_F=bfs[bj], rms_corner=float(grid[bi, bj]))
    default = res.get('st_mf mu=0.47 bf=5.0') or res.get('st_mf mu=0.47 bf=3.5')
    print(f"\nheading error RMS [rad] (lag {a.lag} s, steer gain {car.STEER_GAIN}), corner = |yaw rate| > 1 rad/s;"
          f" bias > 0 = model turns MORE than the car")
    hdr = f"{'model':34s} {'0.5 s':>8s} {'0.5 s cnr':>10s} {'1.0 s':>8s} {'1.0 s cnr':>10s} {'bias 1.0 cnr':>13s}"
    print(hdr)
    rows = [('kinematic', res['kinematic']), ('st (car 12-03)', res['st'])]
    if default:
        rows.append(('st_mf default (0.47, 5.0)' if 'st_mf mu=0.47 bf=5.0' in res else 'st_mf (0.47, 3.5)', default))
    rows.append((f"st_mf best ({best['MF_MU']}, {best['MF_B_F']})", res[f"st_mf mu={best['MF_MU']} bf={best['MF_B_F']}"]))
    for name, s in rows:
        print(f"{name:34s} {s.get('rms_0.5', np.nan):8.3f} {s.get('rms_0.5_corner', np.nan):10.3f} "
              f"{s.get('rms_1.0', np.nan):8.3f} {s.get('rms_1.0_corner', np.nan):10.3f} {s.get('bias_1.0_corner', np.nan):13.3f}")
    print(f"\nst_mf corner RMS at {a.horizon} s over the grid (rows MF_MU, columns MF_B_F):")
    print('        ' + ''.join(f'{b:7.1f}' for b in bfs))
    for i, mu in enumerate(mus):
        print(f'{mu:6.2f}  ' + ''.join(f'{x:7.3f}' for x in grid[i]))
    flat_mu = np.nanmax(grid[:, bj]) - np.nanmin(grid[:, bj])
    print(f"\nbest: MF_MU {best['MF_MU']}, MF_B_F {best['MF_B_F']} (corner RMS {best['rms_corner']:.3f} rad). Spread "
          f"over MF_MU at that B_F: {flat_mu:.3f} rad" + ("  -> FLAT: MF_MU not identifiable from these laps"
                                                          if flat_mu < 0.01 else ""))
    if bi in (0, len(mus) - 1) or bj in (0, len(bfs) - 1):
        print('NOTE: the best value is at the edge of the grid: widen --mu / --bf')
    if a.json:
        json.dump(dict(runs=[r['name'] for r in runs], lag=a.lag, horizon=a.horizon, n_windows=int(len(w['V'])),
                       n_corner=int(w['corner'].sum()), best=best, results=res, mus=mus, bfs=bfs,
                       grid_corner=grid.tolist()), open(a.json, 'w'), indent=1)
        print('json', a.json)
    if a.png:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(13, 5))
        im = ax[0].imshow(grid, origin='lower', aspect='auto', cmap='viridis')
        ax[0].set_xticks(range(len(bfs)), [str(b) for b in bfs])
        ax[0].set_yticks(range(len(mus)), [str(m) for m in mus])
        ax[0].set_xlabel('MF_B_F')
        ax[0].set_ylabel('MF_MU')
        ax[0].plot(bj, bi, 'r*', ms=14)
        fig.colorbar(im, ax=ax[0], label=f'heading RMS at {a.horizon} s in corners [rad]')
        ax[0].set_title('st_mf fit')
        names = [n for n, _ in rows]
        x = np.arange(len(names))
        ax[1].bar(x - 0.2, [s.get('rms_1.0', np.nan) for _, s in rows], 0.4, label='all')
        ax[1].bar(x + 0.2, [s.get('rms_1.0_corner', np.nan) for _, s in rows], 0.4, label='corners')
        ax[1].set_xticks(x, names, rotation=15, fontsize=8)
        ax[1].set_ylabel(f'heading RMS at {a.horizon} s [rad]')
        ax[1].legend()
        ax[1].set_title(', '.join(r['name'] for r in runs), fontsize=8)
        fig.tight_layout()
        fig.savefig(a.png, dpi=110)
        print('plot', a.png)


if __name__ == '__main__':
    main()
