#!/usr/bin/env python3
"""Replay recorded runs through estimator 1C (ekf1c_core.Filter1C, the code the ekf1c node runs). No ROS needed.

    python3 state_estimation/tools/replay_1c.py <run folder or raw.npz> [...] [--no-residual] [--csv out.csv]

Input: raw.npz of mppi/tools/run_recorder_real.py (times = receive times, 0 = first /drive):
    wheel (t, v), imu (t, gyro z in deg/s), cmd_out (t, speed, steer; the mux output, recorded from 2026-12-17),
    drive / teleop (older runs, no cmd_out: /teleop wins while it is fresh, else /drive), vesc (t, V_in, ...)
Each wheel-speed and gyro sample goes through Filter1C.measure in time order, with the commands and battery voltage
received up to then, and the node's dropout timer (predict every 20 ms after dropout_after s without sensors).

Reports per run:
    the filter's own health: updates, late / dropped messages, resets, share of predict steps without commands,
        innovation RMS and NIS (about 1 if the tuned noise fits this run), time per message
    prediction 200 ms ahead from the filter's estimate, commands held at the last one received (as live), against
        the gyro-integrated heading and the wheel speed, on clean driving (v > 0.5 m/s, fresh commands, no sensor gap),
        for the model and for "hold v and yaw rate" from the same estimate (what 1A's model would do with it)
Older runs replayed from /drive do not know when the deadman was released (MPPI's commands then did not reach the
car), so their no-command share is too low and the model briefly fights the wheel speed there; cmd_out fixes that.
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from state_estimation import model_1c as M  # noqa: E402
from state_estimation.ekf1c_core import Filter1C  # noqa: E402

CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'config')
AHEAD, H = 0.2, 0.005
TELEOP_FRESH = 0.2


def load(path):
    path = os.path.join(path, 'raw.npz') if os.path.isdir(path) else path
    z = np.load(path)
    get = lambda k, n: z[k] if k in z.files and len(z[k]) else np.zeros((0, n))   # noqa: E731
    w, im, ve = get('wheel', 2), get('imu', 2), get('vesc', 7)
    w, im = w[np.argsort(w[:, 0], kind='stable')], im[np.argsort(im[:, 0], kind='stable')]
    rest = np.abs(np.interp(im[:, 0], w[:, 0], w[:, 1])) < 0.02
    quiet = rest & (np.abs(im[:, 1]) < 5.0)
    bias = float(np.median(im[quiet, 1])) if quiet.sum() > 50 else 0.0      # sensor_prep calibrates at start-up
    gyro = np.column_stack([im[:, 0], np.deg2rad(im[:, 1] - bias)])
    cmd, src = get('cmd_out', 3), 'cmd_out (mux output)'
    if not len(cmd):
        dr, te = get('drive', 3), get('teleop', 3)
        if len(te):                       # /teleop wins the mux while it is fresh
            fresh = np.zeros(len(dr), bool)
            j = np.searchsorted(te[:, 0], dr[:, 0], side='right') - 1
            ok = j >= 0
            fresh[ok] = dr[ok, 0] - te[j[ok], 0] <= TELEOP_FRESH
            dr = dr[~fresh]
        cmd = np.concatenate([dr, te])
        cmd, src = cmd[np.argsort(cmd[:, 0], kind='stable')], '/drive, /teleop while fresh (no cmd_out)'
    return dict(name=os.path.basename(os.path.dirname(os.path.abspath(path))), wheel=w, gyro=gyro, cmd=cmd,
                vbat=ve[:, :2], cmd_src=src, teleop=get('teleop', 3))


def make_filter(residual=True):
    import yaml
    with open(os.path.join(CONFIG, 'ekf1c.yaml')) as f:
        c = yaml.safe_load(f)['ekf1c']['ros__parameters']
    from dataclasses import fields
    from state_estimation.ekf1c_core import Noise1C
    p = M.Params1C(**{f.name: float(c[f.name]) for f in fields(M.Params1C)})
    noise = Noise1C(**{f.name: float(c[f.name]) for f in fields(Noise1C) if f.name != 'p0'})
    net = M.Residual.from_json(os.path.join(CONFIG, 'ekf1c_residual.json')) if residual and c['use_residual'] else None
    f = Filter1C(p, noise, net, sub=int(c['sub']), h_max=float(c['h_max']), cmd_timeout=float(c['cmd_timeout']),
                 late_tolerance=float(c['late_tolerance']), reset_gap=float(c['reset_gap']))
    return f, float(c['dropout_after']), float(c['max_dropout'])


def ahead(f, horizon=AHEAD, h=H, hold=False):
    """Mean-only prediction from the filter's estimate with the inputs it has now (commands held at the last one)."""
    X = f.X.copy()
    for k in range(int(round(horizon / h))):
        if hold:
            X[M.IPSI] += h * X[M.IR]
            continue
        inp = f.inputs(f.t + k * h)
        X = X + h * M.deriv(X[None], inp, f.p, f.net if inp is not None else None, commands=inp is not None)[0]
    return X


def replay(run, residual=True):
    f, dropout_after, max_dropout = make_filter(residual)
    ev = np.concatenate([np.column_stack([run['wheel'], np.zeros(len(run['wheel']))]),
                         np.column_stack([run['gyro'], np.ones(len(run['gyro']))])])
    ev = ev[np.lexsort((ev[:, 2], ev[:, 0]))]
    cmd, vb = run['cmd'], run['vbat']
    ic = ib = 0
    nu = {0: [], 1: []}
    S = {0: [], 1: []}
    starts, n_drop_pred, t_last, n_wheel = [], 0, None, 0
    cpu = 0.0
    for t, y, kind in ev:
        if t_last is not None and t - t_last > dropout_after and f.ready:        # the node's dropout timer
            tick = t_last + dropout_after
            while tick < t and tick - t_last <= max_dropout:
                f.predict_to(tick)
                n_drop_pred += 1
                tick += 0.02
        while ic < len(cmd) and cmd[ic, 0] <= t:
            f.add_command(cmd[ic, 0], cmd[ic, 1], cmd[ic, 2])
            ic += 1
        while ib < len(vb) and vb[ib, 0] <= t:
            f.add_battery(vb[ib, 0], vb[ib, 1])
            ib += 1
        c0 = time.perf_counter()
        r = f.measure(t, 'wheel' if kind == 0 else 'gyro', y)
        cpu += time.perf_counter() - c0
        t_last = t
        if r is None or r['status'] == 'reset':
            continue
        if not np.isfinite(f.X).all():
            raise RuntimeError(f"{run['name']}: non-finite state at t = {t:.2f} s")
        if abs(f.X[M.IV]) > 0.5:
            nu[int(kind)].append(r['innovation'])
            S[int(kind)].append(r['S'])
        if kind == 0:
            n_wheel += 1
            if n_wheel % 5 == 0 and f.X[M.IV] > 0.5 and f.inputs(t) is not None:
                starts.append((t, ahead(f), ahead(f, hold=True), f.X[M.IPSI]))
    return f, nu, S, starts, n_drop_pred, cpu, len(ev)


def score_ahead(run, starts):
    """Prediction errors at +AHEAD on clean windows: (model, hold) RMS of speed [m/s], heading all / corners [deg]."""
    w, g, cmd, te = run['wheel'], run['gyro'], run['cmd'], run['teleop']
    rows = []
    for t0, Xm, Xh, psi0 in starts:
        t1 = t0 + AHEAD
        if t1 > w[-1, 0] or t1 > g[-1, 0]:
            continue
        ww = w[(w[:, 0] >= t0 - 0.3) & (w[:, 0] <= t1)]
        gg = g[(g[:, 0] >= t0) & (g[:, 0] <= t1)]
        cc = cmd[(cmd[:, 0] >= t0 - 0.3) & (cmd[:, 0] <= t0)]
        if len(ww) < 10 or ww[:, 1].min() < 0.5 or np.diff(ww[:, 0]).max() > 0.1 or len(gg) < 5:
            continue
        if not len(cc) or t0 - cc[-1, 0] > 0.25 or (len(te) and np.any(np.abs(te[:, 0] - t0) < 0.5)):
            continue
        tt = np.linspace(t0, t1, 41)
        r = np.interp(tt, g[:, 0], g[:, 1])
        psi = float(np.sum(0.5 * (r[1:] + r[:-1]) * np.diff(tt)))
        v1 = float(np.interp(t1, w[:, 0], w[:, 1]))
        rows.append((Xm[M.IV] - v1, Xm[M.IPSI] - psi0 - psi, Xh[M.IV] - v1, Xh[M.IPSI] - psi0 - psi, np.abs(r).max()))
    a = np.array(rows).reshape(-1, 5)
    if not len(a):
        return None
    c = a[:, 4] > 1.0
    rms = lambda x: float(np.sqrt(np.mean(x ** 2))) if len(x) else float('nan')   # noqa: E731
    return dict(n=len(a), n_corner=int(c.sum()), v_model=rms(a[:, 0]), v_hold=rms(a[:, 2]),
                psi_model=np.rad2deg(rms(a[:, 1])), psi_hold=np.rad2deg(rms(a[:, 3])),
                psi_c_model=np.rad2deg(rms(a[c, 1])), psi_c_hold=np.rad2deg(rms(a[c, 3])))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--no-residual', action='store_true', help='physics only ("1C + tyre")')
    ap.add_argument('--csv', help='write one row per run')
    a = ap.parse_args()
    out = []
    for path in a.runs:
        run = load(path)
        f, nu, S, starts, n_drop, cpu, n_ev = replay(run, not a.no_residual)
        rms = lambda x: float(np.sqrt(np.mean(np.square(x)))) if len(x) else float('nan')   # noqa: E731
        nis = lambda k: float(np.mean(np.square(nu[k]) / np.array(S[k]))) if len(nu[k]) else float('nan')   # noqa
        c = f.c
        sc = score_ahead(run, starts) or {}
        row = dict(run=run['name'], duration_s=float(run['wheel'][-1, 0] - run['wheel'][0, 0]), messages=n_ev,
                   us_per_message=1e6 * cpu / max(n_ev, 1), late=c.late, dropped=c.dropped_old, resets=c.resets,
                   no_command_share=c.no_command / max(c.predicts, 1), dropout_predicts=n_drop,
                   innov_v_mm_s=1e3 * rms(nu[0]), innov_r=rms(nu[1]), nis_v=nis(0), nis_r=nis(1),
                   bias_end=float(f.X[M.IB]), cmd_src=run['cmd_src'], **sc)
        out.append(row)
        print(f"{row['run']}: {row['duration_s']:.0f} s, {n_ev} messages ({row['us_per_message']:.0f} us each), "
              f"late {c.late}, dropped {c.dropped_old}, resets {c.resets}, no commands {100 * row['no_command_share']:.0f} %"
              f" of predict steps, dropout predicts {n_drop}")
        print(f"    innovations: speed {row['innov_v_mm_s']:.1f} mm/s (NIS {row['nis_v']:.2f}), yaw rate "
              f"{row['innov_r']:.3f} rad/s (NIS {row['nis_r']:.2f}); commands from {run['cmd_src']}")
        if sc:
            print(f"    200 ms ahead ({sc['n']} starts, {sc['n_corner']} in corners): speed {1e3 * sc['v_model']:.0f} "
                  f"mm/s (hold {1e3 * sc['v_hold']:.0f}), heading {sc['psi_model']:.2f} deg (hold {sc['psi_hold']:.2f}),"
                  f" in corners {sc['psi_c_model']:.2f} deg (hold {sc['psi_c_hold']:.2f})")
    if a.csv:
        import csv
        keys = sorted({k for r in out for k in r}, key=lambda k: list(out[0]).index(k) if k in out[0] else 99)
        with open(a.csv, 'w', newline='') as fh:
            wr = csv.DictWriter(fh, keys)
            wr.writeheader()
            wr.writerows(out)


if __name__ == '__main__':
    main()
