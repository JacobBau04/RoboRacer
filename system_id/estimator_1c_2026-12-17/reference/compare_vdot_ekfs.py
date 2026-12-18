#!/usr/bin/env python3
"""Compare three EKF1 variants against ground truth on recorded runs (evaluator-side; reads truth).

  1. robot_localization: /ekf1/odometry as recorded live in the run
  2. shadow a = 0:      student_ekf replayed from the bag's /prep/* topics (as tools/shadow_replay.py)
  3. shadow gym-accel:  same, plus a = gym speed controller(v, v_cmd) with v_cmd from /drive

Usage: compare_vdot_ekfs.py <run_dir> [<run_dir> ...] [--q-v-accel 0.5 0.1 0.02] [--skip 5]
Prints mean and std of the v and yaw-rate errors (estimate - truth) per run and pooled.

Fair scoring: all three are scored at the SAME instants, robot_localization's output stamps (50 Hz,
each one a gyro stamp). At each instant the shadows have processed exactly the measurements stamped
at or before it (stamp order), then are predicted forward to the instant if their last measurement is
older. So every filter is scored at the same time with the same sensor information.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from stage1_estimation.bag_io import read_bag, odom_array  # noqa: E402
from stage1_estimation.params import ModelParams, ShadowNoise  # noqa: E402
from stage1_estimation.shadow_core import ShadowFilter  # noqa: E402
from stage1_estimation.shadow_accel import ShadowFilterAccel  # noqa: E402


def load(run_dir):
    topics = ['/prep/wheel_twist', '/prep/imu', '/prep/steering', '/drive', '/ground_truth/odom', '/ekf1/odometry']
    b = read_bag(os.path.join(run_dir, 'bag'), topics)
    st = lambda m: m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec  # noqa: E731
    ev = []
    for r, m in b['/prep/wheel_twist']:
        ev.append((r, st(m), 'speed', m.twist.twist.linear.x, m.twist.covariance[0]))
    for r, m in b['/prep/imu']:
        ev.append((r, st(m), 'gyro', m.angular_velocity.z, m.angular_velocity_covariance[8]))
    for r, m in b['/prep/steering']:
        ev.append((r, st(m), 'steer', m.drive.steering_angle, 0.0))
    for r, m in b['/drive']:                   # the MPC leaves the stamp empty: use the receive time
        ev.append((r, st(m) or r, 'cmd', m.drive.speed, 0.0))
    ev.sort(key=lambda e: e[0])
    return ev, odom_array(b['/ground_truth/odom']), odom_array(b['/ekf1/odometry'])


ORDER = {'steer': 0, 'cmd': 0, 'speed': 1, 'gyro': 1}   # at equal stamps: inputs before updates


def state_at(f, t):
    """(v, omega) of filter f at time t, predicting forward without changing the filter."""
    if f.mu is None:
        return np.nan, np.nan
    if f.t >= t:
        return f.mu[3], f.mu[4]
    saved = (f.mu.copy(), f.Sigma.copy(), f.t)
    f._predict_to(t)
    out = (f.mu[3], f.mu[4])
    f.mu, f.Sigma, f.t = saved
    return out


def replay_at(ev, f, q):
    """Replay in STAMP order; return (v, omega) at each query time q (sorted) and mean NIS per sensor."""
    out = np.full((len(q), 2), np.nan)
    nis = {'speed': [], 'gyro': []}
    qi = 0
    for _, t, kind, y, R in sorted(ev, key=lambda e: (e[1], ORDER[e[2]])):
        while qi < len(q) and q[qi] < t:      # everything stamped <= q[qi] has been processed
            out[qi] = state_at(f, q[qi])
            qi += 1
        if kind == 'steer':
            f.add_steering(t, y)
        elif kind == 'cmd':
            if hasattr(f, 'add_command'):
                f.add_command(t, y)
        else:
            d = f.measure(t, kind, y, R)
            if d is not None:
                nis[kind].append(d['nis'])
    while qi < len(q):
        out[qi] = state_at(f, q[qi])
        qi += 1
    return out, {k: float(np.mean(v)) for k, v in nis.items()}


def errors(t, v, w, tr, t0, skip):
    m = (t - t0 > skip) & np.isfinite(v)
    return v[m] - np.interp(t[m], tr[:, 0], tr[:, 4]), w[m] - np.interp(t[m], tr[:, 0], tr[:, 6])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--q-v-accel', type=float, nargs='+', default=[0.5, 0.1, 0.02])
    ap.add_argument('--skip', type=float, default=5.0)
    a = ap.parse_args()

    names = ['robot_localization', 'shadow a=0'] + [f'shadow gym-accel q_v={q:g}' for q in a.q_v_accel]
    pooled = {n: ([], []) for n in names}
    for run in a.runs:
        ev, tr, rl = load(run)
        t0 = tr[0, 0]
        q = rl[:, 0]                           # robot_localization's output stamps = scoring instants
        res = {'robot_localization': (q, rl[:, 4], rl[:, 6], None)}
        o, nis = replay_at(ev, ShadowFilter(ModelParams(), ShadowNoise()), q)
        res['shadow a=0'] = (q, o[:, 0], o[:, 1], nis)
        for qv in a.q_v_accel:
            qd = list(ShadowNoise().q_diag)
            qd[3] = qv
            o, nis = replay_at(ev, ShadowFilterAccel(ModelParams(), ShadowNoise(tuple(qd))), q)
            res[f'shadow gym-accel q_v={qv:g}'] = (q, o[:, 0], o[:, 1], nis)
        print(f'\n== {run}')
        for n in names:
            t, v, w, nis = res[n]
            ev_, ew = errors(t, v, w, tr, t0, a.skip)
            pooled[n][0].append(ev_)
            pooled[n][1].append(ew)
            extra = f'  NIS speed {nis["speed"]:.2f} gyro {nis["gyro"]:.2f}' if nis else ''
            print(f'{n:30s} v err mean {ev_.mean():+.4f} std {ev_.std():.4f} | '
                  f'yaw-rate err mean {ew.mean():+.4f} std {ew.std():.4f}{extra}')
    if len(a.runs) > 1:
        print('\n== pooled')
        for n in names:
            ev_, ew = np.concatenate(pooled[n][0]), np.concatenate(pooled[n][1])
            print(f'{n:30s} v err mean {ev_.mean():+.4f} std {ev_.std():.4f} | '
                  f'yaw-rate err mean {ew.mean():+.4f} std {ew.std():.4f}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
