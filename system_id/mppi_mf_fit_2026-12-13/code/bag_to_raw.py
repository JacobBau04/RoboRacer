#!/usr/bin/env python3
"""Make a raw.npz (the run recorder's car arrays) from a run's bag, for runs that have only a bag.  (2026-12-13)

Some 2026-12-06 runs (11-42-34, 12-48-42, 14-38-36, 16-43-42, 18-20-05 and the race run 19-07-41) have only
bag/bag_0.mcap: the recorder stopped before it wrote raw.npz. Four of those bags were never closed (no index, no
metadata.yaml); rosbag2 still reads them in file order, so every array is sorted by time here.

Writes <out>/<run>/raw.npz with the arrays tyre_fit_mf.py reads, in the recorder's layout
(mppi/tools/run_recorder_real.py read_car_topics; time 0 = the first /drive message):
    drive        t, speed, steering            /drive
    wheel        t, vx                         /odom (VESC wheel speed)
    imu          t, gyro z [deg/s]             /sensors/imu/raw
    vesc         t, V_in, I_motor, I_in, duty, ERPM, fault     /sensors/core
    teleop       t, speed, steering            /teleop (joystick)
    initialpose  t, x, y, yaw                  /initialpose
    pf           t, x, y, yaw, vx, sx, sy, syaw  /pf/pose/odom
It never writes into the run folder (the run records stay as they were).

    source /opt/ros/jazzy/setup.bash
    python3 bag_to_raw.py --out ../derived <run folder> [<run folder> ...]
"""
import argparse
import math
import os
import sys

import numpy as np

COLS = dict(drive=3, wheel=2, imu=2, vesc=7, teleop=3, initialpose=4, pf=8)


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def find_mcap(run):
    b = os.path.join(run, 'bag')
    files = sorted(f for f in os.listdir(b) if f.endswith('.mcap')) if os.path.isdir(b) else []
    if not files:
        raise FileNotFoundError(f'{run}: no bag/*.mcap')
    return [os.path.join(b, f) for f in files]


def read_bag(files):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    topics = {'/drive': 'drive', '/odom': 'wheel', '/sensors/imu/raw': 'imu', '/sensors/core': 'vesc',
              '/teleop': 'teleop', '/initialpose': 'initialpose', '/pf/pose/odom': 'pf'}
    rows = {k: [] for k in COLS}
    for f in files:
        reader = rosbag2_py.SequentialReader()
        reader.open(rosbag2_py.StorageOptions(uri=f, storage_id='mcap'), rosbag2_py.ConverterOptions('cdr', 'cdr'))
        types = {t.name: get_message(t.type) for t in reader.get_all_topics_and_types()}
        reader.set_filter(rosbag2_py.StorageFilter(topics=[t for t in topics if t in types]))
        while reader.has_next():
            topic, data, t_ns = reader.read_next()
            t = t_ns * 1e-9
            m = deserialize_message(data, types[topic])
            k = topics[topic]
            if k in ('drive', 'teleop'):
                rows[k].append((t, m.drive.speed, m.drive.steering_angle))
            elif k == 'wheel':
                rows[k].append((t, m.twist.twist.linear.x))
            elif k == 'imu':
                rows[k].append((t, m.angular_velocity.z))
            elif k == 'vesc':
                s = m.state
                rows[k].append((t, s.voltage_input, s.current_motor, s.current_input, s.duty_cycle, s.speed,
                                s.fault_code))
            elif k == 'initialpose':
                p = m.pose.pose.position
                rows[k].append((t, p.x, p.y, yaw_of(m.pose.pose.orientation)))
            elif k == 'pf':
                p, c = m.pose.pose.position, m.pose.covariance
                sd = np.sqrt(np.maximum([c[0], c[4], c[8]], 0.0))   # as the recorder: the PF's 3x3 cov
                rows[k].append((t, p.x, p.y, yaw_of(m.pose.pose.orientation), m.twist.twist.linear.x, *sd))
    out = {}
    for k, n in COLS.items():
        a = np.array(rows[k], dtype=float).reshape(-1, n)
        out[k] = a[np.argsort(a[:, 0], kind='stable')]
    if not len(out['drive']):
        raise ValueError('no /drive messages')
    t0 = out['drive'][0, 0]
    for a in out.values():
        a[:, 0] -= t0
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--out', required=True, help='folder for <run>/raw.npz (not the run folder)')
    ap.add_argument('--force', action='store_true', help='rewrite an existing output')
    a = ap.parse_args()
    for run in a.runs:
        name = os.path.basename(os.path.normpath(run))
        dst = os.path.join(a.out, name, 'raw.npz')
        if os.path.abspath(os.path.dirname(dst)) == os.path.abspath(run):
            sys.exit('--out must not be the runs folder')
        if os.path.exists(dst) and not a.force:
            print(f'{name}: {dst} exists (--force to redo)')
            continue
        try:
            arr = read_bag(find_mcap(run))
        except Exception as e:      # noqa: BLE001  (report and go on with the other runs)
            print(f'{name}: FAILED {e}')
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        np.savez_compressed(dst, **arr)
        d = arr['drive']
        print(f'{name}: {len(d)} /drive over {d[-1, 0]:.0f} s, ' +
              ', '.join(f'{k} {len(v)}' for k, v in arr.items() if k != 'drive') + f' -> {dst}')


if __name__ == '__main__':
    main()
