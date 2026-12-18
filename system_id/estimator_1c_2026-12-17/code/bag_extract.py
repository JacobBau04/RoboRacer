"""Stage 0: pull what raw.npz does not have out of the original race-day bags. No ROS needed.

    pip install rosbags
    python bag_extract.py --bags <folder that contains the run folders> [--list] [--out ../extracted]

For every bag found (*.mcap, searched recursively) writes <out>/<run>/extra.npz:
    scan        (n, beams) ranges [m], float32       scan_stamp   sensor time stamps
    scan_rx     receive times                        scan_geom    angle_min, angle_increment, range_min, range_max
    imu         t_stamp, t_rx, ax, ay, az [as published: g or m/s^2, see imu_unit], gx, gy, gz [deg/s]
    ekf1        t_stamp, t_rx, vx, yaw rate          /ekf1/odometry, filter 1A as it ran live (empty in pf runs)
    wheel       t_stamp, t_rx, vx                    /odom
    t0          receive time of the first /drive: raw.npz time = receive time - t0
A bag that was never closed (the recorder was killed) has no index. If rosbags refuses it, the error says so:
`mcap recover bad.mcap -o good.mcap` (the mcap command line tool) repairs it.
"""
import argparse
import os
from pathlib import Path

import numpy as np

TOPICS = {'/drive', '/scan', '/sensors/imu/raw', '/ekf1/odometry', '/odom'}


def stamp(m):
    return m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec


def read(path):
    from rosbags.highlevel import AnyReader
    from rosbags.typesys import Stores, get_typestore
    o = {k: [] for k in ('scan', 'scan_stamp', 'scan_rx', 'imu', 'ekf1', 'wheel')}
    geom, t0 = None, None
    with AnyReader([Path(path)], default_typestore=get_typestore(Stores.ROS2_JAZZY)) as rd:
        con = [c for c in rd.connections if c.topic in TOPICS]
        for c, t_ns, raw in rd.messages(connections=con):
            t = t_ns * 1e-9
            if c.topic == '/drive':
                t0 = t if t0 is None else min(t0, t)
                continue
            m = rd.deserialize(raw, c.msgtype)
            if c.topic == '/scan':
                geom = (m.angle_min, m.angle_increment, m.range_min, m.range_max)
                o['scan'].append(np.asarray(m.ranges, np.float32))
                o['scan_stamp'].append(stamp(m))
                o['scan_rx'].append(t)
            elif c.topic == '/sensors/imu/raw':
                a, g = m.linear_acceleration, m.angular_velocity
                o['imu'].append((stamp(m), t, a.x, a.y, a.z, g.x, g.y, g.z))
            elif c.topic == '/ekf1/odometry':
                o['ekf1'].append((stamp(m), t, m.twist.twist.linear.x, m.twist.twist.angular.z))
            else:
                o['wheel'].append((stamp(m), t, m.twist.twist.linear.x))
    out = dict(scan=np.array(o['scan'], np.float32), scan_stamp=np.array(o['scan_stamp']), scan_rx=np.array(o['scan_rx']),
               scan_geom=np.array(geom if geom else (np.nan,) * 4), t0=np.array(np.nan if t0 is None else t0),
               imu=np.array(o['imu']).reshape(-1, 8), ekf1=np.array(o['ekf1']).reshape(-1, 4),
               wheel=np.array(o['wheel']).reshape(-1, 3))
    g = np.linalg.norm(out['imu'][:, 2:5], axis=1) if len(out['imu']) else np.array([np.nan])
    out['imu_unit'] = np.array('g' if np.median(g) < 3 else 'm/s^2')
    return out


def find(root):
    """{run name: bag}. A run's bag is <run>/bag/*.mcap; the name is the folder that holds 'bag'."""
    out = {}
    for f in sorted(Path(root).rglob('*.mcap')):
        d = f.parent
        name = d.parent.name if d.name.startswith('bag') else d.name
        out.setdefault(name, d if (d / 'metadata.yaml').exists() else f)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--bags', required=True)
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'extracted'))
    ap.add_argument('--only', nargs='+', help='run names')
    ap.add_argument('--list', action='store_true')
    a = ap.parse_args()
    for name, bag in find(a.bags).items():
        if a.only and name not in a.only:
            continue
        if a.list:
            print(name, bag)
            continue
        try:
            o = read(bag)
        except Exception as e:                                # noqa: BLE001  (report it, go on with the other bags)
            print(f'{name}: FAILED {type(e).__name__}: {e}')
            continue
        d = os.path.join(a.out, name)
        os.makedirs(d, exist_ok=True)
        np.savez_compressed(os.path.join(d, 'extra.npz'), **o)
        print(f"{name}: {len(o['scan'])} scans, {len(o['imu'])} imu [{o['imu_unit']}], {len(o['ekf1'])} ekf1, "
              f"{len(o['wheel'])} wheel")


if __name__ == '__main__':
    main()
