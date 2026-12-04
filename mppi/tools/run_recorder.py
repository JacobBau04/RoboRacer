#!/usr/bin/env python3
"""Record one MPPI sim run, then save a diagnosis to mppi/data/<date_time>/.

Normally started by launch/sim_lev_blocked_debug_launch.py. By hand (start it before
the MPPI node so the recording starts with the run):
    python3 run_recorder.py --note "what I changed"

What is recorded:
    /ego_racecar/odom          your car: x, y, yaw, speed (base_link = rear axle)
    /drive                     what MPPI commanded (speed, steering)
    /ego_racecar/collision     the sim's contact flag (walls and cars)
    /mppi/stats, /mppi/config  timing, cost terms, sample stats; the config (publish_debug:=true)
    /mppi/selected_path        the plan MPPI chose (for the zoomed picture of each wall hit)
    /opp_racecar{,2,3}/odom    each opponent's TRUE pose (sim only): ground truth for the
                               detector and predictor
    /opponents/detection_odom_0..2, /opponent/detection_debug   the LiDAR detector
    /opponents/predicted_path_0..2, /opponents/odom_0..2         the predictor
    /rosout                    every node's log lines
Not recorded: /scan (huge at the sim's scan rate).

How it stays out of the way: during the run this script only sleeps. The recording is
done by `ros2 bag record` (C++, a few % of one core); Python reads 1000 msgs/s far too
slowly. After Ctrl+C it converts the bag to raw.npz, deletes the bag (unless
--keep-bag true), and runs run_analysis.py.
"""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback

from ament_index_python.packages import get_package_share_directory
import numpy as np

PKG_DIR = Path(__file__).resolve().parents[1]          # .../mppi (source)
DATA_DIR = PKG_DIR / 'data'
N_SLOTS = 3                                            # detector / predictor / MPPI slots
OPP_NS = ['/opp_racecar', '/opp_racecar2', '/opp_racecar3']   # gym_bridge opp_suffix()
TOPICS = (['/ego_racecar/odom', '/drive', '/ego_racecar/collision',
           '/mppi/stats', '/mppi/config', '/mppi/selected_path', '/rosout',
           '/opponent/detection_debug']
          + [f'{ns}/odom' for ns in OPP_NS]
          + [f'/opponents/detection_odom_{i}' for i in range(N_SLOTS)]
          + [f'/opponents/predicted_path_{i}' for i in range(N_SLOTS)]
          + [f'/opponents/odom_{i}' for i in range(N_SLOTS)])
# nodes whose parameters are saved with the run (read a few seconds after the start)
PARAM_NODES = ['/mppi_node', '/opponent_lidar_detector', '/opponent_predictor']
DEBUG_FIELDS = 10    # numbers per /opponent/detection_debug message (detector publishDebug)


def md5(path):
    path = Path(path)
    return hashlib.md5(path.read_bytes()).hexdigest() if path.is_file() else None


def git(*args):
    try:
        return subprocess.run(['git', *args], cwd=PKG_DIR, capture_output=True,
                              text=True, timeout=5).stdout
    except Exception:
        return ''


def map_info(map_yaml):
    """Image path, resolution and origin of a map_server yaml (for the plot background)."""
    import yaml
    map_yaml = Path(map_yaml)
    m = yaml.safe_load(map_yaml.read_text())
    img = Path(m['image'])
    return {'yaml': str(map_yaml), 'image': str(img if img.is_absolute() else map_yaml.parent / img),
            'resolution': m['resolution'], 'origin': m['origin']}


def collect_metadata(note):
    """What ran, gathered before driving starts (the MPPI config comes later, from the bag)."""
    started = datetime.now()
    lib = Path(get_package_share_directory('mppi')).parents[1] / 'lib' / 'mppi'
    code = {'git_commit': git('rev-parse', '--short', 'HEAD').strip(),
            'git_branch': git('rev-parse', '--abbrev-ref', 'HEAD').strip(),
            'git_changed_files': git('status', '--porcelain', '--', '.').splitlines()}
    meta = {'run': started.strftime('%Y-%m-%d_%H-%M-%S'), 'note': note,
            'started': started.isoformat(timespec='seconds'), 'code': code,
            'mppi': None, 'map': None, 'sim': None, 'node_params': {}, 'warnings': []}
    # installed copy (what runs) vs source: different = you forgot to rebuild
    for name in ('mppi_node.py', 'shafaa_opponent_predictor_node.py'):
        inst, src = lib / name, PKG_DIR / 'scripts' / name
        code[f'{name}_installed_md5'], code[f'{name}_source_md5'] = md5(inst), md5(src)
        if md5(inst) != md5(src):
            meta['warnings'].append(f'scripts/{name} in src differs from the installed copy '
                                    'that ran: run colcon build --packages-select mppi')
    try:
        import yaml
        sim_share = Path(get_package_share_directory('f1tenth_gym_ros'))
        p = yaml.safe_load((sim_share / 'config' / 'sim.yaml').read_text())['bridge']['ros__parameters']
        meta['sim'] = {k: p.get(k) for k in ('map_path', 'sx', 'sy', 'stheta', 'vehicle_params',
                                             'num_agents', 'async_mode',
                                             'lidar_base_link_to_lidar_tf')}
    except Exception as exc:
        print(f'[run_recorder] could not read sim.yaml ({exc!r}); continuing', flush=True)
    return meta


def dump_params(meta, stop, delay_s=8.0):
    """A few seconds in (the nodes need time to start), save each node's parameters, so a
    run shows e.g. which laser_x_offset the detector used."""
    t_end = time.monotonic() + delay_s
    while time.monotonic() < t_end and not stop:
        time.sleep(0.2)
    for node in PARAM_NODES:
        if stop:
            return
        try:
            out = subprocess.run(['ros2', 'param', 'dump', node], capture_output=True,
                                 text=True, timeout=15)
            if out.returncode == 0 and out.stdout.strip():
                import yaml
                d = yaml.safe_load(out.stdout) or {}
                meta['node_params'][node] = next(iter(d.values()), {}).get('ros__parameters', {})
        except Exception:
            pass


def yaw_of(q):
    return float(np.arctan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z)))


def bag_to_arrays(bag_dir, meta):
    """Read the bag into plain arrays. Times = receive time, in seconds since the first
    /drive command (negative = before MPPI started driving)."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag_dir), storage_id='mcap'),
                rosbag2_py.ConverterOptions('cdr', 'cdr'))
    types = {t.name: get_message(t.type) for t in reader.get_all_topics_and_types()}
    det_topic = {f'/opponents/detection_odom_{i}': i for i in range(N_SLOTS)}
    pred_topic = {f'/opponents/predicted_path_{i}': i for i in range(N_SLOTS)}
    est_topic = {f'/opponents/odom_{i}': i for i in range(N_SLOTS)}
    true_topic = {f'{ns}/odom': i for i, ns in enumerate(OPP_NS)}
    skip = set()
    odom, drive, collisions, stats, opp, det, det_dbg, pred, est, log = ([] for _ in range(10))
    plan = []
    in_contact = False
    while reader.has_next():
        topic, data, t_ns = reader.read_next()
        if topic in skip or topic not in types:
            continue
        t = t_ns * 1e-9
        msg = deserialize_message(data, types[topic])
        if topic == '/ego_racecar/odom':
            p, tw = msg.pose.pose.position, msg.twist.twist.linear
            odom.append((t, p.x, p.y, yaw_of(msg.pose.pose.orientation), tw.x, tw.y))
        elif topic == '/drive':
            drive.append((t, msg.drive.speed, msg.drive.steering_angle))
        elif topic == '/ego_racecar/collision':
            if msg.data != in_contact:             # keep only the changes
                in_contact = msg.data
                collisions.append((t, 1.0 if msg.data else 0.0))
        elif topic == '/mppi/stats':
            stats.append((t, *msg.data))
        elif topic == '/mppi/config':
            meta['mppi'] = json.loads(msg.data)
        elif topic in true_topic:
            p, tw = msg.pose.pose.position, msg.twist.twist.linear
            st = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            opp.append((t, true_topic[topic], p.x, p.y, yaw_of(msg.pose.pose.orientation),
                        float(np.hypot(tw.x, tw.y)), st))
        elif topic in det_topic:
            p = msg.pose.pose.position
            st = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            det.append((t, det_topic[topic], p.x, p.y, yaw_of(msg.pose.pose.orientation),
                        msg.twist.twist.linear.x, st))
        elif topic == '/opponent/detection_debug':
            row = list(msg.data)[:DEBUG_FIELDS]
            det_dbg.append((t, *row, *[np.nan] * (DEBUG_FIELDS - len(row))))
        elif topic == '/mppi/selected_path':
            plan.append((t, [(ps.pose.position.x, ps.pose.position.y) for ps in msg.poses]))
        elif topic in pred_topic:
            xy = [(ps.pose.position.x, ps.pose.position.y) for ps in msg.poses]
            pred.append((t, pred_topic[topic], xy))
        elif topic in est_topic:
            p = msg.pose.pose.position
            est.append((t, est_topic[topic], p.x, p.y, msg.twist.twist.linear.x))
        elif topic == '/rosout':
            log.append((t, msg.name, msg.level, msg.msg))

    if not drive:
        return None
    t0 = drive[0][0]

    def arr(rows, cols, stamp_col=None):
        a = np.array(rows, dtype=float).reshape(-1, cols)
        a[:, 0] -= t0
        if stamp_col is not None and len(a):
            a[:, stamp_col] -= t0          # header stamps, same clock as receive times
        return a

    # predicted paths: t, slot, n_points, x0..x(m-1), y0..y(m-1) (NaN padded; n = 0 = the
    # predictor dropped the opponent)
    m = max([len(xy) for _, _, xy in pred] + [1])
    pred_rows = []
    for t, slot, xy in pred:
        xs = [p[0] for p in xy] + [np.nan] * (m - len(xy))
        ys = [p[1] for p in xy] + [np.nan] * (m - len(xy))
        pred_rows.append((t, slot, len(xy), *xs, *ys))
    # MPPI's chosen plans: t, x0..x(k-1), y0..y(k-1) (rear axle, DT apart)
    k = max([len(xy) for _, xy in plan] + [1])
    plan_rows = [(t, *[p[0] for p in xy] + [np.nan] * (k - len(xy)),
                  *[p[1] for p in xy] + [np.nan] * (k - len(xy))) for t, xy in plan]
    fields = (meta.get('mppi') or {}).get('stats_fields', [])
    n_stats = 1 + max([len(r) - 1 for r in stats] + [len(fields)])
    stats = [r + (np.nan,) * (n_stats - len(r)) for r in stats]
    meta['log'] = [(round(tl - t0, 3), name, level, text) for tl, name, level, text in log]
    return {'odom': arr(odom, 6),                  # t, x, y, yaw, vx, vy
            'drive': arr(drive, 3),                # t, speed, steer
            'collisions': arr(collisions, 2),      # t, 1 = contact starts / 0 = ends
            'stats': arr(stats, n_stats),          # t, STATS_FIELDS (meta mppi.stats_fields)
            'opp_true': arr(opp, 7, 6),            # t, opponent 0..2, x, y, yaw, speed (base_link), stamp
            'det': arr(det, 7, 6),                 # t, slot, x, y, raceline yaw, speed, stamp (scan time)
            'det_debug': arr(det_dbg, 1 + DEBUG_FIELDS),
            'pred': arr(pred_rows, 3 + 2 * m),     # t, slot, n, x.., y..
            'est': arr(est, 5),                    # t, slot, x, y, speed (predictor's filter)
            'plan': arr(plan_rows, 1 + 2 * k)}     # t, x.., y.. (MPPI's chosen plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--note', default='', help='free text saved with the run')
    parser.add_argument('--keep-bag', default='false',
                        help='true = keep the rosbag next to the results (replay in Foxglove)')
    args = parser.parse_args()

    meta = collect_metadata(args.note)
    for w in meta['warnings']:
        print(f'[run_recorder] WARNING: {w}', flush=True)
    run_dir = DATA_DIR / meta['run']
    run_dir.mkdir(parents=True, exist_ok=True)
    bag_dir = run_dir / 'bag'

    # Ctrl+C reaches us twice in a terminal (from the terminal and from ros2 launch);
    # a flag makes that harmless instead of killing us halfway through saving.
    stop = []
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))

    bag_log = open(run_dir / 'bag.log', 'w')   # a file, not a pipe: a full pipe would stall the bag
    bag = subprocess.Popen(['ros2', 'bag', 'record', '-s', 'mcap', '-o', str(bag_dir), *TOPICS],
                           stdout=bag_log, stderr=subprocess.STDOUT)
    params = threading.Thread(target=dump_params, args=(meta, stop), daemon=True)
    params.start()
    wall0 = time.monotonic()
    print(f'[run_recorder] recording to {run_dir}; press Ctrl+C to stop and save', flush=True)
    while not stop and bag.poll() is None:
        time.sleep(0.2)
    if bag.poll() is None:
        bag.send_signal(signal.SIGINT)         # it usually got the terminal's Ctrl+C already
    try:
        bag.wait(timeout=30)
    except subprocess.TimeoutExpired:
        bag.kill()
        bag.wait()
    bag_log.close()
    wall = time.monotonic() - wall0
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    meta['recorder_cpu_pct'] = 100.0 * (ru.ru_utime + ru.ru_stime) / max(wall, 1e-6)

    if not (bag_dir / 'metadata.yaml').exists():
        print('[run_recorder] the bag was not written:\n'
              + (run_dir / 'bag.log').read_text()[-2000:], flush=True)
        return
    print('[run_recorder] converting the recording...', flush=True)
    try:
        raw = bag_to_arrays(bag_dir, meta)
    except Exception:
        traceback.print_exc()
        print(f'[run_recorder] could not read the bag; it is kept in {bag_dir}', flush=True)
        return
    if raw is None or len(raw['odom']) == 0:
        what = 'MPPI never sent a /drive command' if raw is None else 'no /ego_racecar/odom'
        print(f'[run_recorder] {what}; no run saved.', flush=True)
        shutil.rmtree(run_dir, ignore_errors=True)
        return
    if meta['mppi'] is None:
        meta['warnings'].append(
            'no /mppi/config from mppi_node, so timing and cost terms are missing, and the '
            'map and raceline are assumed to be levine_blocked. Rebuild (colcon build '
            '--packages-select mppi) and use sim_lev_blocked_debug_launch.py.')
        bringup = Path(get_package_share_directory('mppi_bringup'))
        par = {'wall_map_yaml': str(bringup / 'maps' / 'levine_blocked.yaml'),
               'waypoint_path': str(bringup / 'waypoints' / 'old' / 'lev_testing' / 'lev_blocked.csv')}
    else:
        par = meta['mppi']['parameters']
    try:
        meta['map'] = map_info(par['wall_map_yaml'])
    except Exception as exc:
        meta['warnings'].append(f'could not read the map yaml ({exc!r})')
    if Path(par.get('waypoint_path', '')).is_file():
        shutil.copy(par['waypoint_path'], run_dir / 'waypoints.csv')
    det_par = meta['node_params'].get('/opponent_lidar_detector', {})
    meta['laser_x_offset'] = det_par.get('laser_x_offset')

    np.savez_compressed(run_dir / 'raw.npz', **raw)
    log = meta.pop('log', [])
    level = {10: 'DEBUG', 20: 'INFO', 30: 'WARN', 40: 'ERROR', 50: 'FATAL'}
    (run_dir / 'rosout.log').write_text(''.join(
        f'{t:9.3f} {level.get(lv, lv):5} [{name}] {text}\n' for t, name, lv, text in log))
    meta['duration_s'] = float(raw['odom'][-1, 0])
    (run_dir / 'meta.json').write_text(json.dumps(meta, indent=1, default=str))
    # snapshots of exactly what ran, so old runs stay explainable
    node_file = Path(get_package_share_directory('mppi')).parents[1] / 'lib' / 'mppi' / 'mppi_node.py'
    if node_file.is_file():
        shutil.copy(node_file, run_dir / 'mppi_node_ran.py')
    patch = git('diff', 'HEAD', '--', '.')
    if patch:
        (run_dir / 'changes_since_commit.patch').write_text(patch)
    if args.keep_bag.lower() not in ('1', 'true', 'yes'):
        shutil.rmtree(bag_dir, ignore_errors=True)
        (run_dir / 'bag.log').unlink(missing_ok=True)

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import run_analysis
        run_analysis.report(run_dir)
    except Exception:
        traceback.print_exc()
        print(f'[run_recorder] analysis failed; raw data is safe. Retry with:\n'
              f'  python3 {Path(__file__).with_name("run_analysis.py")} {run_dir}', flush=True)


if __name__ == '__main__':
    os.environ.setdefault('PYTHONUNBUFFERED', '1')
    main()
