#!/usr/bin/env python3
"""Record one MPPI run on the REAL car, then save a diagnosis to mppi/data/<date_time>/.

Normally started by launch/race3_real_debug_launch.py. By hand (start it before MPPI):
    python3 run_recorder_real.py --note "what I changed"
Redo only the car summary of a saved run:
    python3 run_recorder_real.py --summary mppi/data/<date_time>

This is run_recorder.py (the sim recorder; imported, not edited) with its sim-only parts
swapped for the car's. A run folder gets the same raw.npz and run_analysis.py report as in
sim, plus car_summary.txt and car.png.

    ego pose      /pf/pose/odom: the particle filter, at the LiDAR, frame '/map'. The sim uses
                  /ego_racecar/odom. The pose is moved back 0.27 m to the rear axle before it
                  goes into raw 'odom', so run_analysis.py sees the same point as in sim. The
                  LiDAR pose and the particle spread (from the odom covariance) are in 'pf'.
    dropped       /ego_racecar/collision and /opp_racecar*/odom: these exist only in sim. So the
                  report has no contact list and no detector or predictor accuracy against
                  true opponent poses. Detections and predictions are still recorded.
    added         /odom              VESC wheel speed                        -> raw 'wheel'
                  /sensors/core      battery, motor and input current, ERPM,
                                     VESC fault code                         -> raw 'vesc'
                  /ackermann_cmd     what the mux sent to the VESC           -> raw 'cmd_out'
                                     (2026-12-17: was /ackermann_drive, which has no publisher on the
                                     car: cmd_out was empty in every 12-06 run. Both are recorded now)
                  /teleop            joystick commands (operator took over)  -> raw 'teleop'
                  /sensors/imu/raw   yaw rate                                -> raw 'imu'
                  /initialpose       particle filter re-initialized          -> raw 'initialpose'
                  /joy /scan /map /tf /tf_static: kept in the bag only, for replay in
                                     Foxglove or re-running the detector offline
    --keep-bag    defaults to true: a real run can't be repeated (the 15 Hz SICK scan is small)
    estimator     RoboRacer_B_est (2026-12-04): --estimator=pf|1A|1B|1C (the launch passes it; saved in
                  meta.json). In 1A/1B/1C the run is scored on /state_estimate (already the rear axle) ->
                  raw 'odom' and 'est'; /pf/pose/odom (the chain's scan-mode particle filter) stays in
                  'pf'. The 1A topics (/state_estimate, /ekf1/odometry, /prep/*, ...) are always in
                  the topic list; they are simply absent from pf runs.
Not recorded: /pf/viz/particles and /pf/viz/fake_scan. The particle filter only computes them
while someone subscribes, so recording them would slow localization down.
"""
import contextlib
import io
import json
from pathlib import Path
import sys
import traceback

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_recorder as rr  # noqa: E402  the sim recorder: only its module globals are swapped

PF_POSE = '/pf/pose/odom'
LIDAR_X = 0.27         # base_link (rear axle) -> laser, static TF in the bringup launch
CELLS = 3              # 3S LiPo
LOW_V = 11.6           # battery warning threshold [V] (3.87 V/cell)
DRIVE_GAP_S = 0.2      # ackermann_mux timeout for /drive
JUMP_M, JUMP_MPS = 0.15, 8.0   # PF pose step counted as a jump: > 0.15 m and faster than 8 m/s
SPREAD_M = 0.15        # particle spread (std of x and y combined) counted as uncertain
FAULTS = {1: 'OVER_VOLTAGE', 2: 'UNDER_VOLTAGE', 3: 'DRV8302', 4: 'ABS_OVER_CURRENT',
          5: 'OVER_TEMP_FET', 6: 'OVER_TEMP_MOTOR'}
N = rr.N_SLOTS

EST_POSE = '/state_estimate'   # 1A/1B: rear axle, frame 'map', predicted to now
ESTIMATOR = 'pf'               # set from --estimator=... in main()
CAR_TOPICS = [PF_POSE, EST_POSE, '/odom', '/sensors/core', '/ackermann_cmd', '/ackermann_drive', '/teleop',
              '/sensors/imu/raw', '/initialpose']
REPLAY_ONLY = ['/joy', '/scan', '/map', '/tf', '/tf_static']
SHARED = ['/drive', '/mppi/stats', '/mppi/config', '/mppi/selected_path', '/rosout',
          '/opponent/detection_debug']
EST_TOPICS = ['/state_estimate/latency', '/ekf1/odometry', '/prep/wheel_twist', '/prep/imu',
              '/shadow_ekf1/odometry',
              '/ekf1c/odometry', '/ekf1c/diagnostics', '/ekf1c/state']   # 1A/1B/1C chain, for offline
                                                                         # comparison; absent in pf runs
TOPICS = (SHARED + CAR_TOPICS + REPLAY_ONLY + EST_TOPICS
          + [f'/opponents/detection_odom_{i}' for i in range(N)]
          + [f'/opponents/predicted_path_{i}' for i in range(N)]
          + [f'/opponents/odom_{i}' for i in range(N)])
# columns of the car arrays in raw.npz (time first, seconds since the first /drive)
CAR_COLS = {'pf': ('t', 'x', 'y', 'yaw', 'v', 'std_x', 'std_y', 'std_yaw'),   # LiDAR pose
            'est': ('t', 'x', 'y', 'yaw', 'v'),                                 # 1A/1B/1C rear axle
            'wheel': ('t', 'v'),
            'vesc': ('t', 'voltage', 'current_motor', 'current_input', 'duty', 'erpm', 'fault'),
            'cmd_out': ('t', 'speed', 'steer'),
            'teleop': ('t', 'speed', 'steer'),
            'imu': ('t', 'yaw_rate'),
            'initialpose': ('t', 'x', 'y', 'yaw')}

sim_bag_to_arrays = rr.bag_to_arrays
sim_collect_metadata = rr.collect_metadata
this_run = {}          # meta of this run, to find its folder after rr.main()


# ---------------------------------------------------------------- recording (swapped into rr)

def car_config():
    """The car settings this run used (installed configs, i.e. what the nodes loaded)."""
    import yaml
    from ament_index_python.packages import get_package_share_directory
    car = {'lidar_to_rear_axle_m': LIDAR_X}
    try:
        f = Path(get_package_share_directory('f1tenth_stack')) / 'config' / 'vesc.yaml'
        p = next(iter(yaml.safe_load(f.read_text()).values()))['ros__parameters']
        car['vesc'] = {k: p.get(k) for k in (
            'speed_to_erpm_gain', 'speed_to_erpm_offset', 'speed_max', 'speed_min',
            'steering_angle_to_servo_gain', 'steering_angle_to_servo_offset',
            'servo_min', 'servo_max', 'current_max', 'brake_max')}
    except Exception as exc:
        car['vesc_error'] = repr(exc)
    try:
        f = Path(get_package_share_directory('particle_filter')) / 'config' / 'localize.yaml'
        cfg = yaml.safe_load(f.read_text())
        car['pf_map'] = cfg['map_server']['ros__parameters']['map']
        car['pf'] = cfg['particle_filter']['ros__parameters']
    except Exception as exc:
        car['pf_error'] = repr(exc)
    return car


def collect_metadata_real(note):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        meta = sim_collect_metadata(note)
    for line in out.getvalue().splitlines():
        if 'sim.yaml' not in line:          # there is no simulator on the car
            print(line, flush=True)
    meta['sim'] = None
    meta['estimator'] = ESTIMATOR
    meta['car'] = car_config()
    this_run['meta'] = meta
    return meta


def bag_to_arrays_real(bag_dir, meta):
    raw = sim_bag_to_arrays(bag_dir, meta)  # /drive, /mppi/*, detector, predictor, /rosout
    if raw is None:
        return None
    raw.update(read_car_topics(bag_dir, meta.get('estimator', 'pf')))
    return raw


def read_car_topics(bag_dir, estimator='pf'):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag_dir), storage_id='mcap'),
                rosbag2_py.ConverterOptions('cdr', 'cdr'))
    types = {t.name: get_message(t.type) for t in reader.get_all_topics_and_types()}
    reader.set_filter(rosbag2_py.StorageFilter(
        topics=[t for t in CAR_TOPICS + ['/drive'] if t in types]))
    rows = {k: [] for k in CAR_COLS}
    t0 = None
    while reader.has_next():
        topic, data, t_ns = reader.read_next()
        t = t_ns * 1e-9
        if topic == '/drive':
            if t0 is None:
                t0 = t                       # the same zero as rr.bag_to_arrays
            continue
        msg = deserialize_message(data, types[topic])
        if topic == EST_POSE:
            p = msg.pose.pose.position
            rows['est'].append((t, p.x, p.y, rr.yaw_of(msg.pose.pose.orientation), msg.twist.twist.linear.x))
        elif topic == PF_POSE:
            p, c = msg.pose.pose.position, msg.pose.covariance
            std = np.sqrt(np.maximum([c[0], c[4], c[8]], 0.0))   # cov(x, y, theta) of the particles
            rows['pf'].append((t, p.x, p.y, rr.yaw_of(msg.pose.pose.orientation),
                               msg.twist.twist.linear.x, *std))
        elif topic == '/odom':
            rows['wheel'].append((t, msg.twist.twist.linear.x))
        elif topic == '/sensors/core':
            s = msg.state
            rows['vesc'].append((t, s.voltage_input, s.current_motor, s.current_input,
                                 s.duty_cycle, s.speed, s.fault_code))
        elif topic in ('/ackermann_cmd', '/ackermann_drive', '/teleop'):
            rows['teleop' if topic == '/teleop' else 'cmd_out'].append(
                (t, msg.drive.speed, msg.drive.steering_angle))
        elif topic == '/sensors/imu/raw':
            rows['imu'].append((t, msg.angular_velocity.z))
        elif topic == '/initialpose':
            p = msg.pose.pose.position
            rows['initialpose'].append((t, p.x, p.y, rr.yaw_of(msg.pose.pose.orientation)))

    out = {}
    for k, cols in CAR_COLS.items():
        a = np.array(rows[k], dtype=float).reshape(-1, len(cols))
        a[:, 0] -= t0
        out[k] = a
    # raw 'odom' as run_analysis.py expects it (t, x, y, yaw, vx, vy at the rear axle, like the
    # sim's /ego_racecar/odom): the particle filter pose is the LiDAR, LIDAR_X ahead
    pf, est = out['pf'], out['est']
    if estimator in ('1A', '1B', '1C'):
        # 1A/1B/1C: MPPI drove on /state_estimate, which already is the rear axle
        out['odom'] = np.column_stack([est[:, :5], np.zeros(len(est))])
        if not len(est):
            print(f'[run_recorder_real] estimator {estimator} but no {EST_POSE} in the recording: is '
                  'estimation_launch.py running with the same estimator?', flush=True)
        return out
    out['odom'] = np.column_stack([pf[:, 0], pf[:, 1] - LIDAR_X * np.cos(pf[:, 3]),
                                   pf[:, 2] - LIDAR_X * np.sin(pf[:, 3]), pf[:, 3], pf[:, 4],
                                   np.zeros(len(pf))])
    if not len(pf):
        print(f'[run_recorder_real] no {PF_POSE} in the recording: is the particle filter '
              'running (localize_launch.py, publish_odom: 1)?', flush=True)
    return out


# ---------------------------------------------------------------- car summary

def intervals(times, gap):
    """[start, end] spans of a message stream; a pause longer than gap ends a span."""
    if not len(times):
        return []
    breaks = np.where(np.diff(times) > gap)[0]
    starts = np.r_[times[0], times[breaks + 1]]
    ends = np.r_[times[breaks], times[-1]] + gap
    return list(zip(starts.tolist(), ends.tolist()))


def inside(t, spans):
    m = np.zeros(len(t), bool)
    for a, b in spans:
        m |= (t >= a) & (t <= b)
    return m


def rate(t):
    d = np.diff(t)
    return (1.0 / np.median(d) if len(d) and np.median(d) > 0 else float('nan')), d


def car_summary(run_dir):
    run_dir = Path(run_dir)
    raw = dict(np.load(run_dir / 'raw.npz'))
    meta = json.loads((run_dir / 'meta.json').read_text())
    empty = {k: np.zeros((0, len(c))) for k, c in CAR_COLS.items()}
    g = {k: raw.get(k, empty.get(k)) for k in list(CAR_COLS) + ['drive', 'stats']}
    raw.setdefault('est', empty['est'])
    drive, pf, vesc, wheel = g['drive'], g['pf'], g['vesc'], g['wheel']
    t_end = float(drive[-1, 0]) if len(drive) else 0.0
    L, W = [], []          # report lines, warnings

    # --- configuration checks: things that only go wrong on the car
    car = meta.get('car') or {}
    par = (meta.get('mppi') or {}).get('parameters', {})
    det = (meta.get('node_params') or {}).get('/opponent_lidar_detector', {})
    estimator = meta.get('estimator', 'pf')
    chain = estimator in ('1A', '1B', '1C')
    want_offset, want_laser = (0.0, LIDAR_X) if chain else (LIDAR_X, 0.0)
    wall_map = Path(par.get('wall_map_yaml', '')).stem
    L.append(f"config: estimator {estimator}, particle filter map '{car.get('pf_map')}', MPPI wall map '{wall_map}', "
             f"raceline {Path(par.get('waypoint_path', '?')).name}, "
             f"pose_offset {par.get('pose_offset')}, delay_comp {par.get('delay_comp')}, "
             f"detector laser_x_offset {det.get('laser_x_offset')}, "
             f"require_matching_frames {det.get('require_matching_frames')}")
    if car.get('pf_map') and wall_map and car['pf_map'] != wall_map:
        W.append(f"particle filter localizes on '{car['pf_map']}' but MPPI's walls come from "
                 f"'{wall_map}': if the two maps differ, MPPI's wall cost is wrong")
    if par and abs(float(par.get('pose_offset', 0)) - want_offset) > 1e-6:
        W.append(f"mppi_node pose_offset is {par.get('pose_offset')}, estimator {estimator} needs {want_offset}")
    if par and float(par.get('delay_comp', 0)) <= 0:
        W.append('mppi_node delay_comp is 0: on Levine the car weaved without it (0.20 s)')
    if det.get('laser_x_offset') is not None and abs(float(det['laser_x_offset']) - want_laser) > 1e-6:
        W.append(f"detector laser_x_offset is {det.get('laser_x_offset')}: estimator {estimator} needs "
                 f"{want_laser} ({'rear-axle pose' if chain else 'LiDAR pose'})")
    if det.get('require_matching_frames') is True:
        W.append("detector require_matching_frames is true: it refuses the particle filter's "
                 "'/map' frame and detects nothing")
    if not meta.get('mppi'):
        W.append('no /mppi/config: launch with race3_real_debug_launch.py (publish_debug true)')

    # --- battery and VESC
    if len(vesc):
        t, v, im, ii = vesc[:, 0], vesc[:, 1], vesc[:, 2], vesc[:, 3]
        rest = (np.abs(im) < 1.0) & (np.abs(ii) < 1.0)
        pre, post = rest & (t < 0), rest & (t > t_end)
        v_pre = float(np.median(v[pre])) if pre.any() else float('nan')
        v_post = float(np.median(v[post])) if post.any() else float('nan')
        k = int(np.argmin(np.where(rest, np.inf, v))) if (~rest).any() else None
        L.append(f'battery: at rest before {v_pre:.2f} V ({v_pre / CELLS:.2f} V/cell), at rest '
                 f'after {v_post:.2f} V ({v_post / CELLS:.2f} V/cell)'
                 + (f', lowest under load {v[k]:.2f} V ({v[k] / CELLS:.2f} V/cell) at t = '
                    f'{t[k]:.1f} s, {ii[k]:.1f} A in' if k is not None else ''))
        lows = [(name, x) for name, x in (('at rest before', v_pre), ('at rest after', v_post))
                if x < LOW_V]
        if k is not None and v[k] < LOW_V:
            lows.append(('under load', float(v[k])))
        for name, x in lows:
            W.append(f'BATTERY {x:.2f} V {name} ({x / CELLS:.2f} V/cell) is below {LOW_V} V')
        L.append(f'VESC: max motor current {np.max(np.abs(im)):.1f} A, max input current '
                 f'{np.max(ii):.1f} A, max |ERPM| {np.max(np.abs(vesc[:, 5])):.0f}')
        for code in sorted(set(vesc[:, 6].astype(int)) - {0}):
            first = float(t[vesc[:, 6] == code][0])
            W.append(f'VESC fault {FAULTS.get(code, code)} first at t = {first:.1f} s')
    else:
        W.append('no /sensors/core (VESC state): is bringup running?')

    # --- operator takeover (joystick deadman -> /teleop wins the mux)
    teleop_spans = intervals(g['teleop'][:, 0], DRIVE_GAP_S)
    if teleop_spans:
        tot = sum(b - a for a, b in teleop_spans)
        L.append(f'operator: joystick took over {len(teleop_spans)} time(s), {tot:.1f} s in total: '
                 + ', '.join(f'{a:.1f}-{b:.1f} s' for a, b in teleop_spans[:8])
                 + (' ...' if len(teleop_spans) > 8 else ''))
    else:
        L.append('operator: the joystick never took over')

    # --- MPPI commands: rate and gaps (a gap > 0.2 s = the mux drops /drive, the VESC keeps
    # the last command for up to 1 s)
    if len(drive) > 1:
        hz, d = rate(drive[:, 0])
        gaps = np.where(d > DRIVE_GAP_S)[0]
        L.append(f'MPPI /drive: {hz:.1f} Hz median, longest gap {np.max(d) * 1e3:.0f} ms at '
                 f't = {drive[np.argmax(d), 0]:.1f} s, {len(gaps)} gap(s) > {DRIVE_GAP_S * 1e3:.0f} ms')
        if len(gaps):
            W.append(f'{len(gaps)} /drive gap(s) longer than the mux timeout: first at t = '
                     f'{drive[gaps[0], 0]:.1f} s ({d[gaps[0]] * 1e3:.0f} ms)')

    # --- speed: commanded vs what the wheels did
    if len(drive) and len(wheel):
        auto = (drive[:, 0] >= 0) & ~inside(drive[:, 0], teleop_spans) & (drive[:, 1] > 1.0)
        L.append(f'speed: max commanded {np.max(drive[:, 1]):.2f} m/s, max wheel '
                 f'{np.max(wheel[:, 1]):.2f} m/s, max particle filter '
                 f'{np.max(pf[:, 4]) if len(pf) else float("nan"):.2f} m/s')
        if auto.sum() > 10:
            # wheel speed 0.2 s later (the speed loop's lag) over the command
            w_later = np.interp(drive[auto, 0] + 0.2, wheel[:, 0], wheel[:, 1])
            ratio = float(np.median(w_later / drive[auto, 1]))
            L.append(f'speed tracking (commands > 1 m/s, 0.2 s later): wheel/commanded median '
                     f'{ratio:.2f}')

    # --- localization
    if len(pf) > 1:
        hz, d = rate(pf[:, 0])
        spread = np.hypot(pf[:, 5], pf[:, 6])
        step = np.hypot(np.diff(pf[:, 1]), np.diff(pf[:, 2]))
        jumps = np.where((step > JUMP_M) & (step / np.maximum(d, 1e-3) > JUMP_MPS))[0]
        # a jump away and straight back is one event
        jumps = jumps[np.r_[True, np.diff(pf[jumps + 1, 0]) > 0.5]] if len(jumps) else jumps
        drv = pf[:, 0] >= 0
        L.append(f'localization: {hz:.1f} Hz median, longest gap {np.max(d) * 1e3:.0f} ms, '
                 f'particle spread median {np.median(spread[drv]) * 100 if drv.any() else np.nan:.1f} cm, '
                 f'max {np.max(spread) * 100:.1f} cm, {np.mean(spread[drv] > SPREAD_M) * 100 if drv.any() else 0:.0f}% '
                 f'of the run above {SPREAD_M * 100:.0f} cm, {len(jumps)} pose jump(s)')
        for j in jumps[:5]:
            W.append(f'pose jumped {step[j]:.2f} m in {d[j] * 1e3:.0f} ms at t = {pf[j + 1, 0]:.1f} s')
    else:
        W.append(f'no {PF_POSE}: the particle filter was not running')
    est = raw.get('est', np.zeros((0, 5)))
    if len(est) > 1:
        hz, d = rate(est[:, 0])
        step = np.hypot(np.diff(est[:, 1]), np.diff(est[:, 2]))
        jumps = np.where((step > JUMP_M) & (step / np.maximum(d, 1e-3) > JUMP_MPS))[0]
        jumps = jumps[np.r_[True, np.diff(est[jumps + 1, 0]) > 0.5]] if len(jumps) else jumps
        L.append(f'{EST_POSE} (what MPPI drove on in {estimator}): {hz:.1f} Hz median, longest gap '
                 f'{np.max(d) * 1e3:.0f} ms, {len(jumps)} pose jump(s)')
        for j in jumps[:5]:
            W.append(f'{EST_POSE} jumped {step[j]:.2f} m in {d[j] * 1e3:.0f} ms at t = {est[j + 1, 0]:.1f} s')
    elif chain:
        W.append(f'estimator {estimator} but no {EST_POSE}: the 1A chain was not running')
    for row in g['initialpose']:
        L.append(f'particle filter re-initialized (/initialpose) at t = {row[0]:.1f} s')

    # --- opponents (no ground truth on the car: only how often each slot saw something)
    det_rows = raw.get('det', np.zeros((0, 7)))
    after = det_rows[det_rows[:, 0] >= 0] if len(det_rows) else det_rows
    if len(after):
        per = ', '.join(f'slot {s}: {np.sum(after[:, 1] == s)}' for s in range(N))
        L.append(f'detections while driving: {len(after)} ({per}). the summary.txt report counts every '
                 'detection as a ghost and blames laser_x_offset: on the car there are no true '
                 'opponent poses to compare with, so ignore that there (0.0 is right here)')
    else:
        L.append('detections while driving: none')

    text = (f'CAR SUMMARY  {meta.get("run")}  {meta.get("note") or ""}\n'
            + ''.join(f'  {x}\n' for x in L)
            + ('WARNINGS\n' + ''.join(f'  ! {w}\n' for w in W) if W else 'no warnings\n'))
    (run_dir / 'car_summary.txt').write_text(text)
    print(text, flush=True)
    try:
        plot(run_dir, g, teleop_spans, LOW_V)
    except Exception:
        traceback.print_exc()


def plot(run_dir, g, teleop_spans, low_v):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    drive, out, wheel, pf, vesc = g['drive'], g['cmd_out'], g['wheel'], g['pf'], g['vesc']
    fig, ax = plt.subplots(4, 1, figsize=(13, 11), sharex=True)
    ax[0].plot(drive[:, 0], drive[:, 1], lw=1, label='MPPI /drive')
    ax[0].plot(out[:, 0], out[:, 1], lw=1, ls='--', label='to VESC /ackermann_cmd')
    ax[0].plot(wheel[:, 0], wheel[:, 1], lw=1, label='wheel /odom')
    ax[0].plot(pf[:, 0], pf[:, 4], lw=1, alpha=0.7, label='particle filter')
    ax[0].set_ylabel('speed [m/s]')
    ax[1].plot(drive[:, 0], drive[:, 2], lw=1, label='MPPI /drive')
    ax[1].plot(out[:, 0], out[:, 2], lw=1, ls='--', label='to VESC')
    ax[1].set_ylabel('steering [rad]')
    if len(g['imu']):
        r = ax[1].twinx()
        r.plot(g['imu'][:, 0], g['imu'][:, 1], lw=0.6, color='0.6')
        r.set_ylabel('IMU yaw rate [rad/s]', color='0.5')
    ax[2].plot(vesc[:, 0], vesc[:, 1], lw=1, color='C3', label='battery')
    ax[2].axhline(low_v, color='C3', ls=':', lw=1, label=f'{low_v} V')
    ax[2].set_ylabel('battery [V]')
    r = ax[2].twinx()
    r.plot(vesc[:, 0], vesc[:, 2], lw=0.6, color='0.6')
    r.set_ylabel('motor current [A]', color='0.5')
    ax[3].plot(pf[:, 0], np.hypot(pf[:, 5], pf[:, 6]) * 100, lw=1, label='particle spread')
    ax[3].axhline(SPREAD_M * 100, color='0.5', ls=':', lw=1)
    ax[3].set_ylabel('spread [cm]')
    if len(pf) > 1:
        r = ax[3].twinx()
        r.plot(pf[1:, 0], np.diff(pf[:, 0]) * 1e3, lw=0.6, color='0.6')
        r.set_ylabel('update interval [ms]', color='0.5')
    for row in g['initialpose']:
        for a in ax:
            a.axvline(row[0], color='C1', lw=1)
    for a in ax:
        for s, e in teleop_spans:
            a.axvspan(s, e, color='C1', alpha=0.15, lw=0)
        a.axvline(0, color='k', lw=0.6)
        a.grid(alpha=0.3)
        if a.get_legend_handles_labels()[0]:
            a.legend(loc='upper left', fontsize=8)
    ax[0].set_title(f'{run_dir.name}: shaded = joystick took over, orange line = /initialpose, '
                    't = 0 at the first MPPI command')
    ax[-1].set_xlabel('t [s]')
    fig.tight_layout()
    fig.savefig(run_dir / 'car.png', dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- main

def main():
    global ESTIMATOR
    for arg in [a for a in sys.argv[1:] if a.startswith('--estimator=')]:
        ESTIMATOR = arg.split('=', 1)[1] or 'pf'
        sys.argv.remove(arg)          # the sim recorder's argparse doesn't know it
    if len(sys.argv) == 3 and sys.argv[1] == '--summary':
        car_summary(sys.argv[2])
        return
    rr.TOPICS = TOPICS
    rr.bag_to_arrays = bag_to_arrays_real
    rr.collect_metadata = collect_metadata_real
    if not any(a.startswith('--keep-bag') for a in sys.argv[1:]):
        sys.argv.append('--keep-bag=true')
    rr.main()        # records until Ctrl+C, converts, saves raw.npz + meta.json, run_analysis
    meta = this_run.get('meta')
    run_dir = rr.DATA_DIR / meta['run'] if meta else None
    if run_dir and (run_dir / 'raw.npz').is_file():
        try:
            car_summary(run_dir)
        except Exception:
            traceback.print_exc()
            print(f'[run_recorder_real] car summary failed; retry with:\n'
                  f'  python3 {Path(__file__).resolve()} --summary {run_dir}', flush=True)


if __name__ == '__main__':
    main()
