#!/usr/bin/env python3
"""max_steer_test.py: how far does the car really steer, and which layer stops it?

Answers: can the wheels reach the steering angle MPPI assumes (MAX_STEER, 0.38 rad in
RoboRacer_B) on each side, and if not, is it the software clip or the hardware?

Modes, in the order to run them:
  limits   No motion. Reads the live steering settings from the running bringup
           (ackermann_to_vesc_node, vesc_driver_node) and prints every limit between MPPI
           and the servo pulse, for each side, plus what MPPI's 0.38 turns into.
  stand    Car on a stand, wheels off the ground, speed 0. Steps the steering outward on
           each side up to the vesc.yaml clip and asks whether the wheels still moved.
           Finds a mechanical stop that comes before the software clip.
  circle   Car on the floor. Drives slow arcs at several steering commands near full lock
           and measures the real (effective) steering angle two ways:
             IMU   yaw rate / wheel speed (gyro offset taken while standing still before
                   each arc). No map needed, any open floor works.
             PF    circle fitted to the rear-axle path, if the particle filter is running.
           Shows where the angle stops growing and whether each side reaches the target.
  analyze  Re-analyzes a saved circle folder.

Before stand/circle: start the car stack (sick_bringup_launch.py); for the PF measurement
also the particle filter, localized. MPPI must NOT be running: the script refuses if anything
else publishes /drive. Hold LB (autonomous) while it drives; letting go stops the car.

    python3 max_steer_test.py limits
    python3 max_steer_test.py stand
    python3 max_steer_test.py circle                                  # +-0.30 0.34 0.36 0.38
    python3 max_steer_test.py circle --angles 0.36 0.38 -0.38 -0.42 -0.46
    python3 max_steer_test.py analyze ~/steering_tests/<folder>

Output: ~/steering_tests/<date>_maxsteer_<mode>/ : the recorded topics as CSV, meta.json
(live settings, arguments), segments.csv / stand_results.csv and results.csv.

Command path, for reference (vesc.yaml on 2026-12-02: gain -0.8, offset 0.456, servo 0.15-0.85):
  MPPI /drive -> ackermann_mux (LB) -> /ackermann_cmd -> ackermann_to_vesc
  (servo = gain * angle + offset, no clip) -> vesc_driver (clips to servo_min..servo_max)
  -> VESC firmware (clips to 0..1, pulse 1000 + 1000 * servo us, compile-time constants in
  firmware 6.06 driver/pwm_servo.c, nothing in VESC Tool changes them) -> servo -> linkage.
"""
import argparse
import csv
import datetime
import json
import math
import shutil
import sys
import threading
import time
from pathlib import Path

WB = 0.324             # wheelbase [m] (measured; MPPI's WB)
LIDAR_AHEAD = 0.27     # particle-filter pose (LiDAR) is this far ahead of the rear axle [m]
TARGET = 0.38          # RoboRacer_B MPPI MAX_STEER [rad]
PULSE_MIN_US, PULSE_MAX_US = 1000.0, 2000.0   # VESC firmware servo output (compile-time)
GYRO_OFFSET_DPS = 0.46  # measured gyro z offset, used only if the still window has no IMU data
LOW_BATTERY_V = 11.6
VESC_YAML = Path.home() / 'f1tenth_ws/src/f1tenth_system/f1tenth_stack/config/vesc.yaml'
OUT_ROOT = Path.home() / 'steering_tests'
CIRCLE_ANGLES = [0.30, 0.34, 0.36, 0.38, -0.30, -0.34, -0.36, -0.38]
PARAMS = {'ackermann_to_vesc_node': ['steering_angle_to_servo_gain', 'steering_angle_to_servo_offset'],
          'vesc_driver_node': ['servo_min', 'servo_max']}
KEYS = {'steering_angle_to_servo_gain': 'gain', 'steering_angle_to_servo_offset': 'offset',
        'servo_min': 'servo_min', 'servo_max': 'servo_max'}
COLUMNS = {'cmd': ['t', 'speed', 'steer'], 'servo': ['t', 'servo'], 'imu': ['t', 'gz_dps'],
           'odom': ['t', 'v'], 'pose': ['t', 'x', 'y', 'yaw'], 'core': ['t', 'erpm', 'voltage', 'current_motor']}
SEG_COLUMNS = ['index', 'steer', 'speed', 't_still0', 't_still1', 't_go', 't_end', 'aborted']


# ----------------------------------------------------------------------------- steering math
def to_servo(angle, s):
    return s['gain'] * angle + s['offset']


def to_angle(servo, s):
    return (servo - s['offset']) / s['gain']


def clip_servo(servo, s):
    return min(max(servo, s['servo_min']), s['servo_max'])


def pulse_us(servo):
    return PULSE_MIN_US + (PULSE_MAX_US - PULSE_MIN_US) * min(max(servo, 0.0), 1.0)


def side_info(s, side):
    """side +1 = left (positive angle), -1 = right. The servo bound that steering toward this
    side runs into, the commanded angle where that happens, and the firmware's 0/1 bound."""
    toward_min = (side > 0) == (s['gain'] < 0)
    bound = s['servo_min'] if toward_min else s['servo_max']
    return {'clip_angle': to_angle(bound, s), 'clip_servo': bound,
            'fw_angle': to_angle(0.0 if toward_min else 1.0, s)}


# ----------------------------------------------------------------------------- settings
def read_vesc_yaml(path=VESC_YAML):
    vals = {}
    try:
        for line in path.read_text().splitlines():
            line = line.split('#')[0].strip()
            if ':' in line:
                k, v = (x.strip() for x in line.split(':', 1))
                if k in KEYS and KEYS[k] not in vals:
                    try:
                        vals[KEYS[k]] = float(v)
                    except ValueError:
                        pass
    except OSError:
        pass
    return vals


def get_params(node, node_name, names, timeout=2.0):
    """Values of the named parameters of a running node, via its get_parameters service."""
    from rcl_interfaces.srv import GetParameters
    cli = node.create_client(GetParameters, f'/{node_name}/get_parameters')
    try:
        if not cli.wait_for_service(timeout_sec=timeout):
            return None
        req = GetParameters.Request()
        req.names = names
        fut = cli.call_async(req)
        t_end = time.monotonic() + timeout
        while not fut.done() and time.monotonic() < t_end:
            time.sleep(0.02)
        if not fut.done() or fut.result() is None:
            return None
        out = {}
        for n, pv in zip(names, fut.result().values):
            if pv.type == 3:      # double
                out[n] = pv.double_value
            elif pv.type == 2:    # integer
                out[n] = float(pv.integer_value)
        return out
    finally:
        node.destroy_client(cli)


def get_settings(node):
    """Live settings from the running nodes; the vesc.yaml file if they don't answer."""
    live, missing = {}, []
    for node_name, names in PARAMS.items():
        got = get_params(node, node_name, names)
        if got is None or len(got) < len(names):
            missing.append(node_name)
        else:
            live.update({KEYS[k]: v for k, v in got.items()})
    filev = read_vesc_yaml()
    if not missing:
        s = dict(live, source='read live from the running bringup')
    else:
        s = dict(filev, source=f'from {VESC_YAML} (not answering: {", ".join(missing)})')
    diffs = [k for k in live if k in filev and abs(live[k] - filev[k]) > 1e-9]
    return s, diffs, filev


def print_limits(s, target, mppi_steer=None):
    g, o, lo, hi = s['gain'], s['offset'], s['servo_min'], s['servo_max']
    L, R = side_info(s, +1), side_info(s, -1)
    mppi = f'{mppi_steer:.4f} (running mppi_node)' if mppi_steer else f'{target:.4f} (--target)'
    print(f'\nSteering settings, {s["source"]}:')
    print(f'  servo = {g:+.4f} x angle + {o:.4f}, clipped to [{lo:.3f}, {hi:.3f}]; '
          f'straight = servo {o:.3f} = {pulse_us(o):.0f} us')
    print(f'\n  {"limit, in command-path order":<52}{"LEFT (+)":<26}RIGHT (-)')
    print(f'  {"1 MPPI MAX_STEER (planner and sent command)":<52}{"+" + mppi:<26}-{mppi}')
    print(f'  {"2 ackermann_mux (passes /drive while LB held)":<52}{"no limit":<26}no limit')
    print(f'  {"3 ackermann_to_vesc: angle -> servo value":<52}{"no limit (mapping)":<26}no limit (mapping)')
    lft = f'{L["clip_angle"]:+.4f} (servo {L["clip_servo"]:.3f})'
    rgt = f'{R["clip_angle"]:+.4f} (servo {R["clip_servo"]:.3f})'
    print(f'  {"4 vesc_driver servo_min/servo_max (vesc.yaml)":<52}{lft:<26}{rgt}')
    lft = f'{L["fw_angle"]:+.4f} (servo {0.0 if g < 0 else 1.0:.0f})'
    rgt = f'{R["fw_angle"]:+.4f} (servo {1.0 if g < 0 else 0.0:.0f})'
    print(f'  {"5 VESC firmware 0..1 -> 1000..2000 us (fixed)":<52}{lft:<26}{rgt}')
    print(f'  {"6 servo travel, servo saver, steering stops":<52}{"stand + circle test":<26}stand + circle test')
    print(f'  {"7 tires: effective angle shrinks with speed":<52}{"circle test (low speed)":<26}circle test (low speed)')
    t = mppi_steer or target
    print()
    for side, name, info in ((+1, 'LEFT ', L), (-1, 'RIGHT', R)):
        sv = to_servo(side * t, s)
        csv_ = clip_servo(sv, s)
        if abs(csv_ - sv) > 1e-9:
            print(f'  {name} {side * t:+.4f} -> servo {sv:.4f}: CLIPPED to {csv_:.3f} ({pulse_us(csv_):.0f} us); '
                  f'the car gets at most {info["clip_angle"]:+.4f} commanded')
        else:
            print(f'  {name} {side * t:+.4f} -> servo {sv:.4f} ({pulse_us(sv):.0f} us): passes the clip, '
                  f'{abs(info["clip_angle"]) - t:.4f} rad to spare')
    tight = 'LEFT' if abs(L['clip_angle']) < abs(R['clip_angle']) else 'RIGHT'
    print(f'  Tightest software limit: {tight} at {min(abs(L["clip_angle"]), abs(R["clip_angle"])):.4f} rad '
          'commanded. Commands are not real wheel angles: the circle test measures those.')


# ----------------------------------------------------------------------------- ROS node
def make_node(record=False, drive=False):
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from ackermann_msgs.msg import AckermannDriveStamped
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Imu
    from std_msgs.msg import Float64

    class Tester(Node):
        def __init__(self):
            super().__init__('max_steer_test')
            self.lock = threading.Lock()
            self.target = None       # (speed, steer, until): until = time to go back to straight
            self.record = record
            self.data = {k: [] for k in COLUMNS}
            self.last = {'cmd': None, 'cmd_t': None, 'servo': float('nan'), 'servo_t': None,
                         'volt': float('nan'), 'core_t': None, 'v': 0.0, 'odom_t': None,
                         'pose_t': None, 'imu_t': None}
            if drive:
                self.pub = self.create_publisher(AckermannDriveStamped, '/drive', 10)
                self.create_timer(0.05, self.tick)   # 20 Hz, inside the mux's 0.2 s timeout
            self.create_subscription(AckermannDriveStamped, '/ackermann_cmd', self.on_cmd, 10)
            self.create_subscription(Float64, '/sensors/servo_position_command', self.on_servo, 10)
            self.create_subscription(Odometry, '/odom', self.on_odom, 10)
            self.create_subscription(Imu, '/sensors/imu/raw', self.on_imu, 50)
            self.create_subscription(Odometry, '/pf/pose/odom', self.on_pose, 10)
            try:
                from vesc_msgs.msg import VescStateStamped
                self.create_subscription(VescStateStamped, '/sensors/core', self.on_core, 10)
            except ImportError:
                self.get_logger().warn('vesc_msgs not found: no battery voltage')

        def add(self, key, row):
            if self.record:
                self.data[key].append(row)

        def tick(self):
            with self.lock:
                tgt = self.target
            if tgt is None:
                return
            speed, steer, until = tgt
            if until is not None and time.monotonic() > until:
                speed, steer = 0.0, 0.0          # rest the servo: straight, stopped
            m = AckermannDriveStamped()
            m.header.stamp = self.get_clock().now().to_msg()
            m.drive.speed = float(speed)
            m.drive.steering_angle = float(steer)
            self.pub.publish(m)

        def set_target(self, speed, steer=0.0, hold_max=None):
            with self.lock:
                self.target = None if speed is None else (
                    speed, steer, None if hold_max is None else time.monotonic() + hold_max)

        def cmd_matches(self, speed, steer, max_age=0.3):
            c, t = self.last['cmd'], self.last['cmd_t']
            return (c is not None and time.monotonic() - t < max_age
                    and abs(c[0] - speed) < 1e-4 and abs(c[1] - steer) < 1e-4)

        def wait_reaching(self, speed, steer, timeout):
            t_end = time.monotonic() + timeout
            while time.monotonic() < t_end:
                if self.cmd_matches(speed, steer):
                    return True
                time.sleep(0.05)
            return False

        def on_cmd(self, m):
            t = time.monotonic()
            self.last['cmd'], self.last['cmd_t'] = (m.drive.speed, m.drive.steering_angle), t
            self.add('cmd', [t, m.drive.speed, m.drive.steering_angle])

        def on_servo(self, m):
            t = time.monotonic()
            self.last['servo'], self.last['servo_t'] = m.data, t
            self.add('servo', [t, m.data])

        def on_odom(self, m):
            t = time.monotonic()
            self.last['v'], self.last['odom_t'] = m.twist.twist.linear.x, t
            self.add('odom', [t, m.twist.twist.linear.x])

        def on_imu(self, m):
            t = time.monotonic()
            self.last['imu_t'] = t
            self.add('imu', [t, m.angular_velocity.z])      # VESC IMU: deg/s, CCW positive

        def on_pose(self, m):
            t = time.monotonic()
            q = m.pose.pose.orientation
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            self.last['pose_t'] = t
            self.add('pose', [t, m.pose.pose.position.x, m.pose.pose.position.y, yaw])

        def on_core(self, m):
            t = time.monotonic()
            self.last['volt'], self.last['core_t'] = m.state.voltage_input, t
            self.add('core', [t, m.state.speed, m.state.voltage_input, m.state.current_motor])

    rclpy.init()
    node = Tester()
    ex = SingleThreadedExecutor()
    ex.add_node(node)
    th = threading.Thread(target=ex.spin, daemon=True)
    th.start()

    def shutdown():
        if drive:
            node.set_target(0.0, 0.0)
            time.sleep(0.5)
            node.set_target(None)
            time.sleep(0.1)
        ex.shutdown()
        th.join(timeout=2.0)
        node.destroy_node()
        rclpy.try_shutdown()
    return node, shutdown


def preflight(node, args, drive, want_pf=False):
    """Settings, battery, nothing else driving. Returns the settings dict."""
    time.sleep(1.5)                        # discovery and first messages
    s, diffs, _ = get_settings(node)
    if not all(k in s for k in ('gain', 'offset', 'servo_min', 'servo_max')):
        sys.exit('could not read the steering settings (bringup not running and vesc.yaml not found)')
    mppi = get_params(node, 'mppi_node', ['max_steer'], timeout=0.3) if not drive else None
    print_limits(s, args.target, (mppi or {}).get('max_steer') or None)
    if diffs:
        print(f'\nWARNING: the running nodes differ from vesc.yaml in {", ".join(diffs)}: vesc.yaml was '
              'edited after bringup started. The nodes read it only at start: restart bringup to apply.')
    if node.last['core_t'] is None:
        if drive:
            sys.exit('\nno /sensors/core: start the car stack (sick_bringup_launch.py) first')
        print('\n(no /sensors/core: bringup not running, no battery reading)')
    else:
        v = node.last['volt']
        print(f'\nBattery {v:.2f} V at rest ({v / 3:.2f} V per cell, 3S)')
        if v < LOW_BATTERY_V:
            print(f'WARNING: battery below {LOW_BATTERY_V} V: charge it before testing.')
    if drive:
        n = node.count_publishers('/drive')
        if n > 1:
            sys.exit(f'\n{n - 1} other publisher(s) on /drive (MPPI, another test?): stop them first')
        if want_pf and node.last['pose_t'] is None:
            print('No particle-filter pose on /pf/pose/odom: arcs are measured with the IMU and wheel '
                  'speed only (fine; the PF adds a second measurement).')
        if want_pf and (node.last['imu_t'] is None or node.last['odom_t'] is None) and node.last['pose_t'] is None:
            sys.exit('no IMU (/sensors/imu/raw) or wheel speed (/odom) and no particle filter: nothing to measure with')
    return s


def new_out_dir(root, mode):
    d = Path(root).expanduser() / f'{datetime.datetime.now():%Y-%m-%d_%H-%M-%S}_maxsteer_{mode}'
    d.mkdir(parents=True, exist_ok=False)
    if VESC_YAML.exists():
        shutil.copy(VESC_YAML, d / 'vesc.yaml')
    return d


def ask(prompt, valid):
    while True:
        try:
            a = input(prompt).strip()
        except EOFError:
            return 'q', ''
        if a[:1].lower() in valid or (a == '' and '' in valid):
            return a[:1].lower(), a[1:].strip()


def frange(a, b, step):
    out, x = [], a
    while x < b - 1e-6:
        out.append(round(x, 4))
        x += step
    out.append(round(b, 4))
    return out


# ----------------------------------------------------------------------------- limits mode
def run_limits(args):
    node, shutdown = make_node()
    try:
        preflight(node, args, drive=False)
    finally:
        shutdown()


# ----------------------------------------------------------------------------- stand mode
def run_stand(args):
    out = new_out_dir(args.out_root, 'stand')
    node, shutdown = make_node(drive=True)
    results = []
    try:
        s = preflight(node, args, drive=True)
        json.dump({'mode': 'stand', 'args': vars(args), 'settings': s,
                   'started': datetime.datetime.now().isoformat()}, open(out / 'meta.json', 'w'), indent=1)
        print(f'\nSaving to {out}\n'
              '\nCar on a stand, wheels off the ground; speed is 0 throughout. Hold LB the whole time.\n'
              f'Each step turns the command {args.step} rad further, about 1 degree at the wheel: tape a ruler\n'
              'flat against the outside of a front wheel so its tip moves visibly, and mark the tip on paper.\n'
              'Answer y = moved further, n = did not move, b = servo buzzing/straining (ends this side),\n'
              '? = unsure; a note may follow the letter ("n hits the knuckle").\n'
              f'After {args.hold_max:.0f} s at one angle the wheels go back to straight, to spare the servo.')
        for side, name in ((+1, 'LEFT'), (-1, 'RIGHT')):
            info = side_info(s, side)
            clip = abs(info['clip_angle'])
            top = min(clip, args.max_angle)
            angles = frange(args.start, top, args.step)
            a, _ = ask(f'\n{name}: {len(angles)} steps, {args.start:.2f} to {top:.4f} rad (vesc.yaml clip: '
                       f'{clip:.4f}). Hold LB, press Enter (s = skip side, q = quit): ', ('', 's', 'q'))
            if a == 'q':
                break
            if a == 's':
                continue
            # a tiny, distinctive angle: without LB the joystick sends exactly 0, which must not count
            probe = side * 0.001
            node.set_target(0.0, probe)
            while not node.wait_reaching(0.0, probe, 3.0):
                a, _ = ask('  The test\'s commands are not reaching the car: LB is not held. Hold LB and '
                           'press Enter to retry (s = skip side, q = quit): ', ('', 's', 'q'))
                if a in ('s', 'q'):
                    break
            if not node.cmd_matches(0.0, probe):
                node.set_target(0.0, 0.0)
                if a == 'q':
                    break
                continue
            side_rows = []
            quit_all = False
            for i, ang in enumerate(angles):
                cmd = side * ang
                while True:
                    node.set_target(0.0, cmd, hold_max=args.hold_max)
                    time.sleep(args.hold)
                    ok = node.cmd_matches(0.0, cmd)
                    servo = node.last['servo']
                    print(f'  [{i + 1}/{len(angles)}] {cmd:+.4f} rad -> servo {servo:.3f} '
                          f'({pulse_us(servo):.0f} us)' + ('' if ok else '   NOT REACHING THE CAR'))
                    if ok:
                        break
                    r, _ = ask('    LB is not held: hold it and press Enter to retry this step '
                               '(s = skip side, q = quit): ', ('', 's', 'q'))
                    if r in ('s', 'q'):
                        break
                if not ok:
                    quit_all = r == 'q'
                    break
                exp = clip_servo(to_servo(cmd, s), s)
                ans, note = ask('    wheels moved further than the last step? y/n/b/? (+ note): ',
                                ('y', 'n', 'b', '?', 'q'))
                if ans == 'q':
                    quit_all = True
                    break
                row = {'side': name, 'step': i, 'steer_cmd': cmd, 'servo_expected': round(exp, 4),
                       'servo_sent': servo, 'pulse_us': round(pulse_us(servo)), 'reached_car': int(ok),
                       'answer': ans, 'note': note}
                results.append(row)
                side_rows.append(row)
                if ans == 'b':
                    print('    Servo straining: back to straight for 2 s, ending this side.')
                    break
                if ans == 'n' and len(side_rows) >= 2 and side_rows[-2]['answer'] == 'n':
                    print('    Two steps without movement: the stop is found, ending this side.')
                    break
            node.set_target(0.0, 0.0)
            time.sleep(2.0)
            stand_summary(name, side_rows, clip)
            if quit_all:
                break
    except KeyboardInterrupt:
        print('\nstopped')
    finally:
        shutdown()
        if results:
            with open(out / 'stand_results.csv', 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(results[0]))
                w.writeheader()
                w.writerows(results)
            print(f'\nSaved {out / "stand_results.csv"}')


def stand_summary(name, rows, clip):
    if not rows:
        return
    moved = [r for r in rows if r['answer'] == 'y']
    last = rows[-1]
    at_clip = abs(abs(last['steer_cmd']) - clip) < 1e-3
    if last['answer'] == 'y' and at_clip:
        print(f'  {name}: the wheels still moved at the vesc.yaml clip ({clip:.4f}): the SOFTWARE clip stops '
              'this side. The hardware may allow more: widen servo_min/servo_max a little, restart bringup, '
              'run stand again.')
    elif last['answer'] == 'b':
        keep = f' Keep commands at or below {moved[-1]["steer_cmd"]:+.4f}.' if moved else ''
        print(f'  {name}: servo strained at {last["steer_cmd"]:+.4f} (servo {last["servo_sent"]:.3f}): '
              f'a MECHANICAL stop.{keep}')
    elif moved and last['answer'] == 'n':
        print(f'  {name}: the wheels stopped moving after {moved[-1]["steer_cmd"]:+.4f} (servo '
              f'{moved[-1]["servo_sent"]:.3f}), inside the clip ({clip:.4f}): a MECHANICAL/servo stop. '
              'Widening the clip will not help this side.')
    else:
        print(f'  {name}: no clear result (answers: {" ".join(r["answer"] for r in rows)}).')


# ----------------------------------------------------------------------------- circle mode
def run_circle(args):
    out = new_out_dir(args.out_root, 'circle')
    node, shutdown = make_node(record=True, drive=True)
    segs = []
    s = None
    try:
        s = preflight(node, args, drive=True, want_pf=True)
        json.dump({'mode': 'circle', 'args': vars(args), 'settings': s, 'wheelbase': WB,
                   'lidar_ahead': LIDAR_AHEAD, 'started': datetime.datetime.now().isoformat()},
                  open(out / 'meta.json', 'w'), indent=1)
        print(f'\nRecording to {out}')
        for i, ang in enumerate(args.angles):
            side = 'LEFT' if ang > 0 else 'RIGHT'
            sv = to_servo(ang, s)
            clipped = abs(clip_servo(sv, s) - sv) > 1e-9
            r_exp = WB / math.tan(0.9 * abs(ang))        # wheels turn about 0.9x the command
            t_drive = min(args.max_time, args.settle + math.radians(args.arc_deg) * r_exp / args.speed)
            print(f'\n[{i + 1}/{len(args.angles)}] {ang:+.4f} rad ({side}), servo {clip_servo(sv, s):.3f}'
                  + (' (CLIPPED by vesc.yaml)' if clipped else '')
                  + f': arc radius ~{r_exp:.2f} m, needs about {2 * r_exp + 1.0:.1f} m clear on the '
                  f'{side.lower()} side; drives {t_drive:.1f} s at {args.speed} m/s.')
            a, _ = ask('  Place the car, hold LB, press Enter (s = skip, q = quit): ', ('', 's', 'q'))
            if a == 'q':
                break
            if a == 's':
                continue
            node.set_target(0.0, ang)                    # wheels turned, standing still
            while not node.wait_reaching(0.0, ang, 3.0):
                a, _ = ask('  The test\'s commands are not reaching the car: LB is not held. Hold LB and '
                           'press Enter to retry (s = skip, q = quit): ', ('', 's', 'q'))
                if a in ('s', 'q'):
                    break
            if not node.cmd_matches(0.0, ang):
                node.set_target(0.0, 0.0)
                if a == 'q':
                    break
                continue
            t_still0 = time.monotonic()
            time.sleep(args.still)                       # gyro offset, servo settles
            t_still1 = time.monotonic()
            node.set_target(args.speed, ang)
            t_go = time.monotonic()
            aborted = 0
            time.sleep(0.5)
            while time.monotonic() - t_go < t_drive:
                if not node.cmd_matches(args.speed, ang, max_age=0.4):
                    aborted = 1
                    print('  Command stopped reaching the car (LB let go?): stopping this arc.')
                    break
                time.sleep(0.05)
            t_end = time.monotonic()
            node.set_target(0.0, ang)                    # brake on the arc
            time.sleep(1.2)
            node.set_target(0.0, 0.0)
            seg = dict(zip(SEG_COLUMNS, [i, ang, args.speed, t_still0, t_still1, t_go, t_end, aborted]))
            segs.append(seg)
            save_data(out, node.data, segs)
            r = analyze_arc(snapshot(node.data), seg, args.settle)
            print('  ' + arc_line(r))
            time.sleep(0.5)
    except KeyboardInterrupt:
        print('\nstopped')
    finally:
        shutdown()
        save_data(out, node.data, segs)
    if segs and s is not None:
        print(f'\nSaved in {out}')
        report(snapshot(node.data), segs, args.settle, args.target, s, out)


def snapshot(data):
    import numpy as np
    return {k: (np.array(list(v), dtype=float) if len(v) else np.zeros((0, len(COLUMNS[k]))))
            for k, v in data.items()}


def save_data(out, data, segs):
    for k, rows in data.items():
        with open(out / f'{k}.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(COLUMNS[k])
            w.writerows(list(rows))
    with open(out / 'segments.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=SEG_COLUMNS)
        w.writeheader()
        w.writerows(segs)


# ----------------------------------------------------------------------------- analysis
def fit_circle(x, y):
    """Least-squares (Kasa) circle: centre, radius, rms distance of the points from it."""
    import numpy as np
    A = np.c_[x, y, np.ones_like(x)]
    (D, E, F), *_ = np.linalg.lstsq(A, -(x * x + y * y), rcond=None)
    cx, cy = -D / 2, -E / 2
    r = math.sqrt(max(cx * cx + cy * cy - F, 0.0))
    rms = float(np.sqrt(np.mean((np.hypot(x - cx, y - cy) - r) ** 2)))
    return cx, cy, r, rms


def analyze_arc(D, seg, settle):
    """Effective steering angle of one arc: IMU (yaw / distance) and PF (circle fit)."""
    import numpy as np
    trap = getattr(np, 'trapezoid', None) or np.trapz
    ang, spd = float(seg['steer']), float(seg['speed'])
    w0, w1 = float(seg['t_go']) + settle, float(seg['t_end'])
    r = {'cmd': ang, 'servo': float('nan'), 'imu': float('nan'), 'pf': float('nan'), 'R': float('nan'),
         'turn_deg': float('nan'), 'v': float('nan'), 'problems': [], 'pf_problems': []}
    if int(float(seg.get('aborted', 0))):
        r['problems'].append('arc aborted')
    if w1 - w0 < 2.0:
        r['problems'].append(f'only {max(w1 - w0, 0):.1f} s of steady driving')
        return r
    inwin = lambda A: (A[:, 0] >= w0) & (A[:, 0] <= w1)
    C = D['cmd']
    mc = inwin(C)
    if mc.sum() < 5 or np.mean((np.abs(C[mc, 2] - ang) < 1e-4) & (np.abs(C[mc, 1] - spd) < 1e-4)) < 0.95:
        r['problems'].append('test command not reaching the car the whole time (LB?)')
    S = D['servo']
    ms = inwin(S)
    if ms.any():
        r['servo'] = float(np.median(S[ms, 1]))
    I, O = D['imu'], D['odom']
    m0 = (I[:, 0] >= float(seg['t_still0'])) & (I[:, 0] <= float(seg['t_still1']))
    off = float(np.mean(I[m0, 1])) if m0.sum() >= 10 else GYRO_OFFSET_DPS
    r['gyro_offset'] = off
    mi, mo = inwin(I), inwin(O)
    if mi.sum() >= 20 and mo.sum() >= 20:
        ti, wz = I[mi, 0], np.radians(I[mi, 1] - off)
        dpsi = float(trap(wz, ti))
        dist = float(trap(O[mo, 1], O[mo, 0]))
        r['turn_deg'] = math.degrees(dpsi)
        r['v'] = dist / max(O[mo, 0][-1] - O[mo, 0][0], 1e-3)
        if dist > 0.5:
            r['imu'] = math.atan(WB * dpsi / dist)
            thirds = []
            edges = np.linspace(w0, w1, 4)
            for a_, b_ in zip(edges[:-1], edges[1:]):
                ki, ko = (ti >= a_) & (ti <= b_), (O[:, 0] >= a_) & (O[:, 0] <= b_)
                dd = float(trap(O[ko, 1], O[ko, 0])) if ko.sum() > 3 else 0.0
                if ki.sum() > 3 and dd > 0.1:
                    thirds.append(math.atan(WB * float(trap(wz[ki], ti[ki])) / dd))
            if len(thirds) == 3 and max(thirds) - min(thirds) > 0.04:
                r['problems'].append(f'turn not steady ({min(thirds):+.3f}..{max(thirds):+.3f})')
            if r['v'] < 0.6 * spd:
                r['problems'].append(f'slow: {r["v"]:.2f} m/s of {spd}')
    else:
        r['problems'].append('no IMU or wheel speed')
    P = D['pose']
    mp = inwin(P)
    if mp.sum() >= 30:
        yaw = np.unwrap(P[mp, 3])
        x = P[mp, 1] - LIDAR_AHEAD * np.cos(yaw)
        y = P[mp, 2] - LIDAR_AHEAD * np.sin(yaw)
        _, _, R, rms = fit_circle(x, y)
        cover = yaw[-1] - yaw[0]
        jump = float(np.hypot(np.diff(x), np.diff(y)).max())
        if jump > 0.15:
            r['pf_problems'].append(f'pose jump {jump:.2f} m')
        if rms > 0.04:
            r['pf_problems'].append(f'path off a circle by {rms * 100:.0f} cm rms')
        if abs(cover) < math.radians(90):
            r['pf_problems'].append(f'only {math.degrees(abs(cover)):.0f} deg of arc')
        if R > 0:
            r['R'] = R
            r['pf'] = math.copysign(math.atan(WB / R), cover)
    imu_ok, pf_ok = not math.isnan(r['imu']), not math.isnan(r['pf']) and not r['pf_problems']
    if imu_ok and pf_ok and abs(r['imu'] - r['pf']) > 0.03:
        r['problems'].append(f'IMU and PF disagree by {abs(r["imu"] - r["pf"]):.3f}')
    r['best'] = r['pf'] if pf_ok else r['imu']
    r['ok'] = not r['problems'] and not math.isnan(r['best'])
    return r


def arc_line(r):
    pf = f'{r["pf"]:+.3f}' if not math.isnan(r['pf']) else '  -   '
    if r['pf_problems']:
        pf += '?'
    q = 'OK' if r['ok'] else 'CHECK: ' + '; '.join(r['problems'] + r['pf_problems'])
    ratio = r['best'] / r['cmd'] if r['cmd'] and not math.isnan(r['best']) else float('nan')
    return (f'cmd {r["cmd"]:+.4f}  servo {r["servo"]:.3f}  IMU {r["imu"]:+.3f}  PF {pf}  '
            f'turn {r["turn_deg"]:+5.0f} deg  real/cmd {ratio:.2f}  {q}')


def report(D, segs, settle, target, s, out):
    rows = [analyze_arc(D, seg, settle) for seg in segs]
    print('\nEffective steering angle [rad] = atan(wheelbase / turn radius), the angle MPPI\'s model uses.')
    print('IMU: yaw rate / wheel speed. In tight turns the wheel speed runs a little above the rear-axle '
          'speed\n(the front wheels travel a wider circle), so IMU can read up to ~0.01 low at full lock. '
          'PF has no such bias.\n')
    for r in rows:
        print('  ' + arc_line(r))
    with open(out / 'results.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['steer_cmd', 'servo', 'effective_imu', 'effective_pf', 'radius_pf', 'turn_deg',
                    'speed', 'best', 'quality'])
        for r in rows:
            w.writerow([r['cmd'], round(r['servo'], 4), round(r['imu'], 4), round(r['pf'], 4),
                        round(r['R'], 3), round(r['turn_deg'], 1), round(r['v'], 3), round(r['best'], 4),
                        'OK' if r['ok'] else '; '.join(r['problems'] + r['pf_problems'])])
    print(f'\nwritten {out / "results.csv"}')
    best_by_side = {}
    for side, name in ((+1, 'LEFT'), (-1, 'RIGHT')):
        rs = sorted([r for r in rows if r['ok'] and r['cmd'] * side > 0], key=lambda r: abs(r['cmd']))
        if not rs:
            print(f'\n{name}: no good arcs.')
            continue
        top = max(rs, key=lambda r: abs(r['best']))
        best_by_side[name] = abs(top['best'])
        clip = abs(side_info(s, side)['clip_angle'])
        print(f'\n{name}: largest real angle {abs(top["best"]):.3f} rad, at command {abs(top["cmd"]):.3f} '
              f'(vesc.yaml clip {clip:.4f}).')
        for r1, r2 in zip(rs[:-1], rs[1:]):
            dc = abs(r2['cmd']) - abs(r1['cmd'])
            if dc > 1e-3:
                slope = (abs(r2['best']) - abs(r1['best'])) / dc
                tag = ('  <- stopped growing: a mechanical/servo stop' if slope < 0.3 else
                       '  <- growing slowly: near a stop?' if slope < 0.6 else '')
                print(f'  {abs(r1["cmd"]):.3f} -> {abs(r2["cmd"]):.3f}: real angle grows '
                      f'{slope:.2f} rad per rad of command{tag}')
        reach = abs(top['best']) >= target - 0.005
        print(f'  Reaches {target:.2f} rad real: {"YES" if reach else "NO"}'
              + ('' if reach else f' ({target - abs(top["best"]):.3f} short)'))
        small = rs[0]
        ratio = abs(small['best']) / abs(small['cmd'])
        if abs(ratio - 1) > 0.03:
            g_new = s['gain'] / ratio
            clip_new = abs(side_info(dict(s, gain=g_new), side)['clip_angle'])
            print(f'  At {abs(small["cmd"]):.2f} the wheels give {ratio:.2f}x the command. A gain of '
                  f'{g_new:+.3f} (now {s["gain"]:+.3f}) would make commands mean real angles; this side\'s '
                  f'clip would then be {clip_new:.4f} rad.')
    if len(best_by_side) == 2:
        both = min(best_by_side.values())
        print(f'\nBoth sides reach {both:.3f} rad real. MPPI plans with {target:.2f}: '
              + ('fine.' if both >= target - 0.005 else
                 f'its model expects {target - both:.3f} rad more turning than the car has at full lock.'))


def run_analyze(args):
    import numpy as np
    out = Path(args.folder).expanduser()
    meta = json.load(open(out / 'meta.json'))
    D = {}
    for k, cols in COLUMNS.items():
        p = out / f'{k}.csv'
        D[k] = (np.loadtxt(p, delimiter=',', skiprows=1, ndmin=2)
                if p.exists() and sum(1 for _ in open(p)) > 1 else np.zeros((0, len(cols))))
    with open(out / 'segments.csv') as f:
        segs = list(csv.DictReader(f))
    report(D, segs, meta['args']['settle'], args.target or meta['args']['target'], meta['settings'], out)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--target', type=float, default=None,
                    help=f'steering angle to check [rad] (default {TARGET}, MPPI MAX_STEER)')
    ap.add_argument('--out-root', default=str(OUT_ROOT), help='where the run folders go')
    sub = ap.add_subparsers(dest='mode', required=True)
    sub.add_parser('limits', help='no motion: print every steering limit')
    st = sub.add_parser('stand', help='car on a stand: step outward, you say where the wheels stop')
    st.add_argument('--start', type=float, default=0.30, help='first angle [rad]')
    st.add_argument('--step', type=float, default=0.02, help='step [rad]')
    st.add_argument('--max-angle', type=float, default=0.6, help='never command beyond this [rad]')
    st.add_argument('--hold', type=float, default=1.0, help='seconds at each step before asking')
    st.add_argument('--hold-max', type=float, default=10.0, help='back to straight after this [s]')
    c = sub.add_parser('circle', help='slow arcs on the floor: real angle at each command')
    c.add_argument('--angles', type=float, nargs='+', default=CIRCLE_ANGLES)
    c.add_argument('--speed', type=float, default=0.6, help='m/s (0.5-1.0: below 0.5 the motor stutters)')
    c.add_argument('--arc-deg', type=float, default=240.0, help='degrees of circle measured per arc')
    c.add_argument('--max-time', type=float, default=15.0, help='longest drive per arc [s]')
    c.add_argument('--settle', type=float, default=1.5, help='seconds after starting before measuring')
    c.add_argument('--still', type=float, default=1.5, help='seconds standing still before each arc (gyro offset)')
    a = sub.add_parser('analyze', help='re-analyze a circle folder')
    a.add_argument('folder')
    args = ap.parse_args()
    if args.mode != 'analyze' and args.target is None:
        args.target = TARGET
    if args.mode == 'limits':
        run_limits(args)
    elif args.mode == 'stand':
        run_stand(args)
    elif args.mode == 'circle':
        if not 0.4 <= args.speed <= 1.0:
            sys.exit('--speed must be 0.4-1.0 m/s: slower stutters, faster lets the tires slide')
        if max(abs(x) for x in args.angles) > 0.6:
            sys.exit('angles above 0.6 rad: beyond anything this car can steer')
        run_circle(args)
    else:
        run_analyze(args)


if __name__ == '__main__':
    main()
