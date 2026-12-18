"""Estimator table shared by state_estimation's estimation_launch.py and mppi's race3_real_launch.py.

THE SWITCH (RoboRacer_B_est, 2026-12-04): the top-level key `estimator` in the MPPI config file
(mppi/config/mppi_params.yaml, or whatever file you pass with config:=):

    estimator: pf     # pf | 1A | 1C

Both launch files read it, so the localization and MPPI always agree. A missing key means 'pf' (the solo particle
filter, today's behaviour). `estimator:=<name>` on the command line wins over the file, for one run.

Each estimator's settings are in config/estimators/<name>.yaml: whether it can run on the car, and the MPPI
settings that match its pose (pose_topic, pose_offset, delay_comp, detector_laser_x_offset).
"""
import os

import yaml
from ament_index_python.packages import get_package_share_directory

NAMES = ('pf', '1A', '1B', '1C', '2A')
ALIASES = {'race': 'pf', 'PF': 'pf', '1a': '1A', '1b': '1B', '1c': '1C', '2a': '2A'}
CONFIG_KEY = 'estimator'
DEFAULT = 'pf'


def _share():
    return get_package_share_directory('state_estimation')


def default_config():
    """The MPPI config file the race3 launch files use by default."""
    return os.path.join(get_package_share_directory('mppi'), 'config', 'mppi_params.yaml')


def normalize(name):
    name = str(name).strip()
    return ALIASES.get(name, name)


def from_config(config_path):
    """The `estimator` key of the MPPI config file ('pf' if the key is missing)."""
    with open(config_path) as f:
        cfg = yaml.safe_load(f) or {}
    return normalize(cfg.get(CONFIG_KEY) or DEFAULT)


def resolve(arg, config_path):
    """(name, source): the command-line argument if given, else the config file's key."""
    if str(arg).strip():
        return normalize(arg), 'command line (estimator:=)'
    return from_config(config_path), f"'{CONFIG_KEY}' in {config_path}"


def load(name):
    """Settings of one estimator; raises with a clear message if it can't run on the car."""
    name = normalize(name)
    if name not in NAMES:
        raise RuntimeError(f'unknown estimator {name!r}; choose one of {", ".join(NAMES)}')
    with open(os.path.join(_share(), 'config', 'estimators', f'{name}.yaml')) as f:
        cfg = yaml.safe_load(f)
    if not cfg.get('available', False):
        raise RuntimeError(f'estimator {name!r} is not available on the car: {cfg.get("reason", "")}')
    cfg['name'] = name
    return cfg


# ---------------------------------------------------------------- is the matching localization running?

POSE_TOPICS = {'/state_estimate': '1A/1B/1C chain (estimation_launch.py estimator 1A, 1B or 1C)',
               '/pf/pose/odom': 'particle filter'}
EKF1C_TOPIC = '/ekf1c/odometry'        # only the 1C chain publishes it: tells 1C from 1A/1B (same pose settings)


def running_localization(timeout=5.0, settle=1.5):
    """Publisher counts {'/state_estimate': n, '/pf/pose/odom': n} as seen in the ROS graph now.

    Waits up to `timeout` s for either topic to get a publisher, then `settle` s more so the rest of a 1A chain is
    discovered too. Uses its own rclpy context (safe inside a launch file)."""
    import time
    import rclpy
    ctx = rclpy.Context()
    rclpy.init(context=ctx)
    try:
        node = rclpy.create_node('estimator_check', context=ctx, enable_rosout=False,
                                 start_parameter_services=False)
        t_end, seen_at = time.monotonic() + timeout, None
        while True:
            counts = {t: node.count_publishers(t) for t in (*POSE_TOPICS, EKF1C_TOPIC)}
            now = time.monotonic()
            if any(counts.values()) and seen_at is None:
                seen_at = now
            if (seen_at is not None and now - seen_at >= settle) or (seen_at is None and now > t_end):
                break
            time.sleep(0.1)
        node.destroy_node()
        return counts
    finally:
        rclpy.shutdown(context=ctx)


def check_running(est, timeout=5.0):
    """Raise RuntimeError unless the running localization matches `est` (a load() result). Returns a log line."""
    counts = running_localization(timeout)
    chain, pf = counts['/state_estimate'] > 0, counts['/pf/pose/odom'] > 0
    want = est['mppi']['pose_topic']
    fix = ("Either restart the localization (ros2 launch state_estimation estimation_launch.py, same config:=) or "
           "change 'estimator:' in the config file; check_estimator:=false skips this check")
    if want == '/state_estimate' and not chain:
        what = 'the particle filter alone (estimator pf)' if pf else 'no localization at all'
        raise RuntimeError(f"estimator {est['name']}: MPPI needs /state_estimate, but {what} is running. {fix}")
    if want == '/state_estimate':
        # 1A/1B and 1C share MPPI's pose settings, so a mix-up would drive fine but be recorded under the wrong name
        c1 = counts.get(EKF1C_TOPIC, 0) > 0
        if est['name'] == '1C' and not c1:
            raise RuntimeError(f"estimator 1C: the running chain has no ekf1c ({EKF1C_TOPIC} has no publisher), so it "
                               f"is 1A or 1B. {fix}")
        if est['name'] != '1C' and c1:
            raise RuntimeError(f"estimator {est['name']}: the running chain is 1C ({EKF1C_TOPIC} has a publisher). {fix}")
    if want == '/pf/pose/odom' and chain:
        raise RuntimeError(f"estimator pf: the running localization is the 1A/1B/1C chain (/state_estimate has a "
                           f"publisher), so MPPI would drive on the wrong pose settings. {fix}")
    if want == '/pf/pose/odom' and not pf:
        raise RuntimeError(f"estimator pf: no /pf/pose/odom publisher, the particle filter is not running. {fix}")
    return (f"[estimator check] OK: estimator {est['name']}, running localization publishes "
            + ', '.join(f'{t} ({n})' for t, n in counts.items() if n))
