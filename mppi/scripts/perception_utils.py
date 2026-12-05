"""ROS-independent timing and motion helpers for the opponent pipeline."""
from bisect import bisect_left
from collections import deque
from dataclasses import replace
import math


def scan_times(stamp, count, time_increment, stamp_at_end=False, time_offset=0.0):
    """Return first, middle and last beam times in the odometry clock.

    Standard LaserScan stamps refer to the first beam. Some SICK setups stamp
    the end of the sweep instead; choose that convention explicitly on the car.
    Never turn invalid timing metadata into an apparently valid point cloud.
    """
    if (not all(map(math.isfinite, (stamp, time_increment, time_offset)))
            or stamp <= 0.0 or time_increment < 0.0 or count < 0):
        raise ValueError('invalid LiDAR timestamp or beam interval')
    duration = max(0, count - 1) * time_increment
    if duration > 0.3:
        raise ValueError('LiDAR sweep exceeds 0.3 seconds')
    first = stamp + time_offset - (duration if stamp_at_end else 0.0)
    if first <= 0.0:
        raise ValueError('LiDAR first-beam time must be positive')
    return first, first + 0.5 * duration, first + duration


class PoseHistory:
    """Interpolate timestamped poses, allowing only a bounded endpoint error."""

    def __init__(self, seconds=3.0, max_time_error=0.1):
        self.seconds = seconds
        self.max_time_error = max_time_error
        self.poses = deque()

    def append(self, stamp, x, y, yaw):
        if (not all(map(math.isfinite, (stamp, x, y, yaw))) or stamp <= 0.0
                or (self.poses and stamp <= self.poses[-1][0])):
            return False
        self.poses.append((stamp, x, y, yaw))
        while len(self.poses) > 2 and stamp - self.poses[0][0] > self.seconds:
            self.poses.popleft()
        while len(self.poses) > 500:
            self.poses.popleft()
        return True

    def at(self, stamp):
        if not self.poses or not math.isfinite(stamp):
            raise ValueError('no odometry for LiDAR scan')
        first, last = self.poses[0], self.poses[-1]
        if stamp < first[0]:
            if first[0] - stamp > self.max_time_error:
                raise ValueError('LiDAR scan precedes odometry history')
            return first[1:]
        if stamp > last[0]:
            if stamp - last[0] > self.max_time_error:
                raise ValueError('LiDAR scan is newer than available odometry')
            return last[1:]
        poses = list(self.poses)
        i = bisect_left([p[0] for p in poses], stamp)
        if i == 0:
            return first[1:]
        a, b = poses[i - 1], poses[i]
        alpha = (stamp - a[0]) / (b[0] - a[0])
        dyaw = math.atan2(math.sin(b[3] - a[3]), math.cos(b[3] - a[3]))
        return (a[1] + alpha * (b[1] - a[1]),
                a[2] + alpha * (b[2] - a[2]), a[3] + alpha * dyaw)


STATIC_HOLD_KEYS = ('static_hold_time', 'static_hold_radius')


def load_static_hold_config(path):
    """(static_hold_time, static_hold_radius) from the 'opponent_predictor' section of the MPPI config file
    (mppi/config/*.yaml, launch arg config:=). They are set only there, so a missing file or value is an error.
    """
    if not path:
        raise ValueError('opponent predictor: no config_file (the launch passes the MPPI config, arg config:=)')
    import yaml
    with open(path) as f:
        section = (yaml.safe_load(f) or {}).get('opponent_predictor') or {}
    missing = [k for k in STATIC_HOLD_KEYS if k not in section]
    unknown = [k for k in section if k not in STATIC_HOLD_KEYS]
    if missing or unknown:
        raise ValueError(f'config_file {path}: opponent_predictor section: missing {missing}, unknown {unknown}')
    return max(0.0, float(section['static_hold_time'])), max(0.0, float(section['static_hold_radius']))


def update_static_hold(predictor, x, y, t):
    """Static-object hold (2026-12-04, see CHANGES_12_4.md). Call with every accepted detection.

    The moving-opponent model stays the default. Once an object has stayed within
    static_hold_radius of one point for static_hold_time, predict_opponent_path holds it
    where it was last seen. It goes back to the moving model as soon as it leaves that radius.
    """
    anchor = getattr(predictor, 'static_anchor', None)
    last_t = getattr(predictor, 'static_last_t', -math.inf)
    if (anchor is None or t < last_t or t - last_t > predictor.track_reset_timeout
            or math.hypot(x - anchor[0], y - anchor[1]) > predictor.static_hold_radius):
        predictor.static_anchor = (x, y)  # new object, slot reused, or it moved: restart the timer here
        predictor.static_since = t
    predictor.static_last_t = t
    predictor.static_xy = (x, y)
    predictor.static_hold = t - predictor.static_since >= predictor.static_hold_time


def predict_opponent_path(predictor, stale=False):
    """Use the existing track model, holding stationary objects in place.

    The predictor supplies track interpolation and pose objects. This shared
    implementation keeps all three opponent slots on the same motion model.
    """
    if getattr(predictor, 'static_hold', False):
        # Static-object hold (update_static_hold): every point where the object was last seen.
        x, y = predictor.static_xy
        base = predictor.interpolate_track(predictor.s_hat)  # only for the yaw
        return [replace(base, x=x, y=y, speed=0.0) for _ in range(predictor.prediction_steps + 1)]
    prediction = []
    pred_s = predictor.s_hat
    pred_v = max(0.0, predictor.v_hat)
    stationary = pred_v <= predictor.stationary_speed_threshold
    hold_stationary = stationary and (not stale or predictor.hold_stationary_when_stale)
    if hold_stationary:
        pred_v = 0.0
    blend = (predictor.out_of_sight_profile_speed_blend if stale
             else predictor.profile_speed_blend)
    if hold_stationary:
        blend = 0.0
    for k in range(predictor.prediction_steps + 1):
        pose = predictor.interpolate_track(pred_s)
        # A stopped box/car must keep its lateral position, too. Previously
        # even zero-speed obstacles drifted sideways onto the racing line.
        lateral_decay = (1.0 if hold_stationary else
                         math.exp(-k * predictor.prediction_dt
                                  / predictor.lateral_offset_decay_time))
        pose = predictor.apply_lateral_offset(pose, predictor.lateral_offset_hat * lateral_decay)
        pose.speed = pred_v
        prediction.append(pose)
        profile_v = predictor.interpolate_track(pred_s).speed
        pred_v = (1.0 - blend) * pred_v + blend * profile_v
        if hold_stationary:
            pred_v = 0.0
        pred_s += pred_v * predictor.prediction_dt
    return prediction
