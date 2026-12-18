"""The model ladder: longitudinal acceleration of the car from the speed command.

Every model is a function  rhs(p, v, z, u, w, steer) -> (a, dz/dt)  on arrays of any shape:
    v      speed [m/s]                 u      speed command, already delayed by p['td'] [m/s]
    z      internal state (or None)    w      yaw rate [rad/s]      steer  steering command [rad]
The same function is used by the window fit (fit_ladder.py), the EKF (ekf.py) and under the residual network.
To add a model: write its rhs, add a Spec to LADDER. Nothing else changes.
"""
from dataclasses import dataclass, field

import numpy as np

BIG = 1e3


def _pair(a, b):
    """(library, a, b): numpy for arrays, torch when either is a tensor (the residual network trains through this)."""
    if type(a).__module__.startswith('torch') or type(b).__module__.startswith('torch'):
        import torch
        ref = a if torch.is_tensor(a) else b
        return torch, torch.as_tensor(a, dtype=ref.dtype), torch.as_tensor(b, dtype=ref.dtype)
    return np, a, b


def lower(a, b):
    xp, a, b = _pair(a, b)
    return xp.minimum(a, b)


def upper(a, b):
    xp, a, b = _pair(a, b)
    return xp.maximum(a, b)


def clip(x, lo, hi):
    return lower(upper(x, lo), hi)


def speed_loop(p, v, u, w=0.0):
    """The M1..M5 family. Missing parameters switch their term off."""
    e = u - v
    up_gain = (e > 0) * 1.0
    k = p['ku'] * up_gain + p.get('kd', p['ku']) * (1.0 - up_gain)
    up = p.get('am', BIG)
    if 'vs' in p:                                             # M3: constant power above v_switch
        up = up * lower(p['vs'] / upper(v, 0.1), 1.0)
    lo = p.get('ab', BIG)
    if 'mu' in p:                                             # friction circle: what cornering leaves over
        left = upper(1.0 - (v * w / p['mu']) ** 2, 0.01) ** 0.5
        up, lo = lower(p['mu'] * left, up), lower(p['mu'] * left, lo)
    a = clip(k * e, -lo, up)
    return a - p.get('c0', 0.0) - p.get('c1', 0.0) * v - p.get('cw', 0.0) * abs(v * w)


def rhs_hold(p, v, z, u, w, steer):                           # M0
    return 0.0 * v, None


def rhs_loop(p, v, z, u, w, steer):                           # M1 .. M5
    return speed_loop(p, v, u, w), None


def rhs_lag(p, v, z, u, w, steer):                            # M6: z = acceleration, it needs time to build up
    return z, (speed_loop(p, v, u, w) - z) / p['ta']


def rhs_const_accel(p, v, z, u, w, steer):                    # CA: filter 1A's idea, no command
    return z, 0.0 * z


def rhs_ramp(p, v, z, u, w, steer):
    """R1: z = the VESC's internal speed setpoint. It moves toward the command no faster than the ramp
    (VESC Tool: 14000 ERPM/s / 4288 = 3.26 m/s^2), and the speed PID follows the setpoint."""
    dz = clip((u - z) / 0.01, -p['ramp'], p['ramp'])
    return p['ku'] * (z - v) - p.get('c0', 0.0) - p.get('cw', 0.0) * abs(v * w), dz


@dataclass
class Spec:
    rhs: callable
    p0: dict                                                  # start values of the fitted parameters
    fixed: dict = field(default_factory=dict)
    z0: str = None                                            # None | 'accel' (starts at 0) | 'speed' (starts at v)
    note: str = ''


BOUNDS = dict(ku=(0.2, 60), kd=(0.2, 60), td=(0, 0.25), am=(0.5, 20), ab=(0.5, 20), vs=(0.5, 20), mu=(2, 30),
              c0=(-3, 3), c1=(-2, 2), cw=(-1, 1), ta=(0.011, 0.5), ramp=(0.5, 30))

_m2 = dict(ku=8, td=0.05, am=4, ab=4)
_m4 = dict(ku=8, kd=8, td=0.05, am=4, ab=4, c0=0.01, c1=0.01)
LADDER = {
    'M0': Spec(rhs_hold, {}, note='v stays constant (filter 1B)'),
    'CA': Spec(rhs_const_accel, {}, z0='accel',
               note="constant acceleration, estimated by the filter (filter 1A's idea). Only meaningful in ekf_score.py"),
    'M1': Spec(rhs_loop, dict(ku=5), note='first-order lag'),
    'M1d': Spec(rhs_loop, dict(ku=8, td=0.05), note='M1 + delay'),
    'M2': Spec(rhs_loop, _m2, note='M1 + delay + acceleration and braking limits'),
    'M3': Spec(rhs_loop, dict(_m2, vs=5), note='M2 + constant power above vs'),
    'M4': Spec(rhs_loop, _m4, note='M2 + separate gains up / down + drag'),
    'M5': Spec(rhs_loop, dict(_m4, mu=6), note='M4 + friction circle (grip shared with cornering)'),
    'M5c': Spec(rhs_loop, dict(_m4, cw=0.1), note='M4 + cornering drag, proportional to |v w|'),
    'M6': Spec(rhs_lag, dict(ku=8, td=0.03, ta=0.05), z0='accel', note='M1d + acceleration lag (second order)'),
    'M6c': Spec(rhs_lag, dict(ku=8, td=0.03, ta=0.05, am=5, ab=5, c0=0.01, cw=0.1), z0='accel',
                note='M6 + limits + cornering drag'),
    'M7': Spec(rhs_lag, dict(ku=6, td=0.01, ta=0.06, c0=0.01, c1=0.01, cw=0.1), z0='accel',
               note='M6 + steady-state speed offset (c0 + c1 v) + cornering drag, no limits'),
    'R1': Spec(rhs_ramp, dict(ku=8, td=0.02, ramp=3.3), z0='speed', note='VESC setpoint ramp, then first-order'),
    'R1c': Spec(rhs_ramp, dict(ku=8, td=0.02, ramp=3.3, c0=0.01, cw=0.1), z0='speed', note='R1 + cornering drag'),
}
