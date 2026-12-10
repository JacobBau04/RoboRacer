"""Test opponent motion for the 'sudden event' scenarios (OPP_MODE env), seeded by OPP_SEED:
  brake : drives the raceline at SPEED, every 7-13 s brakes to 10% of SPEED, holds 1.5-2.5 s, resumes
  cutin : jumps between lanes (-0.4 / 0 / +0.4 m from the raceline) every 3-6 s, each move takes 0.5 s
  chaos : both of the above
The planner's prediction (oracle_pred_x.py) does NOT know these events in advance: it extrapolates
the opponent's current speed and lateral offset (constant velocity), like a real predictor."""
import os, numpy as np
MODE = os.environ.get('OPP_MODE', 'brake')
T0 = float(os.environ.get('WEAVE_T0', 0))
SEED = int(os.environ.get('OPP_SEED', 0))
_r = np.random.default_rng(SEED)
# braking windows: (start, hold) pairs over the first 400 s
_bs, t = [], _r.uniform(4.0, 8.0)
while t < 400:
    h = _r.uniform(1.5, 2.5); _bs.append((t, h)); t += h + _r.uniform(7.0, 13.0)
_bs = np.array(_bs)
# lane jumps: switch times and target lanes
_ls, _lv, t, lane = [0.0], [0.0], _r.uniform(3.0, 6.0), 0.0
while t < 400:
    lane = _r.choice([v for v in (-0.4, 0.0, 0.4) if v != lane]); _ls.append(t); _lv.append(lane); t += _r.uniform(3.0, 6.0)
_ls, _lv = np.array(_ls), np.array(_lv)
RAMP_B, RAMP_L = 0.3, 0.5

def _smooth(x):
    x = np.clip(x, 0.0, 1.0); return x * x * (3 - 2 * x)

def offset(t):
    t = np.asarray(t, dtype=float) - T0
    if MODE not in ('cutin', 'chaos'):
        return 0.0 * t
    i = np.clip(np.searchsorted(_ls, t, side='right') - 1, 0, len(_ls) - 1)
    prev = np.where(i > 0, _lv[np.maximum(i - 1, 0)], 0.0)
    return prev + (_lv[i] - prev) * _smooth((t - _ls[i]) / RAMP_L)

def speed(t, base):
    t = np.asarray(t, dtype=float) - T0
    if MODE not in ('brake', 'chaos'):
        return base + 0.0 * t
    f = np.ones_like(t)
    for s, h in _bs:
        down = _smooth((t - s) / RAMP_B); up = _smooth((t - s - h) / RAMP_B)
        f = np.minimum(f, 1.0 - 0.9 * (down - up))
    return base * f
