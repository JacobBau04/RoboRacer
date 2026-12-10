"""Shared test-opponent motion (opponent driver and oracle use the same functions).
OPP_MODE env: 'weave' = AMP*sin(2 pi (t-T0)/PERIOD); 'random' = sum of 3 sines with random periods
(2-7 s) and phases from OPP_SEED, scaled to +-AMP, and a smooth random speed SPEED*(1 + 0.25*sum of 2 sines)."""
import os, numpy as np
MODE = os.environ.get('OPP_MODE', 'weave' if float(os.environ.get('WEAVE_AMP', 0)) > 0 else 'line')
AMP = float(os.environ.get('WEAVE_AMP', 0.35))
PERIOD = float(os.environ.get('WEAVE_PERIOD', 4))
T0 = float(os.environ.get('WEAVE_T0', 0))
SEED = int(os.environ.get('OPP_SEED', 0))
_r = np.random.default_rng(SEED)
_lp = _r.uniform(2.0, 7.0, 3); _lph = _r.uniform(0, 2 * np.pi, 3); _la = _r.uniform(0.5, 1.0, 3)
_la = _la / _la.sum()                      # sum of |weights| = 1 -> |offset| <= AMP
_vp = _r.uniform(3.0, 8.0, 2); _vph = _r.uniform(0, 2 * np.pi, 2)

def offset(t):
    t = np.asarray(t, dtype=float) - T0
    if MODE == 'weave':
        return AMP * np.sin(2 * np.pi * t / PERIOD)
    if MODE == 'random':
        return AMP * sum(a * np.sin(2 * np.pi * t / p + ph) for a, p, ph in zip(_la, _lp, _lph))
    return 0.0 * t

def speed(t, base):
    if MODE != 'random':
        return base + 0.0 * np.asarray(t, dtype=float)
    t = np.asarray(t, dtype=float) - T0
    return base * (1.0 + 0.125 * sum(np.sin(2 * np.pi * t / p + ph) for p, ph in zip(_vp, _vph)))
