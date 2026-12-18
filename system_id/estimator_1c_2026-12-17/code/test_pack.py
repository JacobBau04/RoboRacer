"""Checks of the starter code. Needs no race data:  python -m pytest test_pack.py -q
(The reference/ folder holds unchanged copies of the repo's filter files.)"""
import importlib
import os
import sys
import types

import numpy as np
import pytest

import data
import ekf
import ekf_score
import fit_ladder as fl
from models import LADDER, Spec, speed_loop

REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'reference')


def fake_run(T=40.0, seed=0, p=None):
    """A car that follows speed_loop + acceleration lag exactly, seen through noisy sensors at the car's rates."""
    p = p or dict(ku=6.0, ta=0.07, td=0.0)
    rng = np.random.default_rng(seed)
    tc = np.arange(0, T, 0.08)
    jumps = np.repeat(rng.uniform(-0.6, 0.6, len(tc) // 8 + 1), 8)[:len(tc)]     # a smooth command alone cannot tell
    cmd = np.column_stack([tc, 3 + 1.2 * np.sin(0.9 * tc) + jumps, 0.2 * np.sin(0.7 * tc)])   # gain from delay
    t = np.arange(0, T, 0.001)
    u = data.hold(cmd, t, 1)
    v, a, V = 3.0, 0.0, np.empty(len(t))
    for i in range(len(t)):
        V[i] = v
        a += 0.001 * (speed_loop(p, v, u[i]) - a) / p['ta']
        v += 0.001 * a
    tw = np.arange(0.005, T - 0.01, 0.02)
    w = 1.5 * np.sin(0.7 * tw)
    ok_t = np.arange(tw[0], tw[-1], data.DT)
    return dict(name='fake', drive=cmd, wheel=np.column_stack([tw, np.interp(tw, t, V) + rng.normal(0, 0.005, len(tw))]),
                gyro=np.column_stack([tw + 0.003, w + rng.normal(0, 0.03, len(tw))]), vesc=np.zeros((len(tw), 7)),
                ok_t=ok_t, ok_m=np.ones(len(ok_t), bool))


def test_delay_lookup():
    U = np.arange(100.0)[None, :]
    assert fl.delayed(U, 50, 0.0) == 50
    assert np.isclose(fl.delayed(U, 50, 0.034), 46.6)


def test_fit_recovers_known_parameters(monkeypatch):
    monkeypatch.setattr(data, 'load_run', lambda d, r: fake_run(seed=r))
    w = data.windows('', [0, 1, 2], every=0.1, min_v=0.0)
    p = fl.fit(LADDER['M6'], w)
    assert abs(p['ku'] - 6.0) < 0.3 and abs(p['ta'] + p['td'] - 0.07) < 0.015
    assert fl.errors(LADDER['M6'], p, w)[:, -1].mean() < 0.5 * fl.errors(LADDER['M1'], {'ku': 6.0}, w)[:, -1].mean()


def test_same_filter_as_the_repos_1C():
    """Filter1C with the sim's speed controller as its model = the repo's ShadowFilterAccel."""
    pkg = types.ModuleType('refpkg')
    pkg.__path__ = [REF]
    sys.modules['refpkg'] = pkg
    sa, par = importlib.import_module('refpkg.shadow_accel'), importlib.import_module('refpkg.params')
    g = sa.GymSpeedParams()

    def rhs(p, v, z, u, w, steer):
        return np.vectorize(lambda x: sa.gym_accel(float(x), u, g)[0])(v), None
    mine = ekf.Filter1C(Spec(rhs, {}), {}, q_v=0.5, q_w=0.3, L=0.3302)
    ref = sa.ShadowFilterAccel(par.ModelParams(), par.ShadowNoise())
    r = fake_run(T=6.0)
    for t, u, d in r['drive']:
        ref.add_command(t, u)
        ref.add_steering(t, d)
        mine.command(t, u, d)
    ev = sorted([(t, 3, y) for t, y in r['wheel']] + [(t, 4, y) for t, y in r['gyro']])
    for t, i, y in ev:
        R = 0.025 ** 2 if i == 3 else 0.03 ** 2
        ref.measure(t, 'speed' if i == 3 else 'gyro', y, R)
        if mine.mu is None:                                   # same start covariance as the repo's filter
            mine.reset(t, v=y)
            mine.measure(t, 3, y, R)
            ref.mu, ref.Sigma = mine.mu.copy(), mine.S.copy()
            continue
        mine.measure(t, i, y, R)
    assert np.allclose(mine.mu[:5], ref.mu, atol=1e-5)
    assert np.allclose(mine.S, ref.Sigma, rtol=2e-3, atol=1e-8)


@pytest.mark.parametrize('model,p', [('M1', dict(ku=6.0)), ('M6', dict(ku=6.0, ta=0.07, td=0.0))])
def test_fast_scorer_agrees_with_the_full_filter(monkeypatch, model, p):
    r = fake_run(T=60.0)
    monkeypatch.setattr(data, 'load_run', lambda d, n: r)
    d = ekf_score.Pieces('', ['fake'])
    s = ekf_score.score(LADDER[model], p, d, (0.008, 0.01, 3.0))
    o = ekf.replay(r, ekf.Filter1C(LADDER[model], p, 0.01, q_z=3.0, sigma_v=0.008))
    full = np.sqrt(np.mean(o['innov'][:, 1] ** 2))
    assert abs(s['innov'] / full - 1) < 0.05
    assert abs(s['p100'] / np.sqrt(np.mean(o['ahead'][:, 2] ** 2)) - 1) < 0.08


def test_residual_numpy_matches_zero_start_and_filter_hook():
    from residual_nn import MAX_RES, Residual
    rng = np.random.default_rng(0)
    L = [(rng.normal(size=(8, 6)), rng.normal(size=8)), (np.zeros((1, 8)), np.zeros(1))]
    res = Residual('M1', dict(ku=6.0), np.zeros(6), np.ones(6), L)
    assert np.all(res(np.ones(5), 2.0, 0.1, 0.0, np.ones(5)) == 0)           # zero last layer = the base model
    L[-1] = (rng.normal(size=(1, 8)), np.array([50.0]))
    assert np.allclose(res(np.ones((2, 5)), 2.0, 0.1, 0.0, 1.0), MAX_RES)    # bounded
    f = ekf.Filter1C(LADDER['M1'], dict(ku=6.0), 0.01, residual=res)
    f.reset(0.0, v=2.0)
    f.command(0.0, 2.0, 0.0)
    f.predict_to(0.01)
    assert np.isclose(f.mu[3], 2.0 + 0.01 * MAX_RES)


def test_lidar_matcher_on_a_drawn_map(tmp_path):
    from PIL import Image

    import lidar_speed as L
    img = np.full((200, 400), 254, np.uint8)
    img[:4], img[-4:], img[:, :4], img[:, -4:], img[60:90, 150:200] = 0, 0, 0, 0, 0
    Image.fromarray(img).save(tmp_path / 'm.png')
    (tmp_path / 'm.yaml').write_text('image: m.png\nresolution: 0.05\norigin: [-5.0, -4.0, 0.0]\nnegate: 0\n'
                                     'occupied_thresh: 0.65\nfree_thresh: 0.25\n')
    f = L.Field(str(tmp_path / 'm.yaml'))
    ang, r = np.linspace(-2.35, 2.35, 400), np.full(400, 0.05)
    for _ in range(300):
        r += f(1.0 + r * np.cos(0.3 + ang), 0.5 + r * np.sin(0.3 + ang))[0] * 0.9
    pose, rms, _ = L.match(f, r * np.cos(ang), r * np.sin(ang), (1.1, 0.42, 0.34))
    assert np.allclose(pose, (1.0, 0.5, 0.3), atol=0.03) and rms < 0.05
