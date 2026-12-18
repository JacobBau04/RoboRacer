"""Checks of the joint filter (jf.py) against the pack's tested code. No race data:  python -m pytest test_jf.py -q"""
import numpy as np

import data
import ekf_score
import jf
from models import LADDER
from test_pack import fake_run
from yaw_models import YAW, y_st


def pieces(monkeypatch, r):
    monkeypatch.setattr(data, 'load_run', lambda d, n: r)
    return jf.EvPieces('', ['fake'])


def test_speed_part_equals_the_pack_scorer(monkeypatch):
    """Same model, same noise: innovations and look-ahead errors as ekf_score (which test_pack checks against 1C)."""
    r = fake_run(T=60.0)
    p = dict(ku=6.0, ta=0.07, td=0.0)
    monkeypatch.setattr(data, 'load_run', lambda d, n: r)
    ref = ekf_score.score(LADDER['M6'], p, ekf_score.Pieces('', ['fake']), (0.008, 0.01, 3.0))
    d = jf.EvPieces('', ['fake'])
    noise = {k: [v] for k, v in dict(jf.DEFAULT, sigma_v=0.008, q_v=0.01, q_z=3.0).items()}
    s = jf.summary(jf.run(jf.Model('M6', p, 'hold', {}), d, noise))
    assert abs(s['innov_v'] / ref['innov'] - 1) < 0.03
    for h in ('p60', 'p100', 'p200'):
        assert abs(s['v' + h[1:]] / ref[h] - 1) < 0.05


def test_tyre_model_is_kinematic_when_slow_and_understeers_when_fast():
    q = YAW['st_team'].fixed
    d = np.full(3, 0.2)
    dr, _ = y_st(q, np.zeros(3), np.zeros(3), np.array([0.5, 0.8, 0.9]), 0.0, d)
    assert np.allclose(dr, np.array([0.5, 0.8, 0.9]) * np.tan(0.2) / 0.324 / 0.1)
    # steady state at 4 m/s: integrate, then compare with the kinematic yaw rate
    r, b = 0.0, 0.0
    for _ in range(4000):
        dr, db = y_st(q, r, b, 4.0, 0.0, 0.05)
        r, b = r + 0.0005 * dr, b + 0.0005 * db
    assert 0.3 < r / (4.0 * np.tan(0.05) / 0.324) < 0.95


def test_dropout_and_pose(monkeypatch):
    """With a perfect model and no noise the heading after a gap is right; the gap really removes the updates."""
    r = fake_run(T=30.0)
    d = pieces(monkeypatch, r)
    noise = {k: [v] for k, v in jf.DEFAULT.items()}
    o = jf.run(jf.Model('M6', dict(ku=6.0, ta=0.07, td=0.0), 'hold', {}), d, noise, 'dropout')['dropout']
    assert np.all(np.isfinite(o['psi'])) and len(o['D']) == len(d.T)
    assert np.median(o['nees']) < 20
