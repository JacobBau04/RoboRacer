"""Estimator 1C (model_1c.py, ekf1c_core.py): no ROS, no recorded data needed.

The golden case is a synthetic drive whose expected result was computed by the code that scored 1C on race-day data
(system_id/estimator_1c_2026-12-17, jf.py): if this fails, the car no longer runs the estimator that was evaluated.
"""
import json
import math
import os
from dataclasses import fields

import numpy as np
import pytest

from state_estimation import model_1c as M
from state_estimation.ekf1c_core import Filter1C, Noise1C, Stream

HERE = os.path.dirname(os.path.abspath(__file__))
RESIDUAL = os.path.join(HERE, '..', 'config', 'ekf1c_residual.json')


@pytest.fixture(scope='module')
def net():
    return M.Residual.from_json(RESIDUAL)


def drive(f, t_end, speed=3.0, steer=0.1, r=None, t0=0.0, dt=0.02, cmd=True):
    """Feed f with steady commands, wheel speed and gyro from t0 to t_end (gyro: the kinematic yaw rate if r is None)."""
    r = speed * math.tan(steer) / M.Params1C().L * 0.75 if r is None else r
    for k in range(int(round((t_end - t0) / dt))):
        t = t0 + k * dt
        if cmd and k % 4 == 0:
            f.add_command(t, speed, steer)
        f.measure(t + 0.001, 'wheel', speed)
        f.measure(t + 0.011, 'gyro', r)


# ---------------------------------------------------------------------------------------------- the golden case
def test_golden_case_matches_the_evaluated_filter(net):
    g = json.load(open(os.path.join(HERE, 'golden_1c.json')))
    f = Filter1C(M.Params1C(**g['params']), Noise1C(**g['noise']), net, sub=2, h_max=math.inf, cmd_timeout=1.0)
    ev = sorted([(t, 0, y) for t, y in g['wheel']] + [(t, 1, y) for t, y in g['gyro']])
    cmd, vb = g['cmd'], g['vbat']
    ic = ib = 0

    def feed(t):
        nonlocal ic, ib
        while ic < len(cmd) and cmd[ic][0] <= t:
            f.add_command(*cmd[ic])
            ic += 1
        while ib < len(vb) and vb[ib][0] <= t:
            f.add_battery(*vb[ib])
            ib += 1

    feed(ev[0][0])
    f.init(ev[0][0], ev[0][2], g['r0'], keep_pose=False)
    for t, k, y in ev[1:]:
        feed(t)
        f.measure(t, 'wheel' if k == 0 else 'gyro', y)
    np.testing.assert_allclose(f.X, g['expected_final'], rtol=0, atol=1e-9)


# ---------------------------------------------------------------------------------------------- the model
def test_installed_parameters_are_the_fitted_ones():
    import yaml
    c = yaml.safe_load(open(os.path.join(HERE, '..', 'config', 'ekf1c.yaml')))['ekf1c']['ros__parameters']
    p = M.Params1C()
    for f in fields(M.Params1C):
        assert c[f.name] == pytest.approx(getattr(p, f.name)), f.name
    n = Noise1C()
    for f in fields(Noise1C):
        if f.name != 'p0':
            assert c[f.name] == pytest.approx(getattr(n, f.name)), f.name


def test_kinematic_below_v_min():
    p = M.Params1C()
    X = np.zeros(M.N)
    X[M.IV] = 0.5
    F = M.deriv(X[None], dict(u=0.5, d=0.2), p)[0]
    assert F[M.IR] == pytest.approx(0.5 * math.tan(0.2) / p.L / p.kin_tau)


def test_tyre_model_understeers_at_speed():
    """Steady turn at 4 m/s: the tyre model turns less than the kinematic bicycle (the car runs wide)."""
    p = M.Params1C()
    X = np.zeros(M.N)
    X[M.IV] = 4.0
    for _ in range(2000):                                      # 2 s at 1 ms: settles
        X = X + 0.001 * M.deriv(X[None], dict(u=4.0, d=0.1), p)[0]
    r_kin = 4.0 * math.tan(0.1) / p.L
    assert 0.5 * r_kin < X[M.IR] < 0.95 * r_kin


def test_speed_loop_is_capped_at_the_measured_limits():
    p = M.Params1C()
    X = np.zeros(M.N)
    X[M.IV] = 5.0
    F = M.deriv(X[None], dict(u=0.0, d=0.0), p)[0]             # joystick takeover: stop from 5 m/s
    assert F[M.IZ] == pytest.approx(-p.a_brake / p.ta)
    X[M.IV] = 0.0
    F = M.deriv(X[None], dict(u=3.0, d=0.0), p)[0]             # launch from rest
    assert F[M.IZ] == pytest.approx(p.a_max / p.ta)


def test_no_command_fallback_holds_speed_and_yaw_rate():
    p = M.Params1C()
    X = np.zeros(M.N)
    X[M.IV], X[M.IZ], X[M.IR] = 3.0, 1.0, 0.8
    F = M.deriv(X[None], None, p, commands=False)[0]
    assert F[M.IZ] == pytest.approx(-1.0 / p.ta)
    assert F[M.IR] == 0.0
    assert F[M.IPSI] == pytest.approx(0.8)


def test_residual_network_is_bounded_and_off_when_slow(net):
    rng = np.random.default_rng(0)
    F = rng.normal(size=(200, len(M.FEATURES))) * net.std * 5 + net.mean
    rv, rr = net(F)
    assert np.all(np.abs(rv) <= net.max_v) and np.all(np.abs(rr) <= net.max_r)
    p = M.Params1C()
    X = np.zeros(M.N)
    X[M.IV] = 0.2                                              # below the 0.25 m/s fade-in: physics only
    inp = dict(u=1.0, d=0.1, d1=0.1, d2=0.1, u2=1.0, vb=12.3)
    np.testing.assert_array_equal(M.deriv(X[None], inp, p, net), M.deriv(X[None], inp, p, None))
    X[M.IV] = 3.0
    assert not np.array_equal(M.deriv(X[None], inp, p, net), M.deriv(X[None], inp, p, None))


# ---------------------------------------------------------------------------------------------- the filter
def test_stream_zero_order_hold():
    s = Stream(keep=1.0)
    for t in (0.0, 0.1, 0.2):
        s.add(t, t * 10)
    assert s.at(0.15) == 1.0 and s.at(0.2) == 2.0 and s.at(5.0) == 2.0
    assert s.at(-1.0) == 0.0                                   # before the first: the oldest (as the study's hold)
    assert s.time_at(-1.0) is None
    assert not s.add(0.05, 9)                                  # out of order: rejected


def test_tracks_a_steady_turn(net):
    f = Filter1C(net=net)
    drive(f, 3.0, speed=3.0, steer=0.1, r=0.7)
    assert f.ready and np.isfinite(f.X).all() and np.isfinite(f.P).all()
    assert f.X[M.IV] == pytest.approx(3.0, abs=0.01)
    assert f.X[M.IR] == pytest.approx(0.7, abs=0.05)
    assert f.c.no_command == 0 and f.c.dropped_old == 0
    x, y, psi = f.pose()
    assert -math.pi <= psi < math.pi and math.hypot(x, y) > 1.0


def test_without_commands_it_runs_like_1a():
    f = Filter1C()
    drive(f, 1.0, cmd=False, r=0.4)
    assert f.c.no_command == f.c.predicts > 0
    assert f.X[M.IR] == pytest.approx(0.4, abs=0.02)


def test_commands_time_out_and_old_history_is_dropped():
    f = Filter1C(cmd_timeout=1.0)
    f.add_command(0.0, 3.0, 0.2)
    assert f.commands_ok(0.5) and not f.commands_ok(1.5)
    f.add_command(5.0, 1.0, -0.1)                              # after a pause: nothing from before it is used
    assert f.inputs(5.0)['d'] == pytest.approx(-0.1 + f.p.d0)


def test_late_messages_are_applied_and_old_ones_dropped():
    f = Filter1C(late_tolerance=0.03)
    drive(f, 0.5)
    t = f.t
    assert f.measure(t - 0.01, 'gyro', 0.5)['status'] == 'late'
    assert f.t == t
    assert f.measure(t - 0.2, 'gyro', 0.5) is None
    assert f.c.late == 1 and f.c.dropped_old == 1


def test_reset_after_a_long_gap_keeps_the_pose():
    f = Filter1C(reset_gap=1.0)
    drive(f, 2.0, speed=3.0, steer=0.1)
    pose = f.pose()
    r = f.measure(f.t + 2.0, 'wheel', 1.0)
    assert r['status'] == 'reset' and f.c.resets == 1
    assert f.pose() == pytest.approx(pose)
    assert f.X[M.IV] == 1.0


def test_dropout_prediction_keeps_turning(net):
    """Wheel speed and gyro stop, commands keep coming: the model keeps the heading moving (1A's would too, at a
    constant rate; here the rate follows the steering command)."""
    f = Filter1C(net=net)
    drive(f, 2.0, speed=3.0, steer=0.1, r=0.7)
    psi0 = f.X[M.IPSI]
    for k in range(25):                                        # 0.5 s of commands only
        f.add_command(2.0 + 0.02 * k, 3.0, 0.1)
        f.predict_to(2.0 + 0.02 * (k + 1))
    assert np.isfinite(f.X).all()
    assert f.X[M.IPSI] - psi0 == pytest.approx(0.35, abs=0.15)
