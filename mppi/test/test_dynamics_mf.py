"""Offline tests of the dynamics models in mppi_node.py (2026-12-04 in RoboRacer_B_est_mf; GPU branch 2026-12-13).

    cd mppi/test && JAX_PLATFORMS=cpu ~/f1tenth_gpu_ws/venv/bin/python3 test_dynamics_mf.py
    git show HEAD:mppi/scripts/mppi_node.py > /tmp/orig.py && ORIG=/tmp/orig.py JAX_PLATFORMS=cpu \
        ~/f1tenth_gpu_ws/venv/bin/python3 test_dynamics_mf.py     # also compare to a previous version, bit for bit

Checks:
  1. 'kinematic' and 'st' give the same rollouts as before the change (bit-identical if ORIG is given).
  2. 'st_mf' physics: straight line, small-steer understeer, a_y saturates near MF_MU * g, braking in a corner
     caps the lateral force when MF_COMBINED is on, low-speed blend to kinematic, no NaN over the input range.
  3. mppi_step compiles and runs with every model (same signature as on the car).
  4. GPU branch: 'st_mf' starts from the measured yaw rate when given one (NODE_YAW_RATE_INIT 'measured'), as 'st'.
"""
import dataclasses
import importlib.util
import math
import os
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'scripts'))
import ros_stubs  # noqa: E402,F401  (stubs rclpy & messages so mppi_node imports without ROS)
import numpy as np  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import mppi_node as M  # noqa: E402

CAR = dict(DYN_MODEL='st', ST_MU=0.45, ST_C_SF=6.0, ST_C_SR=9.0, MAX_SPEED=8.0)   # car config (mppi_params.yaml)


def cfg(**kw):
    return dataclasses.replace(M.MPPIConfig(), **{**CAR, **kw})


def rollout(c, v0, steer, accel=0.0, H=None):
    H = H or c.H
    U = jnp.tile(jnp.array([accel, steer], dtype=jnp.float32), (H, 1))
    x0 = jnp.array([0.0, 0.0, 0.0, v0], dtype=jnp.float32)
    return np.asarray(M.simulate(x0, U, c))


def steady_yaw_rate(c, v, steer):
    """Yaw rate after 2 s of constant speed and steering (from the heading change of the last 0.5 s)."""
    X = rollout(c, v, steer, H=int(2.0 / c.DT))
    k = int(0.5 / c.DT)
    return float(np.diff(np.unwrap(X[:, 2]))[-k:].mean() / c.DT)


class TestUnchanged(unittest.TestCase):
    def test_same_as_original(self):
        orig = os.environ.get('ORIG')
        if not orig:
            self.skipTest('set ORIG=<original mppi_node.py> to compare bit for bit')
        spec = importlib.util.spec_from_file_location('mppi_node_orig', orig)
        O = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(O)
        rng = np.random.default_rng(0)
        for model in ('kinematic', 'st'):
            for _ in range(20):
                v0 = float(rng.uniform(0.0, 5.0))
                U = jnp.asarray(np.column_stack([rng.normal(0, 1.5, 20), rng.uniform(-0.38, 0.38, 20)]),
                                dtype=jnp.float32)
                x0 = jnp.array([1.0, -2.0, 0.3, v0], dtype=jnp.float32)
                a = np.asarray(M.simulate(x0, U, cfg(DYN_MODEL=model)))
                co = dataclasses.replace(O.MPPIConfig(), **{**CAR, 'DYN_MODEL': model})
                b = np.asarray(O.simulate(x0, U, co))
                np.testing.assert_array_equal(a, b, err_msg=model)


class TestMagicFormula(unittest.TestCase):
    def test_straight(self):
        X = rollout(cfg(DYN_MODEL='st_mf'), 3.0, 0.0)
        self.assertLess(np.abs(X[:, 1]).max(), 1e-5)
        self.assertLess(np.abs(X[:, 2]).max(), 1e-6)

    def test_low_speed_is_kinematic(self):
        c = cfg(DYN_MODEL='st_mf')
        r = steady_yaw_rate(c, 0.6, 0.3)
        self.assertAlmostEqual(r, 0.6 * math.tan(0.3) / c.WB, delta=0.02)

    def test_understeer_small_steer(self):
        c = cfg(DYN_MODEL='st_mf')
        v, d = 3.0, 0.05
        r = steady_yaw_rate(c, v, d)
        r_kin = v * math.tan(d) / c.WB
        cf, cr, _ = M.mf_small_slip(c)
        k_us = (1 / cf - 1 / cr) / (c.WB * 9.81)
        self.assertLess(r, r_kin)                                     # understeer
        self.assertAlmostEqual(r, r_kin / (1 + k_us * v * v), delta=0.05 * r_kin)   # linear theory

    def test_saturation_near_mu_g(self):
        for mu in (0.40, 0.47, 0.60):
            c = cfg(DYN_MODEL='st_mf', MF_MU=mu)
            v = 4.0
            ay = max(abs(steady_yaw_rate(c, v, d)) * v for d in (0.15, 0.25, 0.38))
            _, _, ay_peak = M.mf_small_slip(c)
            self.assertLess(ay, 1.02 * ay_peak, f'mu {mu}')
            self.assertGreater(ay, 0.80 * ay_peak, f'mu {mu}')

    def test_combined_slip_caps_lateral_force(self):
        # saturating slip on both axles, hard braking: with MF_COMBINED the lateral forces shrink to
        # sqrt(D^2 - Fx^2); without it they are the pure Magic Formula forces (the default, as the optimizer)
        z = jnp.array([0.0, 0.0, 0.0, 3.0, 2.5, -0.15], dtype=jnp.float32)
        for fast in (True, False):
            c_on = cfg(DYN_MODEL='st_mf', MF_COMBINED=True, MF_FAST=fast)
            c_off = cfg(DYN_MODEL='st_mf', MF_COMBINED=False, MF_FAST=fast)
            ue = M.mf_input(jnp.array([-3.0, 0.3], dtype=jnp.float32), c_on)
            on = [float(f) for f in M.mf_forces(z, ue, c_on)[:4]]
            off = [float(f) for f in M.mf_forces(z, ue, c_off)[:4]]
            self.assertLess(abs(on[0]), abs(off[0]))
            self.assertLess(abs(on[1]), abs(off[1]))
            self.assertEqual(on[2:], off[2:])
        self.assertFalse(M.MPPIConfig().MF_COMBINED)

    def test_fast_matches_exact(self):
        # MF_FAST (default) vs the exact optimizer formulas: same 2 s rollouts within a few cm
        rng = np.random.default_rng(3)
        U = jnp.asarray(np.stack([np.column_stack([rng.normal(0, 1.0, 20), np.clip(rng.normal(0.1, 0.2, 20), -0.38, 0.38)])
                                  for _ in range(512)]), dtype=jnp.float32)
        for v0 in (1.5, 3.0, 4.5):
            x0 = jnp.array([0.0, 0.0, 0.3, v0], dtype=jnp.float32)
            out = {}
            for fast in (True, False):
                c = cfg(DYN_MODEL='st_mf', MF_FAST=fast)
                out[fast] = np.asarray(jax.jit(jax.vmap(lambda U_: M.simulate(x0, U_, c)))(U))
            e = np.hypot(out[True][:, :, 0] - out[False][:, :, 0], out[True][:, :, 1] - out[False][:, :, 1])
            self.assertLess(np.percentile(e, 95), 0.03, f'v0 {v0}: p95 {np.percentile(e, 95):.3f} m')

    def test_shape_polynomial(self):
        coef, err = M.mf_shape_poly(2.5, 1.0)
        self.assertLess(err, 0.005)
        x = jnp.linspace(-3.0, 3.0, 601)
        exact = np.sin(2.5 * np.arctan(np.arctan(np.asarray(x))))
        self.assertLess(np.abs(np.asarray(M._mf_shape(x, 2.5, 1.0, True)) - exact).max(), 0.005)
        # a shape the polynomial cannot fit falls back to the exact formula
        self.assertGreater(M.mf_shape_poly(2.5, 0.95)[1], 0.01)
        np.testing.assert_allclose(np.asarray(M._mf_shape(x, 2.5, 0.95, True)),
                                   np.asarray(M._mf_shape(x, 2.5, 0.95, False)), rtol=0, atol=1e-6)

    def test_no_nan(self):
        c = cfg(DYN_MODEL='st_mf')
        rng = np.random.default_rng(1)
        sim = jax.jit(jax.vmap(M.simulate, in_axes=(None, 0, None)), static_argnums=2)
        U = jnp.asarray(np.stack([np.column_stack([rng.uniform(-3, 3.2, 20), rng.uniform(-0.38, 0.38, 20)])
                                  for _ in range(256)]), dtype=jnp.float32)
        for v0 in (0.0, 0.5, 1.0, 2.5, 5.0, 8.0):
            X = np.asarray(sim(jnp.array([0.0, 0.0, 0.0, v0], dtype=jnp.float32), U, c))
            self.assertTrue(np.isfinite(X).all(), f'v0 {v0}')

    def test_bad_model_name(self):
        with self.assertRaises(ValueError):
            rollout(cfg(DYN_MODEL='mf'), 2.0, 0.1)


class TestMppiStep(unittest.TestCase):
    def test_step_all_models(self):
        env = M.WallEnv.__new__(M.WallEnv)
        env.wall_sdf = jnp.ones((200, 200), dtype=jnp.float32) * 5.0
        env.wall_origin = jnp.asarray([-5.0, -5.0], dtype=jnp.float32)
        env.wall_resolution = 0.05
        for model in M.DYN_MODELS:
            c = cfg(DYN_MODEL=model)
            far = jnp.full((c.H, 2), 1000.0, dtype=jnp.float32)
            x0 = jnp.array([0.0, 0.0, 0.0, 2.0], dtype=jnp.float32)
            ref = jnp.column_stack([jnp.linspace(0, 4, c.H + 1), jnp.zeros(c.H + 1), jnp.zeros(c.H + 1),
                                    jnp.full(c.H + 1, 2.0)]).astype(jnp.float32)
            out = M.mppi_step(jax.random.PRNGKey(0), jnp.zeros((c.H, c.NU)), x0, ref, c, far, far, far, env,
                              jnp.asarray(0.5, dtype=jnp.float32), jnp.zeros(c.H, dtype=jnp.float32))
            leaves = [np.asarray(l) for l in jax.tree_util.tree_leaves(out)]
            self.assertTrue(all(np.isfinite(l).all() for l in leaves if l.dtype.kind == 'f'), model)


class TestMeasuredYawRate(unittest.TestCase):
    def test_st_mf_starts_from_measured_yaw_rate(self):
        c = cfg(DYN_MODEL='st_mf')
        x0 = jnp.array([0.0, 0.0, 0.0, 3.0], dtype=jnp.float32)
        u0 = jnp.zeros(2, dtype=jnp.float32)                  # straight command, car still rotating
        r0 = jnp.asarray(0.8, dtype=jnp.float32)
        self.assertAlmostEqual(float(M.st_mf_initial_state(x0, u0, c, r0)[4]), 0.8, places=6)
        self.assertAlmostEqual(float(M.st_mf_initial_state(x0, u0, c)[4]), 0.0, places=6)   # steady state
        U = jnp.zeros((c.H, 2), dtype=jnp.float32)
        for model in ('st', 'st_mf'):   # both keep turning for a moment (12-13: st +0.031, st_mf +0.021 rad)
            cm = cfg(DYN_MODEL=model)
            yaw_meas = float(np.asarray(M.simulate(x0, U, cm, r0))[3, 2])
            yaw_ss = float(np.asarray(M.simulate(x0, U, cm))[3, 2])
            self.assertGreater(yaw_meas, yaw_ss + 0.01, model)

    def test_low_speed_ignores_measured(self):
        c = cfg(DYN_MODEL='st_mf')   # below ST_V_MIN the start is kinematic, as in 'st'
        x0 = jnp.array([0.0, 0.0, 0.0, 0.5], dtype=jnp.float32)
        z = M.st_mf_initial_state(x0, jnp.zeros(2, dtype=jnp.float32), c, jnp.asarray(0.8, dtype=jnp.float32))
        self.assertAlmostEqual(float(z[4]), 0.0, places=6)


if __name__ == '__main__':
    unittest.main(verbosity=2)
