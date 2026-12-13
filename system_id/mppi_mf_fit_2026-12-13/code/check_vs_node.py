#!/usr/bin/env python3
"""Check tyre_fit_mf.py's numpy model against the node's JAX st_mf code (RoboRacer_B_est_mf mppi_node.py).
    python3 check_vs_node.py      (system python3: jax + numba with numpy 1.26; CPU)
Compares: the derivatives (fast and exact slip angles), the steady start state, and 2-s rollouts' heading."""
import dataclasses, os, sys
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
MF = os.path.expanduser(os.environ.get('MF_NODE_DIR', '~/f1tenth_ws/src/RoboRacer_B_est_mf/mppi'))   # the _mf copy's mppi/
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), MF + '/test', MF + '/scripts']
import ros_stubs  # noqa
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import mppi_node as M
import tyre_fit_mf as T

rng = np.random.default_rng(1)
worst = {}
for fast in (True, False):
    for trial in range(40):
        mu, bf, br, I = rng.uniform(0.35, 0.9), rng.uniform(2, 12), rng.uniform(4, 40), rng.uniform(0.03, 0.2)
        cfg = dataclasses.replace(M.MPPIConfig(), DYN_MODEL='st_mf', MF_MU=mu, MF_B_F=bf, MF_B_R=br, ST_I=I,
                                  MF_FAST=False, MAX_SPEED=8.0)   # MF_FAST False in the node = exact shape; slip below
        car = dataclasses.replace(T.Car(), MF_MU=mu, MF_B_F=bf, MF_B_R=br, I=I)
        # derivatives at random states: the node's fast slip angles need MF_FAST True (it also switches the shape to
        # the polynomial): compare the exact-slip path (MF_FAST False) exactly, the fast path against MF_FAST True
        cfg_d = dataclasses.replace(cfg, MF_FAST=fast)
        for _ in range(50):
            v, r, b = rng.uniform(0.2, 6), rng.uniform(-4, 4), rng.uniform(-0.3, 0.3)
            a, d = rng.uniform(-4, 4), rng.uniform(-0.4, 0.4)
            z = jnp.array([0.0, 0.0, 0.3, v, r, b])
            ue = M.mf_input(jnp.array([a, d]), cfg_d)
            dz = np.asarray(M.dynamics_st_mf(z, ue, cfg_d))
            rd, bd = T.f_mf(np.array(r), np.array(b), np.array(v), np.array(a), np.array(d), np.cos(d), np.sin(d), car,
                            exact=not fast)
            if v < car.V_MIN:   # node blends to kinematic below V_MIN inside dynamics_st_mf; tyre_fit does it in deriv
                continue
            scale = max(1.0, abs(dz[4]), abs(dz[5]))
            e = max(abs(dz[4] - rd), abs(dz[5] - bd)) / scale
            worst[('deriv', fast)] = max(worst.get(('deriv', fast), 0), e)
        # start state
        v, d = rng.uniform(0.5, 6), rng.uniform(-0.4, 0.4)
        z0 = np.asarray(M.st_mf_initial_state(jnp.array([0, 0, 0, v]), jnp.array([0.0, d]), cfg))
        r0, b0 = T.start_state('mf', np.array(v), np.array(d), car)
        worst['start'] = max(worst.get('start', 0), abs(z0[4] - r0), abs(z0[5] - b0))
        # rollout: constant speed, steering steps every DT (0.1 s), 2 s; node RK4 DT/4 vs tyre_fit RK4 0.025
        if not fast:
            H = 20
            steer = rng.uniform(-0.38, 0.38, H)
            U = jnp.stack([jnp.zeros(H), jnp.array(steer)], 1)
            X = np.asarray(M.simulate_st_mf(jnp.array([0, 0, 0, v]), U, dataclasses.replace(cfg, MF_FAST=False)))
            D = np.repeat(steer, 4)[None, :]
            psi = T.predict_heading('mf', car, np.full_like(D, v), np.zeros_like(D), D, np.cos(D), np.sin(D), 0.025,
                                    exact=True)
            e = np.abs(np.unwrap(X[:, 2]) - psi[0, ::4]).max()
            worst['rollout_exact'] = max(worst.get('rollout_exact', 0), e)
# MF_FAST: (1) the polynomial shape vs the exact formula, in units of the peak; (2) the fast slip-angle path with
# the node's shape swapped for the exact one (so only the slip-angle and force code are compared)
x = jnp.linspace(-200, 200, 400001)
xs = jnp.concatenate([jnp.linspace(-3, 3, 60001), x])
poly = np.asarray(M._mf_shape(xs, 2.5, 1.0, True))
worst['fast shape |poly - exact| (peak = 1), |x| <= 3'] = float(np.abs(poly - T.mf_shape(np.asarray(xs), 2.5, 1.0))[:60001].max())
worst['fast shape |poly - exact| (peak = 1), all x'] = float(np.abs(poly - T.mf_shape(np.asarray(xs), 2.5, 1.0)).max())
M._mf_shape = lambda x, C, E, fast: jnp.sin(C * jnp.arctan(x - E * (x - jnp.arctan(x))))
for _ in range(2000):
    mu, bf, br, I = rng.uniform(0.35, 0.9), rng.uniform(2, 12), rng.uniform(4, 40), rng.uniform(0.03, 0.2)
    cfg = dataclasses.replace(M.MPPIConfig(), DYN_MODEL='st_mf', MF_MU=mu, MF_B_F=bf, MF_B_R=br, ST_I=I, MF_FAST=True)
    car = dataclasses.replace(T.Car(), MF_MU=mu, MF_B_F=bf, MF_B_R=br, I=I)
    v, r, b = rng.uniform(1.0, 6), rng.uniform(-4, 4), rng.uniform(-0.3, 0.3)
    a, d = rng.uniform(-4, 4), rng.uniform(-0.4, 0.4)
    dz = np.asarray(M.dynamics_st_mf(jnp.array([0.0, 0.0, 0.3, v, r, b]), M.mf_input(jnp.array([a, d]), cfg), cfg))
    rd, bd = T.f_mf(np.array(r), np.array(b), np.array(v), np.array(a), np.array(d), np.cos(d), np.sin(d), car)
    worst['deriv fast slip (exact shape)'] = max(worst.get('deriv fast slip (exact shape)', 0),
                                                 abs(dz[4] - rd) / max(1, abs(dz[4])), abs(dz[5] - bd) / max(1, abs(dz[5])))
del worst[('deriv', True)]
for k, v in worst.items():
    print(k, f'{v:.2e}')
