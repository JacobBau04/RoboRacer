"""Offline checks for trimodal_patch.py. Usage: python tri_test.py <patched mppi_node.py>"""
import importlib.util, sys
import numpy as np
sys.path.insert(0, '/home/roboracer/sim_ws/src/RoboRacer/mppi/scripts')
import jax, jax.numpy as jnp
spec = importlib.util.spec_from_file_location('nt', sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
cfg = m.MPPIConfig(); H = cfg.H
wall = m.WallEnv('/home/roboracer/sim_ws/install/mppi_bringup/share/mppi_bringup/maps/levine_blocked.yaml')
v = 4.0
ref = np.stack([np.arange(H + 1) * v * 0.1, np.zeros(H + 1), np.zeros(H + 1), np.full(H + 1, v)], 1).astype(np.float32)
opp = np.stack([2.0 + np.arange(1, H + 1) * 2.3 * 0.1, np.zeros(H)], 1).astype(np.float32)   # 2 m ahead, 2.3 m/s
def traj(vs, dy):            # constant speed vs, lateral offset dy ramping in
    t = np.arange(H + 1) * 0.1
    return np.stack([vs * t, dy * np.minimum(t / 1.0, 1), np.zeros(H + 1), np.full(H + 1, vs)], 1)
X = np.stack([traj(2.0, 0.0), traj(4.0, 0.6), traj(4.0, -0.6)]).astype(np.float32)
lab = np.asarray(m.trimodal_labels(jnp.asarray(X), jnp.asarray(ref), jnp.asarray(opp), cfg))
print('1. labels for (slow behind, pass left, pass right):', lab, '(want [0 1 2])')
sc, cnt = m.trimodal_scores(jnp.array([5., 1., 2., 3., 9., 7.]), jnp.array([0, 0, 1, 1, 2, 2]), cfg)
print('2. scores with 2 samples per mode (< TRI_N_MIN = 20):', np.asarray(sc), '(want all inf)')
park = jnp.full((H, 2), 1000.0, dtype=jnp.float32); key = jax.random.PRNGKey(0); U0 = jnp.zeros((H, 2))
w = jnp.asarray(0.25, dtype=jnp.float32)
out_off = m.mppi_step(key, U0, jnp.asarray(ref[0]), jnp.asarray(ref), cfg, park, park, park, wall, w,
                      park, jnp.asarray(0.0, dtype=jnp.float32), jnp.asarray(-1, dtype=jnp.int32))
o = jnp.asarray(opp)
out_on = m.mppi_step(key, U0, jnp.asarray(ref[0]), jnp.asarray(ref), cfg, o, park, park, wall, w,
                     o, jnp.asarray(1.0, dtype=jnp.float32), jnp.asarray(-1, dtype=jnp.int32))
out_on2 = m.mppi_step(key, U0, jnp.asarray(ref[0]), jnp.asarray(ref), cfg, o, park, park, wall, w,
                      o, jnp.asarray(1.0, dtype=jnp.float32), out_on[4][0])
print('3. inactive: mode', int(out_off[4][0]), '(want -1); active: mode', int(out_on[4][0]),
      'scores', np.round(np.asarray(out_on[4][1]), 1), 'counts', np.asarray(out_on[4][2]))
print('   kept mode on the next call:', int(out_on2[4][0]), '| compiled versions:', m.mppi_step._cache_size(), '(want 1)')
cfg_off = m.MPPIConfig.__new__(m.MPPIConfig); 
