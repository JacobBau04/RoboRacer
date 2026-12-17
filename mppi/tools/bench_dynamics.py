#!/usr/bin/env python3
"""Time one MPPI step (mppi_step: sample, roll out T x H, cost, weights) per dynamics model.  (2026-12-04)

Run on the Jetson with NOTHING else running (no race stack) to see the pure cost of each model, then compare
with the callback time in a run's summary (callback_mean_ms / callback_p95_ms): the difference is ROS, the
estimator, perception, etc.

    python3 mppi/tools/bench_dynamics.py                       # kinematic, st, st_mf at the config's T, H, substeps
    python3 mppi/tools/bench_dynamics.py --config mppi/config/mppi_params.yaml --T 1024,768,512 --substeps 4,2
    python3 mppi/tools/bench_dynamics.py --device cpu          # GPU branch: default --device gpu (as the node's planner)
    (Jetson GPU: ~/f1tenth_gpu_ws/venv/bin/python3 with JAX_PLATFORMS=cuda,cpu, from the RoboRacer_B_est folder)

Prints mean / p95 ms per call after a warm-up (the first call compiles: several seconds, not counted).
"""
import argparse
import dataclasses
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'scripts'))
sys.path.insert(0, str(HERE.parent / 'test'))
try:
    import rclpy  # noqa: F401  (mppi_node imports ROS; on the car it is there)
except ImportError:
    import ros_stubs  # noqa: F401
import numpy as np  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import mppi_node as M  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', default=str(HERE.parent / 'config' / 'mppi_params_opptrack_gpu.yaml'))
    ap.add_argument('--device', default='gpu', choices=['gpu', 'cpu'],
                    help='GPU branch: where mppi_step runs (the node runs it on the GPU; mppi_node makes the CPU '
                         'the default device at import, so this sets it back for the benchmark)')
    ap.add_argument('--models', default='kinematic,st,st_mf')
    ap.add_argument('--T', default='', help='comma list of sample counts (default: the config value)')
    ap.add_argument('--substeps', default='', help='comma list of ST_SUBSTEPS (default: the config value)')
    ap.add_argument('--n', type=int, default=100, help='timed calls per case')
    a = ap.parse_args()
    if a.device == 'gpu' and M.MPPI_GPU is None:
        sys.exit('no GPU device: run with JAX_PLATFORMS=cuda,cpu and the GPU Python, or use --device cpu')
    dev = M.MPPI_GPU if a.device == 'gpu' else M.MPPI_CPU
    jax.config.update('jax_default_device', dev)

    import yaml
    cfg0 = M.MPPIConfig()
    with open(a.config) as f:
        file_cfg = (yaml.safe_load(f) or {}).get('mppi_config') or {}
    fields = {f.name for f in dataclasses.fields(M.MPPIConfig)}
    cfg0 = dataclasses.replace(cfg0, **{k: (tuple(v) if isinstance(v, list) else v)
                                        for k, v in file_cfg.items() if k in fields})
    Ts = [int(x) for x in a.T.split(',')] if a.T else [cfg0.T]
    subs = [int(x) for x in a.substeps.split(',')] if a.substeps else [cfg0.ST_SUBSTEPS]
    print(f'jax {jax.__version__} on {dev}; H {cfg0.H}, DT {cfg0.DT}, integrator {cfg0.INTEGRATOR}')

    env = M.WallEnv.__new__(M.WallEnv)
    env.wall_sdf = jnp.ones((400, 400), dtype=jnp.float32) * 5.0
    env.wall_origin = jnp.asarray([-10.0, -10.0], dtype=jnp.float32)
    env.wall_resolution = 0.05
    print(f"{'model':10s} {'T':>5s} {'substeps':>8s} {'mean ms':>8s} {'p95 ms':>8s}")
    for model in a.models.split(','):
        for T in Ts:
            for sub in (subs if model != 'kinematic' else [subs[0]]):
                c = dataclasses.replace(cfg0, DYN_MODEL=model, T=T, ST_SUBSTEPS=sub)
                far = jnp.full((c.H, 2), 1000.0, dtype=jnp.float32)
                x0 = jnp.array([0.0, 0.0, 0.0, 3.0], dtype=jnp.float32)
                ref = jnp.column_stack([jnp.linspace(0, 6, c.H + 1), jnp.zeros(c.H + 1), jnp.zeros(c.H + 1),
                                        jnp.full(c.H + 1, 3.0)]).astype(jnp.float32)
                U = jnp.zeros((c.H, c.NU))
                key = jax.random.PRNGKey(0)
                args = (U, x0, ref, c, far, far, far, env, jnp.asarray(0.5, dtype=jnp.float32),
                        jnp.zeros(c.H, dtype=jnp.float32))
                out = M.mppi_step(key, *args)                      # compile
                jax.block_until_ready(out)
                ts = []
                for i in range(a.n):
                    key = jax.random.PRNGKey(i + 1)
                    t0 = time.perf_counter()
                    out = M.mppi_step(key, *args)
                    jax.block_until_ready(out)
                    ts.append((time.perf_counter() - t0) * 1e3)
                ts = np.array(ts)
                print(f'{model:10s} {T:5d} {sub:8d} {ts.mean():8.2f} {np.percentile(ts, 95):8.2f}')


if __name__ == '__main__':
    main()
