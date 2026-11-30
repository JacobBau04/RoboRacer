"""Side experiment: MPPI speed-up (on top of the final Frenet code with FRENET_EXACT True).
  FRENET_EXACT_FAST: the exact Frenet split via the nearest reference VERTEX, then projection onto only
    its two neighbouring segments (instead of all 20 segments). Same result whenever the nearest segment
    touches the nearest vertex (true for smooth, evenly timed references; checked offline).
  SPEED_SKIP_ZERO: skip the progress term when PROGRESS_PENALTY is 0 (XLA still computes x * 0).
Usage: python speedup_patch.py <mppi_node.py>"""
import sys
path = sys.argv[1]
s = open(path).read()
R = []
R.append(("""    FRENET_EXACT = True
""", """    FRENET_EXACT = True
    # side experiment (side_patches/speedup_patch.py)
    FRENET_EXACT_FAST = True    # exact split via the nearest reference vertex + its 2 segments
    SPEED_SKIP_ZERO = True      # don't compute the progress term when PROGRESS_PENALTY is 0
""", 1))
R.append(("""    if w_d is None:
        w_d = cfg.TRACK_D_PENALTY
    if cfg.FRENET_EXACT:
        track_d, track_lag = track_frenet_errors_exact(X, ref)""",
"""    # side experiment: the same projection, but only onto the 2 segments next to the nearest vertex
    def track_frenet_errors_fast(X, ref):
        P = ref[:, :2]                                             # (H+1, 2)
        seg = P[1:] - P[:-1]
        L = jnp.maximum(jnp.linalg.norm(seg, axis=1), 1e-6)
        u = seg / L[:, None]
        s_pts = jnp.concatenate((jnp.zeros(1), jnp.cumsum(L)))
        q = X[1:, :2]                                              # (H, 2)
        i = jnp.argmin(jnp.sum((q[:, None, :] - P[None, :, :]) ** 2, axis=2), axis=1)
        n = seg.shape[0]
        def on(k):
            A, uk = P[k], u[k]
            a = jnp.clip(jnp.sum((q - A) * uk, axis=1), 0.0, L[k])
            r = q - (A + a[:, None] * uk)
            return jnp.sqrt(jnp.sum(r ** 2, axis=1)), s_pts[k] + a, uk[:, 0] * r[:, 1] - uk[:, 1] * r[:, 0]
        d0, s0, c0 = on(jnp.clip(i - 1, 0, n - 1))
        d1, s1, c1 = on(jnp.clip(i, 0, n - 1))
        use1 = d1 < d0                                             # tie: the earlier segment, as argmin
        dist = jnp.where(use1, d1, d0)
        lag = jnp.where(use1, s1, s0) - s_pts[1:]
        d = jnp.where(jnp.where(use1, c1, c0) >= 0, 1.0, -1.0) * dist
        return d, lag

    if w_d is None:
        w_d = cfg.TRACK_D_PENALTY
    if cfg.FRENET_EXACT and cfg.FRENET_EXACT_FAST:
        track_d, track_lag = track_frenet_errors_fast(X, ref)
    elif cfg.FRENET_EXACT:
        track_d, track_lag = track_frenet_errors_exact(X, ref)""", 1))
R.append(("""    progress_cost = -progress_around_track(X, ref) * cfg.PROGRESS_PENALTY / cfg.H
""", """    if cfg.PROGRESS_PENALTY or not cfg.SPEED_SKIP_ZERO:
        progress_cost = -progress_around_track(X, ref) * cfg.PROGRESS_PENALTY / cfg.H
    else:
        progress_cost = jnp.zeros(())
""", 1))
for old, new, n in R:
    c = s.count(old)
    assert c == n, f'expected {n} match(es), found {c}:\n{old[:200]}'
    s = s.replace(old, new)
open(path, 'w').write(s)
print(f'patched {path}: {len(R)} replacements')
