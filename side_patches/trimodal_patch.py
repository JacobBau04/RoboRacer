"""TRIMODAL_MPPI_PLAN.md as a side experiment: average only over the samples in one mode
(behind / left / right of the nearest opponent ahead). Applies on top of the FRENET_PLAN code
(step 6 + step 9). Everything is gated by MPPIConfig.TRIMODAL (False = identical to before).
Usage: python trimodal_patch.py <path to mppi_node.py>"""
import sys

path = sys.argv[1]
s = open(path).read()
R = []

# 1. config
R.append(("""    OPP_HALF_M = 0.29           # opponent center -> its bumpers
""",
"""    OPP_HALF_M = 0.29           # opponent center -> its bumpers

    # TRIMODAL_MPPI_PLAN.md (side experiment): near an opponent ahead, label each sample by how it
    # treats that opponent (0 = stays behind, 1 = passes on its left, 2 = on its right), score each
    # mode by the mean total cost of its cheapest TRI_FRAC samples, keep last callback's mode unless
    # another is better by TRI_MARGIN (relative), and average only over the chosen mode's samples.
    TRIMODAL = True
    TRI_FRAC = 0.1              # score = mean of the cheapest 10% of a mode's samples
    TRI_N_MIN = 20              # a mode with fewer samples doesn't count
    TRI_MARGIN = 0.1            # hysteresis: switch only if the other mode is >10% cheaper
    TRI_LEVEL_M = 0.75          # "level" = our front bumper reaches its rear bumper (0.46 + 0.29)
    TRI_RANGE_M = 3.0           # active while the bumper gap ahead is below this ...
    TRI_PAST_M = 0.58           # ... until we are this far past it (gap behind us)
""", 1))

# 2. helpers before mppi_step
R.append(("""@partial(jax.jit, static_argnames=("cfg", "wall_env"))
def mppi_step(""",
"""def trimodal_labels(X, ref, opp, cfg):
    \"\"\"TRIMODAL: 0 = never level with the opponent within the horizon, 1 = level on its left,
    2 = on its right (cheap Frenet frame of reference point t, the same as the track cost).\"\"\"
    c, s = jnp.cos(ref[1:, 2]), jnp.sin(ref[1:, 2])
    e = X[:, 1:, :2] - ref[None, 1:, :2]                       # (T, H, 2)
    lag = e[..., 0] * c + e[..., 1] * s
    d = -e[..., 0] * s + e[..., 1] * c
    eo = opp - ref[1:, :2]                                     # (H, 2)
    lag_o = eo[:, 0] * c + eo[:, 1] * s
    d_o = -eo[:, 0] * s + eo[:, 1] * c
    reach = (lag - lag_o[None]) >= -cfg.TRI_LEVEL_M            # (T, H)
    first = jnp.argmax(reach, axis=1)
    side = jnp.take_along_axis(d, first[:, None], axis=1)[:, 0] - d_o[first]
    return jnp.where(reach.any(axis=1), jnp.where(side > 0, 1, 2), 0).astype(jnp.int32)


def trimodal_scores(total, labels, cfg):
    \"\"\"Mean of the cheapest TRI_FRAC of each mode's samples (inf if fewer than TRI_N_MIN).\"\"\"
    scores, counts = [], []
    for m in range(3):
        inm = labels == m
        cnt = jnp.sum(inm)
        srt = jnp.sort(jnp.where(inm, total, jnp.inf))
        k = jnp.maximum(1, jnp.floor(cnt * cfg.TRI_FRAC)).astype(jnp.int32)
        cs = jnp.cumsum(jnp.where(jnp.isfinite(srt), srt, 0.0))
        sc = jnp.take(cs, k - 1) / k
        scores.append(jnp.where(cnt >= cfg.TRI_N_MIN, sc, jnp.inf))
        counts.append(cnt)
    return jnp.stack(scores), jnp.stack(counts)


@partial(jax.jit, static_argnames=("cfg", "wall_env"))
def mppi_step(""", 1))

# 3. signature
R.append(("""def mppi_step(key, U, x0, ref, cfg, opponent_xy_0,opponent_xy_1,opponent_xy_2, wall_env, w_d):""",
"""def mppi_step(key, U, x0, ref, cfg, opponent_xy_0,opponent_xy_1,opponent_xy_2, wall_env, w_d,
              tri_opp, tri_on, tri_prev):""", 1))

# 4. masked weights
R.append(("""    normalized = (cost_to_go-jnp.min(cost_to_go,axis=0))/ (jnp.max(cost_to_go,axis=0)-jnp.min(cost_to_go,axis=0)+1e-6)
    weights = jax.nn.softmax(-normalized / cfg.LAMBDA, axis=0)
""",
"""    # TRIMODAL (side experiment): which samples may shape the plan
    if cfg.TRIMODAL:
        labels = trimodal_labels(all_trajectories, ref, tri_opp, cfg)
        tri_scores, tri_counts = trimodal_scores(cost_to_go[:, 0], labels, cfg)
        best = jnp.argmin(tri_scores).astype(jnp.int32)
        prev = jnp.clip(tri_prev, 0, 2)
        prev_ok = (tri_prev >= 0) & (tri_counts[prev] >= cfg.TRI_N_MIN)
        keep = prev_ok & (tri_scores[prev] <= tri_scores[best] + cfg.TRI_MARGIN * jnp.abs(tri_scores[best]) + 1e-6)
        mode = jnp.where(keep, prev, best)
        on = tri_on > 0.5
        mask = jnp.where(on, labels == mode, True)
        tri_mode = jnp.where(on, mode, -1).astype(jnp.int32)
    else:
        mask = jnp.ones(cost_to_go.shape[0], dtype=bool)
        tri_mode = jnp.int32(-1)
        tri_scores = jnp.full(3, jnp.nan)
        tri_counts = jnp.zeros(3, dtype=jnp.int32)
    # normalize within the allowed samples only (all of them when TRIMODAL is off / inactive)
    cmin = jnp.min(jnp.where(mask[:, None], cost_to_go, jnp.inf), axis=0)
    cmax = jnp.max(jnp.where(mask[:, None], cost_to_go, -jnp.inf), axis=0)
    normalized = (cost_to_go - cmin) / (cmax - cmin + 1e-6)
    weights = jax.nn.softmax(jnp.where(mask[:, None], -normalized / cfg.LAMBDA, -jnp.inf), axis=0)
""", 1))

# 5. return
R.append(("""    return update, all_trajectories, cost_to_go[:, 0], sampled_controls
""",
"""    return update, all_trajectories, cost_to_go[:, 0], sampled_controls, (tri_mode, tri_scores, tri_counts)
""", 1))

# 6. stats fields
R.append(("""    'frenet_lag_err_max',   # ... and |cheap lag - exact lag| [m] (exact = projection on the reference)
)""",
"""    'frenet_lag_err_max',   # ... and |cheap lag - exact lag| [m] (exact = projection on the reference)
    # TRIMODAL side experiment
    'tri_on', 'tri_mode',                                   # mode -1 = inactive, 0 behind, 1 left, 2 right
    'tri_score_behind', 'tri_score_left', 'tri_score_right',
    'tri_n_behind', 'tri_n_left', 'tri_n_right',
)""", 1))

# 7. node state + warm-up
R.append(("""        self.last_opp_gap = float('nan')
""",
"""        self.last_opp_gap = float('nan')
        # TRIMODAL side experiment: inputs/outputs of mppi_step (typed arrays: no recompiles)
        self.tri_parked = jnp.full((self.config.H, 2), 1000.0, dtype=jnp.float32)
        self.tri_prev = jnp.asarray(-1, dtype=jnp.int32)
        self.tri_last = (float('nan'), -1, (float('nan'),) * 3, (0, 0, 0))
""", 1))
R.append(("""            self.wall_env,
            self.w_d_full
        )
""",
"""            self.wall_env,
            self.w_d_full,
            self.tri_parked, jnp.asarray(0.0, dtype=jnp.float32), self.tri_prev
        )
""", 1))

# 8. callback: target opponent, pass it, keep the mode
R.append(("""        self.last_w_d = jnp.asarray(w_d, dtype=jnp.float32)
""",
"""        self.last_w_d = jnp.asarray(w_d, dtype=jnp.float32)
        tri_opp, tri_on = self.trimodal_target(np.asarray(vehicle_state[:2]),
                                               (opponent_xy_0, opponent_xy_1, opponent_xy_2))
""", 1))
R.append(("""        self.U, sampled_paths, sampled_costs, sampled_controls = mppi_step(""",
"""        self.U, sampled_paths, sampled_costs, sampled_controls, tri_out = mppi_step(""", 1))
R.append(("""            self.wall_env,
            self.last_w_d
        )
        if self.publish_debug:""",
"""            self.wall_env,
            self.last_w_d,
            tri_opp, jnp.asarray(tri_on, dtype=jnp.float32), self.tri_prev
        )
        self.tri_prev = tri_out[0]
        if self.publish_debug:
            self.tri_last = (float(tri_on), int(tri_out[0]), tuple(float(v) for v in tri_out[1]),
                             tuple(int(v) for v in tri_out[2]))
        if self.publish_debug:""", 1))

# 9. stats row
R.append(("""               *frenet_cheap_vs_exact(np.asarray(selected), np.asarray(ref_path))]""",
"""               *frenet_cheap_vs_exact(np.asarray(selected), np.asarray(ref_path)),
               self.tri_last[0], self.tri_last[1], *self.tri_last[2], *self.tri_last[3]]""", 1))

# 10. target selection method
R.append(("""    def publish_drive(self, speed, steering):""",
"""    def trimodal_target(self, ego_xy, opponents):
        \"\"\"TRIMODAL: the nearest active opponent between TRI_PAST_M behind us and TRI_RANGE_M
        ahead (bumper gaps along the raceline), as a float32 (H, 2) array, and 1.0 / 0.0 = on / off.\"\"\"
        cfg = self.config
        if not cfg.TRIMODAL:
            return self.tri_parked, 0.0
        s_ego = self.raceline_s(ego_xy)
        best, best_gap = None, float('inf')
        for opp in opponents:
            o = np.asarray(opp)
            if np.abs(o).max() >= 900.0:
                continue
            ds = (self.raceline_s(o[0]) - s_ego + self.ref_len / 2) % self.ref_len - self.ref_len / 2
            gap = ds - cfg.EGO_FRONT_M - cfg.OPP_HALF_M if ds >= 0 else ds + cfg.EGO_REAR_M + cfg.OPP_HALF_M
            if -cfg.TRI_PAST_M <= gap <= cfg.TRI_RANGE_M and abs(gap) < best_gap:
                best, best_gap = opp, abs(gap)
        if best is None:
            return self.tri_parked, 0.0
        return jnp.asarray(np.asarray(best), dtype=jnp.float32), 1.0

    def publish_drive(self, speed, steering):""", 1))

for old, new, n in R:
    c = s.count(old)
    assert c == n, f'expected {n} match(es), found {c}:\n{old[:200]}'
    s = s.replace(old, new)
open(path, 'w').write(s)
print(f'patched {path}: {len(R)} replacements')
