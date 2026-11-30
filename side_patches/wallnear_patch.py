"""Side experiment WALLNEAR: raise the wall weight near an opponent (session 3 finding: every faster-pass
variant and T 2048 brought back "squeezed between the opponent and the wall"; the hit diagnosis says the plan
accepted the wall cost). Multiplier per callback, tied to the d-weight ramp:
    w_wall = 1 + (WALL_MULT_NEAR - 1) * (TRACK_D_PENALTY - w_d) / (TRACK_D_PENALTY - W_D_NEAR)
so it is 1 far from opponents and WALL_MULT_NEAR alongside (where the d weight is lowest): free to move
sideways, but not into walls. Passed into mppi_step as a float32 array (no recompile). The logged wall cost
(/mppi/stats cost_wall) stays at the base weight; the multiplier is logged as 'w_wall'.
Usage: python wallnear_patch.py <mppi_node.py>"""
import sys
path = sys.argv[1]
s = open(path).read()
R = []
R.append(("""    MERGE_END = 1.16            # [m] ... back to full at this gap (2 car lengths)
""", """    MERGE_END = 1.16            # [m] ... back to full at this gap (2 car lengths)
    # side experiment (side_patches/wallnear_patch.py): wall weight x this alongside an opponent (1 = off)
    WALL_MULT_NEAR = 3.0
""", 1))
R.append(("""         debug=False, return_components=False, w_d=None):""",
          """         debug=False, return_components=False, w_d=None, w_wall=None):""", 1))
R.append(("""    wall_cost = wall_avoidance(X,wall_env,cfg) * cfg.WALL_AVOIDANCE_PENALTY
""", """    wall_cost = wall_avoidance(X,wall_env,cfg) * cfg.WALL_AVOIDANCE_PENALTY * (1.0 if w_wall is None else w_wall)
""", 1))
R.append(("""def mppi_step(key, U, x0, ref, cfg, opponent_xy_0,opponent_xy_1,opponent_xy_2, wall_env, w_d):""",
          """def mppi_step(key, U, x0, ref, cfg, opponent_xy_0,opponent_xy_1,opponent_xy_2, wall_env, w_d, w_wall):""", 1))
R.append(("""                                                   opponent_xy_2, wall_env, w_d=w_d))""",
          """                                                   opponent_xy_2, wall_env, w_d=w_d, w_wall=w_wall))""", 1))
R.append(("""        self.last_opp_gap = float('nan')

        mppi_step(""", """        self.last_opp_gap = float('nan')
        # side patch (wallnear_patch.py): wall weight multiplier, float32 like w_d
        self.w_wall_one = jnp.asarray(1.0, dtype=jnp.float32)
        self.last_w_wall = self.w_wall_one
        self.last_w_wall_f = 1.0

        mppi_step(""", 1))
R.append(("""            self.wall_env,
            self.w_d_full
        )""", """            self.wall_env,
            self.w_d_full,
            self.w_wall_one
        )""", 1))
R.append(("""        self.last_w_d = jnp.asarray(w_d, dtype=jnp.float32)
""", """        self.last_w_d = jnp.asarray(w_d, dtype=jnp.float32)
        # side patch (wallnear_patch.py): the wall weight goes up as the d weight goes down
        span = float(self.config.TRACK_D_PENALTY) - float(self.config.W_D_NEAR)
        frac = 0.0 if span <= 0 else min(max((float(self.config.TRACK_D_PENALTY) - float(w_d)) / span, 0.0), 1.0)
        self.last_w_wall_f = 1.0 + (float(self.config.WALL_MULT_NEAR) - 1.0) * frac
        self.last_w_wall = jnp.asarray(self.last_w_wall_f, dtype=jnp.float32)
""", 1))
R.append(("""            self.wall_env,
            self.last_w_d
        )""", """            self.wall_env,
            self.last_w_d,
            self.last_w_wall
        )""", 1))
R.append(("""    'frenet_lag_err_max',   # ... and |cheap lag - exact lag| [m] (exact = projection on the reference)
""", """    'frenet_lag_err_max',   # ... and |cheap lag - exact lag| [m] (exact = projection on the reference)
    'w_wall',               # side patch wallnear_patch.py: wall weight multiplier this callback
""", 1))
R.append(("""               *frenet_cheap_vs_exact(np.asarray(selected), np.asarray(ref_path))]""",
          """               *frenet_cheap_vs_exact(np.asarray(selected), np.asarray(ref_path)), self.last_w_wall_f]""", 1))
for old, new, n in R:
    c = s.count(old)
    assert c == n, f'expected {n} match(es), found {c}:\n{old[:200]}'
    s = s.replace(old, new)
open(path, 'w').write(s)
print(f'patched {path}: {len(R)} replacements')
