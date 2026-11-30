"""Side experiment: opponent avoidance cost options (on top of the final Frenet code).
Defaults reproduce the current cost exactly; each test changes one value:
  OPPONENT_AVOIDANCE_PENALTY (weight, 450), OPPONENT_BUBBLE (radius = CAR_RADIUS 0.16 + this, 0.3),
  OPP_COST_SHAPE 'quadratic' = (R - dist)^2 inside R  |  'inverse' = 1/max(dist, OPP_INV_EPS) - 1/R inside R,
  OPP_FRONT_POINT_M > 0: also check a point this far ahead of the rear axle along the plan's heading.
Usage: python oppcost_patch.py <mppi_node.py>"""
import sys
path = sys.argv[1]
s = open(path).read()
R = []
R.append(("""    OPPONENT_BUBBLE = 0.3
""", """    OPPONENT_BUBBLE = 0.3
    # side experiment (side_patches/oppcost_patch.py): opponent cost shape and a second ego point
    OPP_COST_SHAPE = 'quadratic'  # 'quadratic': (R - dist)^2 inside R; 'inverse': 1/dist - 1/R inside R
    OPP_INV_EPS = 0.05            # [m] floor on dist for 'inverse'
    OPP_FRONT_POINT_M = 0.0       # [m] > 0: also a point this far ahead of the rear axle (front of the car)
""", 1))
i0 = s.index("    def opponent_avoidance(X, opponent_xy_0,opponent_xy_1,opponent_xy_2,cfg):")
i1 = s.index("    def accelleration_delta(U):")
old_fn = s[i0:i1]
new_fn = '''    def opponent_avoidance(X, opponent_xy_0,opponent_xy_1,opponent_xy_2,cfg):
        """Opponent cost per step (side experiment options: shape, second ego point)."""
        Rb = cfg.CAR_RADIUS + cfg.OPPONENT_BUBBLE
        pts = [X[1:, :2]]
        if cfg.OPP_FRONT_POINT_M > 0:
            head = jnp.stack((jnp.cos(X[1:, 2]), jnp.sin(X[1:, 2])), axis=1)
            pts.append(X[1:, :2] + cfg.OPP_FRONT_POINT_M * head)
        total = 0.0
        for p in pts:
            for o in (opponent_xy_0, opponent_xy_1, opponent_xy_2):
                dist = jnp.linalg.norm(p - o, axis=1)
                if cfg.OPP_COST_SHAPE == 'inverse':
                    total = total + jnp.maximum(1.0 / jnp.maximum(dist, cfg.OPP_INV_EPS) - 1.0 / Rb, 0.0)
                else:
                    total = total + jnp.maximum(Rb - dist, 0.0) ** 2
        return total

'''
R.append((old_fn, new_fn, 1))
for old, new, n in R:
    c = s.count(old)
    assert c == n, f'expected {n} match(es), found {c}:\n{old[:200]}'
    s = s.replace(old, new)
open(path, 'w').write(s)
print(f'patched {path}: {len(R)} replacements')
