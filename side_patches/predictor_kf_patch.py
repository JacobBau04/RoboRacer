"""Side experiment SIDE-KF: opponent predictor filter settings from the 2026-11-28 overnight study
(offline replay: 1 s prediction error 0.76 -> 0.27 m for constant-speed opponents):
kf_measurement_var_v 0.6 -> 1e6 (ignore the biased per-pair ds/dt speed measurement; estimate speed
from positions only) and position_snap_alpha 1.0 -> 0.0. Launch parameters only.
Usage: python predictor_kf_patch.py <sim_lev_blocked_launch.py>"""
import sys
p = sys.argv[1]
s = open(p).read()
old = "        parameters=[{'waypoint_path': csv_path, 'waypoint_path_absolute': True}],\n    )\n\n    mppi_controller"
new = ("        parameters=[{'waypoint_path': csv_path, 'waypoint_path_absolute': True,\n"
       "                     # SIDE-KF: position-only speed estimate (2026-11-28 offline: 1 s error 0.76 -> 0.27 m)\n"
       "                     'kf_measurement_var_v': 1.0e6, 'position_snap_alpha': 0.0}],\n    )\n\n    mppi_controller")
assert s.count(old) == 1, 'anchor not found'
open(p, 'w').write(s.replace(old, new))
print('patched', p)
