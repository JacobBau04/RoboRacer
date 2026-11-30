"""Side experiment SIDE-OOS: the opponent predictor keeps the opponent's last estimated speed when it
goes out of sight (out_of_sight_profile_speed_blend 1.0 -> 0.0) instead of switching to the raceline's
speed (up to 8 m/s on the new line, so a 2.3 m/s opponent "raced away" in the prediction and the
follow cap could release). Usage: python predictor_oos_patch.py <sim_lev_blocked_launch.py>"""
import sys
p = sys.argv[1]
s = open(p).read()
old = "        parameters=[{'waypoint_path': csv_path, 'waypoint_path_absolute': True}],\n    )\n\n    mppi_controller"
new = ("        parameters=[{'waypoint_path': csv_path, 'waypoint_path_absolute': True,\n"
       "                     # SIDE-OOS: keep the last estimated speed when the opponent is out of sight\n"
       "                     'out_of_sight_profile_speed_blend': 0.0}],\n    )\n\n    mppi_controller")
assert s.count(old) == 1, 'anchor not found'
open(p, 'w').write(s.replace(old, new))
print('patched', p)
