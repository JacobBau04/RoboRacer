#!/usr/bin/env python3
"""MULTI (2 opponents): opp columns = the CLOSER opponent (x, y, dist); opp_s = the FRONT one (a pass = passed both).
Logs a head-to-head run: progress, gap, overtakes, collisions, wall clearance, /drive rate."""
import os, sys, time, json, numpy as np, rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from nav_msgs.msg import Odometry, Path
from std_msgs.msg import Bool
from ackermann_msgs.msg import AckermannDriveStamped
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../mppi/scripts'))
from infer_env import load_wall_distance_field
CSV, MAP, DURATION, OUT = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
SOLO = len(sys.argv) > 5
w = np.loadtxt(CSV, delimiter=';', comments='#'); XY = w[:, 1:3]; S = w[:, 0]
L = S[-1] + np.hypot(*(XY[0] - XY[-1]))
sdf, org, res = load_wall_distance_field(MAP)
def wall(x, y):
    c, r = int((x-org[0])/res), int((y-org[1])/res)
    return float(sdf[r, c]) if 0 <= r < sdf.shape[0] and 0 <= c < sdf.shape[1] else 0.0
def proj(x, y):
    i = int(np.argmin(np.hypot(*(XY - [x, y]).T)))
    return S[i], float(np.hypot(*(XY[i] - [x, y])))
class Mon(Node):
    def __init__(self):
        super().__init__('h2h_monitor')
        self.st = {k: dict(s=None, s_prev=None, laps=0, coll=0, coll_prev=False, v=[], x=None, y=None) for k in ('ego', 'opp', 'opp2')}
        self.drive_t, self.pred_t, self.rows, self.t0 = [], [], [], None
        self.create_subscription(Odometry, '/ego_racecar/odom', lambda m: self.odom('ego', m), 10)
        self.create_subscription(Odometry, '/opp_racecar/odom', lambda m: self.odom('opp', m), 10)
        self.create_subscription(Bool, '/ego_racecar/collision', lambda m: self.coll('ego', m), 10)
        self.create_subscription(Bool, '/opp_racecar/collision', lambda m: self.coll('opp', m), 10)
        self.create_subscription(Odometry, '/opp_racecar2/odom', lambda m: self.odom('opp2', m), 10)
        self.create_subscription(Bool, '/opp_racecar2/collision', lambda m: self.coll('opp2', m), 10)
        self.create_subscription(AckermannDriveStamped, '/drive', lambda m: self.drive_t.append(time.monotonic()), 10)
        self.create_subscription(Path, '/opponent/predicted_path', lambda m: self.pred_t.append(time.monotonic()) if m.poses else None, qos_profile_sensor_data)
        self.create_timer(0.05, self.tick)
    def odom(self, k, m):
        a = self.st[k]; x, y = m.pose.pose.position.x, m.pose.pose.position.y
        s, e = proj(x, y)
        if a['s_prev'] is not None and s - a['s_prev'] < -L/2: a['laps'] += 1
        a['s_prev'] = s; a['s'] = s + a['laps']*L; a['x'], a['y'], a['e'] = x, y, e
        a['vel'] = m.twist.twist.linear.x; q=m.pose.pose.orientation; a['yaw']=float(np.arctan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z)))
    def coll(self, k, m):
        a = self.st[k]
        if m.data and not a['coll_prev']: a['coll'] += 1; self.get_logger().warn(f'{k} COLLISION at t={time.monotonic()-(self.t0 or 0):.1f}')
        a['coll_prev'] = m.data
    def tick(self):
        e, o1, o2 = self.st['ego'], self.st['opp'], self.st['opp2']
        if e['s'] is None or o1['s'] is None or o2['s'] is None or not self.drive_t: return
        if self.t0 is None: self.t0 = time.monotonic(); self.s0 = (e['s'], o1['s'], o2['s'])
        t = time.monotonic() - self.t0
        rel = [o1['s'] - self.s0[1] + (self.s0[1] - self.s0[0]), o2['s'] - self.s0[2] + (self.s0[2] - self.s0[0])]
        d = [float(np.hypot(e['x']-o['x'], e['y']-o['y'])) for o in (o1, o2)]
        o = (o1, o2)[int(np.argmin(d))]
        self.rows.append([t, e['s']-self.s0[0], max(rel), e['vel'], o['vel'],
                          min(d), wall(e['x'], e['y']), e['e'], e['coll'], o1['coll'] + o2['coll'], e['x'], e['y'], e.get('yaw',0.0), o['x'], o['y']])
        if t > DURATION: self.finish(); raise SystemExit
    def finish(self):
        r = np.array(self.rows); np.savetxt(OUT + '/log.csv', r, delimiter=',', fmt='%.3f',
            header='t,ego_s,opp_s,ego_v,opp_v,center_dist,ego_wall,ego_raceline_err,ego_coll,opp_coll,ego_x,ego_y,ego_yaw,opp_x,opp_y', comments='')
        gap = r[:, 2] - r[:, 1]  # >0 opponent ahead
        sign = np.sign(gap); overtakes = int(np.sum((sign[:-1] > 0) & (sign[1:] < 0))); re_passed = int(np.sum((sign[:-1] < 0) & (sign[1:] > 0)))
        dt = np.diff(self.drive_t); dt = dt[dt < 1.0]
        first_pass = float(r[np.argmax(gap < 0), 0]) if (gap < 0).any() else None
        summ = dict(duration_s=float(r[-1, 0]), ego_dist_m=float(r[-1, 1]), opp_dist_m=float(r[-1, 2] - r[0, 2]),
                    ego_laps=float(r[-1, 1] / L), ego_avg_speed=float(r[-1, 1] / r[-1, 0]), ego_vmax=float(r[:, 3].max()),
                    final_gap_m=float(-gap[-1]), overtakes=overtakes, repassed_by_opp=re_passed, first_overtake_t=first_pass,
                    min_center_dist_m=float(r[:, 5].min()), ego_min_wall_m=float(r[:, 6].min()),
                    ego_raceline_err_mean=float(r[:, 7].mean()), ego_raceline_err_max=float(r[:, 7].max()),
                    ego_collisions=int(r[-1, 8]), opp_collisions=int(r[-1, 9]),
                    drive_hz=float(1/np.mean(dt)) if len(dt) else 0, drive_period_p95_ms=float(np.percentile(dt, 95)*1000) if len(dt) else 0,
                    pred_path_hz=float(len(self.pred_t)/r[-1, 0]), track_len_m=float(L))
        json.dump(summ, open(OUT + '/summary.json', 'w'), indent=1); print(json.dumps(summ, indent=1))
rclpy.init(); n = Mon()
try: rclpy.spin(n)
except SystemExit: pass
