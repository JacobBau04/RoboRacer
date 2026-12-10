#!/usr/bin/env python3
"""EVENT-SCENARIO VERSION: constant-velocity prediction (current speed + current lateral offset).
Test-only: ground-truth opponent prediction for the sim.
The sim opponent (opp_pp.py) follows the raceline at constant speed, so its future is
known exactly: advance its arc length by v*k*DT along the raceline. Publishes the same
topic/format as opponent_predictor_node: poses[0] = now, poses[k] = k*DT ahead."""
import os, sys, time, numpy as np, rclpy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import opp_motion_x as opp_motion
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped
CSV, H, DT = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 20, 0.1
w = np.loadtxt(CSV, delimiter=';', comments='#'); XY = w[:, 1:3]
seg = np.hypot(*np.diff(np.vstack((XY, XY[:1])), axis=0).T); S = np.concatenate(([0], np.cumsum(seg)))
L = S[-1]; XYc = np.vstack((XY, XY[:1]))
TH = w[:, 3]; THc = np.concatenate((TH, TH[:1]))
AMP = float(os.environ.get('WEAVE_AMP', 0)); PERIOD = float(os.environ.get('WEAVE_PERIOD', 4)); T0 = float(os.environ.get('WEAVE_T0', 0))
def normal_at(s):
    s = s % L; th = np.interp(s, S, np.unwrap(THc)); return np.stack([-np.sin(th), np.cos(th)], -1)
def at(s):
    s = s % L
    return np.stack([np.interp(s, S, XYc[:, 0]), np.interp(s, S, XYc[:, 1])], -1)
class Oracle(Node):
    def __init__(self):
        super().__init__('opponent_oracle')
        self.pub = self.create_publisher(Path, '/opponent/predicted_path', qos_profile_sensor_data)
        self.create_subscription(Odometry, '/opp_racecar/odom', self.cb, 10)
    def cb(self, m):
        x, y, v = m.pose.pose.position.x, m.pose.pose.position.y, max(m.twist.twist.linear.x, 0.0)
        i = int(np.argmin(np.hypot(*(XY - [x, y]).T)))
        s0 = S[i]
        off = np.array([x, y]) - XY[i]          # current offset from raceline, decays as PP converges
        ss = s0 + v * DT * np.arange(H + 1)
        if True:   # EVENT scenarios: constant-velocity prediction, no knowledge of future brakes / lane jumps
            d = float(off @ normal_at(s0))          # current signed lateral offset, held
            pts = at(ss) + normal_at(ss) * d
        elif opp_motion.MODE in ('weave', 'random'):   # known future offset (and speed for 'random')
            tt = time.time() + DT * np.arange(H + 1)
            if opp_motion.MODE == 'random':
                ss = s0 + np.concatenate(([0.0], np.cumsum(opp_motion.speed(tt[:-1], float(os.environ.get('OPP_BASE_V', 1.0))) * DT)))
            pts = at(ss) + normal_at(ss) * np.asarray(opp_motion.offset(tt))[:, None]
        else:
            pts = at(ss) + off * np.exp(-np.arange(H + 1) * DT / 0.5)[:, None]
        pts[0] = [x, y]
        p = Path(); p.header.stamp = self.get_clock().now().to_msg(); p.header.frame_id = 'map'
        for px, py in pts:
            ps = PoseStamped(); ps.header = p.header; ps.pose.position.x = float(px); ps.pose.position.y = float(py)
            ps.pose.orientation.w = 1.0; p.poses.append(ps)
        self.pub.publish(p)
rclpy.init(); rclpy.spin(Oracle())
