#!/usr/bin/env python3
"""Test opponent: pure pursuit on the raceline shifted sideways by A*sin(2*pi*(t - T0)/PERIOD).
usage: opp_weave.py CSV SPEED AMP PERIOD   (T0 from env WEAVE_T0, shared with oracle_pred.py)"""
import os, sys, time, numpy as np, rclpy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import opp_motion
from rclpy.node import Node
from nav_msgs.msg import Odometry
from ackermann_msgs.msg import AckermannDriveStamped
CSV, SPEED, AMP, PERIOD = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
T0 = float(os.environ.get('WEAVE_T0', time.time()))
LOOKAHEAD, WB = 1.0, 0.33
w = np.loadtxt(CSV, delimiter=';', comments='#'); XY = w[:, 1:3]; TH = w[:, 3]
NRM = np.stack([-np.sin(TH), np.cos(TH)], 1)          # left normal of the raceline
def offset(t): return float(opp_motion.offset(t))
class Weave(Node):
    def __init__(self):
        super().__init__('opp_weave' + os.environ.get('OPP_TAG', ''))
        self.pub = self.create_publisher(AckermannDriveStamped, os.environ.get('OPP_DRIVE', '/opp_drive'), 1)
        self.create_subscription(Odometry, os.environ.get('OPP_ODOM', '/opp_racecar/odom'), self.cb, 1)
    def cb(self, m):
        p = m.pose.pose; x, y = p.position.x, p.position.y
        yaw = np.arctan2(2 * (p.orientation.w * p.orientation.z), 1 - 2 * p.orientation.z ** 2)
        n = len(XY); i = int(np.argmin(np.hypot(*(XY - [x, y]).T))); j = i
        while np.hypot(*(XY[j % n] - [x, y])) < LOOKAHEAD: j += 1
        g = XY[j % n] + NRM[j % n] * offset(time.time() + LOOKAHEAD / max(SPEED, 0.1))
        ly = -np.sin(yaw) * (g[0] - x) + np.cos(yaw) * (g[1] - y)
        L2 = (g[0] - x) ** 2 + (g[1] - y) ** 2
        d = AckermannDriveStamped(); d.drive.speed = float(opp_motion.speed(time.time(), SPEED))
        d.drive.steering_angle = float(np.clip(np.arctan(2 * WB * ly / max(L2, 0.25)), -0.4189, 0.4189))
        self.pub.publish(d)
rclpy.init(); rclpy.spin(Weave())
