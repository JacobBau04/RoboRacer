#!/usr/bin/env python3
"""Pure pursuit opponent on the lev_blocked raceline at constant speed."""
import sys, numpy as np, rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from ackermann_msgs.msg import AckermannDriveStamped
CSV, SPEED, LOOKAHEAD, WB = sys.argv[1], float(sys.argv[2]), 1.0, 0.33
class PP(Node):
    def __init__(self):
        super().__init__('opp_pure_pursuit')
        w = np.loadtxt(CSV, delimiter=';', comments='#'); self.xy = w[:, 1:3]
        self.pub = self.create_publisher(AckermannDriveStamped, '/opp_drive', 1)
        self.create_subscription(Odometry, '/opp_racecar/odom', self.cb, 1)
    def cb(self, m):
        p = m.pose.pose; x, y = p.position.x, p.position.y
        yaw = np.arctan2(2*(p.orientation.w*p.orientation.z), 1-2*p.orientation.z**2)
        i = int(np.argmin(np.hypot(*(self.xy - [x, y]).T))); n = len(self.xy)
        j = i
        while np.hypot(*(self.xy[j % n] - [x, y])) < LOOKAHEAD: j += 1
        gx, gy = self.xy[j % n]
        ly = -np.sin(yaw)*(gx-x) + np.cos(yaw)*(gy-y)
        steer = np.clip(np.arctan(2*WB*ly/LOOKAHEAD**2), -0.4189, 0.4189)
        d = AckermannDriveStamped(); d.drive.speed = SPEED; d.drive.steering_angle = float(steer)
        self.pub.publish(d)
rclpy.init(); rclpy.spin(PP())
