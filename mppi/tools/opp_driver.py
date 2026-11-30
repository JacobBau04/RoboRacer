#!/usr/bin/env python3
"""Opponent driver for tests: pure pursuit along a raceline at a constant speed.
It waits (speed 0) until the ego car's first /drive command, so every test starts with the same gap.

    python3 opp_driver.py --speed 1.85
    python3 opp_driver.py --speed 1.85 --csv <raceline.csv>   # any ';' raceline with x, y in columns 1, 2

Adapted from ~/mppi_night/tools/opp_driver.py (FRENET_PLAN.md test procedure). It drives /opp_racecar.
"""
import argparse
import math

import numpy as np
import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node

DEFAULT_CSV = ('/home/roboracer/sim_ws/install/mppi_bringup/share/mppi_bringup/waypoints/old/'
               'lev_testing/lev_blocked.csv')
WB = 0.33


class Driver(Node):
    def __init__(self, a):
        super().__init__('test_opp_driver')
        wp = np.loadtxt(a.csv, delimiter=';', comments='#')
        self.xy = wp[:, 1:3]
        self.speed = a.speed
        self.lookahead = max(0.8, 0.45 + 0.35 * a.speed)
        self.go = False
        self.pub = self.create_publisher(AckermannDriveStamped, a.drive, 10)
        self.create_subscription(Odometry, f'{a.ns}/odom', self.odom, 10)
        self.create_subscription(AckermannDriveStamped, '/drive', self.ego, 10)
        self.get_logger().info(f'driving {a.ns} at {a.speed} m/s on {a.csv}')

    def ego(self, _):
        self.go = True

    def odom(self, m):
        p = m.pose.pose.position
        q = m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        pos = np.array([p.x, p.y])
        n = len(self.xy)
        i0 = int(np.argmin(np.linalg.norm(self.xy - pos, axis=1)))
        idx = (i0 + np.arange(1, n)) % n
        d = np.linalg.norm(self.xy[idx] - pos, axis=1)
        far = np.nonzero(d >= self.lookahead)[0]
        goal = self.xy[idx[far[0]]] if len(far) else self.xy[idx[-1]]
        dx, dy = goal - pos
        ly = -math.sin(yaw) * dx + math.cos(yaw) * dy           # goal's sideways offset in the car frame
        steer = math.atan2(2 * WB * ly, max(self.lookahead, 1e-3) ** 2)
        msg = AckermannDriveStamped()
        msg.drive.speed = float(self.speed if self.go else 0.0)
        msg.drive.steering_angle = float(np.clip(steer, -0.4189, 0.4189))
        self.pub.publish(msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--speed', type=float, default=1.85)
    ap.add_argument('--csv', default=DEFAULT_CSV)
    ap.add_argument('--ns', default='/opp_racecar')
    ap.add_argument('--drive', default='/opp_drive')
    a = ap.parse_args()
    rclpy.init()
    node = Driver(a)
    try:
        rclpy.spin(node)
    except Exception:
        pass


if __name__ == '__main__':
    main()
