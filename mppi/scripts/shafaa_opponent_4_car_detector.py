#!/usr/bin/env python3
"""ROS adapter for the three-opponent Python LiDAR detector."""
import math
import numpy as np
from shafaa_opponent_detection import Candidate, Track, ThreeOpponentDetector
from shafaa_perception_utils import PoseHistory, scan_times
from rclpy.time import Time

import os
import time
import rclpy
from rclpy.node import Node
from rclpy.clock import Clock, ClockType
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Pose, PoseArray, Point, Quaternion
from nav_msgs.msg import Odometry, OccupancyGrid
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float32MultiArray
from visualization_msgs.msg import Marker, MarkerArray


def yaw_to_quaternion(yaw):
    return Quaternion(z=math.sin(yaw/2), w=math.cos(yaw/2))


class OpponentLidarDetectorNode(Node, ThreeOpponentDetector):
    def __init__(self):
        Node.__init__(self, 'opponent_lidar_detector_node')
        defaults = dict(scan_topic='/scan', ego_odom_topic='/ego_racecar/odom',
            map_topic='/map', detected_odom_topic='/opponent/detection_odom',
            detector_marker_topic='/opponent/detection_markers',
            detector_debug_topic='/opponent/detection_debug',
            multi_detection_topic='/opponents/detections',
            waypoint_path='waypoints/old/lev_testing/lev_blocked.csv',
            waypoint_path_absolute=False, reverse_waypoints=False,
            frame_id='map', base_frame_id='ego_racecar/base_link')
        for name, default in defaults.items():
            setattr(self, name, self.declare_parameter(name, default).value)
        self.tracks = [Track() for _ in range(3)]
        self.have_ego = self.map_received = False
        self.ego_x = self.ego_y = self.ego_yaw = 0.0
        self.resolution = 0.0
        self.blocked = np.empty((0,0), dtype=bool)
        self.mask_settings = None
        self.scan_skip_counter = 0
        self.pose_history = PoseHistory()
        self.last_processed_scan_time = -1.0
        self.last_detection_time = None
        self.last_detection_s = 0.0
        self.refresh_live_params()
        self.load_waypoints()
        sensor = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        map_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.scan_sub = self.create_subscription(LaserScan, self.scan_topic, self.scan_callback, sensor)
        self.ego_sub = self.create_subscription(Odometry, self.ego_odom_topic, self.ego_odom_callback, sensor)
        self.map_sub = self.create_subscription(OccupancyGrid, self.map_topic, self.map_callback, map_qos)
        self.detection_pub = self.create_publisher(Odometry, self.detected_odom_topic, sensor)
        self.marker_pub = self.create_publisher(MarkerArray, self.detector_marker_topic, sensor)
        self.debug_pub = self.create_publisher(Float32MultiArray, self.detector_debug_topic, sensor)
        self.multi_pub = self.create_publisher(PoseArray, self.multi_detection_topic, sensor)
        self.track_pubs = [self.create_publisher(Odometry, f'/opponents/detection_odom_{i}', sensor) for i in range(3)]
        self.params_timer = self.create_timer(0.5, self.on_params_timer, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.get_logger().info(f'Opponent LiDAR detector ready: scan={self.scan_topic} ego={self.ego_odom_topic} map={self.map_topic} waypoints={len(self.raceline)}')

    def param(self, name, default):
        if not self.has_parameter(name):
            self.declare_parameter(name, default)
        return self.get_parameter(name).value

    def refresh_live_params(self):
        self.scan_stamp_at_end = bool(self.param('scan_stamp_at_end', False))
        self.beam_time_offset = float(self.param('beam_time_offset', 0.0))
        self.motion_compensate_scan = bool(self.param('motion_compensate_scan', True))
        self.require_matching_frames = bool(self.param('require_matching_frames', True))
        self.pose_history.seconds = max(0.5, float(self.param('pose_history_seconds', 3.0)))
        self.pose_history.max_time_error = min(1.0, max(
            0.001, float(self.param('max_pose_time_error', 0.1))))
        self.laser_x_offset = self.param("laser_x_offset", 0.0)
        self.laser_y_offset = self.param("laser_y_offset", 0.0)
        self.laser_yaw_offset = self.param("laser_yaw_offset", 0.0)
        self.opponent_length = max(0.05, self.param("opponent_length", 0.58))
        self.opponent_width = max(0.05, self.param("opponent_width", 0.31))
        self.max_center_correction = max(0.0, self.param("max_center_correction", 0.35))
        self.min_range = max(0.0, self.param("min_range", 0.15))
        self.max_range = max(self.min_range, self.param("max_range", 8.0))
        self.min_detection_range = max(0.0, self.param("min_detection_range", 0.35))
        self.max_detection_range = max(self.min_detection_range, self.param("max_detection_range", 6.0))
        self.front_fov_only = self.param("front_fov_only", False)
        self.min_base_x = self.param("min_base_x", -0.5)
        self.require_static_map = self.param("require_static_map", True)
        self.occupied_threshold = max(0, min(100, int(self.param("occupied_threshold", 50))))
        self.wall_inflation_radius = max(0.0, self.param("wall_inflation_radius", 0.18))
        self.treat_unknown_as_static = self.param("treat_unknown_as_static", True)
        self.cluster_tolerance = max(0.01, self.param("cluster_tolerance", 0.18))
        self.min_cluster_points = max(1, int(self.param("min_cluster_points", 4)))
        self.max_cluster_points = max(self.min_cluster_points, int(self.param("max_cluster_points", 80)))
        self.min_cluster_extent = max(0.0, self.param("min_cluster_extent", 0.08))
        self.max_cluster_extent = max(self.min_cluster_extent, self.param("max_cluster_extent", 0.9))
        self.max_raceline_projection_dist = max(0.0, self.param("max_raceline_projection_dist", 1.2))
        self.max_candidate_jump = max(0.0, self.param("max_candidate_jump", 1.5))
        self.continuity_gate_timeout = max(0.0, self.param("continuity_gate_timeout", 0.4))
        self.continuity_weight = max(0.0, self.param("continuity_weight", 2.0))
        self.projection_weight = max(0.0, self.param("projection_weight", 1.0))
        self.range_weight = max(0.0, self.param("range_weight", 0.2))
        self.max_detection_speed = max(0.1, self.param("max_detection_speed", 12.0))
        self.detection_publish_rate_hz = max(1.0, self.param("detection_publish_rate_hz", 20.0))
        self.scan_throttle_n = max(1, int(self.param("scan_throttle_n", 2)))
        self.track_match_distance = max(0.05, self.param("track_match_distance", 0.75))
        self.track_timeout = max(0.05, self.param("track_timeout", 0.8))
        self.track_dedup_distance = max(0.01, self.param("track_dedup_distance", 0.32))
        self.track_min_hits = max(1, int(self.param("track_min_hits", 2)))

    def load_waypoints(self):
        path = self.waypoint_path
        if path and not self.waypoint_path_absolute and not os.path.isabs(path):
            path = os.path.join(get_package_share_directory('mppi_bringup'), path)
        rows = []
        try:
            with open(path) as f:
                for line in f:
                    if not line.strip() or line.startswith('#'): continue
                    try: rows.append([float(v) for v in line.split(';')[:4]]) if len(line.split(';')) >= 4 else None
                    except ValueError: continue
        except OSError as e:
            self.get_logger().warning(str(e))
        if len(rows) < 2: rows = []
        arr = np.asarray(rows).reshape(-1,4)
        self.raceline = arr[:,1:3]
        self.raceline_s = arr[:,0]
        if self.reverse_waypoints and len(arr):
            self.raceline = self.raceline[::-1]
            self.raceline_s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(self.raceline,axis=0),axis=1))]
        self.track_length = float(self.raceline_s[-1] + np.linalg.norm(self.raceline[0]-self.raceline[-1])) if len(arr) else 0.
        if self.track_length <= 0: self.raceline = np.empty((0,2))

    def on_params_timer(self):
        self.refresh_live_params()
        if self.map_received and (self.blocked.size == 0 or self.mask_settings != self.current_mask_settings()):
            self.rebuild_inflated_map()

    def current_mask_settings(self):
        return (math.ceil(self.wall_inflation_radius/self.resolution) if self.resolution > 0 else 0,
                self.occupied_threshold, self.treat_unknown_as_static)

    def rebuild_inflated_map(self):
        self.blocked = self.make_inflated_wall_mask() if self.resolution > 0 and self.grid.size else np.empty((0,0),dtype=bool)
        self.mask_settings = self.current_mask_settings()
        self.get_logger().info(f'Inflated static-map mask rebuilt: {self.blocked.shape}')

    def map_callback(self, msg):
        if (self.require_matching_frames and msg.header.frame_id
                and msg.header.frame_id.lstrip('/') != self.frame_id.lstrip('/')):
            self.map_received = False
            self.blocked = np.empty((0, 0), dtype=bool)
            self.get_logger().error('Map frame differs from detector frame; refusing detections.')
            return
        if (not math.isfinite(msg.info.resolution) or msg.info.resolution <= 0
                or msg.info.width <= 0 or msg.info.height <= 0
                or len(msg.data) != msg.info.width * msg.info.height):
            self.map_received = False
            self.blocked = np.empty((0, 0), dtype=bool)
            self.get_logger().error('Invalid occupancy map; refusing detections.')
            return
        self.grid = np.asarray(msg.data).reshape(msg.info.height,msg.info.width)
        self.resolution = msg.info.resolution
        self.origin = np.array([msg.info.origin.position.x,msg.info.origin.position.y])
        q = msg.info.origin.orientation
        self.origin_yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
        self.map_received = True
        self.rebuild_inflated_map()

    def ego_odom_callback(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
        if (self.require_matching_frames and msg.header.frame_id
                and msg.header.frame_id.lstrip('/') != self.frame_id.lstrip('/')):
            self.have_ego = False
            self.pose_history.poses.clear()
            self.get_logger().error('Odometry frame differs from detector frame; refusing detections.')
            return
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.pose_history.poses and t < self.pose_history.poses[-1][0] - 0.5:
            self.pose_history.poses.clear()
            self.tracks = [Track() for _ in range(3)]
            self.last_processed_scan_time = -1.0
            self.last_detection_time = None
        if not self.pose_history.append(t, p.x, p.y, yaw):
            self.get_logger().warning('Ignoring invalid or out-of-order ego odometry.',
                                      throttle_duration_sec=1.)
            return
        self.have_ego = True
        self.ego_x,self.ego_y,self.ego_yaw = p.x,p.y,yaw

    def unwrap_s(self, s, ref):
        if self.track_length <= 0: return s
        while s-ref > self.track_length/2: s -= self.track_length
        while s-ref < -self.track_length/2: s += self.track_length
        return s

    def make_pose(self,c):
        pose = Pose()
        pose.position.x,pose.position.y = c.x,c.y
        pose.orientation = yaw_to_quaternion(c.yaw)
        return pose

    def make_odom(self,c,stamp,child,speed):
        msg = Odometry()
        msg.header.stamp, msg.header.frame_id = stamp,self.frame_id
        msg.child_frame_id = child
        msg.pose.pose = self.make_pose(c)
        msg.twist.twist.linear.x = float(speed)
        return msg

    def publish_multi_detections(self,stamp):
        poses = PoseArray()
        poses.header.stamp,poses.header.frame_id = stamp,self.frame_id
        for i,t in self.confirmed_observations().items():
            c = t.candidate
            poses.poses.append(self.make_pose(c))
            speed = t.vx*math.cos(c.yaw)+t.vy*math.sin(c.yaw)
            self.track_pubs[i].publish(self.make_odom(c,stamp,f'opponent_detection_{i}',speed))
        self.multi_pub.publish(poses)

    def publish_markers(self,points,stamp):
        markers = MarkerArray()
        clear = Marker(action=Marker.DELETEALL)
        markers.markers.append(clear)
        def marker(i,kind):
            m = Marker(id=i,type=kind,action=Marker.ADD,ns='opponent_lidar_detection')
            m.header.stamp,m.header.frame_id = stamp,self.frame_id
            return m
        dyn = marker(0,Marker.SPHERE_LIST)
        dyn.scale.x = dyn.scale.y = dyn.scale.z = 0.06
        dyn.color.r,dyn.color.g,dyn.color.b,dyn.color.a = 1.,.1,.1,.75
        dyn.points = [Point(x=float(p[0]),y=float(p[1]),z=.08) for p in points]
        markers.markers.append(dyn)
        for i,t in self.confirmed_observations().items():
            c = t.candidate
            m = marker(1+2*i,Marker.ARROW)
            m.pose = self.make_pose(c); m.pose.position.z = .2
            m.scale.x,m.scale.y,m.scale.z = self.opponent_length,self.opponent_width,.12
            m.color.r,m.color.g,m.color.b,m.color.a = .1,1.,.25,.9
            markers.markers.append(m)
            m = marker(2+2*i,Marker.TEXT_VIEW_FACING)
            m.pose.position.x,m.pose.position.y,m.pose.position.z = c.x,c.y,.65
            m.scale.z = .2
            m.color.r=m.color.g=m.color.b=1.; m.color.a=.95
            m.text = f'opponent {i} score={c.score:.2f} d={c.distance_from_raceline:.2f}'
            markers.markers.append(m)
        self.marker_pub.publish(markers)

    def scan_callback(self,msg):
        self.scan_skip_counter += 1
        if self.scan_skip_counter % self.scan_throttle_n: return
        start = time.monotonic()
        if not self.have_ego or (self.require_static_map and not self.map_received):
            self.get_logger().warning('Waiting for ego odom or static map.', throttle_duration_sec=1.)
            return
        header_time = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if header_time <= self.last_processed_scan_time:
            self.get_logger().warning('Ignoring out-of-order LiDAR scan.', throttle_duration_sec=1.)
            return
        try:
            first, now, last = scan_times(header_time, len(msg.ranges), msg.time_increment,
                                         self.scan_stamp_at_end, self.beam_time_offset)
            center_pose = self.pose_history.at(now)
            beam_poses = center_pose
            if self.motion_compensate_scan and last > first:
                self.pose_history.at(first)
                self.pose_history.at(last)
                # Interpolate all beams together: rebuilding/searching the
                # history separately for every ray is expensive on the Jetson.
                history = np.asarray(self.pose_history.poses)
                times = first + np.arange(len(msg.ranges)) * msg.time_increment
                beam_poses = np.array([
                    np.interp(times, history[:, 0], history[:, 1]),
                    np.interp(times, history[:, 0], history[:, 2]),
                    np.interp(times, history[:, 0], np.unwrap(history[:, 3])),
                ])
        except ValueError as exc:
            self.get_logger().warning(f'Skipping LiDAR scan: {exc}', throttle_duration_sec=1.)
            return
        self.last_processed_scan_time = header_time
        self.ego_x, self.ego_y, self.ego_yaw = center_pose
        # Track and publish at the time represented by the deskewed cloud.
        stamp = Time(nanoseconds=round(now * 1e9)).to_msg()
        points = self.scan_to_dynamic_points(msg.ranges, msg.angle_min, msg.angle_increment,
                                              *beam_poses, msg.range_max, msg.range_min)
        clusters = self.cluster_points(points)
        candidates = self.collect_candidates(clusters,(self.ego_x,self.ego_y))
        self.update_tracks(candidates,now)
        selected = min((t.candidate for t in self.confirmed_observations().values()),key=lambda c:c.score,default=None)
        speed = 0.
        if selected is not None:
            dt = now-self.last_detection_time if self.last_detection_time is not None else 0.
            s = self.unwrap_s(selected.s,self.last_detection_s) if self.last_detection_time is not None else selected.s
            if dt > .001: speed = min(self.max_detection_speed,max(0.,(s-self.last_detection_s)/dt))
            if self.last_detection_time is None or dt >= 1/self.detection_publish_rate_hz:
                self.detection_pub.publish(self.make_odom(selected,stamp,'opponent_lidar_detection',speed))
                self.last_detection_time,self.last_detection_s = now,s
        self.publish_multi_detections(stamp)
        self.publish_markers(points,stamp)
        values = [selected.score,selected.range_from_ego,selected.distance_from_raceline,selected.correction_norm,selected.extent_along_track,selected.extent_across_track] if selected else [-1.]*6
        self.debug_pub.publish(Float32MultiArray(data=[float(v) for v in [len(points),len(clusters),*values,speed,self.map_received]]))
        self.get_logger().info(f'scanCallback {(time.monotonic()-start)*1000:.2f} ms | dyn_pts={len(points)} clusters={len(clusters)} | {self.tally} best_proj_d={self.best_proj if math.isfinite(self.best_proj) else -1:.2f} (thresh={self.max_raceline_projection_dist:.2f})', throttle_duration_sec=2.)


def main():
    rclpy.init()
    node = OpponentLidarDetectorNode()
    try: rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
