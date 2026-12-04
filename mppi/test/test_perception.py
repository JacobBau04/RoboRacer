"""Offline regression tests: python -m unittest discover -s mppi/test -v.

ROS message/Node doubles exercise the actual callbacks, but do not replace a
colcon build, ROS transport tests, or replay of a real-car recording.
"""
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from opponent_detection import Candidate
from perception_utils import PoseHistory, scan_times
from ros_stubs import Node, Odometry, PathMsg, Point, Quaternion, Time, load_ros_script

CONFIG = Path(__file__).resolve().parents[1] / 'config' / 'mppi_params.yaml'  # the car's config
DETECTOR = load_ros_script('opponent_4_car_detector')
PREDICTOR = load_ros_script('opponent_predictor_node')


class TimingTests(unittest.TestCase):
    def test_first_and_last_beam_conventions_agree(self):
        np.testing.assert_allclose(scan_times(10.0, 101, 0.001), (10, 10.05, 10.1))
        np.testing.assert_allclose(scan_times(10.1, 101, 0.001, True), (10, 10.05, 10.1))

    def test_offset_and_zero_increment(self):
        np.testing.assert_allclose(scan_times(10, 101, 0.001, True, 0.04), (9.94, 9.99, 10.04))
        self.assertEqual(scan_times(10, 100, 0, True), (10, 10, 10))
        self.assertEqual(scan_times(10, 0, 0), (10, 10, 10))

    def test_bad_timing_is_rejected(self):
        for args in ((0, 100, .001), (10, 100, -.001), (10, 100, math.nan),
                     (10, 100, .01), (math.nan, 100, 0), (10, 1, 0, False, math.inf)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                scan_times(*args)

    def test_pose_interpolation_across_yaw_wrap(self):
        h = PoseHistory(max_time_error=.01)
        h.append(10, 0, 0, math.radians(179))
        h.append(11, 2, 4, math.radians(-179))
        x, y, yaw = h.at(10.5)
        self.assertEqual((x, y), (1, 2))
        self.assertAlmostEqual(abs(yaw), math.pi)
        self.assertFalse(h.append(10.5, 0, 0, 0))
        self.assertFalse(h.append(12, math.nan, 0, 0))
        self.assertEqual(h.at(11.005), h.poses[-1][1:])
        for stamp in (9.9, 11.1):
            with self.assertRaises(ValueError):
                h.at(stamp)


class CallbackTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        csv = Path(self.tmp.name) / 'line.csv'
        csv.write_text('0;0;0;0;0;2\n20;20;0;0;0;2\n30;20;10;3.14159;0;2\n50;0;10;3.14159;0;2\n')
        Node.overrides = {'waypoint_path': str(csv), 'waypoint_path_absolute': True,
                          'scan_throttle_n': 1, 'scan_stamp_at_end': True,
                          'max_cluster_points': 600, 'track_min_hits': 2,
                          'config_file': str(CONFIG)}  # static_hold_* (CHANGES_12_4.md)
        self.addCleanup(setattr, Node, 'overrides', {})

    def detector(self):
        d = DETECTOR.OpponentLidarDetectorNode()
        d.map_callback(NS(header=NS(frame_id='/map'), data=[0] * 2400,
                          info=NS(height=40, width=60, resolution=.1,
                                  origin=NS(position=Point(-1, -2), orientation=Quaternion()))))
        return d

    @staticmethod
    def odom(t, x=0, y=0, speed=0, frame='map'):
        m = Odometry()
        m.header.frame_id, m.header.stamp = frame, Time(round(t * 1e9)).to_msg()
        m.pose.pose.position.x, m.pose.pose.position.y = x, y
        m.twist.twist.linear.x = speed
        return m

    @staticmethod
    def scan(t, ranges=None, increment=.001):
        return NS(header=NS(stamp=Time(round(t * 1e9)).to_msg(), frame_id='laser'),
                  ranges=[2.0] * 21 if ranges is None else ranges,
                  angle_min=.1, angle_increment=.005, time_increment=increment,
                  range_min=.05, range_max=10.0)

    def test_detection_to_all_predictor_outputs(self):
        d = self.detector()
        for t in (10.0, 10.1):
            # End-stamped scan lies wholly within the odometry history.
            d.ego_odom_callback(self.odom(t-.03, frame='/map'))
            d.ego_odom_callback(self.odom(t, frame='/map'))
            d.scan_callback(self.scan(t))
        self.assertEqual(d.track_pubs[0].topic, '/opponents/detection_odom_0')
        detection = d.track_pubs[0].messages[-1]
        self.assertIsInstance(detection, Odometry)
        self.assertEqual(detection.header.frame_id, 'map')
        self.assertAlmostEqual(detection.header.stamp.sec + detection.header.stamp.nanosec*1e-9, 10.09)
        for i, cls in enumerate((PREDICTOR.OpponentPredictorNode0,
                                 PREDICTOR.OpponentPredictorNode1,
                                 PREDICTOR.OpponentPredictorNode2)):
            p = cls()
            p.now_seconds = 10.1
            p.odom_callback(detection)
            p.timer_callback()
            self.assertEqual(p.input_odom_topic, f'/opponents/detection_odom_{i}')
            self.assertEqual(p.path_pub.topic, f'/opponents/predicted_path_{i}')
            path = p.path_pub.messages[-1]
            self.assertIsInstance(path, PathMsg)
            self.assertEqual(path.header.frame_id, 'map')
            self.assertEqual(len(path.poses), 21)  # current + 20 future points
            xy = [(ps.pose.position.x, ps.pose.position.y) for ps in path.poses]
            np.testing.assert_allclose(xy, np.tile(xy[0], (21, 1)), atol=1e-12)
            self.assertGreater(xy[0][1], .1)  # stationary object stays off the line

    def test_stale_odometry_and_invalid_scan_do_not_publish(self):
        d = self.detector()
        d.ego_odom_callback(self.odom(9.0))
        d.scan_callback(self.scan(10.0))
        self.assertFalse(d.multi_pub.messages)
        d.ego_odom_callback(self.odom(10.0))
        d.scan_callback(self.scan(0.0))
        d.scan_callback(self.scan(10.0, increment=math.nan))
        self.assertFalse(d.multi_pub.messages)

    def test_three_tracks_keep_distinct_odom_topics(self):
        d = self.detector()
        candidates = [Candidate(x=x, y=.3, yaw=0, s=x, score=x,
                                distance_from_raceline=.3, range_from_ego=x,
                                extent_along_track=.3, extent_across_track=.3)
                      for x in (2., 3., 4.)]
        d.update_tracks(candidates, 10.0)
        d.publish_multi_detections(Time(round(10.0e9)).to_msg())
        self.assertFalse(any(p.messages for p in d.track_pubs))
        d.update_tracks(candidates, 10.1)
        d.publish_multi_detections(Time(round(10.1e9)).to_msg())
        self.assertEqual(len(d.multi_pub.messages[-1].poses), 3)
        for i, pub in enumerate(d.track_pubs):
            self.assertEqual(pub.topic, f'/opponents/detection_odom_{i}')
            self.assertEqual(pub.messages[-1].pose.pose.position.x, 2.+i)
        d.update_tracks([], 10.2)
        d.publish_multi_detections(Time(round(10.2e9)).to_msg())
        self.assertEqual(d.multi_pub.messages[-1].poses, [])
        self.assertTrue(all(len(p.messages) == 1 for p in d.track_pubs))

    def test_no_partial_cloud_when_scan_start_has_no_odometry(self):
        d = self.detector()
        d.pose_history.max_time_error = .001
        d.ego_odom_callback(self.odom(10.0))
        d.scan_callback(self.scan(10.0))
        self.assertFalse(d.multi_pub.messages)

    def test_motion_compensation_keeps_a_wall_in_place(self):
        d = self.detector()
        d.wall_inflation_radius = 0.0
        # Wall cell x=[2, 2.1); use its interior to avoid pixel-boundary
        # roundoff. Car moves +0.2 m during the 0.02 s sweep.
        d.grid[:, 30] = 100
        d.rebuild_inflated_map()
        d.ego_odom_callback(self.odom(9.98, x=0.0))
        d.ego_odom_callback(self.odom(10.0, x=.2))
        angles = .1 + np.arange(21) * .005
        ranges = (2.05 - np.linspace(0, .2, 21)) / np.cos(angles)
        d.scan_callback(self.scan(10.0, ranges=ranges))
        self.assertEqual(d.debug_pub.messages[-1].data[0], 0.0)

    def test_map_rotation_and_negative_boundary(self):
        d = self.detector()
        d.origin, d.origin_yaw, d.resolution = np.array([0., 0.]), math.pi/2, 1.0
        d.blocked = np.zeros((3, 3), dtype=bool)
        d.blocked[0, 1] = True
        self.assertTrue(d.is_static_wall((-.5, 1.5)))
        d.origin_yaw = 0.0
        self.assertTrue(d.is_static_wall((-.01, .5)))
        self.assertFalse(d.is_static_wall((.1, .5)))

    def test_frame_mismatch_blocks_scans(self):
        d = self.detector()
        d.ego_odom_callback(self.odom(10.0, frame='odom'))
        d.scan_callback(self.scan(10.0))
        self.assertFalse(d.have_ego)
        self.assertFalse(d.multi_pub.messages)

    def test_sim_instantaneous_scan_and_empty_detection(self):
        d = self.detector()
        d.scan_stamp_at_end = False
        d.ego_odom_callback(self.odom(10.0))
        d.scan_callback(self.scan(10.0, ranges=[math.inf] * 21, increment=0.0))
        self.assertEqual(d.multi_pub.messages[-1].poses, [])
        self.assertFalse(d.track_pubs[0].messages)
        d.scan_callback(self.scan(9.9, increment=0.0))
        self.assertEqual(len(d.multi_pub.messages), 1)

    def test_moving_predictions_and_stale_clearing(self):
        for cls in (PREDICTOR.OpponentPredictorNode0, PREDICTOR.OpponentPredictorNode1,
                    PREDICTOR.OpponentPredictorNode2):
            p = cls()
            p.odom_callback(self.odom(10, x=2, y=.4, speed=1.0))
            p.timer_callback()
            poses = p.path_pub.messages[-1].poses
            self.assertAlmostEqual(poses[-1].pose.position.x - poses[0].pose.position.x, 2.0)
            self.assertLess(abs(poses[-1].pose.position.y), abs(poses[0].pose.position.y))
            p.now_seconds = 12
            p.timer_callback()
            self.assertEqual(p.path_pub.messages[-1].poses, [])

    def test_slot_reuse_resets_velocity_and_rejects_old_packets(self):
        for cls in (PREDICTOR.OpponentPredictorNode0, PREDICTOR.OpponentPredictorNode1,
                    PREDICTOR.OpponentPredictorNode2):
            p = cls()
            p.odom_callback(self.odom(10, x=2, speed=4))
            p.odom_callback(self.odom(11, x=5, y=.4, speed=0))
            self.assertEqual(p.v_hat, 0.0)
            self.assertEqual(p.s_hat, 5.0)
            p.odom_callback(self.odom(10.5, x=9, speed=8))
            self.assertEqual(p.s_hat, 5.0)
            p.now_seconds = 11
            p.timer_callback()
            xy = [(ps.pose.position.x, ps.pose.position.y) for ps in p.path_pub.messages[-1].poses]
            np.testing.assert_allclose(xy, np.tile([5, .4], (21, 1)))

    def test_static_hold_after_still_time_and_release_on_move(self):
        # CHANGES_12_4.md: moving model by default; held in place after 0.75 s within 0.5 m.
        for cls in (PREDICTOR.OpponentPredictorNode0, PREDICTOR.OpponentPredictorNode1,
                    PREDICTOR.OpponentPredictorNode2):
            p = cls()
            jitter = [(0, 0), (.05, -.04), (-.03, .06), (.07, .02), (-.05, -.05), (.02, .07),
                      (.06, -.03), (-.04, .04), (.03, .01)]
            for k, (dx, dy) in enumerate(jitter):  # 0.1 s apart, reported speed 1.5 m/s
                t = 10 + .1 * k
                p.odom_callback(self.odom(t, x=2 + dx, y=.4 + dy, speed=1.5))
                self.assertEqual(p.static_hold, t - 10 >= .75 - 1e-9)
            p.now_seconds = 10.8
            p.timer_callback()
            xy = [(ps.pose.position.x, ps.pose.position.y) for ps in p.path_pub.messages[-1].poses]
            self.assertEqual(len(xy), 21)
            np.testing.assert_allclose(xy, np.tile([2.03, .41], (21, 1)))  # last detection
            p.odom_callback(self.odom(10.9, x=2.6, y=.4, speed=1.5))  # 0.6 m from where it stopped
            self.assertFalse(p.static_hold)
            p.odom_callback(self.odom(11.0, x=2.6, y=.4, speed=1.5))
            self.assertFalse(p.static_hold)  # the 0.75 s timer restarted at 10.9 s

    def test_static_hold_values_only_from_config_file(self):
        Node.overrides['config_file'] = ''
        with self.assertRaises(ValueError):
            PREDICTOR.OpponentPredictorNode0()
        bad = Path(self.tmp.name) / 'bad.yaml'
        bad.write_text('opponent_predictor:\n  static_hold_time: 0.75\n')  # radius missing
        Node.overrides['config_file'] = str(bad)
        with self.assertRaises(ValueError):
            PREDICTOR.OpponentPredictorNode1()

    def test_stationary_threshold_holds_between_updates_and_clock_reset(self):
        p = PREDICTOR.OpponentPredictorNode0()
        p.odom_callback(self.odom(10, x=2, y=.4, speed=.1))
        p.now_seconds = 10.5
        p.timer_callback()
        self.assertEqual(p.s_hat, 2.0)
        p.now_seconds = 9.0
        p.timer_callback()
        self.assertFalse(p.initialized)
        self.assertEqual(p.path_pub.messages[-1].poses, [])
        p.odom_callback(self.odom(9.0, x=3, speed=0))
        self.assertTrue(p.initialized)
        self.assertEqual(p.s_hat, 3.0)


if __name__ == '__main__':
    unittest.main()
