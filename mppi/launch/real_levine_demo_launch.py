"""Real car, Levine 2nd floor: mppi_node_demo.py with the opponent LiDAR detector + predictor for obstacle dodging.

Needs running first: car bringup (/scan, /drive) and the particle filter localizing on levine_2nd
(publishes /map and /pf/pose/odom).

  ros2 launch ~/project_ws/src/RoboRacer_project/mppi/launch/real_levine_demo_launch.py               # with obstacle dodging
  ros2 launch ~/project_ws/src/RoboRacer_project/mppi/launch/real_levine_demo_launch.py obstacles:=false  # lap only

Runs the scripts and the built detector by path, so ~/project_ws/install doesn't need sourcing.
Detector/predictor settings for the car (the sim uses their defaults):
  ego_odom_topic /pf/pose/odom (the particle-filter pose is the LiDAR, so laser_x_offset stays 0)
  waypoint_path  mppi_bringup/waypoints/levine_2nd_real.csv (they only read the semicolon raceline format)
  wall_inflation_radius 0.22 (was 0.18): the pose arrives ~60 ms after the scan, so in turns the walls land
      outside 0.18 m and look like obstacles; 0.30 also hid a box on the raceline (square dilation is ~1.3x
      wider on the diagonal hallways)
  max_detection_range 4.5 (was 6.0): that pose error grows with range
  stale_timeout 0.4 (was 1.5): a single false detection no longer holds a phantom for 1.5 s
  max_cluster_points 200 (was 80): a large bag 1 m away returns more than 80 points and was dropped right as
      the car passed it
STATIC-OBSTACLE predictor settings (the defaults are for opponent cars that drift back to the raceline). Run
2026-12-10 box1: the bag sat 0.65 m left of the raceline; the predictor smoothed its sideways position from 0
(alpha 0.35) and faded it onto the raceline over the 2 s horizon (decay 0.3 s), and a new track started
"moving away" at 1.6-1.8 m/s. MPPI saw the bag on the raceline, passed it on the left, and hit the real bag.
  lateral_offset_alpha 1.0, lateral_offset_decay_time 1000: the bag stays where the detector sees it
  max_progress_speed 0.1, initial_speed 0.0: always predicted stationary
  For moving obstacles (other cars) drop these four and use the predictor's defaults.
"""
import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, TimerAction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration

HERE = os.path.dirname(os.path.realpath(__file__))
PROJECT = os.path.normpath(os.path.join(HERE, '..', '..'))                  # src/RoboRacer_project
WS = os.path.normpath(os.path.join(PROJECT, '..', '..'))                    # project_ws
SCRIPTS = os.path.join(PROJECT, 'mppi', 'scripts')
RACELINE = os.path.join(PROJECT, 'mppi_bringup', 'waypoints', 'levine_2nd_real.csv')
DETECTOR = os.path.join(WS, 'install', 'mppi', 'lib', 'mppi', 'opponent_lidar_detector_node')


def generate_launch_description():
    obstacles = LaunchConfiguration('obstacles')

    detector = ExecuteProcess(
        cmd=[DETECTOR, '--ros-args', '-r', '__node:=opponent_lidar_detector',
             '-p', 'ego_odom_topic:=/pf/pose/odom',
             '-p', f'waypoint_path:={RACELINE}', '-p', 'waypoint_path_absolute:=true',
             '-p', 'wall_inflation_radius:=0.22', '-p', 'max_detection_range:=4.5',
             '-p', 'max_cluster_points:=200'],
        output='screen', condition=IfCondition(obstacles))

    predictor = ExecuteProcess(
        cmd=['python3', os.path.join(SCRIPTS, 'opponent_predictor_node.py'), '--ros-args',
             '-r', '__node:=opponent_predictor',
             '-p', f'waypoint_path:={RACELINE}', '-p', 'waypoint_path_absolute:=true',
             '-p', 'stale_timeout:=0.4',
             # static obstacle: keep the sideways position, never predict motion (see the header)
             '-p', 'lateral_offset_alpha:=1.0', '-p', 'lateral_offset_decay_time:=1000.0',
             '-p', 'max_progress_speed:=0.1', '-p', 'initial_speed:=0.0'],
        output='screen', condition=IfCondition(obstacles))

    # mppi_node_demo.py defaults are for this car: /pf/pose/odom, levine_2nd map, levine_2nd_real.csv,
    # pose_offset 0.27, delay_comp 0.26, opponent_timeout 0.5
    demo = ExecuteProcess(
        cmd=['python3', os.path.join(SCRIPTS, 'mppi_node_demo_strategic.py'), '--ros-args',
             '-p', ['use_opponent:=', obstacles]],
        output='screen')

    return LaunchDescription([
        DeclareLaunchArgument('obstacles', default_value='true',
                              description='Run the opponent detector + predictor and let MPPI avoid what they report'),
        detector,
        predictor,
        TimerAction(period=2.0, actions=[demo]),
    ])
