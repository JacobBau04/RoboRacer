"""MPPI on the real car, race3 map: 4-car opponent detector, predictor, MPPI.

Start these first, each in its own terminal:
    ros2 launch f1tenth_stack bringup_launch.py
    ros2 launch particle_filter localize_launch.py      # localize.yaml map: 'race3'
then:
    ros2 launch mppi race3_real_launch.py
    ros2 launch mppi race3_real_launch.py raceline:=race3/<other>.csv
With the run recorder: race3_real_debug_launch.py (includes this file).

Same nodes as sim_lev_blocked_launch.py; what differs on the car:
  - pose: the particle filter's /pf/pose/odom. It is the LiDAR (0.27 m ahead of the rear
    axle) and its frame_id is '/map'. The sim's /ego_racecar/odom is the rear axle, 'map'.
  - mppi_node: pose_offset 0.27, delay_comp 0.20, as on Levine (lev_real_launch.py).
    Both default to 0 (= sim).
  - detector: laser_x_offset 0.0, because the pose already is the LiDAR (the sim needs
    0.275). require_matching_frames false, because with it on, the detector refuses every
    pose whose frame is '/map' instead of 'map', i.e. it never detects anything on the car.
"""
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, TimerAction
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node

PF_POSE = '/pf/pose/odom'   # particle filter pose (LiDAR), frame '/map'


def generate_launch_description():
    bringup_share = get_package_share_directory('mppi_bringup')

    map_arg = DeclareLaunchArgument(
        'map', default_value='race3',
        description='map in mppi_bringup/maps, without .yaml. Must be the map the particle '
                    'filter localizes on (particle_filter config/localize.yaml)')
    # =====================================================================================
    # HAIRPIN FIX 2 (2026-12-01): default raceline race3_raceline.csv -> race3_raceline_ay1p2.csv
    # Same path, speed reprofiled to a_y 1.2 m/s^2 (mppi/tools/reprofile_raceline.py): the
    # car's tires slide above ~1.5 m/s^2 (turns only ~0.8x the command) and it could not
    # make the hairpin at the old line's 3.43 m/s^2. The old line: raceline:=race3/race3_raceline.csv
    # =====================================================================================
    raceline_arg = DeclareLaunchArgument(
        'raceline', default_value='race3/race3_raceline_ay1p2.csv',
        description='raceline CSV relative to mppi_bringup/waypoints, ";" format '
                    '(s; x; y; psi; kappa; vx; ax ...), psi in ROS convention: what '
                    'min_curv_raceline writes to racelines/full_racelines/<name>_raceline.csv')
    map_yaml = PathJoinSubstitution([bringup_share, 'maps', [LaunchConfiguration('map'), '.yaml']])
    # MPPI, the detector and the predictor all read the same raceline file
    csv_path = PathJoinSubstitution([bringup_share, 'waypoints', LaunchConfiguration('raceline')])

    opponent_detector = Node(
        package='mppi',
        executable='opponent_lidar_detector_node_4_car',
        name='opponent_lidar_detector',
        output='screen',
        parameters=[{
            'ego_odom_topic': PF_POSE,
            'laser_x_offset': 0.0,             # the pose is the LiDAR already
            'require_matching_frames': False,  # pose frame '/map' vs detector frame 'map'
            # as in the sim: a car closer than ~1 m fills more than 80 beams
            'max_cluster_points': 600,
            'waypoint_path': csv_path,
            'waypoint_path_absolute': True,
        }],
    )

    opponent_predictor = Node(
        package='mppi',
        executable='opponent_predictor_node.py',
        name='opponent_predictor',
        output='screen',
        parameters=[{'waypoint_path': csv_path, 'waypoint_path_absolute': True}],
    )

    mppi_controller = Node(
        package='mppi',
        executable='mppi_node.py',
        name='mppi_node',
        output='screen',
        parameters=[{
            'track': LaunchConfiguration('map'),
            'wall_map_yaml': map_yaml,
            'waypoint_path': csv_path,
            'pose_offset': 0.27,   # LiDAR is 0.27 m ahead of the rear axle (base_link -> laser TF)
            'delay_comp': 0.20,    # measured steering command -> turn-in-pose delay
        }],
        # mppi_node hard-codes the sim's topic
        remappings=[('/ego_racecar/odom', PF_POSE)],
    )

    return LaunchDescription([
        map_arg,
        raceline_arg,
        opponent_detector,
        opponent_predictor,
        TimerAction(period=3.0, actions=[mppi_controller]),
    ])
