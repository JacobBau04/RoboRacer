"""MPPI on the real car, race3 map: 4-car opponent detector, predictor, MPPI.

Start these first, each in its own terminal:
    ros2 launch f1tenth_stack bringup_launch.py
    ros2 launch particle_filter localize_launch.py      # localize.yaml map: 'race3'
then:
    ros2 launch mppi race3_real_launch.py
    ros2 launch mppi race3_real_launch.py raceline:=race3/<other>.csv
    ros2 launch mppi race3_real_launch.py config:=/abs/path/my_params.yaml   # default: mppi/config/mppi_params.yaml
    ros2 launch mppi race3_real_launch.py detector:=python
    ros2 launch mppi race3_real_launch.py detector:=python controller:=false  # perception only
    ros2 launch mppi race3_real_launch.py scan_stamp_at_end:=false  # first-beam driver stamps
With the run recorder: race3_real_debug_launch.py (includes this file).

Same nodes as sim_lev_blocked_launch.py; what differs on the car:
  - pose: the particle filter's /pf/pose/odom. It is the LiDAR (0.27 m ahead of the rear
    axle) and its frame_id is '/map'. The sim's /ego_racecar/odom is the rear axle, 'map'.
  - mppi_node: pose_offset 0.27, delay_comp 0.20, as on Levine (lev_real_launch.py).
    Both default to 0 (= sim).
  - detector: laser_x_offset 0.0, because the pose already is the LiDAR (the sim needs
    0.275). Both implementations normalize '/map' and 'map' when checking frames.
  - scan_stamp_at_end defaults true to match the earlier SICK real-car setup;
    confirm with a car bag. beam_time_offset is an optional clock correction [s].
"""
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, TimerAction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

# RACE-READY B (2026-12-02): the recommended MPPI settings are the code defaults in mppi_node.py (see CHANGES.md).
#   v_max (= raceline top speed = MPPI MAX_SPEED): 8 (default) -> race3_s36_m40_mu30_ax20_v8.csv, 5 ->
#   race3_s36_m40_mu30_ax20_v5.csv, 3 -> race3_s36_m40_mu35.csv (= copy A). max_steer:=0.35 -> the car's
#   race3_raceline.csv at 3 m/s (no faster line was tested at 0.35). raceline:=<file> always wins.
#   Back to the 2026-11-30 behaviour: night_cfg:=<OLD_BEHAVIOUR_CFG in mppi_node.py> max_steer:=0.35 v_max:=3

PF_POSE = '/pf/pose/odom'   # particle filter pose (LiDAR), frame '/map'


def generate_launch_description():
    bringup_share = get_package_share_directory('mppi_bringup')

    map_arg = DeclareLaunchArgument(
        'map', default_value='race3',
        description='map in mppi_bringup/maps, without .yaml. Must be the map the particle '
                    'filter localizes on (particle_filter config/localize.yaml)')
    max_steer_arg = DeclareLaunchArgument('max_steer', default_value='0.38',
                                          description='steering limit [rad] for MPPI (servo-tuned car: 0.38)')
    v_max_arg = DeclareLaunchArgument('v_max', default_value='8',
                                      description='top speed [m/s] of the raceline and MPPI: 3, 5 or 8')
    night_arg = DeclareLaunchArgument('night_cfg', default_value='{}',
                                      description="MPPI option overrides (JSON); '{}' = race-ready defaults")
    raceline_arg = DeclareLaunchArgument(
        'raceline', default_value='',
        description='raceline CSV relative to mppi_bringup/waypoints, ";" format '
                    '(s; x; y; psi; kappa; vx; ax ...), psi in ROS convention: what '
                    'min_curv_raceline writes to racelines/full_racelines/<name>_raceline.csv')
    config_arg = DeclareLaunchArgument(
        'config', default_value=PathJoinSubstitution([get_package_share_directory('mppi'), 'config', 'mppi_params.yaml']),
        description='MPPI parameter file (YAML, see mppi/config/mppi_params.yaml)')
    detector_arg = DeclareLaunchArgument('detector', default_value='cpp', choices=['cpp', 'python'],
                                         description='opponent detector implementation; same output topics')
    controller_arg = DeclareLaunchArgument('controller', default_value='true',
                                           description='false: run detection/prediction without MPPI')
    stamp_arg = DeclareLaunchArgument('scan_stamp_at_end', default_value='true',
                                      description='true: LiDAR stamp marks last beam; false: first beam')
    beam_offset_arg = DeclareLaunchArgument('beam_time_offset', default_value='0.0',
                                            description='add this many seconds to LiDAR beam times')
    map_yaml = PathJoinSubstitution([bringup_share, 'maps', [LaunchConfiguration('map'), '.yaml']])
    # MPPI, the detector and the predictor all read the same raceline file
    ms, vm = LaunchConfiguration('max_steer'), LaunchConfiguration('v_max')
    raceline = PythonExpression(["'", LaunchConfiguration('raceline'), "' or ('race3/race3_raceline.csv' if float('", ms,
                                 "') < 0.37 else {3: 'race3/race3_s36_m40_mu35.csv', 5: 'race3/race3_s36_m40_mu30_ax20_v5.csv', "
                                 "8: 'race3/race3_s36_m40_mu30_ax20_v8.csv'}[int(float('", vm, "'))])"])
    max_speed = PythonExpression(["3.0 if float('", ms, "') < 0.37 else float('", vm, "')"])
    csv_path = PathJoinSubstitution([bringup_share, 'waypoints', raceline])

    opponent_detector = Node(
        package='mppi',
        executable=PythonExpression(["'opponent_4_car_detector.py' if '",
                                     LaunchConfiguration('detector'),
                                     "' == 'python' else 'opponent_lidar_detector_node_4_car'"]),
        name='opponent_lidar_detector',
        output='screen',
        parameters=[{
            'ego_odom_topic': PF_POSE,
            'laser_x_offset': 0.0,             # the pose is the LiDAR already
            'require_matching_frames': True,
            'scan_stamp_at_end': ParameterValue(LaunchConfiguration('scan_stamp_at_end'), value_type=bool),
            'beam_time_offset': ParameterValue(LaunchConfiguration('beam_time_offset'), value_type=float),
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
        # config_file: the MPPI config; the predictor reads its opponent_predictor section (CHANGES_12_4.md)
        parameters=[{'waypoint_path': csv_path, 'waypoint_path_absolute': True,
                     'config_file': LaunchConfiguration('config')}],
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
            'max_steer': ParameterValue(LaunchConfiguration('max_steer'), value_type=float),
            'max_speed': ParameterValue(max_speed, value_type=float),
            'night_cfg': ParameterValue(LaunchConfiguration('night_cfg'), value_type=str),
            'config_file': LaunchConfiguration('config'),
        }],
        # mppi_node hard-codes the sim's topic
        remappings=[('/ego_racecar/odom', PF_POSE)],
    )

    return LaunchDescription([
        map_arg,
        max_steer_arg,
        v_max_arg,
        night_arg,
        raceline_arg,
        config_arg,
        detector_arg,
        controller_arg,
        stamp_arg,
        beam_offset_arg,
        opponent_detector,
        opponent_predictor,
        TimerAction(period=3.0, actions=[mppi_controller],
                    condition=IfCondition(LaunchConfiguration('controller'))),
    ])
