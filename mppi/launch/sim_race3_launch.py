"""
=========================================================================================
SIM SETUP (2026-12-01): MPPI in the f1tenth_gym sim on the race3 (Houston) map.
One command starts the gym on race3 and the same three nodes as race3_real_launch.py
(4-car opponent detector, predictor, MPPI), with the sim's settings:
    ros2 launch mppi sim_race3_launch.py
    ros2 launch mppi sim_race3_launch.py raceline:=race3/race3_raceline.csv   # the old line
    ros2 launch mppi sim_race3_launch.py debug:=true note:="..."   # + run recorder -> mppi/data
    ros2 launch mppi sim_race3_launch.py gym:=false     # gym already running (on race3!)

Differences to race3_real_launch.py (the car):
  - pose: the gym's /ego_racecar/odom = the rear axle, so pose_offset 0, delay_comp 0
    (mppi_node defaults) and the detector's laser_x_offset 0.275 (the gym's LiDAR TF).
  - gym config: mppi_bringup/config/sim_race3.yaml (start pose on the race3 raceline).
Default raceline: race3_raceline_ay1p2.csv = the race3 line with its speed reprofiled to
a_y 1.2 m/s^2 (tools/reprofile_raceline.py, HAIRPIN FIX 2). The gym's tires grip better
than the real car's, so the sim is easier than the car: use mppi/tools/closed_loop_test.py
(car delays + measured tire slip) for the harder check.
=========================================================================================
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, GroupAction,
                            IncludeLaunchDescription, TimerAction)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node, SetParameter


def generate_launch_description():
    bringup_share = get_package_share_directory('mppi_bringup')
    map_base = os.path.join(bringup_share, 'maps', 'race3')          # the gym adds .yaml
    map_yaml = map_base + '.yaml'
    gym_config = os.path.join(bringup_share, 'config', 'sim_race3.yaml')

    """
    File	Corner grip (a_y)	Top speed	Average	Hairpin	Predicted lap
    race3_raceline_ay1p2.csv (default)	1.2	3.0	2.35	0.96	31.0 s
    race3_raceline_ay1p5.csv	1.5	3.0	2.47	1.07	28.7 s
    race3_raceline.csv (original)	3.43	3.0	2.82	1.62	23.8 s
    race3_raceline_vmax6.csv (new)	2.5	6.0	3.76	1.39	20.7 s
    """

    args = [
        DeclareLaunchArgument('raceline', default_value='race3/race3_raceline_ay1p2.csv',
                              description='raceline CSV relative to mppi_bringup/waypoints'),
        DeclareLaunchArgument('gym', default_value='true',
                              description='also start f1tenth_gym_ros on race3'),
        DeclareLaunchArgument('num_agents', default_value='1',
                              description='gym cars (opponents start at s = 4, 8, 62 m)'),
        DeclareLaunchArgument('debug', default_value='false',
                              description='publish /mppi/stats and run tools/run_recorder.py'),
        DeclareLaunchArgument('note', default_value='', description='note for the recorder'),
    ]
    csv_path = PathJoinSubstitution([bringup_share, 'waypoints', LaunchConfiguration('raceline')])

    gym = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('f1tenth_gym_ros'), 'launch', 'gym_bridge_launch.py')),
        launch_arguments={'config': gym_config, 'map_path': map_base,
                          'num_agents': LaunchConfiguration('num_agents')}.items(),
        condition=IfCondition(LaunchConfiguration('gym')),
    )

    opponent_detector = Node(
        package='mppi', executable='opponent_lidar_detector_node_4_car',
        name='opponent_lidar_detector', output='screen',
        parameters=[{'laser_x_offset': 0.275, 'max_cluster_points': 600,
                     'waypoint_path': csv_path, 'waypoint_path_absolute': True}],
    )
    opponent_predictor = Node(
        package='mppi', executable='opponent_predictor_node.py',
        name='opponent_predictor', output='screen',
        parameters=[{'waypoint_path': csv_path, 'waypoint_path_absolute': True}],
    )
    mppi_controller = Node(
        package='mppi', executable='mppi_node.py', name='mppi_node', output='screen',
        parameters=[{'track': 'race3', 'wall_map_yaml': map_yaml, 'waypoint_path': csv_path}],
    )

    # the run recorder (tools/ is not installed: use the source tree next to this file)
    recorder = ExecuteProcess(
        cmd=['python3', os.path.join(os.path.dirname(os.path.realpath(__file__)), '..',
                                     'tools', 'run_recorder.py'),
             ['--note=', LaunchConfiguration('note')]],
        output='screen', additional_env={'PYTHONUNBUFFERED': '1'}, sigterm_timeout='90',
        condition=IfCondition(LaunchConfiguration('debug')),
    )

    return LaunchDescription(args + [
        gym,
        recorder,
        GroupAction([
            SetParameter(name='publish_debug', value=LaunchConfiguration('debug')),
            opponent_detector,
            opponent_predictor,
            # MPPI after the gym is up (JAX compiles for a few s on the first pose)
            TimerAction(period=5.0, actions=[mppi_controller]),
        ], scoped=True),
    ])
