"""HOUSTON NIGHT: the car's race3 setup in the sim (sim topics: pose = rear axle, detector 0.275).
    ros2 launch mppi sim_race3_launch.py night_cfg:='{"WEIGHTING": "pct"}' delay_comp:=0.2
    ros2 launch mppi sim_race3_launch.py config:=/abs/path/my_params.yaml   # default: mppi/config/mppi_params.yaml
"""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, TimerAction
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

# GPU COPY (~/f1tenth_gpu_ws): mppi_node runs with the GPU Python (CUDA JAX 0.7.2, numpy 2) instead of /usr/bin/python3.
# JAX_PLATFORMS=cuda,cpu: planner on the GPU, small ops on the CPU; no GPU -> mppi_node refuses to start (no silent CPU fallback).
# XLA_PYTHON_CLIENT_PREALLOCATE=false: take GPU memory as needed (the Orin shares its 8 GB with the CPU).
GPU_PYTHON = os.environ.get('MPPI_GPU_PYTHON', os.path.expanduser('~/f1tenth_gpu_ws/venv/bin/python3'))
GPU_ENV = {'JAX_PLATFORMS': 'cuda,cpu', 'XLA_PYTHON_CLIENT_PREALLOCATE': 'false'}
if not os.access(GPU_PYTHON, os.X_OK):
    raise RuntimeError(f'GPU copy: no GPU Python at {GPU_PYTHON} (set MPPI_GPU_PYTHON or recreate ~/f1tenth_gpu_ws/venv)')



def generate_launch_description():
    bringup_share = get_package_share_directory('mppi_bringup')
    map_yaml = os.path.join(bringup_share, 'maps', 'race3.yaml')
    raceline_arg = DeclareLaunchArgument('raceline', default_value='race3/race3_raceline.csv')
    night_arg = DeclareLaunchArgument('night_cfg', default_value='{}')
    delay_arg = DeclareLaunchArgument('delay_comp', default_value='0.2')
    config_arg = DeclareLaunchArgument(
        'config', default_value=os.path.join(get_package_share_directory('mppi'), 'config', 'mppi_params.yaml'),
        description='MPPI parameter file (YAML, see mppi/config/mppi_params.yaml)')
    detector_arg = DeclareLaunchArgument('detector', default_value='cpp', choices=['cpp', 'python'])
    stamp_arg = DeclareLaunchArgument('scan_stamp_at_end', default_value='false')
    beam_offset_arg = DeclareLaunchArgument('beam_time_offset', default_value='0.0')
    csv_path = PathJoinSubstitution([bringup_share, 'waypoints', LaunchConfiguration('raceline')])
    detector = Node(package='mppi', executable=PythonExpression([
                        "'opponent_4_car_detector.py' if '", LaunchConfiguration('detector'),
                        "' == 'python' else 'opponent_lidar_detector_node_4_car'"]),
                    name='opponent_lidar_detector', output='screen',
                    parameters=[{'laser_x_offset': 0.275, 'max_cluster_points': 600,
                                 'scan_stamp_at_end': ParameterValue(LaunchConfiguration('scan_stamp_at_end'), value_type=bool),
                                 'beam_time_offset': ParameterValue(LaunchConfiguration('beam_time_offset'), value_type=float),
                                 'waypoint_path': csv_path, 'waypoint_path_absolute': True}])
    predictor = Node(package='mppi', executable='opponent_predictor_node.py', name='opponent_predictor',
                     output='screen', parameters=[{'waypoint_path': csv_path, 'waypoint_path_absolute': True,
                                                   'config_file': LaunchConfiguration('config')}])  # CHANGES_12_4.md
    mppi = Node(package='mppi', executable='mppi_node.py', name='mppi_node', output='screen',
                prefix=GPU_PYTHON, additional_env=GPU_ENV,   # GPU COPY
                parameters=[{'track': 'race3', 'wall_map_yaml': map_yaml, 'waypoint_path': csv_path,
                             'pose_offset': 0.0,
                             'delay_comp': ParameterValue(LaunchConfiguration('delay_comp'), value_type=float),
                             'night_cfg': ParameterValue(LaunchConfiguration('night_cfg'), value_type=str),
                             'config_file': LaunchConfiguration('config')}])
    return LaunchDescription([raceline_arg, night_arg, delay_arg, config_arg,
                              detector_arg, stamp_arg, beam_offset_arg, detector, predictor,
                              TimerAction(period=3.0, actions=[mppi])])
