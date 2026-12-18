"""Localization for the car: starts the estimator picked by `estimator:` in the MPPI config file.

    ros2 launch state_estimation estimation_launch.py                    # estimator from mppi_params.yaml
    ros2 launch state_estimation estimation_launch.py estimator:=1A      # override for one run
    ros2 launch state_estimation estimation_launch.py config:=/abs/path/my_params.yaml   # same file as MPPI's config:=
    ros2 launch state_estimation estimation_launch.py initial_pose:='[x, y, theta]'

THE SWITCH (RoboRacer_B_est, 2026-12-04): `estimator: pf | 1A` at the top level of the MPPI config file
(mppi/config/mppi_params.yaml by default). mppi's race3_real(_debug)_launch.py reads the same key and sets its pose
topic, pose_offset, delay_comp and the detector's laser_x_offset to match, and refuses to start if the localization
that is running is the other one. After changing the key, restart this launch AND the MPPI launch.

Replaces `ros2 launch particle_filter localize_launch.py` (which still works = `pf`). Start the car bringup first.

  pf    particle filter alone, odom mode on raw /odom, particle_filter/config/localize.yaml (= particle_filter_notf:
        publish_tf false). Pose /pf/pose/odom = the LiDAR. This is what ran on the car before.
  1A    sensor_prep -> robot_localization EKF (ekf1) -> particle filter (scan mode) -> state_assembler
        -> /state_estimate (rear axle, predicted to now, 25 Hz). Driven with the MPC on Levine 2026-11-18/19.
  1B    as 1A, the assembler predicts with the shadow EKF instead of ekf1 (never driven)
  1C    as 1A with ekf1 replaced by ekf1c: an EKF that also uses the commands the car received (/ackermann_cmd), with
        the fitted speed loop, tyre model and residual network (config/ekf1c.yaml). Feeds the particle filter and the
        assembler (config/estimators/1C.yaml pf_odometry_topic: /ekf1/odometry keeps 1A's prior). Not driven yet
  2A    not on the car yet (stops with a message)

Arguments: estimator ('' = from the config file), config, initial_pose ('[0.0]' = global init; else [x, y, theta]
of the LASER in map; RViz/Foxglove /initialpose also works), shadow (1A: also run the 1B shadow EKF, logged only;
default false here to save CPU for MPPI), viz_tf (map -> odom for Foxglove; default true: stop any other viz_tf),
use_sim_time (bag replay).
The map is particle_filter's localize.yaml `map` (one setting for every estimator; must match MPPI's map:=).
"""
# TODO (Jacob): think about implementing the commanded steering angle into the dynamics model or measurement for
# EKF_1. Would this be helpful? (pf uses it through /odom; 1A doesn't use it; 1B uses it in its yaw model)
import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
from launch_ros.actions import Node

ENV = {'OPENBLAS_NUM_THREADS': '1'}   # TUNING_LOG H3: numpy's idle OpenBLAS threads ate 5 of 6 cores


def _initial_pose(text):
    v = yaml.safe_load(text)
    v = [float(x) for x in (v if isinstance(v, list) else [v])]
    if len(v) not in (1, 3):
        raise RuntimeError(f"initial_pose must be '[x, y, theta]' or '[0.0]', got {text!r}")
    return v


def _setup(context):
    from state_estimation import estimators
    a = context.launch_configurations
    config = a['config'] or estimators.default_config()
    name, source = estimators.resolve(a['estimator'], config)
    est = estimators.load(name)
    sim = {'use_sim_time': a['use_sim_time'].lower() == 'true'}
    viz = a['viz_tf'].lower() == 'true'
    se = get_package_share_directory('state_estimation')
    cfg = lambda f: os.path.join(se, 'config', f)  # noqa: E731
    pf_share = get_package_share_directory('particle_filter')
    localize = os.path.join(pf_share, 'config', 'localize.yaml')
    map_name = yaml.safe_load(open(localize))['map_server']['ros__parameters']['map']
    init = _initial_pose(a['initial_pose'])

    actions = [
        LogInfo(msg=f"[estimation] estimator {est['name']} (from {source}); map '{map_name}'; "
                    f"MPPI must use pose {est['mppi']['pose_topic']}"),
        Node(package='nav2_map_server', executable='map_server', name='map_server', output='screen',
             parameters=[{'yaml_filename': os.path.join(pf_share, 'maps', map_name + '.yaml'),
                          'topic': 'map', 'frame_id': 'map'}, sim]),
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager', name='lifecycle_manager_localization',
             output='screen', parameters=[{'autostart': True, 'node_names': ['map_server']}, sim]),
    ]
    if est['name'] == 'pf':
        actions.append(Node(package='particle_filter', executable='particle_filter', name='particle_filter',
                            output='screen', additional_env=ENV,
                            parameters=[localize, {'initial_pose': init}, sim]))
        if viz:   # display only: map -> odom from the LiDAR pose (what ~/stage1_ws's viz_tf did by hand)
            actions.append(Node(package='state_estimation', executable='viz_tf', name='viz_tf', output='screen',
                                parameters=[{'state_topic': '/pf/pose/odom', 'pose_to_base_x': -0.27}, sim]))
        return actions

    # 1A / 1B / 1C
    pf_odom = est.get('pf_odometry_topic', '/ekf1/odometry')
    actions.append(Node(package='state_estimation', executable='sensor_prep', name='sensor_prep', output='screen',
                        additional_env=ENV, parameters=[cfg('prep.yaml'), sim]))
    if '/ekf1/odometry' in (pf_odom, est['assembler_ekf_topic']):     # 1A, 1B; 1C only if the PF keeps 1A's prior
        actions.append(Node(package='robot_localization', executable='ekf_node', name='ekf1', output='screen',
                            parameters=[cfg('ekf1.yaml'), sim], remappings=[('odometry/filtered', '/ekf1/odometry')]))
    if est['name'] == '1C':
        actions.append(Node(package='state_estimation', executable='ekf1c', name='ekf1c', output='screen',
                            additional_env=ENV, parameters=[cfg('ekf1c.yaml'), sim]))
    actions += [
        Node(package='particle_filter', executable='particle_filter', name='particle_filter', output='screen',
             additional_env=ENV, parameters=[cfg('pf.yaml'), {'initial_pose': init, 'odometry_topic': pf_odom}, sim]),
        Node(package='state_estimation', executable='state_assembler', name='state_assembler', output='screen',
             additional_env=ENV, parameters=[cfg('assembler.yaml'), {'ekf_topic': est['assembler_ekf_topic']}, sim]),
    ]
    if viz:       # display only: map -> odom from /state_estimate
        actions.append(Node(package='state_estimation', executable='viz_tf', name='viz_tf', output='screen',
                            parameters=[sim]))
    if est['name'] == '1B' or a['shadow'].lower() == 'true':
        actions.append(Node(package='state_estimation', executable='shadow_ekf1', name='shadow_ekf1', output='screen',
                            additional_env=ENV, parameters=[cfg('shadow.yaml'), sim]))
    return actions


def generate_launch_description():
    args = [
        ('estimator', '', "pf | 1A | 1B | 1C ('' = the 'estimator' key of the config file)"),
        ('config', '', "MPPI config file holding the 'estimator' key ('' = mppi/config/mppi_params.yaml)"),
        ('initial_pose', '[0.0]', "[x, y, theta] of the LASER in map; '[0.0]' = global init"),
        ('shadow', 'false', '1A: also run the 1B shadow EKF for comparison (logged, not used)'),
        ('viz_tf', 'true', 'publish map -> odom for Foxglove (display only)'),
        ('use_sim_time', 'false', 'true for bag replay'),
    ]
    return LaunchDescription([DeclareLaunchArgument(n, default_value=d, description=h) for n, d, h in args]
                             + [OpaqueFunction(function=_setup)])
