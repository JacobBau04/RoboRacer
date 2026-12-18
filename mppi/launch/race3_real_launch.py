"""MPPI on the real car, race3 map: 4-car opponent detector, predictor, MPPI.

Start these first, each in its own terminal:
    ros2 launch f1tenth_stack bringup_launch.py
    ros2 launch state_estimation estimation_launch.py   # localize.yaml map: 'race3'; estimator from the config file
then:
    ros2 launch mppi race3_real_launch.py
    ros2 launch mppi race3_real_launch.py estimator:=1A         # one-run override of the config file's estimator
    ros2 launch mppi race3_real_launch.py raceline:=race3/<other>.csv
    ros2 launch mppi race3_real_launch.py config:=/abs/path/my_params.yaml   # default: mppi/config/mppi_params.yaml
    ros2 launch mppi race3_real_launch.py detector:=python
    ros2 launch mppi race3_real_launch.py detector:=python controller:=false  # perception only
    ros2 launch mppi race3_real_launch.py scan_stamp_at_end:=false  # first-beam driver stamps
    ros2 launch mppi race3_real_launch.py dyn_model:=st_mf   # MPPI's model: kinematic | st | st_mf ('' = config)

DYNAMICS SWITCH (from RoboRacer_B_est_mf 2026-12-04, GPU branch 2026-12-13): dyn_model:= picks MPPI's rollout model
for this launch only (or set DYN_MODEL in the config file):
    kinematic : bicycle, no tyre slip (the steering post-map table is switched on automatically)
    st        : single-track, linear tyres clipped at mu * load (the car's model since 12-03, as raced 12-06)
    st_mf     : single-track, Magic Formula tyres of the min-time raceline optimizer (MF_MU, MF_B_F in the config)
    ''        : (default) DYN_MODEL of the config file. The node logs 'DYNAMICS MODEL: ...' at start.
With the run recorder: race3_real_debug_launch.py (includes this file).

ESTIMATOR SWITCH (RoboRacer_B_est, 2026-12-04): 'estimator: pf | 1A' in the config file (the
same file estimation_launch.py reads). It sets the pose topic, pose_offset, delay_comp and the
detector's laser_x_offset (state_estimation/config/estimators/<name>.yaml, 'mppi' section):
    pf : /pf/pose/odom (LiDAR),         pose_offset 0.27, delay_comp 0.20, laser_x_offset 0.0
    1A : /state_estimate (rear axle),   pose_offset 0.0,  delay_comp 0.14, laser_x_offset 0.27
    1C : as 1A (same /state_estimate; ekf1c instead of robot_localization's ekf1, see state_estimation/README.md)
Before starting anything it checks the ROS graph: if the running localization is the other
estimator (or none), the launch stops with an error. check_estimator:=false skips the check.

Same nodes as sim_lev_blocked_launch.py; what differs on the car:
  - pose: from the estimator (above). The particle filter's /pf/pose/odom is the LiDAR
    (0.27 m ahead of the rear axle). The sim's /ego_racecar/odom is the rear axle, 'map'.
  - mppi_node: pose_offset and delay_comp from the estimator. Both default to 0 (= sim).
  - detector: laser_x_offset from the estimator (the sim needs 0.275). Both implementations
    normalize '/map' and 'map' when checking frames.
  - scan_stamp_at_end defaults true to match the earlier SICK real-car setup;
    confirm with a car bag. beam_time_offset is an optional clock correction [s].
"""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction, TimerAction
from launch.conditions import IfCondition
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


# RACE-READY B (2026-12-02): the recommended MPPI settings are the code defaults in mppi_node.py (see CHANGES.md).
#   v_max (= raceline top speed = MPPI MAX_SPEED): 8 (default) -> race3_s36_m40_mu30_ax20_v8.csv, 5 ->
#   race3_s36_m40_mu30_ax20_v5.csv, 3 -> race3_s36_m40_mu35.csv (= copy A). max_steer:=0.35 -> the car's
#   race3_raceline.csv at 3 m/s (no faster line was tested at 0.35). raceline:=<file> always wins.
#   Back to the 2026-11-30 behaviour: night_cfg:=<OLD_BEHAVIOUR_CFG in mppi_node.py> max_steer:=0.35 v_max:=3

# The pose topic now comes from the estimator switch (see the docstring); the particle filter's is '/pf/pose/odom'.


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
    estimator_arg = DeclareLaunchArgument(
        'estimator', default_value='',
        description="pf | 1A | 1B | 1C; '' = the 'estimator' key of the config file (default pf)")
    check_arg = DeclareLaunchArgument(
        'check_estimator', default_value='true',
        description='true: stop unless the running localization matches the estimator')
    dyn_model_arg = DeclareLaunchArgument(
        'dyn_model', default_value='', choices=['', 'kinematic', 'st', 'st_mf'],
        description="MPPI rollout model: kinematic | st (linear tyres) | st_mf (Magic Formula tyres); "
                    "'' = DYN_MODEL of the config file")
    map_yaml = PathJoinSubstitution([bringup_share, 'maps', [LaunchConfiguration('map'), '.yaml']])
    # MPPI, the detector and the predictor all read the same raceline file
    ms, vm = LaunchConfiguration('max_steer'), LaunchConfiguration('v_max')
    raceline = PythonExpression(["'", LaunchConfiguration('raceline'), "' or ('race3/race3_raceline.csv' if float('", ms,
                                 "') < 0.37 else {3: 'race3/race3_s36_m40_mu35.csv', 5: 'race3/race3_s36_m40_mu30_ax20_v5.csv', "
                                 "8: 'race3/race3_s36_m40_mu30_ax20_v8.csv'}[int(float('", vm, "'))])"])
    max_speed = PythonExpression(["3.0 if float('", ms, "') < 0.37 else float('", vm, "')"])
    csv_path = PathJoinSubstitution([bringup_share, 'waypoints', raceline])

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
        estimator_arg,
        check_arg,
        dyn_model_arg,
        OpaqueFunction(function=_nodes, args=[csv_path, map_yaml, max_speed]),
    ])


def _nodes(context, csv_path, map_yaml, max_speed):
    """Detector, predictor and MPPI with the pose settings of the selected estimator."""
    from state_estimation import estimators
    a = context.launch_configurations
    config = a['config']
    name, source = estimators.resolve(a['estimator'], config)
    est = estimators.load(name)
    m = dict(est['mppi'])
    pose_topic = m['pose_topic']
    # GPU COPY 2026-12-05: a top-level 'delay_comp: <s>' in the config file replaces the estimator's value
    import yaml
    with open(config) as f:
        file_dc = (yaml.safe_load(f) or {}).get('delay_comp')
    dc_note = ''
    if file_dc is not None:
        if isinstance(file_dc, bool) or not isinstance(file_dc, (int, float)) or not 0.0 <= file_dc <= 0.5:
            raise RuntimeError(f"delay_comp in {config} must be a number of seconds in [0, 0.5], got {file_dc!r}")
        dc_note = f" (config file override; estimator {name} has {m['delay_comp']})"
        m['delay_comp'] = float(file_dc)
    log = [LogInfo(msg=f"[race3_real] estimator {name} (from {source}): pose {pose_topic}, "
                       f"pose_offset {m['pose_offset']}, delay_comp {m['delay_comp']}{dc_note}, "
                       f"detector laser_x_offset {m['detector_laser_x_offset']}")]
    if a['check_estimator'].lower() == 'true':
        log.append(LogInfo(msg=estimators.check_running(est)))   # raises (launch stops) on a mismatch
    else:
        log.append(LogInfo(msg='[race3_real] check_estimator false: NOT checking the running localization'))
    log.append(LogInfo(msg=f"[race3_real] dyn_model: {a.get('dyn_model') or '(config file)'}, "
                           f"raceline: {a.get('raceline') or '(from max_steer / v_max)'}"))

    opponent_detector = Node(
        package='mppi',
        executable=PythonExpression(["'opponent_4_car_detector.py' if '",
                                     LaunchConfiguration('detector'),
                                     "' == 'python' else 'opponent_lidar_detector_node_4_car'"]),
        name='opponent_lidar_detector',
        output='screen',
        parameters=[{
            'ego_odom_topic': pose_topic,
            'laser_x_offset': m['detector_laser_x_offset'],   # pf 0.0 (pose = LiDAR), 1A 0.27 (pose = rear axle)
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
        prefix=GPU_PYTHON,            # GPU COPY
        additional_env=GPU_ENV,       # GPU COPY
        parameters=[{
            'track': LaunchConfiguration('map'),
            'wall_map_yaml': map_yaml,
            'waypoint_path': csv_path,
            'pose_offset': m['pose_offset'],   # pf 0.27 (LiDAR -> rear axle), 1A 0.0
            'delay_comp': m['delay_comp'],     # pf 0.20, 1A 0.14 (the assembler already removes ~0.06 s); GPU: config 'delay_comp' wins
            'max_steer': ParameterValue(LaunchConfiguration('max_steer'), value_type=float),
            'max_speed': ParameterValue(max_speed, value_type=float),
            'night_cfg': ParameterValue(LaunchConfiguration('night_cfg'), value_type=str),
            'config_file': LaunchConfiguration('config'),
            # dyn_model:= (2026-12-04): only passed when given; absent = the config file's DYN_MODEL
            **({'dyn_model': a['dyn_model']} if a.get('dyn_model') else {}),
        }],
        # mppi_node hard-codes the sim's topic
        remappings=[('/ego_racecar/odom', pose_topic)],
    )
    return log + [
        opponent_detector,
        opponent_predictor,
        TimerAction(period=3.0, actions=[mppi_controller],
                    condition=IfCondition(LaunchConfiguration('controller'))),
    ]
