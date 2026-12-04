"""Testing aid: sim_lev_blocked_launch.py (detector, predictor, MPPI) plus a recorder that
saves a diagnosis of the run to mppi/data/<date_time>/ when you press Ctrl+C.

Start the sim first (gym_bridge_launch.py, num_agents:=2 for one opponent), then:
    ros2 launch mppi sim_lev_blocked_debug_launch.py
    ros2 launch mppi sim_lev_blocked_debug_launch.py note:="U_STD steer 0.25 -> 0.15"
    ros2 launch mppi sim_lev_blocked_debug_launch.py keep_bag:=true   # also keep the rosbag

It runs the nodes exactly as sim_lev_blocked_launch.py does (that file is included, so the
two stay in sync), plus publish_debug:=true for mppi_node (/mppi/stats, /mppi/config).
The recorder is tools/run_recorder.py; run it with the .venv active (matplotlib).
"""
import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, GroupAction, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import SetParameter

INCLUDED = 'shafaa_sim_race3_launch.py'


def find_recorder():
    """tools/ is not installed, so find it in the source tree (<workspace>/src/...)."""
    here = Path(__file__).resolve().parents[1] / 'tools' / 'run_recorder.py'
    if here.exists():                      # running from source / symlink install
        return here
    # the workspace: above the install folder (<ws>/install/mppi/share/mppi), or where
    # ros2 launch was started (usually ~/sim_ws)
    roots = [Path(get_package_share_directory('mppi')).parents[3], Path.cwd()]
    for root in roots:
        for depth in ('*', '*/*', '*/*/*'):
            for hit in (root / 'src').glob(f'{depth}/tools/run_recorder.py'):
                pkg = hit.parents[1] / 'package.xml'
                if pkg.is_file() and '<name>mppi</name>' in pkg.read_text():
                    return hit
    raise FileNotFoundError('could not find mppi/tools/run_recorder.py under '
                            + ' or '.join(str(r / 'src') for r in roots))


def generate_launch_description():
    included = os.path.join(get_package_share_directory('mppi'), 'launch', INCLUDED)
    return LaunchDescription([
        DeclareLaunchArgument('night_cfg', default_value='{}'),
        DeclareLaunchArgument('delay_comp', default_value='0.2'),
        DeclareLaunchArgument('raceline', default_value='race3/race3_raceline.csv'),
        DeclareLaunchArgument('note', default_value='',
                              description='free-text note saved with the run'),
        DeclareLaunchArgument('keep_bag', default_value='false',
                              description='keep the raw rosbag in the run folder'),
        # the recorder first, so the recording starts before MPPI drives
        ExecuteProcess(
            # 'python3' from PATH = your .venv when it is active (ros2 launch itself runs on
            # /usr/bin/python3, whose matplotlib is broken by NumPy 2)
            cmd=['python3', str(find_recorder()),
                 # one argument "--note=<text>", so an empty note stays valid
                 ['--note=', LaunchConfiguration('note')],
                 ['--keep-bag=', LaunchConfiguration('keep_bag')]],
            output='screen',
            additional_env={'PYTHONUNBUFFERED': '1'},
            # after Ctrl+C give it time to convert the bag and draw the plots
            sigterm_timeout='90',
        ),
        # scoped, so publish_debug only reaches the nodes of the included launch
        GroupAction([
            SetParameter(name='publish_debug', value=True),
            IncludeLaunchDescription(PythonLaunchDescriptionSource(included)),
        ], scoped=True),
    ])
