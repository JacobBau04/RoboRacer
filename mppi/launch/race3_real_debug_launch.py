"""shafaa_race3_real_launch.py (detector, predictor, MPPI on the real car) plus a recorder that
saves a diagnosis of the run to mppi/data/<date_time>/ when you press Ctrl+C.

Start bringup and the particle filter first (see shafaa_race3_real_launch.py), then:
    ros2 launch mppi race3_real_debug_launch.py
    ros2 launch mppi race3_real_debug_launch.py note:="first solo laps, MAX_SPEED 2.5"
    ros2 launch mppi race3_real_debug_launch.py keep_bag:=false     # drop the rosbag
    ros2 launch mppi race3_real_debug_launch.py raceline:=race3/<other>.csv

The real-car counterpart of sim_lev_blocked_debug_launch.py: the nodes run exactly as in
shafaa_race3_real_launch.py (included, so the two stay in sync), plus publish_debug:=true for
mppi_node (/mppi/stats, /mppi/config). The recorder is tools/run_recorder_real.py. It
writes the same report as the sim recorder (run_analysis.py), and also car_summary.txt and
car.png: battery, VESC current and faults, commanded vs wheel speed, when the operator
took over, and localization rate, spread and jumps.
keep_bag defaults to true here, because a real run can't be repeated. The bag also holds
/scan, /map and /tf for replaying in Foxglove.
"""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, GroupAction, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import SetParameter

INCLUDED = 'shafaa_race3_real_launch.py'
RECORDER = 'run_recorder_real.py'


def find_recorder():
    """tools/ is not installed, so find it in the source tree (<workspace>/src/...)."""
    here = Path(__file__).resolve().parents[1] / 'tools' / RECORDER
    if here.exists():                      # running from source / symlink install
        return here
    roots = [Path(get_package_share_directory('mppi')).parents[3], Path.cwd()]
    for root in roots:
        for depth in ('*', '*/*', '*/*/*'):
            for hit in (root / 'src').glob(f'{depth}/tools/{RECORDER}'):
                pkg = hit.parents[1] / 'package.xml'
                if pkg.is_file() and '<name>mppi</name>' in pkg.read_text():
                    return hit
    raise FileNotFoundError(f'could not find mppi/tools/{RECORDER} under '
                            + ' or '.join(str(r / 'src') for r in roots))


def generate_launch_description():
    # next to this file: works from source, symlink install and plain install
    included = str(Path(__file__).resolve().parent / INCLUDED)
    return LaunchDescription([
        DeclareLaunchArgument('note', default_value='',
                              description='free-text note saved with the run'),
        DeclareLaunchArgument('keep_bag', default_value='true',
                              description='keep the raw rosbag in the run folder'),
        # the recorder first, so the recording starts before MPPI drives
        ExecuteProcess(
            cmd=['python3', str(find_recorder()),
                 ['--note=', LaunchConfiguration('note')],
                 ['--keep-bag=', LaunchConfiguration('keep_bag')]],
            output='screen',
            additional_env={'PYTHONUNBUFFERED': '1'},
            # after Ctrl+C give it time to convert the bag and draw the plots
            sigterm_timeout='120',
        ),
        # scoped, so publish_debug only reaches the nodes of the included launch
        GroupAction([
            SetParameter(name='publish_debug', value=True),
            IncludeLaunchDescription(PythonLaunchDescriptionSource(included)),
        ], scoped=True),
    ])
