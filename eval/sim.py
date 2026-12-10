"""Starts the simulator, an opponent and a planner. Used by run.py and watch.py."""
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from params import NODES, settings_for

# ---------------------------------------------------------------- file locations

EVAL = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(EVAL)
NODE_FOLDER = REPO + '/mppi/scripts'
TOOLS = EVAL + '/sim_tools'         # opponent drivers, race recorder and simulator settings
RACELINE = REPO + '/mppi_bringup/waypoints/old/lev_testing/lev_blocked.csv'
MAP = REPO + '/mppi_bringup/maps/levine_blocked.yaml'

RACE_SECONDS = 120

# ---------------------------------------------------------------- the opponents


def weave_time(seed):
    return 3.0 + (seed % 3) * 0.75


def opponent_settings(opponent, seed):
    """What one opponent does: speed, weave width [m], time per weave [s], start delay [s], behavior."""
    steady = {'speed': 1.0, 'width': 0, 'time': 4, 'delay': 0, 'mode': None}
    weave = {**steady, 'width': 0.35, 'time': weave_time(seed)}
    return {
        'steady': [steady],
        'slow':   [{**steady, 'speed': 0.6}],
        'weave':  [{**weave, 'mode': 'weave'}],
        'random': [{**weave, 'time': 4, 'mode': 'random'}],
        'brake':  [{**steady, 'mode': 'brake'}],
        'cutin':  [{**steady, 'mode': 'cutin'}],
        'chaos':  [{**steady, 'mode': 'chaos'}],
        'two_weave': [weave, {**weave, 'time': round(1.45 * weave_time(seed), 2), 'delay': 1.3}],
        'two_block': [weave, steady],
    }[opponent.replace('_detector', '')]


# ---------------------------------------------------------------- starting and stopping programs


class Race:
    """
    planner: None means only the opponent drives
    watch:   True opens Foxglove. False runs without a window and records the race.
    """

    def __init__(self, planner, opponent, seed, watch, folder=None):
        self.planner, self.opponent, self.seed, self.watch = planner, opponent, seed, watch
        self.folder = folder or tempfile.mkdtemp()      # where logs go
        self.programs = []
        os.makedirs(self.folder, exist_ok=True)

    def start(self, name, command, **settings):
        """Start a program in the background. `settings` are passed as environment variables."""
        env = {k: v for k, v in os.environ.items() if not k.startswith(('OPP_', 'WEAVE_'))}
        env['PYTHONUNBUFFERED'] = '1'
        if not self.watch:      # keep recorded races separate from anything else running
            env.update(ROS_DOMAIN_ID='77', ROS_LOCALHOST_ONLY='1')
        env.update({k: str(v) for k, v in settings.items()})
        with open(f'{self.folder}/{name}.log', 'w') as log:
            program = subprocess.Popen([str(c) for c in command], env=env, stdout=log, stderr=log,
                                       start_new_session=True)
        self.programs.append(program)
        return program

    def stop(self):
        for sig, wait in ((signal.SIGINT, 3), (signal.SIGKILL, 2)):
            for program in self.programs:
                try:
                    os.killpg(program.pid, sig)
                except ProcessLookupError:
                    pass
            time.sleep(wait)

    # ------------------------------------------------------------ the race

    def run(self):
        """Start everything. A recorded race returns when it's over."""
        cars = opponent_settings(self.opponent, self.seed)
        two = len(cars) == 2
        sudden = self.opponent in ('brake', 'cutin', 'chaos')

        # Settings for each opponent, shared by its driver and its predictor
        now = time.time()
        for number, car in enumerate(cars, 1):
            suffix = '' if number == 1 else '2'
            car['settings'] = {'OPP_SEED': self.seed, 'OPP_BASE_V': car['speed'], 'WEAVE_T0': now + car['delay'],
                               'WEAVE_AMP': car['width'], 'WEAVE_PERIOD': car['time'], 'OPP_TAG': number,
                               'OPP_ODOM': f'/opp_racecar{suffix}/odom', 'OPP_DRIVE': f'/opp_drive{suffix}',
                               'PRED_TOPIC': f'/opponent{suffix}/predicted_path'}
            if car['mode']:
                car['settings']['OPP_MODE'] = car['mode']

        # 1. The simulator
        config = 'sim_multi.yaml' if two else 'sim_h2h.yaml'
        self.start('gym', ['ros2', 'launch', 'f1tenth_gym_ros', 'gym_bridge_launch.py',
                           f'config:={TOOLS}/{config}', f'open_foxglove:={str(self.watch).lower()}'])
        time.sleep(8)

        if self.planner:
            # 2. What tells the planner where the opponent is going
            if self.opponent.endswith('_detector'):     # the real lidar detector and predictor
                ros_args = ['--ros-args', '-p', f'waypoint_path:={RACELINE}', '-p', 'waypoint_path_absolute:=true']
                self.start('detector', ['ros2', 'run', 'mppi', 'opponent_lidar_detector_node', *ros_args,
                                        '-p', 'laser_x_offset:=0.275'])
                self.start('predictor', ['ros2', 'run', 'mppi', 'opponent_predictor_node.py', *ros_args])
            else:
                # Sudden opponents: only their current motion. Otherwise: their exact path.
                program = 'oracle_pred_m.py' if two else 'oracle_pred_x.py' if sudden else 'oracle_pred.py'
                for number, car in enumerate(cars, 1):
                    self.start(f'predictor{number}', ['python3', f'{TOOLS}/{program}', RACELINE], **car['settings'])

            # 3. The recorder. Its clock starts when the planner starts driving.
            if not self.watch:
                recorder = self.start('monitor', ['python3', f'{TOOLS}/{"monitor_m.py" if two else "monitor.py"}',
                                                  RACELINE, MAP, RACE_SECONDS, self.folder])
                time.sleep(4)

            # 4. The planner
            self.start('planner', ['python3', self.planner_file(two), '--ros-args', '-p', 'track:=levine_blocked',
                                   '-p', f'wall_map_yaml:={MAP}', '-p', f'waypoint_path:={RACELINE}'],
                       PYTHONPATH=NODE_FOLDER + ':' + os.environ.get('PYTHONPATH', ''))
            self.wait_for_planner()

        # 5. The opponent
        for number, car in enumerate(cars, 1):
            weave = [car['speed'], car['width'], car['time']]
            if two:
                command = ['opp_weave_m.py', RACELINE, *weave]
            elif sudden:
                command = ['opp_weave_x.py', RACELINE, *weave]
            elif car['mode']:
                command = ['opp_weave.py', RACELINE, *weave]
            else:
                command = ['opp_pp.py', RACELINE, car['speed']]
            self.start(f'opponent{number}', ['python3', f'{TOOLS}/{command[0]}', *command[1:]], **car['settings'])

        # 6. Wait for a recorded race to finish
        if not self.watch:
            recorder.wait(timeout=RACE_SECONDS + 60)

    def planner_file(self, two):
        """Make a copy of the planner's node with its settings from params.py filled in."""
        name = NODES[self.planner][1 if two else 0]
        with open(f'{NODE_FOLDER}/{name}') as f:
            code = f.read()
        for setting, value in settings_for(self.planner).items():
            # Replace the value on lines like "    U_STD: tuple = (1.0, 0.12)  # comment"
            code, found = re.subn(rf'^(    {setting}(?:: \w+)? *= *)[^#\n]*',
                                  lambda line: line[1] + repr(value) + '  ', code, count=1, flags=re.MULTILINE)
            if not found:
                sys.exit(f"{setting} isn't in {name}")
        file = f'{self.folder}/{self.planner}.py'
        with open(file, 'w') as f:
            f.write(code)
        return file

    def wait_for_planner(self):
        """Wait until the planner sends its first drive command."""
        env = os.environ if self.watch else {**os.environ, 'ROS_DOMAIN_ID': '77', 'ROS_LOCALHOST_ONLY': '1'}
        try:
            subprocess.run(['ros2', 'topic', 'echo', '--once', '/drive'], env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f'the planner never started, see {self.folder}/planner.log')


def check_ready():
    """Stop with a clear message if a race can't be run right now."""
    if shutil.which('ros2') is None:
        sys.exit('Load ROS and your workspace first (source its setup file), then try again.')
    if subprocess.run(['pgrep', '-f', '^[^ ]*python3 [^ ]*/f1tenth_gym_ros/gym_bridge '], stdout=subprocess.DEVNULL).returncode == 0:
        sys.exit('A simulator is already running. Stop it first, or wait for it to finish.')
    # Closing the terminal stops everything, like Ctrl+C
    signal.signal(signal.SIGTERM, lambda *_: sys.exit())
    signal.signal(signal.SIGHUP, lambda *_: sys.exit())
