#!/usr/bin/env python3
"""One test run for FRENET_PLAN.md, start to finish:
sim -> sim_lev_blocked_debug_launch.py (recorder) -> optional opponent (opp_driver.py) -> drive for
--duration s after the first /drive -> Ctrl+C -> wait for the recorder -> tear down -> append the key
numbers to mppi/data/frenet_trials.csv.

    python3 frenet_trial.py --test A-T1 --agents 1 --duration 90
    python3 frenet_trial.py --test A-T1 --agents 2 --opp-speed 1.85 --duration 150

It runs your installed workspace (~/sim_ws/install), so rebuild after changing code. It refuses to
start if a sim or mppi_node is already running. Logs go to mppi/data/trial_logs/<test>_<n>/.
Adapted from ~/mppi_night/tools/trial.py.
"""
import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

MPPI = Path(__file__).resolve().parents[1]
DATA = MPPI / 'data'
RESULTS = DATA / 'frenet_trials.csv'
BRINGUP_WAYPOINTS = '/home/roboracer/sim_ws/install/mppi_bringup/share/mppi_bringup/waypoints'
DEFAULT_RACELINE = 'frenet/lev_blocked_mincurv.csv'     # = sim_lev_blocked_launch.py's default
ENV = ('source /opt/ros/jazzy/setup.bash && source /home/roboracer/sim_ws/install/setup.bash && '
       'source /home/roboracer/sim_ws/.venv/bin/activate')
FIELDS = ['test', 'run', 'agents', 'opp_speed', 'duration', 'laps', 'lap_sim_mean', 'lap_sim_best',
          'lap_sim_std', 'wall_hits', 'wall_hit_s', 'opp_contacts', 'contact_s', 'ghost_events',
          'encounters', 'overtakes', 'overtake_rate', 'overtaken', 'close_behind_s', 'detect_pct',
          'pred_err_1', 'avg_speed', 'e_mean', 'e_max', 'callback_ms', 'mppi_ms', 'period_ms', 'ess',
          'rtf', 'causes', 'csv', 'note']


def sh(cmd, log):
    """Start `cmd` in bash with the ROS env, in its own session so the whole tree can be stopped."""
    return subprocess.Popen(['bash', '-c', f'{ENV} && exec {cmd}'], stdout=open(log, 'w'),
                            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)


def stop(p, sig=signal.SIGINT, wait=20):
    if p is None or p.poll() is not None:
        return
    try:
        os.killpg(p.pid, sig)
        p.wait(timeout=wait)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()
    except ProcessLookupError:
        pass


def foreign_sim():
    out = subprocess.run(['ps', '-eo', 'pid,cmd'], capture_output=True, text=True).stdout
    return [ln for ln in out.splitlines()
            if ('gym_bridge' in ln or 'mppi_node' in ln) and 'grep' not in ln]


def wait_topic(topic, timeout):
    t_end = time.time() + timeout
    while time.time() < t_end:
        r = subprocess.run(['bash', '-c', f'{ENV} && timeout 5 ros2 topic echo --once {topic} > /dev/null'],
                           capture_output=True)
        if r.returncode == 0:
            return True
    return False


def g(d, *keys):
    for k in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def row_from(run_dir, a):
    r = json.loads((run_dir / 'results.json').read_text())
    m = r.get('mppi') or {}
    opp = r['opponents'].get('A', {})
    dA = r['detector']['per_opponent'].get('A', {})
    pA = r['predictor']['per_opponent'].get('A', {})
    hits = [e for e in r['events'] if e['event'] == 'wall_hit']
    rd = lambda v, n=3: round(v, n) if isinstance(v, float) else v
    return {k: rd(v) for k, v in {
        'test': a.test, 'run': run_dir.name, 'agents': a.agents, 'opp_speed': a.opp_speed,
        'duration': a.duration, 'laps': len(r['laps']),
        'lap_sim_mean': g(r, 'lap_time_sim', 'mean'), 'lap_sim_best': g(r, 'lap_time_sim', 'best'),
        'lap_sim_std': g(r, 'lap_time_sim', 'std'),
        'wall_hits': r['wall_hits'], 'wall_hit_s': sum(h.get('duration_s') or 0 for h in hits),
        'opp_contacts': r['opp_contacts'], 'contact_s': opp.get('contact_s'),
        'ghost_events': r['detector'].get('ghost_events'), 'encounters': opp.get('encounters'),
        'overtakes': opp.get('overtakes'), 'overtake_rate': opp.get('overtake_rate'),
        'overtaken': opp.get('overtaken_by'), 'close_behind_s': opp.get('close_behind_s'),
        'detect_pct': dA.get('detected_pct'), 'pred_err_1': pA.get('err_1s_m'),
        'avg_speed': g(r, 'driving', 'avg_speed_mps'), 'e_mean': g(r, 'driving', 'mean_abs_e_m'),
        'e_max': g(r, 'driving', 'max_abs_e_m'), 'callback_ms': g(m, 'callback_ms', 'mean'),
        'mppi_ms': g(m, 'mppi_ms', 'mean'), 'period_ms': g(m, 'period_ms', 'mean'),
        'ess': g(m, 'ess', 'mean'), 'rtf': g(r, 'driving', 'realtime_factor'),
        'causes': ' | '.join(sorted({(e.get('cause') or '')[:40] for e in r['events']
                                     if e['event'] in ('wall_hit', 'opponent_contact')})),
        'csv': a.raceline or DEFAULT_RACELINE, 'note': a.note}.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test', required=True)
    ap.add_argument('--agents', type=int, default=1)
    ap.add_argument('--opp-speed', type=float, default=0.0)
    ap.add_argument('--raceline', default='',
                    help='raceline for MPPI, detector, predictor and the opponent, relative to '
                         'mppi_bringup/waypoints (default: the launch file default)')
    ap.add_argument('--duration', type=float, default=90.0)
    ap.add_argument('--note', default='')
    a = ap.parse_args()
    tag = f'[{a.test}]'
    if foreign_sim():
        print(f'{tag} ABORT: a sim / mppi_node is already running:\n' + '\n'.join(foreign_sim()), flush=True)
        sys.exit(2)
    n = 1
    while (DATA / 'trial_logs' / f'{a.test}_{n}').exists():
        n += 1
    logs = DATA / 'trial_logs' / f'{a.test}_{n}'
    logs.mkdir(parents=True)
    before = set(p.name for p in DATA.glob('20*'))
    sim = launch = opp = None
    try:
        sim = sh(f'ros2 launch f1tenth_gym_ros gym_bridge_launch.py num_agents:={a.agents} open_foxglove:=false',
                 logs / 'sim.log')
        if not wait_topic('/ego_racecar/odom', 60):
            print(f'{tag} sim did not start', flush=True)
            return
        time.sleep(3)
        note = f'{a.test} run {n}' + (f' opp {a.opp_speed} m/s' if a.agents > 1 else ' solo') + \
               (f' {a.note}' if a.note else '')
        rl_arg = f' raceline:={a.raceline}' if a.raceline else ''
        launch = sh(f"ros2 launch mppi sim_lev_blocked_debug_launch.py 'note:={note}'{rl_arg}", logs / 'mppi.log')
        if a.agents > 1:
            rl = a.raceline or DEFAULT_RACELINE
            csv_arg = f' --csv {BRINGUP_WAYPOINTS}/{rl}'
            opp = sh(f'python3 {MPPI}/tools/opp_driver.py --speed {a.opp_speed}{csv_arg}', logs / 'opp.log')
        if not wait_topic('/drive', 90):
            print(f'{tag} MPPI never drove (see {logs})', flush=True)
            return
        t0 = time.time()
        while time.time() - t0 < a.duration:
            if launch.poll() is not None or sim.poll() is not None:
                print(f'{tag} a process died early (see {logs})', flush=True)
                break
            time.sleep(1)
    finally:
        stop(opp)
        stop(launch, wait=150)          # the recorder converts and analyses before it exits
        stop(sim)
        time.sleep(2)
    new = sorted(set(p.name for p in DATA.glob('20*')) - before)
    if not new or not (DATA / new[-1] / 'results.json').exists():
        print(f'{tag} no results (see {logs})', flush=True)
        return
    run_dir = DATA / new[-1]
    row = row_from(run_dir, a)
    first = not RESULTS.exists()
    with open(RESULTS, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if first:
            w.writeheader()
        w.writerow(row)
    keys = ['run', 'laps', 'lap_sim_mean', 'wall_hits', 'opp_contacts', 'contact_s', 'encounters',
            'overtakes', 'e_mean', 'mppi_ms', 'rtf', 'causes']
    print(f'{tag} ' + ', '.join(f'{k}={row[k]}' for k in keys), flush=True)


if __name__ == '__main__':
    main()
