"""
Rebuild the results table from the recorded races.

    python3 table.py             from the original races (runs/)
    python3 table.py --mine      from races you reran yourself (my_runs/)
"""
import csv
import os
import sys
import numpy as np
from params import PLANNERS
from races import ROWS, all_races

HERE = os.path.dirname(os.path.abspath(__file__))
LAP = 61.78     # length of the track [m]


def load(folder):
    """Read one race log, or return None if the race hasn't been run."""
    for name in ('log.csv.gz', 'log.csv'):
        if os.path.exists(f'{folder}/{name}') and os.path.exists(f'{folder}/summary.json'):
            return np.genfromtxt(f'{folder}/{name}', delimiter=',', names=True)
    return None


def measure(log):
    """Work out the results of one race from its log (20 rows per second)."""
    # Rolling backward over the start line and forward again counts as a lap it didn't drive. Undo that.
    jumps = np.diff(log['ego_s'])
    false_laps = int((jumps > LAP / 2).sum() - (jumps < -LAP / 2).sum())
    distance = log['ego_s'][-1] - LAP * false_laps

    # ego_coll counts up by one each time the car starts touching something
    contacts = np.where(np.diff(log['ego_coll']) > 0)[0] + 1
    with_opponent = int((log['center_dist'][contacts] < 0.8).sum())

    # Stalled: nearly stopped for more than 10 s in total, not counting the start
    step = np.diff(log['t'], prepend=0)
    stopped = step[(np.abs(log['ego_v']) < 0.3) & (log['t'] > 3)].sum()

    return {'distance_m': round(float(distance), 1),
            'wall_contacts': len(contacts) - with_opponent,
            'opponent_contacts': with_opponent,
            'stalled': int(stopped > 10)}


finished = {}       # results already worked out, so each log is only read once


def result_of(folder):
    """The results of one race, or None if it hasn't been run."""
    if folder not in finished:
        log = load(folder)
        if log is None:
            return None
        finished[folder] = measure(log)
    return finished[folder]


def show_table(runs, show=True):
    """Build the table, save it, and print it if `show` is True."""
    results = []
    for row, opponent, planner, seed, race in all_races():
        result = result_of(f'{runs}/{race}')
        if result is not None:
            results.append({'row': row, 'planner': planner, 'opponent': opponent, 'seed': seed,
                            **result, 'race': race})

    table = []      # one line per scenario and planner
    lines = ['Each box: average distance, total contacts (wall + opponent), stalls, number of races.', '',
             '| Scenario | ' + ' | '.join(PLANNERS) + ' |', '|---' * (len(PLANNERS) + 1) + '|']
    for row in ROWS:
        boxes = []
        for planner in PLANNERS:
            mine = [r for r in results if r['row'] == row and r['planner'] == planner]
            if not mine:
                boxes.append('not run')
                continue
            distance = np.mean([r['distance_m'] for r in mine])
            contacts = sum(r['wall_contacts'] + r['opponent_contacts'] for r in mine)
            stalls = sum(r['stalled'] for r in mine)
            boxes.append(f'{distance:.0f} m, {contacts}, {stalls} ({len(mine)} races)')
            table.append({'scenario': row, 'planner': planner, 'average_distance_m': round(float(distance), 1),
                          'total_contacts': contacts, 'stalls': stalls, 'races': len(mine)})
        lines.append(f'| {row} | ' + ' | '.join(boxes) + ' |')
    if show:
        print('\n'.join(lines))

    # Save it: the recorded races go in results/, your own go in my_runs/
    if results:
        folder = f'{HERE}/results' if runs.endswith('/runs') else runs
        save_csv(f'{folder}/final_table.csv', table)
        save_csv(f'{folder}/final_races.csv', results)
        with open(f'{folder}/final_table.md', 'w') as f:
            f.write('\n'.join(lines) + '\n')
        if show:
            print(f'\nSaved final_table.csv and final_races.csv in {folder}')


def save_csv(file, rows):
    with open(file, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    show_table(f'{HERE}/my_runs' if '--mine' in sys.argv else f'{HERE}/runs')
