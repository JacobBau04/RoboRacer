"""
Run the races in the results table, using the settings in params.py.
Each race takes about 2.5 minutes.

    python3 run.py                     list the opponents and planners
    python3 run.py brake diverse 61    one race: opponent, planner, seed
    python3 run.py brake diverse       every seed
    python3 run.py brake               every planner
    python3 run.py all                 the whole table (about 12 hours)

It updates my_runs/final_table.csv after every race, and prints the table at the end. Races you've already run are skipped, so you can
stop and continue later. Delete my_runs/ to start over.
"""
import os
import subprocess
import sys
from params import PLANNERS
from races import all_races
from sim import EVAL, Race, check_ready
from table import result_of, show_table


def list_options():
    print(__doc__)
    print('Planners: ', ', '.join(PLANNERS))
    print('Opponents and seeds:')
    seeds = {}
    for _, opponent, _, seed, _ in all_races():
        seeds.setdefault(opponent, set()).add(seed)
    for opponent, numbers in seeds.items():
        print(f'    {opponent:16}', *sorted(numbers))


def main():
    # What to run: opponent, then planner, then seed
    wanted = sys.argv[1:]
    races = [race for race in all_races()
             if wanted and wanted[0] in ('all', race[1])
             and (len(wanted) < 2 or wanted[1] == race[2])
             and (len(wanted) < 3 or wanted[2] == str(race[3]))]
    if not races:
        list_options()
        return

    check_ready()
    for number, (_, opponent, planner, seed, name) in enumerate(races, 1):
        print(f'[{number}/{len(races)}] {planner} vs {opponent}, seed {seed}: ', end='', flush=True)
        folder = f'{EVAL}/my_runs/{name}'

        if result_of(folder) is None:       # not run yet
            race = Race(planner, opponent, seed, watch=False, folder=folder)
            try:
                race.run()
            except (RuntimeError, subprocess.TimeoutExpired) as problem:
                print('FAILED:', problem)
                continue
            finally:
                race.stop()

        result = result_of(folder)
        print(result or f'FAILED, see the logs in {folder}', flush=True)
        show_table(f'{EVAL}/my_runs', show=False)       # update the CSVs after every race

    # Show the table from every race you've run so far
    print()
    show_table(f'{EVAL}/my_runs')


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nStopped.')
