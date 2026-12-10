"""
Watch a planner race one of the test opponents.

    python3 watch.py OPPONENT                  only the opponent drives
    python3 watch.py OPPONENT PLANNER          the planner races it
    python3 watch.py OPPONENT PLANNER SEED     with a different random pattern

Press Ctrl+C to stop.
"""
import signal
import sys
from params import PLANNERS
from sim import Race, check_ready

OPPONENTS = {
    'steady':    'drives the racing line at 1 m/s',
    'slow':      'drives the racing line at 0.6 m/s',
    'weave':     'weaves side to side',
    'random':    'swerves and changes speed randomly',
    'brake':     'brakes suddenly',
    'cutin':     'cuts in suddenly',
    'chaos':     'brakes and cuts in suddenly',
    'two_weave': 'two opponents, both weaving',
    'two_block': 'two opponents, one weaving and one on the racing line',
}


def main():
    opponent = sys.argv[1] if len(sys.argv) > 1 else None
    planner = sys.argv[2] if len(sys.argv) > 2 else None
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 61

    if opponent not in OPPONENTS or (planner and planner not in PLANNERS):
        print(__doc__)
        print('Opponents:')
        for name, description in OPPONENTS.items():
            print(f'    {name:10} {description}')
        print('Planners:', ', '.join(PLANNERS))
        return

    check_ready()
    race = Race(planner, opponent, seed, watch=True)
    print(f'{opponent}: {OPPONENTS[opponent]}. Starting, this takes a little while...')
    print(f'If no browser opens, connect Foxglove to ws://localhost:8765. Logs: {race.folder}')
    try:
        race.run()
        print('Running. Press Ctrl+C to stop.')
        signal.pause()
    except KeyboardInterrupt:
        print('\nStopping...')
    except RuntimeError as problem:
        print('FAILED:', problem)
    finally:
        race.stop()


main()
