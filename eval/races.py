"""Which races make up each row of the results table."""
from params import PLANNERS

# How each planner is named in the recorded race folders
SHORT = {'original': 'two', 'diverse': 'div', 'plain': 'p', 'tuned': 'p3'}
SHORT_V = {'original': 'two', 'diverse': 'd0', 'plain': 'p', 'tuned': 'pt'}     # for the VK, VC and VX races

# row of the table: list of (race code, opponent, seeds)
ROWS = {
    'Normal opponents (main)':       [('F3kW', 'weave',  range(21, 26)),
                                      ('F3kR', 'random', range(21, 26)),
                                      ('F3kB', 'steady', range(21, 26))],
    'Normal opponents (second)':     [('D3kW', 'weave',  range(71, 74)),
                                      ('D3kR', 'random', range(71, 74)),
                                      ('D3kB', 'steady', range(71, 74))],
    'Sudden braking':                [('EB', 'brake', range(61, 64)), ('VK', 'brake', range(91, 97))],
    'Sudden cut-ins':                [('EC', 'cutin', range(61, 64)), ('VC', 'cutin', range(91, 97))],
    'Braking + cut-ins':             [('EX', 'chaos', range(61, 64)), ('VX', 'chaos', range(91, 97))],
    'Two opponents':                 [('MW', 'two_weave', range(51, 57)), ('ML', 'two_block', range(51, 57))],
    'Real detector, weaving/random': [('XR', 'random_detector', range(41, 44)),
                                      ('XW', 'weave_detector',  range(41, 44))],
    'Slow opponent (0.6 m/s)':       [('XP', 'slow', range(41, 44))],
}


def all_races():
    """Every race in the table, as (row, opponent, planner, seed, recorded race folder)."""
    for row, groups in ROWS.items():
        for code, opponent, seeds in groups:
            for seed in seeds:
                for planner in PLANNERS:
                    short = (SHORT_V if code.startswith('V') else SHORT)[planner]
                    yield row, opponent, planner, seed, f'h2h_{code}_{short}_r{seed}'
