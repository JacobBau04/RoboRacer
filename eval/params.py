"""
Every setting of every planner in the results table.

Edit a number here and run.py will use it. '-' means that planner doesn't use the setting.
"""

NODES = {     # planner: (file for one opponent, file for two opponents), in mppi/scripts/
    'original': ('mppi_node.py',          'mppi_node_multi.py'),            # two-stage sampler
    'diverse':  ('mppi_node_diverse.py',  'mppi_node_multi_diverse.py'),    # always refines: current plan, best left, best right
    'plain':    ('mppi_node_baseline.py', 'mppi_node_multi_baseline.py'),   # normal MPPI
    'tuned':    ('mppi_node_baseline.py', 'mppi_node_multi_baseline.py'),   # normal MPPI with more acceleration noise
}

PLANNERS = ['original', 'diverse', 'plain', 'tuned']

PARAMS = {
    # ------------------------------------------------------------------------------------------
    # Setting                     original      diverse       plain         tuned
    # ------------------------------------------------------------------------------------------

    # THE ONES THAT DIFFER
    'U_STD':                     ('-',          '-',          (1.0, 0.12),  (1.5, 0.12)),   # random noise: (acceleration, steering)
    'T':                         ('-',          '-',          3000,         3000),          # number of rollouts (plain)
    'TOTAL_ROLLOUTS':            (3000,         3000,         '-',          '-'),           # number of rollouts (samplers), split over the 3 plans
    'SIDE_MIN':                  ('-',          0.15,         '-',          '-'),           # how far left/right a plan must go [m]

    # SAMPLER ONLY: making the rough plans
    'FEW_SAMPLES':               (20,           20,           '-',          '-'),           # number of random rough plans
    'SEARCH_STD':                ((1.0, 0.35),  (1.0, 0.35),  '-',          '-'),           # their noise: (acceleration, steering)
    'SEARCH_KNOTS':              (4,            4,            '-',          '-'),           # random points blended into each rough plan
    'LANE_WIDTH':                (0.4,          0.4,          '-',          '-'),           # lane change width [m]
    'HALF_TIME':                 (0.5,          0.5,          '-',          '-'),           # time steering each way in a lane change [s]

    # SAMPLER ONLY: rejecting plans that get too close
    'WALL_SAMPLING_RADIUS':      (0.46,         0.46,         '-',          '-'),           # wall distance that scores 0 [m]
    'WALL_SIGMA':                (0.05,         0.05,         '-',          '-'),           # how quickly the wall score rises after that [m]
    'OPPONENT_SAMPLING_RADIUS':  (0.46,         0.46,         '-',          '-'),           # opponent distance that scores 0 [m]
    'OPPONENT_SIGMA':            (0.1,          0.1,          '-',          '-'),           # how quickly the opponent score rises after that [m]
    'KILL_THRESHOLD':            (0.5,          0.5,          '-',          '-'),           # plans scoring below this are rejected

    # SAMPLER ONLY: refining and choosing
    'TOP_TRAJECTORIES':          (3,            3,            '-',          '-'),           # rough plans that get refined
    'ROLL_STD':                  ((1.0, 0.12),  (1.0, 0.12),  '-',          '-'),           # refinement noise: (acceleration, steering)
    'STRATEGY_SWAP_THRESHOLD':   (10.0,         10.0,         '-',          '-'),           # swap rule: how close in cost the top 2 plans must be

    # MPPI
    'H':                         (20,           20,           20,           20),            # steps planned ahead
    'DT':                        (0.1,          0.1,          0.1,          0.1),           # time per step [s]
    'INTEGRATOR':                ('rk4',        'rk4',        'rk4',        'rk4'),         # how motion is simulated
    'WEIGHTING':                 ('ess',        'ess',        'ess',        'ess'),         # how rollouts are weighted
    'WEIGHT_ESS':                (50.0,         50.0,         50.0,         50.0),          # roughly how many rollouts share the weight
    'WEIGHT_PER_STEP':           (False,        False,        False,        False),         # weight each step separately

    # CAR LIMITS
    'MAX_SPEED':                 (3.0,          3.0,          3.0,          3.0),           # [m/s]
    'MIN_SPEED':                 (-1.0,         -1.0,         -1.0,         -1.0),          # [m/s], negative = can reverse
    'MAX_ACCEL':                 (3.0,          3.0,          3.0,          3.0),           # [m/s^2]
    'MIN_ACCEL':                 (-3.0,         -3.0,         -3.0,         -3.0),          # [m/s^2]
    'MAX_STEER':                 (0.4189,       0.4189,       0.4189,       0.4189),        # [rad]
    'MIN_STEER':                 (-0.4189,      -0.4189,      -0.4189,      -0.4189),       # [rad]
    'WB':                        (0.33,         0.33,         0.33,         0.33),          # wheelbase [m]
    'REF_V_SCALE':               (1.0,          1.0,          1.0,          1.0),           # scales the raceline speed

    # COSTS (higher = avoids it more)
    'TRACK_D_PENALTY':           (0.25,         0.25,         0.25,         0.25),          # being left/right of the raceline
    'TRACK_LAG_PENALTY':         (0.25,         0.25,         0.25,         0.25),          # being ahead/behind on the raceline
    'HEADING_PENALTY':           (0.5,          0.5,          0.5,          0.5),           # pointing the wrong way
    'VELOCITY_PENALTY':          (1,            1,            1,            1),             # wrong speed
    'WALL_AVOIDANCE_PENALTY':    (600.0,        600.0,        600.0,        600.0),         # close to a wall
    'OPPONENT_AVOIDANCE_PENALTY': (450.0,       450.0,        450.0,        450.0),         # close to the opponent
    'ACCELLERATION_PENALTY':     (0.1,          0.1,          0.1,          0.1),           # jerky acceleration
    'STEERING_ANGLE_PENALTY':    (0.1,          0.1,          0.1,          0.1),           # jerky steering
    'PROGRESS_PENALTY':          (0,            0,            0,            0),             # progress along the track (0 = off)

    # SAFETY DISTANCES
    'CAR_RADIUS':                (0.16,         0.16,         0.16,         0.16),          # half the car's width [m]
    'WALL_BUBBLE':               (0.15,         0.15,         0.15,         0.15),          # extra space from walls [m]
    'OPPONENT_BUBBLE':           (0.15,         0.15,         0.15,         0.15),          # extra space from the opponent [m]
    'FRONT_WALL':                (0.30,         0.30,         0.30,         0.30),          # also check walls this far ahead of the rear axle [m]
    'OPP_BODY':                  (True,         True,         True,         True),          # check the opponent against 3 points on the car
    'OPP_BODY_R':                (0.45,         0.45,         0.45,         0.45),          # contact distance for those points [m]

    # PASSING: the raceline matters less near an opponent
    'D_RAMP':                    (True,         True,         True,         True),          # turn this on
    'W_D_NEAR':                  (0.05,         0.05,         0.05,         0.05),          # replaces TRACK_D_PENALTY close to the opponent
    'D_FAR':                     (3.0,          3.0,          3.0,          3.0),           # starts at this gap behind it [m]
    'D_NEAR':                    (0.58,         0.58,         0.58,         0.58),          # full effect at this gap [m]
    'MERGE_START':               (0.58,         0.58,         0.58,         0.58),          # after passing, starts fading [m]
    'MERGE_END':                 (1.16,         1.16,         1.16,         1.16),          # after passing, fully off [m]

    # FOLLOWING: slow down behind an opponent
    'FOLLOW_CAP':                (True,         True,         True,         True),          # turn this on
    'FOLLOW_MARGIN':             (1.0,          1.0,          1.0,          1.0),           # allowed to go this much faster than it [m/s]
    'FOLLOW_DECEL':              (2.0,          2.0,          2.0,          2.0),           # assumed braking [m/s^2]
    'FOLLOW_BUFFER_M':           (1.0,          1.0,          1.0,          1.0),           # extra gap [m]

    # CAR SIZE
    'EGO_REAR_M':                (0.12,         0.12,         0.12,         0.12),          # rear axle to rear bumper [m]
    'EGO_FRONT_M':               (0.46,         0.46,         0.46,         0.46),          # rear axle to front bumper [m]
    'OPP_HALF_M':                (0.29,         0.29,         0.29,         0.29),          # half the opponent's length [m]
}
# Left out because nothing uses them: NX and NU (fixed sizes), LAMBDA, TRACK_DEVIATION_PENALTY, SCORE_TEMPERATURE


def settings_for(planner):
    """All the settings one planner uses, as {name: value}."""
    column = PLANNERS.index(planner)
    return {name: values[column] for name, values in PARAMS.items() if values[column] != '-'}
