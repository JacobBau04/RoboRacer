# Evaluation: two-stage sampler vs plain MPPI

Simulator races comparing four planners against scripted opponents.

| Planner | Node in `mppi/scripts/` | What it is |
|---|---|---|
| `original` | `mppi_node.py` | Two-stage sampler: refines the 3 cheapest rough plans |
| `diverse` | `mppi_node_diverse.py` | Two-stage sampler: refines the current plan, the best left and the best right |
| `plain` | `mppi_node_baseline.py` | Standard MPPI |
| `tuned` | `mppi_node_baseline.py` | Standard MPPI with acceleration noise 1.5 instead of 1.0 |

## Setup

Needs ROS 2, `f1tenth_gym_ros`, and this repo's `mppi` package built. In each new terminal, source your workspace's setup file, then go to this folder.

## Use

| Command | What it does |
|---|---|
| `python3 table.py` | Rebuilds the results table from the recorded races. Also saves it as `results/final_table.csv`, and every race as `results/final_races.csv`. |
| `python3 run.py` | Lists the opponents, planners and seeds. |
| `python3 run.py brake diverse 61` | Runs one race (about 2.5 minutes). |
| `python3 table.py --mine` | Builds the table from your own races. |
| `python3 watch.py brake diverse` | Runs a race you can watch in Foxglove. |

A rerun won't match exactly: the seed fixes the opponent's behaviour, but the planner runs in real time.

## Files

| File | What it holds |
|---|---|
| `params.py` | Every setting of every planner |
| `races.py` | Which races make up each row of the table |
| `sim.py` | Starts the simulator, opponent and planner |
| `sim_tools/` | Opponent drivers, opponent predictions, race recorder, simulator settings |
| `runs/` | Recorded races: `log.csv.gz` (20 rows per second) and `summary.json` |
| `results/` | Result tables |

`runs/` also has races from tuning. Only the ones listed in `races.py` count towards the table.

## How the races work

- Map `levine_blocked`, 120 s per race. The opponent starts 5 m ahead and drives at 1.0 m/s, except the slow one (0.6 m/s).
- Within one seed, every planner faces the same opponent behaviour.
- Steady, slow, weaving, random and two-opponent races: the planner is given the opponent's predicted path, based on its scripted motion.
- Sudden braking and cut-ins: the planner is given the opponent's current speed and position across the track, not what it will do next.
- Real detector: the planner uses the lidar detector and predictor.
- A contact counts as an opponent contact if the cars' centres are within 0.8 m, otherwise as a wall contact.
- A stall is more than 10 s nearly stopped.

## Other results

- `results/tuning.txt`: settings tried on seeds 81-82.
- `results/confirmation.txt`: 36 races per planner on seeds 91-96. Here `div` is the diverse sampler **with the swap rule off**, `p` is plain and `pt` is tuned plain. Tuned plain averaged 335 m, diverse 325 m and plain 308 m.
