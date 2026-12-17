#!/usr/bin/env python3
"""Cross-platform run_all (Windows / Mac / Linux, no ROS): the same 4 fits as run_all.sh, on a folder of run folders.

    python run_all.py --data ../data [--jobs 2] [--out ../results]

--data: a folder holding 2026-12-06_*/raw.npz (the portable bundle's data/; on the Jetson both
~/f1tenth_gpu_ws/src/RoboRacer_B_est/mppi/data and ../derived). Dropped as in run_all.sh: 11-50-15 (weave slide),
12-48-42 (orphan recorder, duplicates other runs); 12-08-03 61-77 s (wall hit). Needs python 3.9+, numpy, matplotlib.
"""
import argparse
import glob
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DROP = ('2026-12-06_11-50-15', '2026-12-06_12-48-42')
JOBS = [
    ('fit_steady_h1', ['--start', 'steady', '--loro', '--pair', '--grip', '--png', '{out}/fit_steady_h1.png']),
    ('fit_gyro_h1', ['--start', 'gyro', '--loro', '--pair', '--grip', '--png', '{out}/fit_gyro_h1.png']),
    ('fit_steady_h2', ['--start', 'steady', '--horizon', '2.0', '--every', '0.2']),
    ('fit_gyro_h2', ['--start', 'gyro', '--horizon', '2.0', '--every', '0.2']),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', nargs='+', default=[os.path.join(HERE, '..', 'data')])
    ap.add_argument('--out', default=os.path.join(HERE, '..', 'results'))
    ap.add_argument('--jobs', type=int, default=2, help='fits at a time (each uses one core, ~0.4 GB)')
    ap.add_argument('--only', default='', help='comma list of job names, e.g. fit_steady_h1')
    a = ap.parse_args()
    runs = sorted({os.path.abspath(os.path.dirname(p)) for d in a.data
                   for p in glob.glob(os.path.join(d, '2026-12-06_*', 'raw.npz'))},
                  key=os.path.basename)
    runs = [r for r in runs if os.path.basename(r) not in DROP]
    if not runs:
        sys.exit(f'no 2026-12-06_*/raw.npz under {a.data}')
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, 'runs_used.txt'), 'w') as f:
        f.write('\n'.join(runs) + '\n')
    print(f'{len(runs)} runs; results -> {os.path.abspath(a.out)}')
    jobs = [j for j in JOBS if not a.only or j[0] in a.only.split(',')]
    todo, running = list(jobs), []
    while todo or running:
        while todo and len(running) < a.jobs:
            name, args = todo.pop(0)
            cmd = [sys.executable, os.path.join(HERE, 'tyre_fit_mf.py'), *runs,
                   '--exclude-window', '2026-12-06_12-08-03:61-77',
                   *[x.format(out=a.out) for x in args], '--json', os.path.join(a.out, name + '.json')]
            fh = open(os.path.join(a.out, name + '.txt'), 'w')
            running.append((name, subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT), fh, time.time()))
            print(f'{time.strftime("%H:%M:%S")} started {name}')
        time.sleep(2)
        for item in list(running):
            name, p, fh, t0 = item
            if p.poll() is not None:
                fh.close()
                running.remove(item)
                print(f'{time.strftime("%H:%M:%S")} {name} done (exit {p.returncode}, {(time.time() - t0) / 60:.1f} min)')
    print('all done; read', os.path.join(a.out, 'fit_steady_h1.txt'))


if __name__ == '__main__':
    main()
