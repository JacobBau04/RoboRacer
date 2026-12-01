#!/usr/bin/env python3
"""
=========================================================================================
HAIRPIN FIX 2 (2026-12-01): recompute ONLY the speed profile of a raceline CSV.
(Fix 1 = the MPPI sample weights in mppi_node.py mppi_step. Both are needed: in the
closed-loop test either one alone still failed the Houston hairpin.)
The path (x, y, psi, kappa, track widths) is copied unchanged.

Why: on the real car (Houston, race3, 2026-11-30) the tires slide when cornering hard.
IMU yaw rate vs the commanded turn, binned by lateral acceleration a_y:
    a_y < 1.5 m/s^2   -> the car turns ~1.0x what it is told
    a_y 1.5-3         -> ~0.86x
    a_y > 3           -> ~0.76x
race3_raceline.csv was built with mu 0.35 (a_y 3.43), so in the 1.0-1.3 m radius hairpin
(s 43-53) the car only turned ~0.8x, could not hold the line and went wide every time.
Lowering a_y keeps the car where it turns as commanded. min_curv_raceline (the original
generator) is not on this machine, so this only redoes the speed: the line is the same.

Speed profile:
    v_lat(s) = min(v_max, sqrt(a_y / |kappa(s)|))
    then a forward pass (speeding up <= a_x) and a backward pass (braking <= a_brake),
    run around the closed loop twice so the seam at s = 0 is consistent.
    ax column = the resulting dv/dt.

Usage (from the repo root):
    python3 mppi/tools/reprofile_raceline.py \
        mppi_bringup/waypoints/race3/race3_raceline.csv \
        mppi_bringup/waypoints/race3/race3_raceline_ay1p5.csv --a_y 1.5
=========================================================================================
"""
import argparse

import numpy as np


def reprofile(s, kappa, a_y, a_x, a_brake, v_max, v_min):
    n = len(s)
    ds = np.diff(np.append(s, s[-1] + (s[-1] - s[-2])))   # spacing to the next point (even file)
    v = np.minimum(v_max, np.sqrt(a_y / np.maximum(np.abs(kappa), 1e-6)))
    v = np.maximum(v, v_min)
    for _ in range(2):                                      # twice round: the loop is closed
        for i in range(n):                                  # forward: speeding up
            j = (i + 1) % n
            v[j] = min(v[j], np.sqrt(v[i] ** 2 + 2 * a_x * ds[i]))
        for i in range(n - 1, -1, -1):                      # backward: braking
            j = (i + 1) % n
            v[i] = min(v[i], np.sqrt(v[j] ** 2 + 2 * a_brake * ds[i]))
    v_next = np.roll(v, -1)
    ax = (v_next ** 2 - v ** 2) / (2 * ds)
    return v, ax


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('src')
    p.add_argument('dst')
    p.add_argument('--a_y', type=float, required=True, help='max lateral acceleration [m/s^2]')
    p.add_argument('--a_x', type=float, default=3.2, help='max speeding up [m/s^2] (car: 3.2)')
    p.add_argument('--a_brake', type=float, default=3.0, help='max braking [m/s^2] (car: 3.0)')
    p.add_argument('--v_max', type=float, default=3.0, help='top speed [m/s]')
    p.add_argument('--v_min', type=float, default=0.8, help='never ask for less than this [m/s]')
    a = p.parse_args()

    with open(a.src) as f:
        header = [next(f) for _ in range(3)]               # the format has exactly 3 '#' lines
    assert all(h.startswith('#') for h in header), 'expected 3 header lines starting with #'
    W = np.loadtxt(a.src, delimiter=';', comments='#')
    s, kappa = W[:, 0], W[:, 4]
    v, ax = reprofile(s, kappa, a.a_y, a.a_x, a.a_brake, a.v_max, a.v_min)
    W[:, 5], W[:, 6] = v, ax

    t_lap = np.sum(np.diff(np.append(s, s[-1] + (s[-1] - s[-2]))) / v)
    note = (header[1].rstrip('\n') + f' | SPEED REPROFILED (reprofile_raceline.py): a_y={a.a_y}, '
            f'a_x={a.a_x}, a_brake={a.a_brake}, v_max={a.v_max}, v_min={a.v_min}, '
            f'predicted lap {t_lap:.2f} s, source {a.src.split("/")[-1]}\n')
    with open(a.dst, 'w') as f:
        f.write(header[0])
        f.write(note)
        f.write(header[2])
        np.savetxt(f, W, delimiter=';', fmt='%.6f')       # same as min_curv_raceline's files
    print(f'{a.dst}: {len(W)} points, v {v.min():.2f}-{v.max():.2f} m/s, '
          f'max a_y {np.max(v ** 2 * np.abs(kappa)):.2f}, predicted lap {t_lap:.2f} s')


if __name__ == '__main__':
    main()
