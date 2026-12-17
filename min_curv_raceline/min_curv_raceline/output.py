"""Writing the raceline files and plotting the result."""
import os

import numpy as np


def write_tum_csv(path, s, xy, psi, kappa, v, a_x, info=''):
    """TUM-style raceline: s; x; y; psi; kappa; vx; ax (semicolon separated).
    info = one line of settings that made this line, added as a '#' comment."""
    data = np.column_stack([s, xy[:, 0], xy[:, 1], psi, kappa, v, a_x])
    header = ('psi: ROS convention, atan2(dy, dx), 0 = +x, CCW positive\n'
              + (f'{info}\n' if info else '')
              + 's_m; x_m; y_m; psi_rad; kappa_radpm; vx_mps; ax_mps2')
    np.savetxt(path, data, delimiter='; ', fmt='%.6f', header=header, comments='# ')


def write_lev_blocked_csv(path, s, xy, psi, kappa, v, a_x, w_right, w_left, info=''):
    """The RoboRacer MPPI raceline format (same as mppi_bringup/.../lev_blocked.csv):
    9 columns  s_m; x_m; y_m; psi_rad; kappa_radpm; vx_mps; ax_mps2; w_tr_right_m; w_tr_left_m
    ';' separated, exactly 3 '#' header lines (Raceline Studio skips 3), column names last.
    MPPI reads x, y, psi, vx; the opponent detector s, x, y, psi; the predictor s, x, y, psi, vx.
    psi: ROS convention (atan2(dy, dx), 0 = +x). Rows evenly spaced, first point not repeated."""
    data = np.column_stack([s, xy[:, 0], xy[:, 1], psi, kappa, v, a_x, w_right, w_left])
    header = ('psi: ROS convention, atan2(dy, dx), 0 = +x, CCW positive; evenly spaced, '
              'first point not repeated\n'
              + (info if info else 'min_curv_raceline') + '\n'
              + 's_m; x_m; y_m; psi_rad; kappa_radpm; vx_mps; ax_mps2; w_tr_right_m; w_tr_left_m')
    np.savetxt(path, data, delimiter=';', fmt='%.6f', header=header, comments='# ')


def write_mpc_csv(path, xy, psi, v, info=''):
    """Lab 7 MPC format: x, y, yaw, v (comma separated, '#' comments skipped by np.loadtxt).
    info goes on header line 2: the Lab 7 run recorder saves that line with every run
    (meta.json, summary.txt, data/runs.csv), so each run records which settings made its line."""
    data = np.column_stack([xy[:, 0], xy[:, 1], psi, v])
    header = 'x, y, yaw, v' + (f'\n{info}' if info else '')
    np.savetxt(path, data, delimiter=', ', fmt='%.4f', header=header, comments='# ')


def plot_results(png_path, show, walls, center, opt, out, kappa_max, background=None):
    """2x2 overview. walls=(left, right) or None, center=p, opt=dict(alpha, lo, hi), out=dict.
    background=(free_image, extent) draws the real map behind the raceline."""
    import matplotlib
    # Tk backend: the pip PyQt6 backend crashes on this VM (see lab 7 make_waypoints.py).
    if 'MPLBACKEND' not in os.environ:
        matplotlib.use('TkAgg' if show else 'Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(14, 9))

    a = ax[0, 0]
    if background is not None:
        img, ext = background
        a.imshow(img, cmap='gray', extent=ext, origin='upper', alpha=0.5)
    if walls is not None:
        for w in walls:
            a.plot(*np.vstack([w, w[:1]]).T, 'k-', lw=1)
    a.plot(*np.vstack([center, center[:1]]).T, '--', color='0.6', lw=1, label='centerline')
    sc = a.scatter(out['xy'][:, 0], out['xy'][:, 1], c=out['v'], s=4, cmap='viridis')
    a.plot(*out['xy'][0], 'r*', ms=12, label='start')
    fig.colorbar(sc, ax=a, label='v [m/s]')
    a.set_aspect('equal')
    a.set_title(f"raceline, lap time ~ {out['lap_time']:.2f} s")
    a.legend(loc='best')

    a = ax[0, 1]
    idx = np.arange(len(opt['alpha']))
    a.fill_between(idx, opt['lo'], opt['hi'], color='0.9', label='allowed alpha')
    a.plot(idx, opt['alpha'], 'b-', label='alpha (+ = left)')
    a.axhline(0.0, color='0.6', lw=0.8)
    a.set_xlabel('optimization point index')
    a.set_ylabel('alpha [m]')
    a.set_title('lateral offset from centerline vs. bounds')
    a.legend(loc='best')

    a = ax[1, 0]
    a.plot(out['s'], out['kappa'], 'b-', label='kappa')
    for sign in (1, -1):
        a.axhline(sign * kappa_max, color='r', ls='--', lw=1)
    a.set_xlabel('s [m]')
    a.set_ylabel('kappa [1/m]')
    a.set_title('curvature (red = steering limit)')

    a = ax[1, 1]
    a.plot(out['s'], out['v'], 'g-', label='v')
    a.set_xlabel('s [m]')
    a.set_ylabel('v [m/s]', color='g')
    a2 = a.twinx()
    a2.plot(out['s'], out['a_x'], 'm-', lw=0.8, label='a_x')
    a2.set_ylabel('a_x [m/s^2]', color='m')
    a.set_title('speed and longitudinal acceleration')

    fig.tight_layout()
    fig.savefig(png_path, dpi=120)
    if show:
        plt.show()
    plt.close(fig)
