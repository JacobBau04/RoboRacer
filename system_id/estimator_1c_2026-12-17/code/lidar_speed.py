"""Stage 0: ground speed from the LiDAR, independent of the wheels.

    python lidar_speed.py --extra ../extracted/<run>/extra.npz --map <map.yaml> --raw <data>/<run>/raw.npz

Every scan is matched to the map (scan endpoints pulled onto the nearest wall, robust Gauss-Newton on a distance
field), starting from the particle filter pose. The track of matched poses is differentiated with a short local
quadratic fit. Forward speed of the REAR AXLE = v_lidar,x (the LiDAR sits LIDAR_X ahead of it, on the centre line,
so the forward component is the same).
Writes ground.npz next to extra.npz: t [raw.npz time], v (ground speed), v_wheel (wheel speed with the same smoothing:
compare v with THIS, not with the raw wheel speed), w (yaw rate), x, y, yaw (LiDAR pose), rms [m] of the match, good.

Why not the particle filter's speed: its vx is copied from the wheels. Why not its pose: the wheels drive its
prediction, and its jumps differentiate into spikes.
Opponents and people in view are handled by the robust weight and by dropping beams far from any wall.
"""
import argparse
import os

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates

LIDAR_X = 0.27
FIT_S = 0.5                                                   # s, length of the differentiation window


class Field:
    """Distance to the nearest wall [m], and its gradient, from a map_server yaml."""

    def __init__(self, yaml_path):
        import yaml
        from PIL import Image
        m = yaml.safe_load(open(yaml_path))
        img = m['image'] if os.path.isabs(m['image']) else os.path.join(os.path.dirname(yaml_path), m['image'])
        g = np.asarray(Image.open(img).convert('L'), float) / 255.0
        g = g if m.get('negate', 0) else 1.0 - g
        occ = np.flipud(g) > m.get('occupied_thresh', 0.65)
        self.res, (self.ox, self.oy) = m['resolution'], m['origin'][:2]
        if abs(m['origin'][2]) > 1e-6:
            raise ValueError('rotated map origin is not supported')
        self.d = distance_transform_edt(~occ) * self.res
        self.gy, self.gx = np.gradient(self.d, self.res)

    def __call__(self, x, y):
        ij = np.array([(y - self.oy) / self.res - 0.5, (x - self.ox) / self.res - 0.5])
        return [map_coordinates(f, ij, order=1, mode='nearest') for f in (self.d, self.gx, self.gy)]


def match(field, px, py, pose, iters=15, scale=0.05, reach=0.4):
    """Pose (x, y, yaw) that puts the scan points (px, py, LiDAR frame) on the walls. Returns pose, rms, share used."""
    pose = np.array(pose, float)
    for k in range(iters):
        c, s = np.cos(pose[2]), np.sin(pose[2])
        rx, ry = c * px - s * py, s * px + c * py
        d, gx, gy = field(pose[0] + rx, pose[1] + ry)
        lim = reach if k < 5 else 0.5 * reach
        w = (d < lim) / (1.0 + (d / scale) ** 2)
        J = np.stack([gx, gy, -gx * ry + gy * rx])
        H = (J * w) @ J.T + 1e-6 * np.eye(3)
        step = np.linalg.solve(H, -(J * w) @ d)
        step = np.clip(step, [-0.1, -0.1, -0.1], [0.1, 0.1, 0.1])
        pose += step
        if np.abs(step).max() < 1e-5:
            break
    use = d < 3 * scale
    return pose, float(np.sqrt(np.mean(d[use] ** 2))) if use.any() else np.nan, float(use.mean())


def deskew(px, py, tb, v, w):
    """Move every beam to the pose at the scan's reference time (tb = beam time relative to it)."""
    a = w * tb
    c, s = np.cos(a), np.sin(a)
    return c * px - s * py + v * tb, s * px + c * py


def ground_speed(scan, geom, t, field, pf, wheel, gyro=None, sweep=0.0, skip=2):
    """sweep: seconds from the first to the last beam, stamp = first beam (0 = all beams at once, as in the sim)."""
    amin, inc, rmin, rmax = geom
    ang = amin + inc * np.arange(scan.shape[1])
    tb = np.linspace(0.0, sweep, scan.shape[1])
    yaw = np.unwrap(pf[:, 3])
    P = np.column_stack([np.interp(t, pf[:, 0], c) for c in (pf[:, 1], pf[:, 2], yaw)])
    v0 = np.interp(t, wheel[:, 0], wheel[:, 1])
    w0 = np.interp(t, gyro[:, 0], gyro[:, 1]) if gyro is not None else np.gradient(P[:, 2], t)
    out, rms, share = np.empty((len(t), 3)), np.empty(len(t)), np.empty(len(t))
    for i in range(len(t)):
        r = scan[i]
        ok = np.isfinite(r) & (r > max(rmin, 0.05)) & (r < min(rmax, 20.0))
        ok[np.arange(len(r)) % skip != 0] = False
        px, py = deskew(r[ok] * np.cos(ang[ok]), r[ok] * np.sin(ang[ok]), tb[ok], v0[i], w0[i])
        out[i], rms[i], share[i] = match(field, px, py, P[i])
    yaw, fine = np.unwrap(out[:, 2]), (rms < 0.08) & (share > 0.5)
    D, res = local_slope(t, np.column_stack([out[:, 0], out[:, 1], yaw]), fine)
    v = D[:, 0] * np.cos(yaw) + D[:, 1] * np.sin(yaw)
    # the wheel speed through the SAME smoothing (distance, then slope), so the two can be subtracted
    dist = np.r_[0, np.cumsum(0.5 * (wheel[1:, 1] + wheel[:-1, 1]) * np.diff(wheel[:, 0]))]
    vw, _ = local_slope(t, np.interp(t, wheel[:, 0], dist)[:, None], fine)
    good = np.isfinite(v) & (np.hypot(res[:, 0], res[:, 1]) < 0.055)
    return dict(t=t, v=v, v_wheel=vw[:, 0], w=D[:, 2], x=out[:, 0], y=out[:, 1], yaw=yaw, rms=rms, good=good)


def local_slope(t, X, fine):
    """Derivative of the columns of X at every t: quadratic fit over FIT_S. Returns slopes and fit residual (RMS)."""
    D, R = np.full(X.shape, np.nan), np.full(X.shape, np.inf)
    for i in np.flatnonzero(fine):
        j = np.flatnonzero((np.abs(t - t[i]) <= FIT_S / 2 + 1e-6) & fine)
        if len(j) < 4 or t[j].max() <= t[i] or t[j].min() >= t[i]:
            continue
        s = t[j] - t[i]
        A = np.column_stack([np.ones(len(j)), s, s ** 2])
        co, *_ = np.linalg.lstsq(A, X[j], rcond=None)
        D[i], R[i] = co[1], np.sqrt(np.mean((A @ co - X[j]) ** 2, 0))
    return D, R


def lag(t, x, ref, span=0.12):
    """Seconds by which x(t) is late against ref (t, value): the shift with the smallest RMS difference."""
    ok = np.isfinite(x)
    s = np.arange(-span, span + 1e-9, 0.005)
    return float(s[np.argmin([np.std(x[ok] - np.interp(t[ok] - k, ref[:, 0], ref[:, 1])) for k in s])])


def slip_report(g):
    """Wheel speed minus ground speed, by what the car is doing. This decides whether wheel slip matters.
    A clock error dt shows up as a * dt: 15 ms at 3 m/s^2 is 0.045 m/s. Fix the clock check first."""
    vw = g['v_wheel']
    a = np.gradient(vw, g['t'])
    ay, ok, e = np.abs(g['v'] * g['w']), g['good'] & (g['v'] > 0.5), vw - g['v']
    for name, m in (('steady, straight', (np.abs(a) < 0.5) & (ay < 1)), ('speeding up > 1.5', (a > 1.5) & (ay < 1)),
                    ('braking < -1.5', (a < -1.5) & (ay < 1)), ('cornering a_y > 3', ay > 3)):
        m = m & ok
        if m.sum() > 5:
            print(f'  {name:20s} {np.mean(e[m]):+.3f} m/s (+- {np.std(e[m]) / np.sqrt(m.sum()):.3f}), '
                  f'{100 * np.mean(e[m] / g["v"][m]):+.1f} %, n {m.sum()}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--extra', required=True)
    ap.add_argument('--map', required=True)
    ap.add_argument('--raw', required=True)
    ap.add_argument('--sweep', type=float, default=0.05, help='s; TiM571: 270 of 360 deg at 15 Hz = 0.050')
    ap.add_argument('--offset', type=float, default=0.0, help='s, subtracted from the scan times')
    a = ap.parse_args()
    e, z = np.load(a.extra), np.load(a.raw)
    off = np.median(e['scan_rx'] - e['scan_stamp'])           # sensor clock -> receive clock, jitter removed
    t = e['scan_stamp'] + off - float(e['t0']) - a.offset
    gyro = z['imu'].copy()
    gyro[:, 1] = np.deg2rad(gyro[:, 1])
    g = ground_speed(e['scan'], e['scan_geom'], t, Field(a.map), z['pf'], z['wheel'], gyro, a.sweep)
    path = os.path.join(os.path.dirname(a.extra), 'ground.npz')
    np.savez_compressed(path, **g)
    m = g['good'] & (g['v'] > 0.5)
    vw = g['v_wheel']
    print(f"{path}: {m.sum()} of {len(t)} scans good and moving, match rms {np.median(g['rms'][m]) * 100:.1f} cm, "
          f"wheel / ground speed {np.median(vw[m] / g['v'][m]):.3f}, wheel - ground std {np.std((vw - g['v'])[m]):.3f} m/s")
    print(f"  clock check: LiDAR yaw rate is {lag(t[m], g['w'][m], gyro) * 1000:+.0f} ms late against the gyro "
          "(should be within 10 ms; if not, pass it as --offset)")
    slip_report(g)


if __name__ == '__main__':
    main()
