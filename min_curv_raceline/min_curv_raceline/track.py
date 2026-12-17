"""Part 0: load the centerline, smooth + resample it, compute normals and widths.

Convention used everywhere: normals point LEFT, so +alpha moves the car left and
kappa > 0 is a left turn.
"""
import os

import numpy as np
from scipy.interpolate import splev, splprep


def cross2(a, b):
    """z-component of the 2D cross product, broadcast over leading dims."""
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def left_normals(tangents):
    """Rotate tangent vectors +90 deg and normalize -> unit normals pointing left."""
    n = np.column_stack([-tangents[:, 1], tangents[:, 0]])
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def load_centerline(path):
    """Read a closed centerline CSV with columns [x, y, w_right, w_left].

    Returns xy (N, 2), w_right (N,), w_left (N,). A duplicated closing point is dropped.
    """
    data = np.loadtxt(os.path.expanduser(path), delimiter=',', comments='#')
    if data.ndim != 2 or data.shape[1] < 4:
        raise ValueError(f'{path}: expected columns [x, y, w_right, w_left]')
    if np.linalg.norm(data[0, :2] - data[-1, :2]) < 1e-6:
        data = data[:-1]
    return data[:, :2], data[:, 2], data[:, 3]


def wall_polylines(xy, w_right, w_left):
    """Left/right wall points implied by the raw centerline and its widths.

    The walls are fixed in the world, so after smoothing moves the centerline we
    re-measure the widths against these walls instead of reusing the old numbers.
    """
    tangents = np.roll(xy, -1, axis=0) - np.roll(xy, 1, axis=0)  # central difference
    n = left_normals(tangents)
    return xy + w_left[:, None] * n, xy - w_right[:, None] * n


def ray_distance_to_polyline(origins, dirs, poly):
    """Distance along each ray (origin + t * dir, t > 0) to the first hit on a closed polyline.

    Solves origin + t*d = a + u*e for every (ray, segment) pair at once:
    t = (ap x e) / (d x e), u = (ap x d) / (d x e), valid hit if 0 <= u <= 1 and t > 0.
    Returns inf where a ray misses.
    """
    a = poly
    e = np.roll(poly, -1, axis=0) - a                  # segment vectors (M, 2)
    ap = a[None, :, :] - origins[:, None, :]           # (N, M, 2)
    d = dirs[:, None, :]                               # (N, 1, 2)
    denom = cross2(d, e[None])                         # (N, M)
    with np.errstate(divide='ignore', invalid='ignore'):
        t = cross2(ap, e[None]) / denom
        u = cross2(ap, d) / denom
    hit = (np.abs(denom) > 1e-12) & (u >= 0.0) & (u <= 1.0) & (t > 0.0)
    return np.where(hit, t, np.inf).min(axis=1)


def smooth_and_resample(xy, w_right, w_left, ds, smoothing_sigma):
    """Fit a smooth periodic spline through the raw centerline and resample at equal spacing.

    Returns p (N, 2) points, n (N, 2) left unit normals, w_right (N,), w_left (N,), ds_actual.
    The first output point stays at the first input point (the start/finish line).
    """
    # splprep(per=1) wants the closing point repeated; s = allowed sum of squared errors.
    closed = np.vstack([xy, xy[:1]])
    s = len(xy) * smoothing_sigma ** 2
    tck, _ = splprep([closed[:, 0], closed[:, 1]], s=s, per=1)

    # Arc length along the smoothed curve (dense sampling), then pick equally spaced points.
    u_dense = np.linspace(0.0, 1.0, 20 * len(xy) + 1)
    x_d, y_d = splev(u_dense, tck)
    s_dense = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x_d), np.diff(y_d)))])
    length = s_dense[-1]
    n_pts = int(round(length / ds))
    u_new = np.interp(np.arange(n_pts) * length / n_pts, s_dense, u_dense)

    p = np.column_stack(splev(u_new, tck))
    n = left_normals(np.column_stack(splev(u_new, tck, der=1)))

    # Re-measure widths against the original walls along the new normals.
    left_wall, right_wall = wall_polylines(xy, w_right, w_left)
    wl_new = ray_distance_to_polyline(p, n, left_wall)
    wr_new = ray_distance_to_polyline(p, -n, right_wall)
    # Fallback for rays that miss (rare): interpolate the original widths.
    u_raw = np.linspace(0.0, 1.0, len(xy), endpoint=False)
    wl_fb = np.interp(u_new, u_raw, w_left, period=1.0)
    wr_fb = np.interp(u_new, u_raw, w_right, period=1.0)
    wl_new = np.where(np.isfinite(wl_new), wl_new, wl_fb)
    wr_new = np.where(np.isfinite(wr_new), wr_new, wr_fb)
    return p, n, wr_new, wl_new, length / n_pts


def find_crossing_normals(p, n, lo, hi):
    """Indices i where normal lines i and i+1 intersect inside the band [lo, hi] of both.

    Lines p_i + t*n_i and p_j + s*n_j meet at t = (q x n_j)/(n_i x n_j),
    s = (q x n_i)/(n_i x n_j), with q = p_j - p_i. If that meeting point is inside the
    usable band, two different alpha values describe the same spot and the path can fold.
    """
    p_j, n_j = np.roll(p, -1, axis=0), np.roll(n, -1, axis=0)
    lo_j, hi_j = np.roll(lo, -1), np.roll(hi, -1)
    q = p_j - p
    denom = cross2(n, n_j)
    with np.errstate(divide='ignore', invalid='ignore'):
        t = cross2(q, n_j) / denom
        s = cross2(q, n) / denom
    bad = (np.abs(denom) > 1e-12) & (t >= lo) & (t <= hi) & (s >= lo_j) & (s <= hi_j)
    return np.flatnonzero(bad)
