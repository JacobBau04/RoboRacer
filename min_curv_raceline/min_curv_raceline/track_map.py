"""Wall clearance from the simulator's occupancy map.

Why: the centerline CSV's widths are measured straight out sideways from each centerline
point. A wall corner that pokes in diagonally (e.g. Levine's corner C3) is missed, so the
raceline came within 0.32 m of a wall where it was meant to keep 0.405 m.

A distance field fixes that: for every free pixel it stores the distance to the nearest wall
surface in ANY direction. Bounds are then "how far along the normal can the car centre go
while every point stays >= half width + margin from all walls", and the finished raceline is
checked against the same field.
"""
import os

import numpy as np
import yaml
from PIL import Image
from scipy.ndimage import distance_transform_edt, map_coordinates


class ClearanceMap:
    """Distance-to-nearest-wall field of a ROS map (map_server .yaml + image)."""

    def __init__(self, yaml_path):
        yaml_path = os.path.expanduser(yaml_path)
        with open(yaml_path) as f:
            meta = yaml.safe_load(f)
        img_path = os.path.join(os.path.dirname(yaml_path), meta['image'])
        img = np.asarray(Image.open(img_path).convert('L'), dtype=float) / 255.0
        p_occ = img if meta.get('negate', 0) else 1.0 - img   # dark = occupied when negate=0
        # Only clearly free pixels are free; "unknown" (between the thresholds) counts as
        # wall, which errs on the safe side.
        self.free = p_occ < meta['free_thresh']
        self.res = float(meta['resolution'])
        self.ox, self.oy = (float(v) for v in meta['origin'][:2])
        self.h, self.w = img.shape
        # Pixel-centre distance to the nearest non-free pixel centre, minus half a pixel so
        # it measures to that pixel's edge (the wall surface). 0 inside walls.
        dist = distance_transform_edt(self.free) * self.res - self.res / 2.0
        self.dist = np.where(self.free, np.maximum(dist, 0.0), 0.0)

    def world_to_pixel(self, xy):
        """(row, col) as continuous pixel-centre coordinates (image row 0 is the top)."""
        col = (xy[..., 0] - self.ox) / self.res - 0.5
        row = (self.h - 1) - ((xy[..., 1] - self.oy) / self.res - 0.5)
        return row, col

    def clearance(self, xy):
        """Distance [m] from each point to the nearest wall surface (bilinear; 0 off the map)."""
        xy = np.asarray(xy, dtype=float)
        row, col = self.world_to_pixel(xy)
        flat = map_coordinates(self.dist, [row.ravel(), col.ravel()], order=1,
                               mode='constant', cval=0.0)
        return flat.reshape(xy.shape[:-1])

    def wall_direction_sign(self, xy, n, h=0.02):
        """+1 if the nearest wall is on the +n side (left), -1 if on the -n side (right)."""
        d_plus = self.clearance(xy + h * n)
        d_minus = self.clearance(xy - h * n)
        return np.where(d_plus < d_minus, 1, -1)

    def normal_bounds(self, p, n, required, reach=3.0, step=0.01):
        """alpha bounds per point from the map.

        For each point, sample p + alpha * n for alpha in [-reach, reach] and keep the
        contiguous stretch where clearance >= required that contains alpha = 0 (or, if the
        centerline point itself is too close to a wall, the stretch nearest to it).
        Returns alpha_lo, alpha_hi (NaN where no alpha is far enough from the walls).
        """
        alphas = np.arange(-reach, reach + step / 2.0, step)
        pts = p[:, None, :] + alphas[None, :, None] * n[:, None, :]       # (N, K, 2)
        ok = self.clearance(pts) >= required                              # (N, K)
        k0 = int(np.argmin(np.abs(alphas)))
        lo = np.full(len(p), np.nan)
        hi = np.full(len(p), np.nan)
        for i in range(len(p)):
            idx = np.flatnonzero(ok[i])
            if len(idx) == 0:
                continue
            # split the feasible samples into contiguous runs, pick the one nearest alpha = 0
            runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
            dist0 = [0 if r[0] <= k0 <= r[-1] else min(abs(r[0] - k0), abs(r[-1] - k0))
                     for r in runs]
            run = runs[int(np.argmin(dist0))]
            lo[i], hi[i] = alphas[run[0]], alphas[run[-1]]
        return lo, hi

    def crop(self, xy, pad=1.0):
        """Free-space image and extent [x0, x1, y0, y1] around the points, for plotting."""
        x0, y0 = xy.min(axis=0) - pad
        x1, y1 = xy.max(axis=0) + pad
        r0, c0 = self.world_to_pixel(np.array([x0, y1]))
        r1, c1 = self.world_to_pixel(np.array([x1, y0]))
        r0, r1 = int(max(r0, 0)), int(min(r1 + 1, self.h))
        c0, c1 = int(max(c0, 0)), int(min(c1 + 1, self.w))
        img = self.free[r0:r1, c0:c1]
        ext = [self.ox + c0 * self.res, self.ox + c1 * self.res,
               self.oy + (self.h - r1) * self.res, self.oy + (self.h - r0) * self.res]
        return img, ext
