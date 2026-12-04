#!/usr/bin/env python3
"""ROS-independent geometry and tracking for the Python opponent detector."""
from dataclasses import dataclass
from collections import deque
import math
from typing import Optional
import numpy as np


@dataclass
class Candidate:
    x: float                         # estimated opponent center in MAP frame
    y: float
    yaw: float                       # approximate heading from raceline tangent
    s: float                         # projected raceline progress
    score: float
    distance_from_raceline: float
    range_from_ego: float
    extent_along_track: float
    extent_across_track: float
    correction_norm: float = 0.0


@dataclass
class Track:
    candidate: Optional[Candidate] = None
    last_time: float = 0.0
    vx: float = 0.0                   # estimated map-frame velocity
    vy: float = 0.0
    hits: int = 0                     # successful matches since this ID was assigned
    observed: bool = False           # matched in THIS scan

    @property
    def active(self):
        return self.candidate is not None


class ThreeOpponentDetector:
    def make_inflated_wall_mask(self):
        """Precompute a wall mask so each LiDAR point is checked in O(1)."""
        blocked = (self.grid >= self.occupied_threshold)
        if self.treat_unknown_as_static:
            blocked = blocked | (self.grid < 0)
        k = math.ceil(self.wall_inflation_radius / self.resolution)
        inflated = blocked.copy()
        ys, xs = np.where(blocked)
        for y, x in zip(ys, xs):
            inflated[max(0, y-k):y+k+1, max(0, x-k):x+k+1] = True
        return inflated

    def is_static_wall(self, xy):
        """Anything inside inflated walls or outside map bounds is rejected."""
        if not self.map_received or self.blocked.size == 0:
            return self.require_static_map
        delta = np.asarray(xy) - self.origin
        yaw = getattr(self, 'origin_yaw', 0.0)
        c, s = math.cos(yaw), math.sin(yaw)
        # OccupancyGrid origins may be rotated; floor also keeps negative
        # coordinates outside the map instead of truncating them into cell 0.
        grid_xy = np.array([c*delta[0] + s*delta[1], -s*delta[0] + c*delta[1]])
        mx, my = np.floor(grid_xy / self.resolution).astype(int)
        if my < 0 or mx < 0 or my >= self.blocked.shape[0] or mx >= self.blocked.shape[1]:
            return True
        return bool(self.blocked[my, mx])

    def project_to_raceline(self, xy):
        """Find closest point on ANY raceline segment; return distance, s, yaw."""
        if len(self.raceline) < 2:
            return 0.0, 0.0, self.ego_yaw
        lengths = np.linalg.norm(np.roll(self.raceline, -1, axis=0) - self.raceline, axis=1)
        starts = self.raceline
        ends = np.roll(starts, -1, axis=0)
        vec = ends - starts
        a = np.clip(np.sum((xy - starts) * vec, axis=1) /
                    np.maximum(np.sum(vec*vec, axis=1), 1e-9), 0.0, 1.0)
        projected = starts + a[:, None] * vec
        errors = np.linalg.norm(projected - xy, axis=1)
        i = int(np.argmin(errors))
        yaw = math.atan2(vec[i, 1], vec[i, 0])
        total = self.raceline_s[-1] + lengths[-1]
        end_s = self.raceline_s[i+1] if i+1 < len(starts) else total
        s = float((self.raceline_s[i] + a[i]*(end_s-self.raceline_s[i])) % total)
        return float(errors[i]), s, yaw

    def scan_to_dynamic_points(self, ranges, angle_min, angle_increment,
                               ego_x, ego_y, ego_yaw, scan_range_max=float('inf'),
                               scan_range_min=0.0):
        """Convert rays to MAP coordinates and remove points near static walls.

        Each output row is [map_x,map_y,base_x,base_y], just like C++ ScanPoint.
        """
        # A pose per beam deskews a moving scan. Scalar poses remain supported
        # for callers with instantaneous scans (e.g. simulation).
        shape = (len(ranges),)
        beam_x = np.broadcast_to(ego_x, shape)
        beam_y = np.broadcast_to(ego_y, shape)
        beam_yaw = np.broadcast_to(ego_yaw, shape)
        cy, sy = np.cos(beam_yaw), np.sin(beam_yaw)
        cl, sl = math.cos(self.laser_yaw_offset), math.sin(self.laser_yaw_offset)
        points = []
        for i, r in enumerate(ranges):
            if (not math.isfinite(r) or r < max(self.min_range, scan_range_min)
                    or r > min(self.max_range, scan_range_max)):
                continue
            angle = angle_min + i * angle_increment
            if self.front_fov_only and abs(angle) > math.pi/2:
                continue
            lx, ly = r * math.cos(angle), r * math.sin(angle)
            bx = self.laser_x_offset + cl*lx - sl*ly
            by = self.laser_y_offset + sl*lx + cl*ly
            if not (self.min_detection_range <= math.hypot(bx, by) <= self.max_detection_range):
                continue
            if bx < self.min_base_x:
                continue
            mx = beam_x[i] + cy[i]*bx - sy[i]*by
            my = beam_y[i] + sy[i]*bx + cy[i]*by
            if not self.is_static_wall((mx, my)):
                points.append((mx, my, bx, by))
        return np.array(points, dtype=float).reshape(-1, 4)

    def cluster_points(self, points):
        """Grid-bucketed BFS: same nine neighboring cells as C++."""
        xy = points[:, :2]
        cell = max(self.cluster_tolerance, 1e-3)
        cells = np.floor(xy / cell).astype(int)
        grid = {}
        for i, c in enumerate(cells):
            grid.setdefault(tuple(c), []).append(i)
        visited = set()
        clusters = []
        for seed in range(len(points)):
            if seed in visited:
                continue
            q = deque([seed]); visited.add(seed); group = []
            while q:
                i = q.popleft(); group.append(i)
                cx, cy = cells[i]
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        for j in grid.get((cx+dx, cy+dy), []):
                            delta = xy[i] - xy[j]
                            if j not in visited and delta @ delta <= self.cluster_tolerance**2:
                                visited.add(j); q.append(j)
            clusters.append(points[group])
        return clusters

    def cluster_to_candidate(self, points, ego_xy):
        """Apply exactly the geometric checks and center correction from C++."""
        if not self.min_cluster_points <= len(points) <= self.max_cluster_points:
            self.tally["size"] += 1
            return None
        centroid_map = points[:, :2].mean(axis=0)
        centroid_base = points[:, 2:].mean(axis=0)
        if centroid_base[0] < self.min_base_x:
            self.tally["base_x"] += 1
            return None
        distance, _, yaw = self.project_to_raceline(centroid_map)
        if distance > self.max_raceline_projection_dist:
            self.tally["proj"] += 1
            self.best_proj = min(self.best_proj, distance)
            return None
        tangent = np.array([math.cos(yaw), math.sin(yaw)])
        normal = np.array([-math.sin(yaw), math.cos(yaw)])
        centered = points[:, :2] - centroid_map
        along = centered @ tangent
        across = centered @ normal
        extent_t = float(along.max() - along.min())
        extent_n = float(across.max() - across.min())
        if not self.min_cluster_extent <= max(extent_t, extent_n) <= self.max_cluster_extent:
            self.tally["extent"] += 1
            return None

        # LiDAR generally sees only the facing surface, not the car's center.
        # Shift the observed centroid towards an estimated vehicle center.
        view = centroid_map - np.asarray(ego_xy)
        view /= max(np.linalg.norm(view), 1e-9)
        missing_t = max(0.0, 0.5*self.opponent_length - 0.5*extent_t)
        missing_n = max(0.0, 0.5*self.opponent_width - 0.5*extent_n)
        correction = tangent*np.dot(view, tangent)*missing_t + normal*np.dot(view, normal)*missing_n
        correction_length = np.linalg.norm(correction)
        if correction_length > self.max_center_correction:
            correction *= self.max_center_correction / correction_length
        center = centroid_map + correction
        distance, s, yaw = self.project_to_raceline(center)
        self.best_proj = min(self.best_proj, distance)
        if distance > self.max_raceline_projection_dist:
            self.tally["proj_post"] += 1
            return None
        self.tally["accepted"] += 1
        range_from_ego = float(np.linalg.norm(centroid_base))
        score = self.projection_weight*distance + self.range_weight*range_from_ego
        return Candidate(float(center[0]), float(center[1]), yaw, s, score,
                         distance, range_from_ego, extent_t, extent_n, float(np.linalg.norm(correction)))

    def collect_candidates(self, clusters, ego_xy):
        """Retain ALL valid clusters (unlike the old single-opponent detector)."""
        self.tally = dict.fromkeys(("accepted", "size", "base_x", "proj", "extent", "proj_post", "speed", "jump"), 0)
        self.best_proj = math.inf
        candidates = [self.cluster_to_candidate(c, ego_xy) for c in clusters]
        candidates = sorted((c for c in candidates if c is not None), key=lambda c: c.score)
        kept = []
        for candidate in candidates:
            if all(math.hypot(candidate.x - old.x, candidate.y - old.y)
                   >= self.track_dedup_distance for old in kept):
                kept.append(candidate)
        return kept

    def update_tracks(self, candidates, now):
        """Associate candidates to up to 3 persistent opponent IDs.

        1. Expire old tracks; 2. predict their current positions;
        3. gather feasible (track,candidate) pairs; 4. match nearest first;
        5. initialize fresh unmatched candidates in vacant slots.
        """
        for i, track in enumerate(self.tracks):
            track.observed = False
            if track.active and (now < track.last_time-0.001 or now-track.last_time > self.track_timeout):
                self.tracks[i] = Track()

        pairs = []  # (distance, slot_id, candidate_id)
        for slot, track in enumerate(self.tracks):
            if not track.active:
                continue
            dt = max(0.0, now - track.last_time)
            predicted = np.array([track.candidate.x + track.vx*dt,
                                  track.candidate.y + track.vy*dt])
            gate = min(self.track_match_distance,
                       self.max_detection_speed * max(dt, 0.05) + 0.20)
            for j, candidate in enumerate(candidates):
                d = float(np.linalg.norm(predicted - [candidate.x, candidate.y]))
                if d <= gate:
                    pairs.append((d, slot, j))
        pairs.sort(key=lambda pair: pair[0])  # nearest-first greedy matching (not Hungarian)
        used_candidates, used_slots = set(), set()
        for _, slot, j in pairs:
            if slot in used_slots or j in used_candidates:
                continue
            track = self.tracks[slot]
            c = candidates[j]
            dt = now - track.last_time
            if dt > 0.001:
                vx = (c.x - track.candidate.x) / dt
                vy = (c.y - track.candidate.y) / dt
                scale = min(1.0, self.max_detection_speed / max(math.hypot(vx, vy), 1e-9))
                track.vx = 0.5*track.vx + 0.5*vx*scale
                track.vy = 0.5*track.vy + 0.5*vy*scale
            track.candidate = c
            track.last_time = now
            track.observed = True
            track.hits += 1
            used_candidates.add(j)
            used_slots.add(slot)

        for j, candidate in enumerate(candidates):
            if j in used_candidates:
                continue
            for slot, track in enumerate(self.tracks):
                if not track.active:
                    self.tracks[slot] = Track(candidate=candidate, last_time=now,
                                              hits=1, observed=True)
                    break

    def confirmed_observations(self):
        """Only return confirmed tracks seen in this scan; don't publish stale poses."""
        return {slot: track for slot, track in enumerate(self.tracks)
                if track.active and track.observed and track.hits >= self.track_min_hits}

