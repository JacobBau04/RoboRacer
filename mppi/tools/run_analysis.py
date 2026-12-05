#!/usr/bin/env python3
"""Turn a recorded MPPI run (mppi/data/<run>/raw.npz + meta.json) into a diagnosis.

run_recorder.py calls this after Ctrl+C. Re-run it on any old run, e.g. after changing a
metric here (no ROS needed, only numpy + matplotlib, so use the .venv python):
    python3 run_analysis.py ../data/2026-11-28_10-02-11

Writes into the run folder:
    summary.txt     read this first (also printed to the terminal)
    run.png         track map, then speed, lateral error, steering, timing and cost terms
    opponents.png   (opponents or detections present) slot timeline, distance, gap, and
                    detection / prediction errors against the sim's true opponent poses
    laps.csv        one row per complete lap
    events.csv      wall hits, opponent contacts, overtakes, ghosts, slot ID swaps / reuse
    results.json    every number above, machine readable
and appends one line to data/runs.csv so runs can be compared side by side.

Definitions
    lateral error e   signed distance from the raceline (+ = left of it)
    lap               time between two crossings of the raceline's first waypoint
    opponent A/B/C    /opp_racecar, /opp_racecar2, /opp_racecar3 (the sim's true poses)
    car center        base_link (rear axle) + 0.17 m forward: the middle of the sim's
                      0.58 x 0.31 m collision box. The detector estimates this point.
    bubble distance   your rear axle (MPPI's state) to an opponent's true center: what
                      MPPI's opponent cost measures if the prediction were perfect
    ghost             a detection with no real car center within GHOST_M
    gap               your progress along the raceline minus the opponent's (+ = ahead)
"""
import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

# Track geometry and small helpers are shared with the MPC's analysis (same repo).
# Loaded under another name: this file is also called run_analysis.py.
_MPC = Path(__file__).resolve().parents[2] / 'mpc' / 'tools' / 'run_analysis.py'
if not _MPC.is_file():   # RoboRacer_B_est (copy without mpc/): use RoboRacer_B's, next to this repo
    _MPC = Path(__file__).resolve().parents[3] / 'RoboRacer_B' / 'mpc' / 'tools' / 'run_analysis.py'
_spec = importlib.util.spec_from_file_location('mpc_run_analysis', _MPC)
mpc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mpc)
build_track, project, stats, wmean, wrap, fmt = (
    mpc.build_track, mpc.project, mpc.stats, mpc.wmean, mpc.wrap, mpc.fmt)

LR = 0.17145            # m, rear axle -> center of the sim car (f1tenth vehicle params lr)
CAR_LENGTH, CAR_WIDTH = 0.58, 0.31
GHOST_M = 0.5           # detection farther than this from every real car center = ghost
CONTACT_OPP_M = 0.8     # contact while a car center is this close to yours = car contact
HOLDER_M = 1.0          # a prediction/estimate belongs to the nearest real car within this
DET_RANGE_M = (0.35, 6.0)   # detector defaults min/max_detection_range (from base_link)
DET_BEHIND_M = -0.5     # detector default min_base_x
TRACK_TIMEOUT_S = 0.8   # detector track_timeout: a holder change faster than this = ID swap
DT_MAX = 0.05           # s, cap per-sample time weight (bridges recording gaps)
MERGE_S = 0.5           # contacts closer together than this count as one event
HIT_WINDOW_S = 2.0      # s before a wall hit / contact that its diagnosis looks at
SKIP_CALLBACKS = 3      # first callbacks include JAX compiling: left out of timing stats
NAMES = 'ABC'
COLORS = {0: '#e6550d', 1: '#31a354', 2: '#756bb1', -1: '#d6127e'}   # A, B, C, ghost
EGO = '#1f5fd6'
TERMS = [('cost_track', 'track'), ('cost_heading', 'heading'), ('cost_velocity', 'velocity'),
         ('cost_wall', 'wall'), ('cost_opponent', 'opponent'), ('cost_accel', 'd accel'),
         ('cost_steer', 'd steer'), ('cost_progress', 'progress')]
TERM_COLORS = ['#1f5fd6', '#7aa6ff', '#9ecae1', '#636363', '#e6550d', '#bdbdbd', '#d9d9d9',
               '#31a354']
INDEX_FIELDS = [
    'run', 'note', 'branch', 'commit', 'duration_s', 'laps', 'lap_mean_s', 'lap_best_s',
    'wall_hits', 'opp_contacts', 'avg_speed_mps', 'e_mean_m', 'e_corner_mean_m', 'e_max_m',
    'callback_mean_ms', 'callback_p95_ms', 'period_over_dt_pct', 'steer_lock_pct', 'ess_mean',
    'realtime_factor', 'opponents', 'overtakes', 'min_bubble_dist_m', 'ghost_events',
    'id_swaps', 'detect_pct', 'pred_err_1s_m', 'laser_x_offset',
    'T', 'LAMBDA', 'U_STD', 'MAX_SPEED', 'TRACK_DEVIATION_PENALTY', 'HEADING_PENALTY',
    'VELOCITY_PENALTY', 'WALL_AVOIDANCE_PENALTY', 'OPPONENT_AVOIDANCE_PENALTY', 'OPPONENT_BUBBLE']


# ---------------------------------------------------------------- loading

def load_waypoints(path):
    """[x, y, yaw, v] from either raceline format mppi_node reads."""
    lines = [ln for ln in Path(path).read_text().splitlines() if ln.strip() and not ln.startswith('#')]
    if ';' in lines[0]:          # s; x; y; psi; kappa; vx; ... (lev_blocked.csv)
        a = np.loadtxt(path, delimiter=';', comments='#', ndmin=2)
        return np.c_[a[:, 1], a[:, 2], a[:, 3], a[:, 5]]
    a = np.loadtxt(path, delimiter=',', skiprows=1, ndmin=2)   # x, y, yaw, v
    return a[:, :4]


def optional(raw, name, cols):
    return raw[name] if name in raw.files else np.zeros((0, cols))


class Opponent:
    """One opponent's true center over time (from its base_link odom)."""
    def __init__(self, rows, k):
        r = rows[rows[:, 1] == k]
        if r.shape[1] > 6:
            r = r.copy()
            r[:, 0] = r[:, 6]             # header stamp = when this pose was true
        r = r[np.argsort(r[:, 0])]
        self.k, self.name = k, NAMES[k]
        self.t = r[:, 0]
        yaw = np.unwrap(r[:, 4]) if len(r) else r[:, 4]
        self.cx = r[:, 2] + LR * np.cos(yaw)
        self.cy = r[:, 3] + LR * np.sin(yaw)
        self.yaw, self.v = yaw, r[:, 5]

    def at(self, tq):
        tq = np.atleast_1d(np.asarray(tq, float))
        if len(self.t) < 2:
            nan = np.full(len(tq), np.nan)
            return nan, nan, nan, nan, np.zeros(len(tq), bool)
        i = np.clip(np.searchsorted(self.t, tq), 1, len(self.t) - 1)
        valid = (tq >= self.t[0]) & (tq <= self.t[-1]) & (self.t[i] - self.t[i - 1] < 0.5)
        return (np.interp(tq, self.t, self.cx), np.interp(tq, self.t, self.cy),
                np.interp(tq, self.t, self.yaw), np.interp(tq, self.t, self.v), valid)


def nearest_opponent(opps, t, x, y, max_d):
    """For points (t, x, y): index of the nearest true car center within max_d (-1 = none),
    its distance (inf if none), and the car's heading there."""
    n = len(t)
    best = np.full(n, -1)
    dist = np.full(n, np.inf)
    head = np.full(n, np.nan)
    for o in opps:
        ox, oy, oyaw, _, ok = o.at(t)
        d = np.where(ok, np.hypot(x - ox, y - oy), np.inf)
        better = d < dist
        best[better], dist[better], head[better] = o.k, d[better], oyaw[better]
    far = dist > max_d
    best[far] = -1
    return best, dist, head


def unwrap_progress(s, L):
    """Raceline position s (0..L) -> total distance driven, so laps can be counted."""
    if len(s) == 0:
        return s
    ds = np.diff(s)
    ds[ds < -L / 2] += L
    ds[ds > L / 2] -= L
    return s[0] + np.r_[0.0, np.cumsum(ds)]


def runs_of(mask):
    """[(start, end)] index ranges where mask is true."""
    m = np.r_[False, np.asarray(mask, bool), False]
    d = np.diff(m.astype(int))
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))


# ---------------------------------------------------------------- analysis

def analyze(run_dir):
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / 'meta.json').read_text())
    raw = np.load(run_dir / 'raw.npz')
    cfg = (meta.get('mppi') or {}).get('mppi_config', {})
    fields = (meta.get('mppi') or {}).get('stats_fields', [])
    max_speed = cfg.get('MAX_SPEED', 2.5)
    max_steer = cfg.get('MAX_STEER', 0.38)
    dt_plan = cfg.get('DT', 0.1)
    bubble = cfg.get('CAR_RADIUS', 0.16) + cfg.get('OPPONENT_BUBBLE', 0.3)
    events = []

    track = build_track(load_waypoints(run_dir / 'waypoints.csv'))
    segs, L = track['segments'], track['L']

    # --- your car (only after MPPI's first command)
    odom = raw['odom']
    odom = odom[odom[:, 0] >= 0]
    drive = raw['drive']
    t, x, y, yaw = (odom[:, k] for k in range(4))
    v = np.hypot(odom[:, 4], odom[:, 5])
    j, frac, e = project(track, odom[:, 1:3])
    s = track['s_start'][j] + frac * track['seg_len'][j]
    head_err = wrap(yaw - track['heading'][j])
    is_corner = track['corner_wp'][j]
    seg_of = track['seg_id'][j]
    dt = np.clip(np.r_[np.diff(t), 0.0], 0.0, DT_MAX)
    prog = unwrap_progress(s, L)
    ex, ey = x + LR * np.cos(yaw), y + LR * np.sin(yaw)       # your car's center

    # --- laps: between crossings of the raceline's first waypoint (s = 0)
    lap_index = np.floor(prog / L).astype(int) if len(prog) else np.array([], int)
    best = np.maximum.accumulate(lap_index) if len(prog) else lap_index
    crossings = t[1:][best[1:] > best[:-1]] if len(t) else np.array([])
    laps = [{'lap': k + 1, 'lap_time_s': float(crossings[k + 1] - crossings[k]),
             't_start': float(crossings[k]), 't_end': float(crossings[k + 1])}
            for k in range(len(crossings) - 1)]

    # --- opponents present (true poses)
    opp_rows = optional(raw, 'opp_true', 6)
    opp_rows = opp_rows[opp_rows[:, 0] >= -1.0]
    opps = [Opponent(opp_rows, k) for k in range(3) if np.sum(opp_rows[:, 1] == k) > 20]

    # --- contacts: rising edges of the sim's collision flag; car contact if an opponent's
    # center was near yours, else a wall hit
    collisions = raw['collisions']
    hits = []
    for k, (tc, state) in enumerate(collisions):
        if state < 0.5 or tc < 0 or not len(t):
            continue
        end = next((c[0] for c in collisions[k + 1:] if c[1] < 0.5), t[-1])
        i = int(np.clip(np.searchsorted(t, tc), 0, len(t) - 1))
        who, d, _ = nearest_opponent(opps, np.array([tc]), np.array([ex[i]]), np.array([ey[i]]),
                                     CONTACT_OPP_M)
        kind = 'opponent_contact' if who[0] >= 0 else 'wall_hit'
        opp_name = NAMES[who[0]] if who[0] >= 0 else ''
        prev = hits[-1] if hits else None
        # the flag flickers while two bodies scrape: touches less than MERGE_S apart = one event
        if prev and prev['event'] == kind and prev['opponent'] == opp_name and tc - prev['_end'] < MERGE_S:
            prev['_end'] = end
            prev['duration_s'] = round(float(end - prev['t_s']), 3)
            prev['touches'] += 1
            continue
        lap_no = next((lp['lap'] for lp in laps if lp['t_start'] <= tc < lp['t_end']), None)
        hits.append({'event': kind, 't_s': round(float(tc), 3),
                     'duration_s': round(float(end - tc), 3), 'touches': 1,
                     'opponent': opp_name, 'lap': lap_no,
                     'segment': segs[seg_of[i]]['name'], 'x': round(float(x[i]), 2),
                     'y': round(float(y[i]), 2), 'speed_mps': round(float(v[i]), 2),
                     'lateral_error_m': round(float(e[i]), 3), '_end': float(end)})
    for h in hits:
        h.pop('_end')
    events += hits
    wall_hits = [h for h in hits if h['event'] == 'wall_hit']
    contacts = [h for h in hits if h['event'] == 'opponent_contact']

    for lp in laps:
        m = (t >= lp['t_start']) & (t < lp['t_end'])
        # sim time: the sim may run slower than real time (no /clock), so scale the wall-clock
        # lap by this lap's realtime factor (distance moved / integral of reported speed)
        mm = m[1:]
        moved = np.hypot(np.diff(x), np.diff(y))[mm].sum()
        integ = np.sum(v[1:][mm] * np.diff(t)[mm])
        lp['rtf'] = float(moved / integ) if integ > 1.0 else None
        lp['lap_time_sim_s'] = lp['lap_time_s'] * lp['rtf'] if lp['rtf'] else None
        lp['avg_speed_mps'] = wmean(v, dt * m)
        lp['mean_abs_e_m'] = wmean(np.abs(e), dt * m)
        lp['max_abs_e_m'] = float(np.abs(e[m]).max()) if m.any() else None
        lp['wall_hits'] = sum(1 for h in wall_hits if lp['t_start'] <= h['t_s'] < lp['t_end'])
        lp['opp_contacts'] = sum(1 for h in contacts if lp['t_start'] <= h['t_s'] < lp['t_end'])

    # --- driving
    steer_osc = mpc.steering_oscillation(odom, drive)
    d_run = drive[drive[:, 0] >= 0]
    moving = v[1:] > 0.5
    step = np.hypot(np.diff(x), np.diff(y))[moving]
    rtf = float(step.sum() / np.sum(v[1:][moving] * np.diff(t)[moving])) if moving.sum() > 100 else None
    driving = {
        'duration_s': float(t[-1]) if len(t) else 0.0,
        'avg_speed_mps': wmean(v, dt), 'max_speed_mps': float(v.max()) if len(v) else None,
        'at_cap_pct': float(100 * wmean((v > max_speed - 0.05).astype(float), dt) or 0),
        'raceline_speed_range_mps': [float(track['v'].min()), float(track['v'].max())],
        'mean_abs_e_m': wmean(np.abs(e), dt), 'max_abs_e_m': float(np.abs(e).max()) if len(e) else None,
        'corner_mean_abs_e_m': wmean(np.abs(e), dt * is_corner),
        'straight_mean_abs_e_m': wmean(np.abs(e), dt * ~is_corner),
        'mean_abs_heading_err_deg': (lambda h: None if h is None else float(np.degrees(h)))(
            wmean(np.abs(head_err), dt)),
        'steer_at_limit_pct': float(100 * np.mean(np.abs(d_run[:, 2]) >= max_steer - 1e-3))
        if len(d_run) else None,
        'steer_oscillation': steer_osc, 'realtime_factor': rtf}

    # --- MPPI internals (/mppi/stats)
    st = optional(raw, 'stats', 1 + len(fields))
    st = st[st[:, 0] >= 0] if len(st) else st
    col = {f: st[:, 1 + i] for i, f in enumerate(fields) if 1 + i < st.shape[1]} if len(st) else {}
    mppi = None
    if col:
        means = {name: float(np.nanmean(col[f])) for f, name in TERMS if f in col}
        pos = {k: max(0.0, val) for k, val in means.items()}
        tot = sum(pos.values()) or 1.0
        opp_on = (col['opp0_active'] + col['opp1_active'] + col['opp2_active']) > 0
        sk = slice(SKIP_CALLBACKS, None)
        period = col['period_ms'][sk]
        mppi = {
            'callbacks': int(len(st)),
            'callback_ms': stats(col['callback_ms'][sk]), 'mppi_ms': stats(col['mppi_ms'][sk]),
            'period_ms': stats(period),
            'debug_ms': stats(col['stats_ms_prev'][sk]) if 'stats_ms_prev' in col else stats([]),
            'period_over_dt_pct': float(100 * np.nanmean(period > dt_plan * 1e3)),
            'steer_lock_pct': float(np.nanmean(col['steer_lock_pct'])),
            'ess': stats(col['ess']), 'samples': cfg.get('T'),
            'cost_mean': means, 'cost_share_pct': {k: 100 * val / tot for k, val in pos.items()},
            'opponent_active_pct': float(100 * np.mean(opp_on)),
            'opponent_cost_when_active': float(np.nanmean(col['cost_opponent'][opp_on]))
            if opp_on.any() else None,
            'plan_wall_violation_pct': float(100 * np.nanmean(
                col['plan_min_wall_m'] < cfg.get('CAR_RADIUS', 0.16) + cfg.get('WALL_BUBBLE', 0.2)))}
        if 'cost_d' in col:
            # FRENET_PLAN step 6: the track cost split, the d weight, and the cheap-vs-exact error
            w_full = cfg.get('TRACK_D_PENALTY', 0.25)
            mppi['track_split'] = {'d': float(np.nanmean(col['cost_d'])),
                                   'lag': float(np.nanmean(col['cost_lag']))}
            mppi['w_d'] = {**stats(col['w_d']), 'full': w_full,
                           'reduced_pct': float(100 * np.nanmean(col['w_d'] < w_full - 1e-6))}
            mppi['frenet_err'] = {'d': stats(col['frenet_d_err_max']),
                                  'lag': stats(col['frenet_lag_err_max'])}

    # --- opponents: distance, gap along the raceline, overtakes
    opp_res = {}
    for o in opps:
        ox, oy, oyaw, ov, ok = o.at(t)
        d_bub = np.where(ok, np.hypot(x - ox, y - oy), np.nan)      # your rear axle -> center
        d_ctr = np.where(ok, np.hypot(ex - ox, ey - oy), np.nan)
        jo, fo, _ = project(track, np.c_[np.nan_to_num(ox), np.nan_to_num(oy)])
        so = track['s_start'][jo] + fo * track['seg_len'][jo]
        gap = np.where(ok, (s - so + L / 2) % L - L / 2, np.nan)
        # overtakes: gap goes from behind (< -0.3 m) to ahead (> +0.3 m) without a lap-wrap jump
        state, approach, passes, passed_by = None, None, [], []
        encounters = 0             # times you closed to within 3 m behind it
        for i in range(len(t)):
            g = gap[i]
            if not np.isfinite(g) or (i and np.isfinite(gap[i - 1]) and abs(g - gap[i - 1]) > L / 4):
                state = approach = None
                continue
            if -3.0 < g < 0 and approach is None:
                approach = t[i]
                encounters += 1
            if g <= -3.0:
                approach = None
            new = 'behind' if g < -0.3 else 'ahead' if g > 0.3 else state
            if state == 'behind' and new == 'ahead':
                passes.append({'event': 'overtake', 'opponent': o.name, 't_s': round(float(t[i]), 3),
                               'duration_s': None if approach is None else round(float(t[i] - approach), 2),
                               'x': round(float(x[i]), 2), 'y': round(float(y[i]), 2),
                               'segment': segs[seg_of[i]]['name']})
                approach = None
            elif state == 'ahead' and new == 'behind':
                passed_by.append({'event': 'overtaken_by', 'opponent': o.name,
                                  't_s': round(float(t[i]), 3), 'x': round(float(x[i]), 2),
                                  'y': round(float(y[i]), 2), 'segment': segs[seg_of[i]]['name']})
            state = new
        events += passes + passed_by
        close_behind = ok & (gap > -1.5) & (gap < 0)
        opp_res[o.name] = {
            'mean_speed_mps': float(np.nanmean(o.v)) if len(o.v) else None,
            'min_bubble_dist_m': float(np.nanmin(d_bub)) if np.isfinite(d_bub).any() else None,
            'min_center_dist_m': float(np.nanmin(d_ctr)) if np.isfinite(d_ctr).any() else None,
            'inside_bubble_s': float(np.sum(dt * (d_bub < bubble))),
            'close_behind_s': float(np.sum(dt * close_behind)),
            'contacts': sum(1 for h in contacts if h['opponent'] == o.name),
            'contact_s': float(sum(h['duration_s'] or 0 for h in contacts if h['opponent'] == o.name)),
            'overtakes': len(passes), 'overtaken_by': len(passed_by), 'encounters': encounters,
            'overtake_rate': (len(passes) / encounters) if encounters else None,
            'overtake_durations_s': [p['duration_s'] for p in passes],
            '_series': {'d_bub': d_bub, 'gap': gap}}

    # --- detector vs truth
    det = optional(raw, 'det', 6)
    det = det[det[:, 0] >= 0]
    if det.shape[1] > 6:
        # judge each detection against the truth at its scan time, not when it arrived
        # (the difference is latency; reported separately)
        detector_latency = stats((det[:, 0] - det[:, 6]) * 1e3)
        det = det.copy()
        det[:, 0] = det[:, 6]
    else:
        detector_latency = stats([])
    holder, derr, dhead = nearest_opponent(opps, det[:, 0], det[:, 2], det[:, 3], GHOST_M)
    detector = {'messages': int(len(det)), 'ghost_msgs': int(np.sum(holder < 0)),
                'latency_ms': detector_latency,
                'laser_x_offset': meta.get('laser_x_offset'), 'per_opponent': {}}
    # ghosts, grouped per slot into events (messages less than 0.3 s apart = one ghost)
    for slot in range(3):
        g = det[(holder < 0) & (det[:, 1] == slot)]
        if not len(g):
            continue
        breaks = np.nonzero(np.diff(g[:, 0]) > 0.3)[0] + 1
        for grp in np.split(g, breaks):
            events.append({'event': 'ghost', 'slot': slot, 't_s': round(float(grp[0, 0]), 3),
                           'duration_s': round(float(grp[-1, 0] - grp[0, 0]), 3),
                           'messages': int(len(grp)), 'x': round(float(grp[:, 2].mean()), 2),
                           'y': round(float(grp[:, 3].mean()), 2)})
    detector['ghost_events'] = sum(1 for ev in events if ev['event'] == 'ghost')
    # slot changes: a slot's holder changes between two messages
    swaps = reuse = 0
    for slot in range(3):
        m = det[:, 1] == slot
        ts, hs = det[m, 0], holder[m]
        for i in range(1, len(ts)):
            if hs[i] != hs[i - 1]:
                kind = 'id_swap' if ts[i] - ts[i - 1] < TRACK_TIMEOUT_S else 'slot_reuse'
                swaps += kind == 'id_swap'
                reuse += kind == 'slot_reuse'
                name = lambda h: NAMES[h] if h >= 0 else 'ghost'
                events.append({'event': kind, 'slot': slot, 't_s': round(float(ts[i]), 3),
                               'from': name(hs[i - 1]), 'to': name(hs[i]),
                               'gap_s': round(float(ts[i] - ts[i - 1]), 3)})
    detector['id_swaps'], detector['slot_reuse'] = swaps, reuse
    # detection rate: share of the time a car was in the detector's range that it was detected
    if len(t) > 1:
        grid = np.arange(0.0, t[-1], 0.05)
        gx, gy = np.interp(grid, t, x), np.interp(grid, t, y)
        gyaw = np.interp(grid, t, np.unwrap(yaw))
    for o in opps:
        md = holder == o.k
        res = {'detections': int(md.sum()),
               'mean_error_m': float(derr[md].mean()) if md.any() else None,
               'p95_error_m': float(np.percentile(derr[md], 95)) if md.any() else None}
        if md.any():
            ox, oy, oyaw, _, _ = o.at(det[md, 0])
            dx, dy = det[md, 2] - ox, det[md, 3] - oy
            res['along_bias_m'] = float(np.mean(dx * np.cos(oyaw) + dy * np.sin(oyaw)))
            res['lateral_bias_m'] = float(np.mean(-dx * np.sin(oyaw) + dy * np.cos(oyaw)))
        if len(t) > 1:
            ox, oy, _, _, ok = o.at(grid)
            rx, ry = ox - gx, oy - gy
            rng = np.hypot(rx, ry)
            fwd = rx * np.cos(gyaw) + ry * np.sin(gyaw)
            in_range = ok & (rng >= DET_RANGE_M[0]) & (rng <= DET_RANGE_M[1]) & (fwd >= DET_BEHIND_M)
            td = det[md, 0]
            k = np.searchsorted(td, grid, side='right') - 1
            seen = (k >= 0) & (grid - td[np.clip(k, 0, max(len(td) - 1, 0))] < 0.15) if len(td) \
                else np.zeros(len(grid), bool)
            res['in_range_s'] = float(0.05 * in_range.sum())
            res['detected_pct'] = float(100 * seen[in_range].mean()) if in_range.any() else None
            # while touching this car (the detector can lose a car that is pressed against you)
            touching = np.zeros(len(grid), bool)
            for h in contacts:
                if h['opponent'] == o.name:
                    touching |= (grid >= h['t_s']) & (grid <= h['t_s'] + (h['duration_s'] or 0))
            res['touching_s'] = float(0.05 * touching.sum())
            res['detected_touching_pct'] = float(100 * seen[touching].mean()) if touching.any() else None
        detector['per_opponent'][o.name] = res
    dbg = optional(raw, 'det_debug', 11)
    dbg = dbg[dbg[:, 0] >= 0] if len(dbg) else dbg
    detector['dynamic_points'] = stats(dbg[:, 1]) if len(dbg) else stats([])
    detector['clusters'] = stats(dbg[:, 2]) if len(dbg) else stats([])

    # --- predictor vs truth
    pred = optional(raw, 'pred', 3)
    pred = pred[pred[:, 0] >= 0] if len(pred) else pred
    pdt = (meta.get('node_params', {}).get('/opponent_predictor', {}) or {}).get('prediction_dt', 0.1)
    npts = (pred.shape[1] - 3) // 2 if len(pred) else 0
    predictor = {'messages': int(len(pred)), 'dropped': {}, 'per_opponent': {},
                 'prediction_dt': pdt}
    curves = {}
    if npts:
        full = pred[pred[:, 2] > 0]
        for slot in range(3):
            predictor['dropped'][str(slot)] = int(np.sum((pred[:, 1] == slot) & (pred[:, 2] == 0)))
        ph, _, _ = nearest_opponent(opps, full[:, 0], full[:, 3], full[:, 3 + npts], HOLDER_M)
        for o in opps:
            rows = full[ph == o.k]
            errs = np.full((len(rows), npts), np.nan)
            for kk in range(npts):
                tx, ty, _, _, ok = o.at(rows[:, 0] + kk * pdt)
                errs[:, kk] = np.where(ok, np.hypot(rows[:, 3 + kk] - tx, rows[:, 3 + npts + kk] - ty), np.nan)
            curve = np.nanmean(errs, axis=0) if len(rows) else np.full(npts, np.nan)
            curves[o.name] = curve
            at = lambda sec: (float(curve[int(round(sec / pdt))])
                              if int(round(sec / pdt)) < npts and np.isfinite(curve[int(round(sec / pdt))])
                              else None)
            predictor['per_opponent'][o.name] = {'paths': int(len(rows)), 'err_0s_m': at(0.0),
                                                 'err_0.5s_m': at(0.5), 'err_1s_m': at(1.0),
                                                 'err_2s_m': at(2.0)}
    est = optional(raw, 'est', 5)
    est = est[est[:, 0] >= 0] if len(est) else est
    if len(est):
        eh, _, _ = nearest_opponent(opps, est[:, 0], est[:, 2], est[:, 3], HOLDER_M)
        for o in opps:
            rows = est[eh == o.k]
            if not len(rows):
                continue
            _, _, _, tv, ok = o.at(rows[:, 0])
            err = (rows[:, 4] - tv)[ok]
            p = predictor['per_opponent'].setdefault(o.name, {})
            p['speed_err_mean_abs_mps'] = float(np.mean(np.abs(err))) if len(err) else None
            p['speed_bias_mps'] = float(np.mean(err)) if len(err) else None

    # --- what happened just before each wall hit / contact
    for h in hits:
        h.update(diagnose_hit(h, drive, col, st[:, 0] if len(st) else np.zeros(0), det, holder,
                              opps, t, x, y, ex, ey, cfg, pred, npts))
        h['cause'] = likely_cause(h, cfg)

    events.sort(key=lambda ev: ev['t_s'])
    lap_times = [lp['lap_time_s'] for lp in laps]
    sim_laps = [lp['lap_time_sim_s'] for lp in laps if lp.get('lap_time_sim_s')]
    results = {
        'run': meta['run'], 'note': meta.get('note', ''),
        'branch': meta.get('code', {}).get('git_branch'), 'commit': meta.get('code', {}).get('git_commit'),
        'laps': laps, 'lap_time': {**stats(lap_times), 'best': min(lap_times) if lap_times else None},
        'lap_time_sim': {**stats(sim_laps), 'best': min(sim_laps) if sim_laps else None},
        'raceline_length_m': L, 'wall_hits': len(wall_hits), 'opp_contacts': len(contacts),
        'driving': driving, 'mppi': mppi, 'opponents': {k: {kk: vv for kk, vv in r.items() if kk != '_series'}
                                                        for k, r in opp_res.items()},
        'detector': detector, 'predictor': predictor,
        'recorder_cpu_pct': meta.get('recorder_cpu_pct'), 'warnings': meta.get('warnings', []),
        'events': events}
    results['hints'] = make_hints(results, cfg, meta)
    series = {'t': t, 'x': x, 'y': y, 'v': v, 'e': e, 's': s, 'is_corner': is_corner,
              'drive': d_run, 'stats': col, 'stats_t': st[:, 0] if len(st) else np.zeros(0),
              'det': det, 'holder': holder, 'derr': derr, 'opp_series': opp_res, 'opps': opps,
              'curves': curves, 'crossings': crossings, 'est': est, 'pdt': pdt,
              'plan': optional(raw, 'plan', 1), 'pred': pred, 'npts': npts, 'yaw': yaw}
    return meta, track, results, series, events


def diagnose_hit(h, drive, col, ts, det, holder, opps, t, x, y, ex, ey, cfg, pred, npts):
    """Context for one wall hit / contact at h['t_s'], from the HIT_WINDOW_S before it."""
    th = h['t_s']
    out = {}
    # controller stalls: the longest time without a new /drive around the hit
    dts = drive[:, 0]
    k = np.searchsorted(dts, th) - 1                      # last command before the hit
    if k >= 0:
        nxt = dts[k + 1] if k + 1 < len(dts) else np.nan
        w = dts[(dts >= th - HIT_WINDOW_S) & (dts <= th)]
        gaps = np.diff(np.r_[w, nxt]) if len(w) else np.array([])
        out['cmd_gap_max_s'] = round(float(np.nanmax(gaps)), 3) if len(gaps) else None
        out['last_cmd_age_s'] = round(float(th - dts[k]), 3)
        out['last_speed_cmd'] = round(float(drive[k, 1]), 2)
        out['last_steer_cmd'] = round(float(drive[k, 2]), 3)
    # did the sim itself pause (no odometry)? then a /drive gap is not the controller's fault
    wo = t[(t >= th - HIT_WINDOW_S) & (t <= th + 0.1)]
    out['odom_gap_max_s'] = round(float(np.max(np.diff(wo))), 3) if len(wo) > 1 else None
    # what MPPI saw in its last plan before the hit
    if col and len(ts):
        j = np.searchsorted(ts, th) - 1
        if j >= 0:
            active = [str(s) for s in range(3) if col[f'opp{s}_active'][j] > 0]
            out['slots_active'] = ' '.join(active)
            out['plan_min_wall_m'] = round(float(col['plan_min_wall_m'][j]), 3)
            terms = {n: col[f][j] for f, n in TERMS if f in col}
            out['top_cost_term'] = max(terms, key=terms.get)
            win = (ts >= th - HIT_WINDOW_S) & (ts <= th)
            out['callback_max_ms'] = round(float(np.nanmax(col['callback_ms'][win])), 1) if win.any() else None
            # did an opponent prediction appear shortly before? (first active after none)
            on = (col['opp0_active'] + col['opp1_active'] + col['opp2_active']) > 0
            starts = ts[1:][on[1:] & ~on[:-1]]
            recent = starts[(starts <= th) & (starts >= th - HIT_WINDOW_S)]
            out['opp_appeared_s_before'] = round(float(th - recent[-1]), 2) if len(recent) else None
    # a new opponent prediction (first path after >= 1 s without one) shortly before the hit:
    # from the predictor, since MPPI's own stats can be missing exactly then (a stall)
    if npts and len(pred):
        first = []
        for slot in range(3):
            ps = pred[(pred[:, 1] == slot) & (pred[:, 2] > 0), 0]
            if len(ps):
                first += list(ps[np.r_[True, np.diff(ps) > 1.0]])
        first = np.array([f for f in first if th - HIT_WINDOW_S <= f <= th])
        out['pred_appeared_s_before'] = round(float(th - first.max()), 2) if len(first) else None
    # ghosts and real cars around you
    wd = (det[:, 0] >= th - HIT_WINDOW_S) & (det[:, 0] <= th)
    g = wd & (holder < 0)
    out['ghosts_before'] = int(g.sum())
    i = int(np.clip(np.searchsorted(t, th), 0, len(t) - 1))
    out['ghost_min_dist_m'] = (round(float(np.min(np.hypot(det[g, 2] - ex[i], det[g, 3] - ey[i]))), 2)
                               if g.any() else None)
    best_d, best_n = np.inf, ''
    for o in opps:
        ox, oy, _, _, ok = o.at(np.array([th]))
        if ok[0]:
            d = float(np.hypot(ox[0] - ex[i], oy[0] - ey[i]))
            if d < best_d:
                best_d, best_n = d, o.name
    out['nearest_car'] = best_n
    out['nearest_car_m'] = round(best_d, 2) if np.isfinite(best_d) else None
    return out


def likely_cause(h, cfg):
    """A first guess from the context above, most specific first."""
    clear = cfg.get('CAR_RADIUS', 0.16) + cfg.get('WALL_BUBBLE', 0.2)
    if (h.get('cmd_gap_max_s') or 0) > 0.3 and (h.get('odom_gap_max_s') or 0) > 0.8 * h['cmd_gap_max_s']:
        return (f"the sim paused (no odometry for {h['odom_gap_max_s']:.2f} s, collision handling?), "
                "not a controller stall; see the plan before it")
    if (h.get('cmd_gap_max_s') or 0) > 0.3:
        new = h.get('pred_appeared_s_before')
        if new is None:
            new = h.get('opp_appeared_s_before')
        return (f"controller stalled: no /drive for {h['cmd_gap_max_s']:.2f} s"
                + (f", starting just after a new opponent prediction arrived ({new:.1f} s before the "
                   "hit): mppi_step recompiling for the new input type?" if new is not None else ''))
    if h['event'] == 'opponent_contact':
        return 'touched a car: the opponent cost starts closer than nose-to-tail contact'
    if h['ghosts_before'] and (h.get('ghost_min_dist_m') or 9) < 2.0:
        return f"ghost detection(s) {h['ghost_min_dist_m']:.1f} m away: MPPI may have swerved around nothing"
    if (h.get('opp_appeared_s_before') is not None or h.get('pred_appeared_s_before') is not None
            or (h.get('nearest_car_m') or 9) < 1.5):
        return 'avoiding a car: squeezed between the opponent and the wall'
    if h.get('plan_min_wall_m') is not None and h['plan_min_wall_m'] > clear:
        return (f"MPPI's last plan kept {h['plan_min_wall_m']:.2f} m from walls: it did not see this hit "
                "coming (model mismatch, or the plan changed in the last moment)")
    if h.get('plan_min_wall_m') is not None:
        return (f"MPPI's plan came within {h['plan_min_wall_m']:.2f} m of a wall (< {clear:.2f}): "
                f"it accepted the wall cost; top cost term was {h.get('top_cost_term')}")
    return 'no MPPI stats: see run.png'


def make_hints(r, cfg, meta):
    """A few data-driven pointers: starting points, not verdicts."""
    hints = []
    d, m = r['driving'], r['mppi']
    vmin = d['raceline_speed_range_mps'][0]
    if vmin > cfg.get('MAX_SPEED', 2.5) + 0.1:
        hints.append(f"The raceline speeds ({vmin:.1f}-{d['raceline_speed_range_mps'][1]:.1f} m/s) are all "
                     f"above MAX_SPEED {cfg.get('MAX_SPEED', 2.5)}: the velocity cost can never reach "
                     "zero, and the reference points run ahead of the car (the tracking term pulls "
                     "forward and can cut corners).")
    if m:
        if m['steer_lock_pct'] > 20:
            hints.append(f"{m['steer_lock_pct']:.0f}% of sampled steering inputs sit at the "
                         f"+-{cfg.get('MAX_STEER', 0.38)} limit: U_STD steering "
                         f"{cfg.get('U_STD', ['?', '?'])[1]} is wide for this limit.")
        if m['period_over_dt_pct'] > 10:
            hints.append(f"{m['period_over_dt_pct']:.0f}% of control periods are longer than the "
                         f"plan's DT ({cfg.get('DT', 0.1) * 1e3:.0f} ms): commands arrive slower than "
                         "MPPI plans for.")
        if m['ess']['mean'] is not None and m['samples'] and m['ess']['mean'] < 0.01 * m['samples']:
            hints.append(f"Only ~{m['ess']['mean']:.0f} of {m['samples']} samples shape each plan "
                         "(effective sample size): LAMBDA is low, so the plan follows a few samples.")
        share = m['cost_share_pct']
        if share:
            top = max(share, key=share.get)
            hints.append(f"Largest cost term on average: {top} ({share[top]:.0f}% of the total).")
    if r['wall_hits']:
        hints.append(f"{r['wall_hits']} wall hit(s): see events.csv and the red X on run.png.")
    if r['opp_contacts']:
        b = cfg.get('CAR_RADIUS', 0.16) + cfg.get('OPPONENT_BUBBLE', 0.3)
        secs = sum(o['contact_s'] for o in r['opponents'].values())
        hints.append(f"{r['opp_contacts']} opponent contact(s), {secs:.1f} s in contact. The opponent "
                     f"cost starts at {b:.2f} m from your rear axle to its center: touching nose to "
                     f"tail is ~{LR + CAR_LENGTH:.2f} m, so it costs nothing.")
        for name, p in r['detector']['per_opponent'].items():
            if p.get('detected_touching_pct') is not None and p['detected_touching_pct'] < 50:
                hints.append(f"Car {name} was detected only {p['detected_touching_pct']:.0f}% of the "
                             f"{p['touching_s']:.1f} s it touched you: MPPI could not see it then.")
    det = r['detector']
    if det['ghost_events']:
        hints.append(f"{det['ghost_events']} ghost detection event(s) (no real car within {GHOST_M} m). "
                     f"Detector laser_x_offset = {det['laser_x_offset']} (the sim needs 0.275).")
    if det['id_swaps']:
        hints.append(f"{det['id_swaps']} slot ID swap(s): a slot switched cars without timing out.")
    if det['slot_reuse']:
        hints.append(f"{det['slot_reuse']} slot reuse(s): the predictor for that slot is not reset and "
                     "starts the new car with the old one's speed.")
    for name, p in r['predictor']['per_opponent'].items():
        if p.get('err_1s_m') is not None and p['err_1s_m'] > 0.5:
            hints.append(f"Opponent {name}: prediction error {p['err_1s_m']:.2f} m at 1 s ahead.")
    if d['realtime_factor'] is not None and d['realtime_factor'] < 0.97:
        hints.append(f"The sim ran at {d['realtime_factor']:.2f} x real time (CPU or RAM starved): "
                     "close Foxglove tabs and other programs before timing runs.")
    return hints


# ---------------------------------------------------------------- text output

def summary_text(meta, r):
    L = []
    add = L.append
    add(f"MPPI run {r['run']}   {r['branch']} @ {r['commit']}")
    if r['note']:
        add(f"note: {r['note']}")
    for w in r['warnings']:
        add(f"WARNING: {w}")
    d = r['driving']
    add('')
    add('DRIVING')
    lt = r['lap_time']
    if r['laps']:
        add(f"  laps            {len(r['laps'])}: " + ', '.join(f"{lp['lap_time_s']:.2f}" for lp in r['laps'])
            + f" s   (mean {fmt(lt['mean'])}, best {fmt(lt['best'])})")
        ls = r['lap_time_sim']
        add(f"  laps, sim time  " + ', '.join(fmt(lp.get('lap_time_sim_s')) for lp in r['laps'])
            + f" s   (mean {fmt(ls['mean'])}, best {fmt(ls['best'])}; wall time x the sim's realtime factor)")
    else:
        add('  laps            none complete (laps are timed between crossings of the '
            "raceline's first waypoint)")
    add(f"  duration        {d['duration_s']:.1f} s")
    add(f"  wall hits       {r['wall_hits']}    opponent contacts {r['opp_contacts']}")
    add(f"  speed           avg {fmt(d['avg_speed_mps'])} m/s, max {fmt(d['max_speed_mps'])}, "
        f"{d['at_cap_pct']:.0f}% of the time at the cap   (raceline asks "
        f"{d['raceline_speed_range_mps'][0]:.1f}-{d['raceline_speed_range_mps'][1]:.1f})")
    add(f"  lateral error   mean {fmt(d['mean_abs_e_m'], 3)} m (corners {fmt(d['corner_mean_abs_e_m'], 3)}, "
        f"straights {fmt(d['straight_mean_abs_e_m'], 3)}), max {fmt(d['max_abs_e_m'], 3)}")
    add(f"  heading error   mean {fmt(d['mean_abs_heading_err_deg'], 1)} deg")
    osc = d['steer_oscillation'] or {}
    add(f"  steering        at the limit {fmt(d['steer_at_limit_pct'], 1)}% of commands, "
        f"wiggle {fmt(osc.get('rms_rad'), 3)} rad rms at {fmt(osc.get('freq_hz'), 2)} Hz")
    add(f"  sim speed       {fmt(d['realtime_factor'])} x real time")
    m = r['mppi']
    add('')
    add('MPPI')
    if m:
        add(f"  callback        mean {fmt(m['callback_ms']['mean'], 1)} ms, p95 {fmt(m['callback_ms']['p95'], 1)}, "
            f"max {fmt(m['callback_ms']['max'], 1)}   (mppi_step {fmt(m['mppi_ms']['mean'], 1)} ms)")
        add(f"  control period  mean {fmt(m['period_ms']['mean'], 1)} ms, p95 {fmt(m['period_ms']['p95'], 1)}; "
            f"{m['period_over_dt_pct']:.0f}% longer than DT   (first {SKIP_CALLBACKS} callbacks, "
            "which compile, left out)")
        if m['debug_ms']['mean'] is not None:
            add(f"  debug overhead  {fmt(m['debug_ms']['mean'], 2)} ms per callback (p95 "
                f"{fmt(m['debug_ms']['p95'], 2)}), after /drive: delays only the next callback")
        add(f"  samples         {m['samples']}; effective {fmt(m['ess']['mean'], 0)} (mean), "
            f"{m['steer_lock_pct']:.0f}% of sampled steering at the limit")
        add('  cost of the chosen plan (mean per callback, share of the total):')
        for name, val in m['cost_mean'].items():
            add(f"      {name:10s} {val:9.2f}   {m['cost_share_pct'].get(name, 0):5.1f}%")
        add(f"  plan within the wall bubble in {m['plan_wall_violation_pct']:.1f}% of callbacks; "
            f"an opponent prediction was active in {m['opponent_active_pct']:.0f}%")
        if m.get('track_split'):
            ts, wd, fe = m['track_split'], m['w_d'], m['frenet_err']
            add(f"  track split     d {ts['d']:.2f}, lag {ts['lag']:.2f} (mean per callback); "
                f"w_d mean {fmt(wd['mean'], 3)} (full {wd['full']}), lowered in {wd['reduced_pct']:.0f}% of callbacks")
            add(f"  cheap vs exact  d: mean {fmt(fe['d']['mean'], 3)}, p95 {fmt(fe['d']['p95'], 3)}, "
                f"max {fmt(fe['d']['max'], 3)} m; lag: mean {fmt(fe['lag']['mean'], 3)}, "
                f"p95 {fmt(fe['lag']['p95'], 3)}, max {fmt(fe['lag']['max'], 3)} m (largest per plan)")
    else:
        add('  no /mppi/stats (publish_debug was off)')
    if r['opponents']:
        add('')
        add('OPPONENTS (true poses from the sim)')
        for name, o in r['opponents'].items():
            dur = [x for x in o['overtake_durations_s'] if x is not None]
            add(f"  {name}: speed {fmt(o['mean_speed_mps'])} m/s; closest bubble distance "
                f"{fmt(o['min_bubble_dist_m'])} m, {o['inside_bubble_s']:.1f} s inside the bubble; "
                f"contacts {o['contacts']} ({o['contact_s']:.1f} s)")
            add(f"     overtakes {o['overtakes']}" + (f" ({', '.join(f'{x:.1f}' for x in dur)} s from "
                                                        "3 m behind)" if dur else '')
                + f", overtaken {o['overtaken_by']}, {o['close_behind_s']:.1f} s within 1.5 m behind")
    hits = [ev for ev in r['events'] if ev['event'] in ('wall_hit', 'opponent_contact')]
    if hits:
        add('')
        add(f'WALL HITS AND CONTACTS (each with the {HIT_WINDOW_S:.0f} s before it; pictures in hits/)')
        for n, h in enumerate(hits, 1):
            what = 'wall hit' if h['event'] == 'wall_hit' else f"contact with car {h['opponent']}"
            add(f"  {n}. {what} at t={h['t_s']:.2f} s ({h['segment']}, x {h['x']}, y {h['y']}), "
                f"{h['speed_mps']} m/s, lasted {h['duration_s']} s")
            add(f"     likely cause: {h.get('cause')}")
            add(f"     longest /drive gap {fmt(h.get('cmd_gap_max_s'))} s, slowest callback "
                f"{fmt(h.get('callback_max_ms'), 0)} ms; plan's wall clearance {fmt(h.get('plan_min_wall_m'))} m; "
                f"ghosts {h['ghosts_before']}; nearest car {h.get('nearest_car') or '-'} "
                f"{fmt(h.get('nearest_car_m'))} m; opponent slots active: {h.get('slots_active') or 'none'}")
    det = r['detector']
    add('')
    add(f"DETECTOR (laser_x_offset {det['laser_x_offset']})")
    add(f"  messages {det['messages']}, ghost messages {det['ghost_msgs']} in {det['ghost_events']} "
        f"event(s); ID swaps {det['id_swaps']}, slot reuse {det['slot_reuse']}")
    add(f"  points off the map per scan: mean {fmt(det['dynamic_points']['mean'], 1)}")
    for name, p in det['per_opponent'].items():
        add(f"  {name}: detected {fmt(p.get('detected_pct'), 0)}% of {fmt(p.get('in_range_s'), 1)} s in range; "
            f"position error mean {fmt(p['mean_error_m'], 3)} m, p95 {fmt(p['p95_error_m'], 3)}; "
            f"bias along {fmt(p.get('along_bias_m'), 3)}, sideways {fmt(p.get('lateral_bias_m'), 3)}"
            + (f"; detected {p['detected_touching_pct']:.0f}% of {p['touching_s']:.1f} s touching you"
               if p.get('detected_touching_pct') is not None else ''))
    pr = r['predictor']
    if pr['per_opponent'] or pr['messages']:
        add('')
        add('PREDICTOR')
        add('  dropped (empty path) per slot: ' + ', '.join(f"{k}: {v}" for k, v in pr['dropped'].items()))
        for name, p in pr['per_opponent'].items():
            add(f"  {name}: position error now {fmt(p.get('err_0s_m'))} m, 0.5 s {fmt(p.get('err_0.5s_m'))}, "
                f"1 s {fmt(p.get('err_1s_m'))}, 2 s {fmt(p.get('err_2s_m'))}; speed error "
                f"{fmt(p.get('speed_err_mean_abs_mps'))} m/s (bias {fmt(p.get('speed_bias_mps'))})")
    if r['hints']:
        add('')
        add('HINTS')
        for h in r['hints']:
            add(f"  - {h}")
    return '\n'.join(L) + '\n'


def write_csv(path, rows):
    keys = []
    for row in rows:
        keys += [k for k in row if k not in keys]
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys or ['none'])
        w.writeheader()
        w.writerows(rows)


def append_index(data_dir, meta, r):
    cfg = (meta.get('mppi') or {}).get('mppi_config', {})
    m, d, det = r['mppi'] or {}, r['driving'], r['detector']
    pred1 = [p.get('err_1s_m') for p in r['predictor']['per_opponent'].values() if p.get('err_1s_m') is not None]
    rate = [p.get('detected_pct') for p in det['per_opponent'].values() if p.get('detected_pct') is not None]
    row = {'run': r['run'], 'note': r['note'], 'branch': r['branch'], 'commit': r['commit'],
           'duration_s': round(d['duration_s'], 1), 'laps': len(r['laps']),
           'lap_mean_s': r['lap_time']['mean'], 'lap_best_s': r['lap_time']['best'],
           'wall_hits': r['wall_hits'], 'opp_contacts': r['opp_contacts'],
           'avg_speed_mps': d['avg_speed_mps'], 'e_mean_m': d['mean_abs_e_m'],
           'e_corner_mean_m': d['corner_mean_abs_e_m'], 'e_max_m': d['max_abs_e_m'],
           'callback_mean_ms': (m.get('callback_ms') or {}).get('mean'),
           'callback_p95_ms': (m.get('callback_ms') or {}).get('p95'),
           'period_over_dt_pct': m.get('period_over_dt_pct'), 'steer_lock_pct': m.get('steer_lock_pct'),
           'ess_mean': (m.get('ess') or {}).get('mean'), 'realtime_factor': d['realtime_factor'],
           'opponents': len(r['opponents']),
           'overtakes': sum(o['overtakes'] for o in r['opponents'].values()),
           'min_bubble_dist_m': min([o['min_bubble_dist_m'] for o in r['opponents'].values()
                                     if o['min_bubble_dist_m'] is not None], default=None),
           'ghost_events': det['ghost_events'], 'id_swaps': det['id_swaps'],
           'detect_pct': float(np.mean(rate)) if rate else None,
           'pred_err_1s_m': float(np.mean(pred1)) if pred1 else None,
           'laser_x_offset': det['laser_x_offset'],
           **{k: cfg.get(k) for k in INDEX_FIELDS[INDEX_FIELDS.index('T'):]}}
    row = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}
    path = data_dir / 'runs.csv'
    new = not path.exists()
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=INDEX_FIELDS, extrasaction='ignore')
        if new:
            w.writeheader()
        w.writerow(row)


# ---------------------------------------------------------------- plots

def draw_map(ax, meta, track, pts):
    """Map image (if found), raceline, and limits around the raceline and pts."""
    import matplotlib.pyplot as plt
    mp = meta.get('map')
    if mp and Path(mp['image']).is_file():
        img = plt.imread(mp['image'])
        if img.ndim == 3:
            img = img[..., :3].mean(-1)
        h, w = img.shape
        r, (ox, oy) = mp['resolution'], mp['origin'][:2]
        ax.imshow(img, cmap='gray', vmin=0, vmax=1, origin='upper', alpha=0.55,
                  extent=[ox, ox + w * r, oy, oy + h * r], zorder=0)
    rl = np.r_[track['A'], track['A'][:1]]
    ax.plot(rl[:, 0], rl[:, 1], '--', color='#777777', lw=0.9, zorder=1, label='raceline')
    allp = np.r_[rl, pts] if len(pts) else rl
    lo, hi = np.nanmin(allp, axis=0) - 1.5, np.nanmax(allp, axis=0) + 1.5
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])


def mark_events(axes, events, crossings):
    for ax in axes:
        for c in crossings:
            ax.axvline(c, color='#999999', lw=0.6, ls=':', zorder=0)
        for ev in events:
            if ev['event'] in ('wall_hit', 'opponent_contact'):
                c = '#d62728' if ev['event'] == 'wall_hit' else '#e6550d'
                ax.axvline(ev['t_s'], color=c, lw=1.2, alpha=0.8, zorder=1)
                if (ev.get('duration_s') or 0) > 0.2:          # long contact: shade all of it
                    ax.axvspan(ev['t_s'], ev['t_s'] + ev['duration_s'], color=c, alpha=0.12, zorder=0)


def plot_run(run_dir, meta, track, r, sr, events):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    cfg = (meta.get('mppi') or {}).get('mppi_config', {})
    t, x, y, v, e = sr['t'], sr['x'], sr['y'], sr['v'], sr['e']
    # the track is wide: map across the top, timelines below it on one shared time axis
    fig = plt.figure(figsize=(16, 15), constrained_layout=True)
    gs = fig.add_gridspec(6, 1, height_ratios=[4.2, 1.3, 1.3, 1.3, 1.3, 1.5])
    ax_map = fig.add_subplot(gs[0])
    axes = [fig.add_subplot(gs[1])]
    axes += [fig.add_subplot(gs[i], sharex=axes[0]) for i in range(2, 6)]
    lt = r['lap_time']
    laps = (f"{len(r['laps'])} lap(s), best {lt['best']:.2f} s" if r['laps'] else 'no complete lap')
    fig.suptitle(f"MPPI run {r['run']}  ({r['branch']} @ {r['commit']})   {laps}, "
                 f"{r['wall_hits']} wall hit(s), {r['opp_contacts']} opponent contact(s)"
                 + (f"\n{r['note']}" if r['note'] else ''), fontsize=13, x=0.01, ha='left')

    # map: your path coloured by speed, opponents, events
    draw_map(ax_map, meta, track, np.c_[x, y])
    for o in sr['opps']:
        ax_map.plot(o.cx, o.cy, color=COLORS[o.k], lw=1.0, alpha=0.7, zorder=2,
                    label=f'opponent {o.name} (true)')
    if len(t) > 1:
        seg = np.stack([np.c_[x[:-1], y[:-1]], np.c_[x[1:], y[1:]]], axis=1)
        lc = LineCollection(seg, cmap='viridis', norm=plt.Normalize(0, cfg.get('MAX_SPEED', 2.5)),
                            lw=2.2, zorder=3)
        lc.set_array(v[:-1])
        ax_map.add_collection(lc)
        fig.colorbar(lc, ax=ax_map, shrink=0.8, pad=0.01, label='your speed [m/s]')
        ax_map.plot(x[0], y[0], 'o', color='black', ms=7, zorder=5, label='start')
    det, hold = sr['det'], sr['holder']
    if len(det) and (hold < 0).any():
        ax_map.scatter(det[hold < 0, 2], det[hold < 0, 3], s=10, color=COLORS[-1], zorder=4,
                       label='ghost detections')
    for ev in events:
        if ev['event'] in ('wall_hit', 'opponent_contact'):
            ax_map.plot(ev['x'], ev['y'], 'X', ms=12, mec='white', zorder=6,
                        color='#d62728' if ev['event'] == 'wall_hit' else '#e6550d')
        elif ev['event'] == 'overtake':
            ax_map.plot(ev['x'], ev['y'], '^', ms=10, color='#31a354', mec='white', zorder=6)
    from matplotlib.lines import Line2D
    handles, _ = ax_map.get_legend_handles_labels()
    handles += [Line2D([], [], marker='X', ls='', color='#d62728', ms=9, label='wall hit'),
                Line2D([], [], marker='X', ls='', color='#e6550d', ms=9, label='opponent contact'),
                Line2D([], [], marker='^', ls='', color='#31a354', ms=9, label='overtake')]
    ax_map.legend(handles=handles, loc='upper left', bbox_to_anchor=(1.07, 1.0), fontsize=9,
                  frameon=False)
    ax_map.set_title('Track. Below: dotted vertical lines = lap crossings, red = wall hit, '
                     'orange = opponent contact (shaded while it lasts)', fontsize=11, loc='left')

    # speed
    ax = axes[0]
    dr = sr['drive']
    ax.plot(t, v, color=EGO, lw=1.3, label='speed')
    if len(dr):
        ax.plot(dr[:, 0], dr[:, 1], color='#999999', lw=0.8, label='command')
    ax.axhline(cfg.get('MAX_SPEED', 2.5), color='#d62728', ls='--', lw=0.9, label='MAX_SPEED')
    ax.set_ylabel('speed [m/s]')
    ax.legend(loc='lower right', fontsize=8, ncol=3)
    # lateral error, corners shaded
    ax = axes[1]
    for a, b in runs_of(sr['is_corner']):
        ax.axvspan(t[a], t[min(b, len(t) - 1)], color='#eeeeee', zorder=0)
    ax.plot(t, e, color=EGO, lw=1.1)
    ax.axhline(0, color='#555555', lw=0.6)
    ax.set_ylabel('lateral error [m]')
    ax.set_title('grey = corners', fontsize=8, loc='right')
    # steering
    ax = axes[2]
    if len(dr):
        ax.plot(dr[:, 0], dr[:, 2], color=EGO, lw=0.9)
    lim = cfg.get('MAX_STEER', 0.38)
    for sgn in (-1, 1):
        ax.axhline(sgn * lim, color='#d62728', ls='--', lw=0.8)
    ax.set_ylabel('steer cmd [rad]')
    m = r['mppi']
    if m:
        ax.set_title(f"{m['steer_lock_pct']:.0f}% of sampled steering at the limit", fontsize=8, loc='right')
    # timing
    ax = axes[3]
    col, ts = sr['stats'], sr['stats_t']
    if col:
        ax.plot(ts, col['period_ms'], color='#bbbbbb', lw=0.8, label='control period')
        ax.plot(ts, col['callback_ms'], color=EGO, lw=0.9, label='callback')
        ax.plot(ts, col['mppi_ms'], color='#7aa6ff', lw=0.8, label='mppi_step')
        ax.axhline(cfg.get('DT', 0.1) * 1e3, color='#d62728', ls='--', lw=0.8, label='DT')
        top = np.nanpercentile(col['period_ms'], 99.5) if np.isfinite(col['period_ms']).any() else 150
        ax.set_ylim(0, max(1.3 * cfg.get('DT', 0.1) * 1e3, 1.1 * top))
        ax.legend(loc='upper right', fontsize=8, ncol=4)
    else:
        ax.text(0.5, 0.5, 'no /mppi/stats (publish_debug off)', ha='center', transform=ax.transAxes)
    ax.set_ylabel('time [ms]')
    # cost shares
    ax = axes[4]
    if col and len(ts) > 5:
        names = [(f, n) for f, n in TERMS if f in col and np.nanmax(np.abs(col[f])) > 0]
        vals = np.array([np.clip(np.nan_to_num(col[f]), 0, None) for f, _ in names])
        k = max(1, int(round(0.5 / max(np.nanmedian(np.diff(ts)), 1e-3))))   # 0.5 s average
        vals = np.array([np.convolve(row, np.ones(k) / k, 'same') for row in vals])
        share = vals / np.maximum(vals.sum(0), 1e-9)
        ax.stackplot(ts, share, labels=[n for _, n in names],
                     colors=[TERM_COLORS[[f for f, _ in TERMS].index(f)] for f, _ in names])
        ax.set_ylim(0, 1)
        ax.legend(loc='upper center', fontsize=8, ncol=len(names), bbox_to_anchor=(0.5, -0.32))
    ax.set_ylabel('cost share')
    ax.set_xlabel('time since the first /drive [s]')
    mark_events(axes, events, sr['crossings'])
    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)
    fig.savefig(run_dir / 'run.png', dpi=110)
    plt.close(fig)


def plot_opponents(run_dir, meta, r, sr, events):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    cfg = (meta.get('mppi') or {}).get('mppi_config', {})
    t, opps, det, hold = sr['t'], sr['opps'], sr['det'], sr['holder']
    fig = plt.figure(figsize=(17, 11), constrained_layout=True)
    gs = fig.add_gridspec(5, 3)
    axes = [fig.add_subplot(gs[0, :2])]
    axes += [fig.add_subplot(gs[i, :2], sharex=axes[0]) for i in range(1, 5)]
    ax_pred = fig.add_subplot(gs[:2, 2])
    ax_tab = fig.add_subplot(gs[2:, 2])
    fig.suptitle(f"Opponents, run {r['run']}: detector and predictor against the sim's true poses",
                 fontsize=13, x=0.01, ha='left')
    name = lambda h: NAMES[h] if h >= 0 else 'ghost'

    # slot timeline: which real car (or ghost) each slot held, message by message
    ax = axes[0]
    for slot in range(3):
        m = det[:, 1] == slot
        ts, hs = det[m, 0], hold[m]
        if not len(ts):
            continue
        brk = np.nonzero((np.diff(ts) > 0.3) | (np.diff(hs) != 0))[0] + 1
        for a, b in zip(np.r_[0, brk], np.r_[brk, len(ts)]):
            ax.broken_barh([(ts[a], max(ts[b - 1] - ts[a], 0.05))], (slot - 0.35, 0.7),
                           color=COLORS[int(hs[a])])
    ax.set_yticks(range(3))
    ax.set_yticklabels([f'slot {i}' for i in range(3)])
    ax.set_ylim(-0.6, 2.6)
    ax.invert_yaxis()
    ax.legend(handles=[Line2D([], [], color=COLORS[o.k], lw=6, label=f'car {o.name}') for o in opps]
              + [Line2D([], [], color=COLORS[-1], lw=6, label='ghost')], loc='upper right',
              fontsize=8, ncol=4)
    ax.set_title('What each detector slot held (only while it published)', fontsize=10, loc='left')
    # bubble distance
    ax = axes[1]
    for o in opps:
        ax.plot(t, sr['opp_series'][o.name]['_series']['d_bub'], color=COLORS[o.k], lw=1.1,
                label=f'car {o.name}')
    b = cfg.get('CAR_RADIUS', 0.16) + cfg.get('OPPONENT_BUBBLE', 0.3)
    ax.axhline(b, color='#d62728', ls='--', lw=0.9, label=f'bubble {b:.2f} m')
    ax.axhline(CAR_LENGTH, color='#555555', ls=':', lw=0.9, label=f'car length {CAR_LENGTH} m')
    ax.set_ylim(0, 4)
    ax.set_ylabel('rear axle to\ncar center [m]')
    ax.legend(loc='upper right', fontsize=8, ncol=5)
    # gap along the raceline
    ax = axes[2]
    for o in opps:
        g = sr['opp_series'][o.name]['_series']['gap'].copy()
        g[1:][np.abs(np.diff(g)) > 5.0] = np.nan          # no vertical line at the lap wrap
        ax.plot(t, g, color=COLORS[o.k], lw=1.1)
    ax.axhline(0, color='#555555', lw=0.7)
    for ev in events:
        if ev['event'] == 'overtake':
            ax.plot(ev['t_s'], 0, '^', color='#31a354', ms=9, mec='white')
    ax.set_ylim(-8, 8)
    ax.set_ylabel('gap [m]\n(+ = you ahead)')
    # detection error
    ax = axes[3]
    for o in opps:
        md = hold == o.k
        ax.scatter(det[md, 0], sr['derr'][md], s=4, color=COLORS[o.k])
    g = hold < 0
    if g.any():
        ax.plot(det[g, 0], np.full(g.sum(), 0.02), '|', color=COLORS[-1], ms=10, label='ghost')
        ax.legend(loc='upper right', fontsize=8)
    ax.set_ylim(0, GHOST_M)
    ax.set_ylabel('detection\nerror [m]')
    # speed: true vs the predictor's estimate
    ax = axes[4]
    est = sr['est']
    for o in opps:
        ax.plot(o.t[o.t >= 0], o.v[o.t >= 0], color=COLORS[o.k], lw=1.2, label=f'{o.name} true')
    if len(est):
        eh, _, _ = nearest_opponent(opps, est[:, 0], est[:, 2], est[:, 3], HOLDER_M)
        for o in opps:
            mm = eh == o.k
            ax.scatter(est[mm, 0], est[mm, 4], s=3, color=COLORS[o.k], alpha=0.5)
    ax.set_ylabel('opponent\nspeed [m/s]')
    ax.set_xlabel('time since the first /drive [s]   (lines = true, dots = predictor estimate)')
    mark_events(axes[1:], events, [])
    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)

    # prediction error vs look-ahead
    ax = ax_pred
    for o in opps:
        c = sr['curves'].get(o.name)
        if c is not None and np.isfinite(c).any():
            ax.plot(np.arange(len(c)) * sr['pdt'], c, 'o-', ms=3, color=COLORS[o.k], label=f'car {o.name}')
    ax.axhline(b, color='#d62728', ls='--', lw=0.8)
    ax.set_xlabel('look-ahead [s]')
    ax.set_ylabel('mean position error [m]')
    ax.set_title('Prediction error vs look-ahead (dashed = bubble)', fontsize=10, loc='left')
    ax.set_ylim(bottom=0)
    if opps:
        ax.legend(fontsize=8)
    # numbers
    ax = ax_tab
    ax.axis('off')
    det_r, pr = r['detector'], r['predictor']['per_opponent']
    lines = [f"laser_x_offset {det_r['laser_x_offset']}",
             f"ghost events {det_r['ghost_events']}  ({det_r['ghost_msgs']} messages)",
             f"ID swaps {det_r['id_swaps']},  slot reuse {det_r['slot_reuse']}", '']
    for o in opps:
        dp, pp, oo = det_r['per_opponent'].get(o.name, {}), pr.get(o.name, {}), r['opponents'][o.name]
        lines += [f"car {o.name}",
                  f"  detected {fmt(dp.get('detected_pct'), 0)}% of time in range",
                  f"  position error {fmt(dp.get('mean_error_m'), 3)} m"
                  f" (along {fmt(dp.get('along_bias_m'), 2)}, side {fmt(dp.get('lateral_bias_m'), 2)})",
                  f"  prediction 0.5/1/2 s: {fmt(pp.get('err_0.5s_m'))} / {fmt(pp.get('err_1s_m'))}"
                  f" / {fmt(pp.get('err_2s_m'))} m",
                  f"  speed error {fmt(pp.get('speed_err_mean_abs_mps'))} m/s",
                  f"  closest {fmt(oo['min_bubble_dist_m'])} m, contacts {oo['contacts']},"
                  f" overtakes {oo['overtakes']}", '']
    ax.text(0, 1, '\n'.join(lines), va='top', family='monospace', fontsize=9.5)
    fig.savefig(run_dir / 'opponents.png', dpi=110)
    plt.close(fig)


def plot_hits(run_dir, meta, track, r, sr, max_hits=8):
    """hits/hit_<n>.png: a close-up of the HIT_WINDOW_S before each wall hit / contact."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    cfg = (meta.get('mppi') or {}).get('mppi_config', {})
    hits = [ev for ev in r['events'] if ev['event'] in ('wall_hit', 'opponent_contact')][:max_hits]
    if not hits:
        return
    out = run_dir / 'hits'
    out.mkdir(exist_ok=True)
    t, x, y, v = sr['t'], sr['x'], sr['y'], sr['v']
    plan, pred, npts, det, hold = sr['plan'], sr['pred'], sr['npts'], sr['det'], sr['holder']
    dr, col, ts = sr['drive'], sr['stats'], sr['stats_t']
    for n, h in enumerate(hits, 1):
        th = h['t_s']
        t0 = th - HIT_WINDOW_S
        fig = plt.figure(figsize=(15, 6.5), constrained_layout=True)
        gs = fig.add_gridspec(3, 2, width_ratios=[1.25, 1])
        ax = fig.add_subplot(gs[:, 0])
        what = 'Wall hit' if h['event'] == 'wall_hit' else f"Contact with car {h['opponent']}"
        fig.suptitle(f"{what} {n} at t = {th:.2f} s ({h['segment']}): {h.get('cause')}",
                     fontsize=11, x=0.01, ha='left')
        # close-up map
        draw_map(ax, meta, track, np.zeros((0, 2)))
        R = 3.0
        ax.set_xlim(h['x'] - R * 1.3, h['x'] + R * 1.3)
        ax.set_ylim(h['y'] - R, h['y'] + R)
        if len(plan):
            k = (plan[:, 0] >= t0) & (plan[:, 0] <= th)
            idx = np.nonzero(k)[0][::max(1, int(k.sum() / 10))]      # ~10 plans in the window
            m = (plan.shape[1] - 1) // 2
            for c, i in enumerate(idx):
                a = 0.25 + 0.75 * c / max(len(idx) - 1, 1)
                ax.plot(plan[i, 1:1 + m], plan[i, 1 + m:], color=EGO, lw=1.0, alpha=a, zorder=3)
        w = (t >= t0) & (t <= th + 0.3)
        sc = ax.scatter(x[w], y[w], c=t[w] - th, cmap='viridis', s=6, zorder=4)
        fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.01, label='time relative to the hit [s]')
        ax.plot(h['x'], h['y'], 'X', ms=14, color='#d62728' if h['event'] == 'wall_hit' else '#e6550d',
                mec='white', zorder=6)
        wd = (det[:, 0] >= t0) & (det[:, 0] <= th)
        for hh in np.unique(hold[wd]):
            mm = wd & (hold == hh)
            ax.scatter(det[mm, 2], det[mm, 3], s=14, color=COLORS[int(hh)], marker='s', zorder=5)
        for o in sr['opps']:
            ow = (o.t >= t0) & (o.t <= th)
            ax.plot(o.cx[ow], o.cy[ow], color=COLORS[o.k], lw=2.5, alpha=0.6, zorder=2)
        if npts and len(pred):
            for slot in range(3):
                pm = np.nonzero((pred[:, 1] == slot) & (pred[:, 0] <= th) & (pred[:, 0] >= t0)
                                & (pred[:, 2] > 0))[0]
                if len(pm):
                    i = pm[-1]
                    ax.plot(pred[i, 3:3 + npts], pred[i, 3 + npts:3 + 2 * npts], '--', color='black',
                            lw=1.2, zorder=5)
        ax.legend(handles=[
            Line2D([], [], color=EGO, lw=1.5, label="MPPI's chosen plans (darker = later)"),
            Line2D([], [], marker='s', ls='', color=COLORS[-1], label='ghost detections'),
            Line2D([], [], marker='s', ls='', color=COLORS[0], label='detections of a real car'),
            Line2D([], [], color=COLORS[0], lw=2.5, alpha=0.6, label='opponent true path'),
            Line2D([], [], color='black', ls='--', label='last opponent prediction')],
            loc='upper left', fontsize=8, framealpha=0.9)
        ax.set_title(f'Last {HIT_WINDOW_S:.0f} s before the hit', fontsize=10, loc='left')
        # timelines around the hit
        a1 = fig.add_subplot(gs[0, 1])
        a2 = fig.add_subplot(gs[1, 1], sharex=a1)
        a3 = fig.add_subplot(gs[2, 1], sharex=a1)
        lo, hi = th - HIT_WINDOW_S - 1.0, th + 1.0
        w2 = (t >= lo) & (t <= hi)
        a1.plot(t[w2] - th, v[w2], color=EGO, label='speed')
        d2 = (dr[:, 0] >= lo) & (dr[:, 0] <= hi)
        a1.plot(dr[d2, 0] - th, dr[d2, 1], '.', ms=3, color='#999999', label='/drive speed (one dot per command)')
        a1.set_ylabel('m/s')
        a1.legend(fontsize=8, loc='lower left')
        a2.plot(dr[d2, 0] - th, dr[d2, 2], '.-', ms=3, lw=0.8, color=EGO)
        for sgn in (-1, 1):
            a2.axhline(sgn * cfg.get('MAX_STEER', 0.38), color='#d62728', ls='--', lw=0.8)
        a2.set_ylabel('steer cmd [rad]')
        if col:
            s2 = (ts >= lo) & (ts <= hi)
            a3.plot(ts[s2] - th, col['plan_min_wall_m'][s2], color='#636363', label="plan's closest wall [m]")
            a3.axhline(cfg.get('CAR_RADIUS', 0.16) + cfg.get('WALL_BUBBLE', 0.2), color='#d62728', ls='--',
                       lw=0.8, label='wall bubble')
            for s in range(3):
                on = col[f'opp{s}_active'][s2] > 0
                if on.any():
                    a3.fill_between(ts[s2] - th, 0, 0.1, where=on, color=COLORS[s], alpha=0.5, step='mid',
                                    label=f'opponent slot {s} active')
            a3.set_ylim(bottom=0)
            a3.legend(fontsize=8, loc='lower left')
        a3.set_xlabel('time relative to the hit [s]   (gaps in the dots above = no /drive commands)')
        for a in (a1, a2, a3):
            a.axvline(0, color='#d62728', lw=1.2)
        for a in (a1, a2):
            a.tick_params(labelbottom=False)
        fig.savefig(out / f'hit_{n}.png', dpi=100)
        plt.close(fig)


# ---------------------------------------------------------------- entry point

def report(run_dir):
    run_dir = Path(run_dir)
    meta, track, r, sr, events = analyze(run_dir)
    text = summary_text(meta, r)
    (run_dir / 'summary.txt').write_text(text)
    print(text, flush=True)
    write_csv(run_dir / 'laps.csv', r['laps'])
    write_csv(run_dir / 'events.csv', events)
    (run_dir / 'results.json').write_text(json.dumps(r, indent=1, default=float))
    append_index(run_dir.parent, meta, r)
    try:
        plot_run(run_dir, meta, track, r, sr, events)
        if sr['opps'] or len(sr['det']):
            plot_opponents(run_dir, meta, r, sr, events)
        plot_hits(run_dir, meta, track, r, sr)
    except ImportError as exc:
        print(f'[run_analysis] no plots ({exc}); run with the .venv python', flush=True)
    print(f'[run_analysis] saved to {run_dir}', flush=True)
    return r


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    report(sys.argv[1])
