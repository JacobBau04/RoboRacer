"""Vehicle model of estimator 1C (numpy only, no ROS). Used by ekf1c_core.py (the filter) and the tests.

Chosen by the 2026-12-17 comparison of 12 estimators on race-day data (system_id/estimator_1c_2026-12-17/): it
predicted speed, heading and position best, and it is the only one that stays usable when wheel speed and gyro drop out.

State  X = [v, z, b, r, beta, psi, x, y]
    v     speed [m/s] (wheel speed)              r      yaw rate [rad/s]
    z     acceleration the speed loop is building up [m/s^2]
    b     acceleration bias [m/s^2] (random walk: slope, drag, battery, whatever the speed loop misses)
    beta  sideslip at the centre of gravity [rad]
    psi, x, y  heading and position, dead-reckoned in the odom frame (rear axle), as robot_localization's ekf1
Inputs (zero-order hold of the commands the car received, each looked up its own delay ago)
    u = speed command (td_speed ago)             d = steering command (td_steer ago) + d0
    d1, d2 = steering command 40 / 80 ms before that, u2 = speed command 80 ms before u, vb = battery voltage
    (the history and the battery are only used by the residual network)

Speed: the VESC speed loop with an acceleration lag (model M6) plus the bias:
    dv/dt = z + b + net_v                  dz/dt = (clip(ku (u - v), -a_brake, a_max) - z) / ta      db/dt = 0
    The clip is the car's measured acceleration and braking (README "Measured car limits"). It never acts on the
    race-day data the model was scored on (MPPI's speed command stays within 0.8 m/s of the speed, so |ku (u - v)|
    < 3.6 m/s^2), but a joystick takeover (5 -> 0 m/s) or a launch from rest would otherwise ask for 26 m/s^2.
Yaw: single-track model with clipped linear tyres and load transfer (the MPPI 'st' model, mppi_node.dynamics_st):
    alpha_f = d - beta - LF r / v,   alpha_r = -beta + LR r / v,   F = MU Fz clip(C alpha, -1, 1)
    dr/dt = (LF F_f - LR F_r) / I + net_r       dbeta/dt = (F_f + F_r) / (M v) - r
    below V_MIN it relaxes to the kinematic bicycle (time constant 0.1 s), as the node does
Pose: dpsi/dt = r, dx/dt = v cos(psi), dy/dt = v sin(psi)  (no slip at the rear axle, as ekf1)
Residual network (optional): two bounded outputs added to dv/dt and dr/dt, 11 inputs, two tanh layers of 32; it starts
    at zero, so it only moves the physics where that paid off in training. Off below 0.25 m/s (it never saw standstill;
    full from 0.5 m/s, the training floor) and whenever there are no commands.

Without commands (none yet, or none for cmd_timeout: the car is not following any) the model falls back to 1A's idea:
    u = v (the speed loop has nothing to pull toward), dr/dt = 0 (constant yaw rate), beta relaxes to its steady value.

Parameters: fitted on the 23 development runs of 2026-12-06 (config/ekf1c.yaml). Equations and constants are the ones
the comparison scored (its code: jf.Model with speed 'M6' + bias, yaw 'st', residual nn2.Residual).
"""
import json
import math
from dataclasses import dataclass

import numpy as np

STATE = ('v', 'z', 'b', 'r', 'beta', 'psi', 'x', 'y')
IV, IZ, IB, IR, IBETA, IPSI, IX, IY = range(len(STATE))
N = len(STATE)
G = 9.81
NN_V0, NN_V1 = 0.25, 0.5     # residual network fades in between these speeds [m/s]
INPUT_KEYS = ('u', 'd', 'd1', 'd2', 'u2', 'vb')
FEATURES = ('v', 'u - v', 'r', 'd', 'v r', 'a base', 'dr base', 'd - d(-40 ms)', 'd - d(-80 ms)', 'u - u(-80 ms)',
            'vbat')


@dataclass
class Params1C:
    """Model parameters. Defaults = the fit on all development runs (results/speed_params.json 'M6' 'all',
    results/yaw.json 'st' 'params'); config/ekf1c.yaml sets them on the car."""
    ku: float = 5.143693612205222        # speed loop gain [1/s]
    ta: float = 0.08720813281462311      # acceleration lag [s]
    td_speed: float = 0.0                # speed command delay [s] (fit: 2e-13 s, i.e. none)
    a_max: float = 4.7                   # measured acceleration limit [m/s^2] (VESC ramp 21000 ERPM/s)
    a_brake: float = 4.5                 # measured braking limit [m/s^2] (4.25 in tyres, IMU)
    C_SF: float = 9.337159257924945      # front cornering stiffness [1/rad] (force / (MU Fz) per rad)
    C_SR: float = 32.375157088836986     # rear cornering stiffness [1/rad]
    I: float = 0.11162483444300172       # yaw inertia [kg m^2]
    td_steer: float = 0.08705511029595929  # steering command -> wheel angle delay [s]
    d0: float = 0.010995448522553752     # steering trim [rad], added to the command
    L: float = 0.324                     # wheelbase [m] (measured)
    M: float = 3.74                      # mass [kg]           (mppi_params.yaml; not measured)
    LF: float = 0.155                    # CoG -> front axle [m]
    LR: float = 0.169                    # CoG -> rear axle [m]
    H: float = 0.074                     # CoG height [m]
    MU: float = 0.45                     # friction coefficient of the tyre model
    V_MIN: float = 1.0                   # below this speed: kinematic yaw model
    kin_tau: float = 0.1                 # kinematic yaw model time constant [s]


def clip(x, lo, hi):
    return np.minimum(np.maximum(x, lo), hi)


def beta_start(p, r, v):
    """Sideslip in a steady turn at yaw rate r: the start value, and where beta relaxes to without commands."""
    vs = np.maximum(v, p.V_MIN)
    return p.LR * r / vs - vs * r / (p.MU * G * p.C_SR)


def yaw_st(p, r, beta, v, a, d):
    """Single-track tyre model: (dr/dt, dbeta/dt). a = longitudinal acceleration (load transfer)."""
    vs = np.maximum(v, p.V_MIN)
    fz_f = p.M * (G * p.LR - a * p.H) / p.L
    fz_r = p.M * (G * p.LF + a * p.H) / p.L
    f_f = p.MU * fz_f * clip(p.C_SF * (d - beta - p.LF * r / vs), -1.0, 1.0)
    f_r = p.MU * fz_r * clip(p.C_SR * (-beta + p.LR * r / vs), -1.0, 1.0)
    dr = (p.LF * f_f - p.LR * f_r) / p.I
    db = (f_f + f_r) / (p.M * vs) - r
    low = (v < p.V_MIN) * 1.0
    if not np.any(low):                                       # the usual case: skip the kinematic branch (same result)
        return dr, db
    dr_k = (v * np.tan(d) / p.L - r) / p.kin_tau
    db_k = (np.arctan(p.LR * np.tan(d) / p.L) - beta) / p.kin_tau
    return low * dr_k + (1 - low) * dr, low * db_k + (1 - low) * db


def features(v, u, r, d, a, dr, inp):
    F = np.empty(np.broadcast(v, u, r, d, a, dr).shape + (len(FEATURES),))
    for j, x in enumerate((v, u - v, r, d, v * r, a, dr, d - inp['d1'], d - inp['d2'], u - inp['u2'], inp['vb'])):
        F[..., j] = x
    return F


class Residual:
    """The trained residual network: features -> (added dv/dt, added dr/dt), each bounded by max_v / max_r."""

    def __init__(self, mean, std, layers, max_v, max_r, meta=None):
        self.mean, self.std = np.asarray(mean, float), np.asarray(std, float)
        self.layers = [(np.asarray(W, float), np.asarray(b, float)) for W, b in layers]
        self.max_v, self.max_r = float(max_v), float(max_r)
        self.meta = dict(meta or {})
        if self.mean.shape != (len(FEATURES),) or self.layers[-1][0].shape[0] != 2:
            raise ValueError(f'residual network: expected {len(FEATURES)} inputs and 2 outputs')

    def __call__(self, F):
        x = (F - self.mean) / self.std
        for W, b in self.layers[:-1]:
            x = np.tanh(x @ W.T + b)
        W, b = self.layers[-1]
        o = np.tanh(x @ W.T + b)
        o = np.where(np.isfinite(o), o, 0.0)            # a NaN input never reaches the state
        return self.max_v * o[..., 0], self.max_r * o[..., 1]

    @classmethod
    def from_json(cls, path):
        with open(path) as f:
            j = json.load(f)
        return cls(j['mean'], j['std'], [(l['W'], l['b']) for l in j['layers']], j['max_v'], j['max_r'],
                   j.get('meta'))

    def to_json(self, path):
        j = dict(meta=self.meta, features=list(FEATURES), mean=self.mean.tolist(), std=self.std.tolist(),
                 max_v=self.max_v, max_r=self.max_r,
                 layers=[dict(W=W.tolist(), b=b.tolist()) for W, b in self.layers])
        with open(path, 'w') as f:
            json.dump(j, f, indent=1)


def deriv(X, inp, p, net=None, commands=True):
    """dX/dt for states X (..., N). inp: dict of INPUT_KEYS (scalars or arrays broadcastable to X[..., 0]).
    commands=False: the no-command fallback (see the module docstring); inp is then not used."""
    v, z, b, r, beta, psi = (X[..., i] for i in (IV, IZ, IB, IR, IBETA, IPSI))
    a = z + b
    if commands:
        u, d = inp['u'], inp['d']
        dz = (clip(p.ku * (u - v), -p.a_brake, p.a_max) - z) / p.ta
        dr, db = yaw_st(p, r, beta, v, a, d)
        if net is not None:
            rv, rr = net(features(v, u, r, d, a, dr, inp))
            gate = clip((v - NN_V0) / (NN_V1 - NN_V0), 0.0, 1.0)
            a, dr = a + gate * rv, dr + gate * rr
    else:
        dz = -z / p.ta
        dr = 0.0 * r
        db = (beta_start(p, r, v) - beta) / p.kin_tau
    out = np.empty(X.shape)
    out[..., IV], out[..., IZ], out[..., IB], out[..., IR], out[..., IBETA] = a, dz, 0.0, dr, db
    out[..., IPSI], out[..., IX], out[..., IY] = r, v * np.cos(psi), v * np.sin(psi)
    return out


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi
