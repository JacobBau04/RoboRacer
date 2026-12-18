"""Yaw-rate models: how the yaw rate r follows the steering command. The yaw half of models.py.

Every model is  rhs(q, r, beta, v, a, d) -> (dr/dt, dbeta/dt)  on numpy arrays or torch tensors:
    r     yaw rate [rad/s]                 beta  sideslip [rad] (only the tyre model has it, else None)
    v     speed [m/s]                      a     longitudinal acceleration [m/s^2] (load transfer, tyre model only)
    d     wheel angle = steering command q['td'] seconds ago + q['d0'] (the filter / fit applies the delay)

    hold     1A: constant yaw rate (no steering input at all)
    kin1C    1C as it is in the repo: r relaxes to v tan(d) / L with time constant 0.1 s
    kinfit   + understeer K (r_ss = v tan(d) / (L + K v^2)), steering delay and offset, all fitted
    st_team  single-track model with tyres (the MPPI 'st' model), tyre values of the 12-06 MPPI refit
    st       the same model, tyres fitted here on the development runs only

The tyre model is mppi_node.dynamics_st (clipped linear tyres, load transfer), as in
system_id/mppi_mf_fit_2026-12-13/code/tyre_fit_mf.py: f_st. Below V_MIN it relaxes to the kinematic model, as the node does.
"""
from dataclasses import dataclass, field

import numpy as np

from models import clip, upper

L = 0.324
G = 9.81
M, LF, LR, H, V_MIN, MU = 3.74, 0.155, 0.169, 0.074, 1.0, 0.45     # mppi_params.yaml; M, LF, LR, H not measured


def _lib(*xs):
    for x in xs:
        if type(x).__module__.startswith('torch'):
            import torch
            return torch
    return np


def y_hold(q, r, beta, v, a, d):
    return 0.0 * r, None


def y_kin(q, r, beta, v, a, d):
    xp = _lib(r, v, d)
    return (v * xp.tan(d) / (L + q.get('K', 0.0) * v ** 2) - r) / q['tau'], None


def y_st(q, r, beta, v, a, d):
    xp = _lib(r, beta, v, d)
    vs = upper(v, V_MIN)
    fz_f = M * (G * LR - a * H) / L
    fz_r = M * (G * LF + a * H) / L
    f_f = MU * fz_f * clip(q['C_SF'] * (d - beta - LF * r / vs), -1.0, 1.0)
    f_r = MU * fz_r * clip(q['C_SR'] * (-beta + LR * r / vs), -1.0, 1.0)
    dr = (LF * f_f - LR * f_r) / q['I']
    db = (f_f + f_r) / (M * vs) - r
    low = (v < V_MIN) * 1.0                                   # the node: kinematic below V_MIN, time constant 0.1 s
    dr_k = (v * xp.tan(d) / L - r) / 0.1
    db_k = (xp.arctan(LR * xp.tan(d) / L) - beta) / 0.1
    return low * dr_k + (1 - low) * dr, low * db_k + (1 - low) * db


def beta_start(q, r, v):
    """Sideslip at a steady yaw rate r (tyre_fit_mf.start_state with the measured yaw rate)."""
    vs = upper(v, V_MIN)
    return LR * r / vs - vs * r / (MU * G * q['C_SR'])


@dataclass
class YSpec:
    rhs: callable
    p0: dict                                                  # start values of the fitted parameters
    fixed: dict = field(default_factory=dict)
    beta: bool = False                                        # has the sideslip state
    note: str = ''


BOUNDS = dict(tau=(0.02, 0.5), K=(0.0, 0.3), td=(0.0, 0.25), d0=(-0.1, 0.1), C_SF=(1.0, 80.0), C_SR=(1.0, 150.0),
              I=(0.02, 0.6))

YAW = {
    'hold': YSpec(y_hold, {}, note="constant yaw rate (filter 1A's idea)"),
    'kin1C': YSpec(y_kin, {}, fixed=dict(tau=0.1, K=0.0, td=0.0, d0=0.0), note='1C as it is: v tan(steer) / L, tau 0.1 s'),
    'kinfit': YSpec(y_kin, dict(tau=0.08, K=0.023, td=0.065, d0=0.0),
                    note='kinematic + understeer, steering delay and offset, fitted'),
    'st_team': YSpec(y_st, {}, fixed=dict(C_SF=8.0, C_SR=25.0, I=0.12, td=0.08, d0=0.0), beta=True,
                     note='single-track tyre model, tyre values of the 12-06 MPPI refit'),
    'st': YSpec(y_st, dict(C_SF=8.0, C_SR=25.0, I=0.12, td=0.08, d0=0.0), beta=True,
                note='single-track tyre model, tyres fitted on the development runs'),
}


def params(name, fitted=None):
    s = YAW[name]
    return {**s.p0, **s.fixed, **(fitted or {})}
