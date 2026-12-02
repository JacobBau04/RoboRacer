"""Part A math: closed cubic spline as matrices, linearized curvature, final rebuild.

Spline through points r_i = p_i + alpha_i * n_i, one cubic per segment, parameter t in [0, 1]:
    x_i(t) = a_i + b_i t + c_i t^2 + d_i t^3   (same for y)
with position, first- and second-derivative continuity at every point, wrapping around.

Your summary writes this as M A = b (4N unknowns per coordinate). Here the same system is
condensed: for equally spaced parameters the node second derivatives M_i obey
    M_{i-1} + 4 M_i + M_{i+1} = 6 (P_{i-1} - 2 P_i + P_{i+1})
and the node first derivatives are
    x'_i = (P_{i+1} - P_i) - (2 M_i + M_{i+1}) / 6.
Both are linear in the points P, so we can write them as N x N matrices:
    x'' = Kpp @ x_points,    x' = Kp @ x_points
and since x_points = px + nx * alpha, both are linear in alpha.
"""
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicSpline


def closed_spline_matrices(n_pts):
    """Return (Kp, Kpp): node first and second derivatives of a closed cubic spline."""
    eye = np.eye(n_pts)
    nxt = np.roll(eye, 1, axis=1)          # (nxt @ x)[i] = x[i+1], wrapping
    prv = nxt.T                            # (prv @ x)[i] = x[i-1]
    tridiag = 4.0 * eye + nxt + prv
    second_diff = nxt - 2.0 * eye + prv
    kpp = 6.0 * np.linalg.solve(tridiag, second_diff)
    kp = (nxt - eye) - (2.0 * eye + nxt) @ kpp / 6.0
    return kp, kpp


def linearized_curvature(p, n, alpha_ref, kp, kpp):
    """Curvature at the points as kappa ~= c + G @ alpha, frozen at alpha_ref.

    kappa = (x' y'' - y' x'') / (x'^2 + y'^2)^(3/2). x', y' and the denominator are taken
    from the line at alpha_ref (frozen); x'', y'' stay linear in alpha. At alpha = alpha_ref
    the result equals the exact spline curvature.
    """
    px, py = p[:, 0], p[:, 1]
    nx, ny = n[:, 0], n[:, 1]
    xd = kp @ (px + nx * alpha_ref)        # frozen x'
    yd = kp @ (py + ny * alpha_ref)        # frozen y'
    q = (xd ** 2 + yd ** 2) ** -1.5
    c = q * (xd * (kpp @ py) - yd * (kpp @ px))
    # kpp * ny[None, :] is kpp @ diag(ny): scales column j by ny[j]
    G = (q * xd)[:, None] * (kpp * ny[None, :]) - (q * yd)[:, None] * (kpp * nx[None, :])
    return c, G


def resample_closed_path(xy, ds):
    """Rebuild a closed path through xy, resample at equal arc length, compute exact geometry.

    Returns s (M,), xy (M, 2), psi (M,), kappa (M,), lap length.
    psi = atan2(y', x') (ROS convention: 0 = +x, CCW positive).
    """
    closed = np.vstack([xy, xy[:1]])
    tau = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))])
    cs = CubicSpline(tau, closed, bc_type='periodic')

    tau_d = np.linspace(0.0, tau[-1], 50 * len(xy) + 1)
    speed = np.linalg.norm(cs(tau_d, 1), axis=1)
    s_d = cumulative_trapezoid(speed, tau_d, initial=0.0)
    length = s_d[-1]
    m = int(round(length / ds))
    s = np.arange(m) * length / m
    tau_s = np.interp(s, s_d, tau_d)

    d1, d2 = cs(tau_s, 1), cs(tau_s, 2)
    psi = np.arctan2(d1[:, 1], d1[:, 0])
    kappa = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.linalg.norm(d1, axis=1) ** 3
    return s, cs(tau_s), psi, kappa, length
