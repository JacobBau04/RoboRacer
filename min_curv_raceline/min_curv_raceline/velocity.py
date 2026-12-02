"""Part B: forward-backward speed profile on a closed loop."""
import numpy as np


def cornering_cap(kappa, a_y_max, v_max):
    """v_i = min(sqrt(a_y_max / |kappa_i|), v_max); straight sections (kappa = 0) get v_max."""
    abs_k = np.abs(kappa)
    v = np.full(len(kappa), float(v_max))
    curved = abs_k > 1e-9
    v[curved] = np.minimum(np.sqrt(a_y_max / abs_k[curved]), v_max)
    return v


def forward_pass(v, kappa, l, a_x_max, a_y_max):
    """Acceleration limit, sweeping i = 0 -> N-1. Returns a NEW array (don't modify v).

    Inputs (N points on a closed loop, already rotated so index 0 is the slowest point):
        v        (N,)  speed limits so far (the cornering cap)
        kappa    (N,)  signed curvature
        l        (N,)  l[i] = distance from point i to point (i+1) % N
        a_x_max  float max forward acceleration
        a_y_max  float max lateral acceleration (mu * g)

    At each point i, with the speed v_i you have ALREADY settled:
        a_y = v_i^2 |kappa_i|
        a_x = a_x_max * sqrt(1 - (a_y / a_y_max)^2)    (0 if a_y >= a_y_max)
        v_{i+1} = min(v_{i+1}, sqrt(v_i^2 + 2 a_x l_i))

    Must be a plain loop: v_{i+1} depends on the v_i you just updated.
    The last step (i = N-1) would update point 0, but point 0 is the slowest point and
    is already at its cap, so looping to N-2 or to N-1 gives the same result.
    """
    v = v.copy()
    n = len(v)
    for i in range(n - 1):
        a_y = v[i] ** 2 * abs(kappa[i])
        budget = 1.0 - (a_y / a_y_max) ** 2          # share of the friction ellipse left
        a_x = a_x_max * np.sqrt(budget) if budget > 0.0 else 0.0
        v[i + 1] = min(v[i + 1], np.sqrt(v[i] ** 2 + 2.0 * a_x * l[i]))
    return v


def backward_pass(v, kappa, l, a_brake_max, a_y_max):
    """Braking limit, sweeping i = N-1 -> 0. Returns a NEW array (don't modify v).

    Same idea, mirrored: the friction budget is evaluated at point i+1 (the point you are
    braking INTO), and v_i is limited by how fast you can be at i and still brake to v_{i+1}:
        a_y = v_{i+1}^2 |kappa_{i+1}|
        a_b = a_brake_max * sqrt(1 - (a_y / a_y_max)^2)    (0 if a_y >= a_y_max)
        v_i = min(v_i, sqrt(v_{i+1}^2 + 2 a_b l_i))

    Do NOT skip i = N-1: there i+1 wraps to point 0 (the slowest point), and that is
    exactly the braking zone at the end of the array.
    """
    v = v.copy()
    n = len(v)
    for i in range(n - 1, -1, -1):
        j = (i + 1) % n                                 # point we brake into (wraps at the end)
        a_y = v[j] ** 2 * abs(kappa[j])
        budget = 1.0 - (a_y / a_y_max) ** 2
        a_b = a_brake_max * np.sqrt(budget) if budget > 0.0 else 0.0
        v[i] = min(v[i], np.sqrt(v[j] ** 2 + 2.0 * a_b * l[i]))
    return v


def speed_profile(xy, kappa, a_y_max, a_x_max, a_brake_max, v_max):
    """Full closed-loop profile. Returns v (N,), a_x (N,), l (N,)."""
    l = np.linalg.norm(np.roll(xy, -1, axis=0) - xy, axis=1)
    v = cornering_cap(kappa, a_y_max, v_max)

    # Start both sweeps at the slowest point: its speed is fixed by the cap,
    # so it is a correct starting value. Rotate so it is index 0, undo at the end.
    i0 = int(np.argmin(v))
    v, k_r, l_r = np.roll(v, -i0), np.roll(kappa, -i0), np.roll(l, -i0)

    v = forward_pass(v, k_r, l_r, a_x_max, a_y_max)
    v = backward_pass(v, k_r, l_r, a_brake_max, a_y_max)

    # Longitudinal acceleration from the FINAL speeds: v_{i+1}^2 = v_i^2 + 2 a_x l_i
    a_x = (np.roll(v, -1) ** 2 - v ** 2) / (2.0 * l_r)
    return np.roll(v, i0), np.roll(a_x, i0), l


def lap_time(v, l):
    """Time for one lap assuming constant acceleration on each segment."""
    return float(np.sum(2.0 * l / (v + np.roll(v, -1))))
