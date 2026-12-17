"""YOUR TASK 1: the minimum-curvature QP (Part A, step 4)."""
import cvxpy as cp  # noqa: F401  (you will use this)
import numpy as np  # noqa: F401


def solve_min_curvature_qp(c, G, alpha_min, alpha_max, kappa_max):
    """Solve one QP iteration and return the lateral offsets alpha.

        minimize over alpha:   || c + G @ alpha ||^2          (sum of squared curvature)
        subject to:            alpha_min <= alpha <= alpha_max (stay inside the walls)
                               -kappa_max <= c + G @ alpha <= kappa_max   (steering limit)

    Inputs (N = number of optimization points):
        c          (N,)    curvature at alpha = 0 under the current frozen x', y'
        G          (N, N)  sensitivity of curvature to alpha (dense)
        alpha_min  (N,)    lower bound per point (negative = toward the right wall)
        alpha_max  (N,)    upper bound per point (positive = toward the left wall)
        kappa_max  float   max |curvature| from the steering limit, tan(delta_max) / L

    Returns:
        alpha      (N,)    numpy array (not a cvxpy object)

    Must raise RuntimeError with the solver status if the solve does not succeed,
    so the caller can stop instead of silently using garbage.

    Hints:
      * Building blocks: cp.Variable, cp.sum_squares, cp.Minimize, cp.Problem, .solve().
      * Inequalities between a cvxpy expression and a numpy vector are element-wise,
        so each bullet in "subject to" is one or two lines.
      * After solving, look at problem.status. Accept 'optimal' (and decide whether
        you also accept 'optimal_inaccurate'). The answer is in your variable's .value.
      * A fresh cp.Problem every call is fine here: c and G change every iteration and
        the solve takes milliseconds. No Parameters or warm start needed.
      * Solver choice: OSQP and CLARABEL are both installed. If OSQP reports
        'optimal_inaccurate', try the other one or tighter tolerances.
    """


    alpha = cp.Variable(len(c))
    kappa = c + G @ alpha
    cost_function = cp.sum_squares(kappa)
    objective = cp.Minimize(cost_function)

    constraints = [
      alpha >= alpha_min,
      alpha <= alpha_max,
      kappa <= kappa_max,
      kappa >= -kappa_max
    ]

    prob = cp.Problem(objective, constraints)
    prob.solve(solver=cp.OSQP) #  verbose=True

    if prob.status not in ('optimal', 'optimal_inaccurate'):
      raise RuntimeError(f"QP failed {prob.status}")

    alpha_sol = np.asarray(alpha.value).reshape(-1)
    return alpha_sol
  