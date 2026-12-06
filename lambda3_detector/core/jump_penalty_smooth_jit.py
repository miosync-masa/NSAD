"""Stage 2: a differentiable jump penalty with an exact analytic gradient.

The shipped penalty, in `inverse_problem_jit` and `inverse_problem_sparse_jit`, is

    J_ind(Lambda) = sum_p sum_t  w * delta[p,t] * 1[delta[p,t] > theta_p]

with ``delta[p,t] = |Lambda[p,t+1] - Lambda[p,t]|`` and an adaptive threshold
``theta_p = mean(delta_p) + 2.5 * std(delta_p)``. Two audit findings apply (§9.4):

  1. the indicator makes J discontinuous in Lambda -- a single delta crossing
     theta moves the objective by ``w * theta`` (measured 0.500 against a median
     step of 1.45e-3 elsewhere, a ratio of 1,387);
  2. neither CPU driver passes ``jac``, so `scipy.optimize.minimize` finite-
     differences a discontinuous function.

This module provides the two smoothed forms the audit named, each returning its
value **and** its exact gradient:

    J_hinge  = sum  w * max(0, delta - theta)
    J_hinge2 = sum  w * max(0, delta - theta)^2

The gradient carries ``d(theta)/d(Lambda)``, which is the part that is easy to
drop and wrong to drop. Writing ``r_t = max(0, delta_t - theta)``, ``T`` for the
number of differences, ``m = mean(delta)`` and ``s = std(delta)``:

    dJ2/d(delta_u) = 2w*r_u - 2w*R*( 1/T + 2.5*(delta_u - m)/(T*s) ),  R = sum_t r_t
    d(delta_u)/d(Lambda[p,u+1]) = +sign(d_u),   d(delta_u)/d(Lambda[p,u]) = -sign(d_u)

so the threshold term couples **every** difference in a path to **every** other
one: a penalty on one jump changes the gradient at every frame of that path.
That coupling is absent from a fixed-threshold penalty, which is why the two are
offered as separate variants rather than one function with a parameter.

Caveats stated rather than hidden:

  * ``theta`` is not differentiable where ``s = 0`` (a constant-slope path). The
    2.5*std term's derivative is then taken as 0, which is a subgradient, not
    the derivative; `jump_penalty_smooth_jit` reports this through its
    ``n_nondiff`` return value so a caller can see it happened.
  * the degeneracy test on ``s`` is **relative**, ``s <= rel_eps * mean(delta)``
    with ``rel_eps = 1e-12``, not ``s == 0``. An absolute test would almost never
    fire: a mathematically constant slope built with ``np.linspace(0, 1, 50)``
    has ``std(delta) = 3.5e-17``, and one built with ``np.cumsum`` has 4.2e-16,
    so only an exactly representable slope such as ``np.arange(50)*1.0`` reaches
    ``s == 0``. The relative test also bounds the ``1/(T*s)`` factor in the
    gradient, which an absolute test leaves free to blow up just above zero.
  * ``|.|`` is not differentiable at ``d_u = 0``. ``sign(0) = 0`` is used, again a
    subgradient.
  * the hinge is C0 and the squared hinge is C1; only the squared hinge gives a
    gradient continuous in Lambda, which is what L-BFGS-B assumes.
  * **this module changes nothing.** It is not wired into either solver. Whether
    a smoothed penalty improves anything is a Stage 5/6 comparison, and the
    shipped indicator form stays the baseline arm.
"""

from typing import Tuple

import numpy as np
from numba import njit


@njit(cache=False)
def jump_penalty_smooth_jit(Lambda_matrix: np.ndarray,
                            jump_weight: float = 0.5,
                            k_sigma: float = 2.5,
                            squared: bool = True,
                            fixed_threshold: float = -1.0
                            ) -> Tuple[float, np.ndarray, int]:
    """Value, exact gradient and a non-differentiability count.

    Returns ``(value, grad, n_nondiff)`` where ``grad`` has the shape of
    ``Lambda_matrix``. ``n_nondiff`` counts the path/frame events where a
    subgradient was substituted for a derivative: a path with ``std(delta) = 0``
    under an adaptive threshold, plus every difference that is exactly zero.

    ``fixed_threshold >= 0`` uses that value for every path and drops the
    threshold's own derivative, which is then genuinely zero. A negative value
    (the default) uses ``mean(delta) + k_sigma * std(delta)`` per path and
    carries ``d(theta)/d(Lambda)``.
    """
    n_paths, n_events = Lambda_matrix.shape
    grad = np.zeros((n_paths, n_events))
    total = 0.0
    n_nondiff = 0

    if n_events < 2:
        return 0.0, grad, 0

    T = n_events - 1
    adaptive = fixed_threshold < 0.0

    for p in range(n_paths):
        d = np.empty(T)
        delta = np.empty(T)
        for t in range(T):
            d[t] = Lambda_matrix[p, t + 1] - Lambda_matrix[p, t]
            delta[t] = np.abs(d[t])
            if d[t] == 0.0:
                n_nondiff += 1

        if adaptive:
            m = np.mean(delta)
            s = np.std(delta)
            theta = m + k_sigma * s
        else:
            m = 0.0
            s = 0.0
            theta = fixed_threshold

        # relative degeneracy test; see the module docstring
        s_is_degenerate = adaptive and (s <= 1e-12 * m)

        R = 0.0
        r = np.empty(T)
        for t in range(T):
            excess = delta[t] - theta
            if excess > 0.0:
                r[t] = excess
            else:
                r[t] = 0.0
            R += r[t]
            if squared:
                total += jump_weight * r[t] * r[t]
            else:
                total += jump_weight * r[t]

        # d(value)/d(delta_u), including the threshold's own dependence
        use_std_term = adaptive and not s_is_degenerate
        if s_is_degenerate:
            n_nondiff += 1

        for u in range(T):
            if squared:
                dv = 2.0 * jump_weight * r[u]
                dR = 2.0 * jump_weight * R
            else:
                dv = jump_weight if r[u] > 0.0 else 0.0
                dR = jump_weight * _count_active(r)

            if adaptive:
                dtheta = 1.0 / T
                if use_std_term:
                    dtheta += k_sigma * (delta[u] - m) / (T * s)
                dv -= dR * dtheta

            sgn = 0.0
            if d[u] > 0.0:
                sgn = 1.0
            elif d[u] < 0.0:
                sgn = -1.0

            grad[p, u + 1] += dv * sgn
            grad[p, u] -= dv * sgn

    return total, grad, n_nondiff


@njit
def _count_active(r: np.ndarray) -> float:
    c = 0.0
    for i in range(len(r)):
        if r[i] > 0.0:
            c += 1.0
    return c


@njit
def jump_penalty_indicator_jit(Lambda_matrix: np.ndarray,
                               jump_weight: float = 0.5,
                               k_sigma: float = 2.5) -> float:
    """The shipped indicator penalty, isolated so the three forms are comparable.

    Reproduces the `jump_reg` block of `inverse_problem_objective_jit` exactly.
    It has no gradient to return, which is the point.
    """
    n_paths, n_events = Lambda_matrix.shape
    if n_events < 2:
        return 0.0
    total = 0.0
    for p in range(n_paths):
        delta = np.abs(Lambda_matrix[p, 1:] - Lambda_matrix[p, :-1])
        threshold = np.mean(delta) + k_sigma * np.std(delta)
        for t in range(len(delta)):
            if delta[t] > threshold:
                total += jump_weight * delta[t]
    return total
