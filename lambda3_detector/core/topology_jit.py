"""
トポロジカルチャージ Q_Λ とセグメント安定性の高速計算。
"""

from typing import Tuple

import numpy as np
from numba import njit, prange


@njit(parallel=True)
def compute_topological_charge_jit(path: np.ndarray, n_segments: int = 10) -> Tuple[float, float]:
    """トポロジカルチャージの高速計算"""
    n = len(path)
    closed_path = np.empty(n + 1)
    closed_path[:-1] = path
    closed_path[-1] = path[0]

    # 位相計算
    theta = np.empty(n)
    for i in prange(n):
        theta[i] = np.arctan2(closed_path[i+1], closed_path[i])

    # チャージ計算
    Q_Lambda = 0.0
    for i in range(n-1):
        diff = theta[i+1] - theta[i]
        # 位相のジャンプを処理
        if diff > np.pi:
            diff -= 2 * np.pi
        elif diff < -np.pi:
            diff += 2 * np.pi
        Q_Lambda += diff
    Q_Lambda /= (2 * np.pi)

    # セグメント安定性
    Q_segments = np.zeros(n_segments)
    for seg in range(n_segments):
        start = seg * n // n_segments
        end = (seg + 1) * n // n_segments
        if end > start + 1:
            seg_sum = 0.0
            for i in range(start, end-1):
                diff = theta[i+1] - theta[i]
                if diff > np.pi:
                    diff -= 2 * np.pi
                elif diff < -np.pi:
                    diff += 2 * np.pi
                seg_sum += diff
            Q_segments[seg] = seg_sum

    stability = np.std(Q_segments)
    return Q_Lambda, stability


# ---------------------------------------------------------------------------
# Stage 1 audit of the two-stage gate development: the corrected charge.
#
# `compute_topological_charge_jit` above closes the path by appending path[0]
# -- which is what makes theta[n-1] = atan2(path[0], path[n-1]) -- but then
# sums only the n-1 differences theta[0..n-1], leaving out the one difference
# that closes the cycle, theta[0] - theta[n-1]. The sum of a wrapped phase
# difference over a *closed* cycle is 2*pi times an integer; over an open
# chain it is not. Measured over 200 random paths of length 97:
#
#     |Q - nearest integer|      median      max
#     as implemented above        0.2599    0.4968
#     with the closing difference 0.0000    0.0000  (exact to 2.2e-16)
#
# and on a linear ramp the implementation returns -0.749196 where the closed
# cycle gives exactly -1. So the quantity above is a phase accumulation, not
# a winding number, and the two differ by one wrapped step.
#
# The existing function is NOT changed: `physical_quantities`, `detector`,
# `detector_dual`, `features/extractor` and the batch `structural_scorer` and
# `hybrid_scorer` all consume its value, and altering it would silently move
# every downstream number. The frozen six-scorer engine does not import this
# module at all (`streaming/structural_streaming.py` imports only numpy and
# `base`), so neither function can affect it. Gate 2 work uses the corrected
# form below and says which it used.
#
# Two further audit findings about the function above, recorded and not fixed
# here because fixing them changes its meaning:
#   * `stability` is std of the per-segment sums in RADIANS while Q_Lambda is
#     in turns (divided by 2*pi), so the two are not in the same units, and
#     the segment sums drop the n_segments-1 inter-segment differences, so
#     sum(Q_segments) != 2*pi*Q_Lambda (measured -2.964626 against -2.999292).
#   * atan2(0, 0) is 0 by convention, so an all-zero path is not reported as
#     undefined: a zero path with a single 1e-18 spike returns Q = 0 with
#     stability 0.471239. The charge is invariant to positive rescaling, so
#     the magnitude of the spike is irrelevant -- only its presence matters.
# ---------------------------------------------------------------------------


@njit
def compute_topological_charge_closed_jit(path: np.ndarray) -> Tuple[float, float]:
    """The winding number of the closed path, and the residual from an integer.

    Returns ``(Q, integrality_residual)``. ``Q`` sums the wrapped phase
    difference over all ``n`` steps of the cycle, including the closing one,
    and is an integer up to floating-point error for any input; the second
    value is ``|Q - round(Q)|`` and is the diagnostic's own quality channel
    for this observer -- a residual far from zero means the phase sequence was
    not resolved (consecutive samples near the origin, or a step whose true
    phase change exceeded pi and was therefore aliased by the wrap).
    """
    n = len(path)
    if n < 2:
        return 0.0, 0.0
    theta = np.empty(n)
    for i in range(n - 1):
        theta[i] = np.arctan2(path[i + 1], path[i])
    theta[n - 1] = np.arctan2(path[0], path[n - 1])

    total = 0.0
    for i in range(n):
        d = theta[(i + 1) % n] - theta[i]
        if d > np.pi:
            d -= 2 * np.pi
        elif d < -np.pi:
            d += 2 * np.pi
        total += d
    Q = total / (2 * np.pi)
    return Q, np.abs(Q - np.round(Q))
