"""
JIT最適化コア関数（ジャンプ検出・同期計算）

Δ系（差分・ジャンプ・局所統計）と Λ³ 同期プロファイルの数値カーネル。
"""

from typing import Tuple

import numpy as np
from numba import njit, prange


@njit
def calculate_diff_and_threshold(data: np.ndarray, percentile: float) -> Tuple[np.ndarray, float]:
    """JIT-compiled difference calculation and threshold computation."""
    diff = np.empty(len(data))
    diff[0] = 0
    for i in range(1, len(data)):
        diff[i] = data[i] - data[i-1]

    abs_diff = np.abs(diff)
    threshold = np.percentile(abs_diff, percentile)
    return diff, threshold


@njit
def detect_jumps(diff: np.ndarray, threshold: float) -> Tuple[np.ndarray, np.ndarray]:
    """JIT-compiled jump detection based on threshold."""
    n = len(diff)
    pos_jumps = np.zeros(n, dtype=np.int32)
    neg_jumps = np.zeros(n, dtype=np.int32)

    for i in range(n):
        if diff[i] > threshold:
            pos_jumps[i] = 1
        elif diff[i] < -threshold:
            neg_jumps[i] = 1

    return pos_jumps, neg_jumps


@njit
def compute_jump_consistency_term(Lambda_matrix, jump_mask, jump_weights):
    n_paths, n_events = Lambda_matrix.shape
    consistency = 0.0

    for p in range(n_paths):
        for i in range(1, n_events):
            delta = np.abs(Lambda_matrix[p, i] - Lambda_matrix[p, i-1])

            if jump_mask[i] == 1:  # boolではなく整数比較
                consistency -= jump_weights[i] * delta
            else:
                consistency += 0.1 * delta

    return consistency


@njit
def calculate_local_std(data: np.ndarray, window: int) -> np.ndarray:
    """JIT-compiled local standard deviation calculation."""
    n = len(data)
    local_std = np.empty(n)

    for i in range(n):
        start = max(0, i - window)
        end = min(n, i + window + 1)

        subset = data[start:end]
        mean = np.mean(subset)
        variance = np.sum((subset - mean) ** 2) / len(subset)
        local_std[i] = np.sqrt(variance)

    return local_std


@njit
def calculate_rho_t(data: np.ndarray, window: int) -> np.ndarray:
    """JIT-compiled tension scalar (ρT) calculation."""
    n = len(data)
    rho_t = np.empty(n)

    for i in range(n):
        start = max(0, i - window)
        end = i + 1

        subset = data[start:end]
        if len(subset) > 1:
            mean = np.mean(subset)
            variance = np.sum((subset - mean) ** 2) / len(subset)
            rho_t[i] = np.sqrt(variance)
        else:
            rho_t[i] = 0.0

    return rho_t


@njit
def sync_rate_at_lag(series_a: np.ndarray, series_b: np.ndarray, lag: int) -> float:
    """JIT-compiled synchronization rate calculation for a specific lag."""
    if lag < 0:
        if -lag < len(series_a):
            return np.mean(series_a[-lag:] * series_b[:lag])
        else:
            return 0.0
    elif lag > 0:
        if lag < len(series_b):
            return np.mean(series_a[:-lag] * series_b[lag:])
        else:
            return 0.0
    else:
        return np.mean(series_a * series_b)


@njit(parallel=True)
def calculate_sync_profile_jit(series_a: np.ndarray, series_b: np.ndarray,
                               lag_window: int) -> Tuple[np.ndarray, np.ndarray, float, int]:
    """JIT-compiled synchronization profile calculation with parallelization."""
    n_lags = 2 * lag_window + 1
    lags = np.arange(-lag_window, lag_window + 1)
    sync_values = np.empty(n_lags)

    for i in prange(n_lags):
        lag = lags[i]
        sync_values[i] = sync_rate_at_lag(series_a, series_b, lag)

    max_sync = 0.0
    optimal_lag = 0
    for i in range(n_lags):
        if sync_values[i] > max_sync:
            max_sync = sync_values[i]
            optimal_lag = lags[i]

    return lags, sync_values, max_sync, optimal_lag


# ---------------------------------------------------------------------------
# Stage 2 recovery of the lagged synchronisation observer.
#
# `calculate_sync_profile_jit` above is UNCHANGED: `analysis/multiscale_jumps.py`
# consumes its `(max_sync, optimal_lag)` and altering it would move every
# downstream number. Three defects were recorded in the Stage 1 audit (§4.2,
# §9.5) and are repaired here in siblings:
#
#   1. `max_sync` is initialised to 0.0 and only ever raised, so an all-negative
#      profile returns 0.0 at lag 0 -- a value occurring nowhere in the profile.
#   2. One `(value, lag)` pair is returned where there are five distinct
#      observables; the signed maximum and the largest absolute value can sit at
#      different lags (measured +17 against +6 on one profile).
#   3. The statistic averages `n - |lag|` products, so its sampling variance
#      grows with |lag| and the argmax is drawn to the ends of the window
#      (per-lag density at the ends 1.69x the middle under independence).
#
# The unnormalised cross-moment is kept as its own observable rather than
# replaced: it is degree one in amplitude, which is information about amplitude,
# not an error. The normalised correlation is a SECOND observable, not a
# rescaling of the first. Both are returned, and the studentised profile is
# returned as a third, because only it has a lag-independent null distribution.
#
# Applicability, enforced rather than assumed:
#   * a lag whose overlap is shorter than `min_overlap` is reported as NaN in
#     every channel, instead of 0.0;
#   * a normalised value needs non-zero variance in both overlapping segments,
#     and is NaN otherwise;
#   * every channel is an observation of synchrony, association or propagation
#     candidacy. None of them is evidence of a causal direction, whatever the
#     sign of the lag.
# ---------------------------------------------------------------------------


@njit
def _overlap_slices(n_a: int, n_b: int, lag: int) -> Tuple[int, int, int, int]:
    """Index ranges of the two series that overlap at `lag`, as (a0, a1, b0, b1)."""
    if lag < 0:
        k = -lag
        return k, n_a, 0, n_b - k
    elif lag > 0:
        return 0, n_a - lag, lag, n_b
    return 0, n_a, 0, n_b


@njit
def sync_profile_channels_jit(series_a: np.ndarray,
                              series_b: np.ndarray,
                              lag_window: int,
                              min_overlap: int = 8):
    """Three lag profiles and the overlap count, with no reduction applied.

    Returns ``(lags, cross_moment, correlation, studentised, overlap)``.

    * ``cross_moment`` -- ``mean(a*b)`` over the overlap. The quantity the
      shipped function computes. Degree one in the amplitude of either series.
    * ``correlation`` -- the Pearson correlation over the same overlap. Scale
      invariant. NaN where either overlapping segment has zero variance.
    * ``studentised`` -- the centred cross-moment divided by its own standard
      error ``sd(a)*sd(b)/sqrt(n_overlap)``. This is the channel whose null
      distribution does not depend on the lag, so it is the one an argmax may
      be taken over.
    * ``overlap`` -- the number of products averaged at each lag.

    Every channel is NaN at a lag whose overlap is below ``min_overlap``.
    """
    n_lags = 2 * lag_window + 1
    lags = np.arange(-lag_window, lag_window + 1)
    n_a = len(series_a)
    n_b = len(series_b)

    cross = np.full(n_lags, np.nan)
    corr = np.full(n_lags, np.nan)
    stud = np.full(n_lags, np.nan)
    overlap = np.zeros(n_lags, dtype=np.int64)

    for i in range(n_lags):
        a0, a1, b0, b1 = _overlap_slices(n_a, n_b, lags[i])
        m = a1 - a0
        if m != b1 - b0:
            m = min(m, b1 - b0)
        overlap[i] = m if m > 0 else 0
        if m < min_overlap:
            continue

        sa = 0.0
        sb = 0.0
        saa = 0.0
        sbb = 0.0
        sab = 0.0
        for t in range(m):
            x = series_a[a0 + t]
            y = series_b[b0 + t]
            sa += x
            sb += y
            saa += x * x
            sbb += y * y
            sab += x * y

        cross[i] = sab / m
        ma = sa / m
        mb = sb / m
        va = saa / m - ma * ma
        vb = sbb / m - mb * mb
        if va <= 0.0 or vb <= 0.0:
            continue
        cov = sab / m - ma * mb
        corr[i] = cov / np.sqrt(va * vb)
        stud[i] = cov / (np.sqrt(va * vb) / np.sqrt(m))

    return lags, cross, corr, stud, overlap


@njit
def sync_profile_reduce_jit(lags: np.ndarray, values: np.ndarray, overlap: np.ndarray):
    """Reduce one lag profile to the five quantities, keeping them separate.

    Returns ``(signed_max, signed_max_lag, abs_max, abs_max_lag, sign, n_at_abs_max)``.

    No initialiser is returned as if observed: the first finite value seeds both
    maxima, and if the profile is entirely NaN every field is NaN or zero. The
    signed maximum and the largest absolute value are reported with their own
    lags, because they need not coincide.
    """
    n = len(values)
    signed_max = np.nan
    abs_max = np.nan
    i_signed = -1
    i_abs = -1

    for i in range(n):
        v = values[i]
        if np.isnan(v):
            continue
        if i_signed < 0 or v > signed_max:
            signed_max = v
            i_signed = i
        if i_abs < 0 or np.abs(v) > abs_max:
            abs_max = np.abs(v)
            i_abs = i

    if i_abs < 0:
        return np.nan, 0, np.nan, 0, 0.0, 0

    sign = 1.0 if values[i_abs] > 0.0 else (-1.0 if values[i_abs] < 0.0 else 0.0)
    return (signed_max, int(lags[i_signed]), abs_max, int(lags[i_abs]),
            sign, int(overlap[i_abs]))
