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
    """The winding number of the closed path, and its arithmetic residual.

    Returns ``(Q, integrality_residual)``.

    ``Q`` sums the wrapped phase difference over all ``n`` steps of the cycle,
    including the closing one. The raw differences over a closed cycle sum to
    zero by telescoping, and wrapping only adds integer multiples of 2*pi, so
    ``Q`` is an integer for *every* input, whatever the phase resolution.

    ``integrality_residual`` is therefore ``|Q - round(Q)|`` measured against
    that arithmetic fact: it is a consistency check on the summation (float64
    cancellation only, measured at 0.0 to 8.9e-16 over noise, 3-sample paths,
    paths scaled to 1e-12, and deliberately aliased sinusoids alike). It is
    NOT a quality channel. It does not detect phase aliasing and it does not
    detect near-origin instability. An earlier version of this docstring said
    it did; that was wrong.

    What this function cannot tell you: ``Q`` is the winding number of the
    *sampled* delay-embedded sequence. Certifying the winding number of the
    underlying continuous trajectory needs a separate sampling condition --
    |Q| can never exceed n/2, so frequencies above the fold alias silently
    (at n=64, f=33 returns -31 and f=40 returns -24, both with residual ~0).

    That question cannot be answered from the path at all. At n=8 with the
    delay fixed at one sample, cos(2*pi*t) and cos(18*pi*t) give the same
    samples to 3.2e-15 (9 = 1 mod 8), so both return Q = -1 with residual ~0 while the
    continuous trajectories wind -1 and -9 times. Use
    ``winding_sampling_condition`` -- which takes the band limit and the
    sampling interval from outside the data -- to decide whether the rotation
    was observable at all, and ``compute_winding_quality_jit`` for the
    geometric preconditions. Both are necessary, neither is sufficient, and
    the integrality residual is neither.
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


@njit
def compute_winding_quality_jit(path: np.ndarray) -> Tuple[float, float, float]:
    """Geometric preconditions for the winding number of a delay-embedded path.

    The winding number counts turns about the origin of the delay-embedded
    points ``P_i = (path[i], path[i+1 mod n])``. It is well posed only if the
    closed polygon through those points stays away from the origin and takes
    steps whose phase change is below pi. This returns three scale-free
    quantities, all divided by the mean point radius so they are invariant to
    positive rescaling of the path:

    ``(rel_point_distance, rel_segment_distance, max_abs_dphi_over_pi)``

    * ``rel_point_distance`` -- nearest embedded point to the origin.
    * ``rel_segment_distance`` -- nearest point of any *segment* to the origin.
      This is the one that goes small first: on a unit circle displaced by an
      offset crossing 1.0, where the winding collapses from 1 to 0, it falls to
      0.0091 while the point distance is still 0.0109. Small means the winding
      number is one sample away from changing.
    * ``max_abs_dphi_over_pi`` -- the largest principal phase step. It reaches
      1 only immediately at the fold (0.9938 at f=30/64, 0.9985 at f=31),
      so it flags proximity to the fold, NOT aliasing in general: a path that
      has already folded far past it reads low again (0.8824 at f=40, 0.4980
      at f=63, which aliases to Q=-1). Treat a high value as a refusal to
      certify and a low value as no information.

    None of the three is a sufficient condition. They are reported as a
    separate channel, never folded into ``Q``.
    """
    n = len(path)
    if n < 2:
        return 0.0, 0.0, 0.0

    # mean radius of the embedded points, used as the amplitude scale
    amp = 0.0
    for i in range(n):
        x = path[i]
        y = path[(i + 1) % n]
        amp += np.sqrt(x * x + y * y)
    amp /= n
    if amp <= 0.0:
        return 0.0, 0.0, 0.0

    min_point = np.inf
    min_seg = np.inf
    max_dphi = 0.0
    for i in range(n):
        ax = path[i]
        ay = path[(i + 1) % n]
        bx = path[(i + 1) % n]
        by = path[(i + 2) % n]

        r = np.sqrt(ax * ax + ay * ay)
        if r < min_point:
            min_point = r

        dx = bx - ax
        dy = by - ay
        l2 = dx * dx + dy * dy
        if l2 == 0.0:
            t = 0.0
        else:
            t = -(ax * dx + ay * dy) / l2
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
        cx = ax + t * dx
        cy = ay + t * dy
        d = np.sqrt(cx * cx + cy * cy)
        if d < min_seg:
            min_seg = d

        dphi = np.arctan2(by, bx) - np.arctan2(ay, ax)
        if dphi > np.pi:
            dphi -= 2 * np.pi
        elif dphi < -np.pi:
            dphi += 2 * np.pi
        if np.abs(dphi) > max_dphi:
            max_dphi = np.abs(dphi)

    return min_point / amp, min_seg / amp, max_dphi / np.pi


@njit
def compute_charge_segments_closed_jit(path: np.ndarray, n_segments: int = 10
                                       ) -> Tuple[float, np.ndarray, float]:
    """Segment charges that tile the cycle, in turns, with a length-free spread.

    Returns ``(Q, segment_charges, stability_rate)``.

    Three corrections to `compute_topological_charge_jit`'s ``stability``, all
    recorded in the Stage 1 audit (§2.3) and none applied to the shipped
    function, which `physical_quantities`, `detector`, `detector_dual`,
    `features/extractor` and the batch scorers all consume:

    1. **Units.** The shipped ``stability`` is the std of per-segment sums in
       *radians*, while ``Q_Lambda`` is in *turns*. Here every returned quantity
       is in turns, so ``segment_charges`` and ``Q`` can be compared and added.
    2. **The segments did not tile the cycle.** Each shipped segment summed the
       differences strictly inside it, dropping the ``n_segments - 1``
       inter-segment steps and the closing one, so ``sum(Q_segments)`` was not
       ``2*pi*Q_Lambda`` (measured -2.964626 against -2.999292). The ``n``
       wrapped differences of the closed cycle are partitioned contiguously
       here, so ``sum(segment_charges) == Q`` exactly, which is fixed as a test.
    3. **Segment length leaked into the spread.** ``n // n_segments`` leaves
       segments of unequal length, and a longer segment accumulates
       proportionally more phase, so the shipped std mixed length with
       instability. ``stability_rate`` is the std of charge **per step** (turns
       per step), which removes that proportional growth.

    What correction 3 does **not** do, stated because it is easy to assume:

    * It does not make the value comparable across ``n_segments``. The std of a
      per-segment mean still shrinks as segments lengthen, roughly as
      1/sqrt(length): on one 100-point path the rate reads 0.0561 at
      ``n_segments=10``, 0.0336 at 7 and 0.0177 at 3. **``n_segments`` is part of
      the observable and must be reported with it.**
    * There is no "uniform rotation" baseline at which it vanishes. The delay
      embedding of a sinusoid is an ellipse, not a circle, and its per-step
      phase advance is strongly non-uniform -- on a 600-point cosine the steps
      run from -1.570796 to -0.000055 rad. A nonzero rate on such a path is the
      embedding's geometry, not an instability of the series.

    ``stability_rate`` is 0.0 when fewer than two segments carry any step. Read
    it with `compute_winding_quality_jit`: a large spread on an orbit that
    passes close to the origin is a statement about the embedding, not about the
    series.
    """
    n = len(path)
    if n < 2 or n_segments < 1:
        return 0.0, np.zeros(max(n_segments, 0)), 0.0

    theta = np.empty(n)
    for i in range(n - 1):
        theta[i] = np.arctan2(path[i + 1], path[i])
    theta[n - 1] = np.arctan2(path[0], path[n - 1])

    d = np.empty(n)
    for i in range(n):
        x = theta[(i + 1) % n] - theta[i]
        if x > np.pi:
            x -= 2 * np.pi
        elif x < -np.pi:
            x += 2 * np.pi
        d[i] = x

    seg = np.zeros(n_segments)
    seg_len = np.zeros(n_segments)
    for s in range(n_segments):
        start = s * n // n_segments
        end = (s + 1) * n // n_segments
        acc = 0.0
        for i in range(start, end):
            acc += d[i]
        seg[s] = acc / (2.0 * np.pi)
        seg_len[s] = end - start

    Q = 0.0
    for s in range(n_segments):
        Q += seg[s]

    # spread of charge per step, so unequal segment lengths do not leak in
    n_used = 0
    mean_rate = 0.0
    for s in range(n_segments):
        if seg_len[s] > 0:
            mean_rate += seg[s] / seg_len[s]
            n_used += 1
    if n_used < 2:
        return Q, seg, 0.0
    mean_rate /= n_used

    var = 0.0
    for s in range(n_segments):
        if seg_len[s] > 0:
            r = seg[s] / seg_len[s] - mean_rate
            var += r * r
    return Q, seg, np.sqrt(var / n_used)


# ---------------------------------------------------------------------------
# The sampling condition for the winding number.
#
# Not a JIT kernel and deliberately not a function of the path: the question
# "did the sampling see the rotation?" cannot be answered from the samples.
# Measured counterexample (n = 8, delay fixed at one sample = 1/8 of the unit
# period): cos(2*pi*t) and cos(18*pi*t) produce *bit-identical* sample vectors,
# because 9 = 1 (mod 8). Both return Q = -1 with residual 1.1e-16 and 0.0,
# while the continuous trajectories wind -1 and -9 times. No geometric quality
# measured on the path can separate them -- compute_winding_quality_jit returns
# the same 0.733 / 0.518 / 0.500 for both -- because there is only one path.
#
# The path-side guard is partial, not a substitute. At n = 64 the measured
# max|dphi|/pi rises to 0.998 at f = 31, 1.000 at f = 32 and 0.892 at f = 40,
# so it does fire near the fold -- but it reads exactly 0.500000 at f = 63 and
# f = 65, the same value as f = 1. It is silent at integer multiples of the
# fold. So it is worth reporting and must not be read as certification.
# ---------------------------------------------------------------------------


def winding_sampling_condition(f_max, dt, n_samples=None, margin=0.8):
    """Whether the sampling interval can certify a continuous winding number.

    This takes the band limit from *outside* the data, because the data cannot
    supply it. ``f_max`` is the highest frequency present in the signal (in the
    reciprocal unit of ``dt``) and ``dt`` is the sampling interval, which for a
    delay embedding is the embedding delay.

    Returns a dict with:

    * ``certified`` -- True only when ``phase_advance_over_pi < margin``, i.e.
      the fastest component advances by less than ``margin * pi`` per step.
    * ``samples_per_period`` -- ``1 / (f_max * dt)``.
    * ``phase_advance_over_pi`` -- ``2 * f_max * dt``; this is 1.0 exactly at
      the Nyquist fold, where the winding number is lost.
    * ``reason`` -- a short string naming which condition decided it.

    The condition is **necessary, not sufficient**. It says the fastest
    declared component is resolved; it says nothing about a component above
    ``f_max`` that was not declared, and nothing about the geometric
    preconditions (distance from the origin) that
    ``compute_winding_quality_jit`` measures. A winding number should be
    reported as observed only when this condition holds *and* those
    preconditions hold, and neither replaces the other.

    ``margin`` defaults to 0.8 rather than 1.0 because the fold itself is not a
    safe operating point: at n = 64 the measured charge is already wrong at
    f = 31 (returns -31, which happens to be right) and collapses to 0 at
    f = 32. A value at or above 1.0 is refused.
    """
    if margin <= 0.0 or margin >= 1.0:
        raise ValueError("margin must lie in (0, 1); 1.0 is the fold itself")
    if not (np.isfinite(f_max) and np.isfinite(dt)):
        return {"certified": False, "samples_per_period": float("nan"),
                "phase_advance_over_pi": float("nan"),
                "reason": "f_max or dt is not finite"}
    if f_max <= 0.0 or dt <= 0.0:
        return {"certified": False, "samples_per_period": float("inf"),
                "phase_advance_over_pi": 0.0,
                "reason": "f_max and dt must both be positive"}

    advance = 2.0 * f_max * dt
    spp = 1.0 / (f_max * dt)
    if advance >= 1.0:
        reason = "at or above the Nyquist fold: the winding number is aliased"
    elif advance >= margin:
        reason = "inside the margin of the fold: not certified"
    elif n_samples is not None and n_samples < 4:
        reason = "too few samples to close a cycle"
    else:
        reason = "resolved: the fastest declared component advances by < margin*pi per step"
    certified = advance < margin and (n_samples is None or n_samples >= 4)
    return {"certified": bool(certified), "samples_per_period": float(spp),
            "phase_advance_over_pi": float(advance), "reason": reason}
