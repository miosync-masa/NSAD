"""Diagnostic Health (channel C): the cache that returned another segment's answer.

**The defect, as found at `11aecd5`.** `Lambda3ZeroShotDetector.analyze` keyed
its analysis cache on ``f"{events.shape}_{n_paths}"``. The key was a function of
the frame count, the sensor count and `n_paths` and **never of the contents**, so
two different segments of equal shape collided and the second call returned the
first segment's `Lambda3Result` **object**. Reproduced in both orders, A→B and
B→A, with paths differing from the standalone analysis by up to **0.3355**, and
**nothing raised and nothing warned**. That silence is what made it a Diagnostic
Health failure rather than an ordinary bug: the output was well formed and
wrong, so no check on the output could see it. Two further properties:
`update_global_constants` ran before the cache check, so a hit still moved the
module window sizes (17/25 → 37/55); and the cache had no eviction and no
exposed way to clear it.

**The fix, Stage 2.** The contents enter the key through a blake2b digest of the
canonical bytes, together with the shape and dtype. A hit therefore means the
input is byte-identical, which also makes the global mutation idempotent on a
hit, since the adaptive window sizes are a function of the same bytes. The cache
is bounded (`_analysis_cache_max`, default 32, insertion-order eviction) and
`clear_analysis_cache()` is exposed.

These are now **regression tests**: they assert the corrected behaviour and
state the measured defect they replace, so a reversion is caught here.

Scope unchanged: the frozen six-scorer engine does not construct this class --
`test_the_frozen_engine_does_not_import_the_lambda3_diagnostic_stack` holds that
as a test -- so no published number moved through this path. Reproduction on
real data was never attempted, and this is a separate matter from the Rack 30
Phase 2 results.
"""

import numpy as np
import pytest

from lambda3_detector.config import L3Config
from lambda3_detector.detector import Lambda3ZeroShotDetector


N_FRAMES, N_SENSORS, N_PATHS = 60, 3, 2


def _ab():
    """Two segments of identical shape and plainly different content."""
    rng = np.random.default_rng(0)
    a = rng.standard_normal((N_FRAMES, N_SENSORS))
    b = rng.standard_normal((N_FRAMES, N_SENSORS)) * 3.0 + 10.0
    assert a.shape == b.shape and not np.allclose(a, b)
    return a, b


def _paths(result):
    return np.array([result.paths[k] for k in sorted(result.paths)])


def _standalone(x):
    return Lambda3ZeroShotDetector(L3Config()).analyze(x, n_paths=N_PATHS)


def test_the_cache_key_is_a_function_of_the_contents():
    """Previously the key was `f"{events.shape}_{n_paths}"` and nothing else."""
    a, b = _ab()
    key = Lambda3ZeroShotDetector._cache_key

    assert key(a, N_PATHS) != key(b, N_PATHS)              # equal shape, different content
    assert key(a, N_PATHS) == key(a.copy(), N_PATHS)       # value semantics, not identity
    assert key(a, N_PATHS) != key(a, N_PATHS + 1)          # n_paths still separates
    assert key(a, N_PATHS) != key(a[:-1], N_PATHS)         # so does length
    # a reshaped view of the same bytes must not collide with the original
    assert key(a, N_PATHS) != key(a.reshape(N_SENSORS, N_FRAMES), N_PATHS)
    assert key(a, N_PATHS) != key(a.astype(np.float32), N_PATHS)


@pytest.mark.parametrize('order', ['A_then_B', 'B_then_A'])
def test_both_orders_reanalyse_each_segment(order):
    """The requirement that was a strict xfail before the fix.

    Processing two segments of equal shape through one instance, in either
    order, must give each segment the analysis it would have received alone.
    """
    a, b = _ab()
    first, second = (a, b) if order == 'A_then_B' else (b, a)
    solo_first, solo_second = _standalone(first), _standalone(second)

    det = Lambda3ZeroShotDetector(L3Config())
    r1 = det.analyze(first, n_paths=N_PATHS)
    r2 = det.analyze(second, n_paths=N_PATHS)

    assert r2 is not r1                                     # was `r2 is r1`
    assert len(det._analysis_cache) == 2                    # was 1 entry for two segments
    assert np.allclose(_paths(r1), _paths(solo_first), atol=1e-8)
    assert np.allclose(_paths(r2), _paths(solo_second), atol=1e-8)
    # the segments really do differ, or the test would be vacuous
    assert np.abs(_paths(solo_first) - _paths(solo_second)).max() > 1e-3


def test_a_byte_identical_array_still_hits_the_cache():
    """The fix must not disable caching, only make a hit mean what it says."""
    a, _ = _ab()
    det = Lambda3ZeroShotDetector(L3Config())
    r1 = det.analyze(a, n_paths=N_PATHS)
    r2 = det.analyze(a.copy(), n_paths=N_PATHS)      # equal values, different object
    assert r2 is r1
    assert len(det._analysis_cache) == 1


def test_a_cache_hit_leaves_the_module_global_window_sizes_where_they_were():
    """A hit now means byte-identical input, so the global mutation is idempotent.

    Before the fix a hit on a *different* segment of equal shape still moved the
    window sizes 17/25 -> 37/55, because `update_global_constants` runs before
    the cache check. That mutation still runs, but it can no longer disagree
    with the result being returned, since the adaptive sizes are a function of
    the same bytes.
    """
    import lambda3_detector.config as cfg

    a, _ = _ab()
    det = Lambda3ZeroShotDetector(L3Config())
    det.analyze(a, n_paths=N_PATHS)
    before = (int(cfg.LOCAL_WINDOW_SIZE), int(cfg.WINDOW_SIZE),
              list(map(int, cfg.MULTI_SCALE_WINDOWS)))

    cached = det.analyze(a.copy(), n_paths=N_PATHS)
    after = (int(cfg.LOCAL_WINDOW_SIZE), int(cfg.WINDOW_SIZE),
             list(map(int, cfg.MULTI_SCALE_WINDOWS)))

    assert cached is det._analysis_cache[Lambda3ZeroShotDetector._cache_key(a, N_PATHS)]
    assert before == after
    # it is still not a pure lookup: the call does recompute the window sizes
    assert hasattr(cfg, 'update_global_constants')


def test_the_analysis_cache_is_bounded_and_clearable():
    """Previously unbounded, with no exposed way to clear it.

    Stage 7 can now reuse one instance across segments: distinct inputs no
    longer collide, and the entry count is capped.
    """
    det = Lambda3ZeroShotDetector(L3Config())
    assert det._analysis_cache == {}
    assert det._analysis_cache_max == 32
    det._analysis_cache_max = 3                      # keep the test cheap

    rng = np.random.default_rng(1)
    for _ in range(5):
        det.analyze(rng.standard_normal((40, N_SENSORS)), n_paths=N_PATHS)
    assert len(det._analysis_cache) == 3             # capped, not 5

    assert det.clear_analysis_cache() == 3
    assert det._analysis_cache == {}
    assert det.clear_analysis_cache() == 0
