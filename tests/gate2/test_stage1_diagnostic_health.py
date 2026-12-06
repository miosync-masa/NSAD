"""Diagnostic Health (channel C): the diagnostic silently returning another
segment's answer.

`Lambda3ZeroShotDetector.analyze` keys its analysis cache on
``f"{events.shape}_{n_paths}"`` (detector.py, the cache-check block). The key
carries no function of the *contents*, so two different segments with the same
frame count and sensor count collide: the second call returns the first
segment's `Lambda3Result` object. Nothing raises and nothing warns, which is
what makes it a Diagnostic Health failure rather than an ordinary bug -- the
output is well formed and wrong, so no downstream check can see it.

Reported from a reading of the shipped code at 11aecd5. These tests reproduce
the collision on synthetic input. They say nothing about whether any published
result was affected: the frozen six-scorer engine does not construct this class
(see `test_the_frozen_engine_does_not_import_the_lambda3_diagnostic_stack`),
and reproduction on real data has not been attempted. Rack 30 Phase 2 used the
frozen engine and is a separate matter.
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


def test_the_analysis_cache_key_is_a_function_of_shape_alone():
    """Characterises the key as shipped, so a change to it is caught here."""
    a, _ = _ab()
    det = Lambda3ZeroShotDetector(L3Config())
    det.analyze(a, n_paths=N_PATHS)
    det.analyze(a, n_paths=N_PATHS + 1)
    det.analyze(a[:-1], n_paths=N_PATHS)
    keys = sorted(det._analysis_cache)
    assert keys == ['(59, 3)_2', '(60, 3)_2', '(60, 3)_3']
    # frame count, sensor count and n_paths separate; nothing else can
    assert all(str(N_FRAMES) in k or str(N_FRAMES - 1) in k for k in keys)


@pytest.mark.parametrize('order', ['A_then_B', 'B_then_A'])
def test_a_second_segment_of_the_same_shape_returns_the_first_segments_object(order):
    """The collision, in both orders. No exception and no warning is raised."""
    a, b = _ab()
    first, second = (a, b) if order == 'A_then_B' else (b, a)

    det = Lambda3ZeroShotDetector(L3Config())
    r1 = det.analyze(first, n_paths=N_PATHS)
    r2 = det.analyze(second, n_paths=N_PATHS)      # completes: nothing is raised

    assert r2 is r1                                  # the same object, not an equal one
    assert len(det._analysis_cache) == 1             # one entry for two distinct segments
    expected = _standalone(second)
    delta = np.abs(_paths(r2) - _paths(expected)).max()
    assert delta > 1e-3, 'the two segments must differ for this test to mean anything'


@pytest.mark.parametrize('order', ['A_then_B', 'B_then_A'])
@pytest.mark.xfail(strict=True, reason='Stage 2: the cache key must include the contents')
def test_both_orders_must_reanalyse_each_segment(order):
    """The requirement, not yet met.

    Processing two segments of equal shape through one instance, in either
    order, must give each segment the analysis it would have received alone.
    Marked strict so that fixing the key in Stage 2 turns this into a
    regression test: once it passes, the marker has to come off.
    """
    a, b = _ab()
    first, second = (a, b) if order == 'A_then_B' else (b, a)
    solo_first, solo_second = _standalone(first), _standalone(second)

    det = Lambda3ZeroShotDetector(L3Config())
    r1 = det.analyze(first, n_paths=N_PATHS)
    r2 = det.analyze(second, n_paths=N_PATHS)

    assert np.allclose(_paths(r1), _paths(solo_first), atol=1e-8)
    assert np.allclose(_paths(r2), _paths(solo_second), atol=1e-8)


def test_a_cache_hit_still_mutates_the_module_global_window_sizes():
    """`update_global_constants` runs before the cache check, so a hit is not a no-op.

    Two consequences, recorded separately: the returned object is the earlier
    segment's, while the module globals describe the later segment's window
    sizes, so even the stale result is paired with constants it was not
    computed under; and a cached call is not free of side effects, so it cannot
    be treated as a pure lookup by a scheduler.
    """
    import lambda3_detector.config as cfg

    a, _ = _ab()
    other = np.linspace(-1.0, 1.0, N_FRAMES * N_SENSORS).reshape(N_FRAMES, N_SENSORS)

    det = Lambda3ZeroShotDetector(L3Config())
    det.analyze(a, n_paths=N_PATHS)
    before = (int(cfg.LOCAL_WINDOW_SIZE), int(cfg.WINDOW_SIZE), list(map(int, cfg.MULTI_SCALE_WINDOWS)))

    cached = det.analyze(other, n_paths=N_PATHS)      # a cache hit by shape
    after = (int(cfg.LOCAL_WINDOW_SIZE), int(cfg.WINDOW_SIZE), list(map(int, cfg.MULTI_SCALE_WINDOWS)))

    assert len(det._analysis_cache) == 1
    assert cached is det._analysis_cache[f'({N_FRAMES}, {N_SENSORS})_{N_PATHS}']
    assert before != after, 'the globals must move, or this finding no longer holds'


def test_the_analysis_cache_is_unbounded_and_never_invalidated():
    """No eviction policy and no public way to clear it.

    A long-lived instance in an event-driven gate accumulates one entry per
    distinct shape for the life of the process, and never recomputes any of
    them. Stage 7 cannot reuse one instance across segments until the key is
    fixed and a bound exists.
    """
    det = Lambda3ZeroShotDetector(L3Config())
    assert det._analysis_cache == {}
    assert not any(
        n for n in dir(det)
        if 'cache' in n.lower() and n != '_analysis_cache' and callable(getattr(det, n, None))
    ), 'no clear/evict method is exposed'
    rng = np.random.default_rng(1)
    for n in (40, 41, 42):
        det.analyze(rng.standard_normal((n, N_SENSORS)), n_paths=N_PATHS)
    assert len(det._analysis_cache) == 3              # grows without limit
