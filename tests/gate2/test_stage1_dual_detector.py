"""`Lambda3DualDetector`: the late `max(z, z)` fusion and its side effects.

The two tracks are z-standardised separately and then combined with an
elementwise maximum. These tests characterise what that composition keeps and
what it discards, and record two side effects of calling the scorers at all.

Per §2 of the re-integration instruction the acute and chronic channels are to
stay independent information; the `max` composition is kept as a comparison arm
and the physical reading of acute versus chronic is not fixed here.
"""

import inspect

import numpy as np
import pytest

from lambda3_detector import detector_dual as DD
from lambda3_detector.detector_dual import _z


def test_the_fused_score_is_not_itself_a_z_score():
    """max of two independent standard tracks has mean 1/sqrt(pi), not 0.

    So a threshold calibrated on a single z-score passes about twice as much
    of a pure-noise fusion as intended.
    """
    rng = np.random.default_rng(0)
    a, c = rng.standard_normal(200_000), rng.standard_normal(200_000)
    fused = np.maximum(_z(a), _z(c))

    assert fused.mean() == pytest.approx(1 / np.sqrt(np.pi), abs=5e-3)
    assert fused.std() == pytest.approx(np.sqrt(1 - 1 / np.pi), abs=5e-3)

    single = _z(a)
    for thr, lo in ((1.0, 1.6), (2.0, 1.7)):
        ratio = np.mean(fused > thr) / np.mean(single > thr)
        assert ratio > lo                       # measured 1.85x and 1.97x


def test_a_uniformly_worse_track_does_not_change_the_fused_score():
    """Per-track standardisation removes the magnitude before the max sees it.

    This is §5.1's finding propagating through the fusion: which track is worse
    in absolute terms is not recoverable from the fused output.
    """
    rng = np.random.default_rng(0)
    a, c = rng.standard_normal(50_000), rng.standard_normal(50_000)
    assert np.abs(_z(a + 100.0) - _z(a)).max() < 1e-12
    assert np.allclose(np.maximum(_z(a), _z(c)),
                       np.maximum(_z(a + 100.0), _z(c)), atol=1e-12)


def test_the_flat_input_guard_changes_the_meaning_not_the_scale():
    """`_z` returns x - mean(x) when std < 1e-10, which is all zeros here.

    The max then clips the live track's whole negative half, so a dead channel
    is not neutral in the fusion: it acts as a floor at zero.
    """
    rng = np.random.default_rng(1)
    flat = np.full(1000, 7.0)
    z_flat = _z(flat)
    assert np.all(z_flat == 0.0)

    live = _z(rng.standard_normal(1000))
    fused = np.maximum(live, z_flat)
    assert live.min() < -2.0
    assert fused.min() == 0.0
    assert int((live < 0).sum()) > 400 and int((fused < 0).sum()) == 0


def test_the_scoring_methods_reset_the_global_numpy_seed():
    """`np.random.seed(0)` appears five times in the module, inside scoring.

    A scoring call therefore mutates the caller's process-wide legacy RNG
    state. Recorded as a side effect to remove in Stage 2, not a numerical
    error in the score itself.
    """
    src = inspect.getsource(DD)
    assert src.count('np.random.seed(0)') == 5
    for name in ('_acute_score', '_chronic_score'):
        assert 'np.random.seed(0)' in inspect.getsource(getattr(DD.Lambda3DualDetector, name))

    np.random.seed(12345)
    expected = np.random.random()
    np.random.seed(12345)
    np.random.seed(0)                            # what a scorer call does
    assert np.random.random() != expected
