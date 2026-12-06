"""Stage 2: segment charges that tile the cycle, in consistent units.

`compute_topological_charge_jit` is unchanged. `compute_charge_segments_closed_jit`
is the corrected sibling; these tests fix the identity it satisfies, the identity
the shipped version does not, and the two things the correction does *not* buy.
"""

import numpy as np
import pytest

from lambda3_detector.core.topology_jit import (
    compute_charge_segments_closed_jit as segments,
    compute_topological_charge_closed_jit as Q_closed,
    compute_topological_charge_jit as shipped,
)


@pytest.mark.parametrize('n', [53, 97, 100])
@pytest.mark.parametrize('n_segments', [3, 7, 10])
def test_the_segment_charges_tile_the_cycle(n, n_segments):
    """sum(segment_charges) == Q exactly, which is what 'tiling' means."""
    path = np.random.default_rng(n).standard_normal(n)
    Q, seg, _ = segments(path, n_segments)
    Q_direct, residual = Q_closed(path)

    assert len(seg) == n_segments
    assert seg.sum() == pytest.approx(Q, abs=1e-12)
    assert Q == pytest.approx(Q_direct, abs=1e-12)       # same quantity as the direct form
    assert residual < 1e-14                               # and still an integer


def test_the_shipped_segments_do_not_tile_the_cycle():
    """The defect: the inter-segment and closing steps were never added.

    The shipped function returns no segment array, so the identity is checked by
    reproducing its segment sums and comparing against its own Q.
    """
    path = np.random.default_rng(0).standard_normal(97)
    n_segments = 10
    Q_shipped, stability_shipped = shipped(path, n_segments)

    n = len(path)
    theta = np.empty(n)
    theta[:n - 1] = np.arctan2(path[1:], path[:-1])
    theta[n - 1] = np.arctan2(path[0], path[n - 1])

    def wrapped(a, b):
        x = theta[b] - theta[a]
        return (x + np.pi) % (2 * np.pi) - np.pi

    total = 0.0
    for sidx in range(n_segments):
        start, end = sidx * n // n_segments, (sidx + 1) * n // n_segments
        if end > start + 1:
            total += sum(wrapped(i, i + 1) for i in range(start, end - 1))

    assert total / (2 * np.pi) != pytest.approx(Q_shipped, abs=1e-6)
    # and the corrected form does satisfy it on the same path
    Q_fixed, seg, _ = segments(path, n_segments)
    assert seg.sum() == pytest.approx(Q_fixed, abs=1e-12)
    assert abs(Q_fixed - Q_shipped) > 0.1                 # measured -13.0 against -12.599061
    # the shipped stability is in radians; the corrected quantities are in turns
    assert stability_shipped > 1.0


def test_the_rate_is_charge_per_step_by_definition():
    path = np.random.default_rng(0).standard_normal(100)
    n_segments = 7
    _, seg, rate = segments(path, n_segments)
    lengths = np.array([(s + 1) * 100 // n_segments - s * 100 // n_segments
                        for s in range(n_segments)])
    assert rate == pytest.approx((seg / lengths).std(), rel=1e-12)


def test_the_rate_is_not_comparable_across_n_segments():
    """An applicability condition, not a defect: n_segments is part of the observable.

    The std of a per-segment mean still shrinks as segments lengthen, so the
    value must be reported with the n_segments it was computed at.
    """
    path = np.random.default_rng(0).standard_normal(100)
    rates = {ns: segments(path, ns)[2] for ns in (3, 7, 10)}
    assert rates[3] < rates[7] < rates[10]
    assert rates[10] / rates[3] > 2.0                     # measured 0.0561 against 0.0177


def test_a_delay_embedded_sinusoid_has_no_uniform_rotation_baseline():
    """So a nonzero rate on such a path is the embedding, not the series."""
    m = 600
    circ = np.cos(2 * np.pi * np.arange(m) / m)
    th = np.arctan2(np.roll(circ, -1), circ)
    d = (np.diff(np.concatenate([th, th[:1]])) + np.pi) % (2 * np.pi) - np.pi

    assert d.min() == pytest.approx(-np.pi / 2, abs=1e-5)
    assert d.max() == pytest.approx(0.0, abs=1e-3)
    assert d.std() > 0.05                                  # measured 0.0984 rad
    _, _, rate = segments(circ, 10)
    assert rate > 0.0                                      # and so the rate cannot be 0


def test_degenerate_inputs_return_zeros_rather_than_nan():
    for path, ns in ((np.array([1.0]), 10), (np.zeros(5), 1), (np.zeros(5), 0)):
        Q, seg, rate = segments(path, ns)
        assert np.isfinite(Q) and np.isfinite(rate)
        assert not np.any(np.isnan(seg))
