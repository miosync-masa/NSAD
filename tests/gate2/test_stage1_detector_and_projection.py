"""Stage 1: audit of the detector-level scores, `explain_anomaly`, and the latent projection.

Characterizing tests; no implementation is changed. This closes the Stage 1 queue for the CPU path.

Findings pinned here:

* `test_standardisation_removes_the_magnitude_of_the_anomaly` -- `_standardize_scores` is
  `(s - median) / (1.5*IQR)`, exactly affine-invariant in the window, so the absolute size of a
  deviation is discarded before any threshold sees it.
* `test_explain_anomaly_thresholds_are_window_relative` -- the hard-coded 2.0 and 1.0 are therefore
  window units: 1.5*IQR of a standard normal is 2.0279 sigma, so 2.0 is 4.06 sigma, and a
  **pure-noise** window yields 2.1 % of frames at "Moderate anomaly detected".
* `test_a_window_in_which_everything_is_anomalous_is_indistinguishable_from_noise` -- the decisive
  case for §A5: a window offset by 50, 1e3 or 1e6 standardises to the **identical array** as pure
  noise, so the ladder's verdict never sees the offset.
* `test_a_small_ripple_on_a_large_offset_manufactures_a_verdict` -- a separate mechanism: float64
  quantisation of a small ripple on a large offset moves the standardised maximum from 1.46 to 3.26
  and then into the identity branch, so the verdict changes with the offset alone.
* `test_the_exactly_constant_window_falls_through_unstandardised` -- affine-invariant everywhere
  except on the constant set, where the function is the identity, so a constant 1e6 reads
  "Critical" and a constant 1.0 reads "Low". An 8x scale discontinuity of the same kind sits in
  `_adaptive_standardize`'s MAD-versus-std branch.
* `test_adaptive_standardize_evaluates_log1p_on_the_discarded_branch` -- `np.where` is eager, so
  `log1p(|z|-2)` is computed for every element and is NaN wherever |z| < 1. The result is correct
  because the NaNs are discarded, but every call warns, and a later rewrite that stops discarding
  would leak them.
* `test_explain_anomaly_reports_zero_entropy_as_unavailable` -- `float(x) if x else None` turns an
  entropy of exactly 0, the most concentrated distribution there is, into a missing value.
* `test_the_reported_reconstruction_error_is_not_the_objective` -- it normalises **both** Grams, so
  it is blind to the scale of Lambda and of the events; the objective that was minimised is the
  unnormalised fit.
* `test_the_latent_to_event_projection_discards_sign` -- and the positive half: the hybrid score is
  invariant under the diagonal +-1 subgroup of the gauge, while a general rotation moves it,
  because the charges are computed from the rotated rows.
* `test_the_charge_used_for_main_path_selection_telescopes` -- `sum(diff(path))` is
  `path[-1] - path[0]`.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from lambda3_detector.core.inverse_problem_jit import (
    compute_lambda3_hybrid_tikhonov_scores as hybrid_scores,
    compute_lambda3_reconstruction_error as recon_error,
)
from lambda3_detector.core.topology_jit import compute_topological_charge_jit as charge
from lambda3_detector.detector import Lambda3ZeroShotDetector


@pytest.fixture(scope='module')
def bare():
    """The standardisers are pure functions of their argument, so no model is needed."""
    return Lambda3ZeroShotDetector.__new__(Lambda3ZeroShotDetector)


def test_standardisation_removes_the_magnitude_of_the_anomaly(bare):
    rng = np.random.default_rng(0)
    s = rng.standard_normal(500) + 3.0
    base = bare._standardize_scores(s)
    for a, b in ((1.0, 1e6), (10.0, 0.0), (1e-6, -5.0), (1e6, 1e9)):
        assert np.allclose(bare._standardize_scores(a * s + b), base, atol=1e-8)


def test_explain_anomaly_thresholds_are_window_relative(bare):
    rng = np.random.default_rng(1)
    g = rng.standard_normal(200_000)
    # the population value: 1.5 * IQR of a standard normal = 1.5 * 2*Phi^-1(0.75) = 2.0235 sigma,
    # so the ladder's 2.0 is 4.047 sigma and its 1.0 is 2.024 sigma
    from scipy.stats import norm
    population = 1.5 * 2.0 * float(norm.ppf(0.75))
    assert population == pytest.approx(2.0235, abs=1e-3)
    iqr = float(np.subtract(*np.percentile(g, [75, 25])))
    assert 1.5 * iqr == pytest.approx(population, rel=0.01)       # sampling, 2.0144 at this seed
    st = bare._standardize_scores(g)
    assert np.mean(st > 2.0) == pytest.approx(3.0e-5, abs=5e-5)   # "Critical"
    assert np.mean(st > 1.0) == pytest.approx(0.0215, abs=5e-3)   # "Moderate", in a NORMAL window


def test_a_window_in_which_everything_is_anomalous_is_indistinguishable_from_noise(bare):
    """The §A5 case, put exactly rather than approximately.

    `_standardize_scores` is affine-invariant, so a window whose scores all sit near 50 produces
    **the identical output** to a window of unit-variance noise: not merely similar, the same array
    to 1e-12. The ladder of `explain_anomaly` therefore cannot escalate a uniformly extreme window
    at all -- whatever verdict it gives, it would have given to pure noise, and the offset never
    enters. No threshold on a window-standardised score can see a uniform offset; only a normal
    reference outside the window can. That is the content of §A5's requirement, as a number."""
    rng = np.random.default_rng(2)
    noise = rng.standard_normal(500)
    st_noise = bare._standardize_scores(noise)
    for offset in (50.0, 1e3, 1e6):
        st = bare._standardize_scores(offset + noise)
        assert np.allclose(st, st_noise, atol=1e-9), offset
        assert st.max() < 2.0                      # never "Critical", whatever the offset


def test_a_small_ripple_on_a_large_offset_manufactures_a_verdict(bare):
    """A second, separate mechanism: float64 quantisation of the ripple moves the verdict.

    A 1e-9 ripple on an offset X is progressively quantised as X grows, because X's own spacing
    eventually exceeds the ripple. Measured on one 500-sample array:

        X       distinct values   standardised max   verdict
        0                   500             1.4630   Moderate
        1e5                 230             1.4626   Moderate
        1e6                  48             1.3846   Moderate
        1e7                   4             3.2616   Critical   <- manufactured by rounding
        1e8                   1           1.0000e8   Critical   <- the identity branch

    So for one input family the verdict moves from noise-like to critical as a function of the
    offset alone, and at 1e7 the mechanism is quantisation of the ripple rather than anything in
    the data. Recorded because a Gate 2 that standardises inside a window inherits it."""
    rng = np.random.default_rng(2)
    noise = rng.standard_normal(500)
    assert len(np.unique(1e5 + 1e-9 * noise)) > 100
    assert bare._standardize_scores(1e5 + 1e-9 * noise).max() < 2.0
    assert len(np.unique(1e7 + 1e-9 * noise)) < 10
    assert bare._standardize_scores(1e7 + 1e-9 * noise).max() > 2.0
    assert len(np.unique(1e8 + 1e-9 * noise)) == 1
    assert bare._standardize_scores(1e8 + 1e-9 * noise).max() == pytest.approx(1e8)


def test_the_exactly_constant_window_falls_through_unstandardised(bare):
    for c in (1e-6, 1.0, 1e6):
        out = bare._standardize_scores(np.full(100, c))
        assert out.max() == pytest.approx(c)            # the identity, not a standardisation
    assert bare._standardize_scores(np.full(100, 1e6)).max() > 2.0     # "Critical"
    assert bare._standardize_scores(np.full(100, 1.0)).max() < 2.0     # "Low"


def test_adaptive_standardize_has_an_eight_fold_branch_discontinuity(bare):
    """MAD exactly 0 takes the std branch; MAD merely tiny takes the MAD branch."""
    rng = np.random.default_rng(3)
    zero_mad = np.r_[np.zeros(99), 5.0]
    tiny_mad = np.r_[rng.standard_normal(99) * 1e-9, 5.0]
    assert np.median(np.abs(zero_mad - np.median(zero_mad))) == 0.0
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        a = float(bare._adaptive_standardize(zero_mad).max())
        b = float(bare._adaptive_standardize(tiny_mad).max())
    assert a == pytest.approx(8.57, abs=0.5)
    assert b == pytest.approx(69.1, abs=5.0)
    assert b / a > 5.0


def test_adaptive_standardize_evaluates_log1p_on_the_discarded_branch(bare):
    rng = np.random.default_rng(4)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        out = bare._adaptive_standardize(np.r_[rng.standard_normal(99), 5.0])
    assert any('log1p' in str(w.message) for w in caught)
    assert not np.isnan(out).any()           # correct result, noisy computation


def test_explain_anomaly_reports_zero_entropy_as_unavailable():
    """The expression `float(x) if x else None`, in isolation -- a falsy-zero."""
    def as_shipped(jump_entropy):
        return float(jump_entropy) if jump_entropy else None
    assert as_shipped(0.0) is None
    assert as_shipped(None) is None
    assert as_shipped(1e-18) == 1e-18
    assert as_shipped(0.5) == 0.5
    # zero entropy is the most concentrated distribution, not a missing measurement


def test_the_reported_reconstruction_error_is_not_the_objective():
    rng = np.random.default_rng(5)
    k, n, dim = 4, 120, 5
    L = np.ascontiguousarray(rng.standard_normal((k, n)))
    ev = rng.standard_normal((n, dim))
    base = recon_error(L, ev)
    assert np.allclose(recon_error(np.ascontiguousarray(10.0 * L), ev), base, atol=1e-12)
    assert np.allclose(recon_error(L, 10.0 * ev), base, atol=1e-12)
    # both Grams are divided by their Frobenius norms, so a magnitude mismatch is invisible


def test_the_latent_to_event_projection_discards_sign():
    rng = np.random.default_rng(6)
    k, n, dim = 4, 120, 5
    L = rng.standard_normal((k, n))
    ev = rng.standard_normal((n, dim))
    ch = rng.standard_normal(k)
    st = np.abs(rng.standard_normal(k))
    flip = np.array([[1.0], [-1.0], [1.0], [-1.0]])
    s0 = hybrid_scores(np.ascontiguousarray(L), ev, ch, st)
    s1 = hybrid_scores(np.ascontiguousarray(L * flip), ev, ch, st)
    assert np.max(np.abs(s0 - s1)) == 0.0        # invariant under the diagonal +-1 gauge subgroup
    # under a general rotation the charges themselves move, so the score does too
    U, _ = np.linalg.qr(rng.standard_normal((k, k)))
    LU = np.ascontiguousarray(U @ L)
    ch_u = np.array([charge(np.ascontiguousarray(LU[i]))[0] for i in range(k)])
    st_u = np.array([charge(np.ascontiguousarray(LU[i]))[1] for i in range(k)])
    s2 = hybrid_scores(LU, ev, ch_u, st_u)
    assert np.max(np.abs(s0 - s2)) > 0.1


def test_the_hybrid_score_is_standardised_within_the_window():
    rng = np.random.default_rng(7)
    k, n, dim = 4, 120, 5
    L = np.ascontiguousarray(rng.standard_normal((k, n)))
    ev = rng.standard_normal((n, dim))
    s = hybrid_scores(L, ev, rng.standard_normal(k), np.abs(rng.standard_normal(k)))
    assert s.mean() == pytest.approx(0.0, abs=1e-12)
    assert s.std() == pytest.approx(1.0, abs=1e-12)


def test_the_charge_used_for_main_path_selection_telescopes():
    """`np.sum(np.diff(path))` is `path[-1] - path[0]`; the ranking is by net displacement."""
    rng = np.random.default_rng(8)
    for _ in range(20):
        p = rng.standard_normal(97)
        assert np.sum(np.diff(p)) == pytest.approx(p[-1] - p[0], abs=1e-12)
