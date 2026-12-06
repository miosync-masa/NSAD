"""Redundancy and blind-spot identities of the Gate 2 candidates.

Exploration document: ``doc/explorations/nsad_two_stage_gate_proposal.md`` §3.2, §3.3.

These tests characterise **existing** modules; they implement no gate, fit nothing and compute no
detection metric. They exist because that document's §2.4 finding is that the mathematics is
implemented and the guarantees are not: a candidate diagnostic may not enter a Gate 2 until its
redundancy with the others, and its blind spot, are pinned.
"""

from __future__ import annotations

import numpy as np
import pytest

from lambda3_detector.core.entropy_jit import (
    compute_entropy_renyi_jit,
    compute_entropy_shannon_jit,
    compute_entropy_tsallis_jit,
)
from lambda3_detector.features.extractor import extract_cycle_phase_features

EPS = 1e-10


def _series(rng, n):
    return rng.normal(size=n) * rng.uniform(0.1, 10.0)


def test_renyi_alpha_2_and_tsallis_q_2_are_the_same_instrument():
    """R2 = -log(1 - T2): a monotone transform carrying no extra information, not even n.

    Two features that are monotone transforms of each other are one feature. Feeding both into a
    Gate 2 would weight that one measurement twice."""
    rng = np.random.default_rng(7)
    worst = 0.0
    for _ in range(200):
        x = _series(rng, int(rng.integers(8, 400)))
        r2 = compute_entropy_renyi_jit(x, 2.0)
        t2 = compute_entropy_tsallis_jit(x, 2.0)
        worst = max(worst, abs(r2 - (-np.log(1.0 - t2))) / max(abs(r2), 1e-12))
    assert worst < 1e-12, worst


def test_renyi_alpha_2_is_the_squared_coefficient_of_variation_given_the_series_length():
    """R2 = log n - log(1 + CV^2) for the L1-normalised amplitude of `entropy_jit`.

    So R2 and a normalised amplitude-variance feature are mutually convertible once n is known."""
    rng = np.random.default_rng(11)
    worst = 0.0
    for _ in range(200):
        n = int(rng.integers(8, 400))
        x = _series(rng, n)
        a = np.abs(x) + EPS
        cv2 = a.var() / a.mean() ** 2
        r2 = compute_entropy_renyi_jit(x, 2.0)
        worst = max(worst, abs(r2 - (np.log(n) - np.log1p(cv2))) / max(abs(r2), 1e-12))
    assert worst < 1e-12, worst


def test_shannon_entropy_is_not_a_function_of_the_length_and_the_coefficient_of_variation():
    """The alpha = 2 redundancy is a property of alpha = 2, not of entropy.

    Two series of the same length whose CV^2 agree to 1e-3 have Renyi(2) agreeing to the same
    order, while their Shannon entropies differ by far more."""
    n = 64
    target = 1.0
    found = []
    for seed in (1, 99):
        g = np.random.default_rng(seed)
        for _ in range(60_000):
            x = np.abs(g.normal(size=n)) ** g.uniform(0.3, 3.0)
            a = x + EPS
            cv2 = a.var() / a.mean() ** 2
            if abs(cv2 - target) < 1e-3:
                found.append((x, cv2))
                break
    if len(found) < 2:
        pytest.skip('no matched-CV pair found in the sampling budget')
    (x1, c1), (x2, c2) = found
    d_renyi = abs(compute_entropy_renyi_jit(x1, 2.0) - compute_entropy_renyi_jit(x2, 2.0))
    d_shannon = abs(compute_entropy_shannon_jit(x1) - compute_entropy_shannon_jit(x2))
    assert abs(c1 - c2) < 2e-3
    assert d_renyi < 1e-3                       # the identity holds
    assert d_shannon > 20 * max(d_renyi, 1e-12)  # Shannon carries what CV^2 does not


def test_the_amplitude_spectrum_is_blind_to_a_cyclic_shift_and_the_phase_profile_is_not():
    """The blind-spot complementarity the exploration document's §3.3 rests on.

    `|FFT|` carries no intra-cycle lag at all, so any amplitude-spectrum path is blind in principle
    to a fault whose signature is *when inside the cycle* it happens. `peak_pos` of
    `extract_cycle_phase_features` moves under every shift."""
    n = 240
    t = np.arange(n)
    rng = np.random.default_rng(3)
    x = (np.sin(2 * np.pi * t / n) + 0.3 * np.sin(6 * np.pi * t / n)
         + 0.02 * rng.normal(size=n))
    base_spec = np.abs(np.fft.rfft(x))
    base_peak = float(extract_cycle_phase_features(x)['peak_pos'])
    spec_err, moved, max_move = 0.0, 0, 0.0
    for k in range(1, n):
        y = np.roll(x, k)
        spec_err = max(spec_err, np.abs(base_spec - np.abs(np.fft.rfft(y))).max())
        d = abs(float(extract_cycle_phase_features(y)['peak_pos']) - base_peak)
        moved += d > 1e-9
        max_move = max(max_move, d)
    assert spec_err < 1e-10, spec_err      # invariant to machine precision
    assert moved == n - 1                  # every single shift moves the phase feature
    assert max_move > 0.5                  # and by up to half a period
