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


# --------------------------------------------------------------------------- Addendum A


def test_the_shipped_entropy_vector_repeats_renyi_2_as_its_variance_index():
    """Addendum A §A6.1: `entropies[1] = -log(n*entropies[5] + 1/n)`, exactly.

    `compute_all_entropies_jit` returns [Shannon, Renyi(2), Tsallis(1.5), max p, min p, Var p].
    Since `sum p^2 = n*Var(p) + 1/n` identically, index 1 and index 5 are the same measurement
    appearing twice in the returned feature vector."""
    from lambda3_detector.core.entropy_jit import compute_all_entropies_jit
    rng = np.random.default_rng(5)
    worst = 0.0
    for _ in range(200):
        n = int(rng.integers(8, 400))
        e = compute_all_entropies_jit(_series(rng, n))
        worst = max(worst, abs(e[1] - (-np.log(n * e[5] + 1.0 / n))) / max(abs(e[1]), 1e-12))
    assert worst < 1e-12, worst


def test_the_shipped_tsallis_is_q_one_point_five_and_is_not_convertible_with_renyi_2():
    """Addendum A §A6.1: the Renyi/Tsallis equivalence is at the SAME order, and the shipped
    pair is not at the same order."""
    from lambda3_detector.core.entropy_jit import compute_all_entropies_jit
    rng = np.random.default_rng(13)
    for _ in range(50):
        x = _series(rng, int(rng.integers(8, 200)))
        assert compute_all_entropies_jit(x)[2] == pytest.approx(
            compute_entropy_tsallis_jit(x, 1.5), abs=1e-12)
    # a matched-Renyi(2) pair whose Tsallis(1.5) differ by far more
    seen, found = [], None
    for seed in range(4000):
        g = np.random.default_rng(seed)
        x = np.abs(g.normal(size=64)) ** g.uniform(0.3, 3.0)
        r, t = compute_entropy_renyi_jit(x, 2.0), compute_entropy_tsallis_jit(x, 1.5)
        for r0, t0 in seen:
            if abs(r - r0) < 2e-4 and abs(t - t0) > 0.01:
                found = (abs(r - r0), abs(t - t0))
                break
        if found:
            break
        seen.append((r, t))
    if found is None:
        pytest.skip('no matched-Renyi pair found in the sampling budget')
    d_renyi, d_tsallis = found
    assert d_tsallis > 50 * d_renyi


def test_the_orthogonal_gauge_of_the_inverse_problem_and_what_survives_it():
    """Addendum A §A3.1: the Gram data-fit term is invariant under `Lambda -> U Lambda`.

    Invariant: the Gram, the singular values, inter-column distances, trajectory step norms.
    Gauge-dependent: every PER-PATH functional, because `paths[i]` is a ROW of Lambda and rows
    mix under U -- which is `topology_jit`, `entropy_jit`, `pulsation_jit`, everything
    `physical_quantities` wraps, and three of `explain_anomaly`'s five accounts. The TV and L1
    penalties are gauge-dependent too, so the solver returns the gauge its regulariser prefers."""
    from scipy.stats import special_ortho_group

    from lambda3_detector.core.topology_jit import compute_topological_charge_jit
    rng = np.random.default_rng(2)
    k, n = 7, 96
    inv = dict(gram=0.0, svals=0.0, coldist=0.0, stepnorm=0.0)
    dep = dict(path_shannon=0.0, path_charge=0.0, tv=0.0, l1=0.0)
    for _ in range(25):
        L = rng.normal(size=(k, n))
        U = special_ortho_group.rvs(k, random_state=int(rng.integers(1e9)))
        M = U @ L
        inv['gram'] = max(inv['gram'],
                          np.abs(L.T @ L - M.T @ M).max() / np.abs(L.T @ L).max())
        inv['svals'] = max(inv['svals'], np.abs(np.linalg.svd(L, compute_uv=False)
                                                - np.linalg.svd(M, compute_uv=False)).max())
        d = lambda A: np.linalg.norm(A[:, :, None] - A[:, None, :], axis=0)
        inv['coldist'] = max(inv['coldist'], np.abs(d(L) - d(M)).max())
        s = lambda A: np.linalg.norm(np.diff(A, axis=1), axis=0)
        inv['stepnorm'] = max(inv['stepnorm'], np.abs(s(L) - s(M)).max())
        dep['path_shannon'] = max(dep['path_shannon'], max(
            abs(compute_entropy_shannon_jit(L[i]) - compute_entropy_shannon_jit(M[i]))
            for i in range(k)))
        dep['path_charge'] = max(dep['path_charge'], max(
            abs(compute_topological_charge_jit(L[i])[0]
                - compute_topological_charge_jit(M[i])[0]) for i in range(k)))
        dep['tv'] = max(dep['tv'], abs(np.abs(np.diff(L, axis=1)).sum()
                                       - np.abs(np.diff(M, axis=1)).sum()))
        dep['l1'] = max(dep['l1'], abs(np.abs(L).sum() - np.abs(M).sum()))
    for key, v in inv.items():
        assert v < 1e-10, (key, v)
    assert dep['path_shannon'] > 1e-3
    assert dep['path_charge'] > 1.0
    assert dep['tv'] > 1.0 and dep['l1'] > 1.0


def test_the_abs_max_composition_is_not_a_minimiser_of_either_objective():
    """Addendum A §A3.3: `solve_inverse_problem_sparse` composes its no-topo and with-topo
    solutions as `maximum(|L_no|, |L_to|)`, which discards the sign and is not objective
    preserving. Random Lambda are not two near-minimisers, so this pins the MECHANISM, not the
    magnitude in use."""
    from lambda3_detector.core.inverse_problem_jit import inverse_problem_objective_jit
    rng = np.random.default_rng(1)
    n, k = 48, 7
    X = rng.normal(size=(n, 5))
    G = X @ X.T
    worse = 0
    for _ in range(60):
        A = rng.normal(size=(k, n)) * 0.3
        B = rng.normal(size=(k, n)) * 0.3
        M = np.maximum(np.abs(A), np.abs(B))
        f = [inverse_problem_objective_jit(Z, G, 0.1, 0.01) for Z in (A, B, M)]
        worse += f[2] > max(f[0], f[1])
    assert worse == 60


def test_the_phase_complement_exists_only_when_the_cycle_origin_is_exogenous():
    """Addendum A §A6.2: re-aligning the segment to a feature of the waveform itself makes
    `peak_pos` identically zero, so the phase channel then carries nothing the shift-invariant
    spectrum lacks. A phase diagnostic must declare where its origin comes from."""
    n = 240
    t = np.arange(n)
    rng = np.random.default_rng(3)
    x = (np.sin(2 * np.pi * t / n) + 0.3 * np.sin(6 * np.pi * t / n)
         + 0.02 * rng.normal(size=n))
    base = float(extract_cycle_phase_features(x)['peak_pos'])
    moved_exo, max_endo = 0, 0.0
    for k in range(1, n):
        y = np.roll(x, k)
        moved_exo += abs(float(extract_cycle_phase_features(y)['peak_pos']) - base) > 1e-9
        z = np.roll(y, -int(np.argmax(y)))          # endogenous origin: the waveform's maximum
        max_endo = max(max_endo, float(extract_cycle_phase_features(z)['peak_pos']))
    assert moved_exo == n - 1
    assert max_endo == 0.0
