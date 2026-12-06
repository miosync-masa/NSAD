"""Stage 1 of the two-stage gate development: audit of the topological charge.

These are the characterizing tests the development instruction asks for -- the known problem is
reproduced first, pinned with the numbers that were measured, and kept as the regression test for
the corrected form. Nothing here changes the shipped function; it asserts what it does.

The eight criteria of Stage 1, for this observer:

1. definition vs implementation -- `test_shipped_charge_omits_the_closing_difference`
2. exact identities and invariance -- `test_corrected_charge_is_an_exact_integer`,
   `test_both_charges_are_invariant_to_positive_rescaling`
3. known counterexamples and blind spots -- `test_the_ramp_counterexample`,
   `test_atan2_at_the_origin_is_a_convention_not_a_refusal`
4. numerical precision -- the residual bounds in 1 and 2
5. response to input deformation -- `test_charge_is_not_invariant_to_cyclic_shift`
6. redundancy and complementarity -- `test_stability_and_charge_are_not_in_the_same_units`
7. comparability against a normal reference -- not establishable here; the charge is
   gauge-dependent (Addendum A3.1), so §A3.1's conclusion is restated in
   `test_charge_is_gauge_dependent_so_it_is_not_a_path_identifier`
8. cost -- O(n), single pass; not asserted as a timing
"""

from __future__ import annotations

import numpy as np
import pytest

from lambda3_detector.core.topology_jit import (
    compute_topological_charge_closed_jit as Q_closed,
    compute_topological_charge_jit as Q_shipped,
)


def _open_sum(path: np.ndarray) -> float:
    """What the shipped function sums: the closed path's phases, the open chain's differences."""
    closed = np.append(path, path[0])
    th = np.arctan2(closed[1:], closed[:-1])
    d = np.diff(th)
    d = (d + np.pi) % (2 * np.pi) - np.pi
    return d.sum() / (2 * np.pi)


def test_shipped_charge_omits_the_closing_difference():
    """The defect, reproduced: n-1 differences are summed where a cycle has n.

    `compute_topological_charge_jit` appends `path[0]` so that
    `theta[n-1] = atan2(path[0], path[n-1])`, then sums `theta[i+1] - theta[i]` for
    `i < n-1`. The difference `theta[0] - theta[n-1]` that closes the cycle is never added, so the
    result is a phase accumulation along an open chain and is not a winding number."""
    rng = np.random.default_rng(0)
    for _ in range(50):
        p = rng.standard_normal(97)
        q, _ = Q_shipped(p)
        assert abs(q - _open_sum(p)) < 1e-12          # it is exactly the open sum
    # and the open sum is not an integer: measured median 0.2599, max 0.4968 over 200 paths
    rng = np.random.default_rng(0)
    res = [abs(Q_shipped(rng.standard_normal(97))[0] % 1.0 - 0.0) for _ in range(200)]
    res = [min(r, 1.0 - r) for r in res]
    assert np.median(res) > 0.1, 'the shipped charge should be far from integral; it was not'


def test_corrected_charge_is_an_exact_integer():
    """Adding the one missing difference makes the charge an exact topological invariant.

    Measured max residual 1.42e-14 over 200 random paths of length 97. This is the regression
    test: the whole point of the correction is that this bound holds for *any* input."""
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(200):
        q, residual = Q_closed(rng.standard_normal(97))
        assert residual == pytest.approx(abs(q - round(q)), abs=1e-18)
        worst = max(worst, residual)
    assert worst < 1e-12, worst


def test_the_ramp_counterexample():
    """A monotone ramp: the shipped value is -0.749196, the closed cycle is exactly -1.

    Kept as a named counterexample because a ramp is the simplest signal a drift would produce,
    and it is where the two forms disagree by a quarter turn."""
    p = np.linspace(-1.0, 1.0, 200)
    assert Q_shipped(p)[0] == pytest.approx(-0.749196, abs=1e-5)
    q, residual = Q_closed(p)
    assert q == pytest.approx(-1.0, abs=1e-12) and residual < 1e-12


def test_both_charges_are_invariant_to_positive_rescaling():
    """atan2(c*y, c*x) = atan2(y, x) for c > 0, so neither charge sees amplitude.

    This is a blind spot, not a bug: an amplitude-only deviation is invisible to both, and a
    Gate 2 that dispatches on the charge alone would miss it."""
    rng = np.random.default_rng(1)
    p = rng.standard_normal(96)
    for c in (1e-6, 1e-3, 1.0, 1e3, 1e6):
        assert Q_shipped(c * p)[0] == pytest.approx(Q_shipped(p)[0], abs=1e-12)
        assert Q_closed(c * p)[0] == pytest.approx(Q_closed(p)[0], abs=1e-12)


def test_charge_is_not_invariant_to_cyclic_shift():
    """The corrected charge is a cycle integral, so a cyclic shift leaves it unchanged -- almost.

    The phase sequence itself is cyclically shifted, and the wrapped sum over the whole cycle is
    shift-invariant. This is the complement of the FFT amplitude result of Addendum A6.2: the
    amplitude spectrum is also shift-blind, so the charge adds nothing on that axis and the two
    are redundant *for cyclic shift*. Recorded so the dispatch map does not pair them."""
    rng = np.random.default_rng(2)
    p = rng.standard_normal(96)
    base = Q_closed(p)[0]
    for s in (1, 7, 31, 95):
        assert Q_closed(np.roll(p, s))[0] == pytest.approx(base, abs=1e-9)
    # the shipped form is NOT shift-invariant, because its missing step is at a fixed position
    moved = [abs(Q_shipped(np.roll(p, s))[0] - Q_shipped(p)[0]) for s in (1, 7, 31, 95)]
    assert max(moved) > 1e-3


def test_atan2_at_the_origin_is_a_convention_not_a_refusal():
    """A path that is numerically zero still returns a charge and a nonzero stability.

    `atan2(0, 0) == 0`, so there is no signal that the phase was undefined. An all-zero path with
    one 1e-18 spike returns Q = 0 with stability 0.471239, and because the charge is
    scale-invariant the spike's size is irrelevant -- only its presence. Gate 2 must therefore not
    read a charge without a separate check that the path has magnitude; the corrected form's
    integrality residual does not catch this case either, which is why it is not the only quality
    channel needed."""
    assert np.arctan2(0.0, 0.0) == 0.0
    z = np.zeros(50)
    z[25] = 1e-18
    q, stability = Q_shipped(z)
    assert q == pytest.approx(0.0, abs=1e-12)
    assert stability == pytest.approx(0.471239, abs=1e-5)
    assert Q_closed(z)[1] < 1e-12            # it reports itself as perfectly resolved, wrongly


def test_stability_and_charge_are_not_in_the_same_units():
    """`stability` is radians, `Q_Lambda` is turns, and the segment sums drop the joins.

    Measured on cos(3t), n = 200: Q_Lambda = -2.999292 while sum(segments)/(2*pi) = -2.964626.
    The gap is the 9 inter-segment differences, which no segment covers. So `stability` is not a
    decomposition of the charge and the two cannot be compared or combined without a conversion
    that the implementation does not apply."""
    n = 200
    p = np.cos(3 * np.linspace(0, 2 * np.pi, n, endpoint=False))
    q, stability = Q_shipped(p)
    closed = np.append(p, p[0])
    th = np.arctan2(closed[1:], closed[:-1])
    segs = []
    for seg in range(10):
        a, b = seg * n // 10, (seg + 1) * n // 10
        d = np.diff(th[a:b])
        segs.append(((d + np.pi) % (2 * np.pi) - np.pi).sum())
    segs = np.asarray(segs)
    assert stability == pytest.approx(segs.std(), rel=1e-9)        # radians
    assert q == pytest.approx(-2.999292, abs=1e-5)                 # turns
    assert segs.sum() / (2 * np.pi) == pytest.approx(-2.964626, abs=1e-5)
    assert abs(segs.sum() / (2 * np.pi) - q) > 1e-3                # not a decomposition


def test_charge_is_gauge_dependent_so_it_is_not_a_path_identifier():
    """Restates Addendum A3.1 for this observer, as an executable fact.

    `paths[i]` is a row of Lambda, and the Gram data-fit term is invariant under Lambda -> U*Lambda
    for orthogonal U, which mixes the rows. A per-path charge therefore depends on a choice the
    data does not make. Until gauge stability is shown, 'which path deviated' is not a diagnosis."""
    rng = np.random.default_rng(3)
    k, n = 5, 96
    L = rng.standard_normal((k, n))
    A = rng.standard_normal((k, k))
    U, _ = np.linalg.qr(A)
    LU = U @ L
    assert np.allclose(L.T @ L, LU.T @ LU, atol=1e-10)             # the data fit cannot tell
    q0 = sorted(Q_closed(np.ascontiguousarray(L[i]))[0] for i in range(k))
    q1 = sorted(Q_closed(np.ascontiguousarray(LU[i]))[0] for i in range(k))
    assert max(abs(a - b) for a, b in zip(q0, q1)) > 0.5           # the charges do


def test_the_frozen_engine_does_not_import_the_lambda3_diagnostic_stack():
    """The load-bearing isolation claim: fixing these modules cannot move a frozen number.

    The six frozen scorers are the streaming ones. None of them, nor the streaming detector,
    imports `core.topology_jit`, `core.inverse_problem_jit`, `core.inverse_problem_sparse_jit`,
    `core.entropy_jit`, `core.pulsation_jit` or `analysis.*`. This is asserted on the source so
    that a later import added by gate work fails here rather than silently coupling the two."""
    import pathlib
    root = pathlib.Path(__file__).resolve().parents[2] / 'lambda3_detector' / 'streaming'
    forbidden = ('topology_jit', 'inverse_problem_jit', 'inverse_problem_sparse_jit',
                 'entropy_jit', 'pulsation_jit', 'analysis', 'physical_quantities')
    offenders = []
    for f in sorted(root.glob('*.py')):
        src = f.read_text()
        for line in src.splitlines():
            s = line.strip()
            if not (s.startswith('import ') or s.startswith('from ')):
                continue
            for name in forbidden:
                if name in s:
                    offenders.append(f'{f.name}: {s}')
    assert offenders == [], offenders
