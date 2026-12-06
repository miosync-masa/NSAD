"""Gate 2a: the direct structural diagnosis, with no inverse problem.

The contract these tests fix: four outcomes that stay separate, a reference that
can be too thin to decide without that becoming a deviation, a diagnostic that
can declare itself uncomputable, and no dependence on an initialisation or an
optimiser — which is the whole reason §13.2 made this arm first.
"""

import numpy as np
import pytest

from lambda3_detector.gate2 import DirectStructuralDiagnosis, diagnose_direct
from lambda3_detector.gate2.direct_structural import (
    CONSISTENT,
    DEVIATION,
    HOLD,
    UNCOMPUTABLE,
)

N_FRAMES, N_DIM = 60, 5


def _ref(n=60, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.standard_normal((N_FRAMES, N_DIM)) for _ in range(n)]


def _fitted(**kw):
    return DirectStructuralDiagnosis(**kw).fit(_ref())


# ----------------------------------------------------------------- the outcomes

def test_a_normal_window_reads_consistent():
    rng = np.random.default_rng(99)
    d = _fitted()
    assert d._n_ref == 60
    outcomes = [d.diagnose(rng.standard_normal((N_FRAMES, N_DIM))).outcome for _ in range(20)]
    assert outcomes.count(CONSISTENT) >= 18        # a few false positives are allowed


def test_a_scaled_window_reads_deviation_and_names_the_axes():
    rng = np.random.default_rng(1)
    v = _fitted().diagnose(rng.standard_normal((N_FRAMES, N_DIM)) * 3.0)
    assert v.outcome == DEVIATION
    assert v.decided
    assert any('gram_fro' in r for r in v.reasons)
    assert abs(v.z_scores['gram_fro']) > 4.0


def test_a_rank_one_window_reads_deviation():
    rng = np.random.default_rng(2)
    X = np.outer(rng.standard_normal(N_FRAMES), rng.standard_normal(N_DIM))
    v = _fitted().diagnose(X)
    assert v.outcome == DEVIATION
    assert v.axes['sv_top_share'] == pytest.approx(1.0, abs=1e-9)


def test_a_thin_reference_holds_and_does_not_become_a_deviation():
    """Reference Health, not Equipment Health. The asymmetry is deliberate."""
    rng = np.random.default_rng(3)
    normal = rng.standard_normal((N_FRAMES, N_DIM))
    v = diagnose_direct(_ref()[:5], normal)
    assert v.outcome == HOLD
    assert not v.decided
    assert v.reference_n == 5
    assert any('below the required' in r for r in v.reasons)

    # and a window that *would* read as a deviation also holds, not deviates
    v2 = diagnose_direct(_ref()[:5], normal * 3.0)
    assert v2.outcome == HOLD


def test_no_reference_at_all_holds_rather_than_deciding():
    rng = np.random.default_rng(4)
    v = diagnose_direct([], rng.standard_normal((N_FRAMES, N_DIM)))
    assert v.outcome == HOLD
    assert v.reference_n == 0
    assert any('no usable normal reference' in r for r in v.reasons)


def test_a_window_too_short_to_measure_reads_uncomputable():
    """Channel C: the diagnostic failed, which is not a statement about equipment."""
    rng = np.random.default_rng(5)
    for n in (0, 1, 2):
        v = diagnose_direct(_ref(), rng.standard_normal((n, N_DIM)))
        assert v.outcome == UNCOMPUTABLE
        assert not v.decided
        assert v.axes == {}


def test_a_degenerate_window_reads_uncomputable_not_normal():
    v = diagnose_direct(_ref(), np.zeros((N_FRAMES, N_DIM)))
    assert v.outcome == UNCOMPUTABLE


def test_a_window_with_a_nan_reads_uncomputable():
    rng = np.random.default_rng(6)
    X = rng.standard_normal((N_FRAMES, N_DIM))
    X[7, 2] = np.nan
    assert diagnose_direct(_ref(), X).outcome == UNCOMPUTABLE


def test_hold_and_uncomputable_are_distinct_states():
    """They must not collapse: one is Reference Health, the other Diagnostic Health."""
    rng = np.random.default_rng(7)
    thin = diagnose_direct(_ref()[:5], rng.standard_normal((N_FRAMES, N_DIM)))
    broken = diagnose_direct(_ref(), rng.standard_normal((2, N_DIM)))
    assert thin.outcome != broken.outcome
    assert {thin.outcome, broken.outcome} == {HOLD, UNCOMPUTABLE}


def test_an_unknown_outcome_cannot_be_constructed():
    from lambda3_detector.gate2.direct_structural import DirectStructuralVerdict
    with pytest.raises(ValueError):
        DirectStructuralVerdict('SEVERE')


# ------------------------------------------------- what makes this arm the first

def test_the_diagnosis_does_not_depend_on_any_random_seed():
    """The property §12 found the inverse-problem arm to lack.

    Five random initialisations moved the per-path quantities by 1.130 relative
    there. Here there is no initialisation: the same inputs give bit-identical
    axes, every time.
    """
    rng = np.random.default_rng(8)
    ref, window = _ref(), rng.standard_normal((N_FRAMES, N_DIM))
    first = _fitted().diagnose(window)
    for _ in range(5):
        np.random.seed(np.random.randint(1 << 20))      # perturb the global RNG
        again = DirectStructuralDiagnosis().fit(ref).diagnose(window)
        assert again.outcome == first.outcome
        for k in first.axes:
            assert again.axes[k] == first.axes[k]        # exactly, not approximately


def test_the_module_imports_nothing_from_the_inverse_problem_stack():
    """Gate 2a must stay buildable if class C is never recovered.

    Scanned over import statements only, not prose: the module docstring names
    the detector and the inverse problem in order to say it does not use them.
    """
    import ast
    import pathlib
    tree = ast.parse(pathlib.Path('lambda3_detector/gate2/direct_structural.py').read_text())
    imported = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            imported.append(node.module or '')
            imported += [f'{node.module or ""}.{a.name}' for a in node.names]
    joined = ' '.join(imported)
    for banned in ('inverse_problem', 'structure_tensor', 'optimize', 'minimize',
                   'topology_jit', 'pulsation_jit', 'detector', 'nsad'):
        assert banned not in joined, (banned, imported)
    assert imported, 'the scan found no imports at all -- it is not testing anything'
    for mod in imported:
        assert mod.split('.')[0] in {'numpy', 'np', 'dataclasses', 'typing',
                                     '__future__', 'math'}, mod


def test_the_frozen_engine_does_not_import_gate2():
    import pathlib
    for p in pathlib.Path('lambda3_detector/streaming').glob('*.py'):
        assert 'gate2' not in p.read_text(), p.name


def test_the_axes_are_invariant_to_frame_order_only_where_they_should_be():
    """gram_fro and the spectrum are permutation invariant; step norms are not.

    Recorded so that a later change which makes the step axes order-invariant is
    caught: an axis that cannot see a time-order shuffle cannot see a reordering
    fault.
    """
    rng = np.random.default_rng(10)
    X = rng.standard_normal((N_FRAMES, N_DIM))
    perm = rng.permutation(N_FRAMES)
    d = _fitted()
    a, b = d.diagnose(X).axes, d.diagnose(X[perm]).axes
    assert b['gram_fro'] == pytest.approx(a['gram_fro'], rel=1e-12)
    assert b['sv_top_share'] == pytest.approx(a['sv_top_share'], rel=1e-12)
    assert b['eff_rank'] == pytest.approx(a['eff_rank'], rel=1e-12)
    assert b['step_mean'] != pytest.approx(a['step_mean'], rel=1e-6)
