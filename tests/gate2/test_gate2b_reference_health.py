"""Channel B — Reference Health, against `doc/explorations/reference_health_spec.md`.

The spec was written before the implementation so this could be judged against
it. These tests fix what it must report and, more importantly, what it must
refuse: the four "may not" clauses of spec section 3 are each a test, and the
node 615 acceptance condition is a test.
"""

from __future__ import annotations

import numpy as np
import pytest

from lambda3_detector.gate2.reference_health import (
    INSUFFICIENT,
    NOT_ASSESSED,
    QUANTITIES,
    SUFFICIENT,
    Assessment,
    ReferenceBudget,
    ReferenceHealthReport,
    Thresholds,
    assess_reference_health,
)

# --- the registered case, from the published table only ---------------------
NODE_615 = ReferenceBudget(node='615', candidates=14187, frames_consumed=14062,
                           grid_rows_present=49291, grid_rows_total=89610,
                           calibration_window=11403)
PEERS = [ReferenceBudget(node='p0', candidates=35253, frames_consumed=34767),
         ReferenceBudget(node='p1', candidates=42760, frames_consumed=42276),
         ReferenceBudget(node='p2', candidates=38000, frames_consumed=37500)]


def _healthy(node='ok', **kw):
    base = dict(node=node, candidates=40000, frames_consumed=39500,
                grid_rows_present=88000, grid_rows_total=89610)
    base.update(kw)
    return ReferenceBudget(**base)


# =========================================================== the acceptance case

def test_node_615_is_reported_insufficient_without_any_equipment_claim():
    """Spec section 4: the acceptance test for an implementation.

    'reports node 615's reference as insufficient *without* asserting anything
    about its equipment.'
    """
    r = assess_reference_health(NODE_615, PEERS)
    assert r.reference_is_insufficient
    assert r.holds_channel_a
    assert set(r.insufficient) == {'effective_frame_count', 'temporal_coverage'}
    # and no equipment verdict is obtainable from it, by any route
    with pytest.raises(TypeError):
        r.equipment_verdict
    assert 'not about the equipment' in r.caveat()


def test_node_615_measured_values_match_the_published_table():
    r = assess_reference_health(NODE_615, PEERS)
    a = r.assessments
    assert a['effective_frame_count'].value == pytest.approx(14187 / 35253, rel=1e-9)
    assert a['effective_frame_count'].value == pytest.approx(0.4024, abs=5e-5)
    assert a['temporal_coverage'].value == pytest.approx(49291 / 89610, rel=1e-9)
    assert a['temporal_coverage'].value == pytest.approx(0.5501, abs=5e-5)
    # the candidates/consumed gap is reported even though it is below tolerance
    d = a['effective_frame_count'].detail
    assert d['consumed_gap'] == pytest.approx((14187 - 14062) / 14187, rel=1e-9)
    assert d['consumed_gap'] == pytest.approx(0.00881, abs=1e-5)
    assert d['consumed_gap_exceeds_tol'] is False


def test_node_615_reports_five_of_seven_quantities_as_unmeasured():
    """The honest answer from the published table, not a gap papered over."""
    r = assess_reference_health(NODE_615, PEERS)
    assert set(r.not_assessed) == {
        'operating_condition_coverage', 'reference_age', 'distribution_stability',
        'shared_versus_individual', 'volume_and_selection_sensitivity'}
    assert len(r.not_assessed) == 5
    assert '5 unmeasured' in r.caveat()


def test_the_calibration_window_alone_would_have_reported_nothing():
    """Spec section 4: 'the calibration window is *ordinary*, which is itself informative'.

    Node 615's 11,403 sits inside the peer range 11,188-11,519, so a channel
    built on that one quantity would have been silent. Recorded as a test so a
    later implementation cannot quietly become that channel.
    """
    assert 11188 <= NODE_615.calibration_window <= 11519
    r = assess_reference_health(NODE_615, PEERS)
    # nothing in the report is keyed on calibration_window
    for a in r.assessments.values():
        assert 'calibration' not in a.name
        assert NODE_615.calibration_window not in a.detail.values()


# ================================================= the four "may not" clauses

def test_it_may_not_conclude_the_equipment_is_abnormal_from_a_thin_reference():
    r = assess_reference_health(NODE_615, PEERS)
    with pytest.raises(TypeError, match='no equipment verdict'):
        r.equipment_verdict
    assert not hasattr(r, 'is_abnormal')
    assert not hasattr(r, 'deviation')


def test_it_may_not_conclude_the_equipment_is_normal_from_a_thin_reference():
    """The symmetric error. A sufficient reference is equally not a normal verdict."""
    r = assess_reference_health(_healthy(), PEERS)
    assert not r.reference_is_insufficient
    assert not r.holds_channel_a
    with pytest.raises(TypeError, match='no equipment verdict'):
        r.equipment_verdict
    assert not hasattr(r, 'is_normal')


def test_it_may_not_suppress_a_severe_primary_alarm():
    """Spec section 3: the one deliberate asymmetry, held as a constant."""
    assert ReferenceHealthReport.may_suppress_alarm is False
    for budget in (NODE_615, _healthy()):
        r = assess_reference_health(budget, PEERS)
        assert r.may_suppress_alarm is False
    # and the caveat is a line to carry with an alarm, not a gate on it
    assert isinstance(assess_reference_health(NODE_615, PEERS).caveat(), str)


def test_it_may_not_reduce_to_a_single_sufficiency_score():
    r = assess_reference_health(NODE_615, PEERS)
    for fn in (float, int):
        with pytest.raises(TypeError, match='does not reduce'):
            fn(r)
    assert not hasattr(r, 'score')
    assert not hasattr(r, 'severity')
    assert not hasattr(r, 'sufficiency')


# ======================================================= structure of the report

def test_all_seven_specified_quantities_are_present_and_none_can_be_dropped():
    r = assess_reference_health(NODE_615, PEERS)
    assert tuple(r.assessments) == QUANTITIES
    assert len(QUANTITIES) == 7
    assert (len(r.insufficient) + len(r.sufficient) + len(r.not_assessed)) == 7
    with pytest.raises(ValueError, match='missing specified quantities'):
        ReferenceHealthReport('x', [r.assessments['reference_age']], peer_n=0)


def test_a_duplicated_quantity_is_refused():
    a = Assessment('reference_age', NOT_ASSESSED)
    with pytest.raises(ValueError):
        ReferenceHealthReport('x', [a, a] + [Assessment(q, NOT_ASSESSED)
                                             for q in QUANTITIES if q != 'reference_age'],
                              peer_n=0)


def test_an_unknown_status_or_quantity_name_is_refused():
    with pytest.raises(ValueError, match='unknown status'):
        Assessment('reference_age', 'PROBABLY_FINE')
    with pytest.raises(ValueError, match='not one of the seven'):
        Assessment('vibes', SUFFICIENT)


def test_not_assessed_is_not_a_pass():
    """The distinction the whole channel turns on."""
    r = assess_reference_health(ReferenceBudget(node='bare', candidates=14187))
    assert r.not_assessed                       # most of it
    assert 'effective_frame_count' in r.not_assessed     # no peers: a bare count decides nothing
    assert not r.reference_is_insufficient      # nothing was *measured* as inadequate
    assert not r.sufficient                     # and nothing was measured as adequate either
    assert 'not fully assessed' in r.caveat()


def test_a_bare_count_with_no_peer_cohort_is_not_a_sufficiency_test():
    """Spec section 2: 'A bare count of reference frames is not a sufficiency test'."""
    a = assess_reference_health(ReferenceBudget(node='x', candidates=12)).assessments
    assert a['effective_frame_count'].status == NOT_ASSESSED
    assert a['effective_frame_count'].value == 12.0      # reported, not used to decide
    assert 'not a sufficiency test' in a['effective_frame_count'].basis


def test_the_target_is_excluded_from_its_own_peer_cohort():
    r = assess_reference_health(NODE_615, PEERS + [NODE_615])
    assert r.peer_n == 3
    assert r.assessments['effective_frame_count'].detail['peer_min'] == 35253


# ============================================ the individual quantities' contracts

def test_the_channel_b_hold_is_not_the_gate_2a_hold():
    """Spec section 5: two kinds of hold that mean different things must not collapse."""
    from lambda3_detector.gate2 import direct_structural as ds
    r = assess_reference_health(NODE_615, PEERS)
    assert hasattr(r, 'holds_channel_a')
    assert not hasattr(r, 'hold')               # no bare name to confuse with Gate 2a's
    assert ds.HOLD == 'HOLD'
    assert 'HOLD' not in (INSUFFICIENT, SUFFICIENT, NOT_ASSESSED)
    assert ds.HOLD not in QUANTITIES


def test_operating_condition_coverage_needs_both_sides():
    budget = _healthy(reference_regimes=[0, 1], current_regimes=[0, 1, 4])
    a = assess_reference_health(budget, PEERS).assessments['operating_condition_coverage']
    assert a.status == INSUFFICIENT
    assert a.detail['uncovered'] == [4]
    assert a.value == pytest.approx(2 / 3)
    # covered
    ok = _healthy(reference_regimes=[0, 1, 4], current_regimes=[0, 4])
    assert assess_reference_health(ok, PEERS).assessments[
        'operating_condition_coverage'].status == SUFFICIENT
    # one side missing
    half = _healthy(reference_regimes=[0, 1])
    assert assess_reference_health(half, PEERS).assessments[
        'operating_condition_coverage'].status == NOT_ASSESSED


def test_reference_age_is_reported_and_is_not_itself_a_verdict():
    budget = _healthy(reference_end_day=0.0, judged_start_day=100.0)
    a = assess_reference_health(budget, PEERS).assessments['reference_age']
    assert a.value == pytest.approx(100.0)
    assert a.status == INSUFFICIENT
    assert 'not itself a verdict' in a.basis
    # the threshold is a stated convention and can be moved by the caller
    a2 = assess_reference_health(budget, PEERS, Thresholds(max_age_days=365.0)
                                 ).assessments['reference_age']
    assert a2.status == SUFFICIENT


def test_distribution_stability_declines_to_divide_by_a_zero_mean():
    """An undefined coefficient of variation is NOT_ASSESSED, not a pass."""
    zero = _healthy(reference_subspan_means=[-1.0, 1.0])
    a = assess_reference_health(zero, PEERS).assessments['distribution_stability']
    assert a.status == NOT_ASSESSED
    assert 'not a pass' in a.basis
    # non-finite likewise
    nan = _healthy(reference_subspan_means=[1.0, np.nan])
    assert assess_reference_health(nan, PEERS).assessments[
        'distribution_stability'].status == NOT_ASSESSED
    # a single sub-span cannot measure stability over a span
    one = _healthy(reference_subspan_means=[5.0])
    assert assess_reference_health(one, PEERS).assessments[
        'distribution_stability'].status == NOT_ASSESSED
    # and a stable reference passes
    good = _healthy(reference_subspan_means=[10.0, 10.1, 9.9, 10.05])
    ga = assess_reference_health(good, PEERS).assessments['distribution_stability']
    assert ga.status == SUFFICIENT and ga.value < 0.25


def test_shared_versus_individual_disagreement_is_a_reference_signal():
    """The P2-A / P2-I pair. A disagreement is Channel B, not Channel A."""
    d = _healthy(shared_verdict='alarm', individual_verdict='normal')
    a = assess_reference_health(d, PEERS).assessments['shared_versus_individual']
    assert a.status == INSUFFICIENT
    assert 'not an equipment verdict' in a.basis
    s = _healthy(shared_verdict='normal', individual_verdict='normal')
    assert assess_reference_health(s, PEERS).assessments[
        'shared_versus_individual'].status == SUFFICIENT


def test_the_sensitivity_control_reports_that_it_has_not_been_run():
    a = assess_reference_health(NODE_615, PEERS).assessments[
        'volume_and_selection_sensitivity']
    assert a.status == NOT_ASSESSED
    assert 'has not been run' in a.basis
    assert 'cannot by itself establish' in a.basis
    # and when it is supplied, a moving verdict is a Channel B finding
    moved = _healthy(subsample_verdicts=['normal', 'alarm', 'normal'])
    m = assess_reference_health(moved, PEERS).assessments['volume_and_selection_sensitivity']
    assert m.status == INSUFFICIENT
    assert m.detail['distinct'] == ['alarm', 'normal']
    held = _healthy(subsample_verdicts=['alarm', 'alarm', 'alarm'])
    assert assess_reference_health(held, PEERS).assessments[
        'volume_and_selection_sensitivity'].status == SUFFICIENT


def test_a_zero_peer_budget_does_not_divide_by_zero():
    r = assess_reference_health(NODE_615, [ReferenceBudget(node='z', candidates=0)])
    a = r.assessments['effective_frame_count']
    assert np.isinf(a.value)
    assert a.status == SUFFICIENT        # not comparable downward against an empty peer


def test_the_thresholds_are_declared_as_conventions_not_calibrations():
    """Spec section 5 forbids setting them from the evaluation labels."""
    import inspect
    doc = inspect.getdoc(Thresholds)
    assert 'comparability conventions' in doc
    assert 'NOT claimed to be calibrated' in doc
    assert Thresholds().min_peer_fraction == 0.5
    assert Thresholds().min_coverage == 0.8


def test_the_module_imports_nothing_from_the_frozen_engine():
    import ast
    import pathlib
    tree = ast.parse(pathlib.Path('lambda3_detector/gate2/reference_health.py').read_text())
    mods = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            mods.append(node.module or '')
    assert mods, 'the scan found no imports at all'
    for mod in mods:
        assert mod.split('.')[0] in {'numpy', 'dataclasses', 'typing', '__future__'}, mod


# ====================== the 2-D distribution-stability path, added after merge

def test_distribution_stability_accepts_a_per_feature_matrix_and_names_the_worst():
    """A scalar per sub-span cannot say which feature moved; spec section 3 asks
    the channel to report what is responsible, so the 2-D form is preferred."""
    # cv measured: steady 0.0074, drifting 0.32778 against the 0.25 convention.
    # An earlier fixture used 130/70/115 and gave 0.2138, under the threshold --
    # it read SUFFICIENT, which was the fixture's fault, not the code's.
    means = [[10.0, 100.0], [10.1, 160.0], [9.9, 60.0], [10.05, 120.0]]
    b = _healthy(reference_subspan_means=means,
                 reference_subspan_feature_names=['steady', 'drifting'])
    a = assess_reference_health(b, PEERS).assessments['distribution_stability']
    assert a.status == INSUFFICIENT
    assert a.detail['worst_feature'] == 'drifting'
    assert a.detail['n_features'] == 2 and a.detail['n_subspans'] == 4
    assert a.detail['cv_per_feature']['steady'] < 0.02
    assert a.detail['cv_per_feature']['drifting'] == pytest.approx(0.32778, abs=5e-5)
    assert a.value == pytest.approx(a.detail['cv_per_feature']['drifting'])
    assert 'drifting' in a.basis


def test_the_scalar_path_still_works_unchanged():
    good = _healthy(reference_subspan_means=[10.0, 10.1, 9.9, 10.05])
    a = assess_reference_health(good, PEERS).assessments['distribution_stability']
    assert a.status == SUFFICIENT
    assert a.detail['n_features'] == 1
    assert a.detail['worst_feature'] == 'f0'        # unnamed, so positional


def test_a_zero_mean_feature_is_excluded_and_named_not_treated_as_stable():
    means = [[-1.0, 10.0], [1.0, 10.05], [-1.0, 9.95], [1.0, 10.0]]
    b = _healthy(reference_subspan_means=means,
                 reference_subspan_feature_names=['centred', 'steady'])
    a = assess_reference_health(b, PEERS).assessments['distribution_stability']
    assert a.detail['excluded_zero_mean'] == ['centred']
    assert 'centred' not in a.detail['cv_per_feature']
    assert a.detail['worst_feature'] == 'steady'
    assert a.status == SUFFICIENT
    assert 'excluded for a zero mean' in a.basis


def test_all_features_zero_mean_is_not_assessed_rather_than_a_pass():
    b = _healthy(reference_subspan_means=[[-1.0, -2.0], [1.0, 2.0]])
    a = assess_reference_health(b, PEERS).assessments['distribution_stability']
    assert a.status == NOT_ASSESSED
    assert 'not a pass' in a.basis


def test_mismatched_feature_names_fall_back_to_positional_rather_than_failing():
    b = _healthy(reference_subspan_means=[[1.0, 2.0], [1.1, 2.2]],
                 reference_subspan_feature_names=['only_one'])
    a = assess_reference_health(b, PEERS).assessments['distribution_stability']
    assert set(a.detail['cv_per_feature']) == {'f0', 'f1'}


def test_a_three_dimensional_input_is_refused_rather_than_flattened():
    b = _healthy(reference_subspan_means=np.zeros((2, 2, 2)) + 1.0)
    a = assess_reference_health(b, PEERS).assessments['distribution_stability']
    assert a.status == NOT_ASSESSED
    assert '3 dimensions' in a.basis
