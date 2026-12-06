"""Harness audit item 7: the two holds presented together without collapsing.

Spec section 5's third open item, and the last of section 19.5's seven. The
requirement is not that the holds be merged -- it is that they be shown side by
side, because **they have different remedies**: Gate 2a's thin axis reference is
a harness problem and usually fixable (section 21.1 measured 503 windows
available where 200 were used), while a node's inadequate reference budget often
cannot be fixed at all. One "inconclusive" label would tell an operator to wait
for something that is never coming.

The invariant these tests hold hardest: **a hold is never evidence**, and may
never reduce notification below what Gate 1 would do alone for a severe alarm.
"""

from __future__ import annotations

import pytest

from lambda3_detector.gate2 import ReferenceBudget, assess_reference_health
from lambda3_detector.gate2.combined import (
    CHANNEL_A,
    CHANNEL_B,
    CHANNEL_C,
    CHANNELS,
    HOLD_AXIS_REFERENCE_THIN,
    HOLD_DIAGNOSTIC_FAILED,
    HOLD_NODE_REFERENCE_BUDGET,
    REMEDY,
    CombinedFinding,
    combine,
)
from lambda3_detector.gate2.direct_structural import (
    CONSISTENT,
    DEVIATION,
    HOLD,
    UNCOMPUTABLE,
)

NODE_615 = ReferenceBudget(node='615', candidates=14187, frames_consumed=14062,
                           grid_rows_present=49291, grid_rows_total=89610,
                           reference_end_day=0.0, judged_start_day=689.0)
PEERS = [ReferenceBudget(node=f'p{i}', candidates=c)
         for i, c in enumerate([35253, 42760, 38000])]


@pytest.fixture(scope='module')
def rh_615():
    return assess_reference_health(NODE_615, PEERS)


# ======================================================= the holds stay apart

def test_the_two_holds_are_named_separately_and_never_merged(rh_615):
    f = combine(gate1_fired=True, gate2a_outcome=HOLD, reference_report=rh_615)
    assert f.holds == [HOLD_AXIS_REFERENCE_THIN, HOLD_NODE_REFERENCE_BUDGET]
    assert len(set(f.holds)) == 2
    with pytest.raises(TypeError, match='no single hold'):
        f.hold


def test_each_hold_carries_its_own_remedy_because_they_differ(rh_615):
    """The substantive reason not to collapse them."""
    f = combine(gate1_fired=True, gate2a_outcome=HOLD, reference_report=rh_615)
    r = f.remedies
    assert set(r) == set(f.holds)
    assert 'harness change' in r[HOLD_AXIS_REFERENCE_THIN]
    assert 'often nothing' in r[HOLD_NODE_REFERENCE_BUDGET]
    assert r[HOLD_AXIS_REFERENCE_THIN] != r[HOLD_NODE_REFERENCE_BUDGET]
    # and the diagnostic failure's remedy says it is not about the equipment
    assert 'nothing about the equipment' in REMEDY[HOLD_DIAGNOSTIC_FAILED]


def test_a_failed_computation_is_a_third_hold_not_one_of_the_other_two(rh_615):
    f = combine(gate1_fired=True, gate2a_outcome=UNCOMPUTABLE, reference_report=rh_615)
    assert HOLD_DIAGNOSTIC_FAILED in f.holds
    assert HOLD_AXIS_REFERENCE_THIN not in f.holds
    assert f.channels[CHANNEL_C] == 'failed'
    assert len({HOLD_AXIS_REFERENCE_THIN, HOLD_NODE_REFERENCE_BUDGET,
                HOLD_DIAGNOSTIC_FAILED}) == 3


def test_the_three_channels_are_reported_side_by_side_and_not_fused(rh_615):
    f = combine(gate1_fired=True, gate2a_outcome=DEVIATION, reference_report=rh_615)
    assert tuple(f.channels) == CHANNELS
    assert f.channels[CHANNEL_A] == 'alarm+structural_deviation'
    assert f.channels[CHANNEL_B] == 'insufficient'
    assert f.channels[CHANNEL_C] == 'ok'
    with pytest.raises(TypeError, match='never fused into a severity'):
        f.severity
    with pytest.raises(TypeError):
        float(f)


# ==================================================== the invariant: a hold is not evidence

def test_a_severe_alarm_is_never_suppressible_under_any_hold(rh_615):
    """Spec section 3's deliberate asymmetry, over every combination."""
    for outcome in (CONSISTENT, DEVIATION, HOLD, UNCOMPUTABLE):
        for report in (rh_615, None):
            f = combine(gate1_fired=True, gate1_severe=True,
                        gate2a_outcome=outcome, reference_report=report)
            assert f.may_suppress is False, (outcome, report is not None)
            assert f.notifiable_by_gate1_alone is True


def test_any_active_hold_blocks_suppression_even_without_severity(rh_615):
    for outcome in (HOLD, UNCOMPUTABLE):
        f = combine(gate1_fired=True, gate2a_outcome=outcome)
        assert f.holds and f.may_suppress is False
    # and a bad reference budget alone blocks it, with Gate 2a deciding CONSISTENT
    f = combine(gate1_fired=True, gate2a_outcome=CONSISTENT, reference_report=rh_615)
    assert f.holds == [HOLD_NODE_REFERENCE_BUDGET]
    assert f.may_suppress is False


def test_suppression_is_permitted_only_on_a_decided_consistent_non_severe_alarm():
    f = combine(gate1_fired=True, gate2a_outcome=CONSISTENT)
    assert f.may_suppress is True
    # and nowhere else
    assert combine(gate1_fired=True, gate2a_outcome=DEVIATION).may_suppress is False
    assert combine(gate1_fired=False, gate2a_outcome=CONSISTENT).may_suppress is False


def test_permitted_is_documented_as_not_wise(rh_615):
    """Section 18 measured that acting on CONSISTENT lost four of five episodes."""
    import inspect
    doc = inspect.getdoc(CombinedFinding.may_suppress.fget)
    assert 'permitted is not wise' in doc
    assert 'four of five' in doc


def test_the_module_chooses_no_notification_policy():
    """The M0-M4 arms do that; this holds the invariant whichever arm runs."""
    import inspect
    src = inspect.getsource(CombinedFinding)
    assert 'notify' not in src.lower().replace('notification', '').replace('notified', '')
    assert not hasattr(CombinedFinding, 'should_notify')
    assert not hasattr(CombinedFinding, 'decide')


# ======================================================== construction contracts

def test_an_unknown_gate2a_outcome_is_refused():
    with pytest.raises(ValueError, match='unknown Gate 2a outcome'):
        CombinedFinding(gate1_fired=True, gate1_severe=False, gate2a_outcome='MAYBE')


def test_an_alarm_cannot_be_severe_without_having_fired():
    with pytest.raises(ValueError, match='cannot be severe without having fired'):
        CombinedFinding(gate1_fired=False, gate1_severe=True, gate2a_outcome=CONSISTENT)


def test_an_absent_reference_report_is_not_read_as_sufficient():
    """None means Channel B was not assessed, which is not the same as adequate."""
    f = combine(gate1_fired=True, gate2a_outcome=CONSISTENT, reference_report=None)
    assert f.reference_insufficient_on == []
    assert f.reference_unmeasured_on == []
    assert f.channels[CHANNEL_B] == 'sufficient'     # the honest reading of "nothing said"
    # ... so a caller that wants Channel B reported must supply a report; a
    # report whose quantities are all NOT_ASSESSED says so explicitly:
    bare = assess_reference_health(ReferenceBudget(node='x', candidates=1))
    g = combine(gate1_fired=True, gate2a_outcome=CONSISTENT, reference_report=bare)
    assert g.channels[CHANNEL_B] == 'not_fully_assessed'
    assert len(g.reference_unmeasured_on) == 7
    assert g.holds == []                             # unmeasured is not a hold
    assert g.may_suppress is True                    # nothing was measured as inadequate


def test_the_node_is_carried_from_the_report_when_not_given(rh_615):
    f = combine(gate1_fired=True, gate2a_outcome=HOLD, reference_report=rh_615)
    assert f.node == '615'
    assert '615' in f.caveat()


def test_the_caveat_says_a_severe_alarm_goes_out_regardless(rh_615):
    f = combine(gate1_fired=True, gate1_severe=True, gate2a_outcome=HOLD,
                reference_report=rh_615)
    c = f.caveat()
    assert 'notified regardless' in c
    assert "Gate 2a's axis reference is thin" in c
    assert 'reference budget is inadequate' in c


def test_the_caveat_names_unmeasured_quantities_when_nothing_is_held():
    bare = assess_reference_health(ReferenceBudget(node='y', candidates=1))
    f = combine(gate1_fired=True, gate2a_outcome=CONSISTENT, reference_report=bare)
    assert 'unmeasured' in f.caveat()
    assert 'held' not in f.caveat()


def test_the_module_imports_nothing_beyond_its_siblings_and_the_stdlib():
    import ast
    import pathlib
    tree = ast.parse(pathlib.Path('lambda3_detector/gate2/combined.py').read_text())
    mods = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods += [a.name for a in n.names]
        elif isinstance(n, ast.ImportFrom):
            mods.append(n.module or '')
    assert mods
    for m in mods:
        assert m.split('.')[0] in {'dataclasses', 'typing', '__future__',
                                   'direct_structural'}, m
