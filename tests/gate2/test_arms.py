"""The M0-M4 arms: only M1 may suppress, and the three budgets stay apart."""

from __future__ import annotations

import pytest

from lambda3_detector.gate2.arms import (
    ARMS, M0, M1, M2, M3, M4, SUPPRESSING_ARMS,
    AlarmRecord, run_all_arms, run_arm,
)
from lambda3_detector.gate2.direct_structural import (
    CONSISTENT, DEVIATION, HOLD, UNCOMPUTABLE,
)
from lambda3_detector.gate2.quadrants import Q01, Q10


def recs(spec):
    """spec: list of (fired, outcome, severe)."""
    return [AlarmRecord(key=i, gate1_fired=f, gate2a_outcome=o, gate1_severe=s,
                        axes_evaluated=7)
            for i, (f, o, s) in enumerate(spec)]


def test_only_m1_can_suppress_and_m2_m4_match_m0_exactly():
    r = run_all_arms(recs([(True, CONSISTENT, False)] * 10
                          + [(True, DEVIATION, False)] * 3
                          + [(False, CONSISTENT, False)] * 50))
    assert r[M0].notified == r[M2].notified == r[M3].notified == r[M4].notified
    assert len(r[M1].notified) < len(r[M0].notified)
    for a in ARMS:
        assert (len(r[a].suppressed) > 0) is (a in SUPPRESSING_ARMS)


def test_m1_suppresses_consistent_non_severe_and_nothing_else():
    spec = [(True, CONSISTENT, False), (True, CONSISTENT, True),
            (True, DEVIATION, False), (True, HOLD, False),
            (True, UNCOMPUTABLE, False), (False, CONSISTENT, False)]
    r = run_arm(M1, recs(spec))
    assert r.suppressed == [0]
    assert r.notified == [1, 2, 3, 4]


def test_a_severe_alarm_is_notified_by_every_arm():
    for a in ARMS:
        r = run_arm(a, recs([(True, CONSISTENT, True)]))
        assert r.notified == [0], a


def test_a_hold_is_never_a_reason_to_suppress():
    for outcome in (HOLD, UNCOMPUTABLE):
        r = run_arm(M1, recs([(True, outcome, False)]))
        assert r.suppressed == [] and r.notified == [0]


def test_no_arm_notifies_a_frame_gate1_did_not_fire_on():
    r = run_all_arms(recs([(False, DEVIATION, False)] * 40))
    for a in ARMS:
        assert r[a].notified == [], a


def test_the_budgets_rise_in_the_designed_order_and_are_never_summed():
    r = run_all_arms(recs([(True, CONSISTENT, False)] * 8
                          + [(False, DEVIATION, False)] * 64))
    d = [r[a].budgets['diagnostic_invocations'] for a in (M0, M2, M3, M4)]
    assert d[0] == 0
    assert d[1] <= d[2] <= d[3]
    assert d[3] > d[1]                      # the audit really costs something
    assert r[M0].budgets['axis_evaluations'] == 0
    with pytest.raises(TypeError, match='no single cost'):
        r[M0].cost


def test_only_m4_pays_for_frames_gate1_did_not_fire_on():
    spec = [(True, DEVIATION, False)] + [(False, DEVIATION, False)] * 64
    r = run_all_arms(spec and recs(spec), audit_every=8)
    for a in (M1, M2, M3):
        assert len(r[a].gate2a_invocations) == 1, a
    assert len(r[M4].gate2a_invocations) > 1


def test_m4_escalates_q01_without_notifying_it():
    """A deviation in the normal region is a reason to look, not to alarm."""
    r = run_arm(M4, recs([(False, DEVIATION, False)] * 64), audit_every=8)
    assert r.notified == []
    assert len(r.second_observer_invocations) == 8
    assert r.quadrant_counts.get(Q01) == 8


def test_the_second_observer_fires_on_disagreement_only():
    spec = [(True, DEVIATION, False)] * 5 + [(True, CONSISTENT, False)] * 5
    r3 = run_arm(M3, recs(spec))
    # Q11 (both) is agreement; Q10 (Gate 1 alone) is not
    assert len(r3.second_observer_invocations) == 5
    assert r3.quadrant_counts.get(Q10) == 5
    for a in (M0, M1, M2):
        assert run_arm(a, recs(spec)).second_observer_invocations == []


def test_q10_is_counted_as_a_trigger_not_a_false_positive():
    import inspect
    src = inspect.getsource(run_arm)
    assert 'Q10' in src
    assert 'false' not in src.lower()


def test_an_unknown_arm_and_an_unknown_outcome_are_refused():
    with pytest.raises(ValueError, match='unknown arm'):
        run_arm('M9', [])
    with pytest.raises(ValueError, match='unknown Gate 2a outcome'):
        AlarmRecord(key=0, gate1_fired=True, gate2a_outcome='MAYBE')
    with pytest.raises(ValueError, match='cannot be severe without having fired'):
        AlarmRecord(key=0, gate1_fired=False, gate2a_outcome=CONSISTENT,
                    gate1_severe=True)


def test_the_audit_sampler_is_deterministic_and_label_free():
    spec = [(False, CONSISTENT, False)] * 100
    a = run_arm(M4, recs(spec), audit_every=10)
    b = run_arm(M4, recs(spec), audit_every=10)
    assert a.gate2a_invocations == b.gate2a_invocations
    with pytest.raises(ValueError, match='audit_every must be positive'):
        run_arm(M4, recs(spec), audit_every=0)


def test_the_module_reads_no_labels():
    import ast
    import pathlib
    src = pathlib.Path('lambda3_detector/gate2/arms.py').read_text()
    tree = ast.parse(src)
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    names |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not {'label', 'labels', 'y_true', 'ground_truth'} & names
