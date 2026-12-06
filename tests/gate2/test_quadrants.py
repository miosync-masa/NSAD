"""The Gate 1 / Gate 2a quadrants: four states that must not collapse.

Two clauses of the directive are the reason this file exists, and each is a test:

* **Q10 is not to be equated with a false positive.** Gate 1 fired on a dynamic
  axis; five of Gate 2a's seven axes cannot see frame order at all
  (`test_gate2a_axis_blindspots.py`). A disagreement between instruments with
  known, different blind spots is a candidate trigger for a further observer,
  not evidence against the first.
* **Q01 is only observable if the normal region is audited.** A pipeline that
  runs Gate 2a only on Gate-1 alarms has no information about Q01, so it must
  not report zero.
"""

from __future__ import annotations

import pytest

from lambda3_detector.gate2.direct_structural import (
    CONSISTENT,
    DEVIATION,
    HOLD,
    UNCOMPUTABLE,
)
from lambda3_detector.gate2.quadrants import (
    NON_QUADRANT,
    Q00,
    Q01,
    Q10,
    Q11,
    QUADRANTS,
    UNDECIDED,
    QuadrantTally,
    classify,
    tally,
)


def test_the_four_quadrants_are_the_four_combinations():
    assert classify(False, CONSISTENT) == Q00
    assert classify(False, DEVIATION) == Q01
    assert classify(True, CONSISTENT) == Q10
    assert classify(True, DEVIATION) == Q11
    assert len(QUADRANTS) == 4 and len(set(QUADRANTS)) == 4


def test_q10_cannot_be_read_as_a_false_positive_count():
    """The clause this module exists to enforce."""
    t = tally([(True, CONSISTENT)] * 7 + [(True, DEVIATION)], normal_region_sampled=False)
    assert t.counts[Q10] == 7
    assert t.further_observer_candidates == 7          # the name that says what it is for
    with pytest.raises(TypeError, match='not a false-positive count'):
        t.false_positives
    assert not hasattr(t, 'fp')
    assert not hasattr(t, 'precision')


def test_q01_is_none_rather_than_zero_when_the_normal_region_was_not_sampled():
    """A pipeline that only ran Gate 2a on alarms knows nothing about Q01."""
    alarms_only = tally([(True, DEVIATION), (True, CONSISTENT)],
                        normal_region_sampled=False)
    assert alarms_only.counts[Q01] == 0                # the raw count is zero
    assert alarms_only.gate2a_only is None             # but the report says "unknown"
    sampled = tally([(True, DEVIATION), (False, CONSISTENT)],
                    normal_region_sampled=True)
    assert sampled.gate2a_only == 0                    # here zero means zero


def test_claiming_no_normal_sampling_while_supplying_silent_frames_is_refused():
    with pytest.raises(ValueError, match='contradicts the data'):
        tally([(False, CONSISTENT)], normal_region_sampled=False)


def test_hold_and_uncomputable_are_not_folded_into_consistent():
    """'the reference could not decide' and 'no deviation found' are different claims."""
    for outcome in (HOLD, UNCOMPUTABLE):
        assert classify(True, outcome) == UNDECIDED
        assert classify(False, outcome) == UNDECIDED
    t = tally([(True, HOLD), (True, UNCOMPUTABLE), (True, CONSISTENT)],
              normal_region_sampled=False)
    assert t.n_undecided == 2
    assert t.counts[Q10] == 1                          # only the real CONSISTENT
    assert UNDECIDED not in QUADRANTS
    assert UNDECIDED in NON_QUADRANT


def test_an_unknown_outcome_is_refused_rather_than_bucketed():
    with pytest.raises(ValueError, match='unknown Gate 2a outcome'):
        classify(True, 'PROBABLY_FINE')


def test_a_tally_missing_a_state_is_refused_at_construction():
    with pytest.raises(ValueError, match='missing states'):
        QuadrantTally(counts={Q00: 0, Q01: 0}, normal_region_sampled=True,
                      n_gate1_fired=0, n_gate1_silent=0)


def test_a_tally_cannot_claim_no_normal_sampling_while_holding_normal_counts():
    with pytest.raises(ValueError, match='normal_region_sampled is False'):
        QuadrantTally(counts={Q00: 3, Q01: 0, Q10: 0, Q11: 0, UNDECIDED: 0},
                      normal_region_sampled=False, n_gate1_fired=0, n_gate1_silent=3)


def test_counts_add_up_and_nothing_is_dropped():
    pairs = ([(True, DEVIATION)] * 3 + [(True, CONSISTENT)] * 5
             + [(False, DEVIATION)] * 2 + [(False, CONSISTENT)] * 11
             + [(True, HOLD)] * 4)
    t = tally(pairs, normal_region_sampled=True)
    assert t.n_classified + t.n_undecided == len(pairs)
    assert t.n_gate1_fired == 12 and t.n_gate1_silent == 13
    assert t.counts == {Q11: 3, Q10: 5, Q01: 2, Q00: 11, UNDECIDED: 4}


def test_the_module_does_not_score_against_a_label():
    """Counting is all it does: no label, no suppression, no metric.

    Scanned over *identifiers and imports*, not over text. Two earlier versions
    of this test grepped the source and matched the module's own explanation of
    what it does not do -- first its docstring, then the wording of the
    `false_positives` refusal, which legitimately contains the word "label"
    because it tells the reader where scoring belongs. Explanatory prose is not
    the contract; the names and the imports are.
    """
    import ast
    import pathlib
    tree = ast.parse(pathlib.Path('lambda3_detector/gate2/quadrants.py').read_text())

    defined, imported = [], []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.append(node.name)
        elif isinstance(node, ast.arg):
            defined.append(node.arg)
        elif isinstance(node, ast.Import):
            imported += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            imported.append(node.module or '')

    assert defined and imported, 'the scan found nothing -- it is not testing anything'
    names = ' '.join(defined).lower()
    for banned in ('label', 'recall', 'auc', 'precision', 'capture', 'suppress', 'score'):
        assert banned not in names, (banned, defined)

    # and it reaches nothing beyond the standard library and its own sibling
    allowed = {'dataclasses', 'typing', '__future__', 'direct_structural', ''}
    for mod in imported:
        assert mod.split('.')[0] in allowed, mod
    assert 'direct_structural' in imported, imported     # the sibling, and only it
