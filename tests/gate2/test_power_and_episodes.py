"""The resolution check and the episode definition, both answered before a run.

Section 18 compared two arms on five captured episodes and judged the result
"close to anecdotal" *after* the run. That judgement is derivable in advance,
and these tests fix the derivation rather than the opinion: at a two-sided alpha
of 0.05, five or fewer discordant pairs cannot reach significance for any split
whatsoever, so no outcome of such a comparison is interpretable in either
direction.

Section 18's own conditions and numbers are unchanged. What is new is that the
same design, fed to `check_resolution` beforehand, returns STOP_UNDERPOWERED.
"""

from __future__ import annotations

import math

import pytest

from lambda3_detector.gate2.power import (
    GO,
    MIN_DISCORDANT_FOR_ALPHA_05,
    MISSING_IS_EVENT,
    MISSING_IS_NOT_EVENT,
    MISSING_IS_UNKNOWN,
    STOP_NO_EPISODES,
    STOP_UNDERPOWERED,
    check_resolution,
    independent_episodes,
    minimum_discordant,
    sign_test_two_sided,
)


# ============================================================ the derivation

def test_the_floor_of_six_is_derived_and_not_chosen():
    """Recomputed from the sign test, so the constant is never taken on trust."""
    assert minimum_discordant(0.05) == MIN_DISCORDANT_FOR_ALPHA_05 == 6
    # the arithmetic behind it, stated explicitly
    for n in range(1, 6):
        assert 2.0 * 0.5 ** n >= 0.05, n          # 1.0, 0.5, 0.25, 0.125, 0.0625
    assert 2.0 * 0.5 ** 6 == pytest.approx(0.03125)
    # and it moves with alpha rather than being pinned to one value
    assert minimum_discordant(0.10) == 5
    assert minimum_discordant(0.01) == 8
    assert minimum_discordant(1e-300, max_n=10) is None


def test_five_or_fewer_discordant_pairs_cannot_reach_significance():
    """Whichever direction they point. This is the whole argument."""
    for n in range(1, 6):
        assert sign_test_two_sided(n, 0) >= 0.05, n
        assert sign_test_two_sided(0, n) >= 0.05, n
    assert sign_test_two_sided(5, 0) == pytest.approx(0.0625)
    assert sign_test_two_sided(6, 0) == pytest.approx(0.03125)
    assert sign_test_two_sided(6, 0) < 0.05


def test_the_sign_test_is_symmetric_and_exact():
    assert sign_test_two_sided(7, 3) == sign_test_two_sided(3, 7)
    assert sign_test_two_sided(0, 0) == 1.0
    assert sign_test_two_sided(4, 4) == 1.0
    # exact against the closed form for one case
    n, k = 10, 2
    expected = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    assert sign_test_two_sided(k, n - k) == pytest.approx(expected)


def test_concordant_pairs_cannot_be_smuggled_into_the_denominator():
    """The function takes only discordant counts, so there is nowhere to put them."""
    import inspect
    assert list(inspect.signature(sign_test_two_sided).parameters) == ['n_a', 'n_b']
    with pytest.raises(ValueError):
        sign_test_two_sided(-1, 3)


# ================================================= the check, run on section 18

def test_section_18s_design_would_have_been_stopped_in_advance():
    """Its five captured episodes are below the derived floor of six.

    Section 18's numbers stand. This records that the same design, checked
    beforehand, says do not run it -- which is what section 18.2 concluded
    afterwards, now available before.
    """
    c = check_resolution({'rack30_P2-A': 5})
    assert c.decision == STOP_UNDERPOWERED
    assert not c.may_run
    assert c.n_episodes_captured == 5
    assert c.minimum_discordant_required == 6
    assert 'either direction' in c.reason
    assert 'do not run it' in c.reason


def test_a_design_at_the_floor_may_run_and_is_told_it_is_not_sufficient():
    c = check_resolution({'smd': 6})
    assert c.decision == GO and c.may_run
    assert 'Necessary, not sufficient' in c.reason     # the discordant count is post hoc


def test_no_episodes_is_its_own_decision_not_underpowered():
    c = check_resolution({'ferrara': 0})
    assert c.decision == STOP_NO_EPISODES
    assert 'nothing to compare' in c.reason
    assert c.decision != STOP_UNDERPOWERED


def test_sources_are_not_pooled_unless_pooling_is_asked_for():
    """Pooling datasets with different verification purposes answers none of them."""
    counts = {'smd': 4, 'ferrara': 4, 'synthetic': 3}
    assert check_resolution(counts).decision == STOP_UNDERPOWERED
    assert check_resolution(counts).n_episodes_captured == 4        # the largest, not the sum
    pooled = check_resolution(counts, pool_sources=True)
    assert pooled.decision == GO
    assert pooled.n_episodes_captured == 11
    assert 'explicitly requested' in pooled.reason
    assert pooled.per_source == counts                              # recorded either way


def test_the_check_reports_no_verdict_about_the_comparison():
    c = check_resolution({'x': 20})
    with pytest.raises(TypeError, match='never what the difference is'):
        c.verdict
    assert not hasattr(c, 'p_value')
    assert not hasattr(c, 'effect')


def test_a_negative_episode_count_is_refused():
    with pytest.raises(ValueError):
        check_resolution({'x': -1})


# ============================================ the episode definition, stated

LAB = [0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 1, 1, 1]


def test_no_merging_is_the_default_because_merging_is_a_modelling_choice():
    eps, st = independent_episodes(LAB)
    assert len(eps) == 3
    assert eps == [(1, 2), (5, 5), (10, 12)]
    assert st['n_runs_before_merge'] == 3 and st['n_episodes'] == 3


def test_gap_tolerance_merges_and_the_count_moves_with_it():
    """So a comparison's resolution visibly depends on the convention."""
    assert len(independent_episodes(LAB, gap_tolerance=0)[0]) == 3
    assert len(independent_episodes(LAB, gap_tolerance=2)[0]) == 2   # (1,5) and (10,12)
    assert len(independent_episodes(LAB, gap_tolerance=4)[0]) == 1   # section 17.4's choice


def test_a_missing_label_blocks_a_merge_rather_than_being_read_as_no_event():
    """'no label here' is not 'no event here'."""
    lab = [1, 1, None, None, 1, 1]
    merged, st = independent_episodes(lab, gap_tolerance=4, missing_policy=MISSING_IS_UNKNOWN)
    assert len(merged) == 2                       # the merge was forbidden
    assert st['n_merges_blocked_by_missing'] == 1
    assert st['n_missing_labels'] == 2
    assert st['n_episodes_adjacent_to_missing'] == 2


def test_the_fillna_zero_policy_is_reproducible_and_named_as_such():
    """Section 17.4 used fillna(0). Kept so it reproduces, not because it is right."""
    lab = [1, 1, None, None, 1, 1]
    merged, _ = independent_episodes(lab, gap_tolerance=4,
                                     missing_policy=MISSING_IS_NOT_EVENT)
    assert len(merged) == 1                       # fillna(0) merges straight across
    opposite, _ = independent_episodes(lab, gap_tolerance=0,
                                       missing_policy=MISSING_IS_EVENT)
    assert len(opposite) == 1                     # and so does the other extreme
    # the three policies do not agree, which is the point of stating which is used
    counts = {p: len(independent_episodes(lab, gap_tolerance=0, missing_policy=p)[0])
              for p in (MISSING_IS_NOT_EVENT, MISSING_IS_UNKNOWN, MISSING_IS_EVENT)}
    assert counts == {MISSING_IS_NOT_EVENT: 2, MISSING_IS_UNKNOWN: 2, MISSING_IS_EVENT: 1}


def test_an_unstated_or_unknown_policy_is_refused():
    with pytest.raises(ValueError, match='unknown missing_policy'):
        independent_episodes(LAB, missing_policy='whatever')
    with pytest.raises(ValueError):
        independent_episodes(LAB, gap_tolerance=-1)


def test_nan_and_none_are_both_treated_as_missing():
    for missing in (None, float('nan')):
        _, st = independent_episodes([1, missing, 1], missing_policy=MISSING_IS_UNKNOWN)
        assert st['n_missing_labels'] == 1


def test_an_all_missing_series_yields_no_episodes_and_says_so():
    eps, st = independent_episodes([None] * 10, missing_policy=MISSING_IS_UNKNOWN)
    assert eps == []
    assert st['n_missing_labels'] == 10 and st['n_episodes'] == 0


def test_the_module_reads_no_label_file_and_scores_no_detector():
    import ast
    import pathlib
    tree = ast.parse(pathlib.Path('lambda3_detector/gate2/power.py').read_text())
    imported = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            imported += [a.name for a in n.names]
        elif isinstance(n, ast.ImportFrom):
            imported.append(n.module or '')
    assert imported
    for mod in imported:
        assert mod.split('.')[0] in {'dataclasses', 'math', 'typing', '__future__'}, mod
