"""C2: the P1b verification baseline guard, pinned to a commit instead of a branch.

What was wrong. The guard began with
`git rev-parse --short=7 exp/carbon-context-conditioned-nsad` under
`check=True`. That branch no longer exists on the remote, so the call exited
128, the test raised before reaching a single assertion, and it had been failing
for every commit in this repository's recent history. The exclusion PR #46 added
to its diff therefore never executed. A guard that always fails is
indistinguishable from a guard that guards nothing: nobody can tell a new
violation from the standing failure.

What is pinned now. The baseline commit id itself, which `5a09063` abbreviated,
is an ancestor of `main` and so is present in any full clone. Branch names are
mutable and deletable; a commit id reachable from a surviving ref is neither.
"""
from __future__ import annotations

import pytest

from tests.freeze_guards import _baseline_diff, _git
from tests.freeze_guards._freeze_manifest import (
    P1B_BASELINE_COMMIT,
    P1B_BASELINE_PATHS,
    P1B_BASELINE_SHORT,
    P1B_CARVE_OUTS,
)


@pytest.fixture(scope="module")
def p1b_survey():
    return _baseline_diff.survey(
        P1B_BASELINE_COMMIT,
        P1B_BASELINE_PATHS,
        carve_outs=P1B_CARVE_OUTS,
        why="P1b verification baseline",
    )


def test_the_p1b_baseline_commit_is_reachable_and_matches_its_short_form() -> None:
    resolved = _git.assert_reachable(P1B_BASELINE_COMMIT, why="P1b verification baseline")
    assert resolved == P1B_BASELINE_COMMIT
    assert resolved.startswith(P1B_BASELINE_SHORT), (
        f"the documented short id {P1B_BASELINE_SHORT} no longer abbreviates {resolved}"
    )


def test_the_p1b_baseline_stays_fetchable_from_a_surviving_ref() -> None:
    """The failure mode this guard had, turned into an assertion.

    If the baseline ever stops being an ancestor of `main`, it can be garbage
    collected and this guard goes dead again -- silently, which is the problem.
    """
    assert _git.is_ancestor(P1B_BASELINE_COMMIT, "origin/main") or _git.is_ancestor(
        P1B_BASELINE_COMMIT, "HEAD"
    ), (
        f"{P1B_BASELINE_COMMIT[:8]} is no longer an ancestor of main or HEAD; it "
        f"depends on no surviving ref and will eventually be unreachable"
    )


def test_the_guard_is_not_vacuous(p1b_survey) -> None:
    assert p1b_survey.baseline_files > 0, (
        "the P1b baseline file set is empty -- this guard would pass whatever happened"
    )


def test_existing_p1_code_and_results_are_unchanged(p1b_survey) -> None:
    assert not p1b_survey.modified, (
        f"P1b verification artifacts modified relative to {P1B_BASELINE_SHORT}: "
        f"{p1b_survey.modified}"
    )
    assert not p1b_survey.missing, (
        f"P1b verification artifacts deleted relative to {P1B_BASELINE_SHORT}: "
        f"{p1b_survey.missing}"
    )


def test_carve_outs_are_declared_and_still_needed(p1b_survey) -> None:
    """The V5.2.2 engine change is the only intended difference."""
    assert sorted(p1b_survey.carved_out) == sorted(P1B_CARVE_OUTS), (
        f"declared carve-outs {sorted(P1B_CARVE_OUTS)} do not match what the "
        f"baseline holds: {sorted(p1b_survey.carved_out)}"
    )
    for path in P1B_CARVE_OUTS:
        assert _git.worktree_digest(path) != _git.blob_digest(P1B_BASELINE_COMMIT, path), (
            f"{path} is carved out of this guard but is identical to the baseline; "
            f"remove the carve-out rather than leaving unused permission in place"
        )


def test_additions_since_the_p1b_baseline_are_reported(p1b_survey, record_property) -> None:
    record_property("added_since_p1b_baseline", ",".join(p1b_survey.added))
    record_property("p1b_baseline_files", p1b_survey.baseline_files)
