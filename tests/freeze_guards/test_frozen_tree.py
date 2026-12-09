"""Frozen-tree byte comparison over the baseline file set.

Rule: every file that existed under a frozen prefix at the baseline must still
exist and match both its bytes and Git file mode. A file that did not exist at the baseline may be
added, and is reported rather than failed.

Why adding a module is sound. A frozen module cannot import a module that did
not exist when its bytes were fixed, so a new sibling module cannot change what
a frozen module computes. The only way a new file could take effect is through
a package `__init__.py`, and every `__init__.py` under the frozen prefixes is
itself in the baseline file set and therefore byte-compared. `test_frozen_tree_
rejects_a_shadowing_addition` states that argument as a test.

Why this matters. The previous guard compared `git diff <baseline> -- <prefix>`,
which reports an added module exactly as it reports an edited one. A release
that adds a public API module would have failed the freeze guard for a reason
that has nothing to do with the freeze, and the usual way out of that is to
relax the guard -- which is how a freeze guard stops guarding.
"""
from __future__ import annotations

import pytest

from tests.freeze_guards import _baseline_diff, _git
from tests.freeze_guards._freeze_manifest import (
    V521_TREE_BASELINE,
    V521_TREE_CARVE_OUTS,
    V521_TREE_PREFIXES,
    ACTIVE_TREE_BASELINE,
    ACTIVE_TREE_PREFIXES,
)

BASELINES = {
    "v5.2.3-product": (ACTIVE_TREE_BASELINE, ACTIVE_TREE_PREFIXES, ()),
    "v5.2.1-lineage": (V521_TREE_BASELINE, V521_TREE_PREFIXES, V521_TREE_CARVE_OUTS),
}


def _survey(commit: str, prefixes, carve_outs) -> dict:
    """Delegate to the shared baseline-file-set rule, restricted to modules."""
    return _baseline_diff.survey(
        commit,
        prefixes,
        carve_outs=carve_outs,
        suffixes=(".py",),
        why="frozen-tree baseline",
    ).as_dict()


@pytest.mark.parametrize("label", sorted(BASELINES))
def test_no_frozen_file_was_modified_or_deleted(label: str) -> None:
    commit, prefixes, carve_outs = BASELINES[label]
    _git.assert_reachable(commit, why=f"{label} frozen-tree baseline")
    survey = _survey(commit, prefixes, carve_outs)
    assert survey["baseline_files"] > 0, "baseline file set is empty -- the guard would be vacuous"
    assert not survey["modified"], (
        f"{label}: frozen module bytes or file modes differ relative to {commit[:8]}: {survey['modified']}"
    )
    assert not survey["missing"], (
        f"{label}: frozen modules deleted relative to {commit[:8]}: {survey['missing']}"
    )


@pytest.mark.parametrize("label", sorted(BASELINES))
def test_additions_under_a_frozen_prefix_are_reported(label: str, record_property) -> None:
    """Additions pass, but never silently."""
    commit, prefixes, carve_outs = BASELINES[label]
    survey = _survey(commit, prefixes, carve_outs)
    record_property("added_modules", ",".join(survey["added"]))
    record_property("baseline_files", survey["baseline_files"])
    for path in survey["added"]:
        assert path.endswith(".py")


def test_frozen_tree_rejects_a_shadowing_addition() -> None:
    """A new module may not take the import name of a frozen module.

    This is the one way an addition could change frozen behaviour, so it is
    checked rather than argued.
    """
    for label, (commit, prefixes, _carve) in sorted(BASELINES.items()):
        for prefix in prefixes:
            baseline = set(_git.tree_digests(commit, prefix, suffix=".py"))
            baseline_modules = {p.rsplit("/", 1)[-1] for p in baseline}
            live = {
                p.relative_to(_git.REPO_ROOT).as_posix()
                for p in _git.REPO_ROOT.joinpath(prefix).rglob("*.py")
                if "__pycache__" not in p.parts
            }
            for path in sorted(live - baseline):
                name = path.rsplit("/", 1)[-1]
                assert name not in baseline_modules or path in baseline, (
                    f"{label}: added module {path} shadows the frozen module name {name}"
                )


@pytest.mark.parametrize("label", sorted(BASELINES))
def test_every_package_init_on_the_frozen_path_is_byte_frozen(label: str) -> None:
    """The argument above only holds while the `__init__.py` files are frozen."""
    commit, prefixes, carve_outs = BASELINES[label]
    checked = 0
    for prefix in prefixes:
        for path, want in sorted(_git.tree_digests(commit, prefix, suffix="__init__.py").items()):
            if path in carve_outs:
                continue
            assert _git.worktree_digest(path) == want, f"{label}: {path} modified"
            checked += 1
    assert checked > 0, f"{label}: no __init__.py found -- the guard would be vacuous"
