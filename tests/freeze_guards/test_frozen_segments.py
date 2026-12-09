"""C1: per-segment freeze protection, including the Phase 2 engine.

`context_conditioned_nsad/engine.py` is product code that carries the Phase 2
communication-outage decision, and before this module it was protected by
nothing: not a byte pin, not an AST comparison, not a tree diff. An audit that
changed its outage predicate from `>` to `>=` was detected by none of the three
guards that were live.

The core engine is covered here too, on its V5.2.1 lineage: every definition and
every method except the one PR #46 deliberately changed must still be the
V5.2.1 bytes. Its V5.2.2 bytes are pinned whole by `test_frozen_tree.py`, so
`process_chunk` is byte-protected as well -- just against a different baseline.
"""
from __future__ import annotations

import pytest

from tests.freeze_guards import _baseline_diff, _git, _segments
from tests.freeze_guards._freeze_manifest import SEGMENT_FROZEN


def _compare(path: str):
    commit, allowed = SEGMENT_FROZEN[path]
    _git.assert_reachable(commit, why=f"segment-freeze baseline for {path}")
    base = _git.read_blob(commit, path).decode("utf-8")
    live = (_git.REPO_ROOT / path).read_text(encoding="utf-8")
    return commit, allowed, _segments.compare(base, live)


@pytest.mark.parametrize("path", sorted(SEGMENT_FROZEN))
def test_frozen_segment_file_mode(path: str) -> None:
    commit, _ = SEGMENT_FROZEN[path]
    mode = _git.tree_modes(commit, path)[path]
    assert _git.index_modes((path,)).get(path) == mode
    assert _baseline_diff.worktree_mode(_git.REPO_ROOT / path) == mode


@pytest.mark.parametrize("path", sorted(SEGMENT_FROZEN))
def test_no_frozen_segment_was_modified(path: str) -> None:
    commit, allowed, result = _compare(path)
    assert result["n_frozen_segments"] > 0, f"{path}: no segments parsed -- guard would be vacuous"
    unexpected = [n for n in result["modified_frozen_segments"] if n not in allowed]
    assert not unexpected, (
        f"{path}: segments frozen at {commit[:8]} were modified: {unexpected}. "
        f"Declared carve-outs: {list(allowed) or 'none'}. A change here is not a "
        f"feature addition -- it alters a frozen definition and needs a "
        f"deliberate re-freeze decision, not a wider carve-out."
    )


@pytest.mark.parametrize("path", sorted(SEGMENT_FROZEN))
def test_no_frozen_segment_was_removed_or_renamed(path: str) -> None:
    commit, _allowed, result = _compare(path)
    assert not result["removed_frozen_segments"], (
        f"{path}: segments present at {commit[:8]} are gone: "
        f"{result['removed_frozen_segments']} (a rename reads as a removal here, "
        f"which is intended: a renamed frozen definition is a changed one)"
    )


@pytest.mark.parametrize("path", sorted(SEGMENT_FROZEN))
def test_no_module_level_statement_was_lost(path: str) -> None:
    """Catches a changed module-level constant; permits an added import.

    Module-level statements are compared as a multiset of source texts, so
    editing a constant removes its old text and fails, while adding an import
    leaves every baseline statement in place and passes.
    """
    commit, _allowed, result = _compare(path)
    lost = result["module_level_statements_lost"]
    assert not lost, (
        f"{path}: module-level statements frozen at {commit[:8]} were changed or "
        f"removed: {[s.splitlines()[0] for s in lost]}"
    )


@pytest.mark.parametrize("path", sorted(SEGMENT_FROZEN))
def test_declared_carve_outs_are_not_wider_than_necessary(path: str) -> None:
    """A carve-out that covers a segment nobody changed is dead permission.

    Dead permission is how a carve-out list grows until it covers the whole
    file, so an unused one is a failure here and must be removed.
    """
    commit, allowed, result = _compare(path)
    modified = set(result["modified_frozen_segments"])
    # A class whose body is unchanged but whose method changed still reports the
    # class as modified, so a class carve-out is justified by any of its methods.
    unused = [
        name
        for name in allowed
        if name not in modified and not any(m.startswith(f"{name}.") for m in modified)
    ]
    assert not unused, (
        f"{path}: carve-outs declared at {commit[:8]} but unused: {unused}. "
        f"Remove them -- an unused carve-out grants permission nobody needs."
    )


@pytest.mark.parametrize("path", sorted(SEGMENT_FROZEN))
def test_added_segments_are_reported(path: str, record_property) -> None:
    _commit, _allowed, result = _compare(path)
    record_property("added_segments", ",".join(result["added_segments"]))
    record_property("n_frozen_segments", result["n_frozen_segments"])
