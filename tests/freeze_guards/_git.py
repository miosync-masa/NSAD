"""Read-only git helpers for the freeze guards.

Every helper reads committed objects. Nothing here writes to the repository,
checks anything out, or touches the working tree.
"""
from __future__ import annotations

import functools
import hashlib
import pathlib
import subprocess
from typing import Dict, List, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


class GitLookupError(RuntimeError):
    """A git object a guard depends on cannot be reached from this clone."""


def _run(args: List[str], *, binary: bool = False):
    proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT)] + args,
        capture_output=True,
        text=not binary,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr if isinstance(proc.stderr, str) else proc.stderr.decode("utf-8", "replace")
        raise GitLookupError(
            f"`git {' '.join(args)}` failed with exit code {proc.returncode}: {err.strip()}"
        )
    return proc.stdout


def object_id(rev: str) -> str:
    """Full ID of an object without peeling it to a commit."""
    return _run(["rev-parse", "--verify", rev]).strip()


def rev_parse(rev: str) -> str:
    """Full 40-hex commit id of `rev`."""
    return _run(["rev-parse", f"{rev}^{{commit}}"]).strip()


def object_exists(rev: str) -> bool:
    try:
        rev_parse(rev)
        return True
    except GitLookupError:
        return False


def assert_reachable(commit: str, *, why: str) -> str:
    """Resolve `commit`, with a message that says how to make it reachable.

    Guards must pin commit ids, never branch names: a branch can be deleted or
    moved, and a guard that depends on one silently stops guarding. A commit id
    that is an ancestor of a surviving ref is present in any full clone.
    """
    if not object_exists(commit):
        raise GitLookupError(
            f"{why}: commit {commit} is not reachable from this clone. "
            f"A shallow clone is the usual cause -- fetch with full history "
            f"(actions/checkout with `fetch-depth: 0`). If the commit itself is "
            f"gone, the guard's baseline must be re-pinned deliberately, not "
            f"silently skipped."
        )
    return rev_parse(commit)


def is_ancestor(commit: str, of: str) -> bool:
    proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "merge-base", "--is-ancestor", commit, of],
        capture_output=True,
        check=False,
    )
    return proc.returncode == 0


@functools.lru_cache(maxsize=4096)
def read_blob(commit: str, path: str) -> bytes:
    """Bytes of `path` as committed at `commit`."""
    return _run(["show", f"{commit}:{path}"], binary=True)


def blob_digest(commit: str, path: str, *, n: int = 16) -> str:
    return hashlib.sha256(read_blob(commit, path)).hexdigest()[:n]


def worktree_digest(path: str, *, n: int = 16) -> str:
    return hashlib.sha256((REPO_ROOT / path).read_bytes()).hexdigest()[:n]


@functools.lru_cache(maxsize=256)
def tree_modes(commit: str, prefix: str) -> Dict[str, str]:
    """Git modes for the committed entries, including symlinks."""
    listing = _run(["ls-tree", "-rz", commit, "--", prefix])
    return {
        path: metadata.split()[0]
        for metadata, path in (entry.split("\t", 1) for entry in listing.split("\0") if entry)
    }


def index_modes(paths: Tuple[str, ...]) -> Dict[str, str]:
    """Modes of stage-0 entries, including mode-only staged changes."""
    listing = _run(["ls-files", "--stage", "-z", "--", *paths])
    modes = {}
    for entry in listing.split("\0"):
        if entry:
            metadata, path = entry.split("\t", 1)
            mode, _, stage = metadata.split()
            if stage == "0":
                modes[path] = mode
    return modes


@functools.lru_cache(maxsize=256)
def list_tree(commit: str, prefix: str) -> Tuple[str, ...]:
    """Paths of every blob under `prefix` as committed at `commit`."""
    out = _run(["ls-tree", "-r", "--name-only", commit, "--", prefix])
    return tuple(sorted(p for p in out.splitlines() if p))


def tree_digests(commit: str, prefix: str, *, suffix: str = "") -> Dict[str, str]:
    """{path: sha256[:16]} for every blob under `prefix` at `commit`."""
    return {
        p: blob_digest(commit, p)
        for p in list_tree(commit, prefix)
        if not suffix or p.endswith(suffix)
    }
