"""Baseline-file-set comparison: the one rule every tree guard here uses.

`survey(commit, paths)` answers three separate questions that a `git diff` runs
together and cannot tell apart:

  modified  a file that existed at the baseline has different bytes, Git mode or file type
  missing   a file that existed at the baseline is gone
  added     a file exists now that did not exist at the baseline

Only the first two are freeze violations. Treating the third as one is what
makes a freeze guard fail on an unrelated feature branch, and a guard that
fails for the wrong reason gets relaxed until it guards nothing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import os
import stat
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

from tests.freeze_guards import _git

_IGNORED_DIR_PARTS = {"__pycache__", ".pytest_cache", ".ipynb_checkpoints"}


@dataclass
class Survey:
    baseline_commit: str
    baseline_files: int = 0
    modified: List[str] = field(default_factory=list)
    missing: List[str] = field(default_factory=list)
    added: List[str] = field(default_factory=list)
    carved_out: List[str] = field(default_factory=list)

    @property
    def clean(self) -> bool:
        return not self.modified and not self.missing

    def as_dict(self) -> Dict[str, object]:
        return {
            "baseline_commit": self.baseline_commit,
            "baseline_files": self.baseline_files,
            "modified": sorted(self.modified),
            "missing": sorted(self.missing),
            "added": sorted(self.added),
            "carved_out": sorted(self.carved_out),
            "clean": self.clean,
        }


def worktree_mode(path: Path) -> str:
    """Git mode for the checkout entry itself, without following symlinks."""
    mode = path.lstat().st_mode
    if stat.S_ISREG(mode):
        return "100755" if mode & stat.S_IXUSR else "100644"
    if stat.S_ISLNK(mode):
        return "120000"
    return ""


def _digest(path: Path, mode: str) -> str:
    if mode == "120000":
        return hashlib.sha256(os.fsencode(os.readlink(path))).hexdigest()[:16]
    return _git.worktree_digest(path.relative_to(_git.REPO_ROOT).as_posix())


def _live_paths(paths: Sequence[str], suffixes: Tuple[str, ...]) -> Iterable[str]:
    for spec in paths:
        root = _git.REPO_ROOT / spec
        if root.is_file():
            yield spec
            continue
        if not root.is_dir():
            continue
        for found in root.rglob("*"):
            if not found.is_file():
                continue
            if _IGNORED_DIR_PARTS & set(found.parts):
                continue
            rel = found.relative_to(_git.REPO_ROOT).as_posix()
            if suffixes and not rel.endswith(suffixes):
                continue
            yield rel


def survey(
    commit: str,
    paths: Sequence[str],
    *,
    carve_outs: Sequence[str] = (),
    suffixes: Tuple[str, ...] = (),
    why: str = "frozen baseline",
) -> Survey:
    """Compare the working tree against `commit` over the baseline's file set."""
    _git.assert_reachable(commit, why=why)
    result = Survey(baseline_commit=commit)
    baseline = {}
    for spec in paths:
        baseline.update(_git.tree_modes(commit, spec))
    if suffixes:
        baseline = {p: d for p, d in baseline.items() if p.endswith(suffixes)}
    result.baseline_files = len(baseline)
    carve = set(carve_outs)
    index = _git.index_modes(tuple(paths))
    for path, want in sorted(baseline.items()):
        if path in carve:
            result.carved_out.append(path)
            continue
        full = _git.REPO_ROOT / path
        try:
            live_mode = worktree_mode(full)
        except (FileNotFoundError, NotADirectoryError):
            result.missing.append(path)
            continue
        if (
            live_mode != want
            or index.get(path) != want
            or _digest(full, live_mode) != _git.blob_digest(commit, path)
        ):
            result.modified.append(path)
    for path in sorted(set(_live_paths(paths, suffixes))):
        if path not in baseline:
            result.added.append(path)
    return result
