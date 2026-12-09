"""Guard self-test: inject a deliberate change, require a guard to catch it.

A freeze guard that nobody tests is a guard nobody knows the reach of. The
independent quality assurance of PR #46 found two blind spots this way: a change
inside the carved-out `process_chunk` was invisible to the AST guard, and a
change anywhere in `context_conditioned_nsad/engine.py` was invisible to every
guard that was live.

Each mutation is applied in a THROW-AWAY git worktree. The audited checkout is
never modified. `expect` names the guards that must fail; `also_allowed` names
guards whose verdict is not asserted because the mutated file is outside their
declared scope.
"""
from __future__ import annotations

import json
import pathlib
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]

GUARDS: Dict[str, Sequence[str]] = {
    # The repaired and new audit infrastructure.
    "freeze_guards": (
        sys.executable, "-m", "pytest", "tests/freeze_guards", "-q", "-p", "no:cacheprovider",
    ),
    # The pre-existing guards, unchanged in reach except where repaired.
    "legacy_frozen_core": (
        sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
        "context_conditioned_nsad/tests/test_stage0_causal_schema.py::test_frozen_v521_core_is_completely_untouched",
    ),
    "legacy_p1b_baseline": (
        sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
        "context_conditioned_nsad/tests/test_p1b_tag_swap.py::test_verification_targets_and_existing_p1_are_completely_untouched",
    ),
    "v52_digest_pin": (
        sys.executable, "-c",
        "import sys; sys.path.insert(0,'.');"
        "from tests.gate2.experiments._v52_fixture import assert_pinned; assert_pinned()",
    ),
    "v521_digest_pin": (
        sys.executable, "-c",
        "import sys; sys.path.insert(0,'.');"
        "from tests.gate2.experiments._v521_fixture import assert_v521_pinned; assert_v521_pinned()",
    ),
}


@dataclass(frozen=True)
class Mutation:
    mid: str
    what: str
    path: str
    kind: str                      # replace | delete | add
    anchor: Optional[str] = None
    replacement: Optional[str] = None
    content: Optional[str] = None
    expect: Tuple[str, ...] = ()
    also_allowed: Tuple[str, ...] = ()


MUTATIONS: Tuple[Mutation, ...] = (
    Mutation(
        mid="M1",
        what="numeric constant inside a frozen mathematical class (StatefulGate1Engine)",
        path="lambda3_detector/gate2/streaming_engine.py",
        kind="replace",
        anchor="self.ll_clean_iqr = max(float(iqr), 1e-12)",
        replacement="self.ll_clean_iqr = max(float(iqr), 1e-11)",
        # legacy_p1b_baseline declares the core engine as a carve-out (PR #46
        # changed it relative to the P1b baseline), so a change INSIDE that file
        # is outside its reach by design. Three other guards cover it.
        expect=("freeze_guards", "legacy_frozen_core", "v52_digest_pin", "v521_digest_pin"),
        also_allowed=("legacy_p1b_baseline",),
    ),
    Mutation(
        mid="M2",
        what="a method of the core engine other than process_chunk (operational_summary)",
        path="lambda3_detector/gate2/streaming_engine.py",
        kind="replace",
        anchor="self.cusum.cumulative_stage2_active_fraction, 6",
        replacement="self.cusum.cumulative_stage2_active_fraction, 5",
        # legacy_p1b_baseline declares the core engine as a carve-out (PR #46
        # changed it relative to the P1b baseline), so a change INSIDE that file
        # is outside its reach by design. Three other guards cover it.
        expect=("freeze_guards", "legacy_frozen_core", "v52_digest_pin", "v521_digest_pin"),
        also_allowed=("legacy_p1b_baseline",),
    ),
    Mutation(
        mid="M3",
        what="the outage predicate inside the carved-out core process_chunk",
        path="lambda3_detector/gate2/streaming_engine.py",
        kind="replace",
        anchor="if dt > self.comm_loss_dt_threshold or id_gap > max(3,",
        replacement="if dt >= self.comm_loss_dt_threshold or id_gap > max(3,",
        # The legacy AST guard permits any process_chunk body, so it is NOT
        # expected to catch this; the digest pins and the new invariants are.
        expect=("freeze_guards", "v52_digest_pin", "v521_digest_pin"),
        also_allowed=("legacy_frozen_core", "legacy_p1b_baseline"),
    ),
    Mutation(
        mid="M4",
        what="a frozen Gate 2 module other than the engine (ortho_cusum subslack_k)",
        path="lambda3_detector/gate2/ortho_cusum.py",
        kind="replace",
        anchor="subslack_k: float = 0.25",
        replacement="subslack_k: float = 0.30",
        expect=("freeze_guards", "legacy_frozen_core", "legacy_p1b_baseline",
                "v52_digest_pin", "v521_digest_pin"),
    ),
    Mutation(
        mid="M5",
        what="a frozen phase2_embedded constant (SCALE_FLOOR_RATIO)",
        path="phase2_embedded/phase2/baseline.py",
        kind="replace",
        anchor="SCALE_FLOOR_RATIO = 0.05",
        replacement="SCALE_FLOOR_RATIO = 0.06",
        # The digest pins do not cover phase2_embedded, by design.
        expect=("freeze_guards", "legacy_frozen_core", "legacy_p1b_baseline"),
        also_allowed=("v52_digest_pin", "v521_digest_pin"),
    ),
    Mutation(
        mid="M6",
        what="the outage predicate in the Phase 2 engine -- caught by nothing before this PR",
        path="context_conditioned_nsad/engine.py",
        kind="replace",
        anchor="if dt > self.comm_loss_dt_threshold or id_gap > max(",
        replacement="if dt >= self.comm_loss_dt_threshold or id_gap > max(",
        expect=("freeze_guards",),
        also_allowed=("legacy_frozen_core", "legacy_p1b_baseline",
                      "v52_digest_pin", "v521_digest_pin"),
    ),
    Mutation(
        mid="M7",
        what="deletion of a frozen mathematical module (spatial_moment)",
        path="lambda3_detector/gate2/spatial_moment.py",
        kind="delete",
        expect=("freeze_guards", "legacy_frozen_core", "legacy_p1b_baseline",
                "v521_digest_pin"),
        also_allowed=("v52_digest_pin",),
    ),
    Mutation(
        mid="M8",
        what="a new module that shadows a frozen module's import name",
        path="lambda3_detector/core/ortho_cusum.py",
        kind="add",
        content="# shadows lambda3_detector/gate2/ortho_cusum.py\nsubslack_k = 0.30\n",
        expect=("freeze_guards",),
        also_allowed=("legacy_frozen_core", "legacy_p1b_baseline",
                      "v52_digest_pin", "v521_digest_pin"),
    ),
)


@dataclass
class GuardResult:
    name: str
    returncode: int
    detected: bool
    tail: str = ""


@dataclass
class MutationResult:
    mid: str
    what: str
    path: str
    kind: str
    applied: bool
    guards: List[GuardResult] = field(default_factory=list)
    expected: Tuple[str, ...] = ()
    missed_by_expected: List[str] = field(default_factory=list)

    @property
    def detected_by(self) -> List[str]:
        return [g.name for g in self.guards if g.detected]

    @property
    def ok(self) -> bool:
        return self.applied and not self.missed_by_expected and bool(self.detected_by)


def _apply(worktree: pathlib.Path, mutation: Mutation) -> bool:
    target = worktree / mutation.path
    if mutation.kind == "replace":
        text = target.read_text(encoding="utf-8")
        if text.count(mutation.anchor) != 1:
            return False
        target.write_text(text.replace(mutation.anchor, mutation.replacement), encoding="utf-8")
        return True
    if mutation.kind == "delete":
        if not target.exists():
            return False
        target.unlink()
        return True
    if mutation.kind == "add":
        if target.exists():
            return False
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(mutation.content, encoding="utf-8")
        return True
    raise ValueError(mutation.kind)


def _run_guards(worktree: pathlib.Path, names: Sequence[str]) -> List[GuardResult]:
    results = []
    for name in names:
        proc = subprocess.run(
            list(GUARDS[name]),
            cwd=worktree,
            capture_output=True,
            text=True,
            env={"PYTHONPATH": str(worktree), "PATH": "/usr/bin:/bin:/usr/local/bin",
                 "HOME": str(worktree), "OMP_NUM_THREADS": "1"},
        )
        tail = (proc.stdout + proc.stderr).strip().splitlines()
        results.append(
            GuardResult(
                name=name,
                returncode=proc.returncode,
                detected=proc.returncode != 0,
                tail=" | ".join(tail[-3:])[:400],
            )
        )
    return results


def run(scratch: pathlib.Path, *, mutations: Sequence[Mutation] = MUTATIONS) -> Dict[str, object]:
    """Run the suite. Requires a scratch directory; never touches the checkout."""
    scratch = pathlib.Path(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    baseline_worktree = scratch / "unmutated"
    subprocess.run(
        ["git", "-C", str(REPO_ROOT), "worktree", "add", "-q", "--detach",
         str(baseline_worktree), "HEAD"],
        check=True, capture_output=True,
    )
    try:
        baseline = _run_guards(baseline_worktree, list(GUARDS))
        live = [g.name for g in baseline if not g.detected]
        dead = [g.name for g in baseline if g.detected]
        results: List[MutationResult] = []
        for mutation in mutations:
            worktree = scratch / f"mut_{mutation.mid}"
            subprocess.run(
                ["git", "-C", str(REPO_ROOT), "worktree", "add", "-q", "--detach",
                 str(worktree), "HEAD"],
                check=True, capture_output=True,
            )
            try:
                applied = _apply(worktree, mutation)
                expected = tuple(g for g in mutation.expect if g in live)
                guards = _run_guards(worktree, list(GUARDS)) if applied else []
                detected = {g.name for g in guards if g.detected}
                results.append(
                    MutationResult(
                        mid=mutation.mid,
                        what=mutation.what,
                        path=mutation.path,
                        kind=mutation.kind,
                        applied=applied,
                        guards=guards,
                        expected=expected,
                        missed_by_expected=[g for g in expected if g not in detected],
                    )
                )
            finally:
                subprocess.run(
                    ["git", "-C", str(REPO_ROOT), "worktree", "remove", "--force", str(worktree)],
                    capture_output=True,
                )
    finally:
        subprocess.run(
            ["git", "-C", str(REPO_ROOT), "worktree", "remove", "--force", str(baseline_worktree)],
            capture_output=True,
        )
        subprocess.run(["git", "-C", str(REPO_ROOT), "worktree", "prune"], capture_output=True)
    return {
        "guards_green_on_the_unmutated_tree": live,
        "guards_already_failing_before_any_mutation": dead,
        "baseline": [vars(g) for g in baseline],
        "mutations": [
            {
                "id": r.mid,
                "what": r.what,
                "path": r.path,
                "kind": r.kind,
                "applied": r.applied,
                "expected_to_detect": list(r.expected),
                "detected_by": r.detected_by,
                "missed_by_expected": r.missed_by_expected,
                "ok": r.ok,
                "guards": [vars(g) for g in r.guards],
            }
            for r in results
        ],
        "n_mutations": len(results),
        "n_failed": sum(1 for r in results if not r.ok),
        "all_detected": all(r.ok for r in results),
    }


if __name__ == "__main__":
    out = run(pathlib.Path(sys.argv[1]))
    if len(sys.argv) > 2:
        pathlib.Path(sys.argv[2]).write_text(json.dumps(out, indent=2), encoding="utf-8")
    for m in out["mutations"]:
        status = "OK " if m["ok"] else "MISS"
        print(f"{status} {m['id']}  detected_by={','.join(m['detected_by']) or 'NONE'}"
              f"{'  MISSED=' + ','.join(m['missed_by_expected']) if m['missed_by_expected'] else ''}")
    print(f"\nguards green on unmutated tree: {out['guards_green_on_the_unmutated_tree']}")
    print(f"guards already failing:         {out['guards_already_failing_before_any_mutation']}")
    print(f"mutations: {out['n_mutations']}  failed: {out['n_failed']}")
    sys.exit(0 if out["all_detected"] else 1)
