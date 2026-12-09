"""Section 2: independent change-boundary audit and guard-strength mutation testing.

Re-derives, without using any committed guard, (a) that the frozen tag is unmoved,
(b) exactly which definitions of the frozen core changed, (c) that every named
mathematical component is byte-identical to `v5.2.1`, (d) what each guard and fixture
now protects, and (e) whether a deliberate change to a mathematical class, to another
method, or to the carved-out method is still detected.

Mutations are applied only inside a throw-away git worktree under the scratch
directory; the audited checkout is never modified.
"""

from __future__ import annotations

import ast
import hashlib
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

ROOT = pathlib.Path(__file__).resolve().parents[2]
FROZEN_TAG = "v5.2.1"
FROZEN_COMMIT = "24d47b395d2add8e4791f4c248a885f44d0684e7"
ENGINE_REL = "lambda3_detector/gate2/streaming_engine.py"
CHECKS = []


def chk(section, name, ok, detail=""):
    CHECKS.append({"section": section, "check": name, "pass": bool(ok), "detail": str(detail)[:500]})
    return bool(ok)


def git(*args, cwd=None, check=True):
    return subprocess.run(["git", *args], cwd=str(cwd or ROOT), capture_output=True,
                          text=True, check=check).stdout


def sha16(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()[:16]


def show(rev: str, rel: str, cwd=None) -> str:
    return subprocess.run(["git", "show", f"{rev}:{rel}"], cwd=str(cwd or ROOT),
                          capture_output=True, text=True, check=True).stdout


# ---------------------------------------------------------------- 2a tag identity
def tag_identity():
    commit = git("rev-parse", f"{FROZEN_TAG}^{{commit}}").strip()
    objtype = git("cat-file", "-t", FROZEN_TAG).strip()
    tagobj = git("rev-parse", FROZEN_TAG).strip()
    head = git("rev-parse", "origin/main").strip()
    chk("2a", f"frozen tag {FROZEN_TAG} still resolves to {FROZEN_COMMIT[:7]}",
        commit == FROZEN_COMMIT, commit)
    return {"tag": FROZEN_TAG, "tag_object_type": objtype, "tag_object": tagobj,
            "commit": commit, "expected_commit": FROZEN_COMMIT,
            "audit_target_main_head": head}


# ------------------------------------------------- 2b byte identity of frozen trees
def frozen_tree_identity():
    names = git("ls-tree", "-r", "--name-only", FROZEN_TAG, "--",
                "lambda3_detector", "phase2_embedded").split()
    py = sorted(n for n in names if n.endswith(".py"))
    changed, missing = [], []
    for rel in py:
        try:
            old = show(FROZEN_TAG, rel).encode("utf-8")
        except subprocess.CalledProcessError:
            missing.append(rel)
            continue
        new_p = ROOT / rel
        if not new_p.exists():
            missing.append(rel)
            continue
        if hashlib.sha256(old).hexdigest() != hashlib.sha256(new_p.read_bytes()).hexdigest():
            changed.append(rel)
    chk("2b", "every frozen Python module except the streaming engine is byte-identical "
              f"to {FROZEN_TAG}", changed == [ENGINE_REL], f"changed={changed}")
    chk("2b", f"no frozen Python module present at {FROZEN_TAG} has disappeared",
        missing == [], f"missing={missing}")
    return {"n_python_modules_at_tag": len(py), "changed": changed, "missing": missing,
            "engine_digest_at_tag": sha16(show(FROZEN_TAG, ENGINE_REL).encode("utf-8")),
            "engine_digest_now": sha16((ROOT / ENGINE_REL).read_bytes())}


# -------------------------------------- 2c AST-level scope of the streaming-engine change
def _segment(src_lines, node):
    dec = getattr(node, "decorator_list", []) or []
    start = dec[0].lineno if dec else node.lineno
    return "\n".join(src_lines[start - 1: node.end_lineno])


def engine_definition_scope():
    old_src = show(FROZEN_TAG, ENGINE_REL)
    new_src = (ROOT / ENGINE_REL).read_text(encoding="utf-8")
    ol, nl = old_src.splitlines(), new_src.splitlines()
    oa, na = ast.parse(old_src), ast.parse(new_src)

    def table(tree, lines):
        out = {}
        for node in tree.body:
            name = getattr(node, "name", None)
            if name is None:
                continue
            out[name] = {"segment": _segment(lines, node), "node": node}
            if isinstance(node, ast.ClassDef):
                out[name]["methods"] = {
                    getattr(m, "name", f"#{i}"): _segment(lines, m)
                    for i, m in enumerate(node.body) if getattr(m, "name", None)
                }
        return out

    ot, nt = table(oa, ol), table(na, nl)
    chk("2c", "the streaming engine's set of top-level definitions is unchanged",
        sorted(ot) == sorted(nt), f"{sorted(set(ot) ^ set(nt))}")
    changed_top, changed_methods = [], []
    for name in sorted(set(ot) & set(nt)):
        if ot[name]["segment"] != nt[name]["segment"]:
            changed_top.append(name)
            if "methods" in ot[name] and "methods" in nt[name]:
                for m in sorted(set(ot[name]["methods"]) & set(nt[name]["methods"])):
                    if ot[name]["methods"][m] != nt[name]["methods"][m]:
                        changed_methods.append(f"{name}.{m}")
                added = sorted(set(nt[name]["methods"]) - set(ot[name]["methods"]))
                removed = sorted(set(ot[name]["methods"]) - set(nt[name]["methods"]))
                if added or removed:
                    changed_methods.append(f"{name}: +{added} -{removed}")
    chk("2c", "only NSADStreamingEngine changed at top level",
        changed_top == ["NSADStreamingEngine"], f"changed_top={changed_top}")
    chk("2c", "inside NSADStreamingEngine only process_chunk changed",
        changed_methods == ["NSADStreamingEngine.process_chunk"], f"changed={changed_methods}")

    # The mathematical classes must be literally identical, not merely AST-equivalent.
    MATH_CLASSES = ("StatefulGate1Engine", "StatefulTwoStageCUSUM",
                    "StatefulEpisodeLifecycleManager", "StreamingEngineChunkResult",
                    "StreamingObserverChunkResult", "RetrospectiveSpanUpdate",
                    "_SerializedGate1Model", "CheckpointIdentityError")
    for c in MATH_CLASSES:
        chk("2c", f"{c} is byte-identical to {FROZEN_TAG}",
            c in ot and c in nt and ot[c]["segment"] == nt[c]["segment"])
    return {"changed_top_level": changed_top, "changed_methods": changed_methods,
            "math_classes_identical": {c: (ot[c]["segment"] == nt[c]["segment"])
                                       for c in MATH_CLASSES if c in ot and c in nt}}


# ---------------------------------------- 2d named mathematical components -> files
COMPONENTS = {
    "Gate 1 observers (scorers)": ["lambda3_detector/scorers"],
    "Gate 1 streaming observers": ["lambda3_detector/streaming"],
    "Gate 1 regime model & threshold calibration": ["lambda3_detector/regime"],
    "Gate 2 orthogonal CUSUM / EWMA / scout": ["lambda3_detector/gate2/ortho_cusum.py"],
    "Gate 2 combined / arms / quadrants / power / direct structural": [
        "lambda3_detector/gate2/combined.py", "lambda3_detector/gate2/arms.py",
        "lambda3_detector/gate2/quadrants.py", "lambda3_detector/gate2/power.py",
        "lambda3_detector/gate2/direct_structural.py"],
    "Spatial moment diagnosis": ["lambda3_detector/gate2/spatial_moment.py"],
    "Normal reference health": ["lambda3_detector/gate2/reference_health.py"],
    "Episode triage": ["lambda3_detector/gate2/episode_triage.py"],
    "Core numerics": ["lambda3_detector/core", "lambda3_detector/analysis"],
    "Phase 2 embedded baseline / detect / series / tags": ["phase2_embedded/phase2"],
}


def component_identity():
    out = {}
    for comp, paths in COMPONENTS.items():
        files, diffs = [], []
        for pth in paths:
            names = git("ls-tree", "-r", "--name-only", FROZEN_TAG, "--", pth).split()
            for rel in sorted(n for n in names if n.endswith(".py")):
                files.append(rel)
                old = show(FROZEN_TAG, rel).encode("utf-8")
                cur = (ROOT / rel).read_bytes()
                if hashlib.sha256(old).hexdigest() != hashlib.sha256(cur).hexdigest():
                    diffs.append(rel)
        out[comp] = {"n_files": len(files), "changed": diffs,
                     "byte_identical": diffs == []}
        chk("2d", f"{comp}: byte-identical to {FROZEN_TAG} ({len(files)} file(s))",
            diffs == [], f"changed={diffs}")
    # EWMA and scout live inside already-verified files; record where.
    for term in ("ewma", "scout"):
        hits = subprocess.run(["grep", "-ril", term, "lambda3_detector"], cwd=str(ROOT),
                              capture_output=True, text=True).stdout.split()
        out[f"files_mentioning_{term}"] = sorted(h for h in hits if h.endswith(".py"))
    return out


# ------------------------------------------------- 2e what each guard now protects
GUARDS = {
    "context_conditioned_nsad/tests/test_stage0_causal_schema.py": "frozen-core guard",
    "context_conditioned_nsad/tests/test_p1b_tag_swap.py": "P1b verification-target guard",
    "tests/gate2/experiments/_v52_fixture.py": "V5.2 oracle fixture (whole-file digest pin)",
    "tests/gate2/experiments/_v521_fixture.py": "V5.2.1 oracle fixture (whole-file digest pin)",
}
PATCH_COMMIT = "cbbd2000f0d3c0d3ca80ea41d14b496f061e14b5"


def guard_diff_audit():
    out = {}
    for rel, role in GUARDS.items():
        d = subprocess.run(["git", "diff", f"{PATCH_COMMIT}^", PATCH_COMMIT, "--", rel],
                           cwd=str(ROOT), capture_output=True, text=True, check=True).stdout
        out[rel] = {"role": role, "changed_by_patch": bool(d.strip()), "diff": d}
    # independent recomputation of the pinned digests
    cur = sha16((ROOT / ENGINE_REL).read_bytes())
    at_tag = sha16(show(FROZEN_TAG, ENGINE_REL).encode("utf-8"))
    src52 = (ROOT / "tests/gate2/experiments/_v52_fixture.py").read_text(encoding="utf-8")
    src521 = (ROOT / "tests/gate2/experiments/_v521_fixture.py").read_text(encoding="utf-8")
    out["digest_facts"] = {
        "engine_digest_now": cur,
        "engine_digest_at_v5_2_1": at_tag,
        "_v52_fixture_PINNED_pins_current_file": f"'{cur}'" in src52,
        "_v521_fixture_V521_STREAMING_DIGEST_pins_current_file": f"V521_STREAMING_DIGEST = '{cur}'" in src521,
        "v5_2_1_digest_retained_as_named_constant": f"'{at_tag}'" in src521 and f"'{at_tag}'" in src52,
        "v5_2_1_digest_asserted_anywhere": _asserted(at_tag),
    }
    chk("2e", "the whole-file digest pin still covers every byte of the streaming engine "
              "(so a further edit inside process_chunk is still caught)",
        out["digest_facts"]["_v52_fixture_PINNED_pins_current_file"]
        and out["digest_facts"]["_v521_fixture_V521_STREAMING_DIGEST_pins_current_file"])
    chk("2e", f"the true {FROZEN_TAG} digest {at_tag} is still recorded in the fixtures",
        out["digest_facts"]["v5_2_1_digest_retained_as_named_constant"])
    chk("2e", f"the true {FROZEN_TAG} digest is asserted by at least one test",
        out["digest_facts"]["v5_2_1_digest_asserted_anywhere"],
        "recorded but never asserted" if not out["digest_facts"]["v5_2_1_digest_asserted_anywhere"] else "")
    return out


def _asserted(digest16: str) -> bool:
    """True when some test compares a computed digest against this literal value."""
    hits = subprocess.run(["grep", "-rn", digest16, "--include=*.py", "."], cwd=str(ROOT),
                          capture_output=True, text=True).stdout.splitlines()
    for line in hits:
        if "FROZEN_STREAMING_DIGEST" in line and "=" in line:
            continue  # a definition, not an assertion
        if "assert" in line or "!=" in line or "==" in line:
            return True
    return False


# ------------------------------------------------------------- 2f mutation testing
MUTATIONS = [
    ("M1_math_class_constant", ENGINE_REL,
     "self.ll_clean_iqr = max(float(iqr), 1e-12)",
     "self.ll_clean_iqr = max(float(iqr), 1e-11)",
     "a numeric constant inside the StatefulGate1Engine mathematical class"),
    ("M2_other_method_of_patched_class", ENGINE_REL,
     "self.cusum.cumulative_stage2_active_fraction, 6",
     "self.cusum.cumulative_stage2_active_fraction, 5",
     "NSADStreamingEngine.operational_summary, i.e. a method other than process_chunk"),
    ("M3_carved_out_process_chunk", ENGINE_REL,
     "if dt > self.comm_loss_dt_threshold or id_gap > max(3,",
     "if dt >= self.comm_loss_dt_threshold or id_gap > max(3,",
     "the comm-loss predicate inside the carved-out NSADStreamingEngine.process_chunk"),
    ("M4_other_frozen_gate2_file", "lambda3_detector/gate2/ortho_cusum.py",
     "subslack_k: float = 0.25", "subslack_k: float = 0.30",
     "the multi-block CUSUM sub-slack constant in another frozen Gate 2 module"),
    ("M5_phase2_embedded", "phase2_embedded/phase2/baseline.py",
     "SCALE_FLOOR_RATIO = 0.05", "SCALE_FLOOR_RATIO = 0.06",
     "the Phase 2 embedded baseline scale floor"),
    ("M6_phase2_engine_process_chunk", "context_conditioned_nsad/engine.py",
     "if dt > self.comm_loss_dt_threshold or id_gap > max(",
     "if dt >= self.comm_loss_dt_threshold or id_gap > max(",
     "the comm-loss predicate inside ContextConditionedNSADEngine.process_chunk"),
]

GUARD_CMDS = {
    "frozen_core_guard": ["-m", "pytest", "-q",
                          "context_conditioned_nsad/tests/test_stage0_causal_schema.py"
                          "::test_frozen_v521_core_is_completely_untouched"],
    "p1b_target_guard": ["-m", "pytest", "-q",
                         "context_conditioned_nsad/tests/test_p1b_tag_swap.py"
                         "::test_verification_targets_and_existing_p1_are_completely_untouched"],
    "v52_digest_pin": ["-c", "import sys;sys.path.insert(0,'.');"
                             "from tests.gate2.experiments._v52_fixture import assert_pinned;"
                             "assert_pinned();print('ok')"],
    "v521_digest_pin": ["-c", "import sys;sys.path.insert(0,'.');"
                              "from tests.gate2.experiments._v521_fixture import assert_v521_pinned;"
                              "assert_v521_pinned();print('ok')"],
}


def mutation_tests(scratch: pathlib.Path):
    wt = scratch / "mutation_wt"
    if wt.exists():
        shutil.rmtree(wt, ignore_errors=True)
    git("worktree", "add", "--detach", str(wt), "origin/main", check=True)
    results = {}
    try:
        baseline = {}
        for gname, cmd in GUARD_CMDS.items():
            p = subprocess.run([sys.executable, *cmd], cwd=str(wt), capture_output=True, text=True)
            tail = (p.stdout + p.stderr)[-600:]
            baseline[gname] = {"returncode": p.returncode, "green": p.returncode == 0,
                               "tail": tail[-250:]}
            if gname == "p1b_target_guard":
                # This guard resolves a branch ref that does not exist in the canonical
                # repository, so it fails before reaching anything it is meant to check.
                dead = ("exp/carbon-context-conditioned-nsad" in tail
                        or "Needed a single revision" in tail
                        or "CalledProcessError" in tail)
                baseline[gname]["unrunnable_reason"] = (
                    "missing branch ref exp/carbon-context-conditioned-nsad" if dead else None)
                chk("2f", "baseline: the P1b target guard is UNRUNNABLE in the canonical "
                          "repository (it fails on a missing branch ref, pre-existing)",
                    p.returncode != 0 and dead, tail[-250:])
            else:
                chk("2f", f"baseline: guard '{gname}' passes on the unmutated audit target",
                    p.returncode == 0, tail[-250:])
        results["_baseline"] = baseline
        LIVE = tuple(g for g in GUARD_CMDS if baseline[g]["green"])
        results["_live_guards"] = list(LIVE)

        for mid, rel, old, new, what in MUTATIONS:
            target = wt / rel
            src = target.read_text(encoding="utf-8")
            n = src.count(old)
            if n != 1:
                results[mid] = {"file": rel, "what": what,
                                "applied": False, "reason": f"anchor occurs {n} times"}
                chk("2f", f"{mid}: mutation anchor is unique", False, f"occurrences={n}")
                continue
            target.write_text(src.replace(old, new), encoding="utf-8")
            det = {}
            for gname, cmd in GUARD_CMDS.items():
                p = subprocess.run([sys.executable, *cmd], cwd=str(wt), capture_output=True, text=True)
                det[gname] = {"returncode": p.returncode, "detected": p.returncode != 0,
                              "tail": (p.stdout + p.stderr)[-200:]}
            target.write_text(src, encoding="utf-8")
            # only guards that are green on the unmutated target can be credited
            live_det = sorted(k for k in LIVE if det[k]["detected"])
            any_det = bool(live_det)
            results[mid] = {"file": rel, "what": what, "applied": True,
                            "detected_by_live_guards": live_det,
                            "not_detected_by_live_guards": sorted(k for k in LIVE
                                                                  if not det[k]["detected"]),
                            "detail": det}
            chk("2f", f"{mid}: a deliberate change to {what} is detected by at least one "
                      f"guard that is green on the unmutated target",
                any_det, f"detected_by={live_det}")
    finally:
        subprocess.run(["git", "worktree", "remove", "--force", str(wt)],
                       cwd=str(ROOT), capture_output=True, text=True)
    return results


def main() -> int:
    scratch = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(tempfile.mkdtemp())
    scratch.mkdir(parents=True, exist_ok=True)
    payload = {
        "governance_label": "independent audit observation; mutations applied only in a throw-away "
                            "worktree, the audited checkout and every guard test left untouched",
        "tag_identity": tag_identity(),
        "frozen_tree_identity": frozen_tree_identity(),
        "engine_definition_scope": engine_definition_scope(),
        "component_identity": component_identity(),
        "guard_diff_audit": guard_diff_audit(),
        "mutation_tests": mutation_tests(scratch),
    }
    failed = [c for c in CHECKS if not c["pass"]]
    payload.update({"checks_total": len(CHECKS), "checks_failed": len(failed),
                    "failed_checks": failed, "checks": CHECKS})
    out = ROOT / "results/independent_verification/comm_loss_boundary_audit.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"checks={len(CHECKS)} failed={len(failed)}")
    for c in failed:
        print("FAIL", c["section"], c["check"], "|", c["detail"][:260])
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
