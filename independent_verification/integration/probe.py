"""Integration probe: P1-B public reference, P1-B causal rate preprocessing,
P1-A Phase 2 checkpointing, and all three together across process boundaries --
including a process that can only see an installed wheel.

    python independent_verification/integration/probe.py <scratch-dir> [out.json]

Every capability is surveyed before it is exercised. A capability this tree does
not provide is recorded as absent, never as verified.
"""
from __future__ import annotations

from importlib.metadata import version
import json
import os
import pathlib
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import _common as C  # noqa: E402

CHECKS: List[Dict[str, Any]] = []
EXPECTED_CHECKS = 30
NUMERICAL_DEPENDENCIES = ("numpy", "scipy", "scikit-learn", "numba", "llvmlite")


def require_route(engine):
    expected = os.environ.get("NSAD_GATE1_PATH", "Standard")
    info = engine.execution_info
    if info["path"] != expected:
        raise AssertionError(f"Expected {expected}, got {info}")
    return engine



def check(name: str, ok: bool, **detail: Any) -> bool:
    CHECKS.append({"check": name, "pass": bool(ok), **detail})
    return bool(ok)


def run_child(
    scratch: pathlib.Path,
    mode: str,
    args: Dict[str, Any],
    *,
    python: Optional[str] = None,
    sandbox: Optional[pathlib.Path] = None,
    label: str = "",
) -> Dict[str, Any]:
    """Run `_child_runner.py` as a separate OS process.

    With `sandbox`, the child sees ONLY that directory on PYTHONPATH -- the
    repository is not importable, so every package under test must come from
    the environment `python` belongs to. That is how the wheel-only restore is
    verified rather than asserted.
    """
    tag = label or mode
    work = sandbox or scratch
    work.mkdir(parents=True, exist_ok=True)
    for name in ("_common.py", "_child_runner.py"):
        shutil.copy2(HERE / name, work / name)
    args_path = work / f"{tag}_args.json"
    out_path = work / f"{tag}_out.json"
    args_path.write_text(json.dumps(args), encoding="utf-8")
    env = {
        "PATH": "/usr/bin:/bin:/usr/local/bin",
        "HOME": str(scratch),
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NSAD_GATE1_PATH": os.environ.get("NSAD_GATE1_PATH", "Standard"),
        "PYTHONPATH": str(work) if sandbox else f"{work}{os.pathsep}{ROOT}",
    }
    cwd = str(work) if sandbox else str(ROOT)
    proc = subprocess.run(
        [python or sys.executable, str(work / "_child_runner.py"), mode,
         str(args_path), str(out_path)],
        capture_output=True, text=True, cwd=cwd, env=env,
    )
    payload = None
    if proc.returncode == 0 and out_path.exists():
        payload = json.loads(out_path.read_text())
    return {
        "returncode": proc.returncode,
        "stderr": proc.stderr[-1500:],
        "payload": payload,
        "cwd": cwd,
        "pythonpath": env["PYTHONPATH"],
        "python": python or sys.executable,
    }


# ------------------------------------------------------------ T0: what exists

def survey() -> Dict[str, Any]:
    from context_conditioned_nsad.engine import ContextConditionedNSADEngine as E

    return {
        "model_builder": C.available(
            "lambda3_detector.model_builder",
            "fit_frozen_reference", "fit_context_reference", "save_reference",
            "load_reference", "ReferenceFitConfig",
        ),
        "preprocessing": C.available(
            "lambda3_detector.preprocessing",
            "CausalRateTransformer", "RateChunk", "validate_feature_names",
        ),
        "phase2_engine_methods": {
            name: hasattr(E, name)
            for name in (
                "save_checkpoint", "load_checkpoint", "get_state_dict",
                "load_state_dict", "get_identity_fingerprint", "notify_comm_loss",
                "operational_summary", "step_frame", "state_memory_bytes",
                "dynamic_state_memory_bytes",
            )
        },
    }


# ---------------------------------------- T1: public reference construction

def t1_public_reference(scratch: pathlib.Path) -> Dict[str, Any]:
    from lambda3_detector import model_builder as mb

    X_ref, tags_ref = C.make_reference()
    cfg = mb.ReferenceFitConfig(K=1, random_state=0)
    out: Dict[str, Any] = {}

    frozen = mb.fit_frozen_reference(X_ref, feature_names=C.FEATURES, config=cfg)
    context = mb.fit_context_reference(
        X_ref, tags_ref, feature_names=C.FEATURES, config=cfg, min_context_ref_frames=200
    )
    out["types"] = {"frozen": type(frozen).__name__, "context": type(context).__name__}

    for label, bundle in (("frozen", frozen), ("context", context)):
        path = scratch / f"reference_{label}.pkl"
        mb.save_reference(bundle, path)
        out[f"{label}_bytes"] = path.stat().st_size
        reloaded = mb.load_reference(path, expected_feature_names=C.FEATURES)
        check(
            f"T1.{label}.round_trips_through_disk",
            type(reloaded).__name__ == type(bundle).__name__,
            saved=type(bundle).__name__, loaded=type(reloaded).__name__,
        )
        refused, reason = False, ""
        try:
            mb.load_reference(path, expected_feature_names=("wrong", "names", "a", "b"))
        except Exception as exc:  # noqa: BLE001 - a refusal IS the result
            refused, reason = True, type(exc).__name__
        check(f"T1.{label}.refuses_a_mismatched_feature_contract", refused, exception=reason)

    # Determinism: the same reference data and config must give the same bytes.
    again = mb.fit_context_reference(
        X_ref, tags_ref, feature_names=C.FEATURES, config=cfg, min_context_ref_frames=200
    )
    path_again = scratch / "reference_context_again.pkl"
    mb.save_reference(again, path_again)
    first = run_child(scratch, "reference_stream",
                      {"reference": str(scratch / "reference_context.pkl")},
                      label="t1_first")
    second = run_child(scratch, "reference_stream",
                       {"reference": str(path_again)}, label="t1_second")
    out["child_returncodes"] = [first["returncode"], second["returncode"]]
    if first["payload"] and second["payload"]:
        diff = C.first_difference(first["payload"]["chunk"], second["payload"]["chunk"])
        check("T1.refitting_the_same_reference_is_bit_identical", diff is None,
              first_difference=diff, digest=C.digest(first["payload"]["chunk"]))
    else:
        check("T1.refitting_the_same_reference_is_bit_identical", False,
              stderr=(first["stderr"] or second["stderr"]))

    # A reference loaded in a SEPARATE process must drive the engine identically
    # to one fitted in this process.
    if first["payload"]:
        from context_conditioned_nsad.engine import ContextConditionedNSADEngine

        stream = C.counter_stream()
        engine = ContextConditionedNSADEngine(
            context, expected_sampling_interval=C.EXPECTED_DT,
            comm_loss_gap_multiplier=C.COMM_MULTIPLIER,
        )
        require_route(engine)
        here = C.chunk_to_jsonable(
            engine.process_chunk(stream["X"], stream["tags"],
                                 frame_ids=stream["frame_ids"], timestamps=stream["timestamps"])
        )
        diff = C.first_difference(here, first["payload"]["chunk"])
        check("T1.saved_reference_in_a_separate_process_matches_the_live_fit",
              diff is None, first_difference=diff)
        out["stream_digest"] = C.digest(here)
    return out


# ------------------------------------------- T2: causal rate preprocessing

def t2_causal_preprocessing(scratch: pathlib.Path) -> Dict[str, Any]:
    from lambda3_detector.preprocessing import CausalRateTransformer

    stream = C.counter_stream()
    kinds = dict(zip(C.FEATURES, C.FEATURE_KINDS))
    out: Dict[str, Any] = {}

    def make():
        return CausalRateTransformer(
            feature_kinds=kinds,
            expected_sampling_interval=C.EXPECTED_DT,
            comm_loss_gap_multiplier=C.COMM_MULTIPLIER,
        )

    def transform(schedule):
        transformer = make()
        parts = []
        start = 0
        for size in schedule:
            parts.append(C.enc(transformer.process_chunk(
                stream["X"][start:start + size],
                feature_names=C.FEATURES,
                timestamps=stream["timestamps"][start:start + size],
                frame_ids=stream["frame_ids"][start:start + size],
            )))
            start += size
        return C.concat(parts), transformer

    whole, whole_tf = transform([stream["n"]])
    out["observable_rows"] = int(sum(1 for v in whole.get("observable_mask", []) if v))
    out["comm_loss_events"] = len(whole.get("comm_loss_events", []) or [])
    out["counter_reset_rows"] = int(sum(1 for v in whole.get("counter_reset_mask", []) if v))
    check("T2.outage_is_detected_in_the_rate_layer", out["comm_loss_events"] >= 2,
          n_events=out["comm_loss_events"])
    check("T2.counter_reset_is_flagged", out["counter_reset_rows"] >= 1,
          n_resets=out["counter_reset_rows"])

    for name, schedule in C.chunkings(stream["n"], cuts=(200, 201, 300, 400, 401)).items():
        if name == "whole":
            continue
        other, _ = transform(schedule)
        diff = C.first_difference(whole, other)
        check(f"T2.split_invariance.{name}", diff is None, first_difference=diff)

    # Causality: a prefix's values must not change once later rows arrive.
    cut = 300
    prefix_only, _ = transform([cut])
    prefix_of_whole = {k: (v[:cut] if isinstance(v, list) and len(v) == stream["n"] else v)
                       for k, v in whole.items() if k != "comm_loss_events"}
    prefix_trim = {k: v for k, v in prefix_only.items() if k != "comm_loss_events"}
    diff = C.first_difference(prefix_trim, prefix_of_whole)
    check("T2.prefix_values_do_not_depend_on_later_rows", diff is None, first_difference=diff,
          note="a rate transform that used a future row would differ here")

    # State round-trip across a separate process.
    head_tf = make()
    head = C.enc(head_tf.process_chunk(
        stream["X"][:cut], feature_names=C.FEATURES,
        timestamps=stream["timestamps"][:cut], frame_ids=stream["frame_ids"][:cut],
    ))
    import pickle

    state_path = scratch / "rate_state.pkl"
    state_path.write_bytes(pickle.dumps(head_tf.get_state()))
    out["state_bytes"] = state_path.stat().st_size
    child = run_child(scratch, "rate_tail",
                      {"state": str(state_path), "cut": cut}, label="t2_tail")
    out["child_returncode"] = child["returncode"]
    if child["payload"]:
        rejoined = C.concat([head, child["payload"]["rate"]])
        diff = C.first_difference(whole, rejoined)
        check("T2.state_restored_in_a_separate_process_rejoins_bit_identically",
              diff is None, first_difference=diff, cut=cut)
    else:
        check("T2.state_restored_in_a_separate_process_rejoins_bit_identically", False,
              stderr=child["stderr"])
    return out


# --------------------------------- T3: Phase 2 engine save / restore

def t3_phase2_checkpoint(scratch: pathlib.Path) -> Dict[str, Any]:
    from lambda3_detector import model_builder as mb
    from context_conditioned_nsad.engine import ContextConditionedNSADEngine

    reference_path = scratch / "reference_context.pkl"
    bundle = mb.load_reference(reference_path, expected_feature_names=C.FEATURES)
    stream = C.counter_stream()
    out: Dict[str, Any] = {}

    def fresh():
        return require_route(ContextConditionedNSADEngine(
            bundle, expected_sampling_interval=C.EXPECTED_DT,
            comm_loss_gap_multiplier=C.COMM_MULTIPLIER,
        ))

    uninterrupted = fresh()
    reference_run = C.chunk_to_jsonable(uninterrupted.process_chunk(
        stream["X"], stream["tags"],
        frame_ids=stream["frame_ids"], timestamps=stream["timestamps"],
    ))
    out["uninterrupted_digest"] = C.digest(reference_run)

    # Cuts: immediately before an outage, and immediately after the NaN
    # recovery row -- the two places the V5.2.2 ordering matters.
    for cut in (200, 201, 400, 401):
        engine = fresh()
        head = C.chunk_to_jsonable(engine.process_chunk(
            stream["X"][:cut], stream["tags"][:cut],
            frame_ids=stream["frame_ids"][:cut], timestamps=stream["timestamps"][:cut],
        ))
        checkpoint = scratch / f"phase2_cut{cut}.ckpt"
        engine.save_checkpoint(checkpoint)
        out[f"checkpoint_bytes_cut{cut}"] = checkpoint.stat().st_size
        child = run_child(scratch, "checkpoint_tail",
                          {"checkpoint": str(checkpoint), "cut": cut},
                          label=f"t3_cut{cut}")
        if child["payload"]:
            rejoined = C.concat([head, child["payload"]["chunk"]])
            diff = C.first_difference(reference_run, rejoined)
            check(f"T3.cross_process_restore_at_{cut}_is_bit_identical", diff is None,
                  first_difference=diff)
        else:
            check(f"T3.cross_process_restore_at_{cut}_is_bit_identical", False,
                  stderr=child["stderr"])

    # get_state_dict / load_state_dict in-process round trip.
    engine = fresh()
    engine.process_chunk(
        stream["X"][:250], stream["tags"][:250],
        frame_ids=stream["frame_ids"][:250], timestamps=stream["timestamps"][:250],
    )
    state = engine.get_state_dict()
    restored = fresh()
    restored.load_state_dict(state)
    a = C.enc(engine.get_state_dict())
    b = C.enc(restored.get_state_dict())
    check("T3.state_dict_round_trip_is_bit_identical",
          C.first_difference(a, b) is None, first_difference=C.first_difference(a, b))

    # Identity: a checkpoint must refuse a bundle it was not fitted with.
    other_X, other_tags = C.make_reference(seed=987654321)
    other_bundle = mb.fit_context_reference(
        other_X, other_tags, feature_names=C.FEATURES,
        config=mb.ReferenceFitConfig(K=1, random_state=0), min_context_ref_frames=200,
    )
    refused, reason = False, ""
    try:
        ContextConditionedNSADEngine.load_checkpoint(
            scratch / "phase2_cut200.ckpt", bundle=other_bundle
        )
    except Exception as exc:  # noqa: BLE001 - a refusal IS the result
        refused, reason = True, type(exc).__name__
    check("T3.checkpoint_refuses_a_foreign_reference", refused, exception=reason)

    fingerprint = fresh().get_identity_fingerprint()
    out["identity_fingerprint_regions"] = sorted(fingerprint.keys())
    check("T3.identity_fingerprint_covers_at_least_eight_regions",
          len(fingerprint) >= 8, n_regions=len(fingerprint))
    return out


# ------------------------------ T4: restore in a wheel-only environment

def t4_wheel_only(scratch: pathlib.Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    dist = scratch / "dist"
    build = subprocess.run(
        [sys.executable, "-m", "build", "--wheel", "--outdir", str(dist)],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    out["build_returncode"] = build.returncode
    if build.returncode != 0:
        check("T4.wheel_builds", False, stderr=build.stderr[-1200:])
        return out
    wheels = sorted(dist.glob("*.whl"))
    check("T4.wheel_builds", bool(wheels), wheels=[w.name for w in wheels])
    if not wheels:
        return out
    wheel = wheels[-1]
    out["wheel"] = wheel.name
    out["wheel_bytes"] = wheel.stat().st_size

    venv = scratch / "venv"
    created = subprocess.run([sys.executable, "-m", "venv", str(venv)],
                             capture_output=True, text=True)
    if created.returncode != 0:
        check("T4.virtualenv_creates", False, stderr=created.stderr[-800:])
        return out
    python = str(venv / "bin" / "python")
    # Install the wheel WITH its declared dependencies, from the index. This is
    # the stronger test: if the distribution's dependency metadata is incomplete,
    # the import below fails and says so. Borrowing the parent interpreter's
    # site-packages is refused on purpose -- this repository is installed there
    # in editable mode, so a path entry back to it would make a wheel-only
    # result read as true while being false.
    # A checkpoint requires the same numerical dependency versions in the child.
    constraints = scratch / "numerical-constraints.txt"
    constraints.write_text("".join(f"{name}=={version(name)}\n" for name in NUMERICAL_DEPENDENCIES))
    install = subprocess.run(
        [python, "-m", "pip", "install", "-c", str(constraints), str(wheel)],
        capture_output=True, text=True,
    )
    out["install_returncode"] = install.returncode
    out["install_tail"] = (install.stdout + install.stderr).strip().splitlines()[-6:]
    check("T4.wheel_installs_with_its_declared_dependencies", install.returncode == 0,
          stderr=install.stderr[-900:])
    if install.returncode != 0:
        return out
    site = subprocess.run(
        [python, "-c", "import sysconfig;print(sysconfig.get_paths()['purelib'])"],
        capture_output=True, text=True,
    ).stdout.strip()
    out["venv_site_packages"] = site
    out["venv_top_level"] = sorted(
        entry.name for entry in pathlib.Path(site).iterdir() if not entry.name.startswith("_")
    )
    check("T4.the_projects_own_packages_are_in_the_virtualenv",
          "lambda3_detector" in out["venv_top_level"]
          and "context_conditioned_nsad" in out["venv_top_level"],
          top_level=out["venv_top_level"])
    check("T4.the_virtualenv_has_no_path_entry_back_into_the_repository",
          not any(
              str(ROOT) in f.read_text(errors="replace")
              for f in pathlib.Path(site).glob("*.pth")
          ),
          pth_files=[f.name for f in pathlib.Path(site).glob("*.pth")])

    probe = subprocess.run(
        [python, "-c",
         "import lambda3_detector, context_conditioned_nsad, "
         "lambda3_detector.model_builder, lambda3_detector.preprocessing, "
         "context_conditioned_nsad.engine as e;"
         "print(lambda3_detector.__file__);print(e.__file__)"],
        capture_output=True, text=True, cwd=str(scratch),
        env={"PATH": "/usr/bin:/bin:/usr/local/bin", "HOME": str(scratch)},
    )
    out["import_probe"] = probe.stdout.strip().splitlines()
    check("T4.every_package_needed_for_restore_is_in_the_wheel",
          probe.returncode == 0, stderr=probe.stderr[-900:])
    if probe.returncode != 0:
        return out
    check("T4.imports_resolve_outside_the_repository",
          all(str(ROOT) not in line for line in out["import_probe"]),
          resolved=out["import_probe"])

    # The real test: restore the Phase 2 checkpoint and the saved reference in a
    # process whose PYTHONPATH cannot see the repository, and require the tail
    # to rejoin the uninterrupted run bit-for-bit.
    sandbox = scratch / "wheel_sandbox"
    cut = 201
    stream = C.counter_stream()
    from lambda3_detector import model_builder as mb
    from context_conditioned_nsad.engine import ContextConditionedNSADEngine

    bundle = mb.load_reference(scratch / "reference_context.pkl",
                               expected_feature_names=C.FEATURES)
    engine = ContextConditionedNSADEngine(
        bundle, expected_sampling_interval=C.EXPECTED_DT,
        comm_loss_gap_multiplier=C.COMM_MULTIPLIER,
    )
    require_route(engine)
    head = C.chunk_to_jsonable(engine.process_chunk(
        stream["X"][:cut], stream["tags"][:cut],
        frame_ids=stream["frame_ids"][:cut], timestamps=stream["timestamps"][:cut],
    ))
    uninterrupted = ContextConditionedNSADEngine(
        bundle, expected_sampling_interval=C.EXPECTED_DT,
        comm_loss_gap_multiplier=C.COMM_MULTIPLIER,
    )
    require_route(uninterrupted)
    whole = C.chunk_to_jsonable(uninterrupted.process_chunk(
        stream["X"], stream["tags"],
        frame_ids=stream["frame_ids"], timestamps=stream["timestamps"],
    ))
    checkpoint = scratch / "wheel_cut.ckpt"
    engine.save_checkpoint(checkpoint)

    child = run_child(scratch, "checkpoint_tail",
                      {"checkpoint": str(checkpoint), "cut": cut},
                      python=python, sandbox=sandbox, label="t4_tail")
    out["wheel_child"] = {k: child[k] for k in ("returncode", "cwd", "pythonpath")}
    if child["payload"]:
        out["wheel_child_environment"] = child["payload"].get("_environment")
        rejoined = C.concat([head, child["payload"]["chunk"]])
        diff = C.first_difference(whole, rejoined)
        check("T4.cross_process_restore_from_the_wheel_alone_is_bit_identical",
              diff is None, first_difference=diff, cut=cut)
        resolved = (child["payload"].get("_environment") or {}).get("lambda3_detector_file", "")
        check("T4.the_restoring_process_could_not_see_the_repository",
              str(ROOT) not in resolved and str(ROOT) not in child["pythonpath"],
              resolved_from=resolved, pythonpath=child["pythonpath"])
    else:
        check("T4.cross_process_restore_from_the_wheel_alone_is_bit_identical", False,
              stderr=child["stderr"])

    reference_child = run_child(scratch, "reference_stream",
                                {"reference": str(scratch / "reference_context.pkl")},
                                python=python, sandbox=sandbox, label="t4_reference")
    if reference_child["payload"]:
        diff = C.first_difference(whole, reference_child["payload"]["chunk"])
        check("T4.public_reference_loads_and_runs_from_the_wheel_alone",
              diff is None, first_difference=diff)
    else:
        check("T4.public_reference_loads_and_runs_from_the_wheel_alone", False,
              stderr=reference_child["stderr"])
    return out


if __name__ == "__main__":
    scratch = pathlib.Path(sys.argv[1]).resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = {
        "tree": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                               capture_output=True, text=True).stdout.strip(),
        "survey": survey(),
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "expected_execution_path": os.environ.get("NSAD_GATE1_PATH", "Standard"),
        },
    }
    stages = (
        ("T1_public_reference", t1_public_reference),
        ("T2_causal_preprocessing", t2_causal_preprocessing),
        ("T3_phase2_checkpoint", t3_phase2_checkpoint),
        ("T4_wheel_only", t4_wheel_only),
    )
    for name, fn in stages:
        try:
            report[name] = fn(scratch)
        except Exception as exc:  # noqa: BLE001 - a stage that cannot run is a result
            report[name] = {"error": f"{type(exc).__name__}: {exc}"}
            check(f"{name}.ran", False, error=f"{type(exc).__name__}: {exc}")
    report["checks"] = CHECKS
    report["n_checks"] = len(CHECKS)
    report["n_failed"] = sum(1 for c in CHECKS if not c["pass"])
    report["accepted"] = (
        report["n_checks"] == EXPECTED_CHECKS
        and len({c["check"] for c in CHECKS}) == EXPECTED_CHECKS
        and report["n_failed"] == 0
    )
    if len(sys.argv) > 2:
        pathlib.Path(sys.argv[2]).write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
        )
    for c in CHECKS:
        print(("PASS " if c["pass"] else "FAIL ") + c["check"]
              + ("" if c["pass"] else f"   {str(c.get('first_difference') or c.get('stderr') or c.get('error'))[:200]}"))
    print(f"\nchecks={report['n_checks']} failed={report['n_failed']}")
    sys.exit(0 if report["accepted"] else 1)
