"""Auditor probe: the real Optimized route across Numba's lazy OpenMP startup.

The host is not a 9V74, so runtime_environment() is wrapped: the scalar host
facts and the *shape* of the BLAS pools are rewritten to the qualifying values,
while every pool's real num_threads and every real openmp pool are kept.  Numba
therefore genuinely adds/raises an openmp pool during the run, and
threadpool_limits() genuinely makes the BLAS pools non-qualifying.

This exercises the real `_optimized_gate1` code route, not a simulation of it.

Usage: python opt_route.py main <out.json>
       python opt_route.py child <checkpoint.npz-ish pickle> <out.json>
"""
import hashlib
import json
import os
import pickle
import subprocess
import sys

os.environ.setdefault("NUMBA_THREADING_LAYER", "omp")
os.environ.setdefault("NUMBA_NUM_THREADS", "4")
os.environ["NSAD_GATE1_PATH"] = "Optimized"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
from threadpoolctl import threadpool_limits

import lambda3_detector.gate2.execution_path as ep

_REAL_ENV = ep.runtime_environment
_BLAS_VERSIONS = sorted(ep.BLAS)


class _SK:
    __version__ = ep.VALIDATED["scikit-learn"]

    @staticmethod
    def get_config():
        return {"array_api_dispatch": False}


def _fake_env():
    env = _REAL_ENV()
    blas = [p for p in env["pools"] if p["internal_api"] != "openmp"]
    others = [p for p in env["pools"] if p["internal_api"] == "openmp"]
    if len(blas) != len(_BLAS_VERSIONS):
        raise SystemExit("probe needs exactly %d non-openmp pools, host has %d"
                         % (len(_BLAS_VERSIONS), len(blas)))
    blas = sorted(blas, key=lambda p: str(p["version"]))
    for p, v in zip(blas, _BLAS_VERSIONS):
        p["internal_api"] = "openblas"
        p["version"] = v
        p["architecture"] = "SkylakeX"
        p["threading_layer"] = "pthreads"
    env["pools"] = sorted(blas + others, key=lambda p: json.dumps(p, sort_keys=True,
                                                                 default=str))
    env["cpu"] = "AMD EPYC 9V74 80-Core Processor"
    env["libraries"] = dict(ep.VALIDATED)
    env["python"] = "3.13.18"
    env["machine"] = "x86_64"
    env["system"] = "Linux"
    env["array_api_dispatch"] = False
    return env


if os.environ.get("AUDIT_FAKE_ENV") == "1":
    ep.runtime_environment = _fake_env
    ep.sklearn = _SK()

from tests.gate2.experiments._v52_fixture import (  # noqa: E402
    chunk_schedule, fit_models, make_world, new_engine, run_streaming,
)

ARRAY_FIELDS = [
    "frame_ids", "observable_mask", "hold_mask", "normal_confirmed_mask",
    "gate1_score", "gate1_binary", "gate1_unknown_mask", "gate1_regimes",
    "gate1_severity_margin", "gate1_state",
    "stage1_ratio", "realtime_stage2_ratio", "realtime_ratio",
    "realtime_flagged", "realtime_stage2_flagged", "realtime_audit_flagged",
    "frozen_cumulative_ledger", "stabilized_regimes",
    "dominant_sensor", "dominant_sign",
    "in_candidate_episode_mask", "in_notification_hold_mask",
]


def digest(outs):
    h = hashlib.blake2b(digest_size=16)
    for o in outs:
        for f in ARRAY_FIELDS:
            a = np.ascontiguousarray(np.asarray(getattr(o, f)))
            h.update(f.encode()); h.update(str(a.dtype).encode()); h.update(a.tobytes())
        h.update(repr(list(o.operational_status)).encode())
        for d in o.emitted_notifications:
            h.update(str((d.start_frame, d.action, d.notification_frame)).encode())
    return h.hexdigest()


def omp_sizes(env):
    return sorted(p["num_threads"] for p in env["pools"]
                  if p["internal_api"] == "openmp")


def numba_up():
    from lambda3_detector.core.kernels_jit import compute_kernel_gram_matrix
    compute_kernel_gram_matrix(np.eye(8))
    from numba import threading_layer
    return threading_layer()


def stream(models, data, engine):
    _, outs, _ = run_streaming(models, data, chunk_schedule("fixed97", len(data)),
                              engine=engine)
    return outs


def child(ck_path, out_path):
    rec = {}
    layer = numba_up()                      # numba OpenMP up BEFORE the engine
    rec["threading_layer"] = layer
    with open(ck_path, "rb") as fh:
        blob = pickle.load(fh)
    train, test, _ = make_world(521, d=12)
    models = fit_models(train)
    eng = new_engine(models)
    rec["path"] = eng.execution_info["path"]
    rec["openmp_sizes"] = omp_sizes(eng.execution_info["environment"])
    try:
        eng.load_state_dict(blob["state"])
        rec["restore"] = "ok"
    except Exception as exc:
        rec["restore"] = "%s: %s" % (type(exc).__name__, exc)
    if rec["restore"] == "ok":
        rec["tail_digest"] = digest(stream(models, test[blob["split"]:], eng))
    with open(out_path, "w") as fh:
        json.dump(rec, fh, indent=1)
    print(json.dumps(rec, indent=1), flush=True)


def main(out_path):
    rec = {"errors": []}

    def check(name, cond, detail=""):
        rec[name] = bool(cond)
        if not cond:
            rec["errors"].append(name + (" :: " + detail if detail else ""))

    train, test, _ = make_world(521, d=12)
    models = fit_models(train)
    split = 400

    eng_before = new_engine(models)
    info_before = eng_before.execution_info
    rec["path_before"] = info_before["path"]
    rec["openmp_before"] = omp_sizes(info_before["environment"])
    check("optimized_before", info_before["path"] == "Optimized", info_before["reason"])

    head = digest(stream(models, test[:split], eng_before))
    rec["head_digest"] = head
    try:
        state = eng_before.get_state_dict()
        rec["checkpoint_before_numba"] = "ok"
    except Exception as exc:
        state = None
        rec["checkpoint_before_numba"] = "%s: %s" % (type(exc).__name__, exc)
    check("checkpoint_taken", state is not None, rec["checkpoint_before_numba"])

    rec["threading_layer"] = numba_up()
    check("numba_omp", rec["threading_layer"] == "omp", rec["threading_layer"])

    eng_after = new_engine(models)
    info_after = eng_after.execution_info
    rec["path_after"] = info_after["path"]
    rec["openmp_after"] = omp_sizes(info_after["environment"])
    check("openmp_pool_grew",
          max(rec["openmp_after"] or [0]) > max(rec["openmp_before"] or [0]),
          "%s -> %s" % (rec["openmp_before"], rec["openmp_after"]))
    check("optimized_after_numba_init", info_after["path"] == "Optimized",
          info_after["reason"])
    check("identity_stable_across_numba_init",
          ep.numerical_identity("Optimized", info_before["environment"])
          == ep.numerical_identity("Optimized", info_after["environment"]))

    # in-process restore into an engine built after numba init
    if state is not None:
        try:
            eng_after.load_state_dict(state)
            rec["restore_in_process"] = "ok"
        except Exception as exc:
            rec["restore_in_process"] = "%s: %s" % (type(exc).__name__, exc)
        check("restore_in_process_ok", rec["restore_in_process"] == "ok",
              rec["restore_in_process"])
        if rec["restore_in_process"] == "ok":
            rec["tail_digest_in_process"] = digest(stream(models, test[split:], eng_after))

    # reference: one engine, built after numba init, fed the SAME two chunk
    # schedules back to back without any checkpoint round trip
    eng_ref = new_engine(models)
    rec["path_ref"] = eng_ref.execution_info["path"]
    rec["head_digest_ref"] = digest(stream(models, test[:split], eng_ref))
    rec["tail_digest_ref"] = digest(stream(models, test[split:], eng_ref))
    check("head_matches_reference", rec["head_digest"] == rec["head_digest_ref"],
          "%s vs %s" % (rec["head_digest"], rec["head_digest_ref"]))
    check("restored_tail_matches_uncheckpointed_reference",
          rec.get("tail_digest_in_process") == rec["tail_digest_ref"],
          "%s vs %s" % (rec.get("tail_digest_in_process"), rec["tail_digest_ref"]))

    # BLAS itself non-qualifying -> Standard
    with threadpool_limits(limits=2, user_api="blas"):
        info_lim = new_engine(models).execution_info
    rec["path_blas_limited"] = info_lim["path"]
    rec["reason_blas_limited"] = info_lim["reason"]
    check("standard_when_blas_unqualified", info_lim["path"] == "Standard",
          info_lim["reason"])
    with threadpool_limits(limits=2, user_api="blas"):
        info_lim3 = new_engine(models).execution_info
    check("standard_when_blas_unqualified_repeat", info_lim3["path"] == "Standard")
    info_back = new_engine(models).execution_info
    rec["path_after_limits_released"] = info_back["path"]
    check("optimized_restored_after_limits", info_back["path"] == "Optimized",
          info_back["reason"])

    # separate process, numba OpenMP up before the engine is built
    if state is not None:
        ck = os.path.join(os.path.dirname(out_path), "ck.pkl")
        with open(ck, "wb") as fh:
            pickle.dump({"state": state, "split": split}, fh)
        child_out = os.path.join(os.path.dirname(out_path), "child.json")
        env = dict(os.environ, PYTHONHASHSEED="12345")
        mod = (__spec__.name if __spec__ is not None
               else "audit." + os.path.splitext(os.path.basename(__file__))[0])
        proc = subprocess.run([sys.executable, "-m", mod, "child", ck, child_out],
                              capture_output=True, text=True, env=env)
        rec["child_returncode"] = proc.returncode
        rec["child_stderr_tail"] = proc.stderr[-1500:]
        try:
            with open(child_out) as fh:
                rec["child"] = json.load(fh)
        except Exception as exc:
            rec["child"] = {"error": repr(exc)}
        c = rec.get("child", {})
        check("child_optimized", c.get("path") == "Optimized", str(c.get("path")))
        check("child_restore_ok", c.get("restore") == "ok", str(c.get("restore")))
        check("child_tail_matches_in_process",
              c.get("tail_digest") is not None
              and c.get("tail_digest") == rec.get("tail_digest_in_process"),
              "%s vs %s" % (c.get("tail_digest"), rec.get("tail_digest_in_process")))

    rec["ok"] = not rec["errors"]
    with open(out_path, "w") as fh:
        json.dump(rec, fh, indent=1, sort_keys=True)
    print(json.dumps(rec, indent=1, sort_keys=True), flush=True)
    return 0 if rec["ok"] else 1


if __name__ == "__main__":
    if sys.argv[1] == "child":
        child(sys.argv[2], sys.argv[3])
    else:
        sys.exit(main(sys.argv[2]))
