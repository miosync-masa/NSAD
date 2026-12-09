"""Section 4: split invariance and checkpoint/restore equivalence around an outage.

Compares the same stream processed whole, one frame at a time, in fixed chunks, in
ragged chunks, and with cuts placed exactly before an outage and just after a
non-finite recovery row. For the frozen core it additionally checkpoints at those
boundaries and restores in a SEPARATE PROCESS. For Phase 2 it records which
recovery contract actually exists rather than assuming one.
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from independent_verification.comm_loss._common import (  # noqa: E402
    build_cc, build_core, compare_stream, concat_jsonable, digest, engine_counters,
    first_diff, make_reference, run_cc, run_core,
)
from independent_verification.comm_loss.streams import build_mixed, chunkings  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
CHECKS = []


def chk(section, name, ok, detail=""):
    CHECKS.append({"section": section, "check": name, "pass": bool(ok), "detail": str(detail)[:400]})
    return bool(ok)


def split_invariance(X_ref, tags_ref, X, tags, fids, ts):
    out = {"core": {}, "phase2": {}}
    for engine_name in ("core", "phase2"):
        base = None
        for label, chunks in chunkings().items():
            if engine_name == "core":
                eng, _ = build_core(X_ref)
                res = run_core(eng, X, fids, ts, chunks=chunks)
            else:
                eng, _ = build_cc(X_ref, tags_ref)
                res = run_cc(eng, X, tags, fids, ts, chunks=chunks)
            rec = {"stream": concat_jsonable(res), "counters": engine_counters(eng)}
            dg = digest(rec)
            out[engine_name][label] = {"digest": dg, "n_chunks": len(res),
                                       "counters": rec["counters"]}
            if label == "whole":
                base = rec
            else:
                cmp = compare_stream(base["stream"], rec["stream"])
                cmp["counters_identical"] = first_diff(base["counters"], rec["counters"]) is None
                out[engine_name][label]["comparison"] = cmp
                chk("4.1", f"{engine_name}: chunking '{label}' - discrete outputs bit-identical",
                    cmp["discrete_identical"], cmp["discrete_first_diff"] or "identical")
                chk("4.1", f"{engine_name}: chunking '{label}' - event lists identical",
                    cmp["events_identical"], cmp["events_first_diff"] or "identical")
                chk("4.1", f"{engine_name}: chunking '{label}' - operational counters identical",
                    cmp["counters_identical"])
                w = cmp["continuous_worst"]
                chk("4.1", f"{engine_name}: chunking '{label}' - continuous outputs within 1 ULP",
                    (w["ulp"] <= 1.0),
                    f"worst field={w['field']} abs={w['abs']:.3e} rel={w['rel']:.3e} ulp={w['ulp']}")
    return out


def checkpoint_restore(X_ref, X, fids, ts):
    """Core engine only: cut, save, restore in a separate process, continue."""
    results = {}
    eng_full, _ = build_core(X_ref)
    full = run_core(eng_full, X, fids, ts, chunks=None)
    full_rec = {"stream": concat_jsonable(full), "counters": engine_counters(eng_full)}

    for label, cut in (("before_outage", 200), ("after_nan_recovery_row", 202),
                       ("before_second_outage", 800), ("after_second_nan_row", 802)):
        with tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)
            eng, _ = build_core(X_ref)
            head = run_core(eng, X[:cut], fids[:cut], ts[:cut], chunks=None)
            ck = tdp / "engine.ckpt"
            dg = eng.save_checkpoint(ck)
            npz = tdp / "tail.npz"
            np.savez(npz, X=X[cut:], fids=np.asarray(fids[cut:], dtype=np.int64),
                     ts=np.asarray(ts[cut:], dtype=np.float64))
            outj = tdp / "tail.json"
            proc = subprocess.run(
                [sys.executable, str(ROOT / "independent_verification/comm_loss/_child_restore.py"),
                 str(ck), str(npz), str(outj)],
                capture_output=True, text=True, cwd=str(ROOT),
            )
            ok = proc.returncode == 0
            chk("4.2", f"core: separate-process restore at '{label}' succeeded", ok,
                (proc.stderr or "")[-300:])
            if not ok:
                results[label] = {"cut": cut, "checkpoint_sha256_prefix": dg[:16],
                                  "restore": "failed", "stderr": proc.stderr[-800:]}
                continue
            child = json.loads(outj.read_text(encoding="utf-8"))
            joined = {"stream": _join(concat_jsonable(head), child["tail"]),
                      "counters": child["counters"]}
            d = first_diff(full_rec, joined)
            chk("4.2", f"core: checkpoint/restore at '{label}' reproduces the uninterrupted stream "
                       f"bit-for-bit", d is None, d or "identical")
            results[label] = {
                "cut": cut,
                "checkpoint_sha256_prefix": dg[:16],
                "restore": "ok",
                "identical_to_uninterrupted": d is None,
                "first_difference": d,
                "child_counters": child["counters"],
            }
    results["_uninterrupted_digest"] = digest(full_rec)
    results["_uninterrupted_counters"] = full_rec["counters"]
    return results


def _join(a, b):
    out = {}
    for k, v in a.items():
        if isinstance(v, list):
            out[k] = list(v) + list(b[k])
        elif isinstance(v, dict):
            out[k] = {sk: list(sv) + list(b[k][sk]) for sk, sv in v.items()}
        else:
            out[k] = v
    return out


def phase2_recovery_contract(X_ref, tags_ref, X, tags, fids, ts):
    eng, _ = build_cc(X_ref, tags_ref)
    api = {m: hasattr(eng, m) for m in
           ("save_checkpoint", "load_checkpoint", "get_state_dict", "load_state_dict",
            "notify_comm_loss", "step_frame", "operational_summary", "flush")}
    for m, present in api.items():
        if m in ("flush",):
            continue
        chk("4.3", f"phase2: '{m}' is NOT provided (so it must not be reported as tested)",
            not present, f"present={present}")

    # Full replay from scratch must be exactly reproducible.
    e1, _ = build_cc(X_ref, tags_ref)
    r1 = {"stream": concat_jsonable(run_cc(e1, X, tags, fids, ts, chunks=None)),
          "counters": engine_counters(e1)}
    e2, _ = build_cc(X_ref, tags_ref)
    r2 = {"stream": concat_jsonable(run_cc(e2, X, tags, fids, ts, chunks=[128] * 10)),
          "counters": engine_counters(e2)}
    d = first_diff(r1, r2)
    chk("4.3", "phase2: full replay from a fresh engine is bit-identical (same epoch restored)",
        d is None, d or "identical")

    # Partial replay (a fresh engine fed only the suffix) is a NEW epoch, not a restore.
    cut = 202
    e3, _ = build_cc(X_ref, tags_ref)
    r3 = {"stream": concat_jsonable(run_cc(e3, X[cut:], tags[cut:], fids[cut:], ts[cut:], chunks=None)),
          "counters": engine_counters(e3)}
    tail_of_full = {k: (v[cut:] if isinstance(v, list) and len(v) == len(X) else v)
                    for k, v in r1["stream"].items()}
    same = first_diff(tail_of_full.get("frozen_cumulative_ledger"),
                      r3["stream"]["frozen_cumulative_ledger"]) is None
    chk("4.3", "phase2: partial replay does NOT reproduce the ledger of the full run "
               "(it starts a new epoch, as the specification states)", not same,
        "ledger identical" if same else "ledger differs, as expected")
    return {"api_surface": api,
            "full_replay_identical": d is None,
            "partial_replay_ledger_identical_to_full": same,
            "full_digest": digest(r1), "replay_digest": digest(r2),
            "partial_digest": digest(r3)}


def main() -> int:
    X_ref, tags_ref = make_reference()
    X, tags, fids, ts = build_mixed()
    payload = {
        "governance_label": "independent audit observation; no product code, default, guard test or frozen tag modified",
        "stream": {"n_frames": int(len(X)), "features": X.shape[1]},
        "split_invariance": split_invariance(X_ref, tags_ref, X, tags, fids, ts),
        "core_checkpoint_restore": checkpoint_restore(X_ref, X, fids, ts),
        "phase2_recovery_contract": phase2_recovery_contract(X_ref, tags_ref, X, tags, fids, ts),
    }
    failed = [c for c in CHECKS if not c["pass"]]
    payload.update({"checks_total": len(CHECKS), "checks_failed": len(failed),
                    "failed_checks": failed, "checks": CHECKS})
    out = ROOT / "results/independent_verification/comm_loss_split_restore.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"checks={len(CHECKS)} failed={len(failed)}")
    for c in failed:
        print("FAIL", c["section"], c["check"], "|", c["detail"][:300])
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
