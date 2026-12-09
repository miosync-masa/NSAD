"""Auditor probe: does the numba OpenMP thread count move the numbers?

The E12 fix makes both resolve() and numerical_identity() ignore openmp pools.
numerical_identity() being stable across numba init is therefore true by
construction; what the author's own test does NOT establish is whether the
openmp pool size is numerically inert.  If it is not, the checkpoint identity
now ignores a factor that changes the output.

Usage: python -I numba_threads.py <NUMBA_NUM_THREADS> <layer> <out.json>
"""
import hashlib
import json
import os
import sys

N = sys.argv[1]
LAYER = sys.argv[2]
OUT = sys.argv[3]

os.environ["NUMBA_NUM_THREADS"] = N
os.environ["NUMBA_THREADING_LAYER"] = LAYER
# deliberately NOT constraining OMP_NUM_THREADS: that is the E12 condition
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ.setdefault("NSAD_GATE1_PATH", "Standard")

import numpy as np

from tests.gate2.experiments._v52_fixture import (
    chunk_schedule, fit_models, make_world, new_engine, run_streaming,
)
from lambda3_detector.gate2.execution_path import numerical_identity, runtime_environment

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
            h.update(f.encode())
            h.update(str(a.dtype).encode())
            h.update(a.tobytes())
        h.update(repr(list(o.operational_status)).encode())
        for r in o.retrospective_updates:
            h.update(str((r.start_valid_index, r.end_valid_index,
                          r.decision_valid_index, r.is_extra_audit)).encode())
            h.update(np.ascontiguousarray(np.asarray(r.stage2_ratio_slice)).tobytes())
            h.update(np.ascontiguousarray(np.asarray(r.subslack_flagged_slice)).tobytes())
        for d in o.emitted_notifications:
            h.update(str((d.start_frame, d.action, d.notification_frame)).encode())
    return h.hexdigest()


def main():
    train, test, truth = make_world(521, d=12)
    models = fit_models(train)

    # force the numba OpenMP runtime up before we stream, as E12 did
    from lambda3_detector.core.kernels_jit import compute_kernel_gram_matrix
    compute_kernel_gram_matrix(np.eye(8))
    try:
        from numba import threading_layer
        layer = threading_layer()
    except Exception as exc:          # pragma: no cover - diagnostic only
        layer = "unavailable: %r" % (exc,)

    eng = new_engine(models)
    info = eng.execution_info
    env = runtime_environment()
    _, outs, deliveries = run_streaming(
        models, test, chunk_schedule("fixed97", len(test)), engine=eng)

    rec = {
        "requested_numba_threads": N,
        "requested_layer": LAYER,
        "threading_layer": layer,
        "path": info["path"],
        "pools": sorted(
            (p["internal_api"], p.get("num_threads"), p.get("version"))
            for p in env["pools"]
        ),
        "openmp_sizes": sorted(
            p["num_threads"] for p in env["pools"] if p["internal_api"] == "openmp"
        ),
        "identity_digest": hashlib.blake2b(
            json.dumps(numerical_identity(info["path"], env), sort_keys=True,
                       default=str).encode(), digest_size=16).hexdigest(),
        "stream_digest": digest(outs),
        "n_deliveries": len(deliveries),
        "deliveries": deliveries,
    }
    with open(OUT, "w") as fh:
        json.dump(rec, fh, indent=1, sort_keys=True)
    print(json.dumps({k: v for k, v in rec.items() if k != "deliveries"},
                     indent=1, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
