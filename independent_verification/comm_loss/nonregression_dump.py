"""Section 5: dump every observable output of both engines for the old/new comparison.

Run this file in two git worktrees (pre-patch and post-patch) with the same arguments;
the two JSON dumps are then compared field by field by `nonregression_compare.py`.
Nothing here modifies product code.
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from independent_verification.comm_loss._common import (  # noqa: E402
    FEATURES, build_cc, build_core, concat_jsonable, engine_counters, make_reference,
    run_cc, run_core, _f,
)
from independent_verification.comm_loss.streams import build_mixed  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
NOMINAL = np.array([10.0, 20.0, 5.0, 1.0])


def finite_only_stream(n: int = 1200, seed: int = 991):
    """The same shape of stream with no outage, no NaN and no protocol violation."""
    rng = np.random.default_rng(seed)
    X = rng.normal(loc=(10.0, 20.0, 5.0, 1.0), scale=(1.0, 2.0, 0.5, 0.2), size=(n, len(FEATURES)))
    X[900:] += np.array([6.0, 9.0, 3.0, 1.2])
    tags = ["tier0_idle|settled_idle" if (i // 150) % 2 == 0 else "tier1_std_batch|steady_active"
            for i in range(n)]
    fids = list(range(1, n + 1))
    ts = [10.0 * i for i in range(1, n + 1)]
    return np.ascontiguousarray(X), tags, fids, ts


def _summary(eng):
    try:
        return _f(eng.operational_summary())
    except Exception as exc:  # noqa: BLE001
        return {"unavailable": f"{type(exc).__name__}: {exc}"}


def run_case(X_ref, tags_ref, X, tags, fids, ts):
    case = {}
    for K, arm in ((1, "core_K1"), ("auto", "core_Kauto")):
        eng, _ = build_core(X_ref, K=K)
        res = run_core(eng, X, fids, ts, chunks=None)
        case[arm] = {"stream": concat_jsonable(res), "counters": engine_counters(eng),
                     "operational_summary": _summary(eng)}
    for K, arm in ((1, "phase2_K1"), ("auto", "phase2_Kauto")):
        eng, _ = build_cc(X_ref, tags_ref, K=K)
        res = run_cc(eng, X, tags, fids, ts, chunks=None)
        case[arm] = {"stream": concat_jsonable(res), "counters": engine_counters(eng),
                     "n_context_switches": int(eng.n_context_switches)}
    return case


def notify_case(X_ref):
    """Explicit outage notification followed by a finite and by a non-finite recovery row."""
    out = {}
    for label, nan_recovery in (("finite_recovery", False), ("nan_recovery", True)):
        eng, _ = build_core(X_ref, K=1)
        eng.process_chunk(NOMINAL[None, :], frame_ids=[0], timestamps=[0.0])
        note = eng.notify_comm_loss(100.0, reason="heartbeat_timeout")
        after = int(eng.n_comm_loss_events)
        row = NOMINAL.copy()
        if nan_recovery:
            row[1] = np.nan
        X2 = np.vstack([row, NOMINAL])
        r = eng.process_chunk(X2, frame_ids=[1, 2], timestamps=[100.0, 110.0])
        out[label] = {
            "notify_return": _f(note),
            "n_comm_loss_events_after_notify": after,
            "n_comm_loss_events_total": int(eng.n_comm_loss_events),
            "events_from_rows": [_f(e) for e in r.comm_loss_events],
            "operational_status": list(r.operational_status),
            "op_counts": _f(dict(eng.op_counts)),
        }
    return out


def main() -> int:
    out_path = pathlib.Path(sys.argv[1])
    X_ref, tags_ref = make_reference()
    payload = {
        "tree_head": None,
        "cases": {
            "finite_only": run_case(X_ref, tags_ref, *finite_only_stream()),
            "mixed_outage_nan": run_case(X_ref, tags_ref, *build_mixed()),
        },
        "notify_comm_loss": notify_case(X_ref),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print("wrote", out_path, out_path.stat().st_size, "bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
