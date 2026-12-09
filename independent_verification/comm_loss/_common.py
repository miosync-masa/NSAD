"""Independent harness primitives for the COMM_LOSS_GAP ordering patch audit.

Written from the frozen engines' public surface only. Imports nothing from
`tests/`, nothing from `context_conditioned_nsad/experiments/`, and no committed
fixture: the artefacts under test are `lambda3_detector.gate2.streaming_engine`
and `context_conditioned_nsad.engine`.

No product code, default, guard test or frozen tag is modified by this module.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from context_conditioned_nsad.engine import (
    ContextConditionedNSADEngine,
    build_frozen_unconditioned_engine,
    fit_context_conditioned_bundle,
)

FEATURES: Tuple[str, ...] = ("f0", "f1", "f2", "f3")
EXPECTED_DT = 10.0
COMM_MULT = 3.5
COMM_THRESHOLD = EXPECTED_DT * COMM_MULT          # 35.0 s
ID_GAP_THRESHOLD = max(3, int(round(COMM_THRESHOLD / EXPECTED_DT)))  # 4 -> fires when id_gap > 4
TAG_A = "tier0_idle|settled_idle"
TAG_B = "tier1_std_batch|steady_active"


def make_reference(n: int = 900, seed: int = 20261209) -> Tuple[np.ndarray, List[str]]:
    """Deterministic finite reference telemetry and its context tags (two tags, both well populated)."""
    rng = np.random.default_rng(seed)
    d = len(FEATURES)
    half = n // 2
    a = rng.normal(loc=(10.0, 20.0, 5.0, 1.0), scale=(1.0, 2.0, 0.5, 0.2), size=(half, d))
    b = rng.normal(loc=(40.0, 55.0, 12.0, 3.0), scale=(2.0, 3.0, 1.0, 0.4), size=(n - half, d))
    X = np.vstack([a, b])
    tags = [TAG_A] * half + [TAG_B] * (n - half)
    return np.ascontiguousarray(X, dtype=np.float64), tags


def build_core(X_ref: np.ndarray, *, K=1, retro: bool = True):
    """Frozen V5.2.1 `NSADStreamingEngine` (the M0/M1 path)."""
    eng, meta = build_frozen_unconditioned_engine(
        X_ref,
        K=K,
        feature_names=FEATURES,
        expected_sampling_interval=EXPECTED_DT,
        comm_loss_gap_multiplier=COMM_MULT,
        random_state=0,
        seed_lookback=False,
        enable_retrospective_v51_triage=retro,
    )
    return eng, meta


def build_cc(X_ref: np.ndarray, tags_ref: Sequence[str], *, K=1, retro: bool = True):
    """Phase 2 `ContextConditionedNSADEngine` (the M2/M3 path)."""
    bundle = fit_context_conditioned_bundle(
        X_ref,
        tags_ref,
        arm_name="audit",
        K_per_context=K,
        feature_names=FEATURES,
        min_context_ref_frames=200,
        random_state=0,
    )
    eng = ContextConditionedNSADEngine(
        bundle,
        expected_sampling_interval=EXPECTED_DT,
        comm_loss_gap_multiplier=COMM_MULT,
        enable_retrospective_v51_triage=retro,
    )
    return eng, bundle


def run_core(eng, X, fids, ts, *, chunks: Optional[Sequence[int]] = None):
    return _run(eng, X, None, fids, ts, chunks)


def run_cc(eng, X, tags, fids, ts, *, chunks: Optional[Sequence[int]] = None):
    return _run(eng, X, tags, fids, ts, chunks)


def _run(eng, X, tags, fids, ts, chunks):
    X = np.asarray(X, dtype=np.float64)
    n = len(X)
    bounds = _bounds(n, chunks)
    out = []
    for lo, hi in bounds:
        if tags is None:
            r = eng.process_chunk(X[lo:hi], frame_ids=list(fids[lo:hi]), timestamps=list(ts[lo:hi]))
        else:
            r = eng.process_chunk(
                X[lo:hi], list(tags[lo:hi]), frame_ids=list(fids[lo:hi]), timestamps=list(ts[lo:hi])
            )
        out.append(r)
    return out


def _bounds(n: int, chunks: Optional[Sequence[int]]) -> List[Tuple[int, int]]:
    if chunks is None:
        return [(0, n)]
    bounds, pos = [], 0
    for c in chunks:
        if pos >= n:
            break
        hi = min(n, pos + int(c))
        bounds.append((pos, hi))
        pos = hi
    if pos < n:
        bounds.append((pos, n))
    return bounds


ARRAY_FIELDS = (
    "frame_ids", "timestamps", "observable_mask", "hold_mask", "normal_confirmed_mask",
    "gate1_score", "gate1_binary", "gate1_unknown_mask", "gate1_regimes",
    "gate1_severity_margin", "gate1_state",
    "stage1_ratio", "realtime_stage2_ratio", "realtime_ratio",
    "realtime_flagged", "realtime_stage2_flagged", "realtime_audit_flagged",
    "frozen_cumulative_ledger", "stabilized_regimes", "dominant_sensor", "dominant_sign",
    "in_candidate_episode_mask", "in_notification_hold_mask",
)


def _f(x):
    """Lossless, order-stable JSON encoding of a scalar (bit-exact for floats via hex)."""
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        v = float(x)
        return {"nan": "NaN", "inf": "+Inf", "-inf": "-Inf"}.get(
            "nan" if math.isnan(v) else ("inf" if v == math.inf else ("-inf" if v == -math.inf else "")),
            v.hex(),
        )
    if isinstance(x, (str, type(None))):
        return x
    if isinstance(x, (list, tuple)):
        return [_f(v) for v in x]
    if isinstance(x, dict):
        return {str(k): _f(v) for k, v in sorted(x.items(), key=lambda kv: str(kv[0]))}
    if isinstance(x, np.ndarray):
        return [_f(v) for v in x.tolist()]
    return repr(x)


def _rec(obj, keys):
    return {k: _f(getattr(obj, k, None)) for k in keys}


EPISODE_KEYS = ("episode_id", "start_frame", "end_frame", "n_frames", "regime", "dominant_sensor",
                "dominant_sign", "diagnosis", "peak_ratio", "mean_ratio", "fired_names")
DECISION_KEYS = ("episode_id", "decision", "action", "reason", "frame", "notify", "severity")
RETRO_KEYS = ("start_frame", "end_frame", "flagged", "ratio")


def result_to_jsonable(r) -> Dict[str, object]:
    """Every observable field of one chunk result, losslessly."""
    d: Dict[str, object] = {"operational_status": list(r.operational_status)}
    for k in ARRAY_FIELDS:
        v = getattr(r, k)
        d[k] = _f(np.asarray(v))
    d["gate1_per_scorer"] = {k: _f(np.asarray(v)) for k, v in sorted(r.gate1_per_scorer.items())}
    d["comm_loss_events"] = [_f(e) for e in r.comm_loss_events]
    d["diagnosed_episodes"] = [_rec(e, EPISODE_KEYS) for e in r.diagnosed_episodes]
    d["lifecycle_decisions"] = [_rec(e, DECISION_KEYS) for e in r.lifecycle_decisions]
    d["emitted_notifications"] = [_rec(e, DECISION_KEYS) for e in r.emitted_notifications]
    d["retrospective_updates"] = [_rec(e, RETRO_KEYS) for e in r.retrospective_updates]
    d["retrospective_v51_episodes"] = [_rec(e, EPISODE_KEYS) for e in r.retrospective_v51_episodes]
    d["retrospective_v51_decisions"] = [_rec(e, DECISION_KEYS) for e in r.retrospective_v51_decisions]
    return d


def concat_jsonable(results) -> Dict[str, object]:
    """Flatten a chunk sequence into one stream-level record, so chunking cannot hide behind boundaries."""
    out: Dict[str, object] = {k: [] for k in ("operational_status",) + ARRAY_FIELDS}
    out["gate1_per_scorer"] = {}
    for k in ("comm_loss_events", "diagnosed_episodes", "lifecycle_decisions",
              "emitted_notifications", "retrospective_updates",
              "retrospective_v51_episodes", "retrospective_v51_decisions"):
        out[k] = []
    for r in results:
        j = result_to_jsonable(r)
        for k in ("operational_status",) + ARRAY_FIELDS:
            out[k].extend(j[k])
        for sk, sv in j["gate1_per_scorer"].items():
            out["gate1_per_scorer"].setdefault(sk, []).extend(sv)
        for k in ("comm_loss_events", "diagnosed_episodes", "lifecycle_decisions",
                  "emitted_notifications", "retrospective_updates",
                  "retrospective_v51_episodes", "retrospective_v51_decisions"):
            out[k].extend(j[k])
    return out


def engine_counters(eng) -> Dict[str, object]:
    return _f({
        "op_counts": dict(eng.op_counts),
        "n_comm_loss_events": int(eng.n_comm_loss_events),
        "last_frame_id": eng._last_frame_id,
        "last_timestamp": eng._last_timestamp,
        "auto_seq_counter": int(eng._auto_seq_counter),
        "reference_sufficient": bool(eng.reference_sufficient),
    })


def canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest(obj) -> str:
    return hashlib.sha256(canon(obj).encode("utf-8")).hexdigest()


def first_diff(a, b, path="") -> Optional[str]:
    """Path of the first structural difference, or None when a and b are identical."""
    if type(a) is not type(b):
        return f"{path}: type {type(a).__name__} != {type(b).__name__}"
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                return f"{path}/{k}: present in only one side"
            sub = first_diff(a[k], b[k], f"{path}/{k}")
            if sub:
                return sub
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path}: length {len(a)} != {len(b)}"
        for i, (u, v) in enumerate(zip(a, b)):
            sub = first_diff(u, v, f"{path}[{i}]")
            if sub:
                return sub
        return None
    return None if a == b else f"{path}: {a!r} != {b!r}"


# --- discrete / continuous classification for invariance comparisons -------------

DISCRETE_FIELDS = (
    "operational_status", "frame_ids", "observable_mask", "hold_mask", "normal_confirmed_mask",
    "gate1_binary", "gate1_unknown_mask", "gate1_regimes", "gate1_state",
    "realtime_flagged", "realtime_stage2_flagged", "realtime_audit_flagged",
    "stabilized_regimes", "dominant_sensor", "dominant_sign",
    "in_candidate_episode_mask", "in_notification_hold_mask",
)
CONTINUOUS_FIELDS = (
    "timestamps", "gate1_score", "gate1_severity_margin",
    "stage1_ratio", "realtime_stage2_ratio", "realtime_ratio", "frozen_cumulative_ledger",
)
EVENT_LISTS = (
    "comm_loss_events", "diagnosed_episodes", "lifecycle_decisions", "emitted_notifications",
    "retrospective_updates", "retrospective_v51_episodes", "retrospective_v51_decisions",
)


def _unhex(v):
    if isinstance(v, str):
        if v in ("NaN", "+Inf", "-Inf"):
            return {"NaN": math.nan, "+Inf": math.inf, "-Inf": -math.inf}[v]
        try:
            return float.fromhex(v)
        except ValueError:
            return None
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    return None


def _ulp_gap(x: float, y: float) -> float:
    if math.isnan(x) and math.isnan(y):
        return 0.0
    if x == y:
        return 0.0
    if not (math.isfinite(x) and math.isfinite(y)):
        return math.inf
    lo, hi = (x, y) if x <= y else (y, x)
    n, cur = 0, lo
    while cur < hi and n < 64:
        cur = math.nextafter(cur, math.inf)
        n += 1
    return float(n) if cur >= hi else math.inf


def compare_stream(a: Dict[str, object], b: Dict[str, object]) -> Dict[str, object]:
    """Separate exact-match requirements from float summation-order noise.

    Discrete fields and every event list must match exactly. Continuous fields are
    additionally reported with their worst absolute, relative and ULP deviation.
    """
    rep: Dict[str, object] = {"discrete_identical": True, "discrete_first_diff": None,
                              "events_identical": True, "events_first_diff": None,
                              "continuous": {}}
    for k in DISCRETE_FIELDS:
        if k in a or k in b:
            d = first_diff(a.get(k), b.get(k), f"/{k}")
            if d:
                rep["discrete_identical"] = False
                rep["discrete_first_diff"] = d
                break
    for k in EVENT_LISTS:
        if k in a or k in b:
            d = first_diff(a.get(k), b.get(k), f"/{k}")
            if d:
                rep["events_identical"] = False
                rep["events_first_diff"] = d
                break
    worst = {"field": None, "abs": 0.0, "rel": 0.0, "ulp": 0.0, "index": None}
    fields = list(CONTINUOUS_FIELDS)
    pairs: List[Tuple[str, object, object]] = [(k, a.get(k), b.get(k)) for k in fields]
    for sk in sorted(set(list((a.get("gate1_per_scorer") or {}).keys())
                         + list((b.get("gate1_per_scorer") or {}).keys()))):
        pairs.append((f"gate1_per_scorer/{sk}",
                      (a.get("gate1_per_scorer") or {}).get(sk),
                      (b.get("gate1_per_scorer") or {}).get(sk)))
    n_exact = n_total = 0
    for name, va, vb in pairs:
        if not isinstance(va, list) or not isinstance(vb, list) or len(va) != len(vb):
            rep["continuous"][name] = {"comparable": False}
            continue
        f_exact = 0
        f_worst = {"abs": 0.0, "rel": 0.0, "ulp": 0.0, "index": None}
        for i, (u, v) in enumerate(zip(va, vb)):
            x, y = _unhex(u), _unhex(v)
            if x is None or y is None:
                continue
            n_total += 1
            if (math.isnan(x) and math.isnan(y)) or x == y:
                f_exact += 1
                n_exact += 1
                continue
            ad = abs(x - y) if math.isfinite(x) and math.isfinite(y) else math.inf
            rd = ad / max(abs(x), abs(y)) if max(abs(x), abs(y)) > 0 else ad
            up = _ulp_gap(x, y)
            if ad > f_worst["abs"]:
                f_worst = {"abs": ad, "rel": rd, "ulp": up, "index": i}
            if ad > worst["abs"]:
                worst = {"field": name, "abs": ad, "rel": rd, "ulp": up, "index": i}
        rep["continuous"][name] = {"comparable": True, "n": len(va), "bit_exact": f_exact,
                                   "worst": f_worst}
    rep["continuous_worst"] = worst
    rep["continuous_bit_exact_fraction"] = (n_exact / n_total) if n_total else None
    rep["continuous_values_compared"] = n_total
    rep["fully_bit_exact"] = bool(rep["discrete_identical"] and rep["events_identical"]
                                  and n_exact == n_total)
    return rep
