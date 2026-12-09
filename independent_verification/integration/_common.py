"""Shared primitives for the P1-A / P1-B / audit-infrastructure integration probe.

Imports nothing from `tests/`. Every comparison is lossless: floats are carried
as `float.hex()` so "equal" means bit-equal and never "equal to a tolerance".

The modules under test may be absent -- the probe is meant to run on a tree
that integrates P1-A and P1-B, and on one that does not -- so availability is
reported rather than assumed. A capability that is not present is recorded as
not present, never as verified.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

FEATURES = ("cpu_util", "mem_util", "disk_io_total", "net_pkt_total")
# The transformer requires every column to be declared explicitly; there is
# no default, which is the right contract for a causal rate transform.
FEATURE_KINDS = ("instantaneous", "instantaneous", "counter", "counter")
EXPECTED_DT = 10.0
COMM_MULTIPLIER = 3.5
COMM_THRESHOLD = EXPECTED_DT * COMM_MULTIPLIER
TAG_A = "tier0_idle|settled_idle"
TAG_B = "tier1_std_batch|steady_active"


def available(module: str, *names: str) -> Dict[str, object]:
    """What this tree actually offers, so the report cannot overstate it."""
    try:
        mod = importlib.import_module(module)
    except Exception as exc:  # noqa: BLE001 - the reason is the result
        return {"module": module, "importable": False, "reason": repr(exc), "present": [], "absent": list(names)}
    present = [n for n in names if hasattr(mod, n)]
    return {
        "module": module,
        "importable": True,
        "present": present,
        "absent": [n for n in names if n not in present],
    }


# ------------------------------------------------------------------ encoding

def enc(value: Any) -> Any:
    """Lossless JSON encoding. A float becomes its hex form, so comparison is
    bit comparison; NaN and the infinities keep their identity."""
    if isinstance(value, (np.floating, float)):
        f = float(value)
        if math.isnan(f):
            return "nan"
        if math.isinf(f):
            return "inf" if f > 0 else "-inf"
        return f.hex()
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, np.ndarray):
        return [enc(v) for v in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [enc(v) for v in value]
    if isinstance(value, dict):
        return {str(k): enc(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if value is None or isinstance(value, str):
        return value
    for attr in ("__dict__",):
        if hasattr(value, attr):
            return enc({k: v for k, v in vars(value).items() if not k.startswith("_")})
    return repr(value)


def canon(obj: Any) -> str:
    return json.dumps(enc(obj), sort_keys=True, separators=(",", ":"))


def digest(obj: Any) -> str:
    return hashlib.sha256(canon(obj).encode("utf-8")).hexdigest()[:32]


def first_difference(a: Any, b: Any, path: str = "") -> Optional[str]:
    ea, eb = enc(a), enc(b)
    if type(ea) is not type(eb):
        return f"{path or '<root>'}: type {type(ea).__name__} vs {type(eb).__name__}"
    if isinstance(ea, dict):
        for key in sorted(set(ea) | set(eb)):
            if key not in ea:
                return f"{path}.{key}: missing on the left"
            if key not in eb:
                return f"{path}.{key}: missing on the right"
            found = first_difference(ea[key], eb[key], f"{path}.{key}")
            if found:
                return found
        return None
    if isinstance(ea, list):
        if len(ea) != len(eb):
            return f"{path}: length {len(ea)} vs {len(eb)}"
        for index, (x, y) in enumerate(zip(ea, eb)):
            found = first_difference(x, y, f"{path}[{index}]")
            if found:
                return found
        return None
    return None if ea == eb else f"{path or '<root>'}: {ea!r} vs {eb!r}"


# ------------------------------------------------------------------- streams

CHUNK_FIELDS = (
    "frame_ids", "timestamps", "operational_status", "observable_mask", "hold_mask",
    "normal_confirmed_mask", "comm_loss_events", "gate1_score", "gate1_binary",
    "gate1_unknown_mask", "gate1_regimes", "gate1_severity_margin", "gate1_state",
    "stage1_ratio", "realtime_stage2_ratio", "realtime_ratio", "realtime_flagged",
    "realtime_stage2_flagged", "realtime_audit_flagged", "frozen_cumulative_ledger",
    "stabilized_regimes", "dominant_sensor", "dominant_sign",
    "in_candidate_episode_mask", "in_notification_hold_mask",
    "retrospective_updates", "diagnosed_episodes", "lifecycle_decisions",
    "emitted_notifications", "retrospective_v51_episodes", "retrospective_v51_decisions",
)


def chunk_to_jsonable(result) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for field in CHUNK_FIELDS:
        if hasattr(result, field):
            out[field] = enc(getattr(result, field))
    return out


ROW_INVARIANT_FIELDS = ("feature_names",)


def concat(parts: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Concatenate per-row fields across chunks.

    A field that is a per-chunk constant rather than one value per row --
    `feature_names` is the only one -- is carried through once and checked for
    agreement, because concatenating it would compare 4 names against 4 names
    repeated once per chunk and fail for a reason that is not a defect.
    """
    merged: Dict[str, Any] = {}
    invariant: Dict[str, Any] = {}
    for part in parts:
        for key, value in part.items():
            if key in ROW_INVARIANT_FIELDS:
                if key in invariant and invariant[key] != value:
                    raise AssertionError(
                        f"{key} is not constant across chunks: {invariant[key]!r} vs {value!r}"
                    )
                invariant[key] = value
            elif isinstance(value, list):
                merged.setdefault(key, []).extend(value)
            else:
                merged.setdefault(key, []).append(value)
    merged.update(invariant)
    return merged


def make_reference(n: int = 900, seed: int = 20261209) -> Tuple[np.ndarray, List[str]]:
    """Two-mode finite reference with monotone counters, matching FEATURE_KINDS."""
    rng = np.random.default_rng(seed)
    X = np.empty((n, len(FEATURES)), dtype=np.float64)
    tags: List[str] = []
    disk = 0.0
    net = 0.0
    for i in range(n):
        if (i // 150) % 2 == 0:
            X[i, 0] = rng.normal(0.10, 0.02)
            X[i, 1] = rng.normal(0.05, 0.02)
            disk += abs(rng.normal(120.0, 8.0))
            net += abs(rng.normal(40.0, 4.0))
            tags.append(TAG_A)
        else:
            X[i, 0] = rng.normal(0.55, 0.04)
            X[i, 1] = rng.normal(0.40, 0.04)
            disk += abs(rng.normal(900.0, 40.0))
            net += abs(rng.normal(300.0, 20.0))
            tags.append(TAG_B)
        X[i, 2] = disk
        X[i, 3] = net
    return X, tags


def counter_stream(
    n: int = 600,
    seed: int = 7771,
    *,
    outage_at: Sequence[int] = (200, 400),
    nan_recovery_at: Sequence[int] = (200,),
    counter_reset_at: Sequence[int] = (300,),
) -> Dict[str, Any]:
    """A raw counter stream with outages, a NaN recovery row and a counter reset.

    `outage_at` rows jump the clock past the outage threshold. A row also listed
    in `nan_recovery_at` carries a non-finite feature on the SAME row, which is
    the case PR #46 fixed and the case an integration must not lose.
    """
    rng = np.random.default_rng(seed)
    X = np.empty((n, len(FEATURES)), dtype=np.float64)
    fids = np.empty(n, dtype=np.int64)
    ts = np.empty(n, dtype=np.float64)
    tags: List[str] = []
    disk = 1_000.0
    net = 500.0
    fid = 0
    clock = 0.0
    for i in range(n):
        if i in outage_at:
            clock += COMM_THRESHOLD * 3.0
            fid += 7
        else:
            clock += EXPECTED_DT
            fid += 1
        hot = (i // 90) % 2 == 1
        X[i, 0] = rng.normal(0.55 if hot else 0.10, 0.04 if hot else 0.02)
        X[i, 1] = rng.normal(0.40 if hot else 0.05, 0.04 if hot else 0.02)
        if i in counter_reset_at:
            disk = 0.0
            net = 0.0
        else:
            disk += abs(rng.normal(900.0 if hot else 120.0, 40.0 if hot else 8.0))
            net += abs(rng.normal(300.0 if hot else 40.0, 20.0 if hot else 4.0))
        X[i, 2] = disk
        X[i, 3] = net
        if i in nan_recovery_at:
            X[i, 1] = np.nan
        fids[i] = fid
        ts[i] = clock
        tags.append(TAG_B if hot else TAG_A)
    return {"X": X, "frame_ids": fids, "timestamps": ts, "tags": tags, "n": n}


def chunkings(n: int, cuts: Sequence[int] = ()) -> Dict[str, List[int]]:
    schedules: Dict[str, List[int]] = {
        "whole": [n],
        "per_frame": [1] * n,
        "fixed_64": [min(64, n - s) for s in range(0, n, 64)],
        "fixed_7": [min(7, n - s) for s in range(0, n, 7)],
    }
    if cuts:
        boundaries = sorted({0, n} | {c for c in cuts if 0 < c < n})
        schedules["boundary_cuts"] = [
            boundaries[i + 1] - boundaries[i] for i in range(len(boundaries) - 1)
        ]
    return schedules
