"""Comparison against immutable ae1edc16, not a second implementation of the fix."""

import dataclasses
import subprocess
import sys
import types
from pathlib import Path
import numpy as np

BASE = "ae1edc16d8b7238677fcf6f7ea28aaeb8de83288"
ROOT = Path(__file__).resolve().parents[2]
FIELDS = (
    "stage1_ratio",
    "realtime_ratio",
    "realtime_stage2_ratio",
    "realtime_flagged",
    "realtime_stage2_flagged",
    "realtime_audit_flagged",
    "frozen_cumulative_ledger",
    "stabilized_regimes",
    "dominant_sensor",
    "dominant_sign",
    "gate1_score",
    "gate1_binary",
    "gate1_unknown_mask",
    "gate1_regimes",
    "gate1_severity_margin",
    "normal_confirmed_mask",
    "observable_mask",
    "hold_mask",
)
RECORDS = (
    "diagnosed_episodes",
    "lifecycle_decisions",
    "emitted_notifications",
    "retrospective_v51_episodes",
    "retrospective_v51_decisions",
)


def load_module(path, name):
    source = subprocess.check_output(
        ["git", "show", f"{BASE}:{path}"], cwd=ROOT, text=True
    )
    mod = types.ModuleType(name)
    mod.__file__ = str(ROOT / path)
    sys.modules[name] = mod
    exec(compile(source, mod.__file__, "exec"), mod.__dict__)
    return mod


def baselines():
    core = load_module(
        "lambda3_detector/gate2/streaming_engine.py",
        "lambda3_detector.gate2._row_test_baseline",
    )
    ctx = load_module(
        "context_conditioned_nsad/engine.py",
        "context_conditioned_nsad._row_test_baseline",
    )
    # The old fitter must calibrate with the old Gate 1, not the candidate default.
    for name in (
        "NSADStreamingEngine",
        "StatefulGate1Engine",
        "StatefulTwoStageCUSUM",
        "StatefulEpisodeLifecycleManager",
        "StreamingEngineChunkResult",
    ):
        setattr(ctx, name, getattr(core, name))
    return core, ctx


def canonical(value):
    if dataclasses.is_dataclass(value):
        return {
            f.name: canonical(getattr(value, f.name)) for f in dataclasses.fields(value)
        }
    if isinstance(value, np.ndarray):
        return {
            "dtype": value.dtype.str,
            "shape": value.shape,
            "bytes": value.tobytes().hex(),
        }
    if isinstance(value, (float, np.floating)):
        return float(value).hex()
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, dict):
        return {str(k): canonical(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [canonical(v) for v in value]
    return value


def snapshot(engine, X, lengths, tags=None, *, timestamps=None):
    arrays = {f: [] for f in FIELDS}
    records = {f: [] for f in RECORDS}
    statuses = []
    events = []
    pos = 0
    for n in lengths:
        kw = {
            "frame_ids": np.arange(pos, pos + n),
            "timestamps": (np.arange(pos, pos + n, dtype=float) if timestamps is None else timestamps[pos : pos + n]),
        }
        args = () if tags is None else (tags[pos : pos + n],)
        out = engine.process_chunk(X[pos : pos + n], *args, **kw)
        for f in FIELDS:
            arrays[f].append(getattr(out, f))
        for f in RECORDS:
            records[f].extend(getattr(out, f))
        statuses.extend(out.operational_status)
        events.extend(out.comm_loss_events)
        pos += n
    assert pos == len(X)
    return {
        "arrays": {f: canonical(np.concatenate(a)) for f, a in arrays.items()},
        "records": canonical(records),
        "flush": canonical(engine.flush()),
        "statuses": statuses,
        "comm_loss_events": canonical(events),
    }


def schedule(n, k):
    return [min(k, n - i) for i in range(0, n, k)]


def random_schedule(n, seed):
    rng = np.random.default_rng(seed)
    out = []
    while n:
        size = min(n, int(rng.integers(1, 150)))
        out.append(size)
        n -= size
    return out


def assert_numeric_tree(a, b, path="model", seen=None):
    """Check every numeric calibration attribute; ignore callable identities only."""
    seen = set() if seen is None else seen
    if (id(a), id(b)) in seen:
        return
    seen.add((id(a), id(b)))
    if callable(a) and callable(b):
        return
    if isinstance(a, np.ndarray):
        assert isinstance(b, np.ndarray) and canonical(a) == canonical(b), path
    elif isinstance(a, (str, int, float, bool, np.generic, type(None))):
        assert canonical(a) == canonical(b), path
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for k in a:
            assert_numeric_tree(a[k], b[k], f"{path}.{k}", seen)
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            assert_numeric_tree(x, y, f"{path}[{i}]", seen)
    elif hasattr(a, "__dict__"):
        assert_numeric_tree(vars(a), vars(b), path, seen)
    else:
        assert a == b, path
