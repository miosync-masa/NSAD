"""Run with python -I outside checkout; argv: expected route, output file."""

import dataclasses
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
from context_conditioned_nsad.engine import build_frozen_unconditioned_engine
from lambda3_detector.gate2.streaming_engine import (
    NSADStreamingEngine,
    CheckpointIdentityError,
)
from lambda3_detector.gate2 import execution_path

assert Path(execution_path.__file__).is_relative_to(Path(sys.prefix))


def encode(x):
    if isinstance(x, np.ndarray):
        return (x.dtype.str, x.shape, x.tobytes().hex())
    if dataclasses.is_dataclass(x):
        return {f.name: encode(getattr(x, f.name)) for f in dataclasses.fields(x)}
    if isinstance(x, dict):
        return {k: encode(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [encode(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x).hex()
    if isinstance(x, np.generic):
        return x.item()
    return x


# Wall-clock telemetry differs across calls. Compare the 18 contract fields and records.
fields = "stage1_ratio realtime_ratio realtime_stage2_ratio realtime_flagged realtime_stage2_flagged realtime_audit_flagged frozen_cumulative_ledger stabilized_regimes dominant_sensor dominant_sign gate1_score gate1_binary gate1_unknown_mask gate1_regimes gate1_severity_margin normal_confirmed_mask observable_mask hold_mask diagnosed_episodes lifecycle_decisions emitted_notifications retrospective_v51_episodes retrospective_v51_decisions".split()


def snapshot(e):
    out = e.process_chunk(stream[64:])
    return [encode(getattr(out, k)) for k in fields] + [encode(e.flush())]


def digest(out):
    return hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest()


if sys.argv[1] == "--resume":
    restored = NSADStreamingEngine.load_checkpoint(sys.argv[2])
    assert restored.execution_info["path"] == sys.argv[3]
    stream = np.load(sys.argv[4])
    print(digest(snapshot(restored)))
    raise SystemExit(0)


rng = np.random.default_rng(681)
train = rng.normal(size=(1200, 12))
train[600:] += 3
stream = rng.normal(size=(320, 12))
stream[72:200, 3] += 5
engine, _ = build_frozen_unconditioned_engine(
    train, K=2, feature_names=[f"x{i}" for i in range(12)]
)
info = engine.execution_info
if sys.argv[1] == "--probe":
    Path(sys.argv[2]).write_text(json.dumps(info, indent=2))
    print(info["path"])
    raise SystemExit(0)
assert info["path"] == sys.argv[1], info
assert ("lambda3_detector.gate2._optimized_gate1" in sys.modules) == (
    info["path"] == "Optimized"
)
engine.process_chunk(stream[:64])
with tempfile.TemporaryDirectory() as tmp:
    checkpoint = Path(tmp) / "state"
    engine.save_checkpoint(checkpoint)
    restored = NSADStreamingEngine.load_checkpoint(checkpoint)
    assert restored.execution_info == info
    data = Path(tmp) / "stream.npy"
    np.save(data, stream)
    child = subprocess.check_output(
        [
            sys.executable,
            "-I",
            __file__,
            "--resume",
            str(checkpoint),
            info["path"],
            str(data),
        ],
        text=True,
    ).strip()
    saved = engine.get_state_dict()
    saved["execution_info"]["environment"]["cpu"] = "different"
    try:
        restored.load_state_dict(saved)
    except CheckpointIdentityError:
        pass
    else:
        raise AssertionError("environment mismatch accepted")
    saved = engine.get_state_dict()
    saved["execution_info"]["path"] = "other"
    try:
        restored.load_state_dict(saved)
    except CheckpointIdentityError:
        pass
    else:
        raise AssertionError("path mismatch accepted")
os.environ["NSAD_GATE1_PATH"] = (
    "Standard" if info["path"] == "Optimized" else "Optimized"
)


out = snapshot(engine)
assert snapshot(restored) == out
assert engine.execution_info == info
assert child == digest(out)
Path(sys.argv[2]).write_text(
    json.dumps(dict(info=info, digest=digest(out)), indent=2) + "\n"
)
