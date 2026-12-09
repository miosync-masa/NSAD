"""Self-contained child process for the integration probe.

It must be able to run in an environment where the repository is NOT importable
-- a virtualenv holding only the built wheel -- so it imports nothing from the
repository except `_common`, which is copied alongside it and itself imports
only numpy. Everything else comes from the installed distribution. That is the
point of the exercise: a restore that silently depends on the source tree is
not a restore an operator can perform.

    python _child_runner.py <mode> <args.json> <out.json>
"""
from __future__ import annotations

import json
import os
import pathlib
import sys

import numpy as np

import _common as C


def _stream(spec: dict) -> dict:
    return C.counter_stream(**spec) if spec else C.counter_stream()


def reference_stream(args: dict) -> dict:
    """Build the Phase 2 engine from a SAVED reference and run the whole stream."""
    from lambda3_detector import model_builder as mb
    from context_conditioned_nsad.engine import ContextConditionedNSADEngine

    bundle = mb.load_reference(
        pathlib.Path(args["reference"]), expected_feature_names=tuple(C.FEATURES)
    )
    engine = ContextConditionedNSADEngine(
        bundle,
        expected_sampling_interval=C.EXPECTED_DT,
        comm_loss_gap_multiplier=C.COMM_MULTIPLIER,
    )
    info = engine.execution_info
    expected = os.environ.get("NSAD_GATE1_PATH", "Standard")
    if info["path"] != expected:
        raise AssertionError(f"Expected {expected}, got {info}")
    stream = _stream(args.get("stream", {}))
    result = engine.process_chunk(
        stream["X"], stream["tags"],
        frame_ids=stream["frame_ids"], timestamps=stream["timestamps"],
    )
    return {
        "execution_path": info["path"],
        "chunk": C.chunk_to_jsonable(result),
        "summary": C.enc(engine.operational_summary()) if hasattr(engine, "operational_summary") else None,
    }


def checkpoint_tail(args: dict) -> dict:
    """Restore a Phase 2 checkpoint and process the REST of the stream."""
    from context_conditioned_nsad.engine import ContextConditionedNSADEngine

    kwargs = {}
    if args.get("reference"):
        from lambda3_detector import model_builder as mb

        kwargs["bundle"] = mb.load_reference(
            pathlib.Path(args["reference"]), expected_feature_names=tuple(C.FEATURES)
        )
    engine = ContextConditionedNSADEngine.load_checkpoint(
        pathlib.Path(args["checkpoint"]), **kwargs
    )
    info = engine.execution_info
    expected = os.environ.get("NSAD_GATE1_PATH", "Standard")
    if info["path"] != expected:
        raise AssertionError(f"Expected {expected}, got {info}")
    stream = _stream(args.get("stream", {}))
    cut = int(args["cut"])
    result = engine.process_chunk(
        stream["X"][cut:], stream["tags"][cut:],
        frame_ids=stream["frame_ids"][cut:], timestamps=stream["timestamps"][cut:],
    )
    return {
        "execution_path": info["path"],
        "chunk": C.chunk_to_jsonable(result),
        "summary": C.enc(engine.operational_summary()) if hasattr(engine, "operational_summary") else None,
        "state": C.enc(engine.get_state_dict()) if hasattr(engine, "get_state_dict") else None,
    }


def rate_tail(args: dict) -> dict:
    """Restore a CausalRateTransformer state and transform the REST of the stream."""
    from lambda3_detector.preprocessing import CausalRateTransformer

    transformer = CausalRateTransformer(
        feature_kinds=dict(zip(C.FEATURES, C.FEATURE_KINDS)),
        expected_sampling_interval=C.EXPECTED_DT,
        comm_loss_gap_multiplier=C.COMM_MULTIPLIER,
    )
    import pickle

    # Verbatim: `_common.enc` is for COMPARISON (floats as hex), not transport.
    # set_state refuses a re-encoded state, and rightly so.
    transformer.set_state(pickle.loads(pathlib.Path(args["state"]).read_bytes()))
    stream = _stream(args.get("stream", {}))
    cut = int(args["cut"])
    out = transformer.process_chunk(
        stream["X"][cut:],
        feature_names=C.FEATURES,
        timestamps=stream["timestamps"][cut:],
        frame_ids=stream["frame_ids"][cut:],
    )
    return {"rate": C.enc(out), "state_after": C.enc(transformer.get_state())}


MODES = {
    "reference_stream": reference_stream,
    "checkpoint_tail": checkpoint_tail,
    "rate_tail": rate_tail,
}

if __name__ == "__main__":
    mode = sys.argv[1]
    args = json.loads(pathlib.Path(sys.argv[2]).read_text())
    payload = MODES[mode](args)
    payload["_environment"] = {
        "executable": sys.executable,
        "cwd": str(pathlib.Path.cwd()),
        "pythonpath": [p for p in sys.path if p],
        "numpy": np.__version__,
        "lambda3_detector_file": __import__("lambda3_detector").__file__,
    }
    pathlib.Path(sys.argv[3]).write_text(json.dumps(payload), encoding="utf-8")
