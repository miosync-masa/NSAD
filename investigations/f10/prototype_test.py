"""Run the unchanged independent QA assertion against an in-memory prototype."""

import argparse
import pytest
from lambda3_detector.gate2.streaming_engine import StatefulGate1Engine
from .probe import row_method

p = argparse.ArgumentParser()
p.add_argument("mode", choices=["A", "B"])
args = p.parse_args()
StatefulGate1Engine._eval_gmm_batch = row_method(StatefulGate1Engine._eval_gmm_batch)
if args.mode == "A":
    StatefulGate1Engine._eval_kernel_batch = row_method(
        StatefulGate1Engine._eval_kernel_batch
    )
else:
    from .deterministic import evaluate

    StatefulGate1Engine._eval_kernel_batch = evaluate
raise SystemExit(
    pytest.main(
        [
            "tests/gate2/test_v521_f10_f11_independent.py::test_f10_realtime_channel_is_chunk_invariant",
            "-q",
        ]
    )
)
