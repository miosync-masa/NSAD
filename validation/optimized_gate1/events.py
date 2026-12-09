"""Compare production inference to the independent PR56 source on the F10 fixture."""

import os
from tests.gate2.experiments._v52_fixture import fit_models, make_world, new_engine
from tests.numerical_contract import support

support.BASE = "5545a84421d65fa0941392f29daf81886683f1f0"
old_core, _ = support.baselines()
train, stream, _ = make_world(521, d=12, n_train=2500, n_test=900)
models = fit_models(train)
# Use the same fitted objects and constructor parameters in both engines.
from unittest.mock import patch

with patch.dict(
    new_engine.__globals__, NSADStreamingEngine=old_core.NSADStreamingEngine
):
    expected = support.snapshot(new_engine(models), stream, [1] * len(stream))
assert (
    expected["records"]["emitted_notifications"]
    and expected["records"]["diagnosed_episodes"]
)
for mode in ("Standard", "Optimized"):
    os.environ["NSAD_GATE1_PATH"] = mode
    for cuts in (
        support.schedule(len(stream), 64),
        support.random_schedule(len(stream), 29),
    ):
        engine = new_engine(models)
        assert engine.execution_info["path"] == mode
        assert support.snapshot(engine, stream, cuts) == expected
print({k: len(v) for k, v in expected["records"].items()})
