"""Run the unmodified numerical contract matrix against immutable PR #56."""

import os
import pytest
from tests.numerical_contract import support
from lambda3_detector.gate2 import execution_path

support.BASE = "5545a84421d65fa0941392f29daf81886683f1f0"
resolve = execution_path.resolve


def checked(detectors):
    fn, info = resolve(detectors)
    assert info["path"] == os.environ["NSAD_GATE1_PATH"], info
    return fn, info


execution_path.resolve = checked
raise SystemExit(pytest.main(["tests/numerical_contract", "-q"]))
