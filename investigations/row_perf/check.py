"""Run the original contract matrix using an immutable PR56 oracle."""

import sys
import pytest
from tests.numerical_contract import support
from .prototype import StatefulGate1Engine, evaluate, compiled

support.BASE = "5545a84421d65fa0941392f29daf81886683f1f0"
StatefulGate1Engine._eval_gmm_batch = compiled if "--native" in sys.argv else evaluate
from .prototype import kernel, native_kernel

StatefulGate1Engine._eval_kernel_batch = (
    native_kernel if "--native" in sys.argv else kernel
)
raise SystemExit(pytest.main(["tests/numerical_contract", "-q"]))
