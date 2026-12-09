import sys
import pytest
from tests.numerical_contract import support
from .prototype import install

support.BASE = "5545a84421d65fa0941392f29daf81886683f1f0"
install(combined="--reuse-only" not in sys.argv)
raise SystemExit(pytest.main(["tests/numerical_contract", "-q"]))
