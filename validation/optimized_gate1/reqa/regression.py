"""Run the whole checkout; record real resolver decisions without changing them."""

from collections import Counter
import json
import os
import sys

import numpy as np
import pytest
from lambda3_detector.gate2 import execution_path

# Reproduce the E1 import-order condition: BLAS is initialized already, but
# subprocesses spawned by F11 read a different thread count at startup.
mode = os.environ["NSAD_GATE1_PATH"]
if mode == "Standard":
    np.dot(np.ones(2), np.ones(2))
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
counts = Counter()
original = execution_path.resolve


def observe(detectors):
    fn, info = original(detectors)
    counts[info["path"], info["reason"]] += 1
    return fn, info


execution_path.resolve = observe
rc = pytest.main(["-q", "-ra", *sys.argv[1:]])
print("Resolver observations:", json.dumps({"/".join(k): v for k, v in counts.items()}))
assert any(k[0] == mode for k in counts), counts
raise SystemExit(rc)
