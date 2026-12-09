"""Fail closed for an unknown model type/backend even with a verified sklearn."""

import os
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from sklearn.mixture import GaussianMixture
from lambda3_detector.gate2 import execution_path

os.environ["NSAD_GATE1_PATH"] = "Optimized"
g = GaussianMixture(2, random_state=5).fit(
    np.random.default_rng(5).normal(size=(250, 12))
)
det = SimpleNamespace(gmm=g, floor_gmm=g, floor_pca=None)
_, good = execution_path.resolve((det,))
assert good["path"] == "Optimized"


class CustomGMM(GaussianMixture):
    pass


custom = CustomGMM(1).fit(np.arange(100.0).reshape(-1, 1))
_, info = execution_path.resolve(
    (det, SimpleNamespace(gmm=custom, floor_gmm=g, floor_pca=None))
)
assert info["path"] == "Standard" and info["reason"] == "unverified model type"
env = good["environment"].copy()
env["array_api_dispatch"] = True
with patch.object(execution_path, "runtime_environment", return_value=env):
    _, info = execution_path.resolve((det,))
assert info["path"] == "Standard" and info["reason"] == "unverified environment"
print("Subclass and unverified array backend selected Standard.")
