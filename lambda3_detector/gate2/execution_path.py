"""Resolve a Gate 1 execution path once, before processing live input."""

import json
import os
import platform
from pathlib import Path
from importlib.metadata import version
import numpy as np
import sklearn
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_info

VALIDATED = {
    "numpy": "2.5.5",
    "scipy": "1.18.1",
    "scikit-learn": "1.9.1",
    "numba": "0.68.1",
    "llvmlite": "0.50.0",
}
BLAS = {"0.3.34.237.2", "0.3.31.dev"}


def runtime_environment():
    versions = {k: version(k) for k in VALIDATED}
    pools = sorted(
        [
            {
                k: p.get(k)
                for k in (
                    "internal_api",
                    "version",
                    "num_threads",
                    "architecture",
                    "threading_layer",
                )
            }
            for p in threadpool_info()
        ],
        key=lambda p: json.dumps(p, sort_keys=True),
    )
    try:
        cpu = next(
            (
                s.partition(":")[2].strip()
                for s in Path("/proc/cpuinfo").read_text().splitlines()
                if s.startswith("model name")
            ),
            "",
        )
    except OSError:
        cpu = platform.processor()
    return dict(
        python=platform.python_version(),
        machine=platform.machine(),
        system=platform.system(),
        cpu=cpu,
        libraries=versions,
        pools=pools,
        array_api_dispatch=sklearn.get_config().get("array_api_dispatch", False),
    )


def _numerical_pools(environment):
    # Numba can load its OpenMP runtime after the first Gate 1 engine is built.
    return [p for p in environment["pools"] if p["internal_api"] != "openmp"]


def numerical_identity(path, environment):
    """Checkpoint identity. Standard BLAS pool sizes are operational settings."""
    pools = [
        {
            key: value
            for key, value in pool.items()
            if key != "num_threads" or path == "Optimized"
        }
        for pool in _numerical_pools(environment)
    ]
    return {
        **environment,
        "pools": sorted(pools, key=lambda pool: json.dumps(pool, sort_keys=True)),
        "path": path,
    }


def resolve(detectors):
    requested = os.environ.get("NSAD_GATE1_PATH", "Standard").lower()
    if requested not in {"standard", "optimized"}:
        raise ValueError("NSAD_GATE1_PATH must be Standard or Optimized")
    env = runtime_environment()
    blas = _numerical_pools(env)
    reason = "requested Standard"
    shared = None
    if requested == "optimized":
        reason = "unverified environment"
        if (
            env["libraries"] == VALIDATED
            and sklearn.__version__ == VALIDATED["scikit-learn"]
            and env["python"] in {"3.12.14", "3.13.18"}
            and env["system"] == "Linux"
            and env["machine"] == "x86_64"
            and env["cpu"] == "AMD EPYC 9V74 80-Core Processor"
            and not env["array_api_dispatch"]
            and {p["version"] for p in blas} == BLAS
            and all(p["num_threads"] == 1 for p in blas)
            and all(
                p["internal_api"] == "openblas"
                and p["architecture"] == "SkylakeX"
                and p["threading_layer"] == "pthreads"
                for p in blas
            )
        ):
            reason = "unverified model type"
            if all(
                type(g) is GaussianMixture
                and g.covariance_type == "full"
                and all(
                    type(a) is np.ndarray and a.dtype == np.float64
                    for a in (g.means_, g.precisions_cholesky_, g.weights_)
                )
                for det in detectors
                for g in (det.gmm, det.floor_gmm)
            ) and all(
                det.floor_pca is None or type(det.floor_pca) is PCA for det in detectors
            ):
                try:
                    from ._optimized_gate1 import likelihood

                    shared = likelihood
                    reason = "validated"
                except ImportError:
                    reason = "private sklearn API unavailable"
    return shared, dict(
        path="Optimized" if shared else "Standard", reason=reason, environment=env
    )
