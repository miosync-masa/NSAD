"""Print the numerical runtime of this CI worker before testing."""
import json
import os
import platform
import subprocess
from importlib.metadata import version

import numpy as np
import scipy.linalg
import sklearn.mixture
from threadpoolctl import threadpool_info

np.dot(np.ones(2), np.ones(2))
print(subprocess.check_output(["lscpu"], text=True))
print(json.dumps({
    "python": platform.python_version(),
    "versions": {k: version(k) for k in ("numpy", "scipy", "scikit-learn", "numba", "llvmlite", "threadpoolctl")},
    "thread_env": {k: os.getenv(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "BLIS_NUM_THREADS", "OPENBLAS_CORETYPE")},
    "loaded_pools": threadpool_info(),
}, indent=2))
