"""No NSAD, Numba or LLVM imports: shape/association reproduction with NumPy.
Use --inputs kernel-inputs.npz for the exact frozen fixture instead of synthetic data.
"""

import argparse, json
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--inputs")
a = p.parse_args()
if a.inputs:
    f = np.load(a.inputs)
    X = (f["Z"] - f["mu"]) * f["inv"]
    M2 = f["M2"]
    M3 = f["M3"]
else:
    r = np.random.default_rng(521)
    X = r.normal(size=(16, 12))
    M2 = r.normal(size=(12, 12))
    M3 = r.normal(size=(144, 12))
# Earliest differing primitive: same dot product represented as GEMV vs GEMM.
one = np.vstack([X[i : i + 1] @ M2 for i in range(len(X))])
batch = X @ M2
# Additional algebraically equal, floating-point non-associative contraction.
t3a = np.array([np.dot(np.outer(x, x).ravel(), M3 @ x) for x in X])
XX = (X[:, :, None] * X[:, None, :]).reshape(len(X), -1)
t3b = np.sum((XX @ M3) * X, axis=1)
print(
    json.dumps(
        {
            "M2_changed": int(np.count_nonzero(one != batch)),
            "M2_max_abs": float(np.max(np.abs(one - batch))),
            "M3_changed": int(np.count_nonzero(t3a != t3b)),
            "M3_max_abs": float(np.max(np.abs(t3a - t3b))),
        },
        indent=2,
    )
)
