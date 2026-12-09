"""B prototype only: explicit left-to-right reductions, no fastmath or BLAS."""

import numpy as np
from numba import njit


@njit(fastmath=False)
def kernel(X, mu, inv, mu1, M2, M3, c, mean):
    n, d = X.shape
    out = np.empty(n)
    for i in range(n):
        x = (X[i] - mu) * inv
        norm = 0.0
        t1 = 0.0
        t2 = 0.0
        t3 = 0.0
        for j in range(d):
            norm += x[j] * x[j]
            t1 += x[j] * mu1[j]
        for j in range(d):
            v = 0.0
            for l in range(d):
                v += x[l] * M2[l, j]
            t2 += v * x[j]
        for j in range(d):
            for l in range(d):
                v = 0.0
                for k in range(d):
                    v += M3[j * d + l, k] * x[k]
                t3 += (x[j] * x[l]) * v
        base = norm + c
        kxx = base * base * base
        cross = c * c * c + 3 * c * c * t1 + 3 * c * t2 + t3
        out[i] = np.sqrt(max(kxx - 2 * cross + mean, 0.0))
    return out


def evaluate(self, X):
    return kernel(
        X,
        self._k_mean_feat,
        self._k_inv_std_feat,
        self._k_mu1,
        self._k_M2,
        self._k_M3,
        self._k_coef0,
        self._k_mean_term,
    )
