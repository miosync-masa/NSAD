"""Research-only Gate 1 fast GMM. Keep the one-row BLAS shape."""

import numpy as np
from lambda3_detector.gate2.streaming_engine import StatefulGate1Engine

reference = StatefulGate1Engine._eval_gmm_batch


def evaluate(self, x, *, native=False):
    if len(x) < 2 or not self._fast_gmm_ok:
        return reference(self, x)
    m, d = x.shape
    w = np.empty((m, self.n_regimes))
    y = np.empty_like(x, order="C")
    delta = np.empty((1, d))
    for k in range(self.n_regimes):
        mean = self._gmm_means[k]
        precision = self._gmm_prec_chol[k]
        if native:
            # NumPy gufunc outer loop in C, with one (1,d) product per iteration.
            np.matmul((x - mean)[:, None, :], precision, out=y[:, None, :])
        else:
            for i in range(m):
                np.subtract(x[i : i + 1], mean, out=delta)
                np.matmul(delta, precision, out=y[i : i + 1])
        np.square(y, out=y)
        w[:, k] = self._gmm_const[k] - 0.5 * y.sum(axis=1)
    regimes = w.argmax(axis=1).astype(np.int32)
    peak = w.max(axis=1, keepdims=True)
    weights = np.exp(w - peak)
    total = weights.sum(axis=1, keepdims=True)
    ll = (peak + np.log(total))[:, 0]
    return (
        regimes,
        ll,
        ll < self.ll_floor,
        (weights / total).max(axis=1),
        (self.ll_floor - ll) / self.ll_clean_iqr,
    )


def compiled(self, x):
    return evaluate(self, x, native=True)


kernel_ref = StatefulGate1Engine._eval_kernel_batch


def kernel(self, x, *, native=False):
    if len(x) < 2 or not self._poly3_fast:
        return kernel_ref(self, x)
    z = (x - self._k_mean_feat) * self._k_inv_std_feat
    m, d = z.shape
    c = self._k_coef0
    cubic = np.empty(m)
    if native:
        t1 = np.matmul(z[:, None, :], self._k_mu1)[:, 0]
        quadratic = np.matmul(z[:, None, :], self._k_M2)[:, 0, :]
        outer = (z[:, :, None] * z[:, None, :]).reshape(m, 1, d * d)
        projected = np.matmul(self._k_M3, z[:, :, None])
        cubic = np.matmul(outer, projected)[:, 0, 0]
    else:
        outer = np.empty((d, d))
        projected = np.empty(d * d)
        t1 = np.empty(m)
        quadratic = np.empty_like(z)
        mu1, m2, m3 = self._k_mu1, self._k_M2, self._k_M3
        for i, row in enumerate(z):
            np.matmul(z[i : i + 1], mu1, out=t1[i : i + 1])
            np.matmul(z[i : i + 1], m2, out=quadratic[i : i + 1])
            np.multiply.outer(row, row, out=outer)
            np.matmul(m3, row, out=projected)
            cubic[i] = np.dot(outer.ravel(), projected)
    kxx = (np.sum(z * z, axis=1) + c) ** 3
    t2 = np.sum(quadratic * z, axis=1)
    cross = c**3 + 3.0 * c**2 * t1 + 3.0 * c * t2 + cubic
    return np.sqrt(np.maximum(kxx - 2.0 * cross + self._k_mean_term, 0.0))


def native_kernel(self, x):
    return kernel(self, x, native=True)
