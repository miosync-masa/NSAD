"""Loaded only after validating the numerical runtime."""

import numpy as np
from sklearn.utils.validation import check_is_fitted, validate_data
from sklearn.mixture._base import get_namespace, _logsumexp


def regime_parts(model, row):
    check_is_fitted(model)
    row = validate_data(model, row, reset=False)
    xp, _ = get_namespace(row)
    weighted = model._estimate_weighted_log_prob(row, xp=xp)
    norm = _logsumexp(weighted, axis=1, xp=xp)
    with np.errstate(under="ignore"):
        log_resp = weighted - norm[:, xp.newaxis]
    return weighted, norm, log_resp, xp.exp(log_resp)


def likelihood(model, x, offset):
    outputs = tuple(
        np.empty(len(x), dtype=t) for t in (np.int32, float, bool, float, float)
    )
    det = model.det
    for i in range(len(x)):
        row = x[i : i + 1]
        weighted, _, _, resp = regime_parts(det.gmm, row)
        projected = det.floor_pca.transform(row) if det.floor_pca is not None else row
        ll = det.floor_gmm.score_samples(projected)
        values = (
            weighted.argmax(axis=1).astype(np.int32) + offset,
            ll,
            ll < model.ll_floor,
            resp.max(axis=1),
            (model.ll_floor - ll) / model.ll_clean_iqr,
        )
        for dest, value in zip(outputs, values):
            dest[i] = value[0]
    return outputs


def kernel(self, x):
    z = (x - self._k_mean_feat) * self._k_inv_std_feat
    m, d = z.shape
    c = self._k_coef0
    cubic = np.empty(m)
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
