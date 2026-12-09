"""Experiment scoped to sklearn 1.9.1 NumPy GaussianMixture."""

import numpy as np
import sklearn
from sklearn.mixture import GaussianMixture
from sklearn.utils.validation import check_is_fitted, validate_data
from sklearn.mixture._base import get_namespace, _logsumexp
from context_conditioned_nsad.engine import PerContextNormalModel
from investigations.row_perf import prototype as prior

if sklearn.__version__ != "1.9.1":
    raise RuntimeError("Research implementation requires sklearn 1.9.1")

context_reference = PerContextNormalModel.eval_gmm


def regime_parts(model, row):
    check_is_fitted(model)
    row = validate_data(model, row, reset=False)
    xp, _ = get_namespace(row)
    weighted = model._estimate_weighted_log_prob(row, xp=xp)
    norm = _logsumexp(weighted, axis=1, xp=xp)
    with np.errstate(under="ignore"):
        log_resp = weighted - norm[:, xp.newaxis]
    return weighted, norm, log_resp, xp.exp(log_resp)


def fallback(model, x, offset):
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


def evaluate(self, x):
    if not len(x) or self._fast_gmm_ok or type(self.det.gmm) is not GaussianMixture:
        return prior.reference(self, x)
    return fallback(self, x, 0)


def context(self, x, *, canonical_rows=False):
    if (
        not canonical_rows
        or self.fast_gmm_ok
        or type(self.det.gmm) is not GaussianMixture
    ):
        return context_reference(self, x, canonical_rows=canonical_rows)
    return fallback(self, x, int(self.regime_offset))


def install(combined=True):
    prior.StatefulGate1Engine._eval_gmm_batch = evaluate
    prior.StatefulGate1Engine._eval_kernel_batch = (
        prior.kernel if combined else prior.kernel_ref
    )
    PerContextNormalModel.eval_gmm = context
