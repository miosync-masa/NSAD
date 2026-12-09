"""Median single-row call costs. Same fitted model, validated finite ndarray."""

import json
from timeit import repeat
import numpy as np
from context_conditioned_nsad.engine import build_frozen_unconditioned_engine
from tests.numerical_contract.test_canonical_row import data
from .prototype import (
    check_is_fitted,
    validate_data,
    regime_parts,
    get_namespace,
    _logsumexp,
    fallback,
)
from investigations.row_perf.prototype import reference

for d in (12, 38):
    x, live, names = data(d)
    engine, _ = build_frozen_unconditioned_engine(x, K=2, feature_names=names)
    gate = engine.gate1
    row = live[:1]
    det = gate.det
    m = det.gmm
    assert not gate._fast_gmm_ok and m is not det.floor_gmm
    xp, _ = get_namespace(row)
    w, n, _, _ = regime_parts(m, row)

    def validation():
        check_is_fitted(m)
        return validate_data(m, row, reset=False)

    def normalize():
        norm = _logsumexp(w, axis=1, xp=xp)
        with np.errstate(under="ignore"):
            log_resp = w - norm[:, xp.newaxis]
        return xp.exp(log_resp)

    ops = dict(
        check_and_validate=validation,
        weighted=lambda: m._estimate_weighted_log_prob(row, xp=xp),
        normalize_exp=normalize,
        predict=lambda: m.predict(row),
        predict_proba=lambda: m.predict_proba(row),
        independent_floor_score=lambda: det.floor_gmm.score_samples(row),
        pair_public=lambda: (m.predict(row), m.predict_proba(row).max(axis=1)),
        pair_shared=lambda: shared(),
        reference_fallback=lambda: reference(gate, row),
        trial_fallback=lambda: fallback(gate, row, 0),
    )

    def shared():
        w, _, _, resp = regime_parts(m, row)
        return w.argmax(axis=1), resp.max(axis=1)

    values = {
        k: [s * 1e6 / 128 for s in repeat(op, number=128, repeat=5)]
        for k, op in ops.items()
    }
    print(json.dumps(dict(d=d, units="us/call", times=values)))
