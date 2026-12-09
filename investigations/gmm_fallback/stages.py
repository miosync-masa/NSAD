"""Trace public sklearn calls and compare intermediate bytes on fitted references."""

import json
from dataclasses import replace
from unittest.mock import patch
import numpy as np
from context_conditioned_nsad.engine import (
    fit_context_conditioned_bundle,
    RegimeAwareDetector,
)
from tests.numerical_contract.test_canonical_row import data
from .prototype import regime_parts, context, context_reference


def exact(a, b):
    a, b = np.asarray(a), np.asarray(b)
    assert (a.shape, a.dtype, a.tobytes()) == (b.shape, b.dtype, b.tobytes())


train, _, names = data(12)
tags = ["A"] * (len(train) // 2) + ["B"] * (len(train) // 2)
for arm, k in [("M2", 1), ("M3", "auto")]:
    bundle = fit_context_conditioned_bundle(
        train, tags, arm_name=arm, K_per_context=k, feature_names=names
    )
    fitted = max(bundle.supported_contexts.values(), key=lambda m: m.k_eff)
    for pca in (False, True):
        model = replace(fitted)
        if pca:
            # Separate QA fixture exercises the detector's supported PCA option.
            det = RegimeAwareDetector(
                K=model.k_eff, floor_holdout_fraction=0.25, floor_reduce_dims=4
            )
            det.fit_predict(train, np.zeros(len(train), bool))
            model = replace(model, det=det, ll_floor=det.ll_floor, k_eff=det.K_eff)
        else:
            det = model.det
        assert det.floor_gmm is not det.gmm and (det.floor_pca is not None) == pca
        model.fast_gmm_ok = False  # route both implementations through sklearn
        assert (model.k_eff > 1) == (arm == "M3")

        def floor(row):
            proj = det.floor_pca.transform(row) if pca else row
            return det.floor_gmm.score_samples(proj)[0]

        center = det.gmm.means_[:1].copy()
        if floor(center) < model.ll_floor:
            center = det.gmm.means_[
                np.argmax([floor(m[None, :]) for m in det.gmm.means_])
            ][None, :]
        lo, hi = 0.0, 128.0
        assert floor(center + lo) >= model.ll_floor > floor(center + hi)
        for _ in range(64):
            mid = (lo + hi) / 2
            if floor(center + mid) < model.ll_floor:
                hi = mid
            else:
                lo = mid
        rows = np.concatenate([center, center + lo, center + hi])
        for row in rows[:, None, :]:
            captured = []
            orig = det.gmm._estimate_weighted_log_prob

            def record(*args, **kwargs):
                w = orig(*args, **kwargs)
                captured.append(w.copy())
                return w

            with patch.object(
                det.gmm, "_estimate_weighted_log_prob", side_effect=record
            ):
                pred = det.gmm.predict(row)
                prob = det.gmm.predict_proba(row)
            assert len(captured) == 2
            w, norm, log_resp, resp = regime_parts(det.gmm, row)
            exact(captured[0], w)
            exact(captured[1], w)
            old_norm, old_resp = det.gmm._estimate_log_prob_resp(row)
            exact(old_norm, norm)
            exact(old_resp, log_resp)
            exact(prob, resp)
            exact(pred, w.argmax(axis=1))
            if pca:
                original = det.floor_pca.transform
                projected = []

                def project(*args, **kwargs):
                    value = original(*args, **kwargs)
                    projected.append(value.copy())
                    return value

                with patch.object(det.floor_pca, "transform", side_effect=project):
                    a = context_reference(model, row)
                    b = context(model, row, canonical_rows=True)
                assert len(projected) == 2
                exact(*projected)
            else:
                a = context_reference(model, row)
                b = context(model, row, canonical_rows=True)
            for expected, actual in zip(a, b):
                exact(expected, actual)
        a = context(model, rows, canonical_rows=True)
        assert a[2][-2:].tolist() == [False, True]
        print(
            json.dumps(
                dict(
                    arm=arm,
                    K=model.k_eff,
                    pca=pca,
                    at_boundary_margin=a[-1][-2:].tolist(),
                    threshold=model.ll_floor,
                )
            )
        )
