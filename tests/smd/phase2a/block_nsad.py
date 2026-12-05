"""Block-aware fitting of the frozen RegimeAwareDetector (Phase 2A).

The reference set is a list of measured contiguous blocks. Order-independent
steps (normalization statistics, GMM + BIC, kernel scorer calibration, the
unknown floor) use the pooled frames. Every time-dependent computation
(jump/gradual/drift/reconstruction/structural calibration and the per-frame
clean scores that define per-regime thresholds and the combined tau) is
evaluated INSIDE each block with the scorer's own per-frame functions; no
lookback crosses a block boundary, so no artificial jump or transition is
created by pooling blocks.

Math, thresholds and decision rule are unchanged: each block-aware
calibration pools exactly the per-frame quantities the original
``calibrate()`` would compute on that block alone, then applies the original
percentile rule. With a single block, every fitted quantity is bit-identical
to ``FrozenNSAD.fit`` (tests/smd/phase2a/test_phase2a_integrity.py).

Inference re-uses ``FrozenNSAD._infer`` unchanged (causal, on the original
timeline: official train tail as lookback + full test).
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from lambda3_detector.regime import RegimeAwareDetector
from lambda3_detector.regime.regime_detector import compute_robust_threshold
from lambda3_detector.streaming import (
    StreamingGradualScorer,
    StreamingJumpScorer,
    StreamingKernelScorer,
    StreamingReconstructionScorer,
    StreamingStructuralDriftScorer,
    StreamingStructuralScorer,
)

from tests.smd.nsad_wrapper import (FROZEN_CONFIG, FrozenNSAD,
                                    frozen_scorer_factories)

_SIG = (StreamingJumpScorer, StreamingGradualScorer, StreamingStructuralDriftScorer)


# ------------------------------------------------- block-aware calibration
def _cal_jump(s: StreamingJumpScorer, sigs: List[np.ndarray]):
    n = sum(len(x) for x in sigs)
    for w in s._window_sizes:
        if w >= n:
            s._thresholds[w] = float('inf')
            continue
        scores = np.concatenate([np.array([s._raw_at(sg, t, w) for t in range(len(sg))],
                                          dtype=np.float64) for sg in sigs])
        positive = scores[scores > 0]
        s._thresholds[w] = (float(np.percentile(positive, s._percentile))
                            if len(positive) > 5 else float('inf'))
    s._cal_done = True


def _cal_gradual(s: StreamingGradualScorer, sigs):
    scores = np.concatenate([np.array([s._raw_score(sg, t) for t in range(len(sg))],
                                      dtype=np.float64) for sg in sigs])
    positive = scores[scores > 0]
    s._threshold = (float(np.percentile(positive, s._percentile))
                    if len(positive) > 5 else float('inf'))
    s._cal_done = True


def _cal_drift(s: StreamingStructuralDriftScorer, sigs):
    allsig = np.concatenate(sigs)
    if len(allsig) == 0:
        s._ref_mean, s._threshold, s._cal_done = 0.0, float('inf'), True
        return
    s._ref_mean = float(np.mean(allsig))
    scores = np.concatenate([np.array([s._raw_score_at(sg, t) for t in range(len(sg))],
                                      dtype=np.float64) for sg in sigs])
    positive = scores[scores > 0]
    s._threshold = (float(np.percentile(positive, s._percentile))
                    if len(positive) > 5 else float('inf'))
    s._cal_done = True


def _cal_recon(s: StreamingReconstructionScorer, blocks):
    n_cal = sum(len(b) for b in blocks)
    if n_cal < s._W + 2:
        s._V, s._threshold, s._cal_done = None, float('inf'), True
        return
    rows = [s._delay_vec(B, t) for B in blocks for t in range(s._W - 1, len(B))]
    rows = [r for r in rows if r is not None]
    Z = np.asarray(rows, dtype=np.float64)
    if Z.shape[0] < 2:
        s._V, s._threshold, s._cal_done = None, float('inf'), True
        return
    s._mean = Z.mean(axis=0)
    try:
        _, _, Vt = np.linalg.svd(Z - s._mean, full_matrices=False)
    except np.linalg.LinAlgError:
        s._V, s._threshold, s._cal_done = None, float('inf'), True
        return
    k = max(1, min(s._n_components, Vt.shape[0] - 1))
    s._V = Vt[:k]
    residuals = np.array([s._residual(z) for z in Z], dtype=np.float64)
    positive = residuals[residuals > 1e-12]
    s._threshold = (float(np.percentile(positive, s._percentile))
                    if len(positive) > 5 else float('inf'))
    s._cal_done = True


def _cal_struct(s: StreamingStructuralScorer, blocks):
    n_cal = sum(len(b) for b in blocks)
    if n_cal < s._W + 2:
        s._threshold, s._cal_done = float('inf'), True
        return
    dists = np.array([s._step_distance(B, t) for B in blocks
                      for t in range(s._W, len(B))], dtype=np.float64)
    positive = dists[dists > 1e-12]
    if len(positive) < 5:
        s._threshold, s._cal_done = float('inf'), True
        return
    s._cal_mean = float(np.mean(positive))
    s._cal_std = float(np.std(positive)) + 1e-10
    z = (dists - s._cal_mean) / s._cal_std
    s._threshold = float(np.percentile(np.abs(z), s._percentile))
    s._cal_done = True


def block_calibrate(s, blocks: List[np.ndarray]):
    sigs = [B.mean(axis=1) for B in blocks]
    if isinstance(s, StreamingJumpScorer):
        _cal_jump(s, sigs)
    elif isinstance(s, StreamingGradualScorer):
        _cal_gradual(s, sigs)
    elif isinstance(s, StreamingStructuralDriftScorer):
        _cal_drift(s, sigs)
    elif isinstance(s, StreamingReconstructionScorer):
        _cal_recon(s, blocks)
    elif isinstance(s, StreamingStructuralScorer):
        _cal_struct(s, blocks)
    elif isinstance(s, StreamingKernelScorer):
        s.calibrate(np.vstack(blocks))          # order-independent
    else:
        raise TypeError(type(s))


def block_scores(s, blocks: List[np.ndarray]) -> np.ndarray:
    """Per-frame raw scores, each block scored as its own series."""
    out = []
    for B in blocks:
        src = B.mean(axis=1) if isinstance(s, _SIG) else B
        out.append(np.array([float(s.score(src, t)) for t in range(len(B))],
                            dtype=np.float64))
    return np.concatenate(out)


# ------------------------------------------------------------------ model
class BlockNSAD(FrozenNSAD):
    """Fit on a list of blocks; predict exactly like FrozenNSAD."""

    def fit_blocks(self, blocks: List[np.ndarray], lookback_train: np.ndarray):
        cfg = self.config
        det = RegimeAwareDetector(**cfg, scorer_factories=frozen_scorer_factories(
            cfg['percentile'], self.chunked_kernel))
        raw = [np.asarray(b, dtype=np.float64) for b in blocks]
        X = np.vstack(raw)
        # step 2: z-normalize with reference statistics (copied arithmetic)
        det.clean_mu = X.mean(axis=0)
        det.clean_sd = X.std(axis=0) + 1e-10
        nb = [(b - det.clean_mu) / det.clean_sd for b in raw]
        clean = np.vstack(nb)
        det.cal_clean_frames = len(clean)
        # step 3: GMM / BIC (order-independent)
        det.gmm, K_eff, det.bic_per_K = det._fit_gmm_adaptive(clean)
        det.K_eff = K_eff
        labels = det.gmm.predict(clean)
        # step 4: block-aware calibration
        det.scorers = [f() for f in det.scorer_factories]
        for s in det.scorers:
            block_calibrate(s, nb)
        # step 5: per-regime thresholds from block-wise clean scores
        det.thresholds_per_regime = {k: {} for k in range(K_eff)}
        cs = {s.name: block_scores(s, nb) for s in det.scorers}
        for k in range(K_eff):
            mk = labels == k
            n_k = int(mk.sum())
            if n_k < det.min_frames_per_regime:
                for s in det.scorers:
                    det.thresholds_per_regime[k][s.name] = float('inf')
                continue
            cap_k = det.cap_ratio if n_k >= det.cap_min_regime_size else float('inf')
            for s in det.scorers:
                sk = cs[s.name][mk]
                det.thresholds_per_regime[k][s.name] = compute_robust_threshold(
                    sk[sk > 1e-12], method=det.threshold_method,
                    percentile=det.percentile, iqr_k=det.iqr_k, mad_k=det.mad_k,
                    trim_fraction=det.trim_fraction, cap_ratio=cap_k,
                    cap_quantile=det.cap_quantile)
        # step 5b: combined calibration
        det.combined_tau = {k: 1.0 for k in range(K_eff)}
        if det.calibrate_combined:
            ratio = np.zeros((len(det.scorers), len(clean)))
            for j, s in enumerate(det.scorers):
                thr = np.array([det.thresholds_per_regime[int(k)].get(s.name, float('inf'))
                                for k in labels])
                ok = np.isfinite(thr) & (thr > 0)
                ratio[j] = np.where(ok, cs[s.name] / (thr + 1e-12), 0.0)
            comb = ratio.max(axis=0)
            for k in range(K_eff):
                sel = comb[labels == k]
                tau = compute_robust_threshold(
                    sel[sel > 1e-12], method=det.threshold_method,
                    percentile=det.percentile, iqr_k=det.iqr_k, mad_k=det.mad_k,
                    trim_fraction=det.trim_fraction, cap_ratio=det.cap_ratio,
                    cap_quantile=det.cap_quantile)
                if np.isfinite(tau) and tau > 0:
                    det.combined_tau[k] = float(tau)
        # step 7: in-sample unknown floor (production default, no guardrails)
        det.floor_dims = clean.shape[1]
        det.floor_gmm, det.floor_pca = det.gmm, None
        ll = det.gmm.score_samples(clean)
        det.ll_floor = float(np.percentile(ll, det.unknown_ll_percentile))
        self.det = det
        q75, q25 = np.percentile(ll, [75, 25])
        self.ll_clean_iqr = float(abs(q75 - q25)) + 1e-12
        self.train_norm = (np.asarray(lookback_train, dtype=np.float64)
                           - det.clean_mu) / det.clean_sd
        # in-sample reference outputs (for baseline-style diagnostics)
        self.ref_ll = ll
        self.ref_labels = labels
        self.ref_clean_scores = cs
        return self
