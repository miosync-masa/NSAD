"""Strict Train/Test wrapper around the frozen ``RegimeAwareDetector``.

Why a wrapper: ``RegimeAwareDetector.fit_predict(events, anomaly_mask)`` fits
AND predicts on one mixed series. SMD provides an official train half and a
holdout test half; concatenating them and masking test anomalies would leak
test labels and test content into normalization / GMM / thresholds (forbidden
by the Phase 1 plan §5). This wrapper therefore:

  fit(train)      -> calls the UNMODIFIED ``fit_predict(train, all-False mask)``
                     — every fitted quantity (clean_mu/sd, GMM+BIC, scorer
                     calibration, per-regime thresholds, combined tau,
                     ll_floor) is built from the official train half only.
                     Its return value is kept as the in-sample train output.
  predict(test)   -> re-applies the frozen fitted objects to test frames with
                     the identical per-frame arithmetic of fit_predict steps
                     6–7 (copied, not re-derived). No refit, no label input.

Causal lookback across the Train/Test boundary: SMD's test half is the
temporal continuation of the train half (official README), so the first
test frames are scored with the last ``LOOKBACK`` normalized train frames
prepended as history. Scorer windows reach back at most 500 + 125 + 1
frames (gradual scorer), so LOOKBACK=1000 is exactly equivalent to the full
train prefix (verified in tests/smd/test_smd_leakage.py).

Implementation-only optimizations (mathematically identical, verified):
  * ``ChunkedKernelScorer`` — StreamingKernelScorer whose calibration computes
    mean_{i,j} K(x_i, x_j) blockwise instead of materializing the n×n Gram
    matrix (n≈23–29k → 4–6.6 GB per array, several temporaries: does not fit
    in 15 GB). Same scorer, same numbers up to float summation order.
  * In predict(), jump/gradual/drift scorers receive the precomputed channel
    mean signal (1-D) instead of the (n, d) array: these scorers call
    ``events.mean(axis=1)`` on every call; passing the result is identical
    and removes an O(n^2) recomputation.

Severity margin (repository definition, tests/probes/test_downstream_policy.py
and tests/figures/make_figures.py): ``(ll_floor - ll) / IQR(ll_clean)`` with
the IQR taken over the clean (= train) log-likelihoods.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from lambda3_detector.regime import RegimeAwareDetector
from lambda3_detector.regime.regime_detector import SCORER_FACTORIES, SCORER_NAMES
from lambda3_detector.streaming import (
    StreamingGradualScorer,
    StreamingJumpScorer,
    StreamingKernelScorer,
    StreamingStructuralDriftScorer,
)

LOOKBACK = 1000
KERNEL_BLOCK = 2048

#: Frozen Phase 1 configuration (README recommended configuration).
#: calibrate_combined=True is the README recommendation, NOT the constructor
#: default (False). Every other argument is the constructor default, listed
#: explicitly so the manifest is complete.
FROZEN_CONFIG: Dict = dict(
    K='auto', K_max=5, mask_margin=50, margin_adaptive=False,
    margin_max=300, margin_max_exclusion_ratio=0.4,
    margin_recovery_window=30, margin_variance_ratio=2.0,
    percentile=99.0, threshold_method='trimmed_percentile',
    iqr_k=3.0, mad_k=2.5, trim_fraction=0.01, cap_ratio=5.0,
    cap_quantile=90.0, cap_min_regime_size=300,
    normalize=True, random_state=0, min_frames_per_regime=50,
    unknown_ll_percentile=0.5, calibrate_combined=True,
    floor_holdout_fraction=None, floor_reduce_dims=None,
)


class ChunkedKernelScorer(StreamingKernelScorer):
    """StreamingKernelScorer with a blockwise (memory-bounded) Gram mean.

    Only ``calibrate`` differs, and only in HOW mean(K) is accumulated.
    ``name`` is kept identical so per-scorer outputs keep their keys.
    """

    block = KERNEL_BLOCK

    @property
    def name(self) -> str:
        return 'StreamingKernelScorer'

    def _gram_mean(self, Xn: np.ndarray) -> float:
        n = Xn.shape[0]
        total = 0.0
        for i in range(0, n, self.block):
            A = Xn[i:i + self.block]
            for j in range(0, n, self.block):
                B = Xn[j:j + self.block]
                if self._kernel == 'polynomial':
                    K = (A @ B.T + self._coef0) ** self._degree
                elif self._kernel == 'rbf':
                    sa = np.sum(A * A, axis=1)
                    sb = np.sum(B * B, axis=1)
                    D2 = sa[:, None] + sb[None, :] - 2.0 * (A @ B.T)
                    K = np.exp(-self._gamma * np.maximum(D2, 0.0))
                else:
                    raise ValueError(f"unknown kernel: {self._kernel}")
                total += float(K.sum())
        return total / float(n * n)

    def calibrate(self, events_cal: np.ndarray) -> None:
        X = np.asarray(events_cal, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        n_cal, d = X.shape
        if n_cal < 5 or d < 1:
            self._threshold = float('inf')
            self._cal_done = True
            return
        self._mean_feat = X.mean(axis=0)
        self._std_feat = X.std(axis=0) + 1e-10
        Xn = (X - self._mean_feat) / self._std_feat
        self._events_cal = Xn
        self._mean_term = self._gram_mean(Xn)
        distances = np.array([self._distance(Xn[i]) for i in range(n_cal)],
                             dtype=np.float64)
        positive = distances[distances > 1e-12]
        if len(positive) > 5:
            self._threshold = float(np.percentile(positive, self._percentile))
        else:
            self._threshold = float('inf')
        self._cal_done = True


def frozen_scorer_factories(percentile: float = 99.0, chunked_kernel: bool = True):
    """The existing six scorers in canonical order; kernel optionally chunked."""
    out = []
    for name in SCORER_NAMES:
        if name == 'kernel' and chunked_kernel:
            out.append(lambda: ChunkedKernelScorer(
                kernel='polynomial', degree=3, coef0=1.0, percentile=percentile))
        else:
            out.append(SCORER_FACTORIES[name](percentile))
    return out


_SIGNAL_SCORERS = (StreamingJumpScorer, StreamingGradualScorer,
                   StreamingStructuralDriftScorer)


class FrozenNSAD:
    """fit on official train only; predict on holdout test (no labels)."""

    def __init__(self, config: Optional[Dict] = None, chunked_kernel: bool = True,
                 lookback: int = LOOKBACK):
        self.config = dict(FROZEN_CONFIG if config is None else config)
        self.chunked_kernel = chunked_kernel
        self.lookback = lookback
        self.det: Optional[RegimeAwareDetector] = None
        self.train_out: Optional[dict] = None
        self.train_norm: Optional[np.ndarray] = None
        self.ll_clean_iqr: float = float('nan')

    # ------------------------------------------------------------------ fit
    def fit(self, train: np.ndarray) -> 'FrozenNSAD':
        det = RegimeAwareDetector(
            **self.config,
            scorer_factories=frozen_scorer_factories(
                self.config['percentile'], self.chunked_kernel))
        mask = np.zeros(len(train), dtype=bool)          # train = clean reference
        self.train_out = det.fit_predict(np.asarray(train, dtype=np.float64), mask)
        self.det = det
        self.train_norm = (np.asarray(train, dtype=np.float64)
                           - det.clean_mu) / det.clean_sd
        ll = self.train_out['log_likelihood']
        q75, q25 = np.percentile(ll, [75, 25])
        self.ll_clean_iqr = float(abs(q75 - q25)) + 1e-12
        self.train_out['severity_margin'] = self.margin(ll)
        return self

    def margin(self, ll: np.ndarray) -> np.ndarray:
        return (self.det.ll_floor - ll) / self.ll_clean_iqr

    # -------------------------------------------------------------- predict
    def _infer(self, buf: np.ndarray, start: int) -> dict:
        """Steps 6–7 of fit_predict applied to frames buf[start:] using only
        buf[:t+1] at each t. Arithmetic copied from regime_detector.py."""
        det = self.det
        n_all = len(buf)
        idx = np.arange(start, n_all)
        Xq = buf[start:]
        regimes = det.gmm.predict(Xq).astype(np.int32)
        sig = buf.mean(axis=1)
        combined = np.zeros(len(idx), dtype=np.float64)
        per_scorer = {s.name: np.zeros(len(idx)) for s in det.scorers}
        for i, t in enumerate(idx):
            k = int(regimes[i])
            best_ratio = 0.0
            for s in det.scorers:
                src = sig if isinstance(s, _SIGNAL_SCORERS) else buf
                raw = float(s.score(src, int(t)))
                per_scorer[s.name][i] = raw
                thr = det.thresholds_per_regime[k].get(s.name, float('inf'))
                if thr > 0 and np.isfinite(thr):
                    ratio = raw / (thr + 1e-12)
                    if ratio > best_ratio:
                        best_ratio = ratio
            combined[i] = best_ratio / det.combined_tau[k]
        binary = (combined >= 1.0).astype(np.int32)
        if det.floor_pca is not None:          # not used by the frozen config
            ll = det.floor_gmm.score_samples(det.floor_pca.transform(Xq))
        else:
            ll = det.floor_gmm.score_samples(Xq)
        unknown = ll < det.ll_floor
        proba = det.gmm.predict_proba(Xq)
        state = np.where(unknown, 2, binary).astype(np.int32)
        return dict(score=combined, binary=binary, log_likelihood=ll,
                    unknown_mask=unknown, regime_confidence=proba.max(axis=1),
                    regime_proba=proba, state=state, per_scorer=per_scorer,
                    regimes=regimes, severity_margin=self.margin(ll))

    def predict(self, test: np.ndarray, lookback: Optional[int] = None) -> dict:
        """Predict holdout frames. Fitted state is read-only here."""
        L = self.lookback if lookback is None else lookback
        det = self.det
        Xt = (np.asarray(test, dtype=np.float64) - det.clean_mu) / det.clean_sd
        hist = self.train_norm[len(self.train_norm) - min(L, len(self.train_norm)):]
        buf = np.vstack([hist, Xt])
        return self._infer(buf, len(hist))

    def predict_train_replay(self) -> dict:
        """Re-run the inference path on train (cold start) — used to prove
        the copied inference path equals fit_predict's own output."""
        return self._infer(self.train_norm, 0)

    # ------------------------------------------------------------ manifest
    def fitted_summary(self) -> dict:
        det = self.det
        return dict(
            K_eff=int(det.K_eff), bic_per_K={int(k): float(v) for k, v in
                                             det.bic_per_K.items()},
            ll_floor=float(det.ll_floor), ll_clean_iqr=self.ll_clean_iqr,
            combined_tau={int(k): float(v) for k, v in det.combined_tau.items()},
            thresholds_per_regime={int(k): {n: float(v) for n, v in d.items()}
                                   for k, d in det.thresholds_per_regime.items()},
            cal_clean_frames=int(det.cal_clean_frames),
            floor_dims=int(det.floor_dims),
            gmm_weights=det.gmm.weights_.tolist(),
        )
