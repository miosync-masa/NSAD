"""External Context-Conditioned Reference Selection & Streaming Orchestration Layer for NSAD V5.2.1.

Design Principles (NSAD V5.2.1 x Phase 2 Command Conditioning):
  1. **Zero Modification to Frozen V5.2.1 Core (`lambda3_detector/` @ `24d47b3`)**:
     Composes only public/frozen V5.2.1 components:
       - `RegimeAwareDetector`, `compute_robust_threshold`, `build_scorer_factories`
       - `RegimeMoments`, `SpatialMomentDiagnosis`, `TwoStageOrthoCUSUM`
       - `NSADStreamingEngine`, `StatefulGate1Engine`, `StatefulTwoStageCUSUM`,
         `StatefulEpisodeLifecycleManager`, `StreamingEngineChunkResult`
  2. **Four Controlled Experimental Arms (`M0`, `M1`, `M2`, `M3`)**:
       - `M0`: Unconditioned single-regime (`K=1`) frozen `NSADStreamingEngine`
       - `M1`: Unconditioned unsupervised GMM (`K='auto'`) frozen `NSADStreamingEngine`
       - `M2`: Known causal command tag `c_t` conditioning + `K=1` normal reference per tag
       - `M3`: Known causal command tag `c_t` conditioning + `K='auto'` unsupervised GMM per tag
  3. **Exact Reduction Property (`|C| = 1`)**:
     When a single constant tag `c_t == 'ALL'` is supplied on every frame, `M2` reduces to `M0`
     and `M3` reduces to `M1` to IEEE-754 floating-point precision.
  4. **Explicit Unseen / Under-Sampled Context Governance (`OP_CONTEXT_UNSEEN_OR_THIN_HOLD`)**:
     Tags with `< min_context_ref_frames` in Reference are never fitted with extrapolated thresholds
     and never converted into normal judgments (`hold_mask = True`, `normal_confirmed_mask = False`).
     Tags select a normal reference; they are NEVER an exemption/alibi for abnormal behavior.
  5. **Strict Non-Erasure State Inheritance Across Context Switches**:
     When `c_{t-1} -> c_t` switches (or pauses across `HOLD` frames):
       - Gate 1's 1024-frame causal ring and `Gradual` trend deques continue unbroken in
         floor-protected context-residual coordinates (`SCALE_FLOOR_RATIO = 0.05`).
       - `StatefulTwoStageCUSUM` Stage-1/Stage-2 accumulators, wakeup EWMA, scout blocks,
         token buckets, and `frozen_cumulative_ledger` continue unbroken in shared `Z_g2`
         coordinates (zero reset, zero erasure of historical deviation!).
       - `CausalRegimeRingBuffer` maintains pure per-`(context, subregime)` background pools
         indexed by composite regime ID `r_t = offset(c_t) + k_t` with real global valid-frame
         indices so disjoint visits never form synthetic 1-lag jumps.
       - Open candidate episodes and notification coalescing tickets span context switches seamlessly.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from types import SimpleNamespace
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from lambda3_detector.gate2 import (
    NSADStreamingEngine,
    OP_COMM_LOSS_GAP,
    OP_OBSERVED_ALARM,
    OP_OBSERVED_NORMAL,
    OP_OBSERVED_UNKNOWN_REGIME,
    OP_REFERENCE_INSUFFICIENT_HOLD,
    OP_REJECTED_DUPLICATE,
    OP_REJECTED_OUT_OF_ORDER,
    OP_UNOBSERVABLE_MISSING,
    RegimeMoments,
    SpatialMomentDiagnosis,
    StreamingEngineChunkResult,
    TwoStageOrthoCUSUM,
)
from lambda3_detector.gate2.episode_triage import (
    EpisodeDiagnosisRecord,
    EpisodeLifecycleDecision,
)
from lambda3_detector.gate2.streaming_engine import (
    OPERATIONAL_STATUSES,
    StatefulEpisodeLifecycleManager,
    StatefulGate1Engine,
    StatefulTwoStageCUSUM,
    _nbytes_nested,
)
from lambda3_detector.regime import (
    RegimeAwareDetector,
    SCORER_FACTORIES,
    SCORER_NAMES,
    compute_robust_threshold,
)
from lambda3_detector.streaming import (
    StreamingGradualScorer,
    StreamingJumpScorer,
    StreamingKernelScorer,
    StreamingReconstructionScorer,
    StreamingStructuralDriftScorer,
    StreamingStructuralScorer,
)

# Inherited from `phase2_embedded/phase2/baseline.py` (`SCALE_FLOOR_RATIO = 0.05`)
SCALE_FLOOR_RATIO = 0.05
OP_CONTEXT_UNSEEN_OR_THIN_HOLD = "CONTEXT_UNSEEN_OR_THIN_HOLD"

CONTEXT_OPERATIONAL_STATUSES = OPERATIONAL_STATUSES + (OP_CONTEXT_UNSEEN_OR_THIN_HOLD,)


def _to_1d_fast(events: np.ndarray) -> np.ndarray:
    arr = np.asarray(events, dtype=np.float64)
    return arr.mean(axis=1) if arr.ndim > 1 else arr.ravel()


def _delay_embed_2d(X: np.ndarray, W: int) -> np.ndarray:
    """Exact vectorized equivalent of `[X[t - W + 1 : t + 1].reshape(-1) for t in range(W - 1, len(X))]`."""
    n, d = X.shape
    wins = np.lib.stride_tricks.sliding_window_view(X, W, axis=0)  # (n - W + 1, d, W)
    return np.ascontiguousarray(wins.transpose(0, 2, 1)).reshape(n - W + 1, W * d)


class FastJumpScorer(StreamingJumpScorer):
    """Exact O(N) vectorized equivalent of `StreamingJumpScorer` for large-N reference fitting."""

    @property
    def name(self) -> str:
        return "StreamingJumpScorer"

    @staticmethod
    def _window_raw_vec(sig: np.ndarray, w: int) -> np.ndarray:
        n = len(sig)
        out = np.zeros(n, dtype=np.float64)
        lim = min(w, n)
        for t in range(2, lim):
            seg = sig[0:t]
            out[t] = abs(float(sig[t]) - float(np.mean(seg))) / (float(np.std(seg)) + 1e-12)
        if n > w:
            wins = np.lib.stride_tricks.sliding_window_view(sig[:-1], w)
            mu = wins.mean(axis=1)
            sd = wins.std(axis=1) + 1e-12
            out[w:] = np.abs(sig[w:] - mu) / sd
        return out

    def _score_all(self, events: np.ndarray) -> np.ndarray:
        sig = _to_1d_fast(events)
        n = len(sig)
        best = np.zeros(n, dtype=np.float64)
        for w in self._window_sizes:
            thr = self._thresholds.get(w, float("inf"))
            if not np.isfinite(thr) or thr <= 0.0:
                continue
            r = self._window_raw_vec(sig, w) / (thr + 1e-12)
            best = np.maximum(best, r)
        return best

    def calibrate(self, events_cal: np.ndarray) -> None:
        sig = _to_1d_fast(events_cal)
        n = len(sig)
        raw_by_w: Dict[int, np.ndarray] = {}
        for w in self._window_sizes:
            if w >= n:
                self._thresholds[w] = float("inf")
                continue
            scores = self._window_raw_vec(sig, w)
            raw_by_w[w] = scores
            positive = scores[scores > 0.0]
            if len(positive) > 5:
                self._thresholds[w] = float(np.percentile(positive, self._percentile))
            else:
                self._thresholds[w] = float("inf")
        self._cal_done = True
        best = np.zeros(n, dtype=np.float64)
        for w, scores in raw_by_w.items():
            thr = self._thresholds.get(w, float("inf"))
            if np.isfinite(thr) and thr > 0.0:
                best = np.maximum(best, scores / (thr + 1e-12))
        self._cache_arr = events_cal
        self._cache_vec = best

    def score(self, events: np.ndarray, t: int) -> float:
        if getattr(self, "_cache_arr", None) is not events:
            self._cache_arr = events
            self._cache_vec = self._score_all(events)
        return float(self._cache_vec[t])


class FastGradualScorer(StreamingGradualScorer):
    """Exact O(N) vectorized equivalent of `StreamingGradualScorer` for large-N reference fitting."""

    @property
    def name(self) -> str:
        return "StreamingGradualScorer"

    def _compute_all(self, sig: np.ndarray) -> np.ndarray:
        n = len(sig)
        best = np.zeros(n, dtype=np.float64)
        if n < 2:
            return best
        for w in self._window_sizes:
            if w >= n:
                continue
            tr = np.zeros(n, dtype=np.float64)
            for t in range(min(w - 1, n)):
                tr[t] = self._trend_at(sig, t, w)
            wts = self._weights[w]
            wts_norm = wts / wts.sum()
            wins = np.lib.stride_tricks.sliding_window_view(sig, w)
            tr[w - 1 :] = wins @ wts_norm

            g = np.zeros(n, dtype=np.float64)
            g[1:] = np.abs(tr[1:] - tr[:-1])
            cs = np.concatenate(([0.0], np.cumsum(g)))
            lookback = max(2, w // 4)
            t0 = max(1, w // 2)
            t_arr = np.arange(t0, n)
            s_arr = np.maximum(1, t_arr - lookback + 1)
            sust = (cs[t_arr + 1] - cs[s_arr]) / (t_arr - s_arr + 1).astype(np.float64)
            best[t0:] = np.maximum(best[t0:], sust)
        return best

    def calibrate(self, events_cal: np.ndarray) -> None:
        sig = _to_1d_fast(events_cal)
        scores = self._compute_all(sig)
        positive = scores[scores > 0.0]
        if len(positive) > 5:
            self._threshold = float(np.percentile(positive, self._percentile))
        else:
            self._threshold = float("inf")
        self._cal_done = True
        self._cache_arr = events_cal
        self._cache_vec = scores

    def score(self, events: np.ndarray, t: int) -> float:
        if getattr(self, "_cache_arr", None) is not events:
            self._cache_arr = events
            self._cache_vec = self._compute_all(_to_1d_fast(events))
        return float(self._cache_vec[t])


class FastDriftScorer(StreamingStructuralDriftScorer):
    """Exact O(N) cumulative-sum equivalent of `StreamingStructuralDriftScorer`."""

    @property
    def name(self) -> str:
        return "StreamingStructuralDriftScorer"

    def _compute_all(self, sig: np.ndarray) -> np.ndarray:
        n = len(sig)
        out = np.zeros(n, dtype=np.float64)
        if n < self._min_window:
            return out
        cs = np.concatenate(([0.0], np.cumsum(sig)))
        t_arr = np.arange(self._min_window - 1, n)
        s_arr = np.maximum(0, t_arr - self._W + 1)
        local = (cs[t_arr + 1] - cs[s_arr]) / (t_arr - s_arr + 1).astype(np.float64)
        out[self._min_window - 1 :] = np.abs(local - self._ref_mean)
        return out

    def calibrate(self, events_cal: np.ndarray) -> None:
        sig = _to_1d_fast(events_cal)
        if len(sig) == 0:
            self._ref_mean = 0.0
            self._threshold = float("inf")
            self._cal_done = True
            return
        self._ref_mean = float(np.mean(sig))
        scores = self._compute_all(sig)
        positive = scores[scores > 0.0]
        if len(positive) > 5:
            self._threshold = float(np.percentile(positive, self._percentile))
        else:
            self._threshold = float("inf")
        self._cal_done = True
        self._cache_arr = events_cal
        self._cache_vec = scores

    def score(self, events: np.ndarray, t: int) -> float:
        if getattr(self, "_cache_arr", None) is not events:
            self._cache_arr = events
            self._cache_vec = self._compute_all(_to_1d_fast(events))
        return float(self._cache_vec[t])


class FastReconScorer(StreamingReconstructionScorer):
    """Exact vectorized delay-embedding SVD equivalent of `StreamingReconstructionScorer`."""

    @property
    def name(self) -> str:
        return "StreamingReconstructionScorer"

    def _compute_all(self, events: np.ndarray) -> np.ndarray:
        X = np.asarray(events, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        n = len(X)
        out = np.zeros(n, dtype=np.float64)
        if not self._cal_done or self._V is None or self._mean is None or n < self._W:
            return out
        Z = _delay_embed_2d(X, self._W)
        Zc = Z - self._mean
        recon = (Zc @ self._V.T) @ self._V
        out[self._W - 1 :] = np.linalg.norm(Zc - recon, axis=1)
        return out

    def calibrate(self, events_cal: np.ndarray) -> None:
        X = np.asarray(events_cal, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        n_cal = len(X)
        if n_cal < self._W + 2:
            self._V = None
            self._threshold = float("inf")
            self._cal_done = True
            return
        Z = _delay_embed_2d(X, self._W)
        if Z.shape[0] < 2:
            self._V = None
            self._threshold = float("inf")
            self._cal_done = True
            return
        self._mean = Z.mean(axis=0)
        Zc = Z - self._mean
        try:
            _, _, Vt = np.linalg.svd(Zc, full_matrices=False)
        except np.linalg.LinAlgError:
            self._V = None
            self._threshold = float("inf")
            self._cal_done = True
            return
        k = max(1, min(self._n_components, Vt.shape[0] - 1))
        self._V = Vt[:k]
        recon = (Zc @ self._V.T) @ self._V
        residuals = np.linalg.norm(Zc - recon, axis=1)
        positive = residuals[residuals > 1e-12]
        if len(positive) > 5:
            self._threshold = float(np.percentile(positive, self._percentile))
        else:
            self._threshold = float("inf")
        self._cal_done = True
        full_scores = np.zeros(n_cal, dtype=np.float64)
        full_scores[self._W - 1 :] = residuals
        self._cache_arr = events_cal
        self._cache_vec = full_scores

    def score(self, events: np.ndarray, t: int) -> float:
        if getattr(self, "_cache_arr", None) is not events:
            self._cache_arr = events
            self._cache_vec = self._compute_all(events)
        return float(self._cache_vec[t])


class FastStructuralScorer(StreamingStructuralScorer):
    """Exact vectorized delay-trajectory step-distance equivalent of `StreamingStructuralScorer`."""

    @property
    def name(self) -> str:
        return "StreamingStructuralScorer"

    def _compute_all(self, events: np.ndarray) -> np.ndarray:
        X = np.asarray(events, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        n = len(X)
        if not self._cal_done:
            return np.zeros(n, dtype=np.float64)
        zero_z = abs((0.0 - self._cal_mean) / self._cal_std)
        out = np.full(n, zero_z, dtype=np.float64)
        if n <= self._W:
            return out
        Z = _delay_embed_2d(X, self._W)
        dists = np.linalg.norm(Z[1:] - Z[:-1], axis=1)
        out[self._W :] = np.abs((dists - self._cal_mean) / self._cal_std)
        return out

    def calibrate(self, events_cal: np.ndarray) -> None:
        X = np.asarray(events_cal, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        n_cal = len(X)
        if n_cal < self._W + 2:
            self._threshold = float("inf")
            self._cal_done = True
            return
        Z = _delay_embed_2d(X, self._W)
        dists = np.linalg.norm(Z[1:] - Z[:-1], axis=1)
        positive = dists[dists > 1e-12]
        if len(positive) < 5:
            self._threshold = float("inf")
            self._cal_done = True
            return
        self._cal_mean = float(np.mean(positive))
        self._cal_std = float(np.std(positive)) + 1e-10
        z_scores = np.abs((dists - self._cal_mean) / self._cal_std)
        self._threshold = float(np.percentile(z_scores, self._percentile))
        self._cal_done = True
        zero_z = abs((0.0 - self._cal_mean) / self._cal_std)
        full_scores = np.full(n_cal, zero_z, dtype=np.float64)
        full_scores[self._W :] = z_scores
        self._cache_arr = events_cal
        self._cache_vec = full_scores

    def score(self, events: np.ndarray, t: int) -> float:
        if getattr(self, "_cache_arr", None) is not events:
            self._cache_arr = events
            self._cache_vec = self._compute_all(events)
        return float(self._cache_vec[t])


class Poly3FastKernelScorer(StreamingKernelScorer):
    """Exact O(N_cal d^3) / O(1)-Gram-memory algebraic equivalent of degree-3 `StreamingKernelScorer`."""

    @property
    def name(self) -> str:
        return "StreamingKernelScorer"

    def _compute_all_poly3(self, events: np.ndarray) -> np.ndarray:
        X = np.asarray(events, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        n, d = X.shape
        if not self._cal_done or not hasattr(self, "_p3_M3") or n == 0:
            return np.zeros(n, dtype=np.float64)
        Xn = (X - self._mean_feat) / self._std_feat
        c = float(self._coef0)
        cross_all = np.empty(n, dtype=np.float64)
        blk = 2048
        for i0 in range(0, n, blk):
            Xc = Xn[i0 : i0 + blk]
            Xc2 = (Xc[:, :, None] * Xc[:, None, :]).reshape(len(Xc), d * d)
            t1 = Xc @ self._p3_mu1
            t2 = np.sum((Xc @ self._p3_M2) * Xc, axis=1)
            t3 = np.sum((Xc2 @ self._p3_M3) * Xc, axis=1)
            cross_all[i0 : i0 + len(Xc)] = (c ** 3) + 3.0 * (c ** 2) * t1 + 3.0 * c * t2 + t3
        kxx = (np.sum(Xn * Xn, axis=1) + c) ** 3
        return np.sqrt(np.maximum(kxx - 2.0 * cross_all + self._mean_term, 0.0))

    def calibrate(self, events_cal: np.ndarray) -> None:
        X = np.asarray(events_cal, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        n_cal, d = X.shape
        if n_cal < 5 or d < 1:
            self._threshold = float("inf")
            self._cal_done = True
            return
        if self._kernel != "polynomial" or int(self._degree) != 3:
            super().calibrate(X)
            return

        self._mean_feat = X.mean(axis=0)
        self._std_feat = X.std(axis=0) + 1e-10
        Xn = (X - self._mean_feat) / self._std_feat
        self._events_cal = Xn

        c = float(self._coef0)
        self._p3_mu1 = Xn.mean(axis=0)
        self._p3_M2 = (Xn.T @ Xn) / float(n_cal)
        M3 = np.zeros((d * d, d), dtype=np.float64)
        blk = 2048
        for i0 in range(0, n_cal, blk):
            Xc = Xn[i0 : i0 + blk]
            Xc2 = (Xc[:, :, None] * Xc[:, None, :]).reshape(len(Xc), d * d)
            M3 += Xc2.T @ Xc
        M3 /= float(n_cal)
        self._p3_M3 = M3

        cross_all = np.empty(n_cal, dtype=np.float64)
        for i0 in range(0, n_cal, blk):
            Xc = Xn[i0 : i0 + blk]
            Xc2 = (Xc[:, :, None] * Xc[:, None, :]).reshape(len(Xc), d * d)
            t1 = Xc @ self._p3_mu1
            t2 = np.sum((Xc @ self._p3_M2) * Xc, axis=1)
            t3 = np.sum((Xc2 @ M3) * Xc, axis=1)
            cross_all[i0 : i0 + len(Xc)] = (c ** 3) + 3.0 * (c ** 2) * t1 + 3.0 * c * t2 + t3

        self._mean_term = float(np.mean(cross_all))
        kxx = (np.sum(Xn * Xn, axis=1) + c) ** 3
        distances = np.sqrt(np.maximum(kxx - 2.0 * cross_all + self._mean_term, 0.0))
        positive = distances[distances > 1e-12]
        if len(positive) > 5:
            self._threshold = float(np.percentile(positive, self._percentile))
        else:
            self._threshold = float("inf")
        self._cal_done = True
        self._cache_arr = events_cal
        self._cache_vec = distances

    def _distance(self, x_norm: np.ndarray) -> float:
        if hasattr(self, "_p3_M3"):
            c = float(self._coef0)
            kxx = (float(np.dot(x_norm, x_norm)) + c) ** 3
            t1 = float(np.dot(x_norm, self._p3_mu1))
            t2 = float(np.dot(x_norm @ self._p3_M2, x_norm))
            t3 = float(np.dot(np.outer(x_norm, x_norm).ravel(), self._p3_M3 @ x_norm))
            cross = (c ** 3) + 3.0 * (c ** 2) * t1 + 3.0 * c * t2 + t3
            return float(np.sqrt(max(kxx - 2.0 * cross + self._mean_term, 0.0)))
        return super()._distance(x_norm)

    def score(self, events: np.ndarray, t: int) -> float:
        if hasattr(self, "_p3_M3"):
            if getattr(self, "_cache_arr", None) is not events:
                self._cache_arr = events
                self._cache_vec = self._compute_all_poly3(events)
            return float(self._cache_vec[t])
        return super().score(events, t)


def poly3_fast_scorer_factories(percentile: float = 99.0) -> List[Callable]:
    """Canonical 6 frozen NSAD scorers with exact vectorized O(N) calibration & score caching."""
    fast_map: Dict[str, Callable[[], object]] = {
        "jump": lambda: FastJumpScorer(window_sizes=[5, 20, 50, 200], percentile=percentile),
        "gradual": lambda: FastGradualScorer(window_sizes=[50, 200, 500], percentile=percentile),
        "drift": lambda: FastDriftScorer(local_window=200, percentile=percentile),
        "kernel": lambda: Poly3FastKernelScorer(
            kernel="polynomial", degree=3, coef0=1.0, percentile=percentile
        ),
        "recon": lambda: FastReconScorer(n_components=5, delay_window=20, percentile=percentile),
        "struct": lambda: FastStructuralScorer(delay_window=20, percentile=percentile),
    }
    return [fast_map.get(name, SCORER_FACTORIES[name](percentile)) for name in SCORER_NAMES]


@dataclass
class PerContextNormalModel:
    """Frozen normal reference structure for a single supported causal command tag `c`."""

    tag: str
    n_ref_frames: int
    regime_offset: int
    k_eff: int
    mu_in_z: np.ndarray          # (d,) mean in global standardized Z coordinates
    sd_in_z_floored: np.ndarray  # (d,) floor-protected scale in Z coordinates
    inv_sd_in_z: np.ndarray      # (d,) 1 / sd_in_z_floored
    det: RegimeAwareDetector     # fitted on Z_global[mask_c] with normalize=False
    ll_floor: float
    ll_clean_iqr: float
    fast_gmm_ok: bool = False
    gmm_means: Optional[np.ndarray] = None
    gmm_prec_chol: Optional[np.ndarray] = None
    gmm_const: Optional[np.ndarray] = None
    fgmm_k: int = 0
    fgmm_means: Optional[np.ndarray] = None
    fgmm_prec_chol: Optional[np.ndarray] = None
    fgmm_const: Optional[np.ndarray] = None

    @staticmethod
    def _prep_chol(gmm_obj: object, d: int) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray]:
        means = np.asarray(gmm_obj.means_, dtype=np.float64)
        pchol = np.asarray(gmm_obj.precisions_cholesky_, dtype=np.float64)
        k_n = means.shape[0]
        log_w = np.log(np.maximum(np.asarray(gmm_obj.weights_, dtype=np.float64), 1e-300))
        log_det = np.array(
            [float(np.sum(np.log(np.diag(pchol[k])))) for k in range(k_n)],
            dtype=np.float64,
        )
        cst = log_w - 0.5 * float(d) * np.log(2.0 * np.pi) + log_det
        return k_n, means, pchol, cst

    def __post_init__(self) -> None:
        gmm = self.det.gmm
        fgmm = self.det.floor_gmm if self.det.floor_gmm is not None else gmm
        d = len(self.mu_in_z)
        self.fast_gmm_ok = bool(
            self.det.floor_pca is None
            and hasattr(gmm, "precisions_cholesky_")
            and gmm.precisions_cholesky_.ndim == 3
            and hasattr(fgmm, "precisions_cholesky_")
            and fgmm.precisions_cholesky_.ndim == 3
        )
        if self.fast_gmm_ok:
            _, self.gmm_means, self.gmm_prec_chol, self.gmm_const = self._prep_chol(gmm, d)
            if fgmm is gmm:
                self.fgmm_k = self.k_eff
                self.fgmm_means = self.gmm_means
                self.fgmm_prec_chol = self.gmm_prec_chol
                self.fgmm_const = self.gmm_const
            else:
                self.fgmm_k, self.fgmm_means, self.fgmm_prec_chol, self.fgmm_const = self._prep_chol(
                    fgmm, d
                )

    def eval_gmm(
        self, Z_g1_sub: np.ndarray, *, canonical_rows: bool = False
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate sub-regime assignment, log-likelihood, unknown mask, and severity margin."""
        # Calibration calls retain the historical vectorized arithmetic. Runtime
        # calls opt into the same one-row path for every chunk/tag-group size.
        if canonical_rows and len(Z_g1_sub) > 1:
            rows = [self.eval_gmm(Z_g1_sub[i:i + 1]) for i in range(len(Z_g1_sub))]
            return tuple(np.concatenate([row[j] for row in rows]) for j in range(5))

        if (
            self.fast_gmm_ok
            and self.gmm_means is not None
            and self.gmm_prec_chol is not None
            and self.gmm_const is not None
            and self.fgmm_means is not None
            and self.fgmm_prec_chol is not None
            and self.fgmm_const is not None
        ):
            m = Z_g1_sub.shape[0]
            wlp = np.empty((m, self.k_eff), dtype=np.float64)
            for k in range(self.k_eff):
                yk = (Z_g1_sub - self.gmm_means[k]) @ self.gmm_prec_chol[k]
                wlp[:, k] = self.gmm_const[k] - 0.5 * np.sum(yk * yk, axis=1)
            local_k = np.argmax(wlp, axis=1).astype(np.int32)
            max_w = np.max(wlp, axis=1, keepdims=True)
            exp_s = np.exp(wlp - max_w)
            sum_e = np.sum(exp_s, axis=1, keepdims=True)
            conf = (exp_s / sum_e).max(axis=1)
            if self.fgmm_means is self.gmm_means:
                ll = (max_w + np.log(sum_e))[:, 0]
            else:
                fwlp = np.empty((m, self.fgmm_k), dtype=np.float64)
                for k in range(self.fgmm_k):
                    yk = (Z_g1_sub - self.fgmm_means[k]) @ self.fgmm_prec_chol[k]
                    fwlp[:, k] = self.fgmm_const[k] - 0.5 * np.sum(yk * yk, axis=1)
                fmax = np.max(fwlp, axis=1, keepdims=True)
                ll = (fmax + np.log(np.sum(np.exp(fwlp - fmax), axis=1, keepdims=True)))[:, 0]
        else:
            local_k = self.det.gmm.predict(Z_g1_sub).astype(np.int32)
            if self.det.floor_pca is not None:
                ll = self.det.floor_gmm.score_samples(self.det.floor_pca.transform(Z_g1_sub))
            else:
                ll = self.det.floor_gmm.score_samples(Z_g1_sub)
            conf = self.det.gmm.predict_proba(Z_g1_sub).max(axis=1)
        comp_reg = local_k + int(self.regime_offset)
        unk = ll < self.ll_floor
        margin = (self.ll_floor - ll) / self.ll_clean_iqr
        return comp_reg, ll, unk, conf, margin


@dataclass
class ContextConditionedFitBundle:
    """Complete fitted normal model bundle for `ContextConditionedNSADEngine`."""

    arm_name: str
    k_mode: Union[int, str]
    feature_names: Tuple[str, ...]
    min_context_ref_frames: int
    clean_mu: np.ndarray
    g1_clean_sd: np.ndarray
    g2_safe_sd: np.ndarray
    dead_channels: np.ndarray
    single_passthrough: bool
    supported_contexts: Dict[str, PerContextNormalModel]
    unsupported_ref_counts: Dict[str, int]
    total_composite_regimes: int
    composite_regime_to_tag: Dict[int, str]
    scorer_carrier_g1_ref: object
    thr_matrix: np.ndarray
    thr_valid: np.ndarray
    combined_tau: np.ndarray
    spatial_diag: SpatialMomentDiagnosis
    cusum_model: TwoStageOrthoCUSUM
    gate1_lookback_eps: np.ndarray
    cusum_lookback_Z: np.ndarray
    cusum_lookback_regimes: np.ndarray
    ring_lookback_Z: np.ndarray
    ring_lookback_regimes: np.ndarray

    def model_footprint_bytes(self) -> int:
        return _nbytes_nested(self)


def build_frozen_unconditioned_engine(
    X_ref: np.ndarray,
    *,
    K: Union[int, str],
    feature_names: Sequence[str],
    expected_sampling_interval: float = 10.0,
    comm_loss_gap_multiplier: float = 3.5,
    floor_holdout_fraction: Optional[float] = 0.25,
    percentile: float = 99.0,
    unknown_ll_percentile: float = 0.5,
    min_frames_per_regime: int = 50,
    extra_silent_audit_budget: float = 0.02,
    random_state: int = 0,
    seed_lookback: bool = True,
    enable_retrospective_v51_triage: bool = True,
) -> Tuple[NSADStreamingEngine, Dict[str, object]]:
    """Build exact unmodified V5.2.1 `NSADStreamingEngine` for arms `M0` (`K=1`) and `M1` (`K='auto'`)."""
    X_clean = np.asarray(X_ref, dtype=np.float64)
    finite_mask = np.all(np.isfinite(X_clean), axis=1)
    X_clean = X_clean[finite_mask]
    d = X_clean.shape[1]
    fn_tuple = tuple(str(x) for x in feature_names)

    det = RegimeAwareDetector(
        K=K,
        calibrate_combined=True,
        percentile=percentile,
        threshold_method="trimmed_percentile",
        unknown_ll_percentile=unknown_ll_percentile,
        min_frames_per_regime=min_frames_per_regime,
        floor_holdout_fraction=floor_holdout_fraction,
        scorer_factories=poly3_fast_scorer_factories(percentile),
        random_state=random_state,
    )
    ref_out = det.fit_predict(X_clean, np.zeros(len(X_clean), dtype=bool))
    ll_ref = ref_out["log_likelihood"]
    q75, q25 = np.percentile(ll_ref, [75.0, 25.0])
    ll_clean_iqr = float(abs(q75 - q25)) + 1e-12
    Z_ref_g1 = (X_clean - det.clean_mu) / det.clean_sd

    g1_ref = SimpleNamespace(
        det=det,
        ll_clean_iqr=ll_clean_iqr,
        train_norm=(Z_ref_g1 if seed_lookback else None),
        feature_names=fn_tuple,
    )

    raw_sd = X_clean.std(axis=0)
    dead = raw_sd <= 1e-8
    safe_sd = np.where(dead, 1.0, det.clean_sd)
    Z_ref_g2 = (X_clean - det.clean_mu) / safe_sd
    ref_regimes = det.gmm.predict(Z_ref_g1).astype(np.int32)

    scale_fix = np.where(dead, det.clean_sd / safe_sd, 1.0)
    covs = np.asarray(det.gmm.covariances_, dtype=np.float64).copy()
    if np.any(dead):
        covs = covs * (scale_fix[None, :, None] * scale_fix[None, None, :])
    moments = RegimeMoments.from_means_covs(
        np.asarray(det.gmm.means_, dtype=np.float64) * scale_fix[None, :],
        covs,
        np.asarray(det.gmm.weights_, dtype=np.float64),
        reg_lambda=1e-3,
    )

    spatial_diag = SpatialMomentDiagnosis(
        moments=moments,
        min_reference_windows=30,
        z_threshold=4.0,
        estimator_mode="E_regime_ring_multiresolution",
        base_window_size=32,
        long_window_size=max(64, 2 * d),
        ring_saddle_frames=2,
    ).fit([Z_ref_g2], reference_regimes=[ref_regimes])

    cusum_blocks = [Z_ref_g2[i : i + 2000] for i in range(0, len(Z_ref_g2), 2000)]
    regime_blocks = [ref_regimes[i : i + 2000] for i in range(0, len(ref_regimes), 2000)]
    cusum_model = TwoStageOrthoCUSUM().fit(
        cusum_blocks, moments=moments, reference_regimes=regime_blocks
    )

    engine = NSADStreamingEngine(
        g1_ref,
        cusum_model,
        spatial_diag,
        wakeup_mode="E_adaptive_allocator",
        extra_silent_audit_budget=extra_silent_audit_budget,
        enable_retrospective_v51_triage=enable_retrospective_v51_triage,
        gate2_mu=det.clean_mu,
        gate2_sd=safe_sd,
        feature_names=fn_tuple,
        gate1_lookback_norm=(Z_ref_g1[-512:] if seed_lookback else None),
        cusum_lookback_X=(Z_ref_g2[-64:] if seed_lookback else None),
        cusum_lookback_regimes=(ref_regimes[-64:] if seed_lookback else None),
        ring_lookback_X=(Z_ref_g2[-512:] if seed_lookback else None),
        ring_lookback_regimes=(ref_regimes[-512:] if seed_lookback else None),
        expected_sampling_interval=expected_sampling_interval,
        comm_loss_gap_multiplier=comm_loss_gap_multiplier,
    )
    meta = {
        "k_eff": int(det.K_eff),
        "n_ref_clean": int(len(X_clean)),
        "dead_channels": [int(j) for j in np.where(dead)[0]],
        "model_footprint_bytes": int(_nbytes_nested((det, cusum_model, spatial_diag))),
        "factory": lambda: NSADStreamingEngine(
            g1_ref,
            cusum_model,
            spatial_diag,
            wakeup_mode="E_adaptive_allocator",
            extra_silent_audit_budget=extra_silent_audit_budget,
            enable_retrospective_v51_triage=enable_retrospective_v51_triage,
            gate2_mu=det.clean_mu,
            gate2_sd=safe_sd,
            feature_names=fn_tuple,
            gate1_lookback_norm=(Z_ref_g1[-512:] if seed_lookback else None),
            cusum_lookback_X=(Z_ref_g2[-64:] if seed_lookback else None),
            cusum_lookback_regimes=(ref_regimes[-64:] if seed_lookback else None),
            ring_lookback_X=(Z_ref_g2[-512:] if seed_lookback else None),
            ring_lookback_regimes=(ref_regimes[-512:] if seed_lookback else None),
            expected_sampling_interval=expected_sampling_interval,
            comm_loss_gap_multiplier=comm_loss_gap_multiplier,
        ),
    }
    return engine, meta


def fit_context_conditioned_bundle(
    X_ref: np.ndarray,
    tags_ref: Sequence[str],
    *,
    arm_name: str,
    K_per_context: Union[int, str],
    feature_names: Sequence[str],
    min_context_ref_frames: int = 200,
    scale_floor_ratio: float = SCALE_FLOOR_RATIO,
    floor_holdout_fraction: Optional[float] = 0.25,
    percentile: float = 99.0,
    unknown_ll_percentile: float = 0.5,
    min_frames_per_regime: int = 50,
    random_state: int = 0,
) -> ContextConditionedFitBundle:
    """Fit external context-conditioned normal model bundle (`M2`: `K=1`, `M3`: `K='auto'`)."""
    X_arr = np.asarray(X_ref, dtype=np.float64)
    if len(X_arr) != len(tags_ref):
        raise ValueError(f"X_ref length ({len(X_arr)}) != tags_ref length ({len(tags_ref)})")

    finite_mask = np.all(np.isfinite(X_arr), axis=1)
    X_clean = X_arr[finite_mask]
    clean_tags = [str(tags_ref[i]) for i in range(len(tags_ref)) if bool(finite_mask[i])]
    if len(X_clean) < max(min_context_ref_frames, 120):
        raise ValueError(f"Insufficient finite reference frames ({len(X_clean)})")

    d = X_clean.shape[1]
    fn_tuple = tuple(str(x) for x in feature_names)

    # Exact global clean location & scale matching RegimeAwareDetector lines 630-632
    clean_mu = X_clean.mean(axis=0)
    raw_sd = X_clean.std(axis=0)
    g1_clean_sd = raw_sd + 1e-10
    dead = raw_sd <= 1e-8
    g2_safe_sd = np.where(dead, 1.0, g1_clean_sd)
    scale_fix = np.where(dead, g1_clean_sd / g2_safe_sd, 1.0)

    Z_g1 = (X_clean - clean_mu) / g1_clean_sd
    Z_g2 = (X_clean - clean_mu) / g2_safe_sd

    # Partition reference tags by sample support
    idx_by_tag: Dict[str, List[int]] = {}
    for idx, tg in enumerate(clean_tags):
        idx_by_tag.setdefault(tg, []).append(idx)

    supported_tag_names = sorted(
        tg for tg, idxs in idx_by_tag.items() if len(idxs) >= min_context_ref_frames
    )
    unsupported_counts = {
        tg: len(idxs) for tg, idxs in idx_by_tag.items() if len(idxs) < min_context_ref_frames
    }
    if not supported_tag_names:
        raise ValueError(
            f"No context tag reached min_context_ref_frames={min_context_ref_frames}; "
            f"counts={ {k: len(v) for k, v in idx_by_tag.items()} }"
        )

    # Exact single-context passthrough check (`|C_supported| == 1` and no unsupported frames)
    single_passthrough = len(supported_tag_names) == 1 and len(unsupported_counts) == 0

    supported_models: Dict[str, PerContextNormalModel] = {}
    composite_to_tag: Dict[int, str] = {}
    all_means_g2: List[np.ndarray] = []
    all_covs_g2: List[np.ndarray] = []
    all_weights: List[float] = []
    total_supported_frames = sum(len(idx_by_tag[tg]) for tg in supported_tag_names)

    reg_offset = 0
    for tg in supported_tag_names:
        idxs_arr = np.asarray(idx_by_tag[tg], dtype=np.int64)
        Z_sub = Z_g1[idxs_arr]

        if single_passthrough:
            mu_c = np.zeros(d, dtype=np.float64)
            sd_c = np.ones(d, dtype=np.float64)
        else:
            mu_c = Z_sub.mean(axis=0)
            raw_sub_sd = Z_sub.std(axis=0)
            # Floor relative to global standardized channel scale (= 1.0 on active channels)
            floor_vec = np.where(dead, 1.0, float(scale_floor_ratio))
            sd_c = np.maximum(raw_sub_sd, floor_vec)

        det_c = RegimeAwareDetector(
            K=K_per_context,
            normalize=False,
            calibrate_combined=single_passthrough,
            percentile=percentile,
            threshold_method="trimmed_percentile",
            unknown_ll_percentile=unknown_ll_percentile,
            min_frames_per_regime=min_frames_per_regime,
            floor_holdout_fraction=floor_holdout_fraction,
            scorer_factories=(
                poly3_fast_scorer_factories(percentile)
                if single_passthrough
                else [lambda: FastJumpScorer(percentile=percentile)]
            ),
            random_state=random_state,
        )
        out_c = det_c.fit_predict(Z_sub, np.zeros(len(Z_sub), dtype=bool))
        ll_c = out_c["log_likelihood"]
        q75, q25 = np.percentile(ll_c, [75.0, 25.0])
        iqr_c = float(abs(q75 - q25)) + 1e-12
        k_c = int(det_c.K_eff)

        ctx_mod = PerContextNormalModel(
            tag=tg,
            n_ref_frames=len(idxs_arr),
            regime_offset=reg_offset,
            k_eff=k_c,
            mu_in_z=mu_c,
            sd_in_z_floored=sd_c,
            inv_sd_in_z=1.0 / sd_c,
            det=det_c,
            ll_floor=float(det_c.ll_floor),
            ll_clean_iqr=iqr_c,
        )
        supported_models[tg] = ctx_mod

        w_tag = float(len(idxs_arr)) / float(max(1, total_supported_frames))
        means_c = np.asarray(det_c.gmm.means_, dtype=np.float64) * scale_fix[None, :]
        covs_c = np.asarray(det_c.gmm.covariances_, dtype=np.float64).copy()
        if np.any(dead):
            covs_c = covs_c * (scale_fix[None, :, None] * scale_fix[None, None, :])
        wts_c = np.asarray(det_c.gmm.weights_, dtype=np.float64) * w_tag

        for loc_k in range(k_c):
            comp_r = reg_offset + loc_k
            composite_to_tag[comp_r] = tg
            all_means_g2.append(means_c[loc_k])
            all_covs_g2.append(covs_c[loc_k])
            all_weights.append(float(wts_c[loc_k]))

        reg_offset += k_c

    R_total = reg_offset

    # Build chronological supported-frame index, composite reference regimes, and residual stream
    sup_frame_indices: List[int] = []
    pos_by_sup_tag: Dict[str, List[int]] = {}
    for i, tg in enumerate(clean_tags):
        if tg in supported_models:
            pos_in_sup = len(sup_frame_indices)
            sup_frame_indices.append(i)
            pos_by_sup_tag.setdefault(tg, []).append(pos_in_sup)

    sup_idx_arr = np.asarray(sup_frame_indices, dtype=np.int64)
    n_sup = len(sup_idx_arr)
    Z_g1_sup = Z_g1[sup_idx_arr]
    Z_g2_sup = Z_g2[sup_idx_arr]
    comp_ref_regimes = np.empty(n_sup, dtype=np.int32)
    eps_ref = np.empty_like(Z_g1_sup)

    for tg, pos_list in pos_by_sup_tag.items():
        cmod = supported_models[tg]
        p_arr = np.asarray(pos_list, dtype=np.int64)
        z_chunk = Z_g1_sup[p_arr]
        comp_r_arr, _ll, _unk, _cf, _mg = cmod.eval_gmm(z_chunk)
        comp_ref_regimes[p_arr] = comp_r_arr
        eps_ref[p_arr] = (z_chunk - cmod.mu_in_z) * cmod.inv_sd_in_z

    # Calibrate the shared frozen 6-scorer bank on `eps_ref`
    if single_passthrough:
        only_mod = supported_models[supported_tag_names[0]]
        carrier_det = only_mod.det
        n_sc = len(carrier_det.scorers)
        thr_matrix = np.full((R_total, n_sc), float("inf"), dtype=np.float64)
        combined_tau = np.ones(R_total, dtype=np.float64)
        for r in range(R_total):
            combined_tau[r] = float(carrier_det.combined_tau.get(r, 1.0))
            rk = carrier_det.thresholds_per_regime.get(r, {})
            for j_s, sc in enumerate(carrier_det.scorers):
                thr_matrix[r, j_s] = float(rk.get(sc.name, float("inf")))
        iqr_carrier = only_mod.ll_clean_iqr
    else:
        carrier_det = RegimeAwareDetector(
            K=1,
            normalize=False,
            calibrate_combined=False,
            percentile=percentile,
            threshold_method="trimmed_percentile",
            unknown_ll_percentile=unknown_ll_percentile,
            min_frames_per_regime=min_frames_per_regime,
            floor_holdout_fraction=None,
            scorer_factories=poly3_fast_scorer_factories(percentile),
            random_state=random_state,
        )
        carrier_det.fit_predict(eps_ref, np.zeros(len(eps_ref), dtype=bool))
        iqr_carrier = 1.0

        # Evaluate exact clean scorer raw series over `eps_ref` using `StatefulGate1Engine`
        tmp_g1 = StatefulGate1Engine(
            SimpleNamespace(det=carrier_det, ll_clean_iqr=1.0, train_norm=None),
            lookback_norm=None,
        )
        raw_clean_out = tmp_g1.process_chunk(eps_ref, canonical_rows=False)
        sc_names = tmp_g1.scorer_names
        n_sc = len(sc_names)
        clean_raw_mat = np.column_stack([raw_clean_out["per_scorer"][sn] for sn in sc_names])

        # Exact per-composite-regime threshold & combined_tau calibration (regime_detector.py L663-L724)
        thr_matrix = np.full((R_total, n_sc), float("inf"), dtype=np.float64)
        for r in range(R_total):
            mask_r = comp_ref_regimes == r
            n_r = int(mask_r.sum())
            if n_r < min_frames_per_regime:
                continue
            cap_ratio_r = (
                carrier_det.cap_ratio
                if n_r >= carrier_det.cap_min_regime_size
                else float("inf")
            )
            for j_s in range(n_sc):
                scores_r = clean_raw_mat[mask_r, j_s]
                pos = scores_r[scores_r > 1e-12]
                thr_matrix[r, j_s] = compute_robust_threshold(
                    pos,
                    method=carrier_det.threshold_method,
                    percentile=carrier_det.percentile,
                    iqr_k=carrier_det.iqr_k,
                    mad_k=carrier_det.mad_k,
                    trim_fraction=carrier_det.trim_fraction,
                    cap_ratio=cap_ratio_r,
                    cap_quantile=carrier_det.cap_quantile,
                )

        thr_valid_tmp = np.isfinite(thr_matrix) & (thr_matrix > 0.0)
        thr_rows_clean = thr_matrix[comp_ref_regimes]
        val_rows_clean = thr_valid_tmp[comp_ref_regimes]
        ratio_mat = np.where(val_rows_clean, clean_raw_mat / (thr_rows_clean + 1e-12), 0.0)
        combined_clean = ratio_mat.max(axis=1)

        combined_tau = np.ones(R_total, dtype=np.float64)
        for r in range(R_total):
            sel = combined_clean[comp_ref_regimes == r]
            pos = sel[sel > 1e-12]
            tau_r = compute_robust_threshold(
                pos,
                method=carrier_det.threshold_method,
                percentile=carrier_det.percentile,
                iqr_k=carrier_det.iqr_k,
                mad_k=carrier_det.mad_k,
                trim_fraction=carrier_det.trim_fraction,
                cap_ratio=carrier_det.cap_ratio,
                cap_quantile=carrier_det.cap_quantile,
            )
            if np.isfinite(tau_r) and tau_r > 0.0:
                combined_tau[r] = float(tau_r)

    thr_valid = np.isfinite(thr_matrix) & (thr_matrix > 0.0)

    # Composite Gate 2 `RegimeMoments`, `SpatialMomentDiagnosis`, and `TwoStageOrthoCUSUM`
    wts_arr = np.asarray(all_weights, dtype=np.float64)
    wts_arr = wts_arr / max(float(wts_arr.sum()), 1e-12)
    moments = RegimeMoments.from_means_covs(
        np.stack(all_means_g2, axis=0),
        np.stack(all_covs_g2, axis=0),
        wts_arr,
        reg_lambda=1e-3,
    )

    spatial_diag = SpatialMomentDiagnosis(
        moments=moments,
        min_reference_windows=30,
        z_threshold=4.0,
        estimator_mode="E_regime_ring_multiresolution",
        base_window_size=32,
        long_window_size=max(64, 2 * d),
        ring_saddle_frames=2,
    ).fit([Z_g2_sup], reference_regimes=[comp_ref_regimes])

    cusum_blocks = [Z_g2_sup[i : i + 2000] for i in range(0, len(Z_g2_sup), 2000)]
    regime_blocks = [
        comp_ref_regimes[i : i + 2000] for i in range(0, len(comp_ref_regimes), 2000)
    ]
    cusum_model = TwoStageOrthoCUSUM().fit(
        cusum_blocks, moments=moments, reference_regimes=regime_blocks
    )

    carrier_g1_ref = SimpleNamespace(
        det=carrier_det,
        ll_clean_iqr=iqr_carrier,
        train_norm=eps_ref,
        feature_names=fn_tuple,
    )

    return ContextConditionedFitBundle(
        arm_name=arm_name,
        k_mode=K_per_context,
        feature_names=fn_tuple,
        min_context_ref_frames=int(min_context_ref_frames),
        clean_mu=clean_mu,
        g1_clean_sd=g1_clean_sd,
        g2_safe_sd=g2_safe_sd,
        dead_channels=dead,
        single_passthrough=single_passthrough,
        supported_contexts=supported_models,
        unsupported_ref_counts=unsupported_counts,
        total_composite_regimes=R_total,
        composite_regime_to_tag=composite_to_tag,
        scorer_carrier_g1_ref=carrier_g1_ref,
        thr_matrix=thr_matrix,
        thr_valid=thr_valid,
        combined_tau=combined_tau,
        spatial_diag=spatial_diag,
        cusum_model=cusum_model,
        gate1_lookback_eps=eps_ref[-512:].copy(),
        cusum_lookback_Z=Z_g2_sup[-64:].copy(),
        cusum_lookback_regimes=comp_ref_regimes[-64:].copy(),
        ring_lookback_Z=Z_g2_sup[-512:].copy(),
        ring_lookback_regimes=comp_ref_regimes[-512:].copy(),
    )


class ContextConditionedNSADEngine:
    """External command-context-conditioned streaming orchestrator wrapping frozen V5.2.1 subsystems."""

    RETRO_MATURATION_LAG = NSADStreamingEngine.RETRO_MATURATION_LAG

    @property
    def execution_info(self):
        return self.gate1_scorers.execution_info

    def __init__(
        self,
        bundle: ContextConditionedFitBundle,
        *,
        wakeup_mode: str = "E_adaptive_allocator",
        extra_silent_audit_budget: float = 0.02,
        target_total_budget: Optional[float] = None,
        nonfire_exclude_gate1_binary: bool = True,
        pass_unknown_to_cusum: bool = True,
        enable_retrospective_v51_triage: bool = True,
        expected_sampling_interval: float = 10.0,
        comm_loss_gap_multiplier: float = 3.5,
        saddle_frames: int = 3,
        spike_hold_frames: int = 2,
        echo_hold_frames: int = 8,
    ) -> None:
        self.bundle = bundle
        self.n_features = len(bundle.clean_mu)
        self.feature_names = bundle.feature_names
        self.clean_mu = bundle.clean_mu.copy()
        self.inv_g1_sd = 1.0 / bundle.g1_clean_sd
        self.inv_g2_sd = 1.0 / np.where(np.abs(bundle.g2_safe_sd) <= 1e-12, 1.0, bundle.g2_safe_sd)

        # Frozen Gate 1 6-scorer engine operating on continuous context-residual stream
        self.gate1_scorers = StatefulGate1Engine(
            bundle.scorer_carrier_g1_ref,
            lookback_norm=bundle.gate1_lookback_eps,
            context_detectors=tuple(m.det for m in bundle.supported_contexts.values()),
        )
        self.scorer_names = self.gate1_scorers.scorer_names

        # Frozen Gate 2 TwoStageOrthoCUSUM operating on continuous shared `Z_g2` coordinates
        self.cusum = StatefulTwoStageCUSUM(
            bundle.cusum_model,
            wakeup_mode=wakeup_mode,
            target_total_budget=target_total_budget,
            extra_silent_audit_budget=extra_silent_audit_budget,
            lookback_prefix=bundle.cusum_lookback_Z,
            lookback_regimes=bundle.cusum_lookback_regimes,
        )

        sp_n_ref = int(getattr(bundle.spatial_diag, "_n_ref", 0))
        sp_min_ref = int(getattr(bundle.spatial_diag, "min_reference_windows", 30))
        sp_ok = (getattr(bundle.spatial_diag, "moments", None) is not None) and (
            sp_n_ref >= sp_min_ref
        )
        self.reference_sufficient = bool(self.gate1_scorers.reference_sufficient and sp_ok)

        thr_per_reg: Dict[int, Dict[str, float]] = {}
        for r in range(bundle.total_composite_regimes):
            thr_per_reg[r] = {
                sn: float(bundle.thr_matrix[r, j_s])
                for j_s, sn in enumerate(self.scorer_names)
            }

        self.lifecycle_realtime = StatefulEpisodeLifecycleManager(
            bundle.spatial_diag,
            thresholds_per_regime=thr_per_reg,
            scorer_names=self.scorer_names,
            saddle_frames=saddle_frames,
            spike_hold_frames=spike_hold_frames,
            echo_hold_frames=echo_hold_frames,
            lookback_X=bundle.ring_lookback_Z,
            lookback_regimes=bundle.ring_lookback_regimes,
        )

        self.enable_retrospective_v51_triage = bool(enable_retrospective_v51_triage)
        self.lifecycle_retro_v51: Optional[StatefulEpisodeLifecycleManager] = None
        self._retro_maturation_queue: deque = deque()
        if self.enable_retrospective_v51_triage:
            self.lifecycle_retro_v51 = StatefulEpisodeLifecycleManager(
                bundle.spatial_diag,
                thresholds_per_regime=thr_per_reg,
                scorer_names=self.scorer_names,
                saddle_frames=saddle_frames,
                spike_hold_frames=spike_hold_frames,
                echo_hold_frames=echo_hold_frames,
                lookback_X=bundle.ring_lookback_Z,
                lookback_regimes=bundle.ring_lookback_regimes,
            )

        self.nonfire_exclude_gate1_binary = bool(nonfire_exclude_gate1_binary)
        self.pass_unknown_to_cusum = bool(pass_unknown_to_cusum)
        self.expected_dt = max(1e-9, float(expected_sampling_interval))
        self.comm_loss_dt_threshold = float(comm_loss_gap_multiplier) * self.expected_dt

        self._last_frame_id: Optional[int] = None
        self._last_timestamp: Optional[float] = None
        self._auto_seq_counter: int = 0
        self._last_context_tag: Optional[str] = None
        self.n_context_switches: int = 0
        self.n_comm_loss_events: int = 0
        self.op_counts: Dict[str, int] = {st: 0 for st in CONTEXT_OPERATIONAL_STATUSES}
        self.unseen_tag_counts: Dict[str, int] = {}

    def _feed_matured_retro_item(
        self, item: Dict[str, object]
    ) -> Tuple[List[EpisodeDiagnosisRecord], List[EpisodeLifecycleDecision]]:
        assert self.lifecycle_retro_v51 is not None
        v_t = int(item["v_t"])
        slot = v_t % self.cusum.RETRO_CAP
        retro_s2_r = (
            float(self.cusum._ring_r2_retro[slot])
            if int(self.cusum._ring_t[slot]) == v_t
            else 0.0
        )
        s1_r = float(item["s1_ratio"])
        retro_r = max(s1_r, retro_s2_r)
        retro_flg = (s1_r >= 1.0) or (retro_s2_r >= 1.0)
        _, _, r_recs, r_decs = self.lifecycle_retro_v51.step_frame(
            item["z_g2"],
            regime=int(item["regime"]),
            binary=bool(item["binary"]),
            unknown=bool(item["unknown"]),
            score=float(item["score"]),
            severity_margin=float(item["margin"]),
            ortho_flagged=bool(retro_flg),
            ortho_ratio=float(retro_r),
            ortho_dom_sensor=int(item["dom_j"]),
            ortho_dom_sign=int(item["dom_s"]),
            fired_names_override=item["fired_names"],
        )
        return r_recs, r_decs

    def process_chunk(
        self,
        X_raw: np.ndarray,
        context_tags: Sequence[str],
        *,
        frame_ids: Optional[Sequence[int]] = None,
        timestamps: Optional[Sequence[float]] = None,
    ) -> StreamingEngineChunkResult:
        """Process `(m, d)` frames with known causal command tags `context_tags` (`len == m`)."""
        arr = np.asarray(X_raw, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :] if arr.size == self.n_features else arr.reshape(1, -1)
        m, d_in = arr.shape
        if len(context_tags) != m:
            raise ValueError(f"context_tags length ({len(context_tags)}) != chunk length ({m})")

        if frame_ids is None:
            f_ids = np.arange(self._auto_seq_counter, self._auto_seq_counter + m, dtype=np.int64)
            self._auto_seq_counter += m
        else:
            f_ids = np.asarray(frame_ids, dtype=np.int64)
            if len(f_ids) != m:
                raise ValueError(f"frame_ids length {len(f_ids)} != chunk length {m}")

        if timestamps is None:
            t_stamps = f_ids.astype(np.float64) * self.expected_dt
        else:
            t_stamps = np.asarray(timestamps, dtype=np.float64)
            if len(t_stamps) != m:
                raise ValueError(f"timestamps length {len(t_stamps)} != chunk length {m}")

        statuses: List[str] = [""] * m
        obs_mask = np.zeros(m, dtype=bool)
        hold_mask = np.zeros(m, dtype=bool)
        norm_conf_mask = np.zeros(m, dtype=bool)
        comm_events: List[Dict[str, object]] = []

        g1_score = np.full(m, np.nan, dtype=np.float64)
        g1_bin = np.zeros(m, dtype=np.int32)
        g1_unk = np.zeros(m, dtype=bool)
        g1_reg = np.full(m, -1, dtype=np.int32)
        g1_margin = np.full(m, np.nan, dtype=np.float64)
        g1_state = np.full(m, -1, dtype=np.int32)
        g1_ps = {sn: np.full(m, np.nan, dtype=np.float64) for sn in self.scorer_names}

        s1_rat = np.full(m, np.nan, dtype=np.float64)
        rt_s2_rat = np.full(m, np.nan, dtype=np.float64)
        rt_rat = np.full(m, np.nan, dtype=np.float64)
        rt_flg = np.zeros(m, dtype=bool)
        rt_s2_flg = np.zeros(m, dtype=bool)
        rt_aud_flg = np.zeros(m, dtype=bool)
        ledger = np.full(m, np.nan, dtype=np.float64)
        stab_reg = np.full(m, -1, dtype=np.int32)
        dom_j = np.full(m, -1, dtype=np.int32)
        dom_s = np.zeros(m, dtype=np.int32)
        in_ep_mask = np.zeros(m, dtype=bool)
        in_hold_mask = np.zeros(m, dtype=bool)

        if m == 0:
            return StreamingEngineChunkResult(
                frame_ids=f_ids,
                timestamps=t_stamps,
                operational_status=[],
                observable_mask=obs_mask,
                hold_mask=hold_mask,
                normal_confirmed_mask=norm_conf_mask,
                comm_loss_events=[],
                gate1_score=g1_score,
                gate1_binary=g1_bin,
                gate1_unknown_mask=g1_unk,
                gate1_regimes=g1_reg,
                gate1_severity_margin=g1_margin,
                gate1_state=g1_state,
                gate1_per_scorer=g1_ps,
                stage1_ratio=s1_rat,
                realtime_stage2_ratio=rt_s2_rat,
                realtime_ratio=rt_rat,
                realtime_flagged=rt_flg,
                realtime_stage2_flagged=rt_s2_flg,
                realtime_audit_flagged=rt_aud_flg,
                frozen_cumulative_ledger=ledger,
                stabilized_regimes=stab_reg,
                dominant_sensor=dom_j,
                dominant_sign=dom_s,
                in_candidate_episode_mask=in_ep_mask,
                in_notification_hold_mask=in_hold_mask,
            )

        valid_rows: List[int] = []
        valid_tags: List[str] = []
        dim_ok = d_in == self.n_features
        finite_rows = (
            np.all(np.isfinite(arr), axis=1) & np.isfinite(t_stamps)
            if dim_ok
            else np.zeros(m, dtype=bool)
        )
        sup_map = self.bundle.supported_contexts

        for i in range(m):
            fid = int(f_ids[i])
            ts_val = float(t_stamps[i])
            if not np.isfinite(ts_val):
                statuses[i] = OP_UNOBSERVABLE_MISSING
                self.op_counts[OP_UNOBSERVABLE_MISSING] += 1
                continue

            if self._last_frame_id is not None:
                if fid == self._last_frame_id or (
                    self._last_timestamp is not None and ts_val == self._last_timestamp
                ):
                    statuses[i] = OP_REJECTED_DUPLICATE
                    self.op_counts[OP_REJECTED_DUPLICATE] += 1
                    continue
                if fid < self._last_frame_id or (
                    self._last_timestamp is not None and ts_val < self._last_timestamp
                ):
                    statuses[i] = OP_REJECTED_OUT_OF_ORDER
                    self.op_counts[OP_REJECTED_OUT_OF_ORDER] += 1
                    continue

            # Check communication gap before non-finite feature handling so a
            # post-outage NaN recovery row records both COMM_LOSS_GAP and
            # UNOBSERVABLE_MISSING_VALUE.
            if self._last_timestamp is not None:
                dt = ts_val - self._last_timestamp
                id_gap = (fid - self._last_frame_id) if self._last_frame_id is not None else 1
                if dt > self.comm_loss_dt_threshold or id_gap > max(
                    3, int(round(self.comm_loss_dt_threshold / self.expected_dt))
                ):
                    self.op_counts[OP_COMM_LOSS_GAP] += 1
                    self.n_comm_loss_events += 1
                    comm_events.append(
                        {
                            "operational_status": OP_COMM_LOSS_GAP,
                            "before_frame_id": fid,
                            "prev_frame_id": self._last_frame_id,
                            "prev_timestamp": self._last_timestamp,
                            "resumed_timestamp": ts_val,
                            "gap_duration": float(dt),
                            "dropped_frames_estimate": max(1, int(id_gap - 1)),
                        }
                    )

            self._last_frame_id = fid
            self._last_timestamp = ts_val

            if not dim_ok or not bool(finite_rows[i]):
                statuses[i] = OP_UNOBSERVABLE_MISSING
                self.op_counts[OP_UNOBSERVABLE_MISSING] += 1
                continue

            tg = str(context_tags[i])
            if self._last_context_tag is not None and tg != self._last_context_tag:
                self.n_context_switches += 1
            self._last_context_tag = tg

            if not self.reference_sufficient:
                statuses[i] = OP_REFERENCE_INSUFFICIENT_HOLD
                hold_mask[i] = True
                self.op_counts[OP_REFERENCE_INSUFFICIENT_HOLD] += 1
                continue

            # Explicit Unseen / Under-Sampled Context Governance:
            # Never assert normality; preserve cumulative ledger watermark on held row!
            if tg not in sup_map:
                statuses[i] = OP_CONTEXT_UNSEEN_OR_THIN_HOLD
                hold_mask[i] = True
                self.op_counts[OP_CONTEXT_UNSEEN_OR_THIN_HOLD] += 1
                self.unseen_tag_counts[tg] = self.unseen_tag_counts.get(tg, 0) + 1
                ledger[i] = float(self.cusum._frozen_cum_ledger)
                continue

            valid_rows.append(i)
            valid_tags.append(tg)

        if not valid_rows:
            return StreamingEngineChunkResult(
                frame_ids=f_ids,
                timestamps=t_stamps,
                operational_status=statuses,
                observable_mask=obs_mask,
                hold_mask=hold_mask,
                normal_confirmed_mask=norm_conf_mask,
                comm_loss_events=comm_events,
                gate1_score=g1_score,
                gate1_binary=g1_bin,
                gate1_unknown_mask=g1_unk,
                gate1_regimes=g1_reg,
                gate1_severity_margin=g1_margin,
                gate1_state=g1_state,
                gate1_per_scorer=g1_ps,
                stage1_ratio=s1_rat,
                realtime_stage2_ratio=rt_s2_rat,
                realtime_ratio=rt_rat,
                realtime_flagged=rt_flg,
                realtime_stage2_flagged=rt_s2_flg,
                realtime_audit_flagged=rt_aud_flg,
                frozen_cumulative_ledger=ledger,
                stabilized_regimes=stab_reg,
                dominant_sensor=dom_j,
                dominant_sign=dom_s,
                in_candidate_episode_mask=in_ep_mask,
                in_notification_hold_mask=in_hold_mask,
            )

        v_idx = np.asarray(valid_rows, dtype=np.int64)
        X_val = arr[v_idx]
        mv = len(valid_rows)

        Z_g1_val = (X_val - self.clean_mu) * self.inv_g1_sd
        Z_g2_val = (X_val - self.clean_mu) * self.inv_g2_sd

        # Context-restricted regime & unknown support evaluation + context residual construction
        comp_regimes = np.empty(mv, dtype=np.int32)
        unk_val = np.zeros(mv, dtype=bool)
        margin_val = np.empty(mv, dtype=np.float64)
        eps_val = np.empty_like(Z_g1_val)

        # Group contiguous or same-tag indices in chunk for vectorized BLAS evaluation
        tag_groups: Dict[str, List[int]] = {}
        for k_pos, tg in enumerate(valid_tags):
            tag_groups.setdefault(tg, []).append(k_pos)

        for tg, pos_list in tag_groups.items():
            cmod = sup_map[tg]
            p_arr = np.asarray(pos_list, dtype=np.int64)
            Z_sub = Z_g1_val[p_arr]
            shared = self.gate1_scorers._shared_likelihood
            if shared is not None and not cmod.fast_gmm_ok:
                values = shared(cmod, Z_sub, int(cmod.regime_offset))
            else:
                values = cmod.eval_gmm(Z_sub, canonical_rows=True)
            cr_sub, _ll_sub, u_sub, _cf_sub, mg_sub = values
            comp_regimes[p_arr] = cr_sub
            unk_val[p_arr] = u_sub
            margin_val[p_arr] = mg_sub
            eps_val[p_arr] = (Z_sub - cmod.mu_in_z) * cmod.inv_sd_in_z

        # Pass 2: Evaluate continuous 6-scorer bank on `eps_val` (carrier det has normalize=False)
        raw_g1 = self.gate1_scorers.process_chunk(eps_val)
        raw_mat = np.column_stack([raw_g1["per_scorer"][sn] for sn in self.scorer_names])

        thr_rows = self.bundle.thr_matrix[comp_regimes]
        val_rows = self.bundle.thr_valid[comp_regimes]
        ratios = np.where(val_rows, raw_mat / (thr_rows + 1e-12), 0.0)
        best_ratios = ratios.max(axis=1)
        combined = best_ratios / self.bundle.combined_tau[comp_regimes]
        bin_val = (combined >= 1.0).astype(np.int32)
        state_val = np.where(unk_val, 2, bin_val).astype(np.int32)
        fired_mat = raw_mat >= thr_rows

        any_fired = np.any(fired_mat, axis=1)
        fired_names_per_valid: List[List[str]] = [
            [sn for j_s, sn in enumerate(self.scorer_names) if bool(fired_mat[k_pos, j_s])]
            if bool(any_fired[k_pos])
            else []
            for k_pos in range(mv)
        ]

        # Pass 3: Continuous StatefulTwoStageCUSUM on shared `Z_g2_val` with `comp_regimes`
        retro_v51_recs: List[EpisodeDiagnosisRecord] = []
        retro_v51_decs: List[EpisodeLifecycleDecision] = []
        on_frame_hook: Optional[Callable[[int, int, float, int, int], None]] = None
        if self.lifecycle_retro_v51 is not None:

            def _commit_retro(
                k_pos: int, v_t: int, s1_r: float, dom_j_k: int, dom_s_k: int
            ) -> None:
                self._retro_maturation_queue.append(
                    {
                        "v_t": int(v_t),
                        "z_g2": Z_g2_val[k_pos].copy(),
                        "regime": int(comp_regimes[k_pos]),
                        "binary": bool(bin_val[k_pos] > 0),
                        "unknown": bool(unk_val[k_pos]),
                        "score": float(combined[k_pos]),
                        "margin": float(margin_val[k_pos]),
                        "fired_names": fired_names_per_valid[k_pos],
                        "s1_ratio": float(s1_r),
                        "dom_j": int(dom_j_k),
                        "dom_s": int(dom_s_k),
                    }
                )
                while (
                    self._retro_maturation_queue
                    and (v_t - int(self._retro_maturation_queue[0]["v_t"]))
                    >= self.RETRO_MATURATION_LAG
                ):
                    item = self._retro_maturation_queue.popleft()
                    r_recs, r_decs = self._feed_matured_retro_item(item)
                    retro_v51_recs.extend(r_recs)
                    retro_v51_decs.extend(r_decs)

            on_frame_hook = _commit_retro

        cu_out = self.cusum.process_chunk(
            Z_g2_val,
            regimes=comp_regimes,
            unknown_mask=(unk_val if self.pass_unknown_to_cusum else None),
            nonfire_exclude_mask=(
                (bin_val > 0) if self.nonfire_exclude_gate1_binary else None
            ),
            on_frame_committed=on_frame_hook,
        )

        # Backfill cumulative ledger onto any `HOLD` frames interleaved within this chunk
        # so the ledger trajectory stays continuously observable without reset!
        obs_mask[v_idx] = True
        g1_score[v_idx] = combined
        g1_bin[v_idx] = bin_val
        g1_unk[v_idx] = unk_val
        g1_reg[v_idx] = comp_regimes
        g1_margin[v_idx] = margin_val
        g1_state[v_idx] = state_val
        for j_s, sn in enumerate(self.scorer_names):
            g1_ps[sn][v_idx] = raw_mat[:, j_s]

        s1_rat[v_idx] = cu_out.stage1_ratio
        rt_s2_rat[v_idx] = cu_out.realtime_stage2_ratio
        rt_rat[v_idx] = cu_out.realtime_ratio
        rt_flg[v_idx] = cu_out.realtime_flagged
        rt_s2_flg[v_idx] = cu_out.realtime_stage2_flagged
        rt_aud_flg[v_idx] = cu_out.realtime_audit_flagged
        ledger[v_idx] = cu_out.frozen_cumulative_ledger
        stab_reg[v_idx] = cu_out.regimes
        dom_j[v_idx] = cu_out.dominant_sensor
        dom_s[v_idx] = cu_out.dominant_sign

        last_seen_led = None
        for i in range(m):
            if obs_mask[i]:
                last_seen_led = float(ledger[i])
            elif hold_mask[i] and last_seen_led is not None:
                ledger[i] = last_seen_led

        # Pass 4: Real-time Episode Diagnosis & Notification Lifecycle
        all_recs: List[EpisodeDiagnosisRecord] = []
        all_decs: List[EpisodeLifecycleDecision] = []
        emit_decs: List[EpisodeLifecycleDecision] = []

        for k_pos, row_i in enumerate(valid_rows):
            b_flag = bool(bin_val[k_pos] > 0)
            u_flag = bool(unk_val[k_pos])
            rt_o_flag = bool(cu_out.realtime_flagged[k_pos])

            if b_flag or rt_o_flag:
                statuses[row_i] = OP_OBSERVED_ALARM
                self.op_counts[OP_OBSERVED_ALARM] += 1
            elif u_flag:
                statuses[row_i] = OP_OBSERVED_UNKNOWN_REGIME
                self.op_counts[OP_OBSERVED_UNKNOWN_REGIME] += 1
            else:
                statuses[row_i] = OP_OBSERVED_NORMAL
                norm_conf_mask[row_i] = True
                self.op_counts[OP_OBSERVED_NORMAL] += 1

            in_ep, in_h, recs_now, decs_now = self.lifecycle_realtime.step_frame(
                Z_g2_val[k_pos],
                regime=int(comp_regimes[k_pos]),
                binary=b_flag,
                unknown=u_flag,
                score=float(combined[k_pos]),
                severity_margin=float(margin_val[k_pos]),
                ortho_flagged=rt_o_flag,
                ortho_ratio=float(cu_out.realtime_ratio[k_pos]),
                ortho_dom_sensor=int(cu_out.dominant_sensor[k_pos]),
                ortho_dom_sign=int(cu_out.dominant_sign[k_pos]),
                fired_names_override=fired_names_per_valid[k_pos],
            )
            in_ep_mask[row_i] = in_ep
            in_hold_mask[row_i] = in_h
            if recs_now:
                all_recs.extend(recs_now)
                all_decs.extend(decs_now)
                emit_decs.extend(d for d in decs_now if d.emits_notification)

        return StreamingEngineChunkResult(
            frame_ids=f_ids,
            timestamps=t_stamps,
            operational_status=statuses,
            observable_mask=obs_mask,
            hold_mask=hold_mask,
            normal_confirmed_mask=norm_conf_mask,
            comm_loss_events=comm_events,
            gate1_score=g1_score,
            gate1_binary=g1_bin,
            gate1_unknown_mask=g1_unk,
            gate1_regimes=g1_reg,
            gate1_severity_margin=g1_margin,
            gate1_state=g1_state,
            gate1_per_scorer=g1_ps,
            stage1_ratio=s1_rat,
            realtime_stage2_ratio=rt_s2_rat,
            realtime_ratio=rt_rat,
            realtime_flagged=rt_flg,
            realtime_stage2_flagged=rt_s2_flg,
            realtime_audit_flagged=rt_aud_flg,
            frozen_cumulative_ledger=ledger,
            stabilized_regimes=stab_reg,
            dominant_sensor=dom_j,
            dominant_sign=dom_s,
            in_candidate_episode_mask=in_ep_mask,
            in_notification_hold_mask=in_hold_mask,
            retrospective_updates=cu_out.retrospective_updates,
            diagnosed_episodes=all_recs,
            lifecycle_decisions=all_decs,
            emitted_notifications=emit_decs,
            retrospective_v51_episodes=retro_v51_recs,
            retrospective_v51_decisions=retro_v51_decs,
        )

    def flush(self) -> Dict[str, object]:
        """Flush trailing open/pending real-time and retrospective episodes at stream end."""
        rt_recs, rt_decs = self.lifecycle_realtime.flush()
        rt_emits = [d for d in rt_decs if d.emits_notification]

        retro_recs: List[EpisodeDiagnosisRecord] = []
        retro_decs: List[EpisodeLifecycleDecision] = []
        if self.lifecycle_retro_v51 is not None:
            while self._retro_maturation_queue:
                item = self._retro_maturation_queue.popleft()
                r_r, r_d = self._feed_matured_retro_item(item)
                retro_recs.extend(r_r)
                retro_decs.extend(r_d)
            fl_r, fl_d = self.lifecycle_retro_v51.flush()
            retro_recs.extend(fl_r)
            retro_decs.extend(fl_d)

        return {
            "realtime_episodes": rt_recs,
            "realtime_decisions": rt_decs,
            "realtime_emitted_notifications": rt_emits,
            "retrospective_v51_episodes": retro_recs,
            "retrospective_v51_decisions": retro_decs,
        }

    def dynamic_state_memory_bytes(self) -> int:
        total = (
            self.gate1_scorers.state_memory_bytes()
            + self.cusum.state_memory_bytes()
            + self.lifecycle_realtime.state_memory_bytes()
        )
        if self.lifecycle_retro_v51 is not None:
            total += self.lifecycle_retro_v51.state_memory_bytes()
            total += _nbytes_nested(list(self._retro_maturation_queue))
        return int(total)
