"""Orthogonal-Complement CUSUM (Hypothesis 3) — Recovering Gate 1's 1^perp Nullspace.

Mathematical foundation:
Gate 1's three temporal trend/jump observers (`StreamingJumpScorer`,
`StreamingGradualScorer`, `StreamingStructuralDriftScorer`) all begin with
`_to_1d(events) = events.mean(axis=1)` in Gate 1's clean-standardized coordinate
space `x_t = (x_raw - clean_mu) / clean_sd`.

Their exact nullspace for additive perturbations `delta_t` in that coordinate
system is the `(d - 1)`-dimensional hyperplane:

    1^perp = { v in R^d : sum_{j=1}^d v_j = 0 }

Order of projection and whitening is load-bearing:
  * **Correct (`sensor_aligned`, O(d)/frame)**:
      1. Project FIRST in Gate 1's standardized space:
           `y_t = P_{1^perp} (x_t - mu_{k_t})`
      2. Scale coordinate `j` by its regime-`k_t` marginal spread in `1^perp`:
           `tau_{k,j} = sqrt((P_{1^perp} Sigma_k P_{1^perp})_{jj} + reg)`
           `z_{t,j} = y_{t,j} / tau_{k_t,j}`
      3. Accumulate two-sided Page's CUSUM per physical sensor `j` in O(d) time.
    Because `P_{1^perp}` precedes scaling, any common-mode shift `c_t * 1_d`
    (with held regime) yields `P_{1^perp}(c_t * 1_d) = 0` identically, while
    retaining 1-to-1 physical sensor attribution and polarity (`+` vs `-`).

  * **Comparison (`project_then_whiten`, O(d^2)/frame)**:
      Projects onto an orthonormal Helmert basis `Q_perp` of `1^perp` FIRST in
      Gate 1's standardized coordinates, then whitens inside `1^perp` via
      `M_k = Q_perp (Q_perp^T Sigma_k Q_perp + reg * I)^{-1/2} Q_perp^T`.
      Preserves `M_k 1_d == 0` identically while amplifying low-variance
      correlated directions inside `1^perp`.

  * **Counterexample (`whiten_then_project`, O(d^2)/frame)**:
      Applies `P_{1^perp} Sigma_k^{-1/2} (x_t - mu_k)`. Whenever `1_d` is not an
      eigenvector of `Sigma_k`, `Sigma_k^{-1/2} 1_d` tilts out of `span(1_d)`,
      leaking common-mode shifts into `1^perp` and failing to align with Gate 1's
      true nullspace. Included strictly for mathematical comparison.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .spatial_moment import RegimeMoments

MODES = ('sensor_aligned', 'project_then_whiten', 'whiten_then_project')


def helmert_basis(d: int) -> np.ndarray:
    """Orthonormal basis `Q_perp` of `1^perp` in `R^{d x (d-1)}`."""
    if d < 2:
        raise ValueError('d must be >= 2 for orthogonal complement 1^perp')
    Q = np.zeros((d, d - 1), dtype=np.float64)
    for j in range(d - 1):
        m = j + 1
        norm = np.sqrt(float(m * (m + 1)))
        Q[:m, j] = 1.0 / norm
        Q[m, j] = -float(m) / norm
    return Q


def _trimmed_percentile(scores: np.ndarray, percentile: float = 99.0, trim: float = 0.01) -> float:
    pos = scores[scores > 1e-12]
    if pos.size < 5:
        return float('inf')
    cut = float(np.percentile(pos, 100.0 * (1.0 - trim)))
    trimmed = pos[pos <= cut]
    if trimmed.size < 5:
        return cut
    return float(np.percentile(trimmed, percentile))


@dataclass
class OrthoCUSUMResult:
    """Streaming trajectory output of OrthogonalComplementCUSUM."""

    mode: str
    ratio: np.ndarray                 # (n,) regime-threshold-normalized max CUSUM (>= 1.0 flags)
    flagged: np.ndarray               # (n,) bool (`ratio >= 1.0`)
    raw_max: np.ndarray               # (n,) max_j max(g^+_{t,j}, g^-_{t,j})
    pos_cusum: np.ndarray             # (n, d) positive accumulator per coordinate
    neg_cusum: np.ndarray             # (n, d) negative accumulator per coordinate
    dominant_sensor: np.ndarray       # (n,) int sensor/coordinate index achieving raw_max
    dominant_sign: np.ndarray         # (n,) int (+1 or -1, 0 when silent)
    regimes: np.ndarray               # (n,) int regime used per frame


@dataclass
class OrthogonalComplementCUSUM:
    """Dynamic observer on Gate 1's `(d-1)`-dimensional nullspace `1^perp`.

    Designed for O(d) streaming updates in `sensor_aligned` mode, calibrated on
    clean normal reference blocks per regime without using anomaly labels.
    """

    mode: str = 'sensor_aligned'
    slack_k: float = 0.5
    decay: float = 0.995
    percentile: float = 99.0
    trim_fraction: float = 0.01
    reg_lambda: float = 1e-3
    min_frames_per_regime: int = 30

    moments: Optional[RegimeMoments] = None
    thresholds_per_regime: Dict[int, float] = field(default_factory=dict)
    global_threshold: float = float('inf')

    # Precomputed per-regime O(d) or O(d^2) parameters
    _mu_perp: Optional[np.ndarray] = field(default=None, repr=False)       # (K, d)
    _inv_tau: Optional[np.ndarray] = field(default=None, repr=False)       # (K, d)
    _sub_op: Optional[np.ndarray] = field(default=None, repr=False)        # (K, d, d)

    # Stateful O(d) online accumulators
    _g_pos: Optional[np.ndarray] = field(default=None, repr=False)         # (d,)
    _g_neg: Optional[np.ndarray] = field(default=None, repr=False)         # (d,)

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f'unknown mode {self.mode!r}; expected one of {MODES}')
        if not (0.0 < self.decay <= 1.0):
            raise ValueError('decay must lie in (0, 1]')
        if self.slack_k < 0.0:
            raise ValueError('slack_k must be non-negative')

    def _prepare_operators(self, moments: RegimeMoments) -> None:
        self.moments = moments
        K, d = moments.n_regimes, moments.n_features
        # P_{1^perp} mu_k in O(K * d)
        self._mu_perp = moments.means - moments.means.mean(axis=1, keepdims=True)

        P = np.eye(d, dtype=np.float64) - np.full((d, d), 1.0 / d, dtype=np.float64)
        inv_tau = np.empty((K, d), dtype=np.float64)
        for k in range(K):
            cov_perp = P @ (0.5 * (moments.covariances[k] + moments.covariances[k].T)) @ P
            var_diag = np.maximum(np.diag(cov_perp), 0.0) + self.reg_lambda
            inv_tau[k] = 1.0 / np.sqrt(var_diag)
        self._inv_tau = inv_tau

        if self.mode == 'project_then_whiten':
            Q = helmert_basis(d)
            sub_op = np.empty((K, d, d), dtype=np.float64)
            for k in range(K):
                sym = 0.5 * (moments.covariances[k] + moments.covariances[k].T)
                cov_sub = Q.T @ sym @ Q
                evals, evecs = np.linalg.eigh(cov_sub)
                inv_sq = 1.0 / np.sqrt(np.maximum(evals, 0.0) + self.reg_lambda)
                W_sub = (evecs * inv_sq) @ evecs.T
                # Maps R^d -> 1^perp -> whitened 1^perp -> R^d; strictly annihilates 1_d!
                sub_op[k] = Q @ W_sub @ Q.T
            self._sub_op = sub_op
        elif self.mode == 'whiten_then_project':
            sub_op = np.empty((K, d, d), dtype=np.float64)
            for k in range(K):
                sub_op[k] = P @ moments.zca_whiten[k]
            self._sub_op = sub_op
        else:
            self._sub_op = None

    def reset_state(self) -> None:
        """Reset online O(d) accumulators (e.g. across block boundaries)."""
        if self.moments is None:
            self._g_pos = None
            self._g_neg = None
        else:
            d = self.moments.n_features
            self._g_pos = np.zeros(d, dtype=np.float64)
            self._g_neg = np.zeros(d, dtype=np.float64)
        self._last_known_regime: Optional[int] = None

    @staticmethod
    def _stabilize_regimes(regimes: np.ndarray, unknown_mask: Optional[np.ndarray]) -> np.ndarray:
        """Hold the last in-support regime while `unknown_mask` is True."""
        if unknown_mask is None:
            return regimes
        unk = np.asarray(unknown_mask, dtype=bool)
        if not np.any(unk):
            return regimes
        out = regimes.copy()
        held = int(out[0])
        for t in range(len(out)):
            if unk[t]:
                out[t] = held
            else:
                held = int(out[t])
        return out

    def _transform_block(self, X: np.ndarray, regimes: np.ndarray) -> np.ndarray:
        """Map `(n, d)` standardized frames to `1^perp` innovations `Z`."""
        n, d = X.shape
        if self.mode == 'sensor_aligned':
            # Strict O(n * d): project onto 1^perp FIRST in Gate 1's coordinates!
            x_perp = X - X.mean(axis=1, keepdims=True)
            y = x_perp - self._mu_perp[regimes]
            return y * self._inv_tau[regimes]

        Z = np.empty((n, d), dtype=np.float64)
        for k in np.unique(regimes):
            mask = regimes == k
            diff = X[mask] - self.moments.means[k]
            Z[mask] = diff @ self._sub_op[k].T
        return Z

    def _run_block_raw(
        self, X: np.ndarray, regimes: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run causal CUSUM inside one contiguous block from zero initial state."""
        Z = self._transform_block(X, regimes)
        n, d = Z.shape
        pos = np.zeros((n, d), dtype=np.float64)
        neg = np.zeros((n, d), dtype=np.float64)
        gp = np.zeros(d, dtype=np.float64)
        gn = np.zeros(d, dtype=np.float64)
        dec = self.decay
        k_sl = self.slack_k

        for t in range(n):
            zt = Z[t]
            gp = np.maximum(0.0, dec * gp + zt - k_sl)
            gn = np.maximum(0.0, dec * gn - zt - k_sl)
            pos[t] = gp
            neg[t] = gn

        raw_max = np.maximum(pos.max(axis=1), neg.max(axis=1))
        return raw_max, pos, neg

    def fit(
        self,
        reference_blocks: Sequence[np.ndarray],
        moments: Optional[RegimeMoments] = None,
        reference_regimes: Optional[Sequence[np.ndarray]] = None,
    ) -> 'OrthogonalComplementCUSUM':
        """Calibrate per-regime CUSUM thresholds over contiguous normal blocks."""
        blocks = [np.asarray(b, dtype=np.float64) for b in reference_blocks if len(b) > 0]
        if not blocks:
            raise ValueError('at least one non-empty reference block is required')

        if moments is None:
            moments = RegimeMoments.from_reference_windows(blocks, reg_lambda=self.reg_lambda)
        self._prepare_operators(moments)

        all_scores: List[np.ndarray] = []
        all_regs: List[np.ndarray] = []
        for idx, blk in enumerate(blocks):
            regs = (
                moments.assign_regimes(blk)
                if reference_regimes is None
                else np.asarray(reference_regimes[idx], dtype=np.int32)
            )
            raw_max, _, _ = self._run_block_raw(blk, regs)
            all_scores.append(raw_max)
            all_regs.append(regs)

        scores_cat = np.concatenate(all_scores)
        regs_cat = np.concatenate(all_regs)

        self.global_threshold = _trimmed_percentile(
            scores_cat, percentile=self.percentile, trim=self.trim_fraction
        )
        self.thresholds_per_regime = {}
        for k in range(moments.n_regimes):
            mk = regs_cat == k
            if int(mk.sum()) < self.min_frames_per_regime:
                self.thresholds_per_regime[k] = self.global_threshold
            else:
                thr_k = _trimmed_percentile(
                    scores_cat[mk], percentile=self.percentile, trim=self.trim_fraction
                )
                self.thresholds_per_regime[k] = (
                    thr_k if np.isfinite(thr_k) and thr_k > 0 else self.global_threshold
                )

        self.reset_state()
        return self

    def update_frame(
        self,
        x_t: np.ndarray,
        regime_k: Optional[int] = None,
        is_unknown: bool = False,
    ) -> Tuple[float, int, int]:
        """Strict O(d) single-frame online update (in `sensor_aligned` mode).

        Returns `(threshold_ratio, dominant_sensor, dominant_sign)`.
        """
        if self.moments is None or self._g_pos is None:
            raise RuntimeError('call fit() before update_frame()')

        x = np.asarray(x_t, dtype=np.float64)
        k_raw = (
            int(self.moments.assign_regimes(x[None, :])[0])
            if regime_k is None
            else int(regime_k)
        )
        if is_unknown and getattr(self, '_last_known_regime', None) is not None:
            k = int(self._last_known_regime)
        else:
            k = k_raw
            self._last_known_regime = k

        if self.mode == 'sensor_aligned':
            # O(d): 1 mean, 2d subtractions, d multiplications, 2d maxes
            x_perp = x - float(np.mean(x))
            z = (x_perp - self._mu_perp[k]) * self._inv_tau[k]
        else:
            z = (x - self.moments.means[k]) @ self._sub_op[k].T

        self._g_pos = np.maximum(0.0, self.decay * self._g_pos + z - self.slack_k)
        self._g_neg = np.maximum(0.0, self.decay * self._g_neg - z - self.slack_k)

        j_pos = int(np.argmax(self._g_pos))
        j_neg = int(np.argmax(self._g_neg))
        if self._g_pos[j_pos] >= self._g_neg[j_neg]:
            raw = float(self._g_pos[j_pos])
            dom_j, dom_s = j_pos, (1 if raw > 0 else 0)
        else:
            raw = float(self._g_neg[j_neg])
            dom_j, dom_s = j_neg, (-1 if raw > 0 else 0)

        thr = self.thresholds_per_regime.get(k, self.global_threshold)
        ratio = raw / (thr + 1e-12) if (np.isfinite(thr) and thr > 0) else 0.0
        return float(ratio), dom_j, dom_s

    def score_series(
        self,
        X: np.ndarray,
        regimes: Optional[np.ndarray] = None,
        lookback_prefix: Optional[np.ndarray] = None,
        lookback_regimes: Optional[np.ndarray] = None,
        unknown_mask: Optional[np.ndarray] = None,
    ) -> OrthoCUSUMResult:
        """Causal scoring of a test series (with optional clean lookback prefix)."""
        if self.moments is None:
            raise RuntimeError('call fit() before score_series()')

        Xt = np.asarray(X, dtype=np.float64)
        rt_raw = (
            self.moments.assign_regimes(Xt)
            if regimes is None
            else np.asarray(regimes, dtype=np.int32)
        )
        rt = self._stabilize_regimes(rt_raw, unknown_mask)

        if lookback_prefix is not None and len(lookback_prefix) > 0:
            Xp = np.asarray(lookback_prefix, dtype=np.float64)
            rp = (
                self.moments.assign_regimes(Xp)
                if lookback_regimes is None
                else np.asarray(lookback_regimes, dtype=np.int32)
            )
            X_all = np.vstack([Xp, Xt])
            r_all = np.concatenate([rp, rt])
            offset = len(Xp)
        else:
            X_all = Xt
            r_all = rt
            offset = 0

        raw_all, pos_all, neg_all = self._run_block_raw(X_all, r_all)
        raw = raw_all[offset:]
        pos = pos_all[offset:]
        neg = neg_all[offset:]

        n = len(Xt)
        thr_arr = np.array(
            [self.thresholds_per_regime.get(int(k), self.global_threshold) for k in rt],
            dtype=np.float64,
        )
        valid = np.isfinite(thr_arr) & (thr_arr > 0)
        ratio = np.where(valid, raw / (thr_arr + 1e-12), 0.0)

        pos_best_j = np.argmax(pos, axis=1)
        neg_best_j = np.argmax(neg, axis=1)
        pos_best_v = pos[np.arange(n), pos_best_j]
        neg_best_v = neg[np.arange(n), neg_best_j]

        use_pos = pos_best_v >= neg_best_v
        dom_j = np.where(use_pos, pos_best_j, neg_best_j).astype(np.int32)
        dom_s = np.where(raw <= 0.0, 0, np.where(use_pos, 1, -1)).astype(np.int32)

        return OrthoCUSUMResult(
            mode=self.mode,
            ratio=ratio,
            flagged=ratio >= 1.0,
            raw_max=raw,
            pos_cusum=pos,
            neg_cusum=neg,
            dominant_sensor=dom_j,
            dominant_sign=dom_s,
            regimes=rt,
        )
