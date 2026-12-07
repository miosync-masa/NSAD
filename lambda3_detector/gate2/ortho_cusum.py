"""Orthogonal-Complement CUSUM (Cycle 5.1 / v5.1 — Causal Sequential Extra-Audit & Real-Time Notification).

Mathematical foundation:
Gate 1's three temporal trend/jump observers (`StreamingJumpScorer`,
`StreamingGradualScorer`, `StreamingStructuralDriftScorer`) project onto the 1D
channel mean `_to_1d(events) = events.mean(axis=1)` in Gate 1's standardized
coordinate space. Their exact additive nullspace is:

    1^perp = { v in R^d : sum_{j=1}^d v_j = 0 }

Cycle 4–5.1 (`v4`, `v5`, `v5.1`) Adaptive Two-Stage Architecture (`TwoStageOrthoCUSUM`):
  * **Strict Separation of Wakeup Control vs Frozen Reference**:
      - Slow EWMA is permitted ONLY inside the Stage-2 wakeup controller.
      - Neither Stage 1 nor Stage 2 ever updates its normal reference (`RegimeMoments`)
        or alarm thresholds.
      - Long-term cumulative departure from the frozen reference is recorded
        monotonically in `frozen_cumulative_ledger` and never erased.
  * **Five Wakeup & Compute-Allocation Arms (`WAKEUP_MODES`)**:
      - `'A_fixed'`: Fixed train-quantile wakeup on frozen Stage 1.
      - `'B_ewma'`: O(d) clipped-EWMA innovation wakeup + severe-onset forced wakeup.
      - `'C_ewma_plus_frozen_accum'`: `'B_ewma'` + unfrozen cumulative deviation ledger
        + periodic strided forced verification during sustained frozen departures.
      - `'D_budgeted_audit'` (`v5.1` causal sequential): `'C_ewma_plus_frozen_accum'` +
        causal sequential token-bucket patrol over silent blocks using anchored causal ECDF
        priority (zero dependence on total series length `n`, zero whole-series sorting).
      - `'E_adaptive_allocator'` (`v5` / `v5.1` causal sequential): Coarse Block-Mean Exact
        Whitened Scout (`1/L` O(d^2) amortized cost, `L = 16`) + Frozen Sub-Slack Multi-Block
        Integrator + Coupled Base & Extra Causal Token-Bucket Allocator with honest
        `equivalent_od2_compute_fraction` accounting.
  * **Explicit Separation of Past-Interval Re-Analysis vs Zero-Horizon Real-Time Notification (`v5.1`)**:
      - `realtime_ratio` / `realtime_flagged` emit strictly at the causal decision clock frame `t`
        using ONLY frames `0 .. t` (`horizon = 0` exact prefix consistency).
      - `ratio` / `flagged` and `retrospective_reanalyzed_mask` record post-wakeup / post-block
        causal lookback re-analysis separately so historical onset localization is never conflated
        with zero-delay real-time notification.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .spatial_moment import RegimeMoments, _robust_loc_scale_array

MODES = ('sensor_aligned', 'project_then_whiten', 'whiten_then_project')
WAKEUP_MODES = (
    'A_fixed',
    'B_ewma',
    'C_ewma_plus_frozen_accum',
    'D_budgeted_audit',
    'E_adaptive_allocator',
)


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
    """Dynamic observer on Gate 1's `(d-1)`-dimensional nullspace `1^perp`."""

    mode: str = 'sensor_aligned'
    slack_k: float = 0.5
    decay: float = 0.995
    percentile: float = 99.0
    trim_fraction: float = 0.01
    reg_lambda: float = 1e-3
    min_channel_var: float = 0.02
    min_frames_per_regime: int = 30

    moments: Optional[RegimeMoments] = None
    thresholds_per_regime: Dict[int, float] = field(default_factory=dict)
    global_threshold: float = float('inf')

    _mu_perp: Optional[np.ndarray] = field(default=None, repr=False)       # (K, d)
    _inv_tau: Optional[np.ndarray] = field(default=None, repr=False)       # (K, d)
    _sub_op: Optional[np.ndarray] = field(default=None, repr=False)        # (K, d, d)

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
        self._mu_perp = moments.means - moments.means.mean(axis=1, keepdims=True)

        P = np.eye(d, dtype=np.float64) - np.full((d, d), 1.0 / d, dtype=np.float64)
        inv_tau = np.empty((K, d), dtype=np.float64)
        var_floor = max(self.reg_lambda, self.min_channel_var)
        for k in range(K):
            cov_perp = P @ (0.5 * (moments.covariances[k] + moments.covariances[k].T)) @ P
            # Floor prevents dead/regime-constant channels (var=0 in train) from
            # magnifying test quantization steps by 1/sqrt(1e-3) = 31.6x!
            var_diag = np.maximum(np.diag(cov_perp), var_floor)
            inv_tau[k] = 1.0 / np.sqrt(var_diag)
        self._inv_tau = inv_tau

        if self.mode == 'project_then_whiten':
            Q = helmert_basis(d)
            sub_op = np.empty((K, d, d), dtype=np.float64)
            for k in range(K):
                sym = 0.5 * (moments.covariances[k] + moments.covariances[k].T)
                cov_sub = Q.T @ sym @ Q
                evals, evecs = np.linalg.eigh(cov_sub)
                inv_sq = 1.0 / np.sqrt(np.maximum(evals, var_floor))
                W_sub = (evecs * inv_sq) @ evecs.T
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
            x_perp = X - X.mean(axis=1, keepdims=True)
            y = x_perp - self._mu_perp[regimes]
            return y * self._inv_tau[regimes]

        Z = np.empty((n, d), dtype=np.float64)
        for k in np.unique(regimes):
            mask = regimes == k
            diff = X[mask] - self.moments.means[k]
            Z[mask] = diff @ self._sub_op[k].T
        return Z

    def _run_innovations_cusum(
        self, Z: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run causal two-sided Page's CUSUM on precomputed innovations `Z`."""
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

    def _run_block_raw(
        self, X: np.ndarray, regimes: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        Z = self._transform_block(X, regimes)
        return self._run_innovations_cusum(Z)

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
        """Strict O(d) single-frame online update (in `sensor_aligned` mode)."""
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


def _ewma_center_innovations(
    Z: np.ndarray,
    regimes: Optional[np.ndarray] = None,
    n_regimes: int = 1,
    alpha: float = 0.025,
    clip_sigma: float = 3.0,
    release_run: int = 5,
) -> np.ndarray:
    """Causal O(n*d) per-regime spike-guarded EWMA standardization for Stage-2 wakeup ONLY.

    1. Tracks `mean_ewma[k]` per regime `k` in O(d) per frame so normal switches between
       regimes with different test offsets do not create artificial wakeup jumps.
    2. Tracks `scale_ewma[k] >= 1.0` (clamped below at 1.0 so sensitivity is never
       artificially inflated on quiet channels, while a channel whose fluctuation scale
       permanently expanded in test triggers immediate onset wakeup and then settles
       instead of holding Stage 2 awake for weeks).
    3. Never modifies Stage 1 or Stage 2 frozen normal references or alarm scores.
    """
    n, d = Z.shape
    K = max(1, int(n_regimes))
    regs = np.zeros(n, dtype=np.int32) if regimes is None else np.asarray(regimes, dtype=np.int32)
    Z_tilde = np.empty_like(Z)
    mean_ewma = np.zeros((K, d), dtype=np.float64)
    mad_ewma = np.full((K, d), 0.8, dtype=np.float64)
    exc_run = np.zeros((K, d), dtype=np.int32)
    one_m = 1.0 - alpha

    for t in range(n):
        k = int(regs[t]) if 0 <= int(regs[t]) < K else 0
        zt = Z[t]
        mu_k = mean_ewma[k]
        sc_k = np.maximum(1.0, 1.2533 * mad_ewma[k])
        diff = zt - mu_k
        norm_diff = diff / sc_k
        Z_tilde[t] = norm_diff

        outside = np.abs(norm_diff) > clip_sigma
        exc_run[k] = np.where(outside, exc_run[k] + 1, 0)
        clipped = np.clip(zt, mu_k - clip_sigma * sc_k, mu_k + clip_sigma * sc_k)
        target = np.where(exc_run[k] >= release_run, zt, clipped)
        mean_ewma[k] = one_m * mu_k + alpha * target
        dev_target = np.where(
            exc_run[k] >= release_run, np.abs(zt - mean_ewma[k]), np.minimum(np.abs(diff), clip_sigma * sc_k)
        )
        mad_ewma[k] = one_m * mad_ewma[k] + alpha * dev_target
    return Z_tilde


@dataclass
class TwoStageOrthoCUSUMResult:
    """Output of TwoStageOrthoCUSUM (`v4`, `v5`, and `v5.1` causal sequential + real-time telemetry)."""

    mode: str
    wakeup_mode: str
    ratio: np.ndarray                     # (n,) max(stage1_ratio, stage2_ratio incl. causal lookback)
    flagged: np.ndarray                   # (n,) bool (`ratio >= 1.0`)
    stage1_ratio: np.ndarray              # (n,) always-on O(d) frozen sensor_aligned ratio
    stage2_ratio: np.ndarray              # (n,) local O(d^2) frozen project_then_whiten ratio
    stage2_flagged: np.ndarray            # (n,) bool (`stage2_ratio >= 1.0`)
    stage2_evaluated_mask: np.ndarray     # (n,) bool frames where O(d^2) Stage 2 ran
    stage2_active_fraction: float         # fraction of frames evaluated by O(d^2) Stage 2
    n_candidate_spans: int                # number of spans evaluated by Stage 2
    frozen_cumulative_ledger: np.ndarray  # (n,) monotone unfrozen cumulative excess ledger
    audit_only_evaluated_mask: np.ndarray # (n,) bool frames evaluated specifically by audit/scout
    audit_only_flagged: np.ndarray        # (n,) bool frames flagged specifically by audit/scout
    dominant_sensor: np.ndarray           # (n,) physical sensor index
    dominant_sign: np.ndarray             # (n,) +1 / -1 / 0
    regimes: np.ndarray                   # (n,) stabilized regime per frame
    coarse_scout_od2_fraction: float = 0.0
    equivalent_od2_compute_fraction: float = 0.0
    subslack_block_flagged: Optional[np.ndarray] = None
    # V5.1: Explicit separation of zero-horizon real-time causal notification vs past re-analysis
    realtime_ratio: Optional[np.ndarray] = None
    realtime_flagged: Optional[np.ndarray] = None
    realtime_stage2_ratio: Optional[np.ndarray] = None
    realtime_stage2_flagged: Optional[np.ndarray] = None
    realtime_audit_flagged: Optional[np.ndarray] = None
    retrospective_reanalyzed_mask: Optional[np.ndarray] = None
    extra_audit_evaluated_mask: Optional[np.ndarray] = None


class _CausalExtraAuditTokenBucket:
    """Strictly online-causal token bucket + anchored causal ECDF priority selector (`v5.1`).

    Eliminates Finding F1 (total-series-length `n` sizing and whole-series sorting):
      1. Budget accrues solely from elapsed frames:
         `B_m = min(B_max, max(0, B_{m-1} + rate * m_len - deduct_frames))` with `B_{-1} = 0.0`.
         Because dispatches require `B_m >= extra_cost`, cumulative extra frames audited up to
         ANY prefix `T` deterministically satisfy `sum(extra_cost) <= rate * T` without knowing `n`.
      2. Priority ranking uses ONLY observations up to the current block via an anchored causal
         ECDF (`64` frozen reference quantiles from `fit()` + FIFO ring of `192` prior test blocks).
      3. Two-tier priority-reserved dispatch keeps `reserve` tokens during routine overflow-patrol
         dispatches so unexpected high-priority silent drifts are never starved by quiet patrols.
    """

    def __init__(self, rate: float, block_len: int, ref_sketch: Optional[np.ndarray]) -> None:
        self.rate = max(0.0, float(rate))
        self.block_len = max(4, int(block_len))
        self.b_max = max(
            5.0 * float(self.block_len),
            10.0 * max(self.rate, 0.01) * float(self.block_len),
        )
        self.bucket = 0.0
        if ref_sketch is not None and len(ref_sketch) > 0:
            self.ref_sketch = np.sort(np.asarray(ref_sketch, dtype=np.float64))
        else:
            self.ref_sketch = np.linspace(0.1, 1.5, 64, dtype=np.float64)
        self.recent_prios: deque = deque(maxlen=192)

    def step(
        self,
        m_len: int,
        priority_val: float,
        extra_cost: int,
        is_eligible: bool,
        deduct_frames: int = 0,
    ) -> bool:
        if self.rate > 0.0 or deduct_frames > 0:
            self.bucket = min(
                self.b_max,
                max(0.0, self.bucket + self.rate * float(m_len) - float(deduct_frames)),
            )
        if not is_eligible or extra_cost <= 0:
            return False

        pval = float(priority_val)
        c_ref = int(np.searchsorted(self.ref_sketch, pval, side='right'))
        c_rec = sum(1 for v in self.recent_prios if v <= pval)
        denom = max(1, len(self.ref_sketch) + len(self.recent_prios))
        ecdf_rank = float(c_ref + c_rec) / float(denom)
        self.recent_prios.append(pval)

        if self.rate <= 0.0 or self.bucket < float(extra_cost):
            return False

        fill = self.bucket / max(self.b_max, 1.0)
        q_target = max(0.0, 1.0 - min(1.0, 1.25 * self.rate))
        emerg_reserve = 0.0 if self.rate >= 0.35 else 2.0 * float(self.block_len)

        tier0_emergency = ecdf_rank >= max(0.97, q_target)
        above_emerg = (self.bucket - float(extra_cost)) >= emerg_reserve
        tier1_priority = above_emerg and (
            (ecdf_rank >= q_target)
            or (fill >= 0.72 and ecdf_rank >= max(0.0, q_target - 0.08))
        )
        tier2_patrol = above_emerg and (fill >= 0.88)
        if tier0_emergency or tier1_priority or tier2_patrol:
            self.bucket = max(0.0, self.bucket - float(extra_cost))
            return True
        return False


@dataclass
class TwoStageOrthoCUSUM:
    """Adaptive Two-Stage `1^perp` CUSUM (`v4` Modes A–C + `v5.1` Causal Sequential Modes D & E)."""

    wakeup_mode: str = 'C_ewma_plus_frozen_accum'
    wakeup_percentile: float = 98.0
    wakeup_ratio: Optional[float] = None
    min_wakeup_run: int = 3
    warmup_frames: int = 20
    cooldown_frames: int = 4

    # EWMA wakeup-only parameters (never touches frozen normal reference!)
    ewma_alpha: float = 0.025
    ewma_clip_sigma: float = 3.0
    wakeup_decay: float = 0.96
    severe_z_force: float = 4.5
    onset_burst_frames: int = 20
    sustained_floor_ratio: float = 0.75
    sustained_recheck_stride: int = 360

    # Arm D silent-region budgeted audit parameters
    extra_silent_audit_budget: float = 0.05
    target_total_budget: Optional[float] = None
    audit_window_frames: int = 36

    # Cycle 5 / 5.1 (`v5` / `v5.1`) Arm E coarse block-mean exact whitened scout + token-bucket allocator
    scout_block_frames: int = 16
    subslack_k: float = 0.25
    subslack_decay: float = 0.90
    allocator_base_stage2_budget: float = 0.11

    slack_k: float = 0.5
    decay: float = 0.995
    percentile: float = 99.0
    trim_fraction: float = 0.01
    reg_lambda: float = 1e-3
    min_channel_var: float = 0.02
    min_frames_per_regime: int = 30

    wakeup_thresholds_per_regime: Dict[int, float] = field(default_factory=dict)
    global_wakeup_threshold: float = float('inf')
    ewma_wakeup_thresholds_per_regime: Dict[int, float] = field(default_factory=dict)
    global_ewma_wakeup_threshold: float = float('inf')

    scout_block_scale_per_regime: Dict[int, np.ndarray] = field(default_factory=dict, repr=False)
    global_scout_block_scale: Optional[np.ndarray] = field(default=None, repr=False)
    subslack_thresholds_per_regime: Dict[int, float] = field(default_factory=dict)
    global_subslack_threshold: float = float('inf')
    scout_evidence_thresholds_per_regime: Dict[int, float] = field(default_factory=dict)
    global_scout_evidence_threshold: float = 1.0
    _ref_d_suspicion_sketch: Optional[np.ndarray] = field(default=None, repr=False)
    _ref_e_priority_sketch: Optional[np.ndarray] = field(default=None, repr=False)

    stage1_aligned: Optional[OrthogonalComplementCUSUM] = field(default=None, repr=False)
    stage2_whitened: Optional[OrthogonalComplementCUSUM] = field(default=None, repr=False)
    _wakeup_cusum_helper: Optional[OrthogonalComplementCUSUM] = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.wakeup_mode not in WAKEUP_MODES:
            raise ValueError(f'unknown wakeup_mode {self.wakeup_mode!r}; expected {WAKEUP_MODES}')
        if not (50.0 <= self.wakeup_percentile < 100.0):
            raise ValueError('wakeup_percentile must lie in [50.0, 100.0)')
        if self.wakeup_ratio is not None and not (0.0 < self.wakeup_ratio <= 1.0):
            raise ValueError('wakeup_ratio must lie in (0, 1]')
        if self.min_wakeup_run < 1:
            raise ValueError('min_wakeup_run must be >= 1')
        if self.warmup_frames < 0 or self.cooldown_frames < 0:
            raise ValueError('warmup_frames and cooldown_frames must be >= 0')
        if self.scout_block_frames < 4:
            raise ValueError('scout_block_frames must be >= 4')

    def _compute_raw_whitened_blocks(
        self, X: np.ndarray, regs: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int]]]:
        """Compute exact block-mean whitened `1^perp` vectors (`1` O(d^2) matvec per `L` frames)."""
        s2 = self.stage2_whitened
        moments = s2.moments
        n, d = X.shape
        L = self.scout_block_frames
        spans: List[Tuple[int, int]] = []
        w_list: List[np.ndarray] = []
        k_list: List[int] = []
        for s in range(0, n, L):
            e = min(n - 1, s + L - 1)
            m_len = e - s + 1
            if m_len < 4 and spans:
                break
            r_sl = regs[s : e + 1]
            uniq_r, cnt_r = np.unique(r_sl, return_counts=True)
            k_dom = int(uniq_r[int(np.argmax(cnt_r))])
            # O(d) regime-centered mean departure; exact common-mode shift invariant via `_sub_op`
            delta_bar = (X[s : e + 1] - moments.means[r_sl]).mean(axis=0)
            w_m = np.sqrt(float(m_len)) * (s2._sub_op[k_dom] @ delta_bar)
            spans.append((s, e))
            w_list.append(w_m)
            k_list.append(k_dom)
        if not w_list:
            return (
                np.empty((0, d), dtype=np.float64),
                np.empty(0, dtype=np.int32),
                [],
            )
        return np.stack(w_list, axis=0), np.asarray(k_list, dtype=np.int32), spans

    def _run_subslack_block_cusum(
        self, W_norm: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Causal multi-block frozen CUSUM with low `subslack_k` to break `slack_k=0.5` deadzone."""
        m_n, d = W_norm.shape
        pos = np.zeros((m_n, d), dtype=np.float64)
        neg = np.zeros((m_n, d), dtype=np.float64)
        gp = np.zeros(d, dtype=np.float64)
        gn = np.zeros(d, dtype=np.float64)
        dec = self.subslack_decay
        k_sl = self.subslack_k
        for m in range(m_n):
            wm = W_norm[m]
            gp = np.maximum(0.0, dec * gp + wm - k_sl)
            gn = np.maximum(0.0, dec * gn - wm - k_sl)
            pos[m] = gp
            neg[m] = gn
        raw_max = np.maximum(pos.max(axis=1), neg.max(axis=1))
        return raw_max, pos, neg

    def fit(
        self,
        reference_blocks: Sequence[np.ndarray],
        moments: Optional[RegimeMoments] = None,
        reference_regimes: Optional[Sequence[np.ndarray]] = None,
    ) -> 'TwoStageOrthoCUSUM':
        """Fit frozen O(d) Stage 1, frozen Stage 2, and wakeup/scout models on reference blocks."""
        blocks = [np.asarray(b, dtype=np.float64) for b in reference_blocks if len(b) > 0]
        if not blocks:
            raise ValueError('at least one non-empty reference block is required')
        if moments is None:
            moments = RegimeMoments.from_reference_windows(blocks, reg_lambda=self.reg_lambda)

        common_kw = dict(
            slack_k=self.slack_k,
            decay=self.decay,
            percentile=self.percentile,
            trim_fraction=self.trim_fraction,
            reg_lambda=self.reg_lambda,
            min_channel_var=self.min_channel_var,
            min_frames_per_regime=self.min_frames_per_regime,
        )
        self.stage1_aligned = OrthogonalComplementCUSUM(mode='sensor_aligned', **common_kw).fit(
            blocks, moments=moments, reference_regimes=reference_regimes
        )
        self.stage2_whitened = OrthogonalComplementCUSUM(
            mode='project_then_whiten', **common_kw
        ).fit(blocks, moments=moments, reference_regimes=reference_regimes)

        # Short-memory wakeup helper (wakeup_decay=0.96 avoids 500-frame double-exponential tail)
        self._wakeup_cusum_helper = OrthogonalComplementCUSUM(
            mode='sensor_aligned',
            slack_k=self.slack_k,
            decay=self.wakeup_decay,
            reg_lambda=self.reg_lambda,
            min_channel_var=self.min_channel_var,
        )

        s1_scores: List[np.ndarray] = []
        s1_ewma_scores: List[np.ndarray] = []
        s1_regs: List[np.ndarray] = []
        raw_w_blocks: List[np.ndarray] = []
        raw_k_blocks: List[np.ndarray] = []
        raw_z1_blocks: List[Tuple[np.ndarray, List[Tuple[int, int]]]] = []
        d_susps: List[float] = []
        L_d = min(max(12, self.audit_window_frames), self.scout_block_frames)

        for idx, blk in enumerate(blocks):
            regs = (
                moments.assign_regimes(blk)
                if reference_regimes is None
                else np.asarray(reference_regimes[idx], dtype=np.int32)
            )
            Z_blk = self.stage1_aligned._transform_block(blk, regs)
            raw_max, _, _ = self.stage1_aligned._run_innovations_cusum(Z_blk)
            Z_ewma = _ewma_center_innovations(
                Z_blk,
                regimes=regs,
                n_regimes=moments.n_regimes,
                alpha=self.ewma_alpha,
                clip_sigma=self.ewma_clip_sigma,
            )
            ewma_max, _, _ = self._wakeup_cusum_helper._run_innovations_cusum(Z_ewma)
            s1_scores.append(raw_max)
            s1_ewma_scores.append(ewma_max)
            s1_regs.append(regs)

            for s_d in range(0, len(Z_ewma), L_d):
                e_d = min(len(Z_ewma) - 1, s_d + L_d - 1)
                if (e_d - s_d + 1) < 4 and s_d > 0:
                    break
                zw = Z_ewma[s_d : e_d + 1]
                md = float(np.linalg.norm(zw.mean(axis=0)) / np.sqrt(float(Z_ewma.shape[1])))
                mc = float(np.max(np.abs(zw.mean(axis=0))))
                d_susps.append(md + 0.5 * mc)

            w_b, k_b, sp_b = self._compute_raw_whitened_blocks(blk, regs)
            if len(w_b) > 0:
                raw_w_blocks.append(w_b)
                raw_k_blocks.append(k_b)
                raw_z1_blocks.append((Z_blk, sp_b))

        if d_susps:
            self._ref_d_suspicion_sketch = np.percentile(
                np.asarray(d_susps, dtype=np.float64), np.linspace(0.0, 100.0, 64)
            ).astype(np.float64)
        else:
            self._ref_d_suspicion_sketch = np.linspace(0.05, 1.0, 64, dtype=np.float64)

        scores_cat = np.concatenate(s1_scores)
        ewma_cat = np.concatenate(s1_ewma_scores)
        regs_cat = np.concatenate(s1_regs)

        self.global_wakeup_threshold = max(
            float(np.percentile(scores_cat, self.wakeup_percentile)), 1e-9
        )
        self.global_ewma_wakeup_threshold = max(
            float(np.percentile(ewma_cat, self.wakeup_percentile)), 1e-9
        )
        self.wakeup_thresholds_per_regime = {}
        self.ewma_wakeup_thresholds_per_regime = {}

        for k in range(moments.n_regimes):
            mk = regs_cat == k
            alarm_thr = self.stage1_aligned.thresholds_per_regime.get(
                k, self.stage1_aligned.global_threshold
            )
            if int(mk.sum()) < self.min_frames_per_regime:
                w_thr = self.global_wakeup_threshold
                ew_thr = self.global_ewma_wakeup_threshold
            else:
                w_thr = max(float(np.percentile(scores_cat[mk], self.wakeup_percentile)), 1e-9)
                ew_thr = max(float(np.percentile(ewma_cat[mk], self.wakeup_percentile)), 1e-9)
            self.wakeup_thresholds_per_regime[k] = min(w_thr, 0.85 * alarm_thr)
            self.ewma_wakeup_thresholds_per_regime[k] = ew_thr

        # Calibrate Cycle 5 / 5.1 (`v5` / `v5.1`) Coarse Block-Mean Whitened Scout & Priority Sketch
        d = moments.n_features
        if raw_w_blocks:
            w_all = np.vstack(raw_w_blocks)
            k_all = np.concatenate(raw_k_blocks)
            _, glob_sc = _robust_loc_scale_array(w_all, min_scale=0.35)
            self.global_scout_block_scale = glob_sc
            self.scout_block_scale_per_regime = {}
            for k in range(moments.n_regimes):
                mk_b = k_all == k
                if int(mk_b.sum()) >= 12:
                    _, sc_k = _robust_loc_scale_array(w_all[mk_b], min_scale=0.35)
                    self.scout_block_scale_per_regime[k] = sc_k
                else:
                    self.scout_block_scale_per_regime[k] = glob_sc

            sub_scores: List[np.ndarray] = []
            evid_scores: List[np.ndarray] = []
            w_ew_list: List[np.ndarray] = []
            w_norm_list: List[np.ndarray] = []
            sc_mat_list: List[np.ndarray] = []
            alpha_blk = min(0.25, self.ewma_alpha * float(self.scout_block_frames))
            for w_b, k_b in zip(raw_w_blocks, raw_k_blocks):
                sc_mat = np.stack([self.scout_block_scale_per_regime[int(kv)] for kv in k_b], axis=0)
                w_norm = w_b / sc_mat
                g_max, _, _ = self._run_subslack_block_cusum(w_norm)
                sub_scores.append(g_max)
                w_ew = _ewma_center_innovations(
                    w_norm,
                    regimes=k_b,
                    n_regimes=moments.n_regimes,
                    alpha=alpha_blk,
                    clip_sigma=self.ewma_clip_sigma,
                )
                ev = np.max(np.abs(w_ew), axis=1) + 0.5 * (
                    np.linalg.norm(w_ew, axis=1) / np.sqrt(float(d))
                )
                evid_scores.append(ev)
                w_ew_list.append(w_ew)
                w_norm_list.append(w_norm)
                sc_mat_list.append(sc_mat)

            sub_cat = np.concatenate(sub_scores)
            evid_cat = np.concatenate(evid_scores)
            self.global_subslack_threshold = _trimmed_percentile(
                sub_cat, percentile=self.percentile, trim=self.trim_fraction
            )
            self.global_scout_evidence_threshold = max(float(np.percentile(evid_cat, 97.5)), 0.5)
            self.subslack_thresholds_per_regime = {}
            self.scout_evidence_thresholds_per_regime = {}
            for k in range(moments.n_regimes):
                mk_b = k_all == k
                if int(mk_b.sum()) >= 12:
                    t_sub = _trimmed_percentile(
                        sub_cat[mk_b], percentile=self.percentile, trim=self.trim_fraction
                    )
                    self.subslack_thresholds_per_regime[k] = (
                        t_sub if np.isfinite(t_sub) else self.global_subslack_threshold
                    )
                    self.scout_evidence_thresholds_per_regime[k] = max(
                        float(np.percentile(evid_cat[mk_b], 97.5)), 0.5
                    )
                else:
                    self.subslack_thresholds_per_regime[k] = self.global_subslack_threshold
                    self.scout_evidence_thresholds_per_regime[k] = self.global_scout_evidence_threshold

            e_prios: List[np.ndarray] = []
            for k_b, ev, w_ew, w_norm, sc_mat, (z_b, sp_b) in zip(
                raw_k_blocks, evid_scores, w_ew_list, w_norm_list, sc_mat_list, raw_z1_blocks
            ):
                tau_b = np.array(
                    [self.scout_evidence_thresholds_per_regime[int(kv)] for kv in k_b],
                    dtype=np.float64,
                )
                rho_b = ev / np.maximum(tau_b, 1e-6)
                ew_sub_b, _, _ = self._run_subslack_block_cusum(w_ew)
                thr_s_b = np.array(
                    [self.subslack_thresholds_per_regime[int(kv)] for kv in k_b],
                    dtype=np.float64,
                )
                pi_ew_b = np.where(
                    np.isfinite(thr_s_b) & (thr_s_b > 0), ew_sub_b / (thr_s_b + 1e-12), 0.0
                )
                wg_b = np.zeros(len(sp_b), dtype=np.float64)
                for mi, (sm, em) in enumerate(sp_b):
                    z1_v = (
                        np.abs(z_b[sm : em + 1].mean(axis=0))
                        * np.sqrt(float(em - sm + 1))
                        / sc_mat[mi]
                    )
                    wg_b[mi] = max(0.0, float(np.max(np.abs(w_norm[mi]) - 1.10 * z1_v)) / 1.6)
                e_prios.append(np.maximum(rho_b, 1.35 * pi_ew_b) + wg_b)
            if e_prios:
                self._ref_e_priority_sketch = np.percentile(
                    np.concatenate(e_prios), np.linspace(0.0, 100.0, 64)
                ).astype(np.float64)
            else:
                self._ref_e_priority_sketch = np.linspace(0.1, 1.5, 64, dtype=np.float64)
        else:
            self.global_scout_block_scale = np.ones(d, dtype=np.float64)
            self.scout_block_scale_per_regime = {
                k: np.ones(d, dtype=np.float64) for k in range(moments.n_regimes)
            }
            self._ref_e_priority_sketch = np.linspace(0.1, 1.5, 64, dtype=np.float64)

        return self

    @staticmethod
    def _sustained_mask(raw_wake: np.ndarray, min_run: int) -> np.ndarray:
        if min_run <= 1:
            return raw_wake
        out = np.zeros_like(raw_wake, dtype=bool)
        run = 0
        for t in range(len(raw_wake)):
            if raw_wake[t]:
                run += 1
                if run >= min_run:
                    out[t] = True
            else:
                run = 0
        return out

    @staticmethod
    def _merge_woken_spans(
        trigger_mask: np.ndarray, warmup: int, cooldown: int
    ) -> List[Tuple[int, int]]:
        n = len(trigger_mask)
        idx = np.flatnonzero(trigger_mask)
        if idx.size == 0:
            return []
        spans: List[Tuple[int, int]] = []
        cur_s = max(0, int(idx[0]) - warmup)
        cur_e = min(n - 1, int(idx[0]) + cooldown)
        for raw_i in idx[1:]:
            s = max(0, int(raw_i) - warmup)
            e = min(n - 1, int(raw_i) + cooldown)
            if s <= cur_e + 1:
                cur_e = max(cur_e, e)
            else:
                spans.append((cur_s, cur_e))
                cur_s, cur_e = s, e
        spans.append((cur_s, cur_e))
        return spans

    def _build_severe_and_sustained_triggers(
        self,
        r1: np.ndarray,
        Z_test: np.ndarray,
        Z_ewma_test: np.ndarray,
        include_sustained_strided: bool,
    ) -> np.ndarray:
        """Forced wakeup triggers for severe onset/shock and (in C/D) strided sustained checks."""
        n = len(r1)
        trig = np.zeros(n, dtype=bool)
        # 1. Severe shock relative to per-regime adaptive scale:
        #    either extreme 1-frame shock (>= severe_z_force + 2.0) or >= 2-frame severe excursion
        abs_max = np.max(np.abs(Z_ewma_test), axis=1)
        severe_now = abs_max >= self.severe_z_force
        severe_2f = severe_now & np.concatenate(([False], severe_now[:-1]))
        trig |= (abs_max >= (self.severe_z_force + 2.0)) | severe_2f

        # 2. Rising-edge forced wakeup when frozen Stage 1 first crosses alarm (>= 1.0)
        in_severe = False
        onset_rem = 0
        sustained_count = 0
        for t in range(n):
            val = float(r1[t])
            if val >= 1.0:
                if not in_severe:
                    in_severe = True
                    onset_rem = self.onset_burst_frames
                if onset_rem > 0:
                    trig[t] = True
                    onset_rem -= 1
            else:
                in_severe = False
                onset_rem = 0

            # 3. Strided mandatory verification during sustained frozen departure (Modes C & D)
            if include_sustained_strided:
                if val >= self.sustained_floor_ratio:
                    sustained_count += 1
                    if (
                        sustained_count >= self.warmup_frames
                        and (sustained_count % max(self.sustained_recheck_stride, 64)) == 0
                    ):
                        trig[t] = True
                else:
                    sustained_count = 0
        return trig

    def score_series(
        self,
        X: np.ndarray,
        regimes: Optional[np.ndarray] = None,
        lookback_prefix: Optional[np.ndarray] = None,
        lookback_regimes: Optional[np.ndarray] = None,
        unknown_mask: Optional[np.ndarray] = None,
        external_wakeup_mask: Optional[np.ndarray] = None,
        nonfire_exclude_mask: Optional[np.ndarray] = None,
        wakeup_mode: Optional[str] = None,
        target_total_budget: Optional[float] = None,
        extra_silent_audit_budget: Optional[float] = None,
    ) -> TwoStageOrthoCUSUMResult:
        """Run O(d) Stage 1 everywhere and strictly causal sequential Stage 2 (`v5.1`).

        Separates:
          * Zero-horizon real-time causal notification (`realtime_ratio`, `realtime_flagged`,
            `realtime_stage2_ratio`, `realtime_stage2_flagged`, `realtime_audit_flagged`),
            emitted strictly at decision clock frame `t` using ONLY frames `0 .. t` (`horizon = 0`).
          * Bounded-lookback retrospective interval analysis (`ratio`, `flagged`, `stage2_ratio`,
            `stage2_flagged`, `retrospective_reanalyzed_mask`), where historical frames `s < t`
            re-analyzed during causal warmup or block completion at `t` are explicitly marked.
        """
        if self.stage1_aligned is None or self.stage2_whitened is None:
            raise RuntimeError('call fit() before score_series()')

        w_mode = self.wakeup_mode if wakeup_mode is None else wakeup_mode
        if w_mode not in WAKEUP_MODES:
            raise ValueError(f'unknown wakeup_mode {w_mode!r}')

        Xt = np.asarray(X, dtype=np.float64)
        n = len(Xt)
        if n == 0:
            empty_f = np.empty(0, dtype=np.float64)
            empty_b = np.empty(0, dtype=bool)
            empty_i = np.empty(0, dtype=np.int32)
            return TwoStageOrthoCUSUMResult(
                mode='two_stage_align_then_whiten',
                wakeup_mode=w_mode,
                ratio=empty_f,
                flagged=empty_b,
                stage1_ratio=empty_f,
                stage2_ratio=empty_f,
                stage2_flagged=empty_b,
                stage2_evaluated_mask=empty_b,
                stage2_active_fraction=0.0,
                n_candidate_spans=0,
                frozen_cumulative_ledger=empty_f,
                audit_only_evaluated_mask=empty_b,
                audit_only_flagged=empty_b,
                dominant_sensor=empty_i,
                dominant_sign=empty_i,
                regimes=empty_i,
                coarse_scout_od2_fraction=0.0,
                equivalent_od2_compute_fraction=0.0,
                subslack_block_flagged=empty_b,
                realtime_ratio=empty_f,
                realtime_flagged=empty_b,
                realtime_stage2_ratio=empty_f,
                realtime_stage2_flagged=empty_b,
                realtime_audit_flagged=empty_b,
                retrospective_reanalyzed_mask=empty_b,
                extra_audit_evaluated_mask=empty_b,
            )

        res1 = self.stage1_aligned.score_series(
            Xt,
            regimes=regimes,
            lookback_prefix=lookback_prefix,
            lookback_regimes=lookback_regimes,
            unknown_mask=unknown_mask,
        )
        rt = res1.regimes
        r1 = res1.ratio

        if lookback_prefix is not None and len(lookback_prefix) > 0:
            Xp = np.asarray(lookback_prefix, dtype=np.float64)
            rp = (
                self.stage1_aligned.moments.assign_regimes(Xp)
                if lookback_regimes is None
                else np.asarray(lookback_regimes, dtype=np.int32)
            )
            X_buf = np.vstack([Xp, Xt])
            r_buf = np.concatenate([rp, rt])
            offset = len(Xp)
        else:
            X_buf = Xt
            r_buf = rt
            offset = 0

        # Frozen 1^perp innovations & unfrozen monotone cumulative deviation ledger (never erased!)
        Z_buf = self.stage1_aligned._transform_block(X_buf, r_buf)
        Z_test = Z_buf[offset:]
        excess_step = np.maximum(0.0, np.max(np.abs(Z_test), axis=1) - (1.0 + self.slack_k))
        frozen_cum_ledger = np.cumsum(excess_step)
        Z_ewma_buf = _ewma_center_innovations(
            Z_buf,
            regimes=r_buf,
            n_regimes=self.stage1_aligned.moments.n_regimes,
            alpha=self.ewma_alpha,
            clip_sigma=self.ewma_clip_sigma,
        )
        Z_ewma_test = Z_ewma_buf[offset:]

        if w_mode == 'A_fixed':
            if self.wakeup_ratio is not None:
                raw_wake = r1 >= self.wakeup_ratio
            else:
                w_arr = np.array(
                    [
                        self.wakeup_thresholds_per_regime.get(int(k), self.global_wakeup_threshold)
                        for k in rt
                    ],
                    dtype=np.float64,
                )
                raw_wake = res1.raw_max >= w_arr
            wake = self._sustained_mask(raw_wake, self.min_wakeup_run) | res1.flagged
        else:
            # Modes B, C, D, E: slow clipped-EWMA + short-memory wakeup helper STRICTLY for wakeup!
            ewma_raw_buf, _, _ = self._wakeup_cusum_helper._run_innovations_cusum(Z_ewma_buf)
            ewma_raw = ewma_raw_buf[offset:]
            ew_arr = np.array(
                [
                    self.ewma_wakeup_thresholds_per_regime.get(
                        int(k), self.global_ewma_wakeup_threshold
                    )
                    for k in rt
                ],
                dtype=np.float64,
            )
            if w_mode == 'E_adaptive_allocator':
                # Tier-0 acute safety wakeup: severe shock/onset + selective 1.35x marginal surge
                raw_wake = ewma_raw >= (1.35 * ew_arr)
                forced = self._build_severe_and_sustained_triggers(
                    r1, Z_test, Z_ewma_test, include_sustained_strided=False
                )
                wake = self._sustained_mask(raw_wake, self.min_wakeup_run + 1) | forced
            else:
                raw_wake = ewma_raw >= ew_arr
                include_sustained = w_mode in ('C_ewma_plus_frozen_accum', 'D_budgeted_audit')
                forced = self._build_severe_and_sustained_triggers(
                    r1, Z_test, Z_ewma_test, include_sustained_strided=include_sustained
                )
                wake = self._sustained_mask(raw_wake, self.min_wakeup_run) | forced

        if external_wakeup_mask is not None:
            wake = wake | np.asarray(external_wakeup_mask, dtype=bool)

        excl = (
            np.zeros(n, dtype=bool)
            if nonfire_exclude_mask is None
            else np.asarray(nonfire_exclude_mask, dtype=bool)
        )

        # Chronological Stage-2 state & single-evaluation O(d^2) whitened innovation cache
        s2 = self.stage2_whitened
        d_feat = Xt.shape[1]
        z2_cache = np.zeros((len(X_buf), d_feat), dtype=np.float64)
        z2_done = np.zeros(len(X_buf), dtype=bool)

        def _ensure_z2(bs: int, be: int) -> None:
            rel_todo = np.flatnonzero(~z2_done[bs : be + 1])
            if rel_todo.size > 0:
                abs_idx = bs + rel_todo
                z2_cache[abs_idx] = s2._transform_block(X_buf[abs_idx], r_buf[abs_idx])
                z2_done[abs_idx] = True

        s2_thr_test = np.array(
            [s2.thresholds_per_regime.get(int(k), s2.global_threshold) for k in rt],
            dtype=np.float64,
        )
        s2_thr_valid = np.isfinite(s2_thr_test) & (s2_thr_test > 0)

        r2 = np.zeros(n, dtype=np.float64)
        rt_r2 = np.zeros(n, dtype=np.float64)
        rt_hist_r2 = np.zeros(n, dtype=np.float64)
        rt_hist_eval = np.zeros(n, dtype=bool)
        causal_prim_eval = np.zeros(n, dtype=bool)
        audit_only_eval = np.zeros(n, dtype=bool)
        extra_audit_eval = np.zeros(n, dtype=bool)
        retro_reanalyzed = np.zeros(n, dtype=bool)
        rt_audit_flagged = np.zeros(n, dtype=bool)
        subslack_flagged = np.zeros(n, dtype=bool)
        dom_j = res1.dominant_sensor.copy()
        dom_s = res1.dominant_sign.copy()
        n_spans_evaluated = 0

        # Online primary wakeup spans (`warmup=0` guarantees `[(a, min(b, t)) : a <= t]` is 100% causal!)
        prim_spans = self._merge_woken_spans(wake, warmup=0, cooldown=self.cooldown_frames)
        p_cursor = 0
        cur_prim: Optional[Dict[str, object]] = None

        def _step_active_prim(t_limit: int) -> None:
            nonlocal cur_prim
            if cur_prim is None:
                return
            b_end = min(int(cur_prim['b']), t_limit)
            nxt = int(cur_prim['next_t'])
            gp = cur_prim['gp']
            gn = cur_prim['gn']
            while nxt <= b_end:
                _ensure_z2(offset + nxt, offset + nxt)
                zt = z2_cache[offset + nxt]
                gp = np.maximum(0.0, s2.decay * gp + zt - s2.slack_k)
                gn = np.maximum(0.0, s2.decay * gn - zt - s2.slack_k)
                jp = int(np.argmax(gp))
                jn = int(np.argmax(gn))
                if float(gp[jp]) >= float(gn[jn]):
                    raw_v = float(gp[jp])
                    j_dom, s_dom = jp, (1 if raw_v > 0.0 else 0)
                else:
                    raw_v = float(gn[jn])
                    j_dom, s_dom = jn, (-1 if raw_v > 0.0 else 0)
                rat_v = (
                    raw_v / (float(s2_thr_test[nxt]) + 1e-12)
                    if bool(s2_thr_valid[nxt])
                    else 0.0
                )
                r2[nxt] = max(r2[nxt], rat_v)
                rt_hist_r2[nxt] = max(rt_hist_r2[nxt], rat_v)
                rt_r2[nxt] = max(rt_r2[nxt], rat_v)
                causal_prim_eval[nxt] = True
                rt_hist_eval[nxt] = True
                if res1.raw_max[nxt] <= 1e-12:
                    dom_j[nxt] = j_dom
                    dom_s[nxt] = s_dom
                nxt += 1
            cur_prim['gp'] = gp
            cur_prim['gn'] = gn
            cur_prim['next_t'] = nxt
            if nxt > int(cur_prim['b']):
                cur_prim = None

        def _advance_primary_to(t_limit: int) -> None:
            nonlocal p_cursor, cur_prim, n_spans_evaluated
            _step_active_prim(t_limit)
            while p_cursor < len(prim_spans) and prim_spans[p_cursor][0] <= t_limit:
                a, b = prim_spans[p_cursor]
                p_cursor += 1
                n_spans_evaluated += 1
                bs = max(0, offset + a - self.warmup_frames)
                be_a = offset + a
                _ensure_z2(bs, be_a)
                raw_sub, pos_sub, neg_sub = s2._run_innovations_cusum(z2_cache[bs : be_a + 1])
                t_start = max(0, bs - offset)
                sub_from = t_start - (bs - offset)
                raw_t = raw_sub[sub_from:]
                pos_t = pos_sub[sub_from:]
                neg_t = neg_sub[sub_from:]
                ratio_w = np.where(
                    s2_thr_valid[t_start : a + 1],
                    raw_t / (s2_thr_test[t_start : a + 1] + 1e-12),
                    0.0,
                )
                if t_start < a:
                    retro_reanalyzed[t_start:a] |= (~rt_hist_eval[t_start:a]) | (
                        ratio_w[:-1] > r2[t_start:a]
                    )
                r2[t_start : a + 1] = np.maximum(r2[t_start : a + 1], ratio_w)
                rt_hist_r2[t_start : a + 1] = np.maximum(rt_hist_r2[t_start : a + 1], ratio_w)
                # Real-time causal emission occurs strictly at wakeup frame `a` (never `< a`!)
                rt_r2[a] = max(rt_r2[a], float(np.max(ratio_w)))
                causal_prim_eval[t_start : a + 1] = True
                rt_hist_eval[t_start : a + 1] = True

                silent = res1.raw_max[t_start : a + 1] <= 1e-12
                if np.any(silent):
                    m_w = len(raw_t)
                    pj = np.argmax(pos_t, axis=1)
                    nj = np.argmax(neg_t, axis=1)
                    pv = pos_t[np.arange(m_w), pj]
                    nv = neg_t[np.arange(m_w), nj]
                    up = pv >= nv
                    s2_j = np.where(up, pj, nj).astype(np.int32)
                    s2_s = np.where(raw_t <= 0.0, 0, np.where(up, 1, -1)).astype(np.int32)
                    idx_slice = np.arange(t_start, a + 1)[silent]
                    dom_j[idx_slice] = s2_j[silent]
                    dom_s[idx_slice] = s2_s[silent]

                if a + 1 <= b:
                    cur_prim = {
                        'a': a,
                        'b': b,
                        'gp': pos_sub[-1].copy(),
                        'gn': neg_sub[-1].copy(),
                        'next_t': a + 1,
                    }
                    _step_active_prim(t_limit)

        def _apply_audit_span(
            s_blk: int,
            e_blk: int,
            warm_blk: int,
            is_full_realtime_block: bool,
            is_extra_bucket: bool,
        ) -> None:
            nonlocal n_spans_evaluated
            n_spans_evaluated += 1
            bs = max(0, offset + s_blk - warm_blk)
            be = offset + e_blk
            _ensure_z2(bs, be)
            raw_sub, pos_sub, neg_sub = s2._run_innovations_cusum(z2_cache[bs : be + 1])
            t_start = max(0, bs - offset)
            sub_from = t_start - (bs - offset)
            raw_t = raw_sub[sub_from:]
            pos_t = pos_sub[sub_from:]
            neg_t = neg_sub[sub_from:]
            ratio_slice = np.where(
                s2_thr_valid[t_start : e_blk + 1],
                raw_t / (s2_thr_test[t_start : e_blk + 1] + 1e-12),
                0.0,
            )

            newly_from_prim = ~causal_prim_eval[t_start : e_blk + 1]
            newly_first_time = ~rt_hist_eval[t_start : e_blk + 1]
            audit_only_eval[t_start : e_blk + 1] |= newly_from_prim
            if is_extra_bucket:
                extra_audit_eval[t_start : e_blk + 1] |= newly_first_time
            if t_start < e_blk:
                retro_reanalyzed[t_start:e_blk] |= (~rt_hist_eval[t_start:e_blk]) | (
                    ratio_slice[:-1] > r2[t_start:e_blk]
                )

            r2[t_start : e_blk + 1] = np.maximum(r2[t_start : e_blk + 1], ratio_slice)
            rt_hist_r2[t_start : e_blk + 1] = np.maximum(
                rt_hist_r2[t_start : e_blk + 1], ratio_slice
            )
            rt_hist_eval[t_start : e_blk + 1] = True

            if is_full_realtime_block:
                blk_peak = float(np.max(ratio_slice))
                rt_r2[e_blk] = max(rt_r2[e_blk], blk_peak)
                if blk_peak >= 1.0 and not bool(causal_prim_eval[e_blk]):
                    rt_audit_flagged[e_blk] = True

            silent = res1.raw_max[t_start : e_blk + 1] <= 1e-12
            if np.any(silent):
                m_w = len(raw_t)
                pj = np.argmax(pos_t, axis=1)
                nj = np.argmax(neg_t, axis=1)
                pv = pos_t[np.arange(m_w), pj]
                nv = neg_t[np.arange(m_w), nj]
                up = pv >= nv
                s2_j = np.where(up, pj, nj).astype(np.int32)
                s2_s = np.where(raw_t <= 0.0, 0, np.where(up, 1, -1)).astype(np.int32)
                idx_slice = np.arange(t_start, e_blk + 1)[silent]
                dom_j[idx_slice] = s2_j[silent]
                dom_s[idx_slice] = s2_s[silent]

        coarse_od2_frac = 0.0

        # Mode D (`D_budgeted_audit`, V5.1 causal sequential):
        # Step across causal blocks using `_CausalExtraAuditTokenBucket` (zero `len(X)`, zero global sort)
        if w_mode == 'D_budgeted_audit':
            L_d = min(max(12, self.audit_window_frames), self.scout_block_frames)
            warm_d = min(self.warmup_frames, 12, L_d)
            t_bud = self.target_total_budget if target_total_budget is None else target_total_budget
            ex_bud = (
                self.extra_silent_audit_budget
                if extra_silent_audit_budget is None
                else extra_silent_audit_budget
            )
            use_target = t_bud is not None
            d_rate = max(0.0, float(t_bud)) if use_target else max(0.0, float(ex_bud))
            d_allocator = _CausalExtraAuditTokenBucket(
                rate=d_rate,
                block_len=L_d,
                ref_sketch=self._ref_d_suspicion_sketch,
            )
            prev_prim_count = 0

            for s_w in range(0, n, L_d):
                e_w = min(n - 1, s_w + L_d - 1)
                w_len = e_w - s_w + 1
                if w_len < 4 and s_w > 0:
                    break
                is_full_d = w_len == L_d
                _advance_primary_to(e_w)

                cur_prim_count = int(causal_prim_eval[: e_w + 1].sum())
                prim_new = cur_prim_count - prev_prim_count
                prev_prim_count = cur_prim_count

                ws_t = max(0, s_w - warm_d)
                extra_cost = int((~rt_hist_eval[ws_t : e_w + 1]).sum())
                blocked_frac = float((causal_prim_eval[s_w : e_w + 1] | excl[s_w : e_w + 1]).mean())
                is_elig = (extra_cost > 0) and (blocked_frac <= 0.25)

                zw = Z_ewma_test[s_w : e_w + 1]
                mean_disp = float(np.linalg.norm(zw.mean(axis=0)) / np.sqrt(float(d_feat)))
                max_coord = float(np.max(np.abs(zw.mean(axis=0))))
                susp_w = mean_disp + 0.5 * max_coord

                fire_d = d_allocator.step(
                    m_len=w_len,
                    priority_val=susp_w,
                    extra_cost=extra_cost,
                    is_eligible=is_elig,
                    deduct_frames=(prim_new if use_target else 0),
                )
                if fire_d:
                    _apply_audit_span(
                        s_w,
                        e_w,
                        warm_d,
                        is_full_realtime_block=is_full_d,
                        is_extra_bucket=True,
                    )

        # Mode E (`E_adaptive_allocator`, V5.1 causal sequential):
        # Coarse Block-Mean Exact Whitened Scout + Coupled Base & Extra Causal Token Buckets
        elif w_mode == 'E_adaptive_allocator':
            w_blocks_test, k_blocks_test, block_spans_test = self._compute_raw_whitened_blocks(
                Xt, rt
            )
            n_blks = len(block_spans_test)
            coarse_od2_frac = float(n_blks) / float(n)
            if n_blks > 0:
                sc_mat = np.stack(
                    [
                        self.scout_block_scale_per_regime.get(int(kv), self.global_scout_block_scale)
                        for kv in k_blocks_test
                    ],
                    axis=0,
                )
                w_norm = w_blocks_test / sc_mat
                g_max, pos_blocks, neg_blocks = self._run_subslack_block_cusum(w_norm)
                thr_sub = np.array(
                    [
                        self.subslack_thresholds_per_regime.get(
                            int(kv), self.global_subslack_threshold
                        )
                        for kv in k_blocks_test
                    ],
                    dtype=np.float64,
                )
                pi_blocks = np.where(
                    np.isfinite(thr_sub) & (thr_sub > 0), g_max / (thr_sub + 1e-12), 0.0
                )

                alpha_blk = min(0.25, self.ewma_alpha * float(self.scout_block_frames))
                w_ew = _ewma_center_innovations(
                    w_norm,
                    regimes=k_blocks_test,
                    n_regimes=self.stage1_aligned.moments.n_regimes,
                    alpha=alpha_blk,
                    clip_sigma=self.ewma_clip_sigma,
                )
                ev_raw = np.max(np.abs(w_ew), axis=1) + 0.5 * (
                    np.linalg.norm(w_ew, axis=1) / np.sqrt(float(d_feat))
                )
                tau_ev = np.array(
                    [
                        self.scout_evidence_thresholds_per_regime.get(
                            int(kv), self.global_scout_evidence_threshold
                        )
                        for kv in k_blocks_test
                    ],
                    dtype=np.float64,
                )
                rho_blocks = ev_raw / np.maximum(tau_ev, 1e-6)

                ew_sub_max, _, _ = self._run_subslack_block_cusum(w_ew)
                pi_ew_blocks = np.where(
                    np.isfinite(thr_sub) & (thr_sub > 0), ew_sub_max / (thr_sub + 1e-12), 0.0
                )
                whiten_gain = np.zeros(n_blks, dtype=np.float64)
                for m_idx, (s_m, e_m) in enumerate(block_spans_test):
                    z1_frz_vec = (
                        np.abs(Z_test[s_m : e_m + 1].mean(axis=0))
                        * np.sqrt(float(e_m - s_m + 1))
                        / sc_mat[m_idx]
                    )
                    coord_excess = np.abs(w_norm[m_idx]) - 1.10 * z1_frz_vec
                    whiten_gain[m_idx] = max(0.0, float(np.max(coord_excess)) / 1.6)

                priority_blocks = np.maximum(rho_blocks, 1.35 * pi_ew_blocks) + whiten_gain

                L = self.scout_block_frames
                warm_e = min(self.warmup_frames, L)
                t_bud = self.target_total_budget if target_total_budget is None else target_total_budget
                deduct_primary = t_bud is not None
                scout_rate = (
                    max(0.0, float(t_bud) - 1.0 / float(L))
                    if t_bud is not None
                    else max(0.09, self.allocator_base_stage2_budget * 0.85)
                )
                b_max = max(6.0 * L, 20.0 * scout_rate * L)
                bucket = 0.5 * b_max

                ex_b = 0.0 if extra_silent_audit_budget is None else max(0.0, float(extra_silent_audit_budget))
                extra_allocator = _CausalExtraAuditTokenBucket(
                    rate=ex_b,
                    block_len=L,
                    ref_sketch=self._ref_e_priority_sketch,
                )
                base_scout_eval = np.zeros(n, dtype=bool)
                subslack_confirmed_blk = np.zeros(n_blks, dtype=bool)
                prev_prim_count = 0

                def _try_confirm_subslack_block(
                    blk_i: int, decision_clock: int, allow_realtime: bool
                ) -> None:
                    if subslack_confirmed_blk[blk_i]:
                        return
                    pi_val = float(pi_blocks[blk_i])
                    if pi_val < 1.0:
                        return
                    sb, eb = block_spans_test[blk_i]
                    ev_sl = rt_hist_eval[sb : eb + 1]
                    if not bool(np.any(ev_sl)):
                        return
                    r2_peak = float(np.max(rt_hist_r2[sb : eb + 1]))
                    two_blk_sustained = (
                        blk_i > 0 and float(pi_blocks[blk_i - 1]) >= 1.0 and pi_val >= 1.15
                    )
                    if r2_peak >= 0.42 or (two_blk_sustained and r2_peak >= 0.22) or pi_val >= 1.45:
                        subslack_confirmed_blk[blk_i] = True
                        verified_idx = np.arange(sb, eb + 1)[ev_sl]
                        past_v = verified_idx[verified_idx < decision_clock]
                        if past_v.size > 0:
                            retro_reanalyzed[past_v] |= pi_val > r2[past_v]
                        r2[verified_idx] = np.maximum(r2[verified_idx], pi_val)
                        rt_hist_r2[verified_idx] = np.maximum(rt_hist_r2[verified_idx], pi_val)
                        subslack_flagged[verified_idx] = True
                        if allow_realtime:
                            rt_r2[decision_clock] = max(rt_r2[decision_clock], pi_val)
                            if not bool(causal_prim_eval[decision_clock]):
                                rt_audit_flagged[decision_clock] = True
                        p_b = pos_blocks[blk_i]
                        n_b = neg_blocks[blk_i]
                        j_pos = int(np.argmax(p_b))
                        j_neg = int(np.argmax(n_b))
                        if float(p_b[j_pos]) >= float(n_b[j_neg]):
                            bj, bsgn = j_pos, 1
                        else:
                            bj, bsgn = j_neg, -1
                        sil_v = verified_idx[res1.raw_max[verified_idx] <= 1e-12]
                        if sil_v.size > 0:
                            dom_j[sil_v] = bj
                            dom_s[sil_v] = bsgn

                for m_idx, (s_m, e_m) in enumerate(block_spans_test):
                    m_len = e_m - s_m + 1
                    is_full_e = m_len == L
                    _advance_primary_to(e_m)

                    cur_prim_count = int(causal_prim_eval[: e_m + 1].sum())
                    prim_new = cur_prim_count - prev_prim_count
                    prev_prim_count = cur_prim_count

                    if t_bud is not None:
                        net_acc = max(0.0, float(t_bud) * float(m_len) - 1.0)
                        bucket = min(b_max, bucket + net_acc)
                    else:
                        bucket = min(b_max, bucket + scout_rate * float(m_len))
                    if deduct_primary and prim_new > 0:
                        bucket = max(0.0, bucket - float(prim_new))

                    ws_t = max(0, s_m - warm_e)
                    base_planned = causal_prim_eval[: e_m + 1] | base_scout_eval[: e_m + 1]
                    base_cost = int((~base_planned[ws_t : e_m + 1]).sum())
                    sc_val = float(priority_blocks[m_idx])
                    base_hit = False

                    if base_cost > 0 and not (
                        float(excl[s_m : e_m + 1].mean()) > 0.5 and float(whiten_gain[m_idx]) < 0.25
                    ):
                        fill = bucket / max(b_max, 1.0)
                        dyn_thr = 1.25 - 0.45 * fill
                        if sc_val >= dyn_thr and bucket >= 0.65 * float(base_cost):
                            base_hit = True
                            base_scout_eval[ws_t : e_m + 1] = True
                            bucket = max(0.0, bucket - float(base_cost))
                            _apply_audit_span(
                                s_m,
                                e_m,
                                warm_e,
                                is_full_realtime_block=is_full_e,
                                is_extra_bucket=False,
                            )

                    # Coupled extra silent-audit causal token bucket (independent of `base_scout_eval`)
                    extra_cost = int((~rt_hist_eval[ws_t : e_m + 1]).sum())
                    is_extra_elig = (
                        (not base_hit)
                        and (extra_cost > 0)
                        and (float(excl[s_m : e_m + 1].mean()) <= 0.25)
                    )
                    fire_extra = extra_allocator.step(
                        m_len=m_len,
                        priority_val=sc_val,
                        extra_cost=extra_cost,
                        is_eligible=is_extra_elig,
                    )
                    if fire_extra:
                        _apply_audit_span(
                            s_m,
                            e_m,
                            warm_e,
                            is_full_realtime_block=is_full_e,
                            is_extra_bucket=True,
                        )

                    # Confirm sub-slack on previous block if warmup at `e_m` just evaluated it,
                    # emitting any real-time notification strictly at `decision_clock = e_m`!
                    if m_idx > 0:
                        _try_confirm_subslack_block(
                            m_idx - 1, decision_clock=e_m, allow_realtime=is_full_e
                        )
                    _try_confirm_subslack_block(
                        m_idx, decision_clock=e_m, allow_realtime=is_full_e
                    )

        # Finish any remaining primary spans up to end of stream `n - 1`
        _advance_primary_to(n - 1)

        eval_mask = z2_done[offset : offset + n].copy()
        s2_flagged = r2 >= 1.0
        audit_flagged = s2_flagged & audit_only_eval
        combined_ratio = np.maximum(r1, r2)

        rt_s2_flagged = rt_r2 >= 1.0
        rt_combined_ratio = np.maximum(r1, rt_r2)
        rt_combined_flagged = rt_combined_ratio >= 1.0

        active_frac = float(eval_mask.mean()) if n > 0 else 0.0
        equiv_od2 = active_frac + coarse_od2_frac

        return TwoStageOrthoCUSUMResult(
            mode='two_stage_align_then_whiten',
            wakeup_mode=w_mode,
            ratio=combined_ratio,
            flagged=combined_ratio >= 1.0,
            stage1_ratio=r1,
            stage2_ratio=r2,
            stage2_flagged=s2_flagged,
            stage2_evaluated_mask=eval_mask,
            stage2_active_fraction=active_frac,
            n_candidate_spans=n_spans_evaluated,
            frozen_cumulative_ledger=frozen_cum_ledger,
            audit_only_evaluated_mask=audit_only_eval,
            audit_only_flagged=audit_flagged,
            dominant_sensor=dom_j,
            dominant_sign=dom_s,
            regimes=rt,
            coarse_scout_od2_fraction=float(coarse_od2_frac),
            equivalent_od2_compute_fraction=float(equiv_od2),
            subslack_block_flagged=subslack_flagged,
            realtime_ratio=rt_combined_ratio,
            realtime_flagged=rt_combined_flagged,
            realtime_stage2_ratio=rt_r2,
            realtime_stage2_flagged=rt_s2_flagged,
            realtime_audit_flagged=rt_audit_flagged,
            retrospective_reanalyzed_mask=retro_reanalyzed,
            extra_audit_evaluated_mask=extra_audit_eval,
        )


def measure_episode_notification_latency(
    res: TwoStageOrthoCUSUMResult,
    episodes: Sequence[Tuple[int, int]],
    *,
    block_flush_slack: int = 15,
    use_stage2_only: bool = False,
) -> Dict[str, object]:
    """Compare true zero-horizon real-time notification latency vs retrospective re-analysis onset.

    When `use_stage2_only=True`, evaluates `realtime_stage2_flagged` vs `stage2_flagged` directly
    so Stage-2 / scout-block causal notification latency is isolated even when an unrelated
    channel has a background Stage-1 offset.

    Explicitly separates:
      1. `realtime_in_episode`: first real-time flag `t_rt in [a, b]`, with causal
         notification delay `t_rt - a >= 0`.
      2. `realtime_with_block_flush`: first real-time flag `t_rt in [a, min(n-1, b + slack)]`
         (accounting for causal block completion at `e_m <= b + L - 1` when an episode ends mid-block),
         with causal notification delay `t_rt - a >= 0`.
      3. `retrospective_localized`: first retrospective flag `t_retro in [a, b]` after causal warmup
         or block lookback re-analysis, plus `lookback_localization_gap = t_rt - t_retro >= 0`.
    """
    if use_stage2_only:
        rt_flag = (
            res.realtime_stage2_flagged
            if res.realtime_stage2_flagged is not None
            else res.stage2_flagged
        )
        retro_flag = res.stage2_flagged
    else:
        rt_flag = res.realtime_flagged if res.realtime_flagged is not None else res.flagged
        retro_flag = res.flagged
    n = len(retro_flag)
    slack = max(0, int(block_flush_slack))

    rt_in_delays: List[int] = []
    rt_flush_delays: List[int] = []
    retro_offsets: List[int] = []
    lookback_gaps: List[int] = []
    per_episode: List[Dict[str, object]] = []

    for ep_idx, (a, b) in enumerate(episodes):
        a_c = max(0, int(a))
        b_c = min(n - 1, int(b))
        b_flush = min(n - 1, b_c + slack)
        if n == 0 or a_c > b_c:
            continue

        rt_in_hits = np.flatnonzero(rt_flag[a_c : b_c + 1])
        rt_fl_hits = np.flatnonzero(rt_flag[a_c : b_flush + 1])
        retro_hits = np.flatnonzero(retro_flag[a_c : b_c + 1])

        t_rt_in = int(a_c + rt_in_hits[0]) if rt_in_hits.size > 0 else None
        t_rt_fl = int(a_c + rt_fl_hits[0]) if rt_fl_hits.size > 0 else None
        t_retro = int(a_c + retro_hits[0]) if retro_hits.size > 0 else None

        d_rt_in = (t_rt_in - a_c) if t_rt_in is not None else None
        d_rt_fl = (t_rt_fl - a_c) if t_rt_fl is not None else None
        d_retro = (t_retro - a_c) if t_retro is not None else None
        gap = (t_rt_fl - t_retro) if (t_rt_fl is not None and t_retro is not None) else None

        if d_rt_in is not None:
            rt_in_delays.append(d_rt_in)
        if d_rt_fl is not None:
            rt_flush_delays.append(d_rt_fl)
        if d_retro is not None:
            retro_offsets.append(d_retro)
        if gap is not None:
            lookback_gaps.append(gap)

        per_episode.append(
            {
                'episode_id': ep_idx,
                'start_frame': a_c,
                'end_frame': b_c,
                'realtime_notify_frame_in_episode': t_rt_in,
                'realtime_notify_frame_with_flush': t_rt_fl,
                'retrospective_onset_frame': t_retro,
                'realtime_delay_in_episode': d_rt_in,
                'realtime_delay_with_flush': d_rt_fl,
                'retrospective_onset_offset': d_retro,
                'lookback_localization_gap_frames': gap,
            }
        )

    def _stats(vals: List[int]) -> Dict[str, float]:
        if not vals:
            return {'count': 0, 'mean': 0.0, 'median': 0.0, 'p95': 0.0, 'max': 0}
        arr = np.asarray(vals, dtype=np.float64)
        return {
            'count': int(len(vals)),
            'mean': round(float(np.mean(arr)), 3),
            'median': round(float(np.median(arr)), 3),
            'p95': round(float(np.percentile(arr, 95.0)), 3),
            'max': int(np.max(arr)),
        }

    return {
        'channel': 'stage2_only' if use_stage2_only else 'combined',
        'n_episodes': len(episodes),
        'realtime_in_episode_capture': len(rt_in_delays),
        'realtime_with_block_flush_capture': len(rt_flush_delays),
        'retrospective_localized_capture': len(retro_offsets),
        'realtime_delay_in_episode_frames': _stats(rt_in_delays),
        'realtime_delay_with_flush_frames': _stats(rt_flush_delays),
        'retrospective_onset_offset_frames': _stats(retro_offsets),
        'lookback_localization_gap_frames': _stats(lookback_gaps),
        'per_episode': per_episode,
    }


def compute_budget_capture_curve(
    ts_model: TwoStageOrthoCUSUM,
    X: np.ndarray,
    episodes: Sequence[Tuple[int, int]],
    *,
    budgets: Sequence[float] = (0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 1.00),
    allocator_mode: str = 'D_budgeted_audit',
    regimes: Optional[np.ndarray] = None,
    lookback_prefix: Optional[np.ndarray] = None,
    unknown_mask: Optional[np.ndarray] = None,
    nonfire_exclude_mask: Optional[np.ndarray] = None,
) -> List[Dict[str, float]]:
    """Sweep causal sequential extra silent-region budget in `D_budgeted_audit` or `E_adaptive_allocator`."""
    if allocator_mode not in ('D_budgeted_audit', 'E_adaptive_allocator'):
        raise ValueError(f'unsupported allocator_mode {allocator_mode!r}')
    curve: List[Dict[str, float]] = []
    flush_slack = max(0, int(ts_model.scout_block_frames) - 1)
    for b in budgets:
        if allocator_mode == 'D_budgeted_audit' and b <= 0.0:
            res = ts_model.score_series(
                X,
                regimes=regimes,
                lookback_prefix=lookback_prefix,
                unknown_mask=unknown_mask,
                wakeup_mode='C_ewma_plus_frozen_accum',
            )
        else:
            res = ts_model.score_series(
                X,
                regimes=regimes,
                lookback_prefix=lookback_prefix,
                unknown_mask=unknown_mask,
                nonfire_exclude_mask=nonfire_exclude_mask,
                wakeup_mode=allocator_mode,
                extra_silent_audit_budget=max(0.0, float(b)),
            )
        s1_cap = sum(1 for a, e in episodes if bool(np.any(res.stage1_ratio[a : e + 1] >= 1.0)))
        s2_cap = sum(1 for a, e in episodes if bool(np.any(res.stage2_flagged[a : e + 1])))
        tot_cap = sum(1 for a, e in episodes if bool(np.any(res.flagged[a : e + 1])))
        aud_cap = sum(1 for a, e in episodes if bool(np.any(res.audit_only_flagged[a : e + 1])))
        sub_cap = (
            sum(1 for a, e in episodes if bool(np.any(res.subslack_block_flagged[a : e + 1])))
            if res.subslack_block_flagged is not None
            else 0
        )
        lat_comb = measure_episode_notification_latency(
            res, episodes, block_flush_slack=flush_slack, use_stage2_only=False
        )
        lat_s2 = measure_episode_notification_latency(
            res, episodes, block_flush_slack=flush_slack, use_stage2_only=True
        )
        extra_frac = (
            float(res.extra_audit_evaluated_mask.mean())
            if (res.extra_audit_evaluated_mask is not None and len(X))
            else 0.0
        )
        curve.append(
            {
                'allocator_mode': allocator_mode,
                'extra_silent_budget_requested': float(b),
                'realized_stage2_active_fraction': round(res.stage2_active_fraction, 4),
                'realized_coarse_scout_od2_fraction': round(res.coarse_scout_od2_fraction, 4),
                'realized_equivalent_od2_compute_fraction': round(
                    res.equivalent_od2_compute_fraction, 4
                ),
                'realized_silent_audit_fraction': round(
                    float(res.audit_only_evaluated_mask.mean()) if len(X) else 0.0, 4
                ),
                'realized_extra_audit_fraction': round(extra_frac, 4),
                'stage1_only_capture': int(s1_cap),
                'stage2_precision_capture': int(s2_cap),
                'audit_only_additional_capture': int(aud_cap),
                'subslack_confirmed_capture': int(sub_cap),
                'total_two_stage_capture': int(tot_cap),
                'realtime_in_episode_capture': int(lat_comb['realtime_in_episode_capture']),
                'realtime_with_block_flush_capture': int(
                    lat_comb['realtime_with_block_flush_capture']
                ),
                'realtime_mean_delay_frames': float(
                    lat_comb['realtime_delay_with_flush_frames']['mean']
                ),
                'stage2_realtime_in_episode_capture': int(lat_s2['realtime_in_episode_capture']),
                'stage2_realtime_with_block_flush_capture': int(
                    lat_s2['realtime_with_block_flush_capture']
                ),
                'stage2_realtime_mean_delay_frames': float(
                    lat_s2['realtime_delay_with_flush_frames']['mean']
                ),
                'stage2_lookback_localization_gap_mean_frames': float(
                    lat_s2['lookback_localization_gap_frames']['mean']
                ),
            }
        )
    return curve
