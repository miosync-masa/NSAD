"""Orthogonal-Complement CUSUM (Cycle 5 / v5 — Coarse-to-Fine Whitened Scout & Token-Bucket Allocator).

Mathematical foundation:
Gate 1's three temporal trend/jump observers (`StreamingJumpScorer`,
`StreamingGradualScorer`, `StreamingStructuralDriftScorer`) project onto the 1D
channel mean `_to_1d(events) = events.mean(axis=1)` in Gate 1's standardized
coordinate space. Their exact additive nullspace is:

    1^perp = { v in R^d : sum_{j=1}^d v_j = 0 }

Cycle 4–5 (`v4` & `v5`) Adaptive Two-Stage Architecture (`TwoStageOrthoCUSUM`):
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
      - `'D_budgeted_audit'`: `'C_ewma_plus_frozen_accum'` + marginal-innovation patrol
        over silent regions.
      - `'E_adaptive_allocator'` (Cycle 5 / v5): Coarse Block-Mean Exact Whitened Scout
        (`1/L` O(d^2) amortized cost, `L = 16`) + Frozen Sub-Slack Multi-Block Integrator
        (shattering the single-frame `slack_k = 0.5` deadzone) + Causal Token-Bucket
        Dynamic Compute Allocator with honest `equivalent_od2_compute_fraction` accounting.
"""

from __future__ import annotations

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
    """Output of TwoStageOrthoCUSUM (`v4` & `v5` with honest O(d^2) compute telemetry)."""

    mode: str
    wakeup_mode: str
    ratio: np.ndarray                     # (n,) max(stage1_ratio, stage2_ratio on woken spans)
    flagged: np.ndarray                   # (n,) bool (`ratio >= 1.0`)
    stage1_ratio: np.ndarray              # (n,) always-on O(d) frozen sensor_aligned ratio
    stage2_ratio: np.ndarray              # (n,) local O(d^2) frozen project_then_whiten ratio
    stage2_flagged: np.ndarray            # (n,) bool (`stage2_ratio >= 1.0`)
    stage2_evaluated_mask: np.ndarray     # (n,) bool frames where O(d^2) Stage 2 ran
    stage2_active_fraction: float         # fraction of frames evaluated by O(d^2) Stage 2
    n_candidate_spans: int                # number of merged spans evaluated by Stage 2
    frozen_cumulative_ledger: np.ndarray  # (n,) monotone unfrozen cumulative excess ledger
    audit_only_evaluated_mask: np.ndarray # (n,) bool frames evaluated specifically by audit/scout
    audit_only_flagged: np.ndarray        # (n,) bool frames flagged specifically by audit/scout
    dominant_sensor: np.ndarray           # (n,) physical sensor index
    dominant_sign: np.ndarray             # (n,) +1 / -1 / 0
    regimes: np.ndarray                   # (n,) stabilized regime per frame
    coarse_scout_od2_fraction: float = 0.0
    equivalent_od2_compute_fraction: float = 0.0
    subslack_block_flagged: Optional[np.ndarray] = None


@dataclass
class TwoStageOrthoCUSUM:
    """Adaptive Two-Stage `1^perp` CUSUM (`v4` Modes A–D + `v5` Mode E Adaptive Allocator)."""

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

    # Cycle 5 (`v5`) Arm E coarse block-mean exact whitened scout + token-bucket allocator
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

            w_b, k_b, _ = self._compute_raw_whitened_blocks(blk, regs)
            if len(w_b) > 0:
                raw_w_blocks.append(w_b)
                raw_k_blocks.append(k_b)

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

        # Calibrate Cycle 5 (`v5`) Coarse Block-Mean Whitened Scout & Frozen Sub-Slack Thresholds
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
        else:
            self.global_scout_block_scale = np.ones(d, dtype=np.float64)
            self.scout_block_scale_per_regime = {
                k: np.ones(d, dtype=np.float64) for k in range(moments.n_regimes)
            }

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

    def _select_silent_audit_spans(
        self,
        Z_ewma_test: np.ndarray,
        r1: np.ndarray,
        already_eval: np.ndarray,
        nonfire_exclude_mask: Optional[np.ndarray],
        budget_frames: int,
    ) -> List[Tuple[int, int]]:
        """Select non-overlapping un-evaluated windows up to `budget_frames` via nested queue."""
        n = len(r1)
        win = max(12, self.audit_window_frames)
        if budget_frames < 8 or n < win:
            return []

        blocked = already_eval.copy()
        if nonfire_exclude_mask is not None:
            blocked = blocked | np.asarray(nonfire_exclude_mask, dtype=bool)

        candidates: List[Tuple[float, int, int]] = []
        for s in range(0, n - win + 1, win):
            e = s + win - 1
            if float(blocked[s : e + 1].mean()) > 0.25:
                continue
            z_win = Z_ewma_test[s : e + 1]
            mean_disp = float(np.linalg.norm(z_win.mean(axis=0)) / np.sqrt(Z_ewma_test.shape[1]))
            max_coord = float(np.max(np.abs(z_win.mean(axis=0))))
            susp = mean_disp + 0.5 * max_coord
            candidates.append((susp, s, e))

        if not candidates:
            return []

        # Build a strictly budget-invariant interleaved queue (3 suspicion : 1 dyadic van der Corput)
        # so Selected(B1) <= Selected(B2) for all B1 <= B2 (monotone Compute-vs-Recall curve).
        by_susp = sorted(candidates, key=lambda x: (-x[0], x[1]))

        def _vdc(idx: int) -> float:
            val, denom, m = 0.0, 2.0, idx + 1
            while m > 0:
                val += (m & 1) / denom
                m >>= 1
                denom *= 2.0
            return val

        by_dyadic = [
            candidates[i] for i in sorted(range(len(candidates)), key=_vdc)
        ]

        ordered_queue: List[Tuple[float, int, int]] = []
        queued_starts = set()
        i_s, i_d = 0, 0
        while i_s < len(by_susp) or i_d < len(by_dyadic):
            for _ in range(3):
                while i_s < len(by_susp) and by_susp[i_s][1] in queued_starts:
                    i_s += 1
                if i_s < len(by_susp):
                    ordered_queue.append(by_susp[i_s])
                    queued_starts.add(by_susp[i_s][1])
                    i_s += 1
            while i_d < len(by_dyadic) and by_dyadic[i_d][1] in queued_starts:
                i_d += 1
            if i_d < len(by_dyadic):
                ordered_queue.append(by_dyadic[i_d])
                queued_starts.add(by_dyadic[i_d][1])
                i_d += 1

        selected: List[Tuple[int, int]] = []
        rem = budget_frames
        for _, s, e in ordered_queue:
            cost = int((~already_eval[s : e + 1]).sum())
            if cost <= 0:
                continue
            if cost <= rem or (not selected and budget_frames >= win // 2):
                selected.append((s, e))
                rem -= cost
            if rem < win // 3:
                break

        return sorted(selected)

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
        """Run O(d) Stage 1 everywhere and local Stage 2 on woken (+ optional audited) spans."""
        if self.stage1_aligned is None or self.stage2_whitened is None:
            raise RuntimeError('call fit() before score_series()')

        w_mode = self.wakeup_mode if wakeup_mode is None else wakeup_mode
        if w_mode not in WAKEUP_MODES:
            raise ValueError(f'unknown wakeup_mode {w_mode!r}')

        Xt = np.asarray(X, dtype=np.float64)
        n = len(Xt)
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

        coarse_od2_frac = 0.0
        w_blocks_test: Optional[np.ndarray] = None
        k_blocks_test: Optional[np.ndarray] = None
        block_spans_test: List[Tuple[int, int]] = []
        pi_blocks: Optional[np.ndarray] = None
        pos_blocks: Optional[np.ndarray] = None
        neg_blocks: Optional[np.ndarray] = None
        priority_blocks: Optional[np.ndarray] = None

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
                # (all sustained & correlated drifts are scouted directly in whitened block space!)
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

        spans = self._merge_woken_spans(wake, warmup=0, cooldown=self.cooldown_frames)
        buf_spans: List[Tuple[int, int, bool]] = []
        for a, b in spans:
            bs = max(0, offset + a - self.warmup_frames)
            be = offset + b
            if buf_spans and bs <= buf_spans[-1][1] + 1:
                prev_bs, prev_be, _ = buf_spans[-1]
                buf_spans[-1] = (prev_bs, max(prev_be, be), False)
            else:
                buf_spans.append((bs, be, False))

        primary_eval_mask = np.zeros(n, dtype=bool)
        for bs, be, _ in buf_spans:
            ts0 = max(0, bs - offset)
            te0 = be - offset
            primary_eval_mask[ts0 : te0 + 1] = True

        # Mode D (`D_budgeted_audit`): allocate silent-region Stage-2 patrol windows (marginal O(d))
        if w_mode == 'D_budgeted_audit' and n > 0:
            t_bud = self.target_total_budget if target_total_budget is None else target_total_budget
            ex_bud = (
                self.extra_silent_audit_budget
                if extra_silent_audit_budget is None
                else extra_silent_audit_budget
            )
            if t_bud is not None:
                rem_frames = max(0, int(round(t_bud * n)) - int(primary_eval_mask.sum()))
            else:
                rem_frames = max(0, int(round(ex_bud * n)))
            audit_spans = self._select_silent_audit_spans(
                Z_ewma_test, r1, primary_eval_mask, nonfire_exclude_mask, rem_frames
            )
            for s, e in audit_spans:
                bs = max(0, offset + s - min(self.warmup_frames, 12))
                be = offset + e
                buf_spans.append((bs, be, True))

        # Mode E (`E_adaptive_allocator`, Cycle 5 / v5):
        # Coarse Block-Mean Exact Whitened Scout (1/L O(d^2) cost) + Causal Token-Bucket Allocator
        elif w_mode == 'E_adaptive_allocator' and n > 0:
            w_blocks_test, k_blocks_test, block_spans_test = self._compute_raw_whitened_blocks(
                Xt, rt
            )
            n_blks = len(block_spans_test)
            coarse_od2_frac = float(n_blks) / float(n)
            if n_blks > 0:
                d_feat = Xt.shape[1]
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

                # Coordinate-wise FROZEN whitening gain over marginal Stage-1 block mean:
                #   - Identically 0 on uncorrelated static plateaus (|w_norm_j| == |z1_blk_j|)
                #   - Immune to unrelated plateaus on other channels (coordinate-by-coordinate!)
                #   - Never decays under EWMA during sustained correlated `1^perp` weak drifts!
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
                    max(0.0, float(t_bud) - coarse_od2_frac)
                    if t_bud is not None
                    else max(0.09, self.allocator_base_stage2_budget * 0.85)
                )
                b_max = max(6.0 * L, 20.0 * scout_rate * L)
                bucket = 0.5 * b_max
                excl = (
                    np.zeros(n, dtype=bool)
                    if nonfire_exclude_mask is None
                    else np.asarray(nonfire_exclude_mask, dtype=bool)
                )

                planned_eval = primary_eval_mask.copy()
                token_selected: List[Tuple[int, int]] = []
                token_chosen_idx = set()
                for m_idx, (s_m, e_m) in enumerate(block_spans_test):
                    m_len = e_m - s_m + 1
                    bucket = min(b_max, bucket + scout_rate * float(m_len))
                    prim_used = int(primary_eval_mask[s_m : e_m + 1].sum())
                    if deduct_primary and prim_used > 0:
                        bucket = max(0.0, bucket - float(prim_used))
                    ws_t = max(0, s_m - warm_e)
                    actual_cost = int((~planned_eval[ws_t : e_m + 1]).sum())
                    if actual_cost <= 0:
                        continue
                    if float(excl[s_m : e_m + 1].mean()) > 0.5 and float(whiten_gain[m_idx]) < 0.25:
                        continue

                    fill = bucket / max(b_max, 1.0)
                    dyn_thr = 1.25 - 0.45 * fill
                    sc_val = float(priority_blocks[m_idx])

                    if sc_val >= dyn_thr and bucket >= 0.65 * float(actual_cost):
                        token_selected.append((s_m, e_m))
                        token_chosen_idx.add(m_idx)
                        planned_eval[ws_t : e_m + 1] = True
                        bucket = max(0.0, bucket - float(actual_cost))

                # Optional extra silent-region budget via strictly nested whitened-posterior queue
                ex_b = 0.0 if extra_silent_audit_budget is None else float(extra_silent_audit_budget)
                extra_frames = max(0, int(round(ex_b * n)))
                if extra_frames >= max(8, L // 2):
                    rem_cands: List[Tuple[float, int, int, int]] = []
                    for m_idx, (s_m, e_m) in enumerate(block_spans_test):
                        if m_idx in token_chosen_idx:
                            continue
                        ws_t = max(0, s_m - warm_e)
                        if int((~planned_eval[ws_t : e_m + 1]).sum()) <= 0:
                            continue
                        if float(excl[s_m : e_m + 1].mean()) > 0.25:
                            continue
                        rem_cands.append((float(priority_blocks[m_idx]), s_m, e_m, m_idx))

                    if rem_cands:
                        by_prio = sorted(rem_cands, key=lambda x: (-x[0], x[1]))

                        def _vdc_e(idx: int) -> float:
                            val, denom, m = 0.0, 2.0, idx + 1
                            while m > 0:
                                val += (m & 1) / denom
                                m >>= 1
                                denom *= 2.0
                            return val

                        by_dya = [
                            rem_cands[i] for i in sorted(range(len(rem_cands)), key=_vdc_e)
                        ]
                        q_ord: List[Tuple[float, int, int, int]] = []
                        q_seen = set()
                        i_p, i_v = 0, 0
                        while i_p < len(by_prio) or i_v < len(by_dya):
                            for _ in range(7):
                                while i_p < len(by_prio) and by_prio[i_p][3] in q_seen:
                                    i_p += 1
                                if i_p < len(by_prio):
                                    q_ord.append(by_prio[i_p])
                                    q_seen.add(by_prio[i_p][3])
                                    i_p += 1
                            while i_v < len(by_dya) and by_dya[i_v][3] in q_seen:
                                i_v += 1
                            if i_v < len(by_dya):
                                q_ord.append(by_dya[i_v])
                                q_seen.add(by_dya[i_v][3])
                                i_v += 1

                        rem_f = extra_frames
                        for _, s_m, e_m, m_idx in q_ord:
                            ws_t = max(0, s_m - warm_e)
                            cost = int((~planned_eval[ws_t : e_m + 1]).sum())
                            if cost <= 0:
                                continue
                            if cost <= rem_f or (not token_selected and extra_frames >= L // 2):
                                token_selected.append((s_m, e_m))
                                planned_eval[ws_t : e_m + 1] = True
                                rem_f -= cost
                            if rem_f < L // 3:
                                break

                for s_m, e_m in sorted(token_selected):
                    bs = max(0, offset + s_m - warm_e)
                    be = offset + e_m
                    buf_spans.append((bs, be, True))

        r2 = np.zeros(n, dtype=np.float64)
        eval_mask = np.zeros(n, dtype=bool)
        audit_only_eval = np.zeros(n, dtype=bool)
        subslack_flagged = np.zeros(n, dtype=bool)
        dom_j = res1.dominant_sensor.copy()
        dom_s = res1.dominant_sign.copy()

        s2 = self.stage2_whitened
        for bs, be, is_audit in buf_spans:
            raw_sub, pos_sub, neg_sub = s2._run_block_raw(
                X_buf[bs : be + 1], r_buf[bs : be + 1]
            )
            t_start = max(0, bs - offset)
            t_end = be - offset
            sub_from = t_start - (bs - offset)
            sub_to = sub_from + (t_end - t_start + 1)

            raw_t = raw_sub[sub_from:sub_to]
            pos_t = pos_sub[sub_from:sub_to]
            neg_t = neg_sub[sub_from:sub_to]
            rt_slice = rt[t_start : t_end + 1]

            thr_slice = np.array(
                [s2.thresholds_per_regime.get(int(k), s2.global_threshold) for k in rt_slice],
                dtype=np.float64,
            )
            valid = np.isfinite(thr_slice) & (thr_slice > 0)
            ratio_slice = np.where(valid, raw_t / (thr_slice + 1e-12), 0.0)

            r2[t_start : t_end + 1] = np.maximum(r2[t_start : t_end + 1], ratio_slice)
            if is_audit:
                newly_audited = ~primary_eval_mask[t_start : t_end + 1]
                audit_only_eval[t_start : t_end + 1] |= newly_audited
            eval_mask[t_start : t_end + 1] = True

            silent = res1.raw_max[t_start : t_end + 1] <= 1e-12
            if np.any(silent):
                m_len = len(raw_t)
                pj = np.argmax(pos_t, axis=1)
                nj = np.argmax(neg_t, axis=1)
                pv = pos_t[np.arange(m_len), pj]
                nv = neg_t[np.arange(m_len), nj]
                up = pv >= nv
                s2_j = np.where(up, pj, nj).astype(np.int32)
                s2_s = np.where(raw_t <= 0.0, 0, np.where(up, 1, -1)).astype(np.int32)
                idx_slice = np.arange(t_start, t_end + 1)[silent]
                dom_j[idx_slice] = s2_j[silent]
                dom_s[idx_slice] = s2_s[silent]

        # Multi-scale sub-slack confirmation on Stage-2-verified blocks (`E_adaptive_allocator`)
        if (
            w_mode == 'E_adaptive_allocator'
            and pi_blocks is not None
            and pos_blocks is not None
            and neg_blocks is not None
        ):
            for m_idx, (s_m, e_m) in enumerate(block_spans_test):
                pi_val = float(pi_blocks[m_idx])
                if pi_val < 1.0:
                    continue
                ev_sl = eval_mask[s_m : e_m + 1]
                if not bool(np.any(ev_sl)):
                    continue
                r2_peak = float(np.max(r2[s_m : e_m + 1]))
                two_blk_sustained = (
                    m_idx > 0 and float(pi_blocks[m_idx - 1]) >= 1.0 and pi_val >= 1.15
                )
                if r2_peak >= 0.42 or (two_blk_sustained and r2_peak >= 0.22) or pi_val >= 1.45:
                    verified_idx = np.arange(s_m, e_m + 1)[ev_sl]
                    r2[verified_idx] = np.maximum(r2[verified_idx], pi_val)
                    subslack_flagged[verified_idx] = True
                    p_b = pos_blocks[m_idx]
                    n_b = neg_blocks[m_idx]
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

        s2_flagged = r2 >= 1.0
        audit_flagged = s2_flagged & audit_only_eval
        combined_ratio = np.maximum(r1, r2)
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
            n_candidate_spans=len(buf_spans),
            frozen_cumulative_ledger=frozen_cum_ledger,
            audit_only_evaluated_mask=audit_only_eval,
            audit_only_flagged=audit_flagged,
            dominant_sensor=dom_j,
            dominant_sign=dom_s,
            regimes=rt,
            coarse_scout_od2_fraction=round(coarse_od2_frac, 6),
            equivalent_od2_compute_fraction=round(equiv_od2, 6),
            subslack_block_flagged=subslack_flagged,
        )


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
    """Sweep extra silent-region budget in `D_budgeted_audit` or `E_adaptive_allocator`."""
    if allocator_mode not in ('D_budgeted_audit', 'E_adaptive_allocator'):
        raise ValueError(f'unsupported allocator_mode {allocator_mode!r}')
    curve: List[Dict[str, float]] = []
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
                'stage1_only_capture': int(s1_cap),
                'stage2_precision_capture': int(s2_cap),
                'audit_only_additional_capture': int(aud_cap),
                'subslack_confirmed_capture': int(sub_cap),
                'total_two_stage_capture': int(tot_cap),
            }
        )
    return curve
