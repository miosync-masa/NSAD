"""NSAD V5.2.1 — Pre-Production Stateful Streaming Observation, Diagnosis, and Notification Engine.

Purpose:
  Brings the verified V5.1 mathematical architecture into a production/PoC-ready,
  bounded-memory, chunk-agnostic stateful streaming engine WITHOUT altering any
  frozen detection algorithm, threshold, mathematical observation operator, or
  real-time notification output (`lambda3_detector/streaming/*`, `lambda3_detector/regime/*`,
  `ortho_cusum.py`, `spatial_moment.py`, and `episode_triage.py` remain 100% untouched).

Core Invariants:
  1. **Chunk-Boundary Invariance (`1`-frame == fixed-chunk == random-chunk == V5.1 batch)**:
     Maintains all 8 stateful subsystems across chunk boundaries in O(1) bounded memory:
       - Frozen Gate 1 observation state (1000-frame double-mirror ring + exact incremental
         causal Gaussian trend/gradient rings + exact degree-3 polynomial kernel moments)
       - Per-regime causal two-tier spatial/temporal ring buffers (`CausalRegimeRingBuffer`)
       - Stage-1, Stage-2, wakeup, and multi-block sub-slack CUSUM accumulators
       - Coupled base & 3-tier emergency-reserve extra silent-audit token buckets
       - Anchored 64-point reference + 192-block causal ECDF priority history
       - Partial in-progress scout block accumulators (`0 .. L-1` frames)
       - Incremental open-episode accumulators, post-close settlement queue, and hold/ticket state
       - Bounded 128-frame Stage-2 retrospective lookback history with frame-exact
         internal maturation commit at `RETRO_MATURATION_LAG = 56` decoupled from input chunk size.
  2. **Strict Causality**:
     Zero dependence on future frames or total stream length. Real-time outputs emit
     at horizon 0; retrospective triage commits strictly at internal valid lag
     `RETRO_MATURATION_LAG = 56` independent of caller chunking.
  3. **Industrial Operational Semantics (Unobservable != Normal)**:
     Explicitly classifies and isolates missing values (`NaN`/`Inf`), communication loss gaps,
     duplicate inputs, out-of-order timestamps/IDs, and insufficient reference (`HOLD`).
     Unobservable or held frames NEVER set `normal_confirmed_mask = True` and NEVER poison
     internal CUSUM, EWMA, token-bucket, or ring-buffer states.
  4. **Deterministic Checkpoint Save/Restore & Model/Config/Feature Identity**:
     Serializes and restores complete engine state across OS process restarts (`subprocess`)
     with SHA256 corruption detection and explicit identity fingerprint verification over
     fitted models, empirical calibration state, observation settings, and feature count/order.
     Trust-boundary scope: checkpoints use `pickle` and assume a trusted storage domain;
     unkeyed SHA256 digests detect accidental corruption and operational mismatches, not
     cryptographic authenticity against an adversary with write access to checkpoint files.
"""

from __future__ import annotations

from collections import deque
import copy
from dataclasses import dataclass, field
import hashlib
import io
import json
import math
import pathlib
import pickle
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from lambda3_detector.regime import RegimeAwareDetector
from lambda3_detector.streaming import (
    StreamingGradualScorer,
    StreamingJumpScorer,
    StreamingKernelScorer,
    StreamingReconstructionScorer,
    StreamingStructuralDriftScorer,
    StreamingStructuralScorer,
)

from .direct_structural import CONSISTENT, DEVIATION, HOLD, UNCOMPUTABLE
from .episode_triage import (
    ACTION_AGGREGATE_SHIFT_PRIMARY,
    ACTION_AGGREGATE_UPDATE,
    ACTION_ESCALATE_MULTI,
    ACTION_HOLD_RESOLVED_ECHO,
    ACTION_HOLD_RESOLVED_SPIKE,
    ACTION_PROMOTE_COUPLING,
    ACTION_PROMOTE_SINGLE,
    ACTION_PROMOTE_TEMPORAL,
    COMMON_MODE_LOCATION_SHIFT,
    COUPLING_CHANGE,
    DIFFERENTIAL_DRIFT,
    ISOLATED_SPIKE,
    REGIME_DISAGREEMENT_CHIMERA,
    SENSOR_VARIANCE_OR_SHIFT,
    TEMPORAL_DYNAMICS_CHANGE,
    TRANSITION_ECHO,
    TRANSITION_PLUS_DEVIATION,
    UNCLASSIFIED_ALARM,
    EpisodeDiagnosisRecord,
    EpisodeLifecycleDecision,
)
from .ortho_cusum import TwoStageOrthoCUSUM, _CausalExtraAuditTokenBucket
from .spatial_moment import CausalRegimeRingBuffer, RegimeMoments, SpatialMomentDiagnosis

# ---------------------------------------------------------------------------
# Explicit Operational Status Codes (Plant Monitoring Governance)
# ---------------------------------------------------------------------------
OP_OBSERVED_NORMAL = 'OBSERVED_NORMAL'
OP_OBSERVED_ALARM = 'OBSERVED_ALARM'
OP_OBSERVED_UNKNOWN_REGIME = 'OBSERVED_UNKNOWN_REGIME'
OP_REFERENCE_INSUFFICIENT_HOLD = 'REFERENCE_INSUFFICIENT_HOLD'
OP_UNOBSERVABLE_MISSING = 'UNOBSERVABLE_MISSING_VALUE'
OP_COMM_LOSS_GAP = 'COMM_LOSS_GAP'
OP_REJECTED_DUPLICATE = 'REJECTED_DUPLICATE_INPUT'
OP_REJECTED_OUT_OF_ORDER = 'REJECTED_OUT_OF_ORDER'

OPERATIONAL_STATUSES = (
    OP_OBSERVED_NORMAL,
    OP_OBSERVED_ALARM,
    OP_OBSERVED_UNKNOWN_REGIME,
    OP_REFERENCE_INSUFFICIENT_HOLD,
    OP_UNOBSERVABLE_MISSING,
    OP_COMM_LOSS_GAP,
    OP_REJECTED_DUPLICATE,
    OP_REJECTED_OUT_OF_ORDER,
)

UNOBSERVABLE_OR_HOLD_STATUSES = frozenset(
    {
        OP_REFERENCE_INSUFFICIENT_HOLD,
        OP_UNOBSERVABLE_MISSING,
        OP_COMM_LOSS_GAP,
        OP_REJECTED_DUPLICATE,
        OP_REJECTED_OUT_OF_ORDER,
    }
)

CHECKPOINT_FORMAT_VERSION = 'nsad_stateful_streaming_v3'
IDENTITY_SCHEMA_VERSION = 'nsad_v5.2.1_identity_v1'


class CheckpointIdentityError(ValueError):
    """Raised when a checkpoint's model, calibration, config, or feature-order identity mismatches."""


def _hash_feed(h: 'hashlib._Hash', tag: str, val: object) -> None:
    """Feed `(tag, val)` into a SHA256 hasher using a prefix-free, process-deterministic encoding."""
    tb = tag.encode('utf-8')
    h.update(len(tb).to_bytes(4, 'little') + tb)
    if val is None:
        h.update(b'N')
    elif isinstance(val, bool):
        h.update(b'B' + (b'\x01' if val else b'\x00'))
    elif isinstance(val, (int, np.integer)):
        ib = str(int(val)).encode('ascii')
        h.update(b'I' + len(ib).to_bytes(4, 'little') + ib)
    elif isinstance(val, (float, np.floating)):
        fv = float(val)
        if math.isnan(fv):
            h.update(b'F\x00\x00\x00\x00\x00\x00\xf8\x7f')
        else:
            if fv == 0.0:
                fv = 0.0
            h.update(b'F' + np.array([fv], dtype='<f8').tobytes())
    elif isinstance(val, str):
        sb = val.encode('utf-8')
        h.update(b'S' + len(sb).to_bytes(4, 'little') + sb)
    elif isinstance(val, (bytes, bytearray)):
        bb = bytes(val)
        h.update(b'Y' + len(bb).to_bytes(8, 'little') + bb)
    elif isinstance(val, np.ndarray):
        h.update(b'A' + len(val.shape).to_bytes(4, 'little'))
        for dim in val.shape:
            h.update(int(dim).to_bytes(8, 'little'))
        if np.issubdtype(val.dtype, np.floating):
            a = np.asarray(val, dtype=np.float64).copy()
            a = np.where(a == 0.0, 0.0, a)
            nan_mask = np.isnan(a)
            if np.any(nan_mask):
                a[nan_mask] = 0.0
                h.update(b'f8n' + np.ascontiguousarray(a, dtype='<f8').tobytes())
                h.update(np.ascontiguousarray(nan_mask, dtype='|u1').tobytes())
            else:
                h.update(b'f8' + np.ascontiguousarray(a, dtype='<f8').tobytes())
        elif np.issubdtype(val.dtype, np.bool_):
            h.update(b'b1' + np.ascontiguousarray(val, dtype='|u1').tobytes())
        elif np.issubdtype(val.dtype, np.integer):
            h.update(b'i8' + np.ascontiguousarray(val, dtype='<i8').tobytes())
        else:
            _hash_feed(h, 'str_arr', [str(x) for x in val.ravel()])
    elif isinstance(val, (list, tuple)):
        h.update(b'L' + len(val).to_bytes(4, 'little'))
        for idx, item in enumerate(val):
            _hash_feed(h, f'[{idx}]', item)
    elif isinstance(val, dict):
        items_sorted = sorted(val.items(), key=lambda kv: (type(kv[0]).__name__, str(kv[0])))
        h.update(b'D' + len(items_sorted).to_bytes(4, 'little'))
        for k, v in items_sorted:
            _hash_feed(h, f'k:{type(k).__name__}:{k}', v)
    else:
        sb = f'{type(val).__qualname__}:{val!r}'.encode('utf-8')
        h.update(b'O' + len(sb).to_bytes(4, 'little') + sb)


def _feed_regime_moments(h: 'hashlib._Hash', prefix: str, mom: Optional[RegimeMoments]) -> None:
    if mom is None:
        _hash_feed(h, f'{prefix}.present', False)
        return
    _hash_feed(h, f'{prefix}.present', True)
    _hash_feed(h, f'{prefix}.means', mom.means)
    _hash_feed(h, f'{prefix}.covariances', mom.covariances)
    _hash_feed(h, f'{prefix}.weights', mom.weights)
    _hash_feed(h, f'{prefix}.reg_lambda', float(mom.reg_lambda))


def _feed_spatial_model(
    h: 'hashlib._Hash', prefix: str, sp: Optional[SpatialMomentDiagnosis]
) -> None:
    if sp is None:
        _hash_feed(h, f'{prefix}.present', False)
        return
    _hash_feed(h, f'{prefix}.present', True)
    for attr in (
        'estimator_mode',
        'min_reference_windows',
        'z_threshold',
        'reg_lambda',
        'top_k',
        'enable_temporal_lag1',
        'base_window_size',
        'long_window_size',
        'ring_saddle_frames',
        '_n_ref',
        '_effective_window_size',
    ):
        _hash_feed(h, f'{prefix}.{attr}', getattr(sp, attr, None))
    _feed_regime_moments(h, f'{prefix}.moments', getattr(sp, 'moments', None))
    _feed_spatial_model(h, f'{prefix}.long_diag', getattr(sp, '_long_coupling_diag', None))


def _feed_spatial_calibration(
    h: 'hashlib._Hash', prefix: str, sp: Optional[SpatialMomentDiagnosis]
) -> None:
    if sp is None:
        _hash_feed(h, f'{prefix}.present', False)
        return
    _hash_feed(h, f'{prefix}.present', True)
    for attr in (
        '_a_loc',
        '_a_scale',
        '_b_loc',
        '_b_scale',
        '_vmean_loc',
        '_vmean_scale',
        '_var_loc',
        '_var_scale',
        '_cov_loc',
        '_cov_scale',
        '_fisher_loc',
        '_fisher_scale',
        '_eta_a_loc',
        '_eta_a_scale',
        '_eta_b_loc',
        '_eta_b_scale',
        '_skew1_loc',
        '_skew1_scale',
        '_peak_pair_loc',
        '_peak_pair_scale',
        '_peak_var_loc',
        '_peak_var_scale',
        '_temp_a_frob_loc',
        '_temp_a_frob_scale',
        '_temp_a_peak_loc',
        '_temp_a_peak_scale',
        '_temp_b_frob_loc',
        '_temp_b_frob_scale',
        '_temp_b_peak_loc',
        '_temp_b_peak_scale',
        '_lag1_pair_peak_loc',
        '_lag1_pair_peak_scale',
    ):
        _hash_feed(h, f'{prefix}.{attr}', getattr(sp, attr, None))
    _feed_spatial_calibration(h, f'{prefix}.long_diag', getattr(sp, '_long_coupling_diag', None))


def _nbytes_nested(obj: object) -> int:
    """Recursively account for memory footprint of state arrays, buffers, and containers."""
    if obj is None:
        return 0
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    if isinstance(obj, (bytes, bytearray)):
        return len(obj)
    if isinstance(obj, str):
        return len(obj.encode('utf-8'))
    if isinstance(obj, (int, float, bool, np.number)):
        return 8
    if isinstance(obj, dict):
        return sum(_nbytes_nested(k) + _nbytes_nested(v) for k, v in obj.items())
    if isinstance(obj, (list, tuple, deque, set, frozenset)):
        return sum(_nbytes_nested(v) for v in obj)
    if hasattr(obj, '__dict__'):
        return _nbytes_nested(vars(obj))
    return 64


# ---------------------------------------------------------------------------
# Streaming Output Dataclasses
# ---------------------------------------------------------------------------
@dataclass
class RetrospectiveSpanUpdate:
    """Bounded historical interval update emitted when Stage 2 re-analyzes causal lookback."""

    start_valid_index: int
    end_valid_index: int
    decision_valid_index: int
    stage2_ratio_slice: np.ndarray
    subslack_flagged_slice: np.ndarray
    is_extra_audit: bool = False


@dataclass
class StreamingObserverChunkResult:
    """Chunk output of standalone `StatefulTwoStageCUSUM` (observer-only streaming)."""

    valid_indices: np.ndarray
    stage1_ratio: np.ndarray
    realtime_stage2_ratio: np.ndarray
    realtime_ratio: np.ndarray
    realtime_flagged: np.ndarray
    realtime_stage2_flagged: np.ndarray
    realtime_audit_flagged: np.ndarray
    frozen_cumulative_ledger: np.ndarray
    regimes: np.ndarray
    dominant_sensor: np.ndarray
    dominant_sign: np.ndarray
    stage2_evaluated_now_count: int
    extra_audit_evaluated_now_count: int
    scout_blocks_completed_now: int
    retrospective_updates: List[RetrospectiveSpanUpdate] = field(default_factory=list)


@dataclass
class StreamingEngineChunkResult:
    """End-to-End chunk output of `NSADStreamingEngine` with explicit operational states."""

    frame_ids: np.ndarray
    timestamps: np.ndarray
    operational_status: List[str]
    observable_mask: np.ndarray
    hold_mask: np.ndarray
    normal_confirmed_mask: np.ndarray
    comm_loss_events: List[Dict[str, object]]

    # Gate 1 real-time observation arrays (NaN / 0 / False on unobservable rejected rows)
    gate1_score: np.ndarray
    gate1_binary: np.ndarray
    gate1_unknown_mask: np.ndarray
    gate1_regimes: np.ndarray
    gate1_severity_margin: np.ndarray
    gate1_state: np.ndarray
    gate1_per_scorer: Dict[str, np.ndarray]

    # Gate 2 (`TwoStageOrthoCUSUM`) zero-horizon real-time observation arrays
    stage1_ratio: np.ndarray
    realtime_stage2_ratio: np.ndarray
    realtime_ratio: np.ndarray
    realtime_flagged: np.ndarray
    realtime_stage2_flagged: np.ndarray
    realtime_audit_flagged: np.ndarray
    frozen_cumulative_ledger: np.ndarray
    stabilized_regimes: np.ndarray
    dominant_sensor: np.ndarray
    dominant_sign: np.ndarray

    # Live episode / hold masks & emitted diagnosis/notification events
    in_candidate_episode_mask: np.ndarray
    in_notification_hold_mask: np.ndarray
    retrospective_updates: List[RetrospectiveSpanUpdate] = field(default_factory=list)
    diagnosed_episodes: List[EpisodeDiagnosisRecord] = field(default_factory=list)
    lifecycle_decisions: List[EpisodeLifecycleDecision] = field(default_factory=list)
    emitted_notifications: List[EpisodeLifecycleDecision] = field(default_factory=list)
    retrospective_v51_episodes: List[EpisodeDiagnosisRecord] = field(default_factory=list)
    retrospective_v51_decisions: List[EpisodeLifecycleDecision] = field(default_factory=list)


# ---------------------------------------------------------------------------
# 1. Stateful Frozen Gate 1 Streaming Engine (Zero Modification to Core)
# ---------------------------------------------------------------------------
class StatefulGate1Engine:
    """Bounded-memory O(1)-state streaming executor for a fitted frozen `RegimeAwareDetector`.

    Maintains a `1000`-frame double-mirror circular buffer (`CAP = 1024`) plus exact
    incremental causal Gaussian trend/gradient rings for `StreamingGradualScorer` and
    exact 3rd-order polynomial kernel moments for `StreamingKernelScorer`.
    Produces per-frame scores, regimes, unknown masks, and severity margins identical
    to `FrozenNSAD.predict` / `BlockNSAD.predict` without rescanning full history.
    """

    RING_CAP = 1024
    MAX_LOOKBACK = 1000

    def __init__(
        self,
        g1_model_or_det: object,
        *,
        ll_clean_iqr: Optional[float] = None,
        lookback_norm: Optional[np.ndarray] = None,
        lookback_limit: int = MAX_LOOKBACK,
        context_detectors: tuple = (),
    ) -> None:
        if hasattr(g1_model_or_det, 'det') and getattr(g1_model_or_det, 'det') is not None:
            det: RegimeAwareDetector = g1_model_or_det.det
            iqr = (
                float(g1_model_or_det.ll_clean_iqr)
                if ll_clean_iqr is None
                else float(ll_clean_iqr)
            )
            if lookback_norm is None and getattr(g1_model_or_det, 'train_norm', None) is not None:
                tn = np.asarray(g1_model_or_det.train_norm, dtype=np.float64)
                lb = min(int(lookback_limit), len(tn))
                lookback_norm = tn[len(tn) - lb :] if lb > 0 else None
        elif isinstance(g1_model_or_det, RegimeAwareDetector):
            det = g1_model_or_det
            iqr = 1.0 if ll_clean_iqr is None else float(ll_clean_iqr)
        else:
            raise TypeError(
                'Expected fitted FrozenNSAD, BlockNSAD, or RegimeAwareDetector instance'
            )

        from lambda3_detector.gate2.execution_path import resolve
        self._shared_likelihood, self._execution_info = resolve((det, *context_detectors))
        self.det = det
        self.ll_clean_iqr = max(float(iqr), 1e-12)
        self.clean_mu = np.asarray(det.clean_mu, dtype=np.float64)
        self.clean_sd = np.asarray(det.clean_sd, dtype=np.float64)
        self.inv_clean_sd = 1.0 / self.clean_sd
        self.n_features = int(len(self.clean_mu))
        self.n_regimes = int(det.K_eff)
        self.ll_floor = float(det.ll_floor)
        self.reference_sufficient = bool(
            getattr(det, 'scorers', None)
            and int(getattr(det, 'cal_clean_frames', 0))
            >= int(getattr(det, 'min_frames_per_regime', 50))
            and np.isfinite(self.ll_floor)
        )

        # Precompute exact Cholesky GMM parameters (`covariance_type == 'full'`)
        gmm = det.gmm
        self._fast_gmm_ok = (
            det.floor_pca is None
            and det.floor_gmm is gmm
            and hasattr(gmm, 'precisions_cholesky_')
            and gmm.precisions_cholesky_.ndim == 3
        )
        if self._fast_gmm_ok:
            self._gmm_means = np.asarray(gmm.means_, dtype=np.float64)
            self._gmm_prec_chol = np.asarray(gmm.precisions_cholesky_, dtype=np.float64)
            log_w = np.log(np.maximum(np.asarray(gmm.weights_, dtype=np.float64), 1e-300))
            log_det = np.array(
                [
                    float(np.sum(np.log(np.diag(self._gmm_prec_chol[k]))))
                    for k in range(self.n_regimes)
                ],
                dtype=np.float64,
            )
            self._gmm_const = (
                log_w - 0.5 * float(self.n_features) * np.log(2.0 * np.pi) + log_det
            )

        # Classify and precompute exact fast algebraic structures for the 6 frozen scorers
        self.scorer_names: List[str] = [s.name for s in det.scorers]
        self._thr_matrix = np.full((self.n_regimes, len(det.scorers)), float('inf'))
        self._combined_tau = np.ones(self.n_regimes, dtype=np.float64)
        for k in range(self.n_regimes):
            self._combined_tau[k] = float(det.combined_tau.get(k, 1.0))
            rk = det.thresholds_per_regime.get(k, {})
            for j, s in enumerate(det.scorers):
                self._thr_matrix[k, j] = float(rk.get(s.name, float('inf')))
        self._thr_valid = np.isfinite(self._thr_matrix) & (self._thr_matrix > 0.0)

        self._jump_scorer: Optional[StreamingJumpScorer] = None
        self._grad_scorer: Optional[StreamingGradualScorer] = None
        self._drift_scorer: Optional[StreamingStructuralDriftScorer] = None
        self._kernel_scorer: Optional[StreamingKernelScorer] = None
        self._recon_scorer: Optional[StreamingReconstructionScorer] = None
        self._struct_scorer: Optional[StreamingStructuralScorer] = None
        self._other_scorers: List[Tuple[int, object]] = []
        self._scorer_indices: Dict[str, int] = {}

        for j, s in enumerate(det.scorers):
            self._scorer_indices[s.name] = j
            if isinstance(s, StreamingJumpScorer):
                self._jump_scorer = s
            elif isinstance(s, StreamingGradualScorer):
                self._grad_scorer = s
            elif isinstance(s, StreamingStructuralDriftScorer):
                self._drift_scorer = s
            elif isinstance(s, StreamingKernelScorer):
                self._kernel_scorer = s
            elif isinstance(s, StreamingReconstructionScorer):
                self._recon_scorer = s
            elif isinstance(s, StreamingStructuralScorer):
                self._struct_scorer = s
            else:
                self._other_scorers.append((j, s))

        # Precompute normalized full Gaussian weights for `StreamingGradualScorer`
        self._grad_full_wts: Dict[int, np.ndarray] = {}
        self._grad_lookbacks: Dict[int, int] = {}
        if self._grad_scorer is not None:
            for w in self._grad_scorer._window_sizes:
                wts = np.asarray(self._grad_scorer._weights[w], dtype=np.float64)
                self._grad_full_wts[w] = wts / float(wts.sum())
                self._grad_lookbacks[w] = max(2, int(w) // 4)

        # Precompute exact degree-3 polynomial kernel moments (memory-bounded chunk build)
        self._poly3_fast = False
        self._k_mean_feat: Optional[np.ndarray] = None
        self._k_inv_std_feat: Optional[np.ndarray] = None
        self._k_coef0: float = 1.0
        self._k_mean_term: float = 0.0
        self._k_mu1: Optional[np.ndarray] = None
        self._k_M2: Optional[np.ndarray] = None
        self._k_M3: Optional[np.ndarray] = None
        if (
            self._kernel_scorer is not None
            and self._kernel_scorer._cal_done
            and self._kernel_scorer._events_cal is not None
            and self._kernel_scorer._kernel == 'polynomial'
            and int(self._kernel_scorer._degree) == 3
        ):
            ks = self._kernel_scorer
            Y = np.asarray(ks._events_cal, dtype=np.float64)
            n_cal, d_k = Y.shape
            if n_cal > 0 and d_k == self.n_features:
                self._poly3_fast = True
                self._k_mean_feat = np.asarray(ks._mean_feat, dtype=np.float64)
                self._k_inv_std_feat = 1.0 / np.asarray(ks._std_feat, dtype=np.float64)
                self._k_coef0 = float(ks._coef0)
                self._k_mean_term = float(ks._mean_term)
                self._k_mu1 = Y.mean(axis=0)
                self._k_M2 = (Y.T @ Y) / float(n_cal)
                M3 = np.zeros((d_k * d_k, d_k), dtype=np.float64)
                blk_sz = 2048
                for i0 in range(0, n_cal, blk_sz):
                    Yc = Y[i0 : i0 + blk_sz]
                    Yc2 = (Yc[:, :, None] * Yc[:, None, :]).reshape(len(Yc), d_k * d_k)
                    M3 += Yc2.T @ Yc
                M3 /= float(n_cal)
                self._k_M3 = M3

        # Initialize dynamic ring buffer & gradual scorer caches
        self._x_ring = np.zeros((2 * self.RING_CAP, self.n_features), dtype=np.float64)
        self._sig_ring = np.zeros(2 * self.RING_CAP, dtype=np.float64)
        self._write_pos = 0
        self._n_valid_in_ring = 0
        self._grad_tr_prev: Dict[int, float] = {}
        self._grad_rings: Dict[int, deque] = {}
        self._grad_warmed: Dict[int, bool] = {}
        self._reset_grad_caches()

        if lookback_norm is not None and len(lookback_norm) > 0:
            lb_arr = np.asarray(lookback_norm, dtype=np.float64)
            if lb_arr.shape[1] != self.n_features:
                raise ValueError(
                    f'lookback_norm has {lb_arr.shape[1]} features; expected {self.n_features}'
                )
            lb_tail = lb_arr[-min(int(lookback_limit), self.MAX_LOOKBACK, len(lb_arr)) :]
            for i in range(len(lb_tail)):
                sv = float(np.mean(lb_tail[i]))
                epos = self._push_normalized_to_ring(lb_tail[i], sv)
                self._step_grad_incremental(epos, self._n_valid_in_ring, sv)

    def _reset_grad_caches(self) -> None:
        self._grad_tr_prev = {}
        self._grad_rings = {}
        self._grad_warmed = {}
        if self._grad_scorer is not None:
            for w in self._grad_scorer._window_sizes:
                self._grad_rings[w] = deque(maxlen=self._grad_lookbacks[w])
                self._grad_warmed[w] = True

    def _push_normalized_to_ring(self, x_z: np.ndarray, sig_val: float) -> int:
        slot = self._write_pos % self.RING_CAP
        self._x_ring[slot] = x_z
        self._x_ring[slot + self.RING_CAP] = x_z
        self._sig_ring[slot] = sig_val
        self._sig_ring[slot + self.RING_CAP] = sig_val
        self._write_pos += 1
        if self._n_valid_in_ring < self.MAX_LOOKBACK + 1:
            self._n_valid_in_ring += 1
        return slot + self.RING_CAP

    def _step_grad_incremental(self, end_pos: int, n_val: int, sig_val: float) -> float:
        gs = self._grad_scorer
        if gs is None:
            return 0.0
        t_rel = n_val - 1
        if t_rel <= 0 or not self._grad_tr_prev:
            for w in gs._window_sizes:
                self._grad_tr_prev[w] = sig_val
                self._grad_rings[w].clear()
            return 0.0
        best_g = 0.0
        for w in gs._window_sizes:
            if n_val >= w:
                tr_now = float(
                    np.dot(self._sig_ring[end_pos - w + 1 : end_pos + 1], self._grad_full_wts[w])
                )
            else:
                w_sub = np.asarray(gs._weights[w][-n_val:], dtype=np.float64)
                tr_now = float(
                    np.dot(
                        self._sig_ring[end_pos - n_val + 1 : end_pos + 1],
                        w_sub / float(w_sub.sum()),
                    )
                )
            g_now = abs(tr_now - self._grad_tr_prev[w])
            self._grad_tr_prev[w] = tr_now
            dq = self._grad_rings[w]
            dq.append(g_now)
            if t_rel >= (w // 2):
                sust = sum(dq) / float(len(dq))
                if sust > best_g:
                    best_g = sust
        return best_g

    @property
    def execution_info(self):
        """Snapshot of the fixed numerical route and runtime identity."""
        return copy.deepcopy(self._execution_info)

    def _eval_gmm_batch(self, X_z: np.ndarray):
        """Canonical one-row arithmetic, independent of caller chunk length.

        Keep the historical one-row BLAS shape and reduction tree. This is a
        within-environment guarantee, not a cross-CPU floating-point contract.
        """
        if self._shared_likelihood is not None and not self._fast_gmm_ok and len(X_z):
            return self._shared_likelihood(self, X_z, 0)
        if len(X_z) <= 1:
            return self._eval_gmm_reference_batch(X_z)
        rows = [self._eval_gmm_reference_batch(X_z[i:i + 1])
                for i in range(len(X_z))]
        return tuple(np.concatenate([row[j] for row in rows]) for j in range(5))

    def _eval_kernel_batch(self, X_z: np.ndarray) -> np.ndarray:
        """Preserve the original single-row polynomial contraction exactly."""
        if self._shared_likelihood is not None and self._poly3_fast and len(X_z) > 1:
            from lambda3_detector.gate2._optimized_gate1 import kernel
            return kernel(self, X_z)
        if len(X_z) <= 1:
            return self._eval_kernel_reference_batch(X_z)
        return np.concatenate([
            self._eval_kernel_reference_batch(X_z[i:i + 1])
            for i in range(len(X_z))
        ])

    def _eval_gmm_reference_batch(
        self, X_z: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self._fast_gmm_ok:
            m = X_z.shape[0]
            wlp = np.empty((m, self.n_regimes), dtype=np.float64)
            for k in range(self.n_regimes):
                yk = (X_z - self._gmm_means[k]) @ self._gmm_prec_chol[k]
                wlp[:, k] = self._gmm_const[k] - 0.5 * np.sum(yk * yk, axis=1)
            regimes = np.argmax(wlp, axis=1).astype(np.int32)
            max_w = np.max(wlp, axis=1, keepdims=True)
            exp_s = np.exp(wlp - max_w)
            sum_e = np.sum(exp_s, axis=1, keepdims=True)
            ll = (max_w + np.log(sum_e))[:, 0]
            conf = (exp_s / sum_e).max(axis=1)
        else:
            regimes = self.det.gmm.predict(X_z).astype(np.int32)
            if self.det.floor_pca is not None:
                ll = self.det.floor_gmm.score_samples(self.det.floor_pca.transform(X_z))
            else:
                ll = self.det.floor_gmm.score_samples(X_z)
            conf = self.det.gmm.predict_proba(X_z).max(axis=1)
        unknown = ll < self.ll_floor
        margin = (self.ll_floor - ll) / self.ll_clean_iqr
        return regimes, ll, unknown, conf, margin

    def _eval_kernel_reference_batch(self, X_z: np.ndarray) -> np.ndarray:
        ks = self._kernel_scorer
        if ks is None or not ks._cal_done or ks._events_cal is None:
            return np.zeros(len(X_z), dtype=np.float64)
        if self._poly3_fast:
            Xn = (X_z - self._k_mean_feat) * self._k_inv_std_feat
            c = self._k_coef0
            kxx = (np.sum(Xn * Xn, axis=1) + c) ** 3
            t1 = Xn @ self._k_mu1
            t2 = np.sum((Xn @ self._k_M2) * Xn, axis=1)
            if len(Xn) == 1:
                x0 = Xn[0]
                t3_0 = float(np.dot(np.outer(x0, x0).ravel(), self._k_M3 @ x0))
                t3 = np.array([t3_0], dtype=np.float64)
            else:
                Xn2 = (Xn[:, :, None] * Xn[:, None, :]).reshape(
                    len(Xn), self.n_features * self.n_features
                )
                t3 = np.sum((Xn2 @ self._k_M3) * Xn, axis=1)
            cross = (c ** 3) + 3.0 * (c ** 2) * t1 + 3.0 * c * t2 + t3
            d2 = np.maximum(kxx - 2.0 * cross + self._k_mean_term, 0.0)
            return np.sqrt(d2)
        return np.array(
            [ks._distance(ks._normalize(X_z[i])) for i in range(len(X_z))], dtype=np.float64
        )

    def process_chunk(self, X_raw: np.ndarray, *, canonical_rows: bool = True) -> Dict[str, object]:
        """Process `(m, d)` raw frames statefully across chunk boundaries."""
        arr = np.asarray(X_raw, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        m = len(arr)
        if m == 0:
            return {
                'score': np.empty(0, dtype=np.float64),
                'binary': np.empty(0, dtype=np.int32),
                'log_likelihood': np.empty(0, dtype=np.float64),
                'unknown_mask': np.empty(0, dtype=bool),
                'regime_confidence': np.empty(0, dtype=np.float64),
                'state': np.empty(0, dtype=np.int32),
                'regimes': np.empty(0, dtype=np.int32),
                'severity_margin': np.empty(0, dtype=np.float64),
                'per_scorer': {sn: np.empty(0, dtype=np.float64) for sn in self.scorer_names},
                'fired_mat': np.empty((0, len(self.scorer_names)), dtype=bool),
            }

        X_z = (arr - self.clean_mu) * self.inv_clean_sd
        sigs = X_z.mean(axis=1)
        # Reference calibration retains its historical batch arithmetic. Live
        # inference always uses the canonical row path by default.
        gmm_eval = self._eval_gmm_batch if canonical_rows else self._eval_gmm_reference_batch
        kernel_eval = self._eval_kernel_batch if canonical_rows else self._eval_kernel_reference_batch
        regimes, ll, unknown, conf, margin = gmm_eval(X_z)

        n_sc = len(self.scorer_names)
        raw_mat = np.zeros((m, n_sc), dtype=np.float64)

        if self._kernel_scorer is not None:
            j_k = self._scorer_indices[self._kernel_scorer.name]
            raw_mat[:, j_k] = kernel_eval(X_z)

        j_jmp = self._scorer_indices[self._jump_scorer.name] if self._jump_scorer else -1
        j_grd = self._scorer_indices[self._grad_scorer.name] if self._grad_scorer else -1
        j_drf = self._scorer_indices[self._drift_scorer.name] if self._drift_scorer else -1
        j_rec = self._scorer_indices[self._recon_scorer.name] if self._recon_scorer else -1
        j_str = self._scorer_indices[self._struct_scorer.name] if self._struct_scorer else -1

        js = self._jump_scorer
        gs = self._grad_scorer
        ds = self._drift_scorer
        rs = self._recon_scorer
        ss = self._struct_scorer

        for i in range(m):
            end_pos = self._push_normalized_to_ring(X_z[i], float(sigs[i]))
            n_val = self._n_valid_in_ring
            t_rel = n_val - 1

            # 1. Jump scorer (max window 200)
            if js is not None:
                best_j = 0.0
                if t_rel >= 2:
                    sig_i = float(sigs[i])
                    for w in js._window_sizes:
                        thr_w = js._thresholds.get(w, float('inf'))
                        if not np.isfinite(thr_w) or thr_w <= 0.0:
                            continue
                        w_eff = min(w, t_rel)
                        if w_eff < 2:
                            continue
                        seg = self._sig_ring[end_pos - w_eff : end_pos]
                        inv_w = 1.0 / float(w_eff)
                        mu_s = float(seg.sum()) * inv_w
                        d_seg = seg - mu_s
                        sd_s = math.sqrt(float(np.dot(d_seg, d_seg)) * inv_w) + 1e-12
                        r_w = (abs(sig_i - mu_s) / sd_s) / (thr_w + 1e-12)
                        if r_w > best_j:
                            best_j = r_w
                raw_mat[i, j_jmp] = best_j

            # 2. Gradual scorer (exact incremental O(w) trend + deque(w//4) from frame 0)
            if gs is not None:
                raw_mat[i, j_grd] = self._step_grad_incremental(
                    end_pos, n_val, float(sigs[i])
                )

            # 3. Structural drift scorer (window 200)
            if ds is not None:
                w_eff = min(ds._W, n_val)
                if w_eff >= ds._min_window:
                    loc_m = float(self._sig_ring[end_pos - w_eff + 1 : end_pos + 1].sum()) / float(
                        w_eff
                    )
                    raw_mat[i, j_drf] = abs(loc_m - ds._ref_mean)

            # 4. Reconstruction scorer (delay window 20, top-k SVD)
            if rs is not None and rs._cal_done and rs._V is not None:
                if n_val >= rs._W:
                    z_vec = self._x_ring[end_pos - rs._W + 1 : end_pos + 1].reshape(-1)
                    zc = z_vec - rs._mean
                    proj = zc @ rs._V.T
                    recon = proj @ rs._V
                    diff_r = zc - recon
                    raw_mat[i, j_rec] = math.sqrt(float(np.dot(diff_r, diff_r)))

            # 5. Structural trajectory smoothness scorer (delay window 20 + lag 1 = 21)
            if ss is not None and ss._cal_done:
                if n_val >= ss._W + 1:
                    diff_w = (
                        self._x_ring[end_pos - ss._W + 1 : end_pos + 1]
                        - self._x_ring[end_pos - ss._W : end_pos]
                    )
                    step_d = float(np.linalg.norm(diff_w))
                else:
                    step_d = 0.0
                raw_mat[i, j_str] = abs((step_d - ss._cal_mean) / ss._cal_std)

            # Any custom non-standard scorers
            if self._other_scorers:
                x_view = self._x_ring[end_pos - n_val + 1 : end_pos + 1]
                for j_o, s_o in self._other_scorers:
                    raw_mat[i, j_o] = float(s_o.score(x_view, t_rel))

        # Per-regime threshold normalization & combined_tau (exact FrozenNSAD._infer step 6)
        thr_rows = self._thr_matrix[regimes]
        val_rows = self._thr_valid[regimes]
        ratios = np.where(val_rows, raw_mat / (thr_rows + 1e-12), 0.0)
        best_ratios = ratios.max(axis=1)
        combined = best_ratios / self._combined_tau[regimes]
        binary = (combined >= 1.0).astype(np.int32)
        state = np.where(unknown, 2, binary).astype(np.int32)
        fired_mat = raw_mat >= thr_rows

        per_scorer = {sn: raw_mat[:, j].copy() for j, sn in enumerate(self.scorer_names)}
        return {
            'score': combined,
            'binary': binary,
            'log_likelihood': ll,
            'unknown_mask': unknown,
            'regime_confidence': conf,
            'state': state,
            'regimes': regimes,
            'severity_margin': margin,
            'per_scorer': per_scorer,
            'fired_mat': fired_mat,
        }

    def get_state(self) -> Dict[str, object]:
        if self._n_valid_in_ring > 0:
            end_pos = ((self._write_pos - 1) % self.RING_CAP) + self.RING_CAP
            x_hist = self._x_ring[end_pos - self._n_valid_in_ring + 1 : end_pos + 1].copy()
            sig_hist = self._sig_ring[end_pos - self._n_valid_in_ring + 1 : end_pos + 1].copy()
        else:
            x_hist = np.empty((0, self.n_features), dtype=np.float64)
            sig_hist = np.empty(0, dtype=np.float64)
        return {
            'x_hist': x_hist,
            'sig_hist': sig_hist,
            'n_valid_in_ring': int(self._n_valid_in_ring),
            'grad_tr_prev': {int(k): float(v) for k, v in self._grad_tr_prev.items()},
            'grad_rings': {int(k): list(v) for k, v in self._grad_rings.items()},
            'grad_warmed': {int(k): bool(v) for k, v in self._grad_warmed.items()},
        }

    def set_state(self, state: Dict[str, object]) -> None:
        self._x_ring.fill(0.0)
        self._sig_ring.fill(0.0)
        self._write_pos = 0
        self._n_valid_in_ring = 0
        x_hist = np.asarray(state['x_hist'], dtype=np.float64)
        sig_hist = np.asarray(state['sig_hist'], dtype=np.float64)
        for i in range(len(x_hist)):
            self._push_normalized_to_ring(x_hist[i], float(sig_hist[i]))
        self._n_valid_in_ring = int(state['n_valid_in_ring'])
        self._reset_grad_caches()
        for k, v in state['grad_tr_prev'].items():
            self._grad_tr_prev[int(k)] = float(v)
        for k, vals in state['grad_rings'].items():
            ik = int(k)
            dq = deque(vals, maxlen=self._grad_lookbacks[ik])
            self._grad_rings[ik] = dq
        for k, flag in state['grad_warmed'].items():
            self._grad_warmed[int(k)] = bool(flag)

    def state_memory_bytes(self) -> int:
        return (
            int(self._x_ring.nbytes)
            + int(self._sig_ring.nbytes)
            + _nbytes_nested(self._grad_tr_prev)
            + _nbytes_nested(self._grad_rings)
        )


# ---------------------------------------------------------------------------
# 2. Stateful Two-Stage Orthogonal CUSUM Streaming Observer (V5.1 Exact)
# ---------------------------------------------------------------------------
class StatefulTwoStageCUSUM:
    """Chunk-agnostic O(1)-memory stateful streaming observer for `TwoStageOrthoCUSUM`.

    Reproduces Frozen V5.1 `TwoStageOrthoCUSUM.score_series` across arbitrary 1-frame,
    fixed-chunk, and random-chunk splits without retaining or recomputing full history.
    """

    RETRO_CAP = 128

    def __init__(
        self,
        ts_model: TwoStageOrthoCUSUM,
        *,
        wakeup_mode: Optional[str] = None,
        target_total_budget: Optional[float] = None,
        extra_silent_audit_budget: Optional[float] = None,
        lookback_prefix: Optional[np.ndarray] = None,
        lookback_regimes: Optional[np.ndarray] = None,
    ) -> None:
        if ts_model.stage1_aligned is None or ts_model.stage2_whitened is None:
            raise RuntimeError('ts_model must be fitted before creating StatefulTwoStageCUSUM')

        self.ts = ts_model
        self.s1 = ts_model.stage1_aligned
        self.s2 = ts_model.stage2_whitened
        self.moments = self.s1.moments
        self.n_features = int(self.moments.n_features)
        self.n_regimes = int(self.moments.n_regimes)

        self.wakeup_mode = ts_model.wakeup_mode if wakeup_mode is None else str(wakeup_mode)
        self.target_total_budget = (
            ts_model.target_total_budget if target_total_budget is None else target_total_budget
        )
        if extra_silent_audit_budget is not None:
            self.extra_silent_audit_budget = max(0.0, float(extra_silent_audit_budget))
        elif self.wakeup_mode == 'D_budgeted_audit':
            self.extra_silent_audit_budget = max(0.0, float(ts_model.extra_silent_audit_budget))
        else:
            self.extra_silent_audit_budget = 0.0

        self._init_dynamic_state(
            lookback_prefix=lookback_prefix, lookback_regimes=lookback_regimes
        )

    def _init_dynamic_state(
        self,
        lookback_prefix: Optional[np.ndarray] = None,
        lookback_regimes: Optional[np.ndarray] = None,
    ) -> None:
        d = self.n_features
        K = max(1, self.n_regimes)
        ts = self.ts

        self._next_valid_t = 0
        self._held_regime: Optional[int] = None

        # Stage-1 CUSUM & unfrozen cumulative excess ledger
        self._s1_gp = np.zeros(d, dtype=np.float64)
        self._s1_gn = np.zeros(d, dtype=np.float64)
        self._frozen_cum_ledger = 0.0

        # Wakeup clipped-EWMA & short-memory wakeup helper CUSUM
        self._ewma_mean = np.zeros((K, d), dtype=np.float64)
        self._ewma_mad = np.full((K, d), 0.8, dtype=np.float64)
        self._ewma_exc = np.zeros((K, d), dtype=np.int32)
        self._wake_gp = np.zeros(d, dtype=np.float64)
        self._wake_gn = np.zeros(d, dtype=np.float64)

        # Trigger state (`_sustained_mask` + `_build_severe_and_sustained_triggers`)
        self._wake_run = 0
        self._prev_severe_now = False
        self._in_severe_r1 = False
        self._onset_rem = 0
        self._sustained_r1_count = 0

        # Online primary Stage-2 active state
        self._prim_active = False
        self._prim_active_until = -10
        self._prim_gp = np.zeros(d, dtype=np.float64)
        self._prim_gn = np.zeros(d, dtype=np.float64)
        self._n_spans_evaluated = 0

        # Bounded 128-frame Stage-2 retrospective lookback ring (`idx % RETRO_CAP`)
        cap = self.RETRO_CAP
        self._ring_t = np.full(cap, -10**9, dtype=np.int64)
        self._ring_x = np.zeros((cap, d), dtype=np.float64)
        self._ring_reg = np.zeros(cap, dtype=np.int32)
        self._ring_z2 = np.zeros((cap, d), dtype=np.float64)
        self._ring_z2_done = np.zeros(cap, dtype=bool)
        self._ring_prim_eval = np.zeros(cap, dtype=bool)
        self._ring_base_eval = np.zeros(cap, dtype=bool)
        self._ring_rt_hist_eval = np.zeros(cap, dtype=bool)
        self._ring_rt_hist_r2 = np.zeros(cap, dtype=np.float64)
        self._ring_r2_retro = np.zeros(cap, dtype=np.float64)
        self._ring_s1_raw = np.zeros(cap, dtype=np.float64)
        self._ring_dom_j = np.zeros(cap, dtype=np.int32)
        self._ring_dom_s = np.zeros(cap, dtype=np.int32)

        # Cumulative compute-budget accounting counters
        self._total_prim_eval_count = 0
        self._prev_blk_prim_count = 0
        self._cumulative_stage2_eval_frames = 0
        self._cumulative_extra_audit_frames = 0
        self._cumulative_audit_only_frames = 0
        self._cumulative_scout_blocks = 0

        # Partial scout/audit block accumulators (`0 .. L_blk - 1`)
        self._L_blk = (
            min(max(12, ts.audit_window_frames), ts.scout_block_frames)
            if self.wakeup_mode == 'D_budgeted_audit'
            else ts.scout_block_frames
        )
        self._warm_blk = (
            min(ts.warmup_frames, 12, self._L_blk)
            if self.wakeup_mode == 'D_budgeted_audit'
            else min(ts.warmup_frames, self._L_blk)
        )
        self._blk_start_t = 0
        self._blk_count = 0
        self._blk_delta_sum = np.zeros(d, dtype=np.float64)
        self._blk_z1_sum = np.zeros(d, dtype=np.float64)
        self._blk_zewma_sum = np.zeros(d, dtype=np.float64)
        self._blk_reg_counts = np.zeros(K, dtype=np.int32)
        self._blk_excl_count = 0

        # Mode E multi-block sub-slack CUSUM & block-EWMA state
        self._sub_gp = np.zeros(d, dtype=np.float64)
        self._sub_gn = np.zeros(d, dtype=np.float64)
        self._blk_ew_mean = np.zeros((K, d), dtype=np.float64)
        self._blk_ew_mad = np.full((K, d), 0.8, dtype=np.float64)
        self._blk_ew_exc = np.zeros((K, d), dtype=np.int32)
        self._ew_sub_gp = np.zeros(d, dtype=np.float64)
        self._ew_sub_gn = np.zeros(d, dtype=np.float64)
        self._prev_blk_info: Optional[Dict[str, object]] = None

        # Base & Extra Token Buckets
        L_e = ts.scout_block_frames
        t_bud = self.target_total_budget
        self._deduct_primary = t_bud is not None
        self._scout_rate = (
            max(0.0, float(t_bud) - 1.0 / float(L_e))
            if t_bud is not None
            else max(0.09, ts.allocator_base_stage2_budget * 0.85)
        )
        self._b_max = max(6.0 * float(L_e), 20.0 * self._scout_rate * float(L_e))
        self._base_bucket = 0.5 * self._b_max

        if self.wakeup_mode == 'D_budgeted_audit':
            d_rate = max(0.0, float(t_bud)) if t_bud is not None else self.extra_silent_audit_budget
            self._extra_allocator = _CausalExtraAuditTokenBucket(
                rate=d_rate,
                block_len=self._L_blk,
                ref_sketch=ts._ref_d_suspicion_sketch,
            )
        else:
            self._extra_allocator = _CausalExtraAuditTokenBucket(
                rate=self.extra_silent_audit_budget,
                block_len=L_e,
                ref_sketch=ts._ref_e_priority_sketch,
            )

        # Warm up Stage 1, Wakeup EWMA, Wakeup CUSUM, and pre-0 Stage-2 lookback buffer
        if lookback_prefix is not None and len(lookback_prefix) > 0:
            Xp = np.asarray(lookback_prefix, dtype=np.float64)
            rp = (
                self.moments.assign_regimes(Xp)
                if lookback_regimes is None
                else np.asarray(lookback_regimes, dtype=np.int32)
            )
            Z_p = self.s1._transform_block(Xp, rp)
            for i in range(len(Xp)):
                zi = Z_p[i]
                self._s1_gp = np.maximum(0.0, self.s1.decay * self._s1_gp + zi - self.s1.slack_k)
                self._s1_gn = np.maximum(0.0, self.s1.decay * self._s1_gn - zi - self.s1.slack_k)
                z_ew_i = self._step_ewma_vec(
                    zi,
                    int(rp[i]),
                    self._ewma_mean,
                    self._ewma_mad,
                    self._ewma_exc,
                    ts.ewma_alpha,
                    ts.ewma_clip_sigma,
                )
                if self.wakeup_mode != 'A_fixed':
                    wh = ts._wakeup_cusum_helper
                    self._wake_gp = np.maximum(
                        0.0, wh.decay * self._wake_gp + z_ew_i - wh.slack_k
                    )
                    self._wake_gn = np.maximum(
                        0.0, wh.decay * self._wake_gn - z_ew_i - wh.slack_k
                    )

            # Store tail of `Xp` (`<= warmup_frames`) at negative timestamps `-m_lb .. -1`
            m_lb = min(len(Xp), max(ts.warmup_frames, self._warm_blk) + 4, cap // 2)
            for j in range(m_lb):
                src_i = len(Xp) - m_lb + j
                neg_t = -m_lb + j
                self._store_ring_frame(neg_t, Xp[src_i], int(rp[src_i]), 0.0, 0, 0)
            self._min_lookback_t = -m_lb
        else:
            self._min_lookback_t = 0

    @staticmethod
    def _step_ewma_vec(
        zt: np.ndarray,
        k_raw: int,
        mean_arr: np.ndarray,
        mad_arr: np.ndarray,
        exc_arr: np.ndarray,
        alpha: float,
        clip_sigma: float,
        release_run: int = 5,
    ) -> np.ndarray:
        K = mean_arr.shape[0]
        k = k_raw if (0 <= k_raw < K) else 0
        mu_k = mean_arr[k]
        sc_k = np.maximum(1.0, 1.2533 * mad_arr[k])
        diff = zt - mu_k
        norm_diff = diff / sc_k

        outside = np.abs(norm_diff) > clip_sigma
        exc_arr[k] = np.where(outside, exc_arr[k] + 1, 0)
        clipped = np.clip(zt, mu_k - clip_sigma * sc_k, mu_k + clip_sigma * sc_k)
        target = np.where(exc_arr[k] >= release_run, zt, clipped)
        one_m = 1.0 - alpha
        mean_arr[k] = one_m * mu_k + alpha * target
        dev_target = np.where(
            exc_arr[k] >= release_run,
            np.abs(zt - mean_arr[k]),
            np.minimum(np.abs(diff), clip_sigma * sc_k),
        )
        mad_arr[k] = one_m * mad_arr[k] + alpha * dev_target
        return norm_diff

    def _store_ring_frame(
        self,
        t_idx: int,
        x_t: np.ndarray,
        r_t: int,
        s1_raw: float,
        dom_j: int = 0,
        dom_s: int = 0,
    ) -> None:
        slot = t_idx % self.RETRO_CAP
        self._ring_t[slot] = t_idx
        self._ring_x[slot] = x_t
        self._ring_reg[slot] = r_t
        self._ring_z2_done[slot] = False
        self._ring_prim_eval[slot] = False
        self._ring_base_eval[slot] = False
        self._ring_rt_hist_eval[slot] = False
        self._ring_rt_hist_r2[slot] = 0.0
        self._ring_r2_retro[slot] = 0.0
        self._ring_s1_raw[slot] = s1_raw
        self._ring_dom_j[slot] = dom_j
        self._ring_dom_s[slot] = dom_s

    def _ensure_z2_at(self, t_idx: int) -> Tuple[np.ndarray, int]:
        """Compute Stage-2 `O(d^2)` whitened innovation at `t_idx` at most ONCE."""
        slot = t_idx % self.RETRO_CAP
        newly_eval = 0
        if not bool(self._ring_z2_done[slot]):
            k = int(self._ring_reg[slot])
            diff = self._ring_x[slot] - self.s2.moments.means[k]
            self._ring_z2[slot] = diff @ self.s2._sub_op[k].T
            self._ring_z2_done[slot] = True
            if t_idx >= 0:
                self._cumulative_stage2_eval_frames += 1
                newly_eval = 1
        return self._ring_z2[slot], newly_eval

    def _s2_ratio_from_gp_gn(
        self, gp: np.ndarray, gn: np.ndarray, r_t: int
    ) -> Tuple[float, int, int]:
        jp = int(np.argmax(gp))
        jn = int(np.argmax(gn))
        if float(gp[jp]) >= float(gn[jn]):
            raw_v = float(gp[jp])
            j_dom, s_dom = jp, (1 if raw_v > 0.0 else 0)
        else:
            raw_v = float(gn[jn])
            j_dom, s_dom = jn, (-1 if raw_v > 0.0 else 0)
        thr = self.s2.thresholds_per_regime.get(r_t, self.s2.global_threshold)
        rat = raw_v / (thr + 1e-12) if (np.isfinite(thr) and thr > 0.0) else 0.0
        return float(rat), j_dom, s_dom

    def _run_audit_span_on_ring(
        self,
        s_blk: int,
        e_blk: int,
        warm_blk: int,
        is_full_realtime_block: bool,
        is_extra_bucket: bool,
    ) -> Tuple[float, bool, int, int, Optional[RetrospectiveSpanUpdate], int, int]:
        """Evaluate Stage-2 CUSUM across `[max(min_lb, s_blk - warm_blk) .. e_blk]` on the ring."""
        self._n_spans_evaluated += 1
        min_avail = max(self._min_lookback_t, e_blk - self.RETRO_CAP + 2)
        bs_t = max(min_avail, s_blk - warm_blk)
        t_start = max(0, bs_t)

        gp = np.zeros(self.n_features, dtype=np.float64)
        gn = np.zeros(self.n_features, dtype=np.float64)
        dec = self.s2.decay
        k_sl = self.s2.slack_k

        newly_s2 = 0
        newly_extra = 0
        ratios_valid = np.empty(e_blk - t_start + 1, dtype=np.float64)
        dom_e_j, dom_e_s = -1, 0

        for tau in range(bs_t, e_blk + 1):
            zt, n_ev = self._ensure_z2_at(tau)
            newly_s2 += n_ev
            gp = np.maximum(0.0, dec * gp + zt - k_sl)
            gn = np.maximum(0.0, dec * gn - zt - k_sl)
            if tau >= 0:
                sl = tau % self.RETRO_CAP
                r_tau = int(self._ring_reg[sl])
                rat_tau, j_tau, s_tau = self._s2_ratio_from_gp_gn(gp, gn, r_tau)
                ratios_valid[tau - t_start] = rat_tau
                if tau == e_blk:
                    dom_e_j, dom_e_s = j_tau, s_tau
                if float(self._ring_s1_raw[sl]) <= 1e-12:
                    self._ring_dom_j[sl] = j_tau
                    self._ring_dom_s[sl] = s_tau

                if not bool(self._ring_prim_eval[sl]):
                    if not bool(self._ring_rt_hist_eval[sl]):
                        self._cumulative_audit_only_frames += 1
                if is_extra_bucket and not bool(self._ring_rt_hist_eval[sl]):
                    self._cumulative_extra_audit_frames += 1
                    newly_extra += 1

                self._ring_r2_retro[sl] = max(self._ring_r2_retro[sl], rat_tau)
                self._ring_rt_hist_r2[sl] = max(self._ring_rt_hist_r2[sl], rat_tau)
                self._ring_rt_hist_eval[sl] = True

        rt_peak = 0.0
        rt_aud_flag = False
        if is_full_realtime_block and len(ratios_valid) > 0:
            rt_peak = float(np.max(ratios_valid))
            sl_e = e_blk % self.RETRO_CAP
            if rt_peak >= 1.0 and not bool(self._ring_prim_eval[sl_e]):
                rt_aud_flag = True

        upd = RetrospectiveSpanUpdate(
            start_valid_index=t_start,
            end_valid_index=e_blk,
            decision_valid_index=e_blk,
            stage2_ratio_slice=np.array(
                [self._ring_r2_retro[tau % self.RETRO_CAP] for tau in range(t_start, e_blk + 1)],
                dtype=np.float64,
            ),
            subslack_flagged_slice=np.zeros(e_blk - t_start + 1, dtype=bool),
            is_extra_audit=is_extra_bucket,
        )
        return rt_peak, rt_aud_flag, newly_s2, newly_extra, upd, dom_e_j, dom_e_s

    def process_chunk(
        self,
        X_chunk: np.ndarray,
        *,
        regimes: Optional[np.ndarray] = None,
        unknown_mask: Optional[np.ndarray] = None,
        external_wakeup_mask: Optional[np.ndarray] = None,
        nonfire_exclude_mask: Optional[np.ndarray] = None,
        on_frame_committed: Optional[Callable[[int, int, float, int, int], None]] = None,
    ) -> StreamingObserverChunkResult:
        """Process `(m, d)` standardized frames across chunk boundaries in O(1) bounded memory."""
        Xt = np.asarray(X_chunk, dtype=np.float64)
        if Xt.ndim == 1:
            Xt = Xt[None, :]
        m = len(Xt)
        if m == 0:
            ef = np.empty(0, dtype=np.float64)
            eb = np.empty(0, dtype=bool)
            ei = np.empty(0, dtype=np.int32)
            return StreamingObserverChunkResult(
                valid_indices=np.empty(0, dtype=np.int64),
                stage1_ratio=ef,
                realtime_stage2_ratio=ef,
                realtime_ratio=ef,
                realtime_flagged=eb,
                realtime_stage2_flagged=eb,
                realtime_audit_flagged=eb,
                frozen_cumulative_ledger=ef,
                regimes=ei,
                dominant_sensor=ei,
                dominant_sign=ei,
                stage2_evaluated_now_count=0,
                extra_audit_evaluated_now_count=0,
                scout_blocks_completed_now=0,
                retrospective_updates=[],
            )

        raw_regs = (
            self.moments.assign_regimes(Xt)
            if regimes is None
            else np.asarray(regimes, dtype=np.int32)
        )
        unk = (
            np.zeros(m, dtype=bool)
            if unknown_mask is None
            else np.asarray(unknown_mask, dtype=bool)
        )
        ext_wake = (
            np.zeros(m, dtype=bool)
            if external_wakeup_mask is None
            else np.asarray(external_wakeup_mask, dtype=bool)
        )
        excl = (
            np.zeros(m, dtype=bool)
            if nonfire_exclude_mask is None
            else np.asarray(nonfire_exclude_mask, dtype=bool)
        )

        valid_indices = np.empty(m, dtype=np.int64)
        out_r1 = np.empty(m, dtype=np.float64)
        out_rt_r2 = np.zeros(m, dtype=np.float64)
        out_rt_aud = np.zeros(m, dtype=bool)
        out_ledger = np.empty(m, dtype=np.float64)
        out_reg = np.empty(m, dtype=np.int32)
        out_dom_j = np.empty(m, dtype=np.int32)
        out_dom_s = np.empty(m, dtype=np.int32)
        retro_updates: List[RetrospectiveSpanUpdate] = []

        s2_now_total = 0
        extra_now_total = 0
        blks_now_total = 0
        ts = self.ts
        s1 = self.s1
        s2 = self.s2
        w_mode = self.wakeup_mode
        alpha_blk = min(0.25, ts.ewma_alpha * float(ts.scout_block_frames))

        for i in range(m):
            t = self._next_valid_t
            self._next_valid_t += 1
            valid_indices[i] = t
            x_t = Xt[i]

            # 1. Causal regime stabilization
            r_raw = int(raw_regs[i])
            if self._held_regime is None:
                self._held_regime = r_raw
            if bool(unk[i]):
                rt = self._held_regime
            else:
                rt = r_raw
                self._held_regime = rt
            out_reg[i] = rt

            # 2. Stage 1 (`O(d)` frozen `sensor_aligned`) update
            x_perp = x_t - float(np.mean(x_t))
            z1 = (x_perp - s1._mu_perp[rt]) * s1._inv_tau[rt]
            self._s1_gp = np.maximum(0.0, s1.decay * self._s1_gp + z1 - s1.slack_k)
            self._s1_gn = np.maximum(0.0, s1.decay * self._s1_gn - z1 - s1.slack_k)
            jp1 = int(np.argmax(self._s1_gp))
            jn1 = int(np.argmax(self._s1_gn))
            if float(self._s1_gp[jp1]) >= float(self._s1_gn[jn1]):
                s1_raw = float(self._s1_gp[jp1])
                dj, ds = jp1, (1 if s1_raw > 0.0 else 0)
            else:
                s1_raw = float(self._s1_gn[jn1])
                dj, ds = jn1, (-1 if s1_raw > 0.0 else 0)
            thr1 = s1.thresholds_per_regime.get(rt, s1.global_threshold)
            r1_val = s1_raw / (thr1 + 1e-12) if (np.isfinite(thr1) and thr1 > 0.0) else 0.0
            out_r1[i] = r1_val
            out_dom_j[i] = dj
            out_dom_s[i] = ds

            self._frozen_cum_ledger += max(0.0, float(np.max(np.abs(z1))) - (1.0 + ts.slack_k))
            out_ledger[i] = self._frozen_cum_ledger

            # 3. Wakeup controller (clipped-EWMA + short-memory CUSUM + forced safety triggers)
            z_ewma = self._step_ewma_vec(
                z1,
                rt,
                self._ewma_mean,
                self._ewma_mad,
                self._ewma_exc,
                ts.ewma_alpha,
                ts.ewma_clip_sigma,
            )
            if w_mode == 'A_fixed':
                if ts.wakeup_ratio is not None:
                    raw_w = r1_val >= ts.wakeup_ratio
                else:
                    w_thr = ts.wakeup_thresholds_per_regime.get(rt, ts.global_wakeup_threshold)
                    raw_w = s1_raw >= w_thr
                self._wake_run = (self._wake_run + 1) if raw_w else 0
                wake_t = (self._wake_run >= ts.min_wakeup_run) or (r1_val >= 1.0)
            else:
                wh = ts._wakeup_cusum_helper
                self._wake_gp = np.maximum(0.0, wh.decay * self._wake_gp + z_ewma - wh.slack_k)
                self._wake_gn = np.maximum(0.0, wh.decay * self._wake_gn - z_ewma - wh.slack_k)
                ew_raw = float(max(np.max(self._wake_gp), np.max(self._wake_gn)))
                ew_thr = ts.ewma_wakeup_thresholds_per_regime.get(
                    rt, ts.global_ewma_wakeup_threshold
                )

                abs_max = float(np.max(np.abs(z_ewma)))
                sev_now = abs_max >= ts.severe_z_force
                sev_2f = sev_now and self._prev_severe_now
                self._prev_severe_now = sev_now
                forced_t = (abs_max >= (ts.severe_z_force + 2.0)) or sev_2f

                if r1_val >= 1.0:
                    if not self._in_severe_r1:
                        self._in_severe_r1 = True
                        self._onset_rem = ts.onset_burst_frames
                    if self._onset_rem > 0:
                        forced_t = True
                        self._onset_rem -= 1
                else:
                    self._in_severe_r1 = False
                    self._onset_rem = 0

                if w_mode in ('C_ewma_plus_frozen_accum', 'D_budgeted_audit'):
                    if r1_val >= ts.sustained_floor_ratio:
                        self._sustained_r1_count += 1
                        if (
                            self._sustained_r1_count >= ts.warmup_frames
                            and (
                                self._sustained_r1_count % max(ts.sustained_recheck_stride, 64)
                            )
                            == 0
                        ):
                            forced_t = True
                    else:
                        self._sustained_r1_count = 0

                mult = 1.35 if w_mode == 'E_adaptive_allocator' else 1.0
                req_run = (
                    (ts.min_wakeup_run + 1)
                    if w_mode == 'E_adaptive_allocator'
                    else ts.min_wakeup_run
                )
                raw_w = ew_raw >= (mult * ew_thr)
                self._wake_run = (self._wake_run + 1) if raw_w else 0
                wake_t = (self._wake_run >= req_run) or forced_t

            if bool(ext_wake[i]):
                wake_t = True

            # 4. Store frame `t` in bounded 128-frame Stage-2 history ring
            self._store_ring_frame(t, x_t, rt, s1_raw, dj, ds)
            sl_t = t % self.RETRO_CAP
            rt_r2_val = 0.0
            rt_aud_val = False

            # 5. Online Primary Stage-2 State Machine (exact match to `_merge_woken_spans(warmup=0)`)
            if self._prim_active and t > self._prim_active_until + 1:
                self._prim_active = False
            elif self._prim_active and t == self._prim_active_until + 1 and not wake_t:
                self._prim_active = False

            if self._prim_active:
                if wake_t:
                    self._prim_active_until = max(self._prim_active_until, t + ts.cooldown_frames)
                zt2, n_ev = self._ensure_z2_at(t)
                s2_now_total += n_ev
                self._prim_gp = np.maximum(0.0, s2.decay * self._prim_gp + zt2 - s2.slack_k)
                self._prim_gn = np.maximum(0.0, s2.decay * self._prim_gn - zt2 - s2.slack_k)
                rat_p, jp2, sp2 = self._s2_ratio_from_gp_gn(self._prim_gp, self._prim_gn, rt)
                if not bool(self._ring_prim_eval[sl_t]):
                    self._ring_prim_eval[sl_t] = True
                    self._total_prim_eval_count += 1
                self._ring_rt_hist_eval[sl_t] = True
                self._ring_r2_retro[sl_t] = max(self._ring_r2_retro[sl_t], rat_p)
                self._ring_rt_hist_r2[sl_t] = max(self._ring_rt_hist_r2[sl_t], rat_p)
                rt_r2_val = max(rt_r2_val, rat_p)
                if s1_raw <= 1e-12:
                    self._ring_dom_j[sl_t] = jp2
                    self._ring_dom_s[sl_t] = sp2
                    out_dom_j[i] = jp2
                    out_dom_s[i] = sp2
            elif wake_t:
                # Fresh primary span onset at `a = t`: warm up over `[t - warmup_frames .. t]`
                self._n_spans_evaluated += 1
                self._prim_active = True
                self._prim_active_until = t + ts.cooldown_frames
                min_avail = max(self._min_lookback_t, t - self.RETRO_CAP + 2)
                bs_t = max(min_avail, t - ts.warmup_frames)
                gp = np.zeros(self.n_features, dtype=np.float64)
                gn = np.zeros(self.n_features, dtype=np.float64)
                peak_w = 0.0
                jp_end, sp_end = dj, ds
                for tau in range(bs_t, t + 1):
                    zt2, n_ev = self._ensure_z2_at(tau)
                    s2_now_total += n_ev
                    gp = np.maximum(0.0, s2.decay * gp + zt2 - s2.slack_k)
                    gn = np.maximum(0.0, s2.decay * gn - zt2 - s2.slack_k)
                    if tau >= 0:
                        sl_u = tau % self.RETRO_CAP
                        r_u = int(self._ring_reg[sl_u])
                        rat_u, j_u, s_u = self._s2_ratio_from_gp_gn(gp, gn, r_u)
                        peak_w = max(peak_w, rat_u)
                        if not bool(self._ring_prim_eval[sl_u]):
                            self._ring_prim_eval[sl_u] = True
                            self._total_prim_eval_count += 1
                        self._ring_rt_hist_eval[sl_u] = True
                        self._ring_r2_retro[sl_u] = max(self._ring_r2_retro[sl_u], rat_u)
                        self._ring_rt_hist_r2[sl_u] = max(self._ring_rt_hist_r2[sl_u], rat_u)
                        if float(self._ring_s1_raw[sl_u]) <= 1e-12:
                            self._ring_dom_j[sl_u] = j_u
                            self._ring_dom_s[sl_u] = s_u
                        if tau == t:
                            jp_end, sp_end = j_u, s_u
                self._prim_gp = gp
                self._prim_gn = gn
                rt_r2_val = max(rt_r2_val, peak_w)
                if s1_raw <= 1e-12:
                    out_dom_j[i] = jp_end
                    out_dom_s[i] = sp_end
                t_st_w = max(0, bs_t)
                if t_st_w < t:
                    retro_updates.append(
                        RetrospectiveSpanUpdate(
                            start_valid_index=t_st_w,
                            end_valid_index=t,
                            decision_valid_index=t,
                            stage2_ratio_slice=np.array(
                                [
                                    self._ring_r2_retro[u % self.RETRO_CAP]
                                    for u in range(t_st_w, t + 1)
                                ],
                                dtype=np.float64,
                            ),
                            subslack_flagged_slice=np.zeros(t - t_st_w + 1, dtype=bool),
                            is_extra_audit=False,
                        )
                    )

            # Track exact per-frame excl bit BEFORE block boundary evaluation
            self._set_excl_bit(t, bool(excl[i]))

            # 6. Accumulate partial scout / silent-audit block state across chunk boundaries
            if w_mode in ('D_budgeted_audit', 'E_adaptive_allocator'):
                if self._blk_count == 0:
                    self._blk_start_t = t
                self._blk_count += 1
                self._blk_delta_sum += x_t - self.moments.means[rt]
                self._blk_z1_sum += z1
                self._blk_zewma_sum += z_ewma
                self._blk_reg_counts[rt] += 1
                if bool(excl[i]):
                    self._blk_excl_count += 1

                if self._blk_count == self._L_blk:
                    blks_now_total += 1
                    rt_r2_val, rt_aud_val, ns2_b, nex_b = self._evaluate_accumulated_block(
                        e_m=t,
                        is_full_block=True,
                        rt_r2_val=rt_r2_val,
                        rt_aud_val=rt_aud_val,
                        retro_updates=retro_updates,
                    )
                    s2_now_total += ns2_b
                    extra_now_total += nex_b
                    if s1_raw <= 1e-12:
                        out_dom_j[i] = int(self._ring_dom_j[sl_t])
                        out_dom_s[i] = int(self._ring_dom_s[sl_t])

            out_rt_r2[i] = rt_r2_val
            out_rt_aud[i] = rt_aud_val
            if on_frame_committed is not None:
                on_frame_committed(i, t, r1_val, int(out_dom_j[i]), int(out_dom_s[i]))

        rt_comb = np.maximum(out_r1, out_rt_r2)
        return StreamingObserverChunkResult(
            valid_indices=valid_indices,
            stage1_ratio=out_r1,
            realtime_stage2_ratio=out_rt_r2,
            realtime_ratio=rt_comb,
            realtime_flagged=rt_comb >= 1.0,
            realtime_stage2_flagged=out_rt_r2 >= 1.0,
            realtime_audit_flagged=out_rt_aud,
            frozen_cumulative_ledger=out_ledger,
            regimes=out_reg,
            dominant_sensor=out_dom_j,
            dominant_sign=out_dom_s,
            stage2_evaluated_now_count=s2_now_total,
            extra_audit_evaluated_now_count=extra_now_total,
            scout_blocks_completed_now=blks_now_total,
            retrospective_updates=retro_updates,
        )

    def _evaluate_accumulated_block(
        self,
        *,
        e_m: int,
        is_full_block: bool,
        rt_r2_val: float,
        rt_aud_val: bool,
        retro_updates: List[RetrospectiveSpanUpdate],
    ) -> Tuple[float, bool, int, int]:
        """Evaluate the currently accumulated scout/silent-audit block `[s_m .. e_m]`."""
        ts = self.ts
        s2 = self.s2
        w_mode = self.wakeup_mode
        alpha_blk = min(0.25, ts.ewma_alpha * float(ts.scout_block_frames))

        s_m = self._blk_start_t
        m_len = self._blk_count
        s2_added = 0
        extra_added = 0

        prim_new = self._total_prim_eval_count - self._prev_blk_prim_count
        self._prev_blk_prim_count = self._total_prim_eval_count

        if w_mode == 'D_budgeted_audit':
            ws_t = max(0, s_m - self._warm_blk)
            extra_cost = sum(
                1
                for u in range(ws_t, e_m + 1)
                if not bool(self._ring_rt_hist_eval[u % self.RETRO_CAP])
            )
            blocked_cnt = sum(
                1
                for u in range(s_m, e_m + 1)
                if bool(self._ring_prim_eval[u % self.RETRO_CAP])
                or bool(self._ring_excl[u % self.RETRO_CAP])
            )
            blocked_frac = float(blocked_cnt) / float(m_len)
            is_elig = (extra_cost > 0) and (blocked_frac <= 0.25)

            zw_mean = self._blk_zewma_sum / float(m_len)
            mean_disp = float(np.linalg.norm(zw_mean) / np.sqrt(float(self.n_features)))
            max_coord = float(np.max(np.abs(zw_mean)))
            susp_w = mean_disp + 0.5 * max_coord

            fire_d = self._extra_allocator.step(
                m_len=m_len,
                priority_val=susp_w,
                extra_cost=extra_cost,
                is_eligible=is_elig,
                deduct_frames=(prim_new if self._deduct_primary else 0),
            )
            if fire_d:
                pk, af, ns2, nex, upd, _, _ = self._run_audit_span_on_ring(
                    s_m, e_m, self._warm_blk, is_full_block, True
                )
                s2_added += ns2
                extra_added += nex
                if is_full_block:
                    rt_r2_val = max(rt_r2_val, pk)
                    rt_aud_val = rt_aud_val or af
                if upd is not None:
                    retro_updates.append(upd)

        elif w_mode == 'E_adaptive_allocator':
            self._cumulative_scout_blocks += 1
            k_dom = int(np.argmax(self._blk_reg_counts))
            delta_bar = self._blk_delta_sum / float(m_len)
            w_m = np.sqrt(float(m_len)) * (s2._sub_op[k_dom] @ delta_bar)
            sc_vec = ts.scout_block_scale_per_regime.get(k_dom, ts.global_scout_block_scale)
            w_norm = w_m / sc_vec

            self._sub_gp = np.maximum(
                0.0, ts.subslack_decay * self._sub_gp + w_norm - ts.subslack_k
            )
            self._sub_gn = np.maximum(
                0.0, ts.subslack_decay * self._sub_gn - w_norm - ts.subslack_k
            )
            pos_b = self._sub_gp.copy()
            neg_b = self._sub_gn.copy()
            g_max = float(max(np.max(pos_b), np.max(neg_b)))
            thr_sub = ts.subslack_thresholds_per_regime.get(
                k_dom, ts.global_subslack_threshold
            )
            pi_m = (
                g_max / (thr_sub + 1e-12)
                if (np.isfinite(thr_sub) and thr_sub > 0.0)
                else 0.0
            )

            w_ew = self._step_ewma_vec(
                w_norm,
                k_dom,
                self._blk_ew_mean,
                self._blk_ew_mad,
                self._blk_ew_exc,
                alpha_blk,
                ts.ewma_clip_sigma,
            )
            ev_raw = float(np.max(np.abs(w_ew))) + 0.5 * (
                float(np.linalg.norm(w_ew)) / np.sqrt(float(self.n_features))
            )
            tau_ev = max(
                ts.scout_evidence_thresholds_per_regime.get(
                    k_dom, ts.global_scout_evidence_threshold
                ),
                1e-6,
            )
            rho_m = ev_raw / tau_ev

            self._ew_sub_gp = np.maximum(
                0.0, ts.subslack_decay * self._ew_sub_gp + w_ew - ts.subslack_k
            )
            self._ew_sub_gn = np.maximum(
                0.0, ts.subslack_decay * self._ew_sub_gn - w_ew - ts.subslack_k
            )
            ew_sub_max = float(max(np.max(self._ew_sub_gp), np.max(self._ew_sub_gn)))
            pi_ew_m = (
                ew_sub_max / (thr_sub + 1e-12)
                if (np.isfinite(thr_sub) and thr_sub > 0.0)
                else 0.0
            )

            z1_frz_vec = (
                np.abs(self._blk_z1_sum / float(m_len))
                * np.sqrt(float(m_len))
                / sc_vec
            )
            whiten_gain_m = max(
                0.0, float(np.max(np.abs(w_norm) - 1.10 * z1_frz_vec)) / 1.6
            )
            sc_val = max(rho_m, 1.35 * pi_ew_m) + whiten_gain_m

            if self.target_total_budget is not None:
                net_acc = max(0.0, float(self.target_total_budget) * float(m_len) - 1.0)
                self._base_bucket = min(self._b_max, self._base_bucket + net_acc)
            else:
                self._base_bucket = min(
                    self._b_max, self._base_bucket + self._scout_rate * float(m_len)
                )
            if self._deduct_primary and prim_new > 0:
                self._base_bucket = max(0.0, self._base_bucket - float(prim_new))

            ws_t = max(0, s_m - self._warm_blk)
            base_cost = sum(
                1
                for u in range(ws_t, e_m + 1)
                if not (
                    bool(self._ring_prim_eval[u % self.RETRO_CAP])
                    or bool(self._ring_base_eval[u % self.RETRO_CAP])
                )
            )
            excl_frac = float(self._blk_excl_count) / float(m_len)
            base_hit = False

            if base_cost > 0 and not (excl_frac > 0.5 and whiten_gain_m < 0.25):
                fill = self._base_bucket / max(self._b_max, 1.0)
                dyn_thr = 1.25 - 0.45 * fill
                if sc_val >= dyn_thr and self._base_bucket >= 0.65 * float(base_cost):
                    base_hit = True
                    for u in range(ws_t, e_m + 1):
                        self._ring_base_eval[u % self.RETRO_CAP] = True
                    self._base_bucket = max(0.0, self._base_bucket - float(base_cost))
                    pk, af, ns2, _, upd, _, _ = self._run_audit_span_on_ring(
                        s_m, e_m, self._warm_blk, is_full_block, False
                    )
                    s2_added += ns2
                    if is_full_block:
                        rt_r2_val = max(rt_r2_val, pk)
                        rt_aud_val = rt_aud_val or af
                    if upd is not None:
                        retro_updates.append(upd)

            extra_cost = sum(
                1
                for u in range(ws_t, e_m + 1)
                if not bool(self._ring_rt_hist_eval[u % self.RETRO_CAP])
            )
            is_extra_elig = (not base_hit) and (extra_cost > 0) and (excl_frac <= 0.25)
            fire_extra = self._extra_allocator.step(
                m_len=m_len,
                priority_val=sc_val,
                extra_cost=extra_cost,
                is_eligible=is_extra_elig,
            )
            if fire_extra:
                pk, af, ns2, nex, upd, _, _ = self._run_audit_span_on_ring(
                    s_m, e_m, self._warm_blk, is_full_block, True
                )
                s2_added += ns2
                extra_added += nex
                if is_full_block:
                    rt_r2_val = max(rt_r2_val, pk)
                    rt_aud_val = rt_aud_val or af
                if upd is not None:
                    retro_updates.append(upd)

            cur_blk_info = {
                's_m': s_m,
                'e_m': e_m,
                'pi_val': float(pi_m),
                'prev_pi_val': (
                    float(self._prev_blk_info['pi_val'])
                    if self._prev_blk_info is not None
                    else 0.0
                ),
                'pos_b': pos_b,
                'neg_b': neg_b,
                'confirmed': False,
            }
            if self._prev_blk_info is not None:
                rt_r2_val, rt_aud_val = self._confirm_subslack_on_ring(
                    self._prev_blk_info,
                    e_m,
                    rt_r2_val,
                    rt_aud_val,
                    retro_updates,
                    allow_realtime=is_full_block,
                )
            rt_r2_val, rt_aud_val = self._confirm_subslack_on_ring(
                cur_blk_info,
                e_m,
                rt_r2_val,
                rt_aud_val,
                retro_updates,
                allow_realtime=is_full_block,
            )
            self._prev_blk_info = cur_blk_info

        # Reset partial block accumulators
        self._blk_count = 0
        self._blk_delta_sum.fill(0.0)
        self._blk_z1_sum.fill(0.0)
        self._blk_zewma_sum.fill(0.0)
        self._blk_reg_counts.fill(0)
        self._blk_excl_count = 0
        return rt_r2_val, rt_aud_val, s2_added, extra_added

    def flush_partial_block(self) -> List[RetrospectiveSpanUpdate]:
        """Optionally flush trailing `< L_blk` partial scout block at finite stream end (`>= 4` frames).

        Leaves all already-emitted real-time outputs (`realtime_*`) untouched (`allow_realtime=False`),
        while completing retrospective Stage-2 evaluation to match batch `score_series` on `N % L >= 4`.
        """
        if self.wakeup_mode not in ('D_budgeted_audit', 'E_adaptive_allocator'):
            return []
        if self._blk_count <= 0:
            return []
        if self._blk_count < 4 and self._blk_start_t > 0:
            return []
        retro_updates: List[RetrospectiveSpanUpdate] = []
        e_m = self._next_valid_t - 1
        self._evaluate_accumulated_block(
            e_m=e_m,
            is_full_block=False,
            rt_r2_val=0.0,
            rt_aud_val=False,
            retro_updates=retro_updates,
        )
        return retro_updates

    def _set_excl_bit(self, t_idx: int, val: bool) -> None:
        if not hasattr(self, '_ring_excl'):
            self._ring_excl = np.zeros(self.RETRO_CAP, dtype=bool)
        self._ring_excl[t_idx % self.RETRO_CAP] = val

    def _confirm_subslack_on_ring(
        self,
        blk_info: Dict[str, object],
        decision_clock: int,
        rt_r2_val: float,
        rt_aud_val: bool,
        retro_updates: List[RetrospectiveSpanUpdate],
        allow_realtime: bool = True,
    ) -> Tuple[float, bool]:
        if bool(blk_info['confirmed']):
            return rt_r2_val, rt_aud_val
        pi_val = float(blk_info['pi_val'])
        if pi_val < 1.0:
            return rt_r2_val, rt_aud_val
        sb = int(blk_info['s_m'])
        eb = int(blk_info['e_m'])
        if decision_clock - sb >= self.RETRO_CAP - 1:
            return rt_r2_val, rt_aud_val

        ev_list = [
            u for u in range(sb, eb + 1) if bool(self._ring_rt_hist_eval[u % self.RETRO_CAP])
        ]
        if not ev_list:
            return rt_r2_val, rt_aud_val
        r2_peak = max(
            float(self._ring_rt_hist_r2[u % self.RETRO_CAP]) for u in range(sb, eb + 1)
        )
        two_blk = (float(blk_info['prev_pi_val']) >= 1.0) and (pi_val >= 1.15)
        if r2_peak >= 0.42 or (two_blk and r2_peak >= 0.22) or pi_val >= 1.45:
            blk_info['confirmed'] = True
            p_b = blk_info['pos_b']
            n_b = blk_info['neg_b']
            jp = int(np.argmax(p_b))
            jn = int(np.argmax(n_b))
            if float(p_b[jp]) >= float(n_b[jn]):
                bj, bsgn = jp, 1
            else:
                bj, bsgn = jn, -1
            blk_info['dom_j'], blk_info['dom_s'] = bj, bsgn

            sub_flags = np.zeros(eb - sb + 1, dtype=bool)
            for u in ev_list:
                sl = u % self.RETRO_CAP
                self._ring_r2_retro[sl] = max(self._ring_r2_retro[sl], pi_val)
                self._ring_rt_hist_r2[sl] = max(self._ring_rt_hist_r2[sl], pi_val)
                if float(self._ring_s1_raw[sl]) <= 1e-12:
                    self._ring_dom_j[sl] = bj
                    self._ring_dom_s[sl] = bsgn
                sub_flags[u - sb] = True

            if allow_realtime:
                rt_r2_val = max(rt_r2_val, pi_val)
                if not bool(self._ring_prim_eval[decision_clock % self.RETRO_CAP]):
                    rt_aud_val = True

            retro_updates.append(
                RetrospectiveSpanUpdate(
                    start_valid_index=sb,
                    end_valid_index=eb,
                    decision_valid_index=decision_clock,
                    stage2_ratio_slice=np.array(
                        [self._ring_r2_retro[u % self.RETRO_CAP] for u in range(sb, eb + 1)],
                        dtype=np.float64,
                    ),
                    subslack_flagged_slice=sub_flags,
                    is_extra_audit=False,
                )
            )
        return rt_r2_val, rt_aud_val

    def step_frame(
        self,
        x_t: np.ndarray,
        *,
        regime: Optional[int] = None,
        is_unknown: bool = False,
        external_wakeup: bool = False,
        nonfire_exclude: bool = False,
    ) -> StreamingObserverChunkResult:
        """Convenience single-frame stateful step."""
        reg_arr = None if regime is None else np.array([int(regime)], dtype=np.int32)
        return self.process_chunk(
            np.asarray(x_t, dtype=np.float64)[None, :],
            regimes=reg_arr,
            unknown_mask=np.array([bool(is_unknown)], dtype=bool),
            external_wakeup_mask=np.array([bool(external_wakeup)], dtype=bool),
            nonfire_exclude_mask=np.array([bool(nonfire_exclude)], dtype=bool),
        )

    @property
    def cumulative_valid_frames(self) -> int:
        return int(self._next_valid_t)

    @property
    def cumulative_stage2_active_fraction(self) -> float:
        if self._next_valid_t <= 0:
            return 0.0
        return float(self._cumulative_stage2_eval_frames) / float(self._next_valid_t)

    @property
    def cumulative_coarse_scout_od2_fraction(self) -> float:
        if self._next_valid_t <= 0 or self.wakeup_mode != 'E_adaptive_allocator':
            return 0.0
        # Include 1 pending partial block (>= 4 frames) if queried mid-stream to match batch ceil
        n_b = self._cumulative_scout_blocks + (1 if self._blk_count >= 4 else 0)
        return float(n_b) / float(self._next_valid_t)

    @property
    def cumulative_equivalent_od2_fraction(self) -> float:
        return self.cumulative_stage2_active_fraction + self.cumulative_coarse_scout_od2_fraction

    @property
    def cumulative_extra_audit_fraction(self) -> float:
        if self._next_valid_t <= 0:
            return 0.0
        return float(self._cumulative_extra_audit_frames) / float(self._next_valid_t)

    def get_state(self) -> Dict[str, object]:
        return {
            'next_valid_t': int(self._next_valid_t),
            'min_lookback_t': int(self._min_lookback_t),
            'held_regime': self._held_regime,
            's1_gp': self._s1_gp.copy(),
            's1_gn': self._s1_gn.copy(),
            'frozen_cum_ledger': float(self._frozen_cum_ledger),
            'ewma_mean': self._ewma_mean.copy(),
            'ewma_mad': self._ewma_mad.copy(),
            'ewma_exc': self._ewma_exc.copy(),
            'wake_gp': self._wake_gp.copy(),
            'wake_gn': self._wake_gn.copy(),
            'wake_run': int(self._wake_run),
            'prev_severe_now': bool(self._prev_severe_now),
            'in_severe_r1': bool(self._in_severe_r1),
            'onset_rem': int(self._onset_rem),
            'sustained_r1_count': int(self._sustained_r1_count),
            'prim_active': bool(self._prim_active),
            'prim_active_until': int(self._prim_active_until),
            'prim_gp': self._prim_gp.copy(),
            'prim_gn': self._prim_gn.copy(),
            'n_spans_evaluated': int(self._n_spans_evaluated),
            'ring_t': self._ring_t.copy(),
            'ring_x': self._ring_x.copy(),
            'ring_reg': self._ring_reg.copy(),
            'ring_z2': self._ring_z2.copy(),
            'ring_z2_done': self._ring_z2_done.copy(),
            'ring_prim_eval': self._ring_prim_eval.copy(),
            'ring_base_eval': self._ring_base_eval.copy(),
            'ring_rt_hist_eval': self._ring_rt_hist_eval.copy(),
            'ring_rt_hist_r2': self._ring_rt_hist_r2.copy(),
            'ring_r2_retro': self._ring_r2_retro.copy(),
            'ring_s1_raw': self._ring_s1_raw.copy(),
            'ring_dom_j': self._ring_dom_j.copy(),
            'ring_dom_s': self._ring_dom_s.copy(),
            'ring_excl': (
                self._ring_excl.copy()
                if hasattr(self, '_ring_excl')
                else np.zeros(self.RETRO_CAP, dtype=bool)
            ),
            'total_prim_eval_count': int(self._total_prim_eval_count),
            'prev_blk_prim_count': int(self._prev_blk_prim_count),
            'cumulative_stage2_eval_frames': int(self._cumulative_stage2_eval_frames),
            'cumulative_extra_audit_frames': int(self._cumulative_extra_audit_frames),
            'cumulative_audit_only_frames': int(self._cumulative_audit_only_frames),
            'cumulative_scout_blocks': int(self._cumulative_scout_blocks),
            'blk_start_t': int(self._blk_start_t),
            'blk_count': int(self._blk_count),
            'blk_delta_sum': self._blk_delta_sum.copy(),
            'blk_z1_sum': self._blk_z1_sum.copy(),
            'blk_zewma_sum': self._blk_zewma_sum.copy(),
            'blk_reg_counts': self._blk_reg_counts.copy(),
            'blk_excl_count': int(self._blk_excl_count),
            'sub_gp': self._sub_gp.copy(),
            'sub_gn': self._sub_gn.copy(),
            'blk_ew_mean': self._blk_ew_mean.copy(),
            'blk_ew_mad': self._blk_ew_mad.copy(),
            'blk_ew_exc': self._blk_ew_exc.copy(),
            'ew_sub_gp': self._ew_sub_gp.copy(),
            'ew_sub_gn': self._ew_sub_gn.copy(),
            'prev_blk_info': pickle.loads(pickle.dumps(self._prev_blk_info)),
            'base_bucket': float(self._base_bucket),
            'extra_bucket_val': float(self._extra_allocator.bucket),
            'extra_recent_prios': list(self._extra_allocator.recent_prios),
        }

    def set_state(self, st: Dict[str, object]) -> None:
        self._next_valid_t = int(st['next_valid_t'])
        self._min_lookback_t = int(st['min_lookback_t'])
        self._held_regime = st['held_regime']
        self._s1_gp = np.asarray(st['s1_gp'], dtype=np.float64).copy()
        self._s1_gn = np.asarray(st['s1_gn'], dtype=np.float64).copy()
        self._frozen_cum_ledger = float(st['frozen_cum_ledger'])
        self._ewma_mean = np.asarray(st['ewma_mean'], dtype=np.float64).copy()
        self._ewma_mad = np.asarray(st['ewma_mad'], dtype=np.float64).copy()
        self._ewma_exc = np.asarray(st['ewma_exc'], dtype=np.int32).copy()
        self._wake_gp = np.asarray(st['wake_gp'], dtype=np.float64).copy()
        self._wake_gn = np.asarray(st['wake_gn'], dtype=np.float64).copy()
        self._wake_run = int(st['wake_run'])
        self._prev_severe_now = bool(st['prev_severe_now'])
        self._in_severe_r1 = bool(st['in_severe_r1'])
        self._onset_rem = int(st['onset_rem'])
        self._sustained_r1_count = int(st['sustained_r1_count'])
        self._prim_active = bool(st['prim_active'])
        self._prim_active_until = int(st['prim_active_until'])
        self._prim_gp = np.asarray(st['prim_gp'], dtype=np.float64).copy()
        self._prim_gn = np.asarray(st['prim_gn'], dtype=np.float64).copy()
        self._n_spans_evaluated = int(st['n_spans_evaluated'])
        self._ring_t = np.asarray(st['ring_t'], dtype=np.int64).copy()
        self._ring_x = np.asarray(st['ring_x'], dtype=np.float64).copy()
        self._ring_reg = np.asarray(st['ring_reg'], dtype=np.int32).copy()
        self._ring_z2 = np.asarray(st['ring_z2'], dtype=np.float64).copy()
        self._ring_z2_done = np.asarray(st['ring_z2_done'], dtype=bool).copy()
        self._ring_prim_eval = np.asarray(st['ring_prim_eval'], dtype=bool).copy()
        self._ring_base_eval = np.asarray(st['ring_base_eval'], dtype=bool).copy()
        self._ring_rt_hist_eval = np.asarray(st['ring_rt_hist_eval'], dtype=bool).copy()
        self._ring_rt_hist_r2 = np.asarray(st['ring_rt_hist_r2'], dtype=np.float64).copy()
        self._ring_r2_retro = np.asarray(st['ring_r2_retro'], dtype=np.float64).copy()
        self._ring_s1_raw = np.asarray(st['ring_s1_raw'], dtype=np.float64).copy()
        self._ring_dom_j = np.asarray(st['ring_dom_j'], dtype=np.int32).copy()
        self._ring_dom_s = np.asarray(st['ring_dom_s'], dtype=np.int32).copy()
        self._ring_excl = np.asarray(st['ring_excl'], dtype=bool).copy()
        self._total_prim_eval_count = int(st['total_prim_eval_count'])
        self._prev_blk_prim_count = int(st['prev_blk_prim_count'])
        self._cumulative_stage2_eval_frames = int(st['cumulative_stage2_eval_frames'])
        self._cumulative_extra_audit_frames = int(st['cumulative_extra_audit_frames'])
        self._cumulative_audit_only_frames = int(st['cumulative_audit_only_frames'])
        self._cumulative_scout_blocks = int(st['cumulative_scout_blocks'])
        self._blk_start_t = int(st['blk_start_t'])
        self._blk_count = int(st['blk_count'])
        self._blk_delta_sum = np.asarray(st['blk_delta_sum'], dtype=np.float64).copy()
        self._blk_z1_sum = np.asarray(st['blk_z1_sum'], dtype=np.float64).copy()
        self._blk_zewma_sum = np.asarray(st['blk_zewma_sum'], dtype=np.float64).copy()
        self._blk_reg_counts = np.asarray(st['blk_reg_counts'], dtype=np.int32).copy()
        self._blk_excl_count = int(st['blk_excl_count'])
        self._sub_gp = np.asarray(st['sub_gp'], dtype=np.float64).copy()
        self._sub_gn = np.asarray(st['sub_gn'], dtype=np.float64).copy()
        self._blk_ew_mean = np.asarray(st['blk_ew_mean'], dtype=np.float64).copy()
        self._blk_ew_mad = np.asarray(st['blk_ew_mad'], dtype=np.float64).copy()
        self._blk_ew_exc = np.asarray(st['blk_ew_exc'], dtype=np.int32).copy()
        self._ew_sub_gp = np.asarray(st['ew_sub_gp'], dtype=np.float64).copy()
        self._ew_sub_gn = np.asarray(st['ew_sub_gn'], dtype=np.float64).copy()
        self._prev_blk_info = pickle.loads(pickle.dumps(st['prev_blk_info']))
        self._base_bucket = float(st['base_bucket'])
        self._extra_allocator.bucket = float(st['extra_bucket_val'])
        self._extra_allocator.recent_prios = deque(st['extra_recent_prios'], maxlen=192)

    def state_memory_bytes(self) -> int:
        return _nbytes_nested(self.get_state())


# ---------------------------------------------------------------------------
# 3. Stateful Episode Extraction, Diagnosis & Online Notification Manager
# ---------------------------------------------------------------------------
class StatefulEpisodeLifecycleManager:
    """Bounded-memory O(1)-state streaming episode diagnosis & causal notification manager.

    Maintains:
      - `_diag_ring`: `CausalRegimeRingBuffer` (`clean = (~binary) & (~unknown) & (~ortho_flag)`)
      - `_hold_ring`: `CausalRegimeRingBuffer` (`clean = (~binary) & (~unknown)`)
      - `256`-frame circular context window (for pre-onset `[a - 32 .. a - 1]` and post-close settle)
      - `_open_ep`: incremental O(1)-memory accumulators for the currently active candidate episode
        (bounded `< 40 KB` even if an anomaly episode stays open for 1,000,000+ frames!)
      - `_pending_closed`: closed episodes awaiting `<= 35` frames of post-transition settlement
      - `_active_shift_ticket` and `_active_multi_ticket`: persistent coalescing ticket state

    Reproduces Frozen V5.1 `extract_candidate_episodes` + `diagnose_episodes` +
    `simulate_episode_management(policy_mode='online_causal')` identically across arbitrary
    chunk splits without storing or rescanning full history.
    """

    TAIL_CAP = 256

    def __init__(
        self,
        spatial_diag: SpatialMomentDiagnosis,
        *,
        thresholds_per_regime: Optional[Dict[int, Dict[str, float]]] = None,
        scorer_names: Optional[Sequence[str]] = None,
        window_size: Optional[int] = None,
        delay_echo_horizon: int = 20,
        saddle_frames: int = 3,
        spike_max_len: int = 2,
        common_mode_ratio_cut: float = 0.65,
        gap_tolerance: int = 2,
        spike_hold_frames: int = 2,
        echo_hold_frames: int = 8,
        shift_coalesce_gap: int = 48,
        multi_coalesce_gap: int = 16,
        lookback_X: Optional[np.ndarray] = None,
        lookback_regimes: Optional[np.ndarray] = None,
    ) -> None:
        self.sp = spatial_diag
        self.d = int(spatial_diag.moments.n_features)
        self.K = int(spatial_diag.moments.n_regimes)
        w_s_rec, w_l_rec = spatial_diag.recommended_window_sizes(self.d)
        self.win_sz = int(w_s_rec if window_size is None else window_size)
        self.w_long = int(w_l_rec)

        self.delay_echo_horizon = int(delay_echo_horizon)
        self.saddle_frames = int(saddle_frames)
        self.spike_max_len = int(spike_max_len)
        self.common_mode_ratio_cut = float(common_mode_ratio_cut)
        self.gap_tolerance = int(gap_tolerance)
        self.spike_hold_frames = int(spike_hold_frames)
        self.echo_hold_frames = int(echo_hold_frames)
        self.shift_coalesce_gap = int(shift_coalesce_gap)
        self.multi_coalesce_gap = int(multi_coalesce_gap)

        self.scorer_names = list(scorer_names) if scorer_names is not None else []
        self.thr_per_reg: Dict[int, Dict[str, float]] = (
            {int(k): dict(v) for k, v in thresholds_per_regime.items()}
            if thresholds_per_regime
            else {}
        )

        self.use_ring = (
            spatial_diag.estimator_mode == 'E_regime_ring_multiresolution'
            and spatial_diag.moments is not None
        )
        self._diag_ring: Optional[CausalRegimeRingBuffer] = None
        self._hold_ring: Optional[CausalRegimeRingBuffer] = None
        self._ring_off = 0
        if self.use_ring:
            self._diag_ring = CausalRegimeRingBuffer(
                n_regimes=self.K,
                n_features=self.d,
                short_capacity=self.win_sz,
                long_capacity=self.w_long,
                saddle_frames=spatial_diag.ring_saddle_frames,
            )
            self._hold_ring = CausalRegimeRingBuffer(
                n_regimes=self.K,
                n_features=self.d,
                short_capacity=self.win_sz,
                long_capacity=self.w_long,
                saddle_frames=spatial_diag.ring_saddle_frames,
            )
            if lookback_X is not None and len(lookback_X) > 0:
                Xp = np.asarray(lookback_X, dtype=np.float64)
                rp = (
                    spatial_diag.moments.assign_regimes(Xp)
                    if lookback_regimes is None
                    else np.asarray(lookback_regimes, dtype=np.int32)
                )
                self._ring_off = len(Xp)
                for idx_p in range(len(Xp)):
                    self._diag_ring.update(idx_p, Xp[idx_p], int(rp[idx_p]), True)
                    self._hold_ring.update(idx_p, Xp[idx_p], int(rp[idx_p]), True)

        # Sliding circular tail buffer (`TAIL_CAP = 256`) for pre-onset, gap-bridge & post-close context
        self._tail_t = np.full(self.TAIL_CAP, -1, dtype=np.int64)
        self._tail_X = np.zeros((self.TAIL_CAP, self.d), dtype=np.float64)
        self._tail_reg = np.zeros(self.TAIL_CAP, dtype=np.int32)
        self._tail_unk = np.zeros(self.TAIL_CAP, dtype=bool)
        self._tail_score = np.zeros(self.TAIL_CAP, dtype=np.float64)
        self._tail_margin = np.zeros(self.TAIL_CAP, dtype=np.float64)
        self._tail_ort_ratio = np.zeros(self.TAIL_CAP, dtype=np.float64)
        self._tail_dom_j = np.zeros(self.TAIL_CAP, dtype=np.int32)
        self._tail_dom_s = np.zeros(self.TAIL_CAP, dtype=np.int32)
        self._tail_fired: List[List[str]] = [[] for _ in range(self.TAIL_CAP)]
        self._next_t = 0

        # Active episode & pending post-close diagnosis queue + ticket coalescing state
        self._next_episode_id = 0
        self._open_ep: Optional[Dict[str, object]] = None
        self._pending_closed: List[Dict[str, object]] = []
        self._active_shift_ticket: Optional[Tuple[int, int, int]] = None
        self._active_multi_ticket: Optional[Tuple[int, int]] = None

        # Running summary counters
        self.total_diagnosed_episodes = 0
        self.total_emitted_notifications = 0
        self.total_held_resolved_quietly = 0
        self.total_aggregated_updates = 0

    def _get_tail_frame(self, t_idx: int) -> Tuple[np.ndarray, int, bool]:
        sl = t_idx % self.TAIL_CAP
        if int(self._tail_t[sl]) != t_idx:
            raise RuntimeError(f'tail frame {t_idx} evicted before snapshot')
        return self._tail_X[sl], int(self._tail_reg[sl]), bool(self._tail_unk[sl])

    def _snapshot_hold_window(self, t_end: int, ep_start: int):
        if t_end + 1 < 4:
            return ('trivial_true', None, None)
        ws = max(0, t_end + 1 - self.win_sz)
        X_w = np.stack([self._get_tail_frame(u)[0] for u in range(ws, t_end + 1)], axis=0)
        r_w = np.array(
            [self._get_tail_frame(u)[1] for u in range(ws, t_end + 1)], dtype=np.int32
        )
        rq = None
        if self._hold_ring is not None:
            rq = self._hold_ring.query(
                int(r_w[-1]),
                eval_t=self._ring_off + t_end,
                episode_start=self._ring_off + ep_start,
                moments=self.sp.moments,
            )
        return (X_w, r_w, rq)

    def _eval_hold_snapshot(self, snap) -> bool:
        X_w, r_w, rq = snap
        if isinstance(X_w, str):
            return True
        v = self.sp.diagnose(X_w, regimes=r_w, ring_query=rq)
        return v.outcome != DEVIATION

    def _causal_hold_window_consistent(self, t_end: int, ep_start: int) -> bool:
        return self._eval_hold_snapshot(self._snapshot_hold_window(t_end, ep_start))

    def _open_new_episode(self, a: int) -> Dict[str, object]:
        # Snapshot pre-onset context `[max(0, a - 32) .. a - 1]` so it never depends on TAIL_CAP later!
        pre_lo = max(0, a - max(32, self.win_sz))
        pre_X = (
            np.stack([self._get_tail_frame(u)[0] for u in range(pre_lo, a)], axis=0)
            if pre_lo < a
            else np.empty((0, self.d), dtype=np.float64)
        )
        pre_reg = (
            np.array([self._get_tail_frame(u)[1] for u in range(pre_lo, a)], dtype=np.int32)
            if pre_lo < a
            else np.empty(0, dtype=np.int32)
        )
        pre_unk = (
            np.array([self._get_tail_frame(u)[2] for u in range(pre_lo, a)], dtype=bool)
            if pre_lo < a
            else np.empty(0, dtype=bool)
        )

        # Exact `_find_prev_stable_regime(regimes, unknown, a, lookback=32)`
        prev_stable: Optional[int] = None
        for idx_back in range(len(pre_reg) - 1, max(-1, len(pre_reg) - 33), -1):
            if not bool(pre_unk[idx_back]):
                prev_stable = int(pre_reg[idx_back])
                break
        _, reg_a, _ = self._get_tail_frame(a)
        if prev_stable is None:
            prev_stable = int(pre_reg[-3]) if len(pre_reg) >= 3 else (int(pre_reg[0]) if len(pre_reg) > 0 else reg_a)
        reg_pre = int(pre_reg[-3]) if len(pre_reg) >= 3 else (int(pre_reg[0]) if len(pre_reg) > 0 else reg_a)
        reg_m1 = int(pre_reg[-1]) if len(pre_reg) >= 1 else reg_a
        reg_m2 = int(pre_reg[-2]) if len(pre_reg) >= 2 else None

        onset_is_switch = (reg_a != reg_m1) or (reg_m2 is not None and reg_a != reg_m2)

        ep = {
            'episode_id': self._next_episode_id,
            'a': a,
            'last_active_t': a,
            'pre_lo': pre_lo,
            'pre_X': pre_X,
            'pre_reg': pre_reg,
            'prev_stable': int(prev_stable),
            'reg_pre': int(reg_pre),
            'onset_is_switch': bool(onset_is_switch),
            'n_bin': 0,
            'n_unk': 0,
            'n_both': 0,
            'n_ort': 0,
            'fired_scorers': set(),
            'peak_score': -float('inf'),
            'peak_margin': -float('inf'),
            'best_anchor_score': -float('inf'),
            'best_anchor_t': a,
            'best_anchor_X_win': None,
            'best_anchor_reg_win': None,
            'peak_ort_ratio': -float('inf'),
            'ort_sensor': 0,
            'ort_sign': 0,
            # Bounded onset capture (`a .. a + max_onset_keep - 1`)
            'max_onset_keep': self.saddle_frames + max(self.win_sz, self.w_long) + self.echo_hold_frames + 6,
            'onset_X': [],
            'onset_reg': [],
            'onset_unk': [],
            'onset_n_scorers': [],
            # Incremental post-onset regime histogram (`a .. b` and `a + saddle .. b`)
            'reg_counts_from_a': np.zeros(self.K, dtype=np.int64),
            'reg_counts_from_saddle': np.zeros(self.K, dtype=np.int64),
            # Lazy lightweight causal hold snapshots (diagnosed ONLY if episode stays within hold!)
            'spike_hold_snap_by_dt': {},
            'echo_hold_snap': None,
            'ring_query_cached': None,
        }
        self._next_episode_id += 1
        return ep

    def _accumulate_episode_frame(
        self,
        ep: Dict[str, object],
        t: int,
        x_t: np.ndarray,
        reg_t: int,
        bin_t: bool,
        unk_t: bool,
        score_t: float,
        margin_t: float,
        fired_names_t: List[str],
        ort_flag_t: bool,
        ort_ratio_t: float,
        dom_j_t: int,
        dom_s_t: int,
    ) -> None:
        a = int(ep['a'])
        ep['n_bin'] = int(ep['n_bin']) + int(bin_t)
        ep['n_unk'] = int(ep['n_unk']) + int(unk_t)
        ep['n_both'] = int(ep['n_both']) + int(bin_t and unk_t)
        ep['n_ort'] = int(ep['n_ort']) + int(ort_flag_t)
        ep['fired_scorers'].update(fired_names_t)

        if score_t > float(ep['peak_score']):
            ep['peak_score'] = float(score_t)
        if margin_t > float(ep['peak_margin']):
            ep['peak_margin'] = float(margin_t)

        comb_anchor = float(score_t) + max(float(margin_t), 0.0)
        if comb_anchor > float(ep['best_anchor_score']):
            ep['best_anchor_score'] = comb_anchor
            ep['best_anchor_t'] = t
            # Snapshot `[max(0, t - win_sz + 1) .. t]` in O(1) (`win_sz x d`) right now!
            ws = max(0, t - self.win_sz + 1)
            ep['best_anchor_X_win'] = np.stack(
                [self._get_tail_frame(u)[0] for u in range(ws, t + 1)], axis=0
            )
            ep['best_anchor_reg_win'] = np.array(
                [self._get_tail_frame(u)[1] for u in range(ws, t + 1)], dtype=np.int32
            )

        if ort_ratio_t > float(ep['peak_ort_ratio']):
            ep['peak_ort_ratio'] = float(ort_ratio_t)
            ep['ort_sensor'] = int(dom_j_t)
            ep['ort_sign'] = int(dom_s_t)

        ep['reg_counts_from_a'][reg_t] += 1
        if t >= a + self.saddle_frames:
            ep['reg_counts_from_saddle'][reg_t] += 1

    def _capture_post_onset_context(
        self,
        ep: Dict[str, object],
        t: int,
        x_t: np.ndarray,
        reg_t: int,
        unk_t: bool,
        n_scorers_t: int,
    ) -> None:
        a = int(ep['a'])
        dt = t - a
        if 0 <= dt < int(ep['max_onset_keep']):
            ep['onset_X'].append(x_t.copy())
            ep['onset_reg'].append(int(reg_t))
            ep['onset_unk'].append(bool(unk_t))
            ep['onset_n_scorers'].append(int(n_scorers_t))

        # Capture lightweight causal hold snapshot at exact frame `t` while `_hold_ring` is live at `t`!
        if not bool(ep['onset_is_switch']) and 0 <= dt <= self.spike_hold_frames:
            if (
                int(ep['n_ort']) == 0
                and len(ep['onset_unk']) > 0
                and not bool(ep['onset_unk'][0])
                and int(ep['onset_n_scorers'][0]) <= 1
            ):
                ep['spike_hold_snap_by_dt'][dt] = self._snapshot_hold_window(t, a)
        if bool(ep['onset_is_switch']) and dt == self.echo_hold_frames:
            if int(ep['last_active_t']) <= t:
                ep['echo_hold_snap'] = self._snapshot_hold_window(t, a)

    def _slice_ep_local_window(
        self, ep: Dict[str, object], w_start: int, anchor: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Reconstruct `(X[w_start : anchor + 1], regimes[w_start : anchor + 1])` from bounded snapshots."""
        a = int(ep['a'])
        pre_lo = int(ep['pre_lo'])
        pre_X: np.ndarray = ep['pre_X']
        pre_reg: np.ndarray = ep['pre_reg']
        onset_X: List[np.ndarray] = ep['onset_X']
        onset_reg: List[int] = ep['onset_reg']

        xs = []
        rs = []
        for u in range(w_start, anchor + 1):
            if pre_lo <= u < a:
                xs.append(pre_X[u - pre_lo])
                rs.append(int(pre_reg[u - pre_lo]))
            elif a <= u < a + len(onset_X):
                xs.append(onset_X[u - a])
                rs.append(int(onset_reg[u - a]))
            else:
                xu, ru, _ = self._get_tail_frame(u)
                xs.append(xu)
                rs.append(ru)
        return np.stack(xs, axis=0), np.asarray(rs, dtype=np.int32)

    def _is_episode_ready_to_finalize(
        self, ep: Dict[str, object], cur_t: int, is_flush: bool
    ) -> bool:
        if is_flush:
            return True
        a = int(ep['a'])
        b = int(ep['last_active_t'])
        need_t = max(b + 1, a + self.saddle_frames + 4, a + self.echo_hold_frames)
        # Check if `onset_transition` is already true -> wait for settled `a + saddle + win_sz - 1`
        onset_reg: List[int] = ep['onset_reg']
        pre_reg: np.ndarray = ep['pre_reg']
        if len(onset_reg) > self.saddle_frames:
            reg_onset_post = int(onset_reg[self.saddle_frames])
            win_regs = list(pre_reg[-2:]) + onset_reg[: self.saddle_frames + 1]
            onset_trans = (int(ep['reg_pre']) != reg_onset_post) or (len(set(win_regs)) > 1)
            if onset_trans:
                if self.sp.estimator_mode == 'D_multiresolution' and self.w_long > self.win_sz:
                    need_t = max(need_t, a + self.saddle_frames + self.w_long - 1)
                else:
                    need_t = max(need_t, a + self.saddle_frames + self.win_sz - 1)
        else:
            return False
        return cur_t >= need_t

    def _finalize_closed_episode(
        self, ep: Dict[str, object], stream_last_t: int
    ) -> Tuple[EpisodeDiagnosisRecord, EpisodeLifecycleDecision]:
        a = int(ep['a'])
        b = int(ep['last_active_t'])
        dur = b - a + 1
        n_stream = stream_last_t + 1

        n_bin = int(ep['n_bin'])
        n_unk = int(ep['n_unk'])
        n_both = int(ep['n_both'])
        n_ort = int(ep['n_ort'])

        if n_bin > 0 and n_unk > 0:
            origin = 'binary_and_unknown'
        elif n_unk > 0:
            origin = 'unknown_only'
        elif n_bin > 0:
            origin = 'binary_only'
        else:
            origin = 'ortho_cusum_recovered'

        # Preserve canonical scorer order matching `per_scorer.items()`
        fired_set = ep['fired_scorers']
        fired_scorers = [sn for sn in self.scorer_names if sn in fired_set]
        if not self.scorer_names and fired_set:
            fired_scorers = sorted(fired_set)

        prev_stable = int(ep['prev_stable'])
        reg_pre = int(ep['reg_pre'])
        onset_reg: List[int] = ep['onset_reg']
        pre_reg: np.ndarray = ep['pre_reg']

        onset_settle_dt = min(stream_last_t - a, self.saddle_frames)
        reg_onset_post = int(onset_reg[max(0, onset_settle_dt)])
        settle_idx = min(stream_last_t, max(b + 1, a + self.saddle_frames))
        if settle_idx - a < len(onset_reg):
            reg_post = int(onset_reg[settle_idx - a])
        else:
            reg_post = self._get_tail_frame(settle_idx)[1]

        pre_2 = list(pre_reg[-min(2, len(pre_reg)) :])
        post_s = onset_reg[: min(len(onset_reg), self.saddle_frames + 1)]
        onset_transition = (reg_pre != reg_onset_post) or (len(set(pre_2 + post_s)) > 1)
        raw_transition = onset_transition or (reg_pre != reg_post)

        # Short diagnostic window `[w_start .. anchor]`
        if onset_transition and (a + self.saddle_frames + self.win_sz <= n_stream):
            w_start = a + self.saddle_frames
            anchor = w_start + self.win_sz - 1
            X_win, reg_win = self._slice_ep_local_window(ep, w_start, anchor)
        else:
            best_t = int(ep['best_anchor_t'])
            peak_offset = best_t - a
            anchor = max(
                min(b, a + max(peak_offset, min(dur - 1, self.win_sz - 1))),
                self.win_sz - 1,
            )
            anchor = min(anchor, stream_last_t)
            w_start = max(0, anchor - self.win_sz + 1)
            if anchor == best_t and ep['best_anchor_X_win'] is not None and len(ep['best_anchor_X_win']) == (anchor - w_start + 1):
                X_win = ep['best_anchor_X_win']
                reg_win = ep['best_anchor_reg_win']
            else:
                X_win, reg_win = self._slice_ep_local_window(ep, w_start, anchor)

        # Long coupling window or CausalRegimeRingQuery
        X_long = None
        reg_long = None
        rq = ep.get('ring_query_cached')
        if self._diag_ring is not None and rq is None:
            eval_t = min(stream_last_t, max(b, a + self.saddle_frames + 4))
            post_start = min(eval_t, a + self.saddle_frames) if onset_transition else a
            # Reconstruct exact regime counts over `[post_start .. eval_t]`
            counts_k = (
                ep['reg_counts_from_saddle'].copy()
                if (onset_transition and post_start == a + self.saddle_frames)
                else ep['reg_counts_from_a'].copy()
            )
            if eval_t > b:
                for u in range(max(b + 1, post_start), eval_t + 1):
                    ru = (
                        int(onset_reg[u - a])
                        if (u - a < len(onset_reg))
                        else self._get_tail_frame(u)[1]
                    )
                    counts_k[ru] += 1
            if int(counts_k.sum()) == 0:
                counts_k = ep['reg_counts_from_a'].copy()
            target_k = int(np.argmax(counts_k))
            rq = self._diag_ring.query(
                target_k,
                eval_t=self._ring_off + eval_t,
                episode_start=self._ring_off + a,
                moments=self.sp.moments,
            )
        elif self.sp.estimator_mode == 'D_multiresolution' and self.w_long > self.win_sz:
            if onset_transition and (a + self.saddle_frames + self.w_long <= n_stream):
                ls = a + self.saddle_frames
                le = ls + self.w_long - 1
            else:
                le = min(stream_last_t, max(anchor, self.w_long - 1))
                ls = max(0, le - self.w_long + 1)
            if le - ls + 1 >= self.win_sz:
                X_long, reg_long = self._slice_ep_local_window(ep, ls, le)

        sp_verdict = self.sp.diagnose(
            X_win,
            regimes=reg_win,
            long_window=X_long,
            long_regimes=reg_long,
            ring_query=rq,
            prev_stable_regime=prev_stable,
        )

        # Exact mechanism classification from `episode_triage.py` (lines 333–434)
        disagree = sp_verdict.regime_disagreement
        disagree_type = disagree.disagreement_type if disagree is not None else 'none'
        hijack = bool(
            sp_verdict.regime_hijack_detected
            or disagree_type == 'location_hijack'
            or (
                raw_transition
                and n_unk > self.saddle_frames
                and sp_verdict.covariance_matched_regime == reg_pre
                and disagree_type != 'cross_regime_covariance_mutation'
            )
        )
        has_transition = bool(
            raw_transition
            and not hijack
            and disagree_type != 'cross_regime_covariance_mutation'
        )

        peak_ort = max(0.0, float(ep['peak_ort_ratio']))
        ort_sensor = int(ep['ort_sensor'])
        ort_sign = int(ep['ort_sign'])

        dev_a = set(sp_verdict.deviated_components_a) if sp_verdict.decided else set()
        dev_b = set(sp_verdict.deviated_components_b) if sp_verdict.decided else set()

        has_variance_b = 'variance' in dev_b
        has_variance_a = 'variance' in dev_a
        has_variance = has_variance_b or has_variance_a
        has_coupling = ('coupling' in dev_b) or (('coupling' in dev_a) and not has_variance_b)
        has_location = ('location' in dev_a) or ('location' in dev_b)
        has_temporal = ('temporal' in dev_b) or ('temporal' in dev_a)
        has_chimera = disagree_type in ('cross_regime_covariance_mutation', 'chimera_mismatch')
        cm_ratio = sp_verdict.common_mode_energy_ratio
        sustained_unknown = (n_unk > self.saddle_frames) or (not has_transition and n_unk > 0)

        tags: List[str] = []
        if has_coupling:
            tags.append(COUPLING_CHANGE)
        if has_chimera and COUPLING_CHANGE not in tags:
            tags.append(REGIME_DISAGREEMENT_CHIMERA)
        if has_temporal:
            tags.append(TEMPORAL_DYNAMICS_CHANGE)
        if has_variance:
            tags.append(SENSOR_VARIANCE_OR_SHIFT)
        if (has_location or sustained_unknown) and not has_coupling and not has_variance:
            if cm_ratio >= self.common_mode_ratio_cut:
                tags.append(COMMON_MODE_LOCATION_SHIFT)
            elif SENSOR_VARIANCE_OR_SHIFT not in tags:
                tags.append(SENSOR_VARIANCE_OR_SHIFT)
        if n_ort > 0 and COMMON_MODE_LOCATION_SHIFT not in tags:
            tags.append(DIFFERENTIAL_DRIFT)

        transition_subcause = 'none'
        if has_transition:
            has_struct_dev = has_coupling or has_temporal or has_variance or has_chimera
            if has_struct_dev or sustained_unknown:
                if has_struct_dev and sustained_unknown:
                    transition_subcause = 'structural_moment_and_unknown'
                elif has_struct_dev:
                    transition_subcause = 'structural_moment_only'
                else:
                    transition_subcause = 'sustained_unknown_only'
                tags.insert(0, TRANSITION_PLUS_DEVIATION)
            elif dur <= self.delay_echo_horizon + 6:
                transition_subcause = 'clean_settled_echo'
                tags = [TRANSITION_ECHO]

        if not tags:
            if dur <= self.spike_max_len and n_unk == 0 and len(fired_scorers) <= 1:
                tags.append(ISOLATED_SPIKE)
            else:
                tags.append(UNCLASSIFIED_ALARM)

        primary = tags[0]
        supp_cand = False
        supp_reason = ''
        if primary == TRANSITION_ECHO and len(tags) == 1:
            supp_cand = True
            supp_reason = (
                f'Candidate only (not suppressed): firing duration {dur} across normal '
                f'regime transition ({reg_pre} -> {reg_post}) with settled destination '
                f'window structurally consistent on location, variance, coupling, and 1-lag dynamics.'
            )
        elif primary == ISOLATED_SPIKE and len(tags) == 1:
            supp_cand = True
            supp_reason = (
                f'Candidate only (not suppressed): transient {dur}-frame single-scorer spike '
                f'with unknown=0, no spatial/temporal moment deviation, and no 1^perp CUSUM accumulation.'
            )

        grounds = {
            'origin_channels': {
                'binary_frames': n_bin,
                'unknown_frames': n_unk,
                'both_frames': n_both,
                'ortho_cusum_frames': n_ort,
            },
            'gate1_active_scorers': fired_scorers,
            'regime_context': {
                'prev_stable_regime': prev_stable,
                'regime_pre': reg_pre,
                'regime_post': reg_post,
                'has_regime_transition': has_transition,
                'transition_subcause': transition_subcause,
                'regime_hijack_detected': hijack,
                'covariance_matched_regime': sp_verdict.covariance_matched_regime,
                'disagreement_type': disagree_type,
                'gmm_uncorrected_deviated_b': (
                    disagree.gmm_uncorrected_deviated_b if disagree is not None else []
                ),
                'any_single_regime_consistent': (
                    disagree.any_single_regime_consistent if disagree is not None else True
                ),
            },
            'estimator_context': {
                'estimator_mode': sp_verdict.estimator_mode,
                'short_window_n': sp_verdict.window_n,
                'coupling_window_n': sp_verdict.coupling_window_n,
                'shrinkage_alpha_a': round(sp_verdict.shrinkage_alpha_a, 4),
                'shrinkage_alpha_b': round(sp_verdict.shrinkage_alpha_b, 4),
                'ring_buffer_used': sp_verdict.ring_buffer_used,
                'ring_target_regime': sp_verdict.ring_target_regime,
                'ring_active_frames_n': sp_verdict.ring_active_frames_n,
                'ring_background_frames_n': sp_verdict.ring_background_frames_n,
                'ring_adjacent_lag1_pairs': sp_verdict.ring_adjacent_lag1_pairs,
            },
            'path_a_deviated': sp_verdict.deviated_components_a,
            'path_b_deviated': sp_verdict.deviated_components_b,
            'path_a_z': sp_verdict.path_a_z,
            'path_b_z': sp_verdict.path_b_z,
            'top_location_sensors': sp_verdict.top_location_sensors,
            'top_variance_sensors': sp_verdict.top_variance_sensors,
            'top_coupling_pairs': sp_verdict.top_coupling_pairs,
            'top_temporal_sensors': sp_verdict.top_temporal_sensors,
            'top_temporal_pairs': sp_verdict.top_temporal_pairs,
            'common_mode_energy_ratio': round(cm_ratio, 4),
            'ortho_cusum': {
                'peak_ratio': round(peak_ort, 4),
                'dominant_sensor': ort_sensor,
                'dominant_sign': ort_sign,
            },
        }

        rec = EpisodeDiagnosisRecord(
            episode_id=int(ep['episode_id']),
            start_frame=a,
            end_frame=b,
            duration=dur,
            n_binary_frames=n_bin,
            n_unknown_frames=n_unk,
            n_both_binary_and_unknown=n_both,
            n_ortho_cusum_frames=n_ort,
            primary_channel_origin=origin,
            peak_gate1_score=float(ep['peak_score']),
            peak_unknown_margin=float(ep['peak_margin']),
            active_gate1_scorers=fired_scorers,
            regime_pre=reg_pre,
            regime_post=reg_post,
            has_regime_transition=has_transition,
            regime_hijack_detected=hijack,
            spatial_verdict=sp_verdict,
            peak_ortho_cusum_ratio=peak_ort,
            ortho_dominant_sensor=ort_sensor,
            ortho_dominant_sign=ort_sign,
            primary_mechanism=primary,
            mechanism_tags=tags,
            diagnostic_grounds=grounds,
            suppression_candidate=supp_cand,
            suppression_candidate_reason=supp_reason,
            auto_suppressed=False,
        )

        # Exact `online_causal` lifecycle decision (`episode_triage.py` lines 630–818)
        dec = self._decide_online_causal_lifecycle(rec, ep, stream_last_t)
        self.total_diagnosed_episodes += 1
        if dec.emits_notification:
            self.total_emitted_notifications += 1
        elif dec.action in (ACTION_HOLD_RESOLVED_ECHO, ACTION_HOLD_RESOLVED_SPIKE):
            self.total_held_resolved_quietly += 1
        elif dec.action == ACTION_AGGREGATE_UPDATE:
            self.total_aggregated_updates += 1

        return rec, dec

    def _decide_online_causal_lifecycle(
        self, rec: EpisodeDiagnosisRecord, ep: Dict[str, object], stream_last_t: int
    ) -> EpisodeLifecycleDecision:
        a, b, dur = rec.start_frame, rec.end_frame, rec.duration
        tags = rec.mechanism_tags
        primary = rec.primary_mechanism
        onset_unk: List[bool] = ep['onset_unk']
        onset_n_sc: List[int] = ep['onset_n_scorers']
        onset_is_switch = bool(ep['onset_is_switch'])

        onset_single_spike_like = (
            (not onset_is_switch)
            and (not bool(onset_unk[0]))
            and (int(onset_n_sc[0]) <= 1)
            and (rec.n_ortho_cusum_frames == 0)
        )

        resolved_action: Optional[str] = None
        notify_t = a

        if onset_single_spike_like:
            promoted_early = None
            for dt in range(1, self.spike_hold_frames + 1):
                t_chk = a + dt
                if t_chk > b or dt >= len(onset_unk):
                    break
                if bool(onset_unk[dt]) or int(onset_n_sc[dt]) > 1:
                    promoted_early = t_chk
                    break
            if promoted_early is not None:
                notify_t = promoted_early
            elif dur <= self.spike_hold_frames:
                b_dt = b - a
                snaps = ep['spike_hold_snap_by_dt']
                cons_b = (
                    self._eval_hold_snapshot(snaps[b_dt])
                    if b_dt in snaps
                    else self._causal_hold_window_consistent(b, a)
                )
                if cons_b:
                    resolved_action = ACTION_HOLD_RESOLVED_SPIKE
                else:
                    notify_t = min(b, a + self.spike_hold_frames)
            else:
                notify_t = min(b, a + self.spike_hold_frames)
        elif onset_is_switch:
            t_eval = min(stream_last_t, a + self.echo_hold_frames)
            still_active_after_hold = b > t_eval
            unk_slice = onset_unk[3 : (t_eval - a) + 1] if (t_eval - a) >= 3 else []
            unk_persists = any(unk_slice)
            if (not still_active_after_hold) and (not unk_persists):
                cons_echo = (
                    self._eval_hold_snapshot(ep['echo_hold_snap'])
                    if (t_eval == a + self.echo_hold_frames and ep['echo_hold_snap'] is not None)
                    else self._causal_hold_window_consistent(t_eval, a)
                )
                if cons_echo:
                    resolved_action = ACTION_HOLD_RESOLVED_ECHO
                else:
                    notify_t = min(b, t_eval)
            else:
                notify_t = (
                    min(b, a + min(3, self.echo_hold_frames))
                    if unk_persists
                    else min(b, t_eval)
                )

        if resolved_action is not None:
            return EpisodeLifecycleDecision(
                episode_id=rec.episode_id,
                start_frame=a,
                end_frame=b,
                primary_mechanism=primary,
                policy_mode='online_causal',
                action=resolved_action,
                emits_notification=False,
                attached_to_ticket_id=None,
                notification_frame=None,
                notification_delay_frames=0,
                rationale='online_causal: resolved during hold window without escalation',
            )

        delay = max(0, int(notify_t - a))
        is_multi = (len(tags) >= 2) or (primary == TRANSITION_PLUS_DEVIATION)

        if is_multi:
            if (
                self._active_multi_ticket is not None
                and (a - self._active_multi_ticket[1]) <= self.multi_coalesce_gap
            ):
                t_id = self._active_multi_ticket[0]
                self._active_multi_ticket = (t_id, b)
                return EpisodeLifecycleDecision(
                    episode_id=rec.episode_id,
                    start_frame=a,
                    end_frame=b,
                    primary_mechanism=primary,
                    policy_mode='online_causal',
                    action=ACTION_AGGREGATE_UPDATE,
                    emits_notification=False,
                    attached_to_ticket_id=t_id,
                    notification_frame=None,
                    notification_delay_frames=0,
                    rationale=f'Coalesced into active multi-mechanism incident #{t_id}',
                )
            self._active_multi_ticket = (rec.episode_id, b)
            return EpisodeLifecycleDecision(
                episode_id=rec.episode_id,
                start_frame=a,
                end_frame=b,
                primary_mechanism=primary,
                policy_mode='online_causal',
                action=ACTION_ESCALATE_MULTI,
                emits_notification=True,
                attached_to_ticket_id=rec.episode_id,
                notification_frame=notify_t,
                notification_delay_frames=delay,
                rationale=f'Multi-mechanism coexistence {tags}: high-priority escalation',
            )

        if primary == COMMON_MODE_LOCATION_SHIFT:
            loc_dir = 0
            if rec.spatial_verdict is not None and rec.spatial_verdict.top_location_sensors:
                loc_dir = 1 if rec.spatial_verdict.top_location_sensors[0][1] >= 0 else -1
            if (
                self._active_shift_ticket is not None
                and (a - self._active_shift_ticket[1]) <= self.shift_coalesce_gap
                and (self._active_shift_ticket[2] == loc_dir or loc_dir == 0)
            ):
                t_id = self._active_shift_ticket[0]
                self._active_shift_ticket = (t_id, b, self._active_shift_ticket[2])
                return EpisodeLifecycleDecision(
                    episode_id=rec.episode_id,
                    start_frame=a,
                    end_frame=b,
                    primary_mechanism=primary,
                    policy_mode='online_causal',
                    action=ACTION_AGGREGATE_UPDATE,
                    emits_notification=False,
                    attached_to_ticket_id=t_id,
                    notification_frame=None,
                    notification_delay_frames=0,
                    rationale=f'Aggregated into sustained location-shift ticket #{t_id}',
                )
            self._active_shift_ticket = (rec.episode_id, b, loc_dir)
            return EpisodeLifecycleDecision(
                episode_id=rec.episode_id,
                start_frame=a,
                end_frame=b,
                primary_mechanism=primary,
                policy_mode='online_causal',
                action=ACTION_AGGREGATE_SHIFT_PRIMARY,
                emits_notification=True,
                attached_to_ticket_id=rec.episode_id,
                notification_frame=notify_t,
                notification_delay_frames=delay,
                rationale='Primary notification for sustained common-mode location shift',
            )

        if primary in (COUPLING_CHANGE, REGIME_DISAGREEMENT_CHIMERA):
            return EpisodeLifecycleDecision(
                episode_id=rec.episode_id,
                start_frame=a,
                end_frame=b,
                primary_mechanism=primary,
                policy_mode='online_causal',
                action=ACTION_PROMOTE_COUPLING,
                emits_notification=True,
                attached_to_ticket_id=rec.episode_id,
                notification_frame=notify_t,
                notification_delay_frames=delay,
                rationale='Spatial coupling departure promoted with Path B pair localization',
            )

        if primary == TEMPORAL_DYNAMICS_CHANGE:
            return EpisodeLifecycleDecision(
                episode_id=rec.episode_id,
                start_frame=a,
                end_frame=b,
                primary_mechanism=primary,
                policy_mode='online_causal',
                action=ACTION_PROMOTE_TEMPORAL,
                emits_notification=True,
                attached_to_ticket_id=rec.episode_id,
                notification_frame=notify_t,
                notification_delay_frames=delay,
                rationale='1-lag temporal roughness/lead-lag departure promoted',
            )

        return EpisodeLifecycleDecision(
            episode_id=rec.episode_id,
            start_frame=a,
            end_frame=b,
            primary_mechanism=primary,
            policy_mode='online_causal',
            action=ACTION_PROMOTE_SINGLE,
            emits_notification=True,
            attached_to_ticket_id=rec.episode_id,
            notification_frame=notify_t,
            notification_delay_frames=delay,
            rationale=f'Promoted single-mechanism episode ({primary})',
        )

    def step_frame(
        self,
        x_std: np.ndarray,
        *,
        regime: int,
        binary: bool,
        unknown: bool,
        score: float,
        severity_margin: float,
        per_scorer_raw: Optional[Dict[str, float]] = None,
        ortho_flagged: bool,
        ortho_ratio: float,
        ortho_dom_sensor: int,
        ortho_dom_sign: int,
        fired_names_override: Optional[List[str]] = None,
    ) -> Tuple[bool, bool, List[EpisodeDiagnosisRecord], List[EpisodeLifecycleDecision]]:
        """Ingest one valid frame into causal rings & stateful episode/notification lifecycle."""
        t = self._next_t
        self._next_t += 1

        if fired_names_override is not None:
            fired_names = fired_names_override
            n_scorers_t = len(fired_names) if self.thr_per_reg else int(binary)
        else:
            fired_names = []
            if per_scorer_raw and self.thr_per_reg:
                rk = self.thr_per_reg.get(int(regime), {})
                for sn, val in per_scorer_raw.items():
                    if float(val) >= rk.get(sn, float('inf')):
                        fired_names.append(sn)
            n_scorers_t = len(fired_names) if (per_scorer_raw and self.thr_per_reg) else int(binary)

        sl = t % self.TAIL_CAP
        self._tail_t[sl] = t
        self._tail_X[sl] = x_std
        self._tail_reg[sl] = int(regime)
        self._tail_unk[sl] = bool(unknown)
        self._tail_score[sl] = float(score)
        self._tail_margin[sl] = float(severity_margin)
        self._tail_ort_ratio[sl] = float(ortho_ratio)
        self._tail_dom_j[sl] = int(ortho_dom_sensor)
        self._tail_dom_s[sl] = int(ortho_dom_sign)
        self._tail_fired[sl] = list(fired_names)

        clean_diag = (not binary) and (not unknown) and (not ortho_flagged)
        clean_hold = (not binary) and (not unknown)
        if self._diag_ring is not None:
            self._diag_ring.update(
                self._ring_off + t, x_std, int(regime), is_clean_background=clean_diag
            )
        if self._hold_ring is not None:
            self._hold_ring.update(
                self._ring_off + t, x_std, int(regime), is_clean_background=clean_hold
            )

        # Feed post-onset context (`onset_X`, hold consistency checks, ring query cache)
        # to any pending closed episodes AND currently open episode
        for p_ep in self._pending_closed:
            self._capture_post_onset_context(p_ep, t, x_std, int(regime), bool(unknown), n_scorers_t)
            a_p, b_p = int(p_ep['a']), int(p_ep['last_active_t'])
            eval_tp = max(b_p, a_p + self.saddle_frames + 4)
            if self._diag_ring is not None and p_ep['ring_query_cached'] is None and t >= eval_tp:
                # Cache ring query right at `eval_tp` before future frames can evict it!
                p_ep['ring_query_cached'] = self._build_cached_ring_query(p_ep, eval_tp)

        active_now = bool(binary or unknown or ortho_flagged)
        if self._open_ep is not None:
            last_act = int(self._open_ep['last_active_t'])
            if active_now:
                # Extend open episode across any `<= gap_tolerance` inactive frames (`last_act+1 .. t-1`)
                if t > last_act + 1:
                    for gap_u in range(last_act + 1, t):
                        xu, ru, uu = self._get_tail_frame(gap_u)
                        sl_g = gap_u % self.TAIL_CAP
                        self._accumulate_episode_frame(
                            self._open_ep,
                            gap_u,
                            xu,
                            ru,
                            False,
                            uu,
                            float(self._tail_score[sl_g]),
                            float(self._tail_margin[sl_g]),
                            self._tail_fired[sl_g],
                            False,
                            float(self._tail_ort_ratio[sl_g]),
                            int(self._tail_dom_j[sl_g]),
                            int(self._tail_dom_s[sl_g]),
                        )
                self._open_ep['last_active_t'] = t
                self._capture_post_onset_context(
                    self._open_ep, t, x_std, int(regime), bool(unknown), n_scorers_t
                )
                self._accumulate_episode_frame(
                    self._open_ep,
                    t,
                    x_std,
                    int(regime),
                    bool(binary),
                    bool(unknown),
                    float(score),
                    float(severity_margin),
                    fired_names,
                    bool(ortho_flagged),
                    float(ortho_ratio),
                    int(ortho_dom_sensor),
                    int(ortho_dom_sign),
                )
            else:
                self._capture_post_onset_context(
                    self._open_ep, t, x_std, int(regime), bool(unknown), n_scorers_t
                )
                if (t - last_act) > self.gap_tolerance:
                    # Episode `[a, last_act]` is causally closed!
                    closed_ep = self._open_ep
                    self._open_ep = None
                    eval_tc = max(last_act, int(closed_ep['a']) + self.saddle_frames + 4)
                    if self._diag_ring is not None and t >= eval_tc:
                        closed_ep['ring_query_cached'] = self._build_cached_ring_query(
                            closed_ep, eval_tc
                        )
                    self._pending_closed.append(closed_ep)
        elif active_now:
            self._open_ep = self._open_new_episode(t)
            self._capture_post_onset_context(
                self._open_ep, t, x_std, int(regime), bool(unknown), n_scorers_t
            )
            self._accumulate_episode_frame(
                self._open_ep,
                t,
                x_std,
                int(regime),
                bool(binary),
                bool(unknown),
                float(score),
                float(severity_margin),
                fired_names,
                bool(ortho_flagged),
                float(ortho_ratio),
                int(ortho_dom_sensor),
                int(ortho_dom_sign),
            )

        # Finalize any pending closed episodes whose causal settlement horizon has arrived
        out_recs: List[EpisodeDiagnosisRecord] = []
        out_decs: List[EpisodeLifecycleDecision] = []
        while self._pending_closed and self._is_episode_ready_to_finalize(
            self._pending_closed[0], t, is_flush=False
        ):
            ep_done = self._pending_closed.pop(0)
            r_done, d_done = self._finalize_closed_episode(ep_done, stream_last_t=t)
            out_recs.append(r_done)
            out_decs.append(d_done)

        in_ep = self._open_ep is not None
        in_hold = False
        if self._open_ep is not None:
            a_cur = int(self._open_ep['a'])
            hold_lim = (
                self.echo_hold_frames
                if bool(self._open_ep['onset_is_switch'])
                else self.spike_hold_frames
            )
            if (t - a_cur) <= hold_lim:
                in_hold = True

        return in_ep, in_hold, out_recs, out_decs

    def _build_cached_ring_query(self, ep: Dict[str, object], eval_t: int):
        if self._diag_ring is None:
            return None
        a = int(ep['a'])
        b = int(ep['last_active_t'])
        onset_reg: List[int] = ep['onset_reg']
        pre_reg: np.ndarray = ep['pre_reg']
        reg_pre = int(ep['reg_pre'])
        onset_settle_dt = min(eval_t - a, self.saddle_frames)
        reg_onset_post = int(onset_reg[max(0, min(len(onset_reg) - 1, onset_settle_dt))])
        pre_2 = list(pre_reg[-min(2, len(pre_reg)) :])
        post_s = onset_reg[: min(len(onset_reg), self.saddle_frames + 1)]
        onset_transition = (reg_pre != reg_onset_post) or (len(set(pre_2 + post_s)) > 1)

        post_start = min(eval_t, a + self.saddle_frames) if onset_transition else a
        counts_k = (
            ep['reg_counts_from_saddle'].copy()
            if (onset_transition and post_start == a + self.saddle_frames)
            else ep['reg_counts_from_a'].copy()
        )
        if eval_t > b:
            for u in range(max(b + 1, post_start), eval_t + 1):
                ru = (
                    int(onset_reg[u - a])
                    if (u - a < len(onset_reg))
                    else self._get_tail_frame(u)[1]
                )
                counts_k[ru] += 1
        if int(counts_k.sum()) == 0:
            counts_k = ep['reg_counts_from_a'].copy()
        target_k = int(np.argmax(counts_k))
        return self._diag_ring.query(
            target_k,
            eval_t=self._ring_off + eval_t,
            episode_start=self._ring_off + a,
            moments=self.sp.moments,
        )

    def flush(self) -> Tuple[List[EpisodeDiagnosisRecord], List[EpisodeLifecycleDecision]]:
        """Flush any open/pending episodes at stream end (for finite-stream batch equivalence)."""
        if self._next_t <= 0:
            return [], []
        last_t = self._next_t - 1
        if self._open_ep is not None:
            self._pending_closed.append(self._open_ep)
            self._open_ep = None
        out_recs: List[EpisodeDiagnosisRecord] = []
        out_decs: List[EpisodeLifecycleDecision] = []
        while self._pending_closed:
            ep_done = self._pending_closed.pop(0)
            r_done, d_done = self._finalize_closed_episode(ep_done, stream_last_t=last_t)
            out_recs.append(r_done)
            out_decs.append(d_done)
        return out_recs, out_decs

    def get_state(self) -> Dict[str, object]:
        return {
            'diag_ring': pickle.dumps(self._diag_ring),
            'hold_ring': pickle.dumps(self._hold_ring),
            'ring_off': int(self._ring_off),
            'tail_t': self._tail_t.copy(),
            'tail_X': self._tail_X.copy(),
            'tail_reg': self._tail_reg.copy(),
            'tail_unk': self._tail_unk.copy(),
            'tail_score': self._tail_score.copy(),
            'tail_margin': self._tail_margin.copy(),
            'tail_ort_ratio': self._tail_ort_ratio.copy(),
            'tail_dom_j': self._tail_dom_j.copy(),
            'tail_dom_s': self._tail_dom_s.copy(),
            'tail_fired': [list(x) for x in self._tail_fired],
            'next_t': int(self._next_t),
            'next_episode_id': int(self._next_episode_id),
            'open_ep': pickle.dumps(self._open_ep),
            'pending_closed': pickle.dumps(self._pending_closed),
            'active_shift_ticket': self._active_shift_ticket,
            'active_multi_ticket': self._active_multi_ticket,
            'total_diagnosed_episodes': int(self.total_diagnosed_episodes),
            'total_emitted_notifications': int(self.total_emitted_notifications),
            'total_held_resolved_quietly': int(self.total_held_resolved_quietly),
            'total_aggregated_updates': int(self.total_aggregated_updates),
        }

    def set_state(self, st: Dict[str, object]) -> None:
        self._diag_ring = pickle.loads(st['diag_ring'])
        self._hold_ring = pickle.loads(st['hold_ring'])
        self._ring_off = int(st['ring_off'])
        self._tail_t = np.asarray(st['tail_t'], dtype=np.int64).copy()
        self._tail_X = np.asarray(st['tail_X'], dtype=np.float64).copy()
        self._tail_reg = np.asarray(st['tail_reg'], dtype=np.int32).copy()
        self._tail_unk = np.asarray(st['tail_unk'], dtype=bool).copy()
        self._tail_score = np.asarray(st['tail_score'], dtype=np.float64).copy()
        self._tail_margin = np.asarray(st['tail_margin'], dtype=np.float64).copy()
        self._tail_ort_ratio = np.asarray(st['tail_ort_ratio'], dtype=np.float64).copy()
        self._tail_dom_j = np.asarray(st['tail_dom_j'], dtype=np.int32).copy()
        self._tail_dom_s = np.asarray(st['tail_dom_s'], dtype=np.int32).copy()
        self._tail_fired = [list(x) for x in st['tail_fired']]
        self._next_t = int(st['next_t'])
        self._next_episode_id = int(st['next_episode_id'])
        self._open_ep = pickle.loads(st['open_ep'])
        self._pending_closed = pickle.loads(st['pending_closed'])
        self._active_shift_ticket = st['active_shift_ticket']
        self._active_multi_ticket = st['active_multi_ticket']
        self.total_diagnosed_episodes = int(st['total_diagnosed_episodes'])
        self.total_emitted_notifications = int(st['total_emitted_notifications'])
        self.total_held_resolved_quietly = int(st['total_held_resolved_quietly'])
        self.total_aggregated_updates = int(st['total_aggregated_updates'])

    def state_memory_bytes(self) -> int:
        return (
            int(self._tail_t.nbytes)
            + int(self._tail_X.nbytes)
            + int(self._tail_reg.nbytes)
            + int(self._tail_unk.nbytes)
            + int(self._tail_score.nbytes)
            + int(self._tail_margin.nbytes)
            + int(self._tail_ort_ratio.nbytes)
            + int(self._tail_dom_j.nbytes)
            + int(self._tail_dom_s.nbytes)
            + _nbytes_nested(self._tail_fired)
            + _nbytes_nested(self._diag_ring)
            + _nbytes_nested(self._hold_ring)
            + _nbytes_nested(self._open_ep)
            + _nbytes_nested(self._pending_closed)
        )


# ---------------------------------------------------------------------------
# 4. Full End-to-End Plant Monitoring Streaming Engine (`NSADStreamingEngine`)
# ---------------------------------------------------------------------------
class NSADStreamingEngine:
    """Full End-to-End V5.2 Stateful Streaming Engine for Industrial Equipment Monitoring.

    Integrates:
      1. Operational Input & Reference Health Guard:
         - Missing data (`NaN` / `Inf` / dimension mismatch) -> `UNOBSERVABLE_MISSING_VALUE`
         - Communication loss (`dt > comm_loss_timeout` or frame ID gap) -> `COMM_LOSS_GAP`
         - Duplicate sequence ID / timestamp -> `REJECTED_DUPLICATE_INPUT`
         - Out-of-order sequence ID / timestamp -> `REJECTED_OUT_OF_ORDER`
         - Thin / unfitted reference -> `REFERENCE_INSUFFICIENT_HOLD`
         **Never converts any unobservable or held state into a normal judgment.**
      2. `StatefulGate1Engine` (Frozen Gate 1, 6 scorers + GMM + unknown floor)
      3. `StatefulTwoStageCUSUM` (`E_adaptive_allocator` / `D_budgeted_audit` / `A..C`)
      4. `StatefulEpisodeLifecycleManager` (`CausalRegimeRingBuffer` + `SpatialMomentDiagnosis`
         + `online_causal` hold/coalesce/escalate lifecycle), plus optional 56-frame-matured
         retrospective V5.1 batch-equivalence channel.
      5. Self-contained SHA256-verified checkpoint save/restore across process restarts.
    """

    RETRO_MATURATION_LAG = 56

    def __init__(
        self,
        g1_model: object,
        ts_model: TwoStageOrthoCUSUM,
        spatial_diag: SpatialMomentDiagnosis,
        *,
        wakeup_mode: str = 'E_adaptive_allocator',
        extra_silent_audit_budget: float = 0.02,
        target_total_budget: Optional[float] = None,
        gate2_mu: Optional[np.ndarray] = None,
        gate2_sd: Optional[np.ndarray] = None,
        feature_names: Optional[Sequence[str]] = None,
        gate1_lookback_norm: Optional[np.ndarray] = None,
        cusum_lookback_X: Optional[np.ndarray] = None,
        cusum_lookback_regimes: Optional[np.ndarray] = None,
        ring_lookback_X: Optional[np.ndarray] = None,
        ring_lookback_regimes: Optional[np.ndarray] = None,
        nonfire_exclude_gate1_binary: bool = True,
        pass_unknown_to_cusum: bool = True,
        enable_retrospective_v51_triage: bool = True,
        expected_sampling_interval: float = 1.0,
        comm_loss_gap_multiplier: float = 3.5,
        saddle_frames: int = 3,
        spike_hold_frames: int = 2,
        echo_hold_frames: int = 8,
    ) -> None:
        if not (0 <= int(self.RETRO_MATURATION_LAG) < int(StatefulTwoStageCUSUM.RETRO_CAP)):
            raise ValueError(
                f'RETRO_MATURATION_LAG ({self.RETRO_MATURATION_LAG}) must satisfy '
                f'0 <= lag < RETRO_CAP ({StatefulTwoStageCUSUM.RETRO_CAP})'
            )

        self._init_kwargs = {
            'wakeup_mode': str(wakeup_mode),
            'extra_silent_audit_budget': float(extra_silent_audit_budget),
            'target_total_budget': target_total_budget,
            'nonfire_exclude_gate1_binary': bool(nonfire_exclude_gate1_binary),
            'pass_unknown_to_cusum': bool(pass_unknown_to_cusum),
            'enable_retrospective_v51_triage': bool(enable_retrospective_v51_triage),
            'expected_sampling_interval': float(expected_sampling_interval),
            'comm_loss_gap_multiplier': float(comm_loss_gap_multiplier),
            'saddle_frames': int(saddle_frames),
            'spike_hold_frames': int(spike_hold_frames),
            'echo_hold_frames': int(echo_hold_frames),
        }
        self._raw_models = (g1_model, ts_model, spatial_diag)

        self.gate1 = StatefulGate1Engine(g1_model, lookback_norm=gate1_lookback_norm)
        self.n_features = self.gate1.n_features

        # Validate feature dimensionality consistency across Gate 1, CUSUM, Spatial, and feature_names
        ts_d = (
            int(ts_model.stage1_aligned.moments.n_features)
            if getattr(ts_model, 'stage1_aligned', None) is not None
            and getattr(ts_model.stage1_aligned, 'moments', None) is not None
            else self.n_features
        )
        sp_d = (
            int(spatial_diag.moments.n_features)
            if getattr(spatial_diag, 'moments', None) is not None
            else self.n_features
        )
        if ts_d != self.n_features or sp_d != self.n_features:
            raise CheckpointIdentityError(
                f'Model feature_count mismatch: Gate 1 has {self.n_features} features, '
                f'CUSUM has {ts_d}, SpatialMomentDiagnosis has {sp_d}'
            )

        raw_fnames = feature_names
        if raw_fnames is None:
            raw_fnames = getattr(g1_model, 'feature_names', None)
        if raw_fnames is None:
            raw_fnames = getattr(self.gate1.det, 'feature_names', None)
        if raw_fnames is not None:
            fn_tuple = tuple(str(x) for x in raw_fnames)
            if len(fn_tuple) != self.n_features:
                raise CheckpointIdentityError(
                    f'feature_names length ({len(fn_tuple)}) != n_features ({self.n_features})'
                )
            if len(set(fn_tuple)) != len(fn_tuple):
                raise ValueError('feature_names must contain distinct sensor/feature identifiers')
            self.feature_names: Optional[Tuple[str, ...]] = fn_tuple
        else:
            self.feature_names = None

        self.gate2_mu = (
            self.gate1.clean_mu.copy()
            if gate2_mu is None
            else np.asarray(gate2_mu, dtype=np.float64).copy()
        )
        self.gate2_sd = (
            self.gate1.clean_sd.copy()
            if gate2_sd is None
            else np.asarray(gate2_sd, dtype=np.float64).copy()
        )
        if self.gate2_mu.shape != (self.n_features,) or self.gate2_sd.shape != (self.n_features,):
            raise CheckpointIdentityError(
                f'gate2_mu/gate2_sd shapes ({self.gate2_mu.shape}, {self.gate2_sd.shape}) '
                f'mismatch n_features ({self.n_features},)'
            )
        self.inv_gate2_sd = 1.0 / np.where(np.abs(self.gate2_sd) <= 1e-12, 1.0, self.gate2_sd)

        self.cusum = StatefulTwoStageCUSUM(
            ts_model,
            wakeup_mode=wakeup_mode,
            target_total_budget=target_total_budget,
            extra_silent_audit_budget=extra_silent_audit_budget,
            lookback_prefix=cusum_lookback_X,
            lookback_regimes=cusum_lookback_regimes,
        )

        # Reference sufficiency check across Gate 1 & SpatialMomentDiagnosis
        sp_n_ref = int(getattr(spatial_diag, '_n_ref', 0))
        sp_min_ref = int(getattr(spatial_diag, 'min_reference_windows', 30))
        sp_ok = (getattr(spatial_diag, 'moments', None) is not None) and (sp_n_ref >= sp_min_ref)
        self.reference_sufficient = bool(self.gate1.reference_sufficient and sp_ok)
        self.reference_hold_reason = (
            ''
            if self.reference_sufficient
            else (
                'Gate 1 reference insufficient'
                if not self.gate1.reference_sufficient
                else f'SpatialMomentDiagnosis reference windows ({sp_n_ref}) below min_reference_windows ({sp_min_ref}) (HOLD)'
            )
        )

        thr_per_reg = {
            int(k): dict(v) for k, v in self.gate1.det.thresholds_per_regime.items()
        }
        self.lifecycle_realtime = StatefulEpisodeLifecycleManager(
            spatial_diag,
            thresholds_per_regime=thr_per_reg,
            scorer_names=self.gate1.scorer_names,
            saddle_frames=saddle_frames,
            spike_hold_frames=spike_hold_frames,
            echo_hold_frames=echo_hold_frames,
            lookback_X=ring_lookback_X,
            lookback_regimes=ring_lookback_regimes,
        )

        self.enable_retrospective_v51_triage = bool(enable_retrospective_v51_triage)
        self.lifecycle_retro_v51: Optional[StatefulEpisodeLifecycleManager] = None
        self._retro_maturation_queue: deque = deque()
        if self.enable_retrospective_v51_triage:
            self.lifecycle_retro_v51 = StatefulEpisodeLifecycleManager(
                spatial_diag,
                thresholds_per_regime=thr_per_reg,
                scorer_names=self.gate1.scorer_names,
                saddle_frames=saddle_frames,
                spike_hold_frames=spike_hold_frames,
                echo_hold_frames=echo_hold_frames,
                lookback_X=ring_lookback_X,
                lookback_regimes=ring_lookback_regimes,
            )

        self.nonfire_exclude_gate1_binary = bool(nonfire_exclude_gate1_binary)
        self.pass_unknown_to_cusum = bool(pass_unknown_to_cusum)
        self.expected_dt = max(1e-9, float(expected_sampling_interval))
        self.comm_loss_dt_threshold = float(comm_loss_gap_multiplier) * self.expected_dt

        # Sequence / timestamp watermarks & operational counters
        self._last_frame_id: Optional[int] = None
        self._last_timestamp: Optional[float] = None
        self._auto_seq_counter: int = 0
        self.op_counts: Dict[str, int] = {st: 0 for st in OPERATIONAL_STATUSES}
        self.n_comm_loss_events: int = 0

    def notify_comm_loss(
        self, current_timestamp: float, reason: str = 'heartbeat_timeout'
    ) -> Dict[str, object]:
        """Explicitly record a communication outage event without fabricating normal frames."""
        dt = (
            float(current_timestamp - self._last_timestamp)
            if self._last_timestamp is not None
            else float('nan')
        )
        self.op_counts[OP_COMM_LOSS_GAP] += 1
        self.n_comm_loss_events += 1
        return {
            'operational_status': OP_COMM_LOSS_GAP,
            'is_observable': False,
            'normal_confirmed': False,
            'last_valid_timestamp': self._last_timestamp,
            'current_timestamp': float(current_timestamp),
            'outage_duration': dt,
            'reason': reason,
        }

    def process_chunk(
        self,
        X_raw: np.ndarray,
        *,
        frame_ids: Optional[Sequence[int]] = None,
        timestamps: Optional[Sequence[float]] = None,
    ) -> StreamingEngineChunkResult:
        """Ingest `(m, d)` raw sensor frames statefully with full operational validation."""
        arr = np.asarray(X_raw, dtype=np.float64)
        if arr.ndim == 1:
            if arr.size == self.n_features:
                arr = arr[None, :]
            else:
                arr = arr.reshape(1, -1)
        m, d_in = arr.shape

        if frame_ids is None:
            f_ids = np.arange(
                self._auto_seq_counter, self._auto_seq_counter + m, dtype=np.int64
            )
            self._auto_seq_counter += m
        else:
            f_ids = np.asarray(frame_ids, dtype=np.int64)
            if len(f_ids) != m:
                raise ValueError(f'frame_ids length {len(f_ids)} != chunk length {m}')

        if timestamps is None:
            t_stamps = f_ids.astype(np.float64) * self.expected_dt
        else:
            t_stamps = np.asarray(timestamps, dtype=np.float64)
            if len(t_stamps) != m:
                raise ValueError(f'timestamps length {len(t_stamps)} != chunk length {m}')

        statuses: List[str] = [''] * m
        obs_mask = np.zeros(m, dtype=bool)
        hold_mask = np.zeros(m, dtype=bool)
        norm_conf_mask = np.zeros(m, dtype=bool)
        comm_events: List[Dict[str, object]] = []

        # Allocate chunk output arrays (unobservable rows default to NaN / 0 / False, NEVER normal!)
        g1_score = np.full(m, np.nan, dtype=np.float64)
        g1_bin = np.zeros(m, dtype=np.int32)
        g1_unk = np.zeros(m, dtype=bool)
        g1_reg = np.full(m, -1, dtype=np.int32)
        g1_margin = np.full(m, np.nan, dtype=np.float64)
        g1_state = np.full(m, -1, dtype=np.int32)
        g1_ps = {sn: np.full(m, np.nan, dtype=np.float64) for sn in self.gate1.scorer_names}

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

        # Pass 1: Operational input validation (duplicate, out-of-order, missing, comm-loss gap)
        valid_rows: List[int] = []
        dim_ok = d_in == self.n_features
        finite_rows = np.all(np.isfinite(arr), axis=1) & np.isfinite(t_stamps) if dim_ok else np.zeros(m, dtype=bool)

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
                if dt > self.comm_loss_dt_threshold or id_gap > max(3, int(round(self.comm_loss_dt_threshold / self.expected_dt))):
                    self.op_counts[OP_COMM_LOSS_GAP] += 1
                    self.n_comm_loss_events += 1
                    comm_events.append(
                        {
                            'operational_status': OP_COMM_LOSS_GAP,
                            'before_frame_id': fid,
                            'prev_frame_id': self._last_frame_id,
                            'prev_timestamp': self._last_timestamp,
                            'resumed_timestamp': ts_val,
                            'gap_duration': float(dt),
                            'dropped_frames_estimate': max(1, int(id_gap - 1)),
                        }
                    )

            self._last_frame_id = fid
            self._last_timestamp = ts_val

            if not dim_ok or not bool(finite_rows[i]):
                statuses[i] = OP_UNOBSERVABLE_MISSING
                self.op_counts[OP_UNOBSERVABLE_MISSING] += 1
                continue

            if not self.reference_sufficient:
                statuses[i] = OP_REFERENCE_INSUFFICIENT_HOLD
                hold_mask[i] = True
                self.op_counts[OP_REFERENCE_INSUFFICIENT_HOLD] += 1
                continue

            valid_rows.append(i)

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

        # Pass 2: Stateful Frozen Gate 1 on valid frames
        g1_out = self.gate1.process_chunk(X_val)
        sc_names = self.gate1.scorer_names
        fired_mat = g1_out['fired_mat']
        any_fired_rows = np.any(fired_mat, axis=1)
        fired_names_per_valid: List[List[str]] = [
            [sn for j_s, sn in enumerate(sc_names) if bool(fired_mat[k_pos, j_s])]
            if bool(any_fired_rows[k_pos])
            else []
            for k_pos in range(len(valid_rows))
        ]

        # Pass 3: Stateful TwoStageOrthoCUSUM on Gate-2-standardized valid frames.
        # Retrospective maturation commits strictly at internal valid clock `v_t` with
        # exact horizon `RETRO_MATURATION_LAG = 56`, completely decoupled from input chunk size `m`.
        Z_g2 = (X_val - self.gate2_mu) * self.inv_gate2_sd
        retro_v51_recs: List[EpisodeDiagnosisRecord] = []
        retro_v51_decs: List[EpisodeLifecycleDecision] = []

        on_frame_hook: Optional[Callable[[int, int, float, int, int], None]] = None
        if self.lifecycle_retro_v51 is not None:
            g1_reg_val = g1_out['regimes']
            g1_bin_val = g1_out['binary']
            g1_unk_val = g1_out['unknown_mask']
            g1_scr_val = g1_out['score']
            g1_mrg_val = g1_out['severity_margin']

            def _commit_retro_at_valid_clock(
                k_pos: int, v_t: int, s1_r: float, dom_j_k: int, dom_s_k: int
            ) -> None:
                self._retro_maturation_queue.append(
                    {
                        'v_t': int(v_t),
                        'z_g2': Z_g2[k_pos].copy(),
                        'regime': int(g1_reg_val[k_pos]),
                        'binary': bool(g1_bin_val[k_pos] > 0),
                        'unknown': bool(g1_unk_val[k_pos]),
                        'score': float(g1_scr_val[k_pos]),
                        'margin': float(g1_mrg_val[k_pos]),
                        'fired_names': fired_names_per_valid[k_pos],
                        's1_ratio': float(s1_r),
                        'dom_j': int(dom_j_k),
                        'dom_s': int(dom_s_k),
                    }
                )
                while (
                    self._retro_maturation_queue
                    and (v_t - int(self._retro_maturation_queue[0]['v_t']))
                    >= self.RETRO_MATURATION_LAG
                ):
                    item = self._retro_maturation_queue.popleft()
                    r_recs, r_decs = self._feed_matured_retro_item(item)
                    retro_v51_recs.extend(r_recs)
                    retro_v51_decs.extend(r_decs)

            on_frame_hook = _commit_retro_at_valid_clock

        cu_out = self.cusum.process_chunk(
            Z_g2,
            regimes=g1_out['regimes'],
            unknown_mask=(g1_out['unknown_mask'] if self.pass_unknown_to_cusum else None),
            nonfire_exclude_mask=(
                (g1_out['binary'] > 0) if self.nonfire_exclude_gate1_binary else None
            ),
            on_frame_committed=on_frame_hook,
        )

        # Write Gate 1 & Gate 2 outputs into chunk arrays
        obs_mask[v_idx] = True
        g1_score[v_idx] = g1_out['score']
        g1_bin[v_idx] = g1_out['binary']
        g1_unk[v_idx] = g1_out['unknown_mask']
        g1_reg[v_idx] = g1_out['regimes']
        g1_margin[v_idx] = g1_out['severity_margin']
        g1_state[v_idx] = g1_out['state']
        for sn in self.gate1.scorer_names:
            g1_ps[sn][v_idx] = g1_out['per_scorer'][sn]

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

        # Pass 4: Zero-horizon Real-Time Episode Diagnosis & Online Notification Lifecycle
        all_recs: List[EpisodeDiagnosisRecord] = []
        all_decs: List[EpisodeLifecycleDecision] = []
        emit_decs: List[EpisodeLifecycleDecision] = []

        for k_pos, row_i in enumerate(valid_rows):
            b_flag = bool(g1_out['binary'][k_pos] > 0)
            u_flag = bool(g1_out['unknown_mask'][k_pos])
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

            fired_k = fired_names_per_valid[k_pos]
            in_ep, in_h, recs_now, decs_now = self.lifecycle_realtime.step_frame(
                Z_g2[k_pos],
                regime=int(g1_out['regimes'][k_pos]),
                binary=b_flag,
                unknown=u_flag,
                score=float(g1_out['score'][k_pos]),
                severity_margin=float(g1_out['severity_margin'][k_pos]),
                ortho_flagged=rt_o_flag,
                ortho_ratio=float(cu_out.realtime_ratio[k_pos]),
                ortho_dom_sensor=int(cu_out.dominant_sensor[k_pos]),
                ortho_dom_sign=int(cu_out.dominant_sign[k_pos]),
                fired_names_override=fired_k,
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

    def _feed_matured_retro_item(
        self, item: Dict[str, object]
    ) -> Tuple[List[EpisodeDiagnosisRecord], List[EpisodeLifecycleDecision]]:
        assert self.lifecycle_retro_v51 is not None
        vt = int(item['v_t'])
        sl = vt % self.cusum.RETRO_CAP
        if int(self.cusum._ring_t[sl]) != vt:
            raise RuntimeError(
                f'Retrospective frame {vt} was evicted from ring slot {sl} '
                f'(ring holds {int(self.cusum._ring_t[sl])}) before maturation commit'
            )
        r2_matured = float(self.cusum._ring_r2_retro[sl])
        dom_j_m = int(self.cusum._ring_dom_j[sl])
        dom_s_m = int(self.cusum._ring_dom_s[sl])
        comb_rat = max(float(item['s1_ratio']), r2_matured)
        _, _, r_recs, r_decs = self.lifecycle_retro_v51.step_frame(
            item['z_g2'],
            regime=int(item['regime']),
            binary=bool(item['binary']),
            unknown=bool(item['unknown']),
            score=float(item['score']),
            severity_margin=float(item['margin']),
            per_scorer_raw=item.get('ps_row'),
            ortho_flagged=(comb_rat >= 1.0),
            ortho_ratio=comb_rat,
            ortho_dom_sensor=dom_j_m,
            ortho_dom_sign=dom_s_m,
            fired_names_override=item.get('fired_names'),
        )
        return r_recs, r_decs

    def step_frame(
        self,
        x_raw: np.ndarray,
        *,
        frame_id: Optional[int] = None,
        timestamp: Optional[float] = None,
    ) -> StreamingEngineChunkResult:
        """Process a single raw sensor frame statefully."""
        f_arr = None if frame_id is None else [int(frame_id)]
        t_arr = None if timestamp is None else [float(timestamp)]
        return self.process_chunk(
            np.asarray(x_raw, dtype=np.float64)[None, :],
            frame_ids=f_arr,
            timestamps=t_arr,
        )

    def flush(self) -> Dict[str, List[object]]:
        """Flush any open/pending real-time and retrospective episodes at finite-stream end."""
        partial_retro_updates = self.cusum.flush_partial_block()
        rt_recs, rt_decs = self.lifecycle_realtime.flush()
        retro_recs: List[EpisodeDiagnosisRecord] = []
        retro_decs: List[EpisodeLifecycleDecision] = []
        if self.lifecycle_retro_v51 is not None:
            while self._retro_maturation_queue:
                item = self._retro_maturation_queue.popleft()
                rr, rd = self._feed_matured_retro_item(item)
                retro_recs.extend(rr)
                retro_decs.extend(rd)
            fr, fd = self.lifecycle_retro_v51.flush()
            retro_recs.extend(fr)
            retro_decs.extend(fd)
        return {
            'partial_block_retrospective_updates': partial_retro_updates,
            'realtime_episodes': rt_recs,
            'realtime_decisions': rt_decs,
            'realtime_emitted_notifications': [d for d in rt_decs if d.emits_notification],
            'retrospective_v51_episodes': retro_recs,
            'retrospective_v51_decisions': retro_decs,
            'retrospective_v51_emitted_notifications': [
                d for d in retro_decs if d.emits_notification
            ],
        }

    def state_memory_bytes(self) -> int:
        """Total dynamic state memory footprint (excluding static fitted reference matrices)."""
        mem = (
            self.gate1.state_memory_bytes()
            + self.cusum.state_memory_bytes()
            + self.lifecycle_realtime.state_memory_bytes()
            + _nbytes_nested(self._retro_maturation_queue)
        )
        if self.lifecycle_retro_v51 is not None:
            mem += self.lifecycle_retro_v51.state_memory_bytes()
        return int(mem)

    def operational_summary(self) -> Dict[str, object]:
        return {
            'reference_sufficient': self.reference_sufficient,
            'reference_hold_reason': self.reference_hold_reason,
            'cumulative_valid_frames': self.cusum.cumulative_valid_frames,
            'last_frame_id': self._last_frame_id,
            'last_timestamp': self._last_timestamp,
            'operational_status_counts': dict(self.op_counts),
            'n_comm_loss_events': int(self.n_comm_loss_events),
            'cumulative_stage2_active_fraction': round(
                self.cusum.cumulative_stage2_active_fraction, 6
            ),
            'cumulative_equivalent_od2_fraction': round(
                self.cusum.cumulative_equivalent_od2_fraction, 6
            ),
            'cumulative_extra_audit_fraction': round(
                self.cusum.cumulative_extra_audit_fraction, 6
            ),
            'realtime_diagnosed_episodes': self.lifecycle_realtime.total_diagnosed_episodes,
            'realtime_emitted_notifications': self.lifecycle_realtime.total_emitted_notifications,
            'state_memory_bytes': self.state_memory_bytes(),
        }

    def get_identity_fingerprint(self) -> Dict[str, object]:
        """Compute canonical SHA256 fingerprints over models, calibration, config, and feature order."""
        det = self.gate1.det
        ts = self.cusum.ts
        s1 = self.cusum.s1
        s2 = self.cusum.s2
        sp = self._raw_models[2]

        # 1. Gate 1 fitted model structure & distribution operators
        h_g1 = hashlib.sha256()
        _hash_feed(h_g1, 'n_features', self.n_features)
        _hash_feed(h_g1, 'K_eff', int(det.K_eff))
        _hash_feed(h_g1, 'min_frames_per_regime', getattr(det, 'min_frames_per_regime', None))
        gmm = det.gmm
        _hash_feed(h_g1, 'gmm.cov_type', getattr(gmm, 'covariance_type', None))
        _hash_feed(h_g1, 'gmm.weights', getattr(gmm, 'weights_', None))
        _hash_feed(h_g1, 'gmm.means', getattr(gmm, 'means_', None))
        _hash_feed(h_g1, 'gmm.covs', getattr(gmm, 'covariances_', None))
        _hash_feed(h_g1, 'gmm.prec_chol', getattr(gmm, 'precisions_cholesky_', None))
        fpca = getattr(det, 'floor_pca', None)
        _hash_feed(h_g1, 'floor_pca.present', fpca is not None)
        if fpca is not None:
            _hash_feed(h_g1, 'floor_pca.components', getattr(fpca, 'components_', None))
            _hash_feed(h_g1, 'floor_pca.mean', getattr(fpca, 'mean_', None))
            _hash_feed(h_g1, 'floor_pca.var', getattr(fpca, 'explained_variance_', None))
        fgmm = getattr(det, 'floor_gmm', None)
        _hash_feed(h_g1, 'floor_gmm.is_gmm', fgmm is gmm)
        if fgmm is not None and fgmm is not gmm:
            _hash_feed(h_g1, 'floor_gmm.weights', getattr(fgmm, 'weights_', None))
            _hash_feed(h_g1, 'floor_gmm.means', getattr(fgmm, 'means_', None))
            _hash_feed(h_g1, 'floor_gmm.covs', getattr(fgmm, 'covariances_', None))
            _hash_feed(h_g1, 'floor_gmm.prec_chol', getattr(fgmm, 'precisions_cholesky_', None))
        _hash_feed(h_g1, 'n_scorers', len(det.scorers))
        for idx_s, sc in enumerate(det.scorers):
            p_sc = f'sc[{idx_s}]'
            _hash_feed(h_g1, f'{p_sc}.cls', type(sc).__qualname__)
            _hash_feed(h_g1, f'{p_sc}.name', sc.name)
            if isinstance(sc, StreamingJumpScorer):
                _hash_feed(h_g1, f'{p_sc}.win', list(sc._window_sizes))
            elif isinstance(sc, StreamingGradualScorer):
                _hash_feed(h_g1, f'{p_sc}.win', list(sc._window_sizes))
                _hash_feed(
                    h_g1,
                    f'{p_sc}.wts',
                    {int(w): np.asarray(sc._weights[w], dtype=np.float64) for w in sc._window_sizes},
                )
            elif isinstance(sc, StreamingStructuralDriftScorer):
                _hash_feed(h_g1, f'{p_sc}.W', int(sc._W))
                _hash_feed(h_g1, f'{p_sc}.min_W', int(sc._min_window))
                _hash_feed(h_g1, f'{p_sc}.ref_mean', float(sc._ref_mean))
            elif isinstance(sc, StreamingReconstructionScorer):
                _hash_feed(h_g1, f'{p_sc}.W', int(sc._W))
                _hash_feed(h_g1, f'{p_sc}.n_comp', int(sc._n_components))
                _hash_feed(h_g1, f'{p_sc}.cal_done', bool(sc._cal_done))
                _hash_feed(h_g1, f'{p_sc}.mean', getattr(sc, '_mean', None))
                _hash_feed(h_g1, f'{p_sc}.V', getattr(sc, '_V', None))
            elif isinstance(sc, StreamingKernelScorer):
                _hash_feed(h_g1, f'{p_sc}.cal_done', bool(sc._cal_done))
                _hash_feed(h_g1, f'{p_sc}.kernel', str(sc._kernel))
                _hash_feed(h_g1, f'{p_sc}.degree', int(sc._degree))
                _hash_feed(h_g1, f'{p_sc}.coef0', float(sc._coef0))
                _hash_feed(h_g1, f'{p_sc}.gamma', getattr(sc, '_gamma', None))
                _hash_feed(h_g1, f'{p_sc}.mean_feat', getattr(sc, '_mean_feat', None))
                _hash_feed(h_g1, f'{p_sc}.std_feat', getattr(sc, '_std_feat', None))
                _hash_feed(h_g1, f'{p_sc}.mean_term', float(getattr(sc, '_mean_term', 0.0)))
                _hash_feed(h_g1, f'{p_sc}.events_cal', getattr(sc, '_events_cal', None))
            elif isinstance(sc, StreamingStructuralScorer):
                _hash_feed(h_g1, f'{p_sc}.W', int(sc._W))
                _hash_feed(h_g1, f'{p_sc}.cal_done', bool(sc._cal_done))
                _hash_feed(h_g1, f'{p_sc}.cal_mean', float(getattr(sc, '_cal_mean', 0.0)))
                _hash_feed(h_g1, f'{p_sc}.cal_std', float(getattr(sc, '_cal_std', 1.0)))
            else:
                _hash_feed(
                    h_g1,
                    f'{p_sc}.vars',
                    {k: v for k, v in vars(sc).items() if not callable(v)},
                )
        g1_sha = h_g1.hexdigest()

        # 2. Gate 2 TwoStageOrthoCUSUM model structure & subspace operators
        h_cu = hashlib.sha256()
        for attr in (
            'wakeup_mode',
            'wakeup_percentile',
            'wakeup_ratio',
            'min_wakeup_run',
            'warmup_frames',
            'cooldown_frames',
            'ewma_alpha',
            'ewma_clip_sigma',
            'wakeup_decay',
            'severe_z_force',
            'onset_burst_frames',
            'sustained_floor_ratio',
            'sustained_recheck_stride',
            'extra_silent_audit_budget',
            'target_total_budget',
            'audit_window_frames',
            'scout_block_frames',
            'subslack_k',
            'subslack_decay',
            'allocator_base_stage2_budget',
            'slack_k',
            'decay',
            'percentile',
            'trim_fraction',
            'reg_lambda',
            'min_channel_var',
            'min_frames_per_regime',
        ):
            _hash_feed(h_cu, f'ts.{attr}', getattr(ts, attr, None))
        _hash_feed(h_cu, 's1.mode', getattr(s1, 'mode', None))
        _hash_feed(h_cu, 's1.slack_k', float(s1.slack_k))
        _hash_feed(h_cu, 's1.decay', float(s1.decay))
        _hash_feed(h_cu, 's1.mu_perp', getattr(s1, '_mu_perp', None))
        _hash_feed(h_cu, 's1.inv_tau', getattr(s1, '_inv_tau', None))
        _feed_regime_moments(h_cu, 's1.moments', getattr(s1, 'moments', None))
        _hash_feed(h_cu, 's2.mode', getattr(s2, 'mode', None))
        _hash_feed(h_cu, 's2.slack_k', float(s2.slack_k))
        _hash_feed(h_cu, 's2.decay', float(s2.decay))
        _hash_feed(h_cu, 's2.sub_op', getattr(s2, '_sub_op', None))
        _feed_regime_moments(h_cu, 's2.moments', getattr(s2, 'moments', None))
        cu_sha = h_cu.hexdigest()

        # 3. SpatialMomentDiagnosis model structure & RegimeMoments
        h_sp = hashlib.sha256()
        _feed_spatial_model(h_sp, 'sp', sp)
        sp_sha = h_sp.hexdigest()

        # 4. Empirical calibration state across Gate 1, CUSUM, and SpatialMomentDiagnosis
        h_cal = hashlib.sha256()
        _hash_feed(h_cal, 'g1.clean_mu', self.gate1.clean_mu)
        _hash_feed(h_cal, 'g1.clean_sd', self.gate1.clean_sd)
        _hash_feed(h_cal, 'g1.ll_floor', float(self.gate1.ll_floor))
        _hash_feed(h_cal, 'g1.ll_clean_iqr', float(self.gate1.ll_clean_iqr))
        _hash_feed(h_cal, 'g1.cal_clean_frames', getattr(det, 'cal_clean_frames', None))
        _hash_feed(
            h_cal,
            'g1.combined_tau',
            {int(k): float(v) for k, v in det.combined_tau.items()},
        )
        _hash_feed(
            h_cal,
            'g1.thresholds_per_regime',
            {
                int(k): {str(sn): float(tv) for sn, tv in v.items()}
                for k, v in det.thresholds_per_regime.items()
            },
        )
        for idx_s, sc in enumerate(det.scorers):
            _hash_feed(h_cal, f'g1.sc[{idx_s}].thr', getattr(sc, '_threshold', None))
            _hash_feed(h_cal, f'g1.sc[{idx_s}].thrs', getattr(sc, '_thresholds', None))
        _hash_feed(h_cal, 's1.global_threshold', float(s1.global_threshold))
        _hash_feed(h_cal, 's1.thresholds_per_regime', dict(s1.thresholds_per_regime))
        _hash_feed(h_cal, 's2.global_threshold', float(s2.global_threshold))
        _hash_feed(h_cal, 's2.thresholds_per_regime', dict(s2.thresholds_per_regime))
        _hash_feed(h_cal, 'ts.global_wakeup_threshold', float(ts.global_wakeup_threshold))
        _hash_feed(h_cal, 'ts.wakeup_thresholds_per_regime', dict(ts.wakeup_thresholds_per_regime))
        _hash_feed(h_cal, 'ts.global_ewma_wakeup_threshold', float(ts.global_ewma_wakeup_threshold))
        _hash_feed(
            h_cal, 'ts.ewma_wakeup_thresholds_per_regime', dict(ts.ewma_wakeup_thresholds_per_regime)
        )
        _hash_feed(h_cal, 'ts.global_scout_block_scale', ts.global_scout_block_scale)
        _hash_feed(h_cal, 'ts.scout_block_scale_per_regime', dict(ts.scout_block_scale_per_regime))
        _hash_feed(h_cal, 'ts.global_subslack_threshold', float(ts.global_subslack_threshold))
        _hash_feed(
            h_cal, 'ts.subslack_thresholds_per_regime', dict(ts.subslack_thresholds_per_regime)
        )
        _hash_feed(
            h_cal, 'ts.global_scout_evidence_threshold', float(ts.global_scout_evidence_threshold)
        )
        _hash_feed(
            h_cal,
            'ts.scout_evidence_thresholds_per_regime',
            dict(ts.scout_evidence_thresholds_per_regime),
        )
        _hash_feed(h_cal, 'ts.ref_d_sketch', getattr(ts, '_ref_d_suspicion_sketch', None))
        _hash_feed(h_cal, 'ts.ref_e_sketch', getattr(ts, '_ref_e_priority_sketch', None))
        _feed_spatial_calibration(h_cal, 'sp_cal', sp)
        cal_sha = h_cal.hexdigest()

        # 5. Runtime observation & lifecycle configuration
        h_cfg = hashlib.sha256()
        _hash_feed(h_cfg, 'init_kwargs', dict(self._init_kwargs))
        _hash_feed(h_cfg, 'retro_maturation_lag', int(self.RETRO_MATURATION_LAG))
        _hash_feed(h_cfg, 'gate2_mu', self.gate2_mu)
        _hash_feed(h_cfg, 'gate2_sd', self.gate2_sd)
        _hash_feed(h_cfg, 'scorer_names', list(self.gate1.scorer_names))
        cfg_sha = h_cfg.hexdigest()

        # 6. Feature count & exact ordered feature coordinate schema
        h_feat = hashlib.sha256()
        _hash_feed(h_feat, 'n_features', int(self.n_features))
        _hash_feed(h_feat, 'feature_names', self.feature_names)
        _hash_feed(h_feat, 'g1_clean_mu_order', self.gate1.clean_mu)
        _hash_feed(h_feat, 'g1_clean_sd_order', self.gate1.clean_sd)
        _hash_feed(h_feat, 'gate2_mu_order', self.gate2_mu)
        _hash_feed(h_feat, 'gate2_sd_order', self.gate2_sd)
        _hash_feed(h_feat, 's1_mu_perp_order', getattr(s1, '_mu_perp', None))
        _hash_feed(h_feat, 's1_inv_tau_order', getattr(s1, '_inv_tau', None))
        _hash_feed(h_feat, 's2_means_order', s2.moments.means if s2.moments is not None else None)
        _hash_feed(
            h_feat,
            'sp_means_order',
            sp.moments.means if getattr(sp, 'moments', None) is not None else None,
        )
        _hash_feed(h_feat, 'sp_vmean_scale_order', getattr(sp, '_vmean_scale', None))
        _hash_feed(h_feat, 'sp_var_scale_order', getattr(sp, '_var_scale', None))
        feat_sha = h_feat.hexdigest()

        h_comp = hashlib.sha256()
        _hash_feed(h_comp, 'schema_version', IDENTITY_SCHEMA_VERSION)
        _hash_feed(h_comp, 'n_features', int(self.n_features))
        _hash_feed(h_comp, 'feature_names', self.feature_names)
        _hash_feed(h_comp, 'gate1_model_sha256', g1_sha)
        _hash_feed(h_comp, 'cusum_model_sha256', cu_sha)
        _hash_feed(h_comp, 'spatial_model_sha256', sp_sha)
        _hash_feed(h_comp, 'calibration_state_sha256', cal_sha)
        _hash_feed(h_comp, 'observation_config_sha256', cfg_sha)
        _hash_feed(h_comp, 'feature_order_sha256', feat_sha)

        return {
            'schema_version': IDENTITY_SCHEMA_VERSION,
            'n_features': int(self.n_features),
            'feature_names': self.feature_names,
            'gate1_model_sha256': g1_sha,
            'cusum_model_sha256': cu_sha,
            'spatial_model_sha256': sp_sha,
            'calibration_state_sha256': cal_sha,
            'observation_config_sha256': cfg_sha,
            'feature_order_sha256': feat_sha,
            'composite_sha256': h_comp.hexdigest(),
        }

    def _verify_identity_fingerprint(self, saved_fp: object) -> None:
        """Reject state restoration if any model, calibration, config, or feature-order digest mismatches."""
        if not isinstance(saved_fp, dict) or saved_fp.get('schema_version') != IDENTITY_SCHEMA_VERSION:
            raise CheckpointIdentityError(
                'Missing or incompatible checkpoint identity_fingerprint; '
                f'expected schema_version={IDENTITY_SCHEMA_VERSION!r}'
            )
        live_fp = self.get_identity_fingerprint()
        mismatches: List[str] = []
        details: List[str] = []

        if int(live_fp['n_features']) != int(saved_fp.get('n_features', -1)):
            mismatches.append('feature_count')
            details.append(
                f"n_features expected {saved_fp.get('n_features')}, got {live_fp['n_features']}"
            )
        if (
            live_fp['feature_names'] != saved_fp.get('feature_names')
            or live_fp['feature_order_sha256'] != saved_fp.get('feature_order_sha256')
        ):
            mismatches.append('feature_order')
            details.append(
                f"feature_order_sha256 expected {str(saved_fp.get('feature_order_sha256'))[:16]}, "
                f"got {str(live_fp['feature_order_sha256'])[:16]} "
                f"(saved_names={saved_fp.get('feature_names')!r}, live_names={live_fp['feature_names']!r})"
            )
        for label, key in (
            ('gate1_model', 'gate1_model_sha256'),
            ('cusum_model', 'cusum_model_sha256'),
            ('spatial_model', 'spatial_model_sha256'),
            ('calibration_state', 'calibration_state_sha256'),
            ('observation_config', 'observation_config_sha256'),
        ):
            if live_fp[key] != saved_fp.get(key):
                mismatches.append(label)
                details.append(
                    f"{key} expected {str(saved_fp.get(key))[:16]}, got {str(live_fp[key])[:16]}"
                )
        if not mismatches and live_fp['composite_sha256'] != saved_fp.get('composite_sha256'):
            mismatches.append('composite_identity')
            details.append(
                f"composite_sha256 expected {str(saved_fp.get('composite_sha256'))[:16]}, "
                f"got {str(live_fp['composite_sha256'])[:16]}"
            )

        if mismatches:
            raise CheckpointIdentityError(
                f'Checkpoint identity mismatch in {mismatches}: ' + '; '.join(details)
            )

    @property
    def execution_info(self):
        return self.gate1.execution_info

    def _checkpoint_execution_info(self):
        from lambda3_detector.gate2.execution_path import numerical_identity, runtime_environment

        info = self.execution_info
        current = runtime_environment()
        identity = numerical_identity(info["path"], current)
        if identity != numerical_identity(info["path"], info["environment"]):
            raise CheckpointIdentityError("Numerical environment changed since engine construction")
        return dict(info, environment=current, numerical_identity=identity)

    def get_state_dict(self) -> Dict[str, object]:
        return {
            'format_version': CHECKPOINT_FORMAT_VERSION,
            'execution_info': self._checkpoint_execution_info(),
            'identity_fingerprint': self.get_identity_fingerprint(),
            'feature_names': self.feature_names,
            'init_kwargs': dict(self._init_kwargs),
            'gate2_mu': self.gate2_mu.copy(),
            'gate2_sd': self.gate2_sd.copy(),
            'last_frame_id': self._last_frame_id,
            'last_timestamp': self._last_timestamp,
            'auto_seq_counter': int(self._auto_seq_counter),
            'op_counts': dict(self.op_counts),
            'n_comm_loss_events': int(self.n_comm_loss_events),
            'gate1_state': self.gate1.get_state(),
            'cusum_state': self.cusum.get_state(),
            'lifecycle_realtime_state': self.lifecycle_realtime.get_state(),
            'lifecycle_retro_v51_state': (
                self.lifecycle_retro_v51.get_state()
                if self.lifecycle_retro_v51 is not None
                else None
            ),
            'retro_maturation_queue': list(self._retro_maturation_queue),
        }

    def load_state_dict(self, state: Dict[str, object]) -> None:
        if state.get('format_version') != CHECKPOINT_FORMAT_VERSION:
            raise ValueError(
                f"Incompatible checkpoint version {state.get('format_version')!r}; "
                f'expected {CHECKPOINT_FORMAT_VERSION!r}'
            )
        saved = state.get("execution_info")
        current = self._checkpoint_execution_info()
        from lambda3_detector.gate2.execution_path import numerical_identity
        # Earlier v3 checkpoints carried the environment but no derived identity.
        if not isinstance(saved, dict) or saved.get("path") != current["path"]:
            raise CheckpointIdentityError("Checkpoint numerical path mismatch or missing identity")
        try:
            saved_identity = numerical_identity(saved["path"], saved["environment"])
        except (KeyError, TypeError, AttributeError) as exc:
            raise CheckpointIdentityError("Invalid checkpoint environment") from exc
        if (saved_identity != current["numerical_identity"]
                or saved.get("numerical_identity", saved_identity) != saved_identity):
            raise CheckpointIdentityError("Checkpoint numerical path/environment mismatch or missing identity")
        # Verify model, calibration, observation config, and feature-order identity BEFORE mutating state
        self._verify_identity_fingerprint(state.get('identity_fingerprint'))

        self._last_frame_id = state['last_frame_id']
        self._last_timestamp = state['last_timestamp']
        self._auto_seq_counter = int(state['auto_seq_counter'])
        self.op_counts = {str(k): int(v) for k, v in state['op_counts'].items()}
        self.n_comm_loss_events = int(state['n_comm_loss_events'])
        self.gate1.set_state(state['gate1_state'])
        self.cusum.set_state(state['cusum_state'])
        self.lifecycle_realtime.set_state(state['lifecycle_realtime_state'])
        if self.lifecycle_retro_v51 is not None and state.get('lifecycle_retro_v51_state') is not None:
            self.lifecycle_retro_v51.set_state(state['lifecycle_retro_v51_state'])
        self._retro_maturation_queue = deque(state['retro_maturation_queue'])

    def save_checkpoint(
        self, path: Union[str, pathlib.Path], *, include_fitted_models: bool = True
    ) -> str:
        """Atomically persist engine state, identity fingerprints, and optional fitted models.

        Security & trust-boundary note:
          Checkpoints use Python `pickle` and assume a **trusted storage boundary**.
          The outer SHA256 digest detects accidental storage/transport corruption, and
          `identity_fingerprint` prevents operational model/calibration/config/feature-order
          mix-ups; unkeyed SHA256 does NOT provide cryptographic authenticity against an
          adversary with write access to the checkpoint path.
        """
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        models_payload = None
        if include_fitted_models:
            det_snap = copy.copy(self.gate1.det)
            det_snap.scorer_factories = []
            g1_snap = _SerializedGate1Model(
                det=det_snap,
                ll_clean_iqr=float(self.gate1.ll_clean_iqr),
                train_norm=None,
                feature_names=self.feature_names,
            )
            models_payload = (g1_snap, self._raw_models[1], self._raw_models[2])
        payload = {
            'format_version': CHECKPOINT_FORMAT_VERSION,
            'include_fitted_models': bool(include_fitted_models),
            'models': models_payload,
            'state': self.get_state_dict(),
        }
        raw_bytes = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
        digest = hashlib.sha256(raw_bytes).hexdigest()
        envelope = {
            'format_version': CHECKPOINT_FORMAT_VERSION,
            'sha256': digest,
            'payload_bytes': raw_bytes,
        }
        tmp_p = p.with_suffix(p.suffix + '.tmp')
        tmp_p.write_bytes(pickle.dumps(envelope, protocol=pickle.HIGHEST_PROTOCOL))
        tmp_p.replace(p)
        return digest

    @classmethod
    def load_checkpoint(
        cls,
        path: Union[str, pathlib.Path],
        *,
        fitted_models: Optional[Tuple[object, TwoStageOrthoCUSUM, SpatialMomentDiagnosis]] = None,
        expected_config: Optional[Dict[str, object]] = None,
        expected_feature_names: Optional[Sequence[str]] = None,
    ) -> 'NSADStreamingEngine':
        """Restore `NSADStreamingEngine` from trusted storage, verifying SHA256 & model/config/feature identity.

        Security & trust-boundary note:
          Assumes `path` resides on trusted storage (`pickle.loads` executes arbitrary code on
          untrusted files, and unkeyed SHA256 detects corruption/mismatches rather than
          cryptographic authenticity against deliberate forgery with recomputed digests).
        """
        p = pathlib.Path(path)
        envelope = pickle.loads(p.read_bytes())
        if not isinstance(envelope, dict) or envelope.get('format_version') != CHECKPOINT_FORMAT_VERSION:
            raise ValueError('Invalid or unsupported NSAD V5.2.1 checkpoint envelope')
        raw_bytes = envelope['payload_bytes']
        actual_dg = hashlib.sha256(raw_bytes).hexdigest()
        if actual_dg != envelope.get('sha256'):
            raise ValueError(
                f"Checkpoint SHA256 mismatch ({actual_dg[:16]} != {str(envelope.get('sha256'))[:16]})"
            )
        payload = pickle.loads(raw_bytes)
        if fitted_models is not None:
            models = fitted_models
        elif payload.get('include_fitted_models'):
            models = payload['models']
        else:
            models = None
        if models is None:
            raise ValueError(
                'Checkpoint was saved with include_fitted_models=False; supply fitted_models=(g1, ts, sp)'
            )
        g1_m, ts_m, sp_m = models
        st = payload['state']
        saved_fp = st.get('identity_fingerprint')
        if not isinstance(saved_fp, dict) or saved_fp.get('schema_version') != IDENTITY_SCHEMA_VERSION:
            raise CheckpointIdentityError(
                'Missing or incompatible checkpoint identity_fingerprint; '
                f'expected schema_version={IDENTITY_SCHEMA_VERSION!r}'
            )

        # Upfront feature_count check BEFORE constructing `cls(...)` so dimension mismatches
        # fail explicitly via CheckpointIdentityError rather than incidental array broadcast errors.
        saved_d = int(saved_fp['n_features'])
        g1_det = getattr(g1_m, 'det', g1_m)
        g1_d = int(len(np.asarray(g1_det.clean_mu)))
        ts_d = (
            int(ts_m.stage1_aligned.moments.n_features)
            if getattr(ts_m, 'stage1_aligned', None) is not None
            and getattr(ts_m.stage1_aligned, 'moments', None) is not None
            else g1_d
        )
        sp_d = (
            int(sp_m.moments.n_features)
            if getattr(sp_m, 'moments', None) is not None
            else g1_d
        )
        if g1_d != saved_d or ts_d != saved_d or sp_d != saved_d:
            raise CheckpointIdentityError(
                f"Checkpoint identity mismatch in ['feature_count']: checkpoint expects "
                f'n_features={saved_d}, got Gate1={g1_d}, CUSUM={ts_d}, Spatial={sp_d}'
            )

        kw = dict(st['init_kwargs'])
        g2_mu = st['gate2_mu']
        g2_sd = st['gate2_sd']
        if expected_config is not None:
            valid_cfg_keys = set(kw.keys()) | {'gate2_mu', 'gate2_sd'}
            unknown_keys = sorted(set(expected_config.keys()) - valid_cfg_keys)
            if unknown_keys:
                raise CheckpointIdentityError(
                    f'Unknown expected_config keys: {unknown_keys}; allowed: {sorted(valid_cfg_keys)}'
                )
            for ck_k, ck_v in expected_config.items():
                if ck_k == 'gate2_mu':
                    g2_mu = np.asarray(ck_v, dtype=np.float64)
                elif ck_k == 'gate2_sd':
                    g2_sd = np.asarray(ck_v, dtype=np.float64)
                else:
                    kw[ck_k] = ck_v

        if expected_feature_names is not None:
            fnames_arg: Optional[Sequence[str]] = expected_feature_names
        elif getattr(g1_m, 'feature_names', None) is not None:
            fnames_arg = getattr(g1_m, 'feature_names')
        elif getattr(g1_det, 'feature_names', None) is not None:
            fnames_arg = getattr(g1_det, 'feature_names')
        else:
            fnames_arg = st.get('feature_names')

        eng = cls(
            g1_m,
            ts_m,
            sp_m,
            gate2_mu=g2_mu,
            gate2_sd=g2_sd,
            feature_names=fnames_arg,
            **kw,
        )
        eng.load_state_dict(st)
        return eng


@dataclass
class _SerializedGate1Model:
    """Picklable lambda-free inference snapshot of fitted Gate 1 (`det` + `ll_clean_iqr`)."""

    det: RegimeAwareDetector
    ll_clean_iqr: float
    train_norm: Optional[np.ndarray] = None
    feature_names: Optional[Tuple[str, ...]] = None
