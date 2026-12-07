"""Episode-Level Diagnostic Triage & Counterfactual Lifecycle Policy (Cycle 4 / v4).

Connects frozen Gate 1 (`binary` and `unknown` kept semantically distinct),
`SpatialMomentDiagnosis` (v4: 4 channels, 4 high-dimensional estimator modes,
and Multi-Reference Disagreement Ledger), and `TwoStageOrthoCUSUM` (v4: Adaptive
Wakeup Modes A–D + silent-region budgeted audit).

Cycle 4 (`v4`) additions:
  1. Multi-resolution & causal `prev_stable_regime` wiring into `SpatialMomentDiagnosis`
     so both forward `location_hijack` and reverse `cross_regime_covariance_mutation`
     are distinguished without overwriting raw GMM deviations.
  2. Explicit decomposition of `transition_plus_deviation` sub-causes
     (`structural_moment_deviation` vs `sustained_unknown_only`) to test the
     `W < d` covariance rank-deficiency hypothesis directly.
  3. Counterfactual Episode Lifecycle Simulator (`simulate_episode_management`)
     comparing **strictly causal online** decisions (including notification hold
     latency in frames for spike/echo disambiguation) against **ex-post** window
     decisions across 6 mechanism rules:hold, aggregate, promote, and escalate.
     `auto_suppressed` remains structurally fixed to `False`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .direct_structural import DEVIATION
from .ortho_cusum import OrthoCUSUMResult, TwoStageOrthoCUSUMResult
from .spatial_moment import (
    CausalRegimeStreamIndex,
    SpatialMomentDiagnosis,
    SpatialMomentVerdict,
)

TRANSITION_ECHO = 'transition_echo'
TRANSITION_PLUS_DEVIATION = 'transition_plus_deviation'
ISOLATED_SPIKE = 'isolated_spike'
COMMON_MODE_LOCATION_SHIFT = 'common_mode_location_shift'
SENSOR_VARIANCE_OR_SHIFT = 'sensor_variance_or_shift'
COUPLING_CHANGE = 'coupling_change'
TEMPORAL_DYNAMICS_CHANGE = 'temporal_dynamics_change'
DIFFERENTIAL_DRIFT = 'differential_drift'
REGIME_DISAGREEMENT_CHIMERA = 'regime_disagreement_chimera'
UNCLASSIFIED_ALARM = 'unclassified_alarm'

# Counterfactual lifecycle actions (never deletes raw EpisodeDiagnosisRecord)
ACTION_HOLD_RESOLVED_ECHO = 'hold_resolved_echo'
ACTION_HOLD_RESOLVED_SPIKE = 'hold_resolved_spike'
ACTION_AGGREGATE_SHIFT_PRIMARY = 'aggregate_shift_primary'
ACTION_AGGREGATE_UPDATE = 'aggregate_attached_update'
ACTION_PROMOTE_COUPLING = 'promote_spatial_coupling'
ACTION_PROMOTE_TEMPORAL = 'promote_temporal_dynamics'
ACTION_PROMOTE_SINGLE = 'promote_standard'
ACTION_ESCALATE_MULTI = 'escalate_multi_mechanism'


@dataclass
class EpisodeDiagnosisRecord:
    """Structured diagnostic record for one contiguous candidate episode."""

    episode_id: int
    start_frame: int
    end_frame: int
    duration: int

    # Semantically distinct primary channels (never merged into one boolean)
    n_binary_frames: int
    n_unknown_frames: int
    n_both_binary_and_unknown: int
    n_ortho_cusum_frames: int
    primary_channel_origin: str

    peak_gate1_score: float
    peak_unknown_margin: float
    active_gate1_scorers: List[str]

    regime_pre: int
    regime_post: int
    has_regime_transition: bool
    regime_hijack_detected: bool

    spatial_verdict: Optional[SpatialMomentVerdict]
    peak_ortho_cusum_ratio: float
    ortho_dominant_sensor: Optional[int]
    ortho_dominant_sign: int

    primary_mechanism: str
    mechanism_tags: List[str] = field(default_factory=list)
    diagnostic_grounds: Dict[str, object] = field(default_factory=dict)

    # Governance invariant: never automatically drop or suppress alarms
    suppression_candidate: bool = False
    suppression_candidate_reason: str = ''
    auto_suppressed: bool = False

    def __post_init__(self) -> None:
        if self.auto_suppressed:
            raise ValueError(
                'EpisodeDiagnosisRecord.auto_suppressed must remain False; '
                'record diagnostic grounds and suppression_candidate only.'
            )


def extract_candidate_episodes(
    binary: np.ndarray,
    unknown_mask: np.ndarray,
    ortho_flagged: Optional[np.ndarray] = None,
    gap_tolerance: int = 2,
) -> List[Tuple[int, int]]:
    """Extract inclusive `(start, end)` intervals where any observer is active."""
    active = (np.asarray(binary, dtype=int) > 0) | np.asarray(unknown_mask, dtype=bool)
    if ortho_flagged is not None:
        active = active | np.asarray(ortho_flagged, dtype=bool)

    idx = np.flatnonzero(active)
    if idx.size == 0:
        return []

    episodes: List[List[int]] = [[int(idx[0]), int(idx[0])]]
    for raw_t in idx[1:]:
        t = int(raw_t)
        if t - episodes[-1][1] - 1 <= gap_tolerance:
            episodes[-1][1] = t
        else:
            episodes.append([t, t])
    return [(a, e) for a, e in episodes]


def _find_prev_stable_regime(
    regimes: np.ndarray, unknown: np.ndarray, onset: int, lookback: int = 32
) -> int:
    """Walk backward from `onset - 1` to find the last in-support (`unknown == False`) regime."""
    start = max(0, onset - 1)
    floor = max(0, onset - lookback)
    for t in range(start, floor - 1, -1):
        if not unknown[t]:
            return int(regimes[t])
    return int(regimes[max(0, onset - 3)])


def _build_ring_stream_index(
    X: np.ndarray,
    regimes: np.ndarray,
    clean_bg_mask: np.ndarray,
    spatial_diag: SpatialMomentDiagnosis,
    w_short: int,
    w_long: int,
    lookback_X: Optional[np.ndarray] = None,
    lookback_regimes: Optional[np.ndarray] = None,
) -> Tuple[Optional[CausalRegimeStreamIndex], int]:
    """Build causal stream index (optionally pre-warmed by causal lookback prefix)."""
    if (
        spatial_diag.estimator_mode != 'E_regime_ring_multiresolution'
        or spatial_diag.moments is None
    ):
        return None, 0
    if lookback_X is not None and len(lookback_X) > 0:
        Xp = np.asarray(lookback_X, dtype=np.float64)
        rp = (
            spatial_diag.moments.assign_regimes(Xp)
            if lookback_regimes is None
            else np.asarray(lookback_regimes, dtype=np.int32)
        )
        X_all = np.vstack([Xp, X])
        r_all = np.concatenate([rp, regimes])
        c_all = np.concatenate([np.ones(len(Xp), dtype=bool), clean_bg_mask])
        off = len(Xp)
    else:
        X_all, r_all, c_all, off = X, regimes, clean_bg_mask, 0

    idx_obj = CausalRegimeStreamIndex(
        X_all,
        r_all,
        n_regimes=spatial_diag.moments.n_regimes,
        short_capacity=w_short,
        long_capacity=w_long,
        clean_background_mask=c_all,
        saddle_frames=spatial_diag.ring_saddle_frames,
    )
    return idx_obj, off


def diagnose_episodes(
    X_std: np.ndarray,
    gate1_out: Dict[str, object],
    spatial_diag: SpatialMomentDiagnosis,
    ortho_res: Optional[Union[OrthoCUSUMResult, TwoStageOrthoCUSUMResult]] = None,
    *,
    window_size: Optional[int] = None,
    delay_echo_horizon: int = 20,
    saddle_frames: int = 3,
    spike_max_len: int = 2,
    common_mode_ratio_cut: float = 0.65,
    gap_tolerance: int = 2,
    lookback_X: Optional[np.ndarray] = None,
    lookback_regimes: Optional[np.ndarray] = None,
) -> List[EpisodeDiagnosisRecord]:
    """Build non-suppressing diagnostic records for all candidate episodes."""
    X = np.asarray(X_std, dtype=np.float64)
    n, d = X.shape

    w_short_rec, w_long_rec = spatial_diag.recommended_window_sizes(d)
    win_sz = int(w_short_rec if window_size is None else window_size)

    binary = np.asarray(gate1_out['binary'], dtype=int) > 0
    unknown = np.asarray(gate1_out['unknown_mask'], dtype=bool)
    score = np.asarray(gate1_out['score'], dtype=np.float64)
    regimes = np.asarray(gate1_out['regimes'], dtype=np.int32)
    margin = np.asarray(
        gate1_out.get('severity_margin', np.zeros(n, dtype=np.float64)),
        dtype=np.float64,
    )
    per_scorer: Dict[str, np.ndarray] = gate1_out.get('per_scorer', {})
    thr_per_reg: Dict[int, Dict[str, float]] = gate1_out.get('thresholds_per_regime', {})

    ortho_flag = ortho_res.flagged if ortho_res is not None else np.zeros(n, dtype=bool)
    ortho_ratio = ortho_res.ratio if ortho_res is not None else np.zeros(n, dtype=np.float64)

    clean_bg_mask = (~binary) & (~unknown) & (~ortho_flag)
    ring_index, ring_off = _build_ring_stream_index(
        X,
        regimes,
        clean_bg_mask,
        spatial_diag,
        w_short=win_sz,
        w_long=w_long_rec,
        lookback_X=lookback_X,
        lookback_regimes=lookback_regimes,
    )

    spans = extract_candidate_episodes(
        binary, unknown, ortho_flag, gap_tolerance=gap_tolerance
    )
    records: List[EpisodeDiagnosisRecord] = []

    for ep_id, (a, b) in enumerate(spans):
        dur = b - a + 1
        b_sl = binary[a : b + 1]
        u_sl = unknown[a : b + 1]
        o_sl = ortho_flag[a : b + 1]

        n_bin = int(b_sl.sum())
        n_unk = int(u_sl.sum())
        n_both = int((b_sl & u_sl).sum())
        n_ort = int(o_sl.sum())

        if n_bin > 0 and n_unk > 0:
            origin = 'binary_and_unknown'
        elif n_unk > 0:
            origin = 'unknown_only'
        elif n_bin > 0:
            origin = 'binary_only'
        else:
            origin = 'ortho_cusum_recovered'

        fired_scorers: List[str] = []
        for s_name, raw_arr in per_scorer.items():
            if thr_per_reg:
                hit = any(
                    raw_arr[t] >= thr_per_reg.get(int(regimes[t]), {}).get(s_name, float('inf'))
                    for t in range(a, b + 1)
                )
            else:
                hit = False
            if hit:
                fired_scorers.append(s_name)

        prev_stable = _find_prev_stable_regime(regimes, unknown, a)
        pre_idx = max(0, a - 3)
        onset_settle_idx = min(n - 1, a + saddle_frames)
        settle_idx = min(n - 1, max(b + 1, a + saddle_frames))
        reg_pre = int(regimes[pre_idx])
        reg_onset_post = int(regimes[onset_settle_idx])
        reg_post = int(regimes[settle_idx])
        onset_transition = (reg_pre != reg_onset_post) or (
            len(np.unique(regimes[max(0, a - 2) : min(n, a + saddle_frames + 1)])) > 1
        )
        raw_transition = onset_transition or (reg_pre != reg_post)

        if onset_transition and (a + saddle_frames + win_sz <= n):
            w_start = a + saddle_frames
            anchor = w_start + win_sz - 1
        else:
            peak_offset = int(np.argmax(score[a : b + 1] + np.maximum(margin[a : b + 1], 0.0)))
            anchor = max(min(b, a + max(peak_offset, min(dur - 1, win_sz - 1))), win_sz - 1)
            anchor = min(anchor, n - 1)
            w_start = max(0, anchor - win_sz + 1)

        X_win = X[w_start : anchor + 1]
        reg_win = regimes[w_start : anchor + 1]

        # Long coupling window for Mode D (`D_multiresolution`) or Causal Ring Query for Mode E
        X_long = None
        reg_long = None
        rq = None
        if ring_index is not None:
            # Strictly causal horizon: never look 76 frames into the future!
            eval_t = min(n - 1, max(b, a + saddle_frames + 4))
            post_start = min(eval_t, a + saddle_frames) if onset_transition else a
            post_sl = regimes[post_start : eval_t + 1]
            if post_sl.size == 0:
                post_sl = regimes[a : eval_t + 1]
            u_p, c_p = np.unique(post_sl, return_counts=True)
            target_k = int(u_p[int(np.argmax(c_p))])
            rq = ring_index.query_at(
                target_k,
                eval_t=ring_off + eval_t,
                episode_start=ring_off + a,
                moments=spatial_diag.moments,
            )
        elif spatial_diag.estimator_mode == 'D_multiresolution' and w_long_rec > win_sz:
            if onset_transition and (a + saddle_frames + w_long_rec <= n):
                ls = a + saddle_frames
                le = ls + w_long_rec - 1
            else:
                le = min(n - 1, max(anchor, w_long_rec - 1))
                ls = max(0, le - w_long_rec + 1)
            if le - ls + 1 >= win_sz:
                X_long = X[ls : le + 1]
                reg_long = regimes[ls : le + 1]

        sp_verdict = spatial_diag.diagnose(
            X_win,
            regimes=reg_win,
            long_window=X_long,
            long_regimes=reg_long,
            ring_query=rq,
            prev_stable_regime=prev_stable,
        )

        disagree = sp_verdict.regime_disagreement
        disagree_type = disagree.disagreement_type if disagree is not None else 'none'
        hijack = bool(
            sp_verdict.regime_hijack_detected
            or disagree_type == 'location_hijack'
            or (
                raw_transition
                and n_unk > saddle_frames
                and sp_verdict.covariance_matched_regime == reg_pre
                and disagree_type != 'cross_regime_covariance_mutation'
            )
        )
        has_transition = bool(
            raw_transition
            and not hijack
            and disagree_type != 'cross_regime_covariance_mutation'
        )

        peak_ort = float(ortho_ratio[a : b + 1].max()) if ortho_res is not None else 0.0
        if ortho_res is not None and len(ortho_ratio[a : b + 1]) > 0:
            t_ort = a + int(np.argmax(ortho_ratio[a : b + 1]))
            ort_sensor = int(ortho_res.dominant_sensor[t_ort])
            ort_sign = int(ortho_res.dominant_sign[t_ort])
        else:
            ort_sensor = None
            ort_sign = 0

        dev_a = set(sp_verdict.deviated_components_a) if sp_verdict.decided else set()
        dev_b = set(sp_verdict.deviated_components_b) if sp_verdict.decided else set()

        has_variance_b = 'variance' in dev_b
        has_variance_a = 'variance' in dev_a
        has_variance = has_variance_b or has_variance_a
        has_coupling = ('coupling' in dev_b) or (
            ('coupling' in dev_a) and not has_variance_b
        )
        has_location = ('location' in dev_a) or ('location' in dev_b)
        has_temporal = ('temporal' in dev_b) or ('temporal' in dev_a)
        has_chimera = disagree_type in ('cross_regime_covariance_mutation', 'chimera_mismatch')
        cm_ratio = sp_verdict.common_mode_energy_ratio

        sustained_unknown = (n_unk > saddle_frames) or (not has_transition and n_unk > 0)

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
            if cm_ratio >= common_mode_ratio_cut:
                tags.append(COMMON_MODE_LOCATION_SHIFT)
            else:
                if SENSOR_VARIANCE_OR_SHIFT not in tags:
                    tags.append(SENSOR_VARIANCE_OR_SHIFT)
        if n_ort > 0 and COMMON_MODE_LOCATION_SHIFT not in tags:
            tags.append(DIFFERENTIAL_DRIFT)

        transition_subcause = 'none'
        if has_transition:
            has_structural_moment_dev = (
                has_coupling or has_temporal or has_variance or has_chimera
            )
            if has_structural_moment_dev or sustained_unknown:
                if has_structural_moment_dev and sustained_unknown:
                    transition_subcause = 'structural_moment_and_unknown'
                elif has_structural_moment_dev:
                    transition_subcause = 'structural_moment_only'
                else:
                    transition_subcause = 'sustained_unknown_only'
                tags.insert(0, TRANSITION_PLUS_DEVIATION)
            elif dur <= delay_echo_horizon + 6:
                transition_subcause = 'clean_settled_echo'
                tags = [TRANSITION_ECHO]

        if not tags:
            if dur <= spike_max_len and n_unk == 0 and len(fired_scorers) <= 1:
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

        records.append(
            EpisodeDiagnosisRecord(
                episode_id=ep_id,
                start_frame=a,
                end_frame=b,
                duration=dur,
                n_binary_frames=n_bin,
                n_unknown_frames=n_unk,
                n_both_binary_and_unknown=n_both,
                n_ortho_cusum_frames=n_ort,
                primary_channel_origin=origin,
                peak_gate1_score=float(score[a : b + 1].max()),
                peak_unknown_margin=float(margin[a : b + 1].max()),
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
        )

    return records


@dataclass
class EpisodeLifecycleDecision:
    """Counterfactual management decision for one episode (online causal vs ex-post)."""

    episode_id: int
    start_frame: int
    end_frame: int
    primary_mechanism: str
    policy_mode: str                  # 'online_causal' or 'ex_post'
    action: str                       # hold_resolved_*, aggregate_*, promote_*, escalate_*
    emits_notification: bool          # True if a primary operator notification is emitted
    attached_to_ticket_id: Optional[int]
    notification_frame: Optional[int] # causal frame `t >= start_frame` when notification emits
    notification_delay_frames: int    # `notification_frame - start_frame` (0 if immediate)
    rationale: str


def simulate_episode_management(
    records: Sequence[EpisodeDiagnosisRecord],
    gate1_out: Dict[str, object],
    X_std: Optional[np.ndarray] = None,
    spatial_diag: Optional[SpatialMomentDiagnosis] = None,
    *,
    policy_mode: str = 'online_causal',
    spike_hold_frames: int = 2,
    echo_hold_frames: int = 8,
    shift_coalesce_gap: int = 48,
    multi_coalesce_gap: int = 16,
    lookback_X: Optional[np.ndarray] = None,
    lookback_regimes: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Counterfactual prototype of episode aggregation, holding, and promotion (Section 5)."""
    if policy_mode not in ('online_causal', 'ex_post'):
        raise ValueError(f'unknown policy_mode {policy_mode!r}')

    binary = np.asarray(gate1_out['binary'], dtype=int) > 0
    unknown = np.asarray(gate1_out['unknown_mask'], dtype=bool)
    regimes = np.asarray(gate1_out['regimes'], dtype=np.int32)
    per_scorer: Dict[str, np.ndarray] = gate1_out.get('per_scorer', {})
    thr_per_reg: Dict[int, Dict[str, float]] = gate1_out.get('thresholds_per_regime', {})
    n_total = len(binary)

    X = np.asarray(X_std, dtype=np.float64) if X_std is not None else None
    sim_ring_index: Optional[CausalRegimeStreamIndex] = None
    sim_ring_off = 0
    if (
        X is not None
        and spatial_diag is not None
        and spatial_diag.estimator_mode == 'E_regime_ring_multiresolution'
    ):
        ws_rec, wl_rec = spatial_diag.recommended_window_sizes(X.shape[1])
        sim_ring_index, sim_ring_off = _build_ring_stream_index(
            X,
            regimes,
            (~binary) & (~unknown),
            spatial_diag,
            w_short=ws_rec,
            w_long=wl_rec,
            lookback_X=lookback_X,
            lookback_regimes=lookback_regimes,
        )

    def _scorers_at(t: int) -> int:
        if not thr_per_reg or not per_scorer:
            return int(binary[t])
        rk = thr_per_reg.get(int(regimes[t]), {})
        return sum(1 for sn, arr in per_scorer.items() if arr[t] >= rk.get(sn, float('inf')))

    def _causal_window_consistent(t_end: int, ep_start: Optional[int] = None) -> bool:
        if X is None or spatial_diag is None:
            return True
        w_sz = spatial_diag.recommended_window_sizes(X.shape[1])[0]
        if t_end + 1 < 4:
            return True
        ws = max(0, t_end + 1 - w_sz)
        rq = None
        if sim_ring_index is not None:
            rq = sim_ring_index.query_at(
                int(regimes[t_end]),
                eval_t=sim_ring_off + t_end,
                episode_start=None if ep_start is None else (sim_ring_off + ep_start),
                moments=spatial_diag.moments,
            )
        v = spatial_diag.diagnose(
            X[ws : t_end + 1], regimes=regimes[ws : t_end + 1], ring_query=rq
        )
        return v.outcome != DEVIATION

    decisions: List[EpisodeLifecycleDecision] = []
    active_shift_ticket: Optional[Tuple[int, int, int]] = None  # (ticket_ep_id, last_end, sign_dir)
    active_multi_ticket: Optional[Tuple[int, int]] = None       # (ticket_ep_id, last_end)

    for rec in records:
        a, b, dur = rec.start_frame, rec.end_frame, rec.duration
        tags = rec.mechanism_tags
        primary = rec.primary_mechanism

        # --- Determine causal hold & resolution vs promotion frame ---
        resolved_action: Optional[str] = None
        notify_t = a

        if policy_mode == 'ex_post':
            if primary == TRANSITION_ECHO and len(tags) == 1:
                resolved_action = ACTION_HOLD_RESOLVED_ECHO
            elif primary == ISOLATED_SPIKE and len(tags) == 1:
                resolved_action = ACTION_HOLD_RESOLVED_SPIKE
            notify_t = a
        else:
            # STRICTLY CAUSAL ONLINE LOGIC (uses ONLY frames <= t!)
            reg_prev_a = int(regimes[max(0, a - 1)])
            onset_is_switch = int(regimes[a]) != reg_prev_a or (
                a >= 2 and int(regimes[a]) != int(regimes[a - 2])
            )
            onset_single_spike_like = (
                not onset_is_switch
                and not bool(unknown[a])
                and _scorers_at(a) <= 1
                and rec.n_ortho_cusum_frames == 0
            )

            if onset_single_spike_like:
                promoted_early = None
                for dt in range(1, spike_hold_frames + 1):
                    t_chk = a + dt
                    if t_chk > b:
                        break
                    if bool(unknown[t_chk]) or _scorers_at(t_chk) > 1:
                        promoted_early = t_chk
                        break
                if promoted_early is not None:
                    notify_t = promoted_early
                elif dur <= spike_hold_frames and _causal_window_consistent(b, ep_start=a):
                    resolved_action = ACTION_HOLD_RESOLVED_SPIKE
                else:
                    notify_t = min(b, a + spike_hold_frames)
            elif onset_is_switch:
                t_eval = min(n_total - 1, a + echo_hold_frames)
                still_active_after_hold = b > t_eval
                unk_persists = bool(np.any(unknown[min(n_total, a + 3) : t_eval + 1]))
                if (
                    not still_active_after_hold
                    and not unk_persists
                    and _causal_window_consistent(t_eval, ep_start=a)
                ):
                    resolved_action = ACTION_HOLD_RESOLVED_ECHO
                else:
                    notify_t = min(b, a + min(3, echo_hold_frames)) if unk_persists else min(b, t_eval)

        if resolved_action is not None:
            decisions.append(
                EpisodeLifecycleDecision(
                    episode_id=rec.episode_id,
                    start_frame=a,
                    end_frame=b,
                    primary_mechanism=primary,
                    policy_mode=policy_mode,
                    action=resolved_action,
                    emits_notification=False,
                    attached_to_ticket_id=None,
                    notification_frame=None,
                    notification_delay_frames=0,
                    rationale=f'{policy_mode}: resolved during hold window without escalation',
                )
            )
            continue

        delay = max(0, int(notify_t - a))

        # --- Mechanism-specific Aggregation / Promotion / Escalation ---
        is_multi = (len(tags) >= 2) or (primary == TRANSITION_PLUS_DEVIATION)
        if is_multi:
            if active_multi_ticket is not None and (a - active_multi_ticket[1]) <= multi_coalesce_gap:
                t_id = active_multi_ticket[0]
                active_multi_ticket = (t_id, b)
                decisions.append(
                    EpisodeLifecycleDecision(
                        episode_id=rec.episode_id,
                        start_frame=a,
                        end_frame=b,
                        primary_mechanism=primary,
                        policy_mode=policy_mode,
                        action=ACTION_AGGREGATE_UPDATE,
                        emits_notification=False,
                        attached_to_ticket_id=t_id,
                        notification_frame=None,
                        notification_delay_frames=0,
                        rationale=f'Coalesced into active multi-mechanism incident #{t_id}',
                    )
                )
            else:
                active_multi_ticket = (rec.episode_id, b)
                decisions.append(
                    EpisodeLifecycleDecision(
                        episode_id=rec.episode_id,
                        start_frame=a,
                        end_frame=b,
                        primary_mechanism=primary,
                        policy_mode=policy_mode,
                        action=ACTION_ESCALATE_MULTI,
                        emits_notification=True,
                        attached_to_ticket_id=rec.episode_id,
                        notification_frame=notify_t,
                        notification_delay_frames=delay,
                        rationale=f'Multi-mechanism coexistence {tags}: high-priority escalation',
                    )
                )
        elif primary == COMMON_MODE_LOCATION_SHIFT:
            loc_dir = 0
            if rec.spatial_verdict is not None and rec.spatial_verdict.top_location_sensors:
                loc_dir = 1 if rec.spatial_verdict.top_location_sensors[0][1] >= 0 else -1
            if (
                active_shift_ticket is not None
                and (a - active_shift_ticket[1]) <= shift_coalesce_gap
                and (active_shift_ticket[2] == loc_dir or loc_dir == 0)
            ):
                t_id = active_shift_ticket[0]
                active_shift_ticket = (t_id, b, active_shift_ticket[2])
                decisions.append(
                    EpisodeLifecycleDecision(
                        episode_id=rec.episode_id,
                        start_frame=a,
                        end_frame=b,
                        primary_mechanism=primary,
                        policy_mode=policy_mode,
                        action=ACTION_AGGREGATE_UPDATE,
                        emits_notification=False,
                        attached_to_ticket_id=t_id,
                        notification_frame=None,
                        notification_delay_frames=0,
                        rationale=f'Aggregated into sustained location-shift ticket #{t_id}',
                    )
                )
            else:
                active_shift_ticket = (rec.episode_id, b, loc_dir)
                decisions.append(
                    EpisodeLifecycleDecision(
                        episode_id=rec.episode_id,
                        start_frame=a,
                        end_frame=b,
                        primary_mechanism=primary,
                        policy_mode=policy_mode,
                        action=ACTION_AGGREGATE_SHIFT_PRIMARY,
                        emits_notification=True,
                        attached_to_ticket_id=rec.episode_id,
                        notification_frame=notify_t,
                        notification_delay_frames=delay,
                        rationale='Primary notification for sustained common-mode location shift',
                    )
                )
        elif primary in (COUPLING_CHANGE, REGIME_DISAGREEMENT_CHIMERA):
            decisions.append(
                EpisodeLifecycleDecision(
                    episode_id=rec.episode_id,
                    start_frame=a,
                    end_frame=b,
                    primary_mechanism=primary,
                    policy_mode=policy_mode,
                    action=ACTION_PROMOTE_COUPLING,
                    emits_notification=True,
                    attached_to_ticket_id=rec.episode_id,
                    notification_frame=notify_t,
                    notification_delay_frames=delay,
                    rationale='Spatial coupling departure promoted with Path B pair localization',
                )
            )
        elif primary == TEMPORAL_DYNAMICS_CHANGE:
            decisions.append(
                EpisodeLifecycleDecision(
                    episode_id=rec.episode_id,
                    start_frame=a,
                    end_frame=b,
                    primary_mechanism=primary,
                    policy_mode=policy_mode,
                    action=ACTION_PROMOTE_TEMPORAL,
                    emits_notification=True,
                    attached_to_ticket_id=rec.episode_id,
                    notification_frame=notify_t,
                    notification_delay_frames=delay,
                    rationale='1-lag temporal roughness/lead-lag departure promoted',
                )
            )
        else:
            decisions.append(
                EpisodeLifecycleDecision(
                    episode_id=rec.episode_id,
                    start_frame=a,
                    end_frame=b,
                    primary_mechanism=primary,
                    policy_mode=policy_mode,
                    action=ACTION_PROMOTE_SINGLE,
                    emits_notification=True,
                    attached_to_ticket_id=rec.episode_id,
                    notification_frame=notify_t,
                    notification_delay_frames=delay,
                    rationale=f'Promoted single-mechanism episode ({primary})',
                )
            )

    action_counts: Dict[str, int] = {}
    delays: List[int] = []
    n_notified = 0
    n_held_resolved = 0
    n_aggregated_updates = 0
    # Active ticket spans (including attached aggregated updates!) for recall accounting
    ticket_spans: Dict[int, List[Tuple[int, int]]] = {}

    for dec in decisions:
        action_counts[dec.action] = action_counts.get(dec.action, 0) + 1
        if dec.emits_notification:
            n_notified += 1
            delays.append(dec.notification_delay_frames)
        elif dec.action in (ACTION_HOLD_RESOLVED_ECHO, ACTION_HOLD_RESOLVED_SPIKE):
            n_held_resolved += 1
        elif dec.action == ACTION_AGGREGATE_UPDATE:
            n_aggregated_updates += 1

        if dec.attached_to_ticket_id is not None:
            ticket_spans.setdefault(dec.attached_to_ticket_id, []).append(
                (dec.start_frame, dec.end_frame)
            )

    active_managed_frames: set = set()
    for spans_list in ticket_spans.values():
        for sa, sb in spans_list:
            active_managed_frames.update(range(sa, sb + 1))

    return {
        'policy_mode': policy_mode,
        'n_raw_episodes': len(records),
        'n_emitted_notifications': n_notified,
        'n_held_resolved_quietly': n_held_resolved,
        'n_aggregated_followup_updates': n_aggregated_updates,
        'notification_reduction_ratio': round(
            1.0 - (n_notified / float(max(len(records), 1))), 4
        ),
        'action_counts': action_counts,
        'promotion_delay_frames': {
            'mean': round(float(np.mean(delays)), 3) if delays else 0.0,
            'median': round(float(np.median(delays)), 3) if delays else 0.0,
            'p95': round(float(np.percentile(delays, 95)), 3) if delays else 0.0,
            'max': int(max(delays)) if delays else 0,
            'n_delayed_gt_0': int(sum(1 for d_val in delays if d_val > 0)),
        },
        'decisions': decisions,
        'active_managed_frames': active_managed_frames,
    }
