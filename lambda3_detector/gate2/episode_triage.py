"""Episode-Level Diagnostic Triage & Candidate Suppression Recorder (Cycle 2 Redesign).

Connects frozen Gate 1 (`binary` and `unknown` kept semantically distinct),
`SpatialMomentDiagnosis` (Hypothesis 2, Dual-Path A & B), and
`OrthogonalComplementCUSUM` (Hypothesis 3, `1^perp` dynamic recovery) at the
episode level.

Cycle 2 (`v2`) refinements from `v1` experimental findings:
  1. **Coordinate-Mixing Respect in Coupling Attribution**:
     Path A's full ZCA whitening mixes correlated sensor coordinates, so a pure
     single-sensor variance inflation (`D3a`) produces large whitened off-diagonal
     entries in Path A while Path B's Fisher-z correlation (`coupling`) remains
     consistent and Path B's `variance` pinpoints the single sensor. `v2` never
     attributes `COUPLING_CHANGE` from Path A alone when Path B explains the
     departure as marginal `variance` with intact correlation.
  2. **Regime-Hijack Disambiguation**:
     When a location shift pushes `x_t` across a GMM boundary into another
     cluster `k'` (`unknown=True`), `sp_verdict.regime_hijack_detected` recognizes
     that centered covariance still matches `k_pre`, preventing a pure location
     shift (`D4`) from being misread as a physical regime transition.
  3. **Post-Switch Settled-Window Evaluation**:
     For genuine regime transitions (`k_pre != k_post`), `v2` checks a settled
     post-switch window (skipping 2 transition-saddle frames) to distinguish a
     clean `TRANSITION_ECHO` (`D5`, where `unknown` clears after the saddle and
     destination covariance is consistent) from `TRANSITION_PLUS_DEVIATION` (`D6`).
  4. **No Automatic Alarm Suppression**:
     `auto_suppressed` is structurally fixed to `False`; suppression candidates
     are recorded for joint policy design without dropping any alarm.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from .ortho_cusum import OrthoCUSUMResult, TwoStageOrthoCUSUMResult
from .spatial_moment import SpatialMomentDiagnosis, SpatialMomentVerdict

TRANSITION_ECHO = 'transition_echo'
TRANSITION_PLUS_DEVIATION = 'transition_plus_deviation'
ISOLATED_SPIKE = 'isolated_spike'
COMMON_MODE_LOCATION_SHIFT = 'common_mode_location_shift'
SENSOR_VARIANCE_OR_SHIFT = 'sensor_variance_or_shift'
COUPLING_CHANGE = 'coupling_change'
TEMPORAL_DYNAMICS_CHANGE = 'temporal_dynamics_change'
DIFFERENTIAL_DRIFT = 'differential_drift'
UNCLASSIFIED_ALARM = 'unclassified_alarm'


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

    # Gate 1 context
    peak_gate1_score: float
    peak_unknown_margin: float
    active_gate1_scorers: List[str]
    regime_pre: int
    regime_post: int
    has_regime_transition: bool
    regime_hijack_detected: bool

    # Spatial second-moment & OrthoCUSUM evidence
    spatial_verdict: Optional[SpatialMomentVerdict]
    peak_ortho_cusum_ratio: float
    ortho_dominant_sensor: Optional[int]
    ortho_dominant_sign: int

    # Mathematical mechanism attribution
    primary_mechanism: str
    mechanism_tags: List[str] = field(default_factory=list)
    diagnostic_grounds: Dict[str, object] = field(default_factory=dict)

    # Candidate logging ONLY — auto_suppressed is structurally fixed to False
    suppression_candidate: bool = False
    suppression_candidate_reason: str = ''
    auto_suppressed: bool = False

    def __post_init__(self) -> None:
        if self.auto_suppressed is not False:
            raise ValueError(
                'auto_suppressed must remain False: mathematical explanation is '
                'not physical harmlessness, so prototype triage never drops alarms.'
            )


def extract_candidate_episodes(
    binary: np.ndarray,
    unknown: np.ndarray,
    ortho_flagged: Optional[np.ndarray] = None,
    gap_tolerance: int = 2,
) -> List[Tuple[int, int]]:
    """Find contiguous episodes where ANY observer (`binary`, `unknown`, or `ortho`) fired."""
    b = np.asarray(binary, dtype=bool)
    u = np.asarray(unknown, dtype=bool)
    active = b | u
    if ortho_flagged is not None:
        active = active | np.asarray(ortho_flagged, dtype=bool)

    idx = np.flatnonzero(active)
    if idx.size == 0:
        return []

    episodes: List[List[int]] = [[int(idx[0]), int(idx[0])]]
    for t in idx[1:]:
        ti = int(t)
        if ti - episodes[-1][1] - 1 <= gap_tolerance:
            episodes[-1][1] = ti
        else:
            episodes.append([ti, ti])
    return [(a, e) for a, e in episodes]


def diagnose_episodes(
    X_std: np.ndarray,
    gate1_out: Dict[str, object],
    spatial_diag: SpatialMomentDiagnosis,
    ortho_res: Optional[Union[OrthoCUSUMResult, TwoStageOrthoCUSUMResult]] = None,
    *,
    window_size: int = 32,
    delay_echo_horizon: int = 20,
    saddle_frames: int = 3,
    spike_max_len: int = 2,
    common_mode_ratio_cut: float = 0.65,
    gap_tolerance: int = 2,
) -> List[EpisodeDiagnosisRecord]:
    """Build non-suppressing diagnostic records for all candidate episodes."""
    X = np.asarray(X_std, dtype=np.float64)
    n, _ = X.shape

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

        # Window placement: when a regime transition occurred AT episode onset `a`,
        # place a settled post-onset window `[a + saddle : a + saddle + W]` so pre/post
        # step boundary frames do not contaminate covariance estimation. Avoid pushing
        # the window past `b` when the regime only changed AFTER `b` (step-off).
        if onset_transition and (a + saddle_frames + window_size <= n):
            w_start = a + saddle_frames
            anchor = w_start + window_size - 1
        else:
            peak_offset = int(np.argmax(score[a : b + 1] + np.maximum(margin[a : b + 1], 0.0)))
            anchor = max(min(b, a + max(peak_offset, min(dur - 1, window_size - 1))), window_size - 1)
            anchor = min(anchor, n - 1)
            w_start = max(0, anchor - window_size + 1)

        X_win = X[w_start : anchor + 1]
        reg_win = regimes[w_start : anchor + 1]
        sp_verdict = spatial_diag.diagnose(X_win, regimes=reg_win)

        # If centered covariance still matches `reg_pre` despite MAP jumping to `reg_post`
        # under `unknown`, it is regime hijacking by a mean shift, NOT a real regime switch!
        hijack = bool(
            sp_verdict.regime_hijack_detected
            or (raw_transition and n_unk > saddle_frames and sp_verdict.covariance_matched_regime == reg_pre)
        )
        has_transition = bool(raw_transition and not hijack)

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
        # Respect Path B coordinate decoupling: do NOT call Path A's ZCA-mixed off-diagonal
        # a physical `COUPLING_CHANGE` when Path B shows pure marginal variance inflation!
        has_coupling = ('coupling' in dev_b) or (
            ('coupling' in dev_a) and not has_variance_b
        )
        has_location = ('location' in dev_a) or ('location' in dev_b)
        has_temporal = ('temporal' in dev_b) or ('temporal' in dev_a)
        cm_ratio = sp_verdict.common_mode_energy_ratio

        # Persistent unknown beyond a brief transition saddle
        sustained_unknown = (n_unk > saddle_frames) or (not has_transition and n_unk > 0)

        tags: List[str] = []
        if has_coupling:
            tags.append(COUPLING_CHANGE)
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

        if has_transition:
            if has_coupling or has_temporal or has_variance or sustained_unknown:
                tags.insert(0, TRANSITION_PLUS_DEVIATION)
            elif dur <= delay_echo_horizon + 6:
                # Clean transition echo: destination settled window is structurally consistent!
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
                'regime_pre': reg_pre,
                'regime_post': reg_post,
                'has_regime_transition': has_transition,
                'regime_hijack_detected': hijack,
                'covariance_matched_regime': sp_verdict.covariance_matched_regime,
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
