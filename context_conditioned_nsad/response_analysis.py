"""Stage 2 — Command-Response Trajectory & Inter-Resource Coupling Structure Analysis.

Analyzes the physical and statistical response of server telemetry `x_t` to known causal
scheduling/placement commands `c_t`:
  1. Pre/post-batch-start step response trajectories (`dt in [-60s .. +180s]`)
  2. Post-batch-completion recovery & settling trajectories (`dt in [0s .. +180s]`)
  3. Conditional response distribution `p_N(x_t | request_tier)` vs requested capacity
     (demonstrating that resource requests define conditional normal distributions rather
     than zero-mean servo setpoints)
  4. Intra-context inter-resource correlation matrices `R_c` (`cpu`, `mem`, `net_in`,
     `net_out`, `disk_io`) and Fisher-z structural differences across contexts
  5. Event-aligned response envelope `(event_type, elapsed_bucket, context)` fitted
     strictly on Reference `[0, t_ref_end)` and out-of-sample Evaluation response-deviation
     attribution across Gate 1's 6 observers, Gate 2 `SpatialMomentDiagnosis`,
     `TwoStageOrthoCUSUM`, and `frozen_cumulative_ledger`.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, List, Sequence, Tuple

import numpy as np

from lambda3_detector.gate2 import StreamingEngineChunkResult

from .alibaba_adapter import CausalMachineStream


START_DT_BUCKETS: Tuple[Tuple[str, int, int], ...] = (
    ("pre_60_30s", -60, -30),
    ("pre_30_0s", -30, 0),
    ("onset_0_10s", 0, 10),
    ("ramp_10_30s", 10, 30),
    ("active_30_60s", 30, 60),
    ("active_60_120s", 60, 120),
    ("active_120_180s", 120, 180),
)

SETTLE_DT_BUCKETS: Tuple[Tuple[str, int, int], ...] = (
    ("just_ended_0_10s", 0, 10),
    ("decay_10_30s", 10, 30),
    ("settling_30_60s", 30, 60),
    ("settled_60_120s", 60, 120),
    ("settled_120_180s", 120, 180),
)


def _safe_corrcoef(X_sub: np.ndarray) -> np.ndarray:
    """Compute `(d, d)` Pearson correlation matrix safely with zero-variance protection."""
    d = X_sub.shape[1]
    if len(X_sub) < 5:
        return np.eye(d, dtype=np.float64)
    mu = X_sub.mean(axis=0)
    xc = X_sub - mu
    sd = np.sqrt(np.mean(xc * xc, axis=0))
    active = sd > 1e-9
    R = np.eye(d, dtype=np.float64)
    if np.sum(active) < 2:
        return R
    idx = np.where(active)[0]
    xn = xc[:, idx] / sd[idx]
    sub_r = (xn.T @ xn) / float(len(X_sub))
    sub_r = np.clip(sub_r, -1.0, 1.0)
    np.fill_diagonal(sub_r, 1.0)
    for a_i, r_i in enumerate(idx):
        for a_j, r_j in enumerate(idx):
            R[r_i, r_j] = sub_r[a_i, a_j]
    return R


def analyze_machine_command_response(
    stream: CausalMachineStream,
    *,
    tag_schema: str = "C2_batch_plan_tier",
    t_ref_end: int = 259200,
    t_cal_end: int = 345600,
    eval_results_by_arm: Dict[str, StreamingEngineChunkResult] | None = None,
    valid_offset_by_arm: Dict[str, int] | None = None,
) -> Dict[str, object]:
    """Compute Stage 2 command-response profiles and per-observer reaction attribution."""
    ts = stream.timestamps
    X = stream.X
    tags = stream.tags_by_schema[tag_schema]
    n, d = X.shape
    finite_rows = np.all(np.isfinite(X), axis=1)

    ref_mask = (ts < t_ref_end) & finite_rows
    eval_mask = (ts >= t_cal_end) & finite_rows

    # 1. Conditional resource consumption vs requested batch plan_cpu tiers (Reference vs Eval)
    tier_profiles: Dict[str, Dict[str, object]] = {}
    for split_name, smask in (("reference", ref_mask), ("evaluation", eval_mask)):
        by_tag: Dict[str, List[int]] = defaultdict(list)
        for i in np.where(smask)[0]:
            by_tag[tags[i]].append(int(i))
        split_prof = {}
        for tg, idxs in sorted(by_tag.items()):
            arr = np.asarray(idxs, dtype=np.int64)
            X_tg = X[arr]
            pcpu_tg = stream.active_batch_plan_cpu[arr]
            R_tg = _safe_corrcoef(X_tg)
            split_prof[tg] = {
                "n_frames": int(len(arr)),
                "plan_cpu_cores_median": float(np.median(pcpu_tg) / 100.0),
                "plan_cpu_cores_p90": float(np.percentile(pcpu_tg, 90.0) / 100.0),
                "telemetry_median": [float(x) for x in np.median(X_tg, axis=0)],
                "telemetry_iqr": [
                    float(x)
                    for x in (np.percentile(X_tg, 75.0, axis=0) - np.percentile(X_tg, 25.0, axis=0))
                ],
                "telemetry_p95": [float(x) for x in np.percentile(X_tg, 95.0, axis=0)],
                "corr_matrix": [[round(float(v), 4) for v in row] for row in R_tg],
            }
        tier_profiles[split_name] = split_prof

    # 2. Batch-start step-response envelope (-60s .. +180s around clean idle -> active starts)
    clean_start_indices = [
        i
        for i in range(1, n)
        if bool(stream.batch_start_edge_mask[i]) and stream.active_batch_count[i - 1] == 0
    ]
    ref_start_buckets: Dict[str, List[np.ndarray]] = defaultdict(list)
    eval_start_buckets: Dict[str, List[Tuple[int, np.ndarray]]] = defaultdict(list)

    for s_idx in clean_start_indices:
        t0 = int(ts[s_idx])
        is_ref = t0 < t_ref_end
        is_eval = t0 >= t_cal_end
        if not (is_ref or is_eval):
            continue
        # Scan small neighborhood [s_idx - 12 .. s_idx + 25]
        lo_i = max(0, s_idx - 12)
        hi_i = min(n, s_idx + 26)
        for j in range(lo_i, hi_i):
            if not bool(finite_rows[j]):
                continue
            dt = int(ts[j]) - t0
            for bname, b_lo, b_hi in START_DT_BUCKETS:
                if (b_lo <= dt < b_hi) if b_lo < 0 else (b_lo <= dt <= b_hi):
                    if is_ref and ts[j] < t_ref_end:
                        ref_start_buckets[bname].append(X[j])
                    elif is_eval and ts[j] >= t_cal_end:
                        eval_start_buckets[bname].append((j, X[j]))
                    break

    # 3. Post-completion settling envelope (0s .. +180s after returning to idle `active_batch_count == 0`)
    ref_settle_buckets: Dict[str, List[np.ndarray]] = defaultdict(list)
    eval_settle_buckets: Dict[str, List[Tuple[int, np.ndarray]]] = defaultdict(list)
    for i in range(n):
        if not bool(finite_rows[i]) or stream.active_batch_count[i] != 0:
            continue
        de = int(stream.elapsed_since_batch_end[i])
        if de < 0 or de > 180:
            continue
        for bname, b_lo, b_hi in SETTLE_DT_BUCKETS:
            if b_lo <= de <= b_hi:
                if ts[i] < t_ref_end:
                    ref_settle_buckets[bname].append(X[i])
                elif ts[i] >= t_cal_end:
                    eval_settle_buckets[bname].append((i, X[i]))
                break

    def _summarize_envelope(
        ref_map: Dict[str, List[np.ndarray]],
        eval_map: Dict[str, List[Tuple[int, np.ndarray]]],
        bucket_defs: Sequence[Tuple[str, int, int]],
    ) -> Dict[str, object]:
        out_env = {}
        for bname, _lo, _hi in bucket_defs:
            r_list = ref_map.get(bname, [])
            e_list = eval_map.get(bname, [])
            if len(r_list) >= 10:
                R_arr = np.stack(r_list, axis=0)
                mu_r = R_arr.mean(axis=0)
                sd_r = np.maximum(R_arr.std(axis=0), 0.5)
            else:
                mu_r = None
                sd_r = None

            exceed_3sigma_rate = float("nan")
            eval_mean = None
            if e_list:
                E_arr = np.stack([x for _idx, x in e_list], axis=0)
                eval_mean = [round(float(v), 3) for v in E_arr.mean(axis=0)]
                if mu_r is not None and sd_r is not None:
                    z_max = np.max(np.abs((E_arr - mu_r) / sd_r), axis=1)
                    exceed_3sigma_rate = float(np.mean(z_max > 3.5))

            out_env[bname] = {
                "ref_samples": len(r_list),
                "eval_samples": len(e_list),
                "ref_mean": [round(float(v), 3) for v in mu_r] if mu_r is not None else None,
                "ref_sd": [round(float(v), 3) for v in sd_r] if sd_r is not None else None,
                "eval_mean": eval_mean,
                "eval_trajectory_exceed_3p5sigma_rate": (
                    round(exceed_3sigma_rate, 5) if np.isfinite(exceed_3sigma_rate) else None
                ),
            }
        return out_env

    start_envelope = _summarize_envelope(ref_start_buckets, eval_start_buckets, START_DT_BUCKETS)
    settle_envelope = _summarize_envelope(ref_settle_buckets, eval_settle_buckets, SETTLE_DT_BUCKETS)

    # 4. Per-observer reaction attribution around routine command transitions vs steady phases
    eval_indices = np.where(ts >= t_cal_end)[0]
    observer_attribution: Dict[str, object] = {}
    if eval_results_by_arm and len(eval_indices) > 0:
        e_start = int(eval_indices[0])
        # Transition window: within [0..30s] of batch start/end or container placement change
        trans_eval_mask = (
            (stream.elapsed_since_batch_start[eval_indices] <= 30)
            | (stream.elapsed_since_batch_end[eval_indices] <= 30)
            | stream.container_change_edge_mask[eval_indices]
        )
        steady_eval_mask = ~trans_eval_mask

        for arm_name, res in eval_results_by_arm.items():
            # `res` corresponds to the Evaluation slice `eval_indices`
            obs = res.observable_mask
            tr_obs = obs & trans_eval_mask
            st_obs = obs & steady_eval_mask

            # Per-scorer raw ratios / firing summary
            g1_bin_tr = float(np.mean(res.gate1_binary[tr_obs] > 0)) if np.any(tr_obs) else 0.0
            g1_bin_st = float(np.mean(res.gate1_binary[st_obs] > 0)) if np.any(st_obs) else 0.0
            g1_unk_tr = float(np.mean(res.gate1_unknown_mask[tr_obs])) if np.any(tr_obs) else 0.0
            g1_unk_st = float(np.mean(res.gate1_unknown_mask[st_obs])) if np.any(st_obs) else 0.0
            g2_rt_tr = float(np.mean(res.realtime_flagged[tr_obs])) if np.any(tr_obs) else 0.0
            g2_rt_st = float(np.mean(res.realtime_flagged[st_obs])) if np.any(st_obs) else 0.0

            obs_rows = np.flatnonzero(obs)
            v_off = int((valid_offset_by_arm or {}).get(arm_name, 0))
            mech_counts: Counter[str] = Counter()
            scorer_ep_counts: Counter[str] = Counter()
            notif_near_trans = 0
            notif_steady = 0
            for ep in res.diagnosed_episodes:
                mech_counts[ep.primary_mechanism] += 1
                for sn in ep.active_gate1_scorers:
                    scorer_ep_counts[sn] += 1
            if len(obs_rows) > 0:
                for dec in res.emitted_notifications:
                    rel_v = min(max(0, int(dec.start_frame) - v_off), len(obs_rows) - 1)
                    a_idx = int(obs_rows[rel_v])
                    if bool(trans_eval_mask[a_idx]):
                        notif_near_trans += 1
                    else:
                        notif_steady += 1

            fin_led = res.frozen_cumulative_ledger[np.isfinite(res.frozen_cumulative_ledger)]
            total_ledger = float(fin_led[-1] - fin_led[0]) if len(fin_led) >= 2 else 0.0

            observer_attribution[arm_name] = {
                "transition_window_frames": int(np.sum(tr_obs)),
                "steady_window_frames": int(np.sum(st_obs)),
                "gate1_binary_rate_transition": round(g1_bin_tr, 6),
                "gate1_binary_rate_steady": round(g1_bin_st, 6),
                "gate1_unknown_rate_transition": round(g1_unk_tr, 6),
                "gate1_unknown_rate_steady": round(g1_unk_st, 6),
                "gate2_ortho_rate_transition": round(g2_rt_tr, 6),
                "gate2_ortho_rate_steady": round(g2_rt_st, 6),
                "episode_mechanisms": dict(mech_counts),
                "gate1_scorer_episode_participation": dict(scorer_ep_counts),
                "emitted_notifications_near_command_transition": notif_near_trans,
                "emitted_notifications_steady_state": notif_steady,
                "eval_cumulative_ledger_gain": round(total_ledger, 4),
            }

    return {
        "machine_id": stream.machine_id,
        "feature_names": list(stream.feature_names),
        "tag_schema": tag_schema,
        "conditional_tier_profiles": tier_profiles,
        "batch_start_step_response_envelope": start_envelope,
        "batch_end_settling_response_envelope": settle_envelope,
        "observer_attribution_by_arm": observer_attribution,
    }
