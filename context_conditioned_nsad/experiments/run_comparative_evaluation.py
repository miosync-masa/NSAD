"""Stages 1, 2 & 3 — Controlled `M0` vs `M1` vs `M2` vs `M3` Comparative Evaluation on Alibaba v2018.

Governance & Hygiene Guarantees:
  1. Strict separation of `--cohort exploratory` (12 exploratory machines) and
     `--cohort confirmation` (36 held-out confirmation machines).
  2. Strict chronological 3-way split per machine:
       - Reference   : `t in [0, 259200)`       (Days 1-3, 72h) -> fits normal structure & tag quantiles
       - Calibration : `t in [259200, 345600)`  (Day 4,    24h) -> out-of-sample `ll_floor` holdout &
                                                                   causal warm-up / stability check
       - Evaluation  : `t in [345600, 691200]`  (Days 5-8, 96h) -> frozen online streaming evaluation
     ZERO thresholds or parameters are ever adjusted after viewing Calibration or Evaluation.
  3. Unlabeled production firing rates on v2018 are reported strictly as `firing_rate` /
     `notification_volume`, NEVER mislabeled as "false alarm rate".
  4. Dispersion reduction reports BOTH Variance Reduction Ratio (`VRR`) and RMS Standard-Deviation
     Reduction Ratio (`SDR`) separately.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
import pathlib
import subprocess
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from context_conditioned_nsad.alibaba_adapter import (
    CausalBatchInterval,
    CausalContainerEvent,
    CausalMachineStream,
    build_causal_machine_stream,
    classify_dag_stage,
)
from context_conditioned_nsad.engine import (
    ContextConditionedNSADEngine,
    OP_CONTEXT_UNSEEN_OR_THIN_HOLD,
    build_frozen_unconditioned_engine,
    fit_context_conditioned_bundle,
)
from context_conditioned_nsad.metrics import compute_conditioning_dispersion_metrics
from context_conditioned_nsad.response_analysis import analyze_machine_command_response

from lambda3_detector.gate2 import (
    OP_OBSERVED_ALARM,
    OP_OBSERVED_NORMAL,
    OP_OBSERVED_UNKNOWN_REGIME,
    OP_UNOBSERVABLE_MISSING,
)

T_REF_END = 259200
T_CAL_END = 345600
STREAM_CHUNK_SIZE = 2048


def load_single_v2018_stream(base_dir: pathlib.Path, mid: str) -> CausalMachineStream:
    """Load and cache strictly causal stream for a single machine `mid` (`<150 MB` RAM)."""
    import pickle

    cache_dir = base_dir / "streams_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    pkl_p = cache_dir / f"{mid}_v2.pkl"
    if pkl_p.exists():
        with pkl_p.open("rb") as pf:
            return pickle.load(pf)

    by_m_dir = base_dir / "by_machine"
    u_file = by_m_dir / f"{mid}_usage.csv"
    i_file = by_m_dir / f"{mid}_intervals.csv"

    usage_rows: List[Tuple[int, List[str]]] = []
    src_u = u_file if u_file.exists() else (base_dir / "cohort_machine_usage.csv")
    with src_u.open("r", encoding="utf-8") as f:
        for r in csv.reader(f):
            if len(r) == 9 and r[0] == mid:
                usage_rows.append((int(float(r[1])), r[2:]))

    cont_rows: List[CausalContainerEvent] = []
    with (base_dir / "container_meta.csv").open("r", encoding="utf-8") as f:
        for r in csv.reader(f):
            if len(r) == 8 and r[1] == mid:
                cont_rows.append(
                    CausalContainerEvent(
                        time_stamp=int(r[2]),
                        container_id=r[0],
                        app_du=r[3],
                        status=r[4],
                        cpu_request=float(r[5]),
                        cpu_limit=float(r[6]),
                        mem_size=float(r[7]),
                    )
                )

    inst_rows: List[CausalBatchInterval] = []
    src_i = i_file if i_file.exists() else (base_dir / "cohort_joined_batch_intervals.csv")
    with src_i.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\r\n").split(",")
            if len(parts) != 10 or parts[0] != mid:
                continue
            _m, s_s, e_s, tt, dag_s, pc_s, pm_s, inum_s, seq_s, hp_s = parts
            e_ts = int(e_s)
            inst_rows.append(
                CausalBatchInterval(
                    start_time=int(s_s),
                    completion_edge_time=(e_ts if e_ts > 0 else None),
                    task_type=tt,
                    dag_stage=dag_s,
                    plan_cpu=float(pc_s),
                    plan_mem=float(pm_s),
                    instance_num=int(inum_s),
                    seq_no=int(seq_s),
                    has_explicit_plan=(hp_s == "1"),
                )
            )

    st = build_causal_machine_stream(
        mid,
        usage_rows,
        cont_rows,
        inst_rows,
        t_ref_end=T_REF_END,
        use_all_7_channels=False,
    )
    with pkl_p.open("wb") as pf:
        pickle.dump(st, pf, protocol=pickle.HIGHEST_PROTOCOL)
    return st


def load_v2018_cohort_streams(
    base_dir: pathlib.Path, target_machines: Sequence[str]
) -> Dict[str, CausalMachineStream]:
    """Load strictly causal telemetry + command streams for `target_machines`."""
    return {mid: load_single_v2018_stream(base_dir, mid) for mid in target_machines}


def _stream_in_chunks_uncond(engine, X: np.ndarray, fids: np.ndarray, ts: np.ndarray):
    """Stream `X` in `STREAM_CHUNK_SIZE` chunks through frozen `NSADStreamingEngine`."""
    t0 = time.perf_counter()
    if len(X) <= STREAM_CHUNK_SIZE:
        res = engine.process_chunk(X, frame_ids=fids, timestamps=ts)
        dt_s = time.perf_counter() - t0
        return res, dt_s

    # Run chunked to test true stateful streaming behavior & measure chunked throughput,
    # then merge chunk outputs cleanly
    chunks = []
    for i0 in range(0, len(X), STREAM_CHUNK_SIZE):
        i1 = min(len(X), i0 + STREAM_CHUNK_SIZE)
        chunks.append(
            engine.process_chunk(X[i0:i1], frame_ids=fids[i0:i1], timestamps=ts[i0:i1])
        )
    dt_s = time.perf_counter() - t0
    return _concat_chunk_results(chunks), dt_s


def _stream_in_chunks_ctx(
    engine: ContextConditionedNSADEngine,
    X: np.ndarray,
    tags: Sequence[str],
    fids: np.ndarray,
    ts: np.ndarray,
):
    t0 = time.perf_counter()
    chunks = []
    for i0 in range(0, len(X), STREAM_CHUNK_SIZE):
        i1 = min(len(X), i0 + STREAM_CHUNK_SIZE)
        chunks.append(
            engine.process_chunk(
                X[i0:i1], tags[i0:i1], frame_ids=fids[i0:i1], timestamps=ts[i0:i1]
            )
        )
    dt_s = time.perf_counter() - t0
    return _concat_chunk_results(chunks), dt_s


def _concat_chunk_results(chunks):
    from lambda3_detector.gate2 import StreamingEngineChunkResult

    sc_names = list(chunks[0].gate1_per_scorer.keys())
    return StreamingEngineChunkResult(
        frame_ids=np.concatenate([c.frame_ids for c in chunks]),
        timestamps=np.concatenate([c.timestamps for c in chunks]),
        operational_status=[s for c in chunks for s in c.operational_status],
        observable_mask=np.concatenate([c.observable_mask for c in chunks]),
        hold_mask=np.concatenate([c.hold_mask for c in chunks]),
        normal_confirmed_mask=np.concatenate([c.normal_confirmed_mask for c in chunks]),
        comm_loss_events=[e for c in chunks for e in c.comm_loss_events],
        gate1_score=np.concatenate([c.gate1_score for c in chunks]),
        gate1_binary=np.concatenate([c.gate1_binary for c in chunks]),
        gate1_unknown_mask=np.concatenate([c.gate1_unknown_mask for c in chunks]),
        gate1_regimes=np.concatenate([c.gate1_regimes for c in chunks]),
        gate1_severity_margin=np.concatenate([c.gate1_severity_margin for c in chunks]),
        gate1_state=np.concatenate([c.gate1_state for c in chunks]),
        gate1_per_scorer={
            sn: np.concatenate([c.gate1_per_scorer[sn] for c in chunks]) for sn in sc_names
        },
        stage1_ratio=np.concatenate([c.stage1_ratio for c in chunks]),
        realtime_stage2_ratio=np.concatenate([c.realtime_stage2_ratio for c in chunks]),
        realtime_ratio=np.concatenate([c.realtime_ratio for c in chunks]),
        realtime_flagged=np.concatenate([c.realtime_flagged for c in chunks]),
        realtime_stage2_flagged=np.concatenate([c.realtime_stage2_flagged for c in chunks]),
        realtime_audit_flagged=np.concatenate([c.realtime_audit_flagged for c in chunks]),
        frozen_cumulative_ledger=np.concatenate([c.frozen_cumulative_ledger for c in chunks]),
        stabilized_regimes=np.concatenate([c.stabilized_regimes for c in chunks]),
        dominant_sensor=np.concatenate([c.dominant_sensor for c in chunks]),
        dominant_sign=np.concatenate([c.dominant_sign for c in chunks]),
        in_candidate_episode_mask=np.concatenate([c.in_candidate_episode_mask for c in chunks]),
        in_notification_hold_mask=np.concatenate([c.in_notification_hold_mask for c in chunks]),
        retrospective_updates=[u for c in chunks for u in c.retrospective_updates],
        diagnosed_episodes=[ep for c in chunks for ep in c.diagnosed_episodes],
        lifecycle_decisions=[dc for c in chunks for dc in c.lifecycle_decisions],
        emitted_notifications=[em for c in chunks for em in c.emitted_notifications],
        retrospective_v51_episodes=[ep for c in chunks for ep in c.retrospective_v51_episodes],
        retrospective_v51_decisions=[dc for c in chunks for dc in c.retrospective_v51_decisions],
    )


def _summarize_split_result(
    res, dt_sec: float, trans_mask: np.ndarray, valid_offset: int = 0
) -> Dict[str, object]:
    m = len(res.operational_status)
    st_cnt = Counter(res.operational_status)
    obs = res.observable_mask
    obs_rows = np.flatnonzero(obs)
    n_obs = max(1, len(obs_rows))

    g1_bin_rate = float(np.mean(res.gate1_binary[obs] > 0)) if np.any(obs) else 0.0
    g1_unk_rate = float(np.mean(res.gate1_unknown_mask[obs])) if np.any(obs) else 0.0
    g2_rt_rate = float(np.mean(res.realtime_flagged[obs])) if np.any(obs) else 0.0
    g2_s2_rate = float(np.mean(res.realtime_stage2_flagged[obs])) if np.any(obs) else 0.0
    g2_aud_rate = float(np.mean(res.realtime_audit_flagged[obs])) if np.any(obs) else 0.0

    tr_obs = obs & trans_mask
    st_obs = obs & (~trans_mask)
    alarm_vec = (res.gate1_binary > 0) | res.realtime_flagged
    alarm_tr = float(np.mean(alarm_vec[tr_obs])) if np.any(tr_obs) else 0.0
    alarm_st = float(np.mean(alarm_vec[st_obs])) if np.any(st_obs) else 0.0

    mech_cnt = Counter(ep.primary_mechanism for ep in res.diagnosed_episodes)
    act_cnt = Counter(dc.action for dc in res.lifecycle_decisions)
    notif_trans = 0
    if len(obs_rows) > 0:
        for dc in res.emitted_notifications:
            rel_v = min(max(0, int(dc.start_frame) - int(valid_offset)), len(obs_rows) - 1)
            row_idx = int(obs_rows[rel_v])
            if bool(trans_mask[row_idx]):
                notif_trans += 1

    return {
        "total_frames": m,
        "observable_frames": int(np.sum(obs)),
        "normal_confirmed_rate": round(st_cnt[OP_OBSERVED_NORMAL] / max(1, m), 6),
        "alarm_frame_rate_all": round(st_cnt[OP_OBSERVED_ALARM] / max(1, m), 6),
        "unknown_regime_rate_obs": round(g1_unk_rate, 6),
        "context_hold_rate_all": round(st_cnt[OP_CONTEXT_UNSEEN_OR_THIN_HOLD] / max(1, m), 6),
        "supported_context_coverage": round(
            1.0 - st_cnt[OP_CONTEXT_UNSEEN_OR_THIN_HOLD] / max(1, m), 6
        ),
        "unobservable_missing_rate": round(st_cnt[OP_UNOBSERVABLE_MISSING] / max(1, m), 6),
        "gate1_binary_firing_rate_obs": round(g1_bin_rate, 6),
        "gate2_ortho_firing_rate_obs": round(g2_rt_rate, 6),
        "gate2_stage2_firing_rate_obs": round(g2_s2_rate, 6),
        "gate2_audit_firing_rate_obs": round(g2_aud_rate, 6),
        "combined_alarm_rate_near_transition": round(alarm_tr, 6),
        "combined_alarm_rate_steady_state": round(alarm_st, 6),
        "diagnosed_episodes": len(res.diagnosed_episodes),
        "emitted_notifications": len(res.emitted_notifications),
        "notifications_near_routine_transition": notif_trans,
        "episode_mechanisms": dict(mech_cnt),
        "lifecycle_actions": dict(act_cnt),
        "throughput_frames_per_sec": round(m / max(dt_sec, 1e-9), 1),
        "mean_us_per_frame": round(1e6 * dt_sec / max(1, m), 2),
        "n_obs": n_obs,
    }


def evaluate_single_machine(
    stream: CausalMachineStream,
    *,
    tag_schema: str,
    min_context_ref_frames: int = 200,
    uncond_cache: Optional[Dict[str, object]] = None,
    uncond_pkl_dir: Optional[pathlib.Path] = None,
) -> Dict[str, object]:
    """Run controlled `M0`, `M1`, `M2`, `M3` evaluation on a single `CausalMachineStream`."""
    import pickle

    ts = stream.timestamps
    X = stream.X
    tags = stream.tags_by_schema[tag_schema]

    ref_idx = np.where(ts < T_REF_END)[0]
    cal_idx = np.where((ts >= T_REF_END) & (ts < T_CAL_END))[0]
    eval_idx = np.where(ts >= T_CAL_END)[0]

    X_ref_only = X[ref_idx]
    tags_ref_only = [tags[i] for i in ref_idx]
    X_cal = X[cal_idx]
    tags_cal = [tags[i] for i in cal_idx]
    X_eval = X[eval_idx]
    tags_eval = [tags[i] for i in eval_idx]

    fids_cal = cal_idx.astype(np.int64)
    ts_cal = ts[cal_idx].astype(np.float64)
    fids_eval = eval_idx.astype(np.int64)
    ts_eval = ts[eval_idx].astype(np.float64)

    trans_cal = (
        (stream.elapsed_since_batch_start[cal_idx] <= 30)
        | (stream.elapsed_since_batch_end[cal_idx] <= 30)
        | stream.container_change_edge_mask[cal_idx]
    )
    trans_eval = (
        (stream.elapsed_since_batch_start[eval_idx] <= 30)
        | (stream.elapsed_since_batch_end[eval_idx] <= 30)
        | stream.container_change_edge_mask[eval_idx]
    )

    upkl = (uncond_pkl_dir / f"uncond_{stream.machine_id}.pkl") if uncond_pkl_dir is not None else None
    if uncond_cache is not None and stream.machine_id in uncond_cache:
        uc = uncond_cache[stream.machine_id]
    elif upkl is not None and upkl.exists():
        with upkl.open("rb") as uf:
            uc = pickle.load(uf)
    else:
        eng_m0, meta_m0 = build_frozen_unconditioned_engine(
            X_ref_only,
            K=1,
            feature_names=stream.feature_names,
            expected_sampling_interval=10.0,
            floor_holdout_fraction=0.25,
            random_state=0,
            enable_retrospective_v51_triage=False,
        )
        eng_m1, meta_m1 = build_frozen_unconditioned_engine(
            X_ref_only,
            K="auto",
            feature_names=stream.feature_names,
            expected_sampling_interval=10.0,
            floor_holdout_fraction=0.25,
            random_state=0,
            enable_retrospective_v51_triage=False,
        )
        cal_m0, dt_cal_m0 = _stream_in_chunks_uncond(eng_m0, X_cal, fids_cal, ts_cal)
        eval_m0, dt_ev_m0 = _stream_in_chunks_uncond(eng_m0, X_eval, fids_eval, ts_eval)
        cal_m1, dt_cal_m1 = _stream_in_chunks_uncond(eng_m1, X_cal, fids_cal, ts_cal)
        eval_m1, dt_ev_m1 = _stream_in_chunks_uncond(eng_m1, X_eval, fids_eval, ts_eval)
        dyn_m0 = int(
            eng_m0.gate1.state_memory_bytes()
            + eng_m0.cusum.state_memory_bytes()
            + eng_m0.lifecycle_realtime.state_memory_bytes()
            + (eng_m0.lifecycle_retro_v51.state_memory_bytes() if eng_m0.lifecycle_retro_v51 else 0)
        )
        dyn_m1 = int(
            eng_m1.gate1.state_memory_bytes()
            + eng_m1.cusum.state_memory_bytes()
            + eng_m1.lifecycle_realtime.state_memory_bytes()
            + (eng_m1.lifecycle_retro_v51.state_memory_bytes() if eng_m1.lifecycle_retro_v51 else 0)
        )
        uc = {
            "m0": (
                dyn_m0,
                int(meta_m0["model_footprint_bytes"]),
                int(meta_m0["k_eff"]),
                cal_m0,
                dt_cal_m0,
                eval_m0,
                dt_ev_m0,
            ),
            "m1": (
                dyn_m1,
                int(meta_m1["model_footprint_bytes"]),
                int(meta_m1["k_eff"]),
                cal_m1,
                dt_cal_m1,
                eval_m1,
                dt_ev_m1,
            ),
        }
        if uncond_cache is not None:
            uncond_cache[stream.machine_id] = uc
        if upkl is not None:
            upkl.parent.mkdir(parents=True, exist_ok=True)
            with upkl.open("wb") as uf:
                pickle.dump(uc, uf, protocol=pickle.HIGHEST_PROTOCOL)

    dyn_m0, mod_m0, k_m0, cal_m0, dt_cal_m0, eval_m0, dt_ev_m0 = uc["m0"]
    dyn_m1, mod_m1, k_m1, cal_m1, dt_cal_m1, eval_m1, dt_ev_m1 = uc["m1"]

    bundle_m2 = fit_context_conditioned_bundle(
        X_ref_only,
        tags_ref_only,
        arm_name="M2",
        K_per_context=1,
        feature_names=stream.feature_names,
        min_context_ref_frames=min_context_ref_frames,
        floor_holdout_fraction=0.25,
        random_state=0,
    )
    eng_m2 = ContextConditionedNSADEngine(
        bundle_m2,
        expected_sampling_interval=10.0,
        enable_retrospective_v51_triage=False,
    )

    bundle_m3 = fit_context_conditioned_bundle(
        X_ref_only,
        tags_ref_only,
        arm_name="M3",
        K_per_context="auto",
        feature_names=stream.feature_names,
        min_context_ref_frames=min_context_ref_frames,
        floor_holdout_fraction=0.25,
        random_state=0,
    )
    eng_m3 = ContextConditionedNSADEngine(
        bundle_m3,
        expected_sampling_interval=10.0,
        enable_retrospective_v51_triage=False,
    )

    cal_m2, dt_cal_m2 = _stream_in_chunks_ctx(eng_m2, X_cal, tags_cal, fids_cal, ts_cal)
    eval_m2, dt_ev_m2 = _stream_in_chunks_ctx(eng_m2, X_eval, tags_eval, fids_eval, ts_eval)

    cal_m3, dt_cal_m3 = _stream_in_chunks_ctx(eng_m3, X_cal, tags_cal, fids_cal, ts_cal)
    eval_m3, dt_ev_m3 = _stream_in_chunks_ctx(eng_m3, X_eval, tags_eval, fids_eval, ts_eval)

    # Dispersion reduction (both VRR and SDR) on Evaluation observable frames:
    # Compare `M1` unsupervised GMM regimes vs `M2` command tags vs `M3` composite `(tag, subregime)`!
    obs_m1 = eval_m1.observable_mask
    disp_m1_eval = compute_conditioning_dispersion_metrics(
        X_eval[obs_m1], [f"gmm_{int(r)}" for r in eval_m1.gate1_regimes[obs_m1]]
    )
    disp_m2_ref = compute_conditioning_dispersion_metrics(X_ref_only, tags_ref_only)
    disp_m2_eval = compute_conditioning_dispersion_metrics(X_eval, tags_eval)
    obs_m3 = eval_m3.observable_mask
    disp_m3_eval = compute_conditioning_dispersion_metrics(
        X_eval[obs_m3], [f"ctx_reg_{int(r)}" for r in eval_m3.gate1_regimes[obs_m3]]
    )

    arms_out = {}
    for arm_name, c_res, dt_c, e_res, dt_e, dyn_bytes, mod_bytes, n_reg in (
        (
            "M0_uncond_K1",
            cal_m0,
            dt_cal_m0,
            eval_m0,
            dt_ev_m0,
            dyn_m0,
            mod_m0,
            k_m0,
        ),
        (
            "M1_uncond_Kauto",
            cal_m1,
            dt_cal_m1,
            eval_m1,
            dt_ev_m1,
            dyn_m1,
            mod_m1,
            k_m1,
        ),
        (
            "M2_context_K1",
            cal_m2,
            dt_cal_m2,
            eval_m2,
            dt_ev_m2,
            eng_m2.dynamic_state_memory_bytes(),
            bundle_m2.model_footprint_bytes(),
            int(bundle_m2.total_composite_regimes),
        ),
        (
            "M3_context_Kauto",
            cal_m3,
            dt_cal_m3,
            eval_m3,
            dt_ev_m3,
            eng_m3.dynamic_state_memory_bytes(),
            bundle_m3.model_footprint_bytes(),
            int(bundle_m3.total_composite_regimes),
        ),
    ):
        s_cal = _summarize_split_result(c_res, dt_c, trans_cal, valid_offset=0)
        s_ev = _summarize_split_result(
            e_res, dt_e, trans_eval, valid_offset=int(s_cal["observable_frames"])
        )
        arms_out[arm_name] = {
            "total_regimes": n_reg,
            "dynamic_state_memory_bytes": dyn_bytes,
            "model_footprint_bytes": mod_bytes,
            "calibration_day4": s_cal,
            "evaluation_days5_8": s_ev,
            "reference_stability_cal_to_eval_alarm_drift": round(
                abs(s_ev["alarm_frame_rate_all"] - s_cal["alarm_frame_rate_all"]), 6
            ),
            "reference_stability_cal_to_eval_unknown_drift": round(
                abs(s_ev["unknown_regime_rate_obs"] - s_cal["unknown_regime_rate_obs"]), 6
            ),
        }

    # Stage 2 command-response structure & per-observer attribution
    stage2_resp = analyze_machine_command_response(
        stream,
        tag_schema=tag_schema,
        t_ref_end=T_REF_END,
        t_cal_end=T_CAL_END,
        eval_results_by_arm={
            "M0_uncond_K1": eval_m0,
            "M1_uncond_Kauto": eval_m1,
            "M2_context_K1": eval_m2,
            "M3_context_Kauto": eval_m3,
        },
        valid_offset_by_arm={
            arm_k: int(arms_out[arm_k]["calibration_day4"]["observable_frames"])
            for arm_k in arms_out
        },
    )

    return {
        "machine_id": stream.machine_id,
        "tag_schema": tag_schema,
        "split_counts": {
            "reference": int(len(ref_idx)),
            "calibration": int(len(cal_idx)),
            "evaluation": int(len(eval_idx)),
        },
        "supported_contexts": sorted(bundle_m2.supported_contexts.keys()),
        "unsupported_ref_counts": bundle_m2.unsupported_ref_counts,
        "dispersion_reduction": {
            "M2_tags_reference": disp_m2_ref,
            "M1_gmm_evaluation": disp_m1_eval,
            "M2_tags_evaluation": disp_m2_eval,
            "M3_tags_x_gmm_evaluation": disp_m3_eval,
        },
        "arms": arms_out,
        "stage2_command_response": stage2_resp,
    }


def aggregate_cohort_results(
    per_machine: List[Dict[str, object]], cohort_name: str, tag_schema: str
) -> Dict[str, object]:
    """Aggregate median and mean metrics across all evaluated machines in `cohort_name`."""
    arm_names = ("M0_uncond_K1", "M1_uncond_Kauto", "M2_context_K1", "M3_context_Kauto")
    agg_arms: Dict[str, Dict[str, object]] = {}

    for arm in arm_names:
        evs = [m["arms"][arm]["evaluation_days5_8"] for m in per_machine]
        cals = [m["arms"][arm]["calibration_day4"] for m in per_machine]
        mechs: Counter[str] = Counter()
        acts: Counter[str] = Counter()
        for e in evs:
            mechs.update(e["episode_mechanisms"])
            acts.update(e["lifecycle_actions"])

        def _med(vals):
            s = sorted(vals)
            return round(float(s[len(s) // 2]), 6) if s else 0.0

        def _mean(vals):
            return round(float(sum(vals) / max(1, len(vals))), 6)

        agg_arms[arm] = {
            "machines": len(per_machine),
            "mean_total_regimes": _mean([m["arms"][arm]["total_regimes"] for m in per_machine]),
            "mean_dynamic_state_memory_kb": round(
                _mean([m["arms"][arm]["dynamic_state_memory_bytes"] / 1024.0 for m in per_machine]),
                2,
            ),
            "mean_model_footprint_kb": round(
                _mean([m["arms"][arm]["model_footprint_bytes"] / 1024.0 for m in per_machine]),
                2,
            ),
            "eval_normal_confirmed_rate_mean": _mean([e["normal_confirmed_rate"] for e in evs]),
            "eval_normal_confirmed_rate_median": _med([e["normal_confirmed_rate"] for e in evs]),
            "eval_gate1_binary_firing_rate_mean": _mean([e["gate1_binary_firing_rate_obs"] for e in evs]),
            "eval_gate1_binary_firing_rate_median": _med([e["gate1_binary_firing_rate_obs"] for e in evs]),
            "eval_gate2_ortho_firing_rate_mean": _mean([e["gate2_ortho_firing_rate_obs"] for e in evs]),
            "eval_gate2_ortho_firing_rate_median": _med([e["gate2_ortho_firing_rate_obs"] for e in evs]),
            "eval_unknown_regime_rate_mean": _mean([e["unknown_regime_rate_obs"] for e in evs]),
            "eval_unknown_regime_rate_median": _med([e["unknown_regime_rate_obs"] for e in evs]),
            "eval_context_hold_rate_mean": _mean([e["context_hold_rate_all"] for e in evs]),
            "eval_supported_context_coverage_mean": _mean([e["supported_context_coverage"] for e in evs]),
            "eval_alarm_rate_near_transition_mean": _mean([e["combined_alarm_rate_near_transition"] for e in evs]),
            "eval_alarm_rate_steady_state_mean": _mean([e["combined_alarm_rate_steady_state"] for e in evs]),
            "cal_to_eval_alarm_drift_mean": _mean(
                [m["arms"][arm]["reference_stability_cal_to_eval_alarm_drift"] for m in per_machine]
            ),
            "cal_to_eval_unknown_drift_mean": _mean(
                [m["arms"][arm]["reference_stability_cal_to_eval_unknown_drift"] for m in per_machine]
            ),
            "total_diagnosed_episodes": int(sum(e["diagnosed_episodes"] for e in evs)),
            "total_emitted_notifications": int(sum(e["emitted_notifications"] for e in evs)),
            "total_notifications_near_routine_transition": int(
                sum(e["notifications_near_routine_transition"] for e in evs)
            ),
            "mean_notifications_per_machine_96h": round(
                sum(e["emitted_notifications"] for e in evs) / max(1, len(evs)), 2
            ),
            "mean_throughput_frames_per_sec": round(
                _mean([e["throughput_frames_per_sec"] for e in evs]), 1
            ),
            "mean_us_per_frame": round(_mean([e["mean_us_per_frame"] for e in evs]), 2),
            "episode_mechanisms_total": dict(mechs),
            "lifecycle_actions_total": dict(acts),
            "cal_day4_alarm_rate_mean": _mean([c["alarm_frame_rate_all"] for c in cals]),
        }

    disp_summary = {}
    for dkey in ("M2_tags_reference", "M1_gmm_evaluation", "M2_tags_evaluation", "M3_tags_x_gmm_evaluation"):
        vrrs = [m["dispersion_reduction"][dkey]["trace_vrr"] for m in per_machine]
        sdrs = [m["dispersion_reduction"][dkey]["trace_sdr"] for m in per_machine]
        ch_vrrs = [m["dispersion_reduction"][dkey]["mean_channel_vrr"] for m in per_machine]
        ch_sdrs = [m["dispersion_reduction"][dkey]["mean_channel_sdr"] for m in per_machine]
        disp_summary[dkey] = {
            "trace_vrr_mean": round(float(np.nanmean(vrrs)), 5),
            "trace_sdr_mean": round(float(np.nanmean(sdrs)), 5),
            "mean_channel_vrr_mean": round(float(np.nanmean(ch_vrrs)), 5),
            "mean_channel_sdr_mean": round(float(np.nanmean(ch_sdrs)), 5),
            "cpu_channel_vrr_mean": round(
                float(np.nanmean([m["dispersion_reduction"][dkey]["per_channel_vrr"][0] for m in per_machine])),
                5,
            ),
            "cpu_channel_sdr_mean": round(
                float(np.nanmean([m["dispersion_reduction"][dkey]["per_channel_sdr"][0] for m in per_machine])),
                5,
            ),
        }

    # Aggregate Stage 2 step-response trajectories & coupling shift across cohort
    start_b_keys = (
        "pre_60_30s",
        "pre_30_0s",
        "onset_0_10s",
        "ramp_10_30s",
        "active_30_60s",
        "active_60_120s",
        "active_120_180s",
    )
    settle_b_keys = (
        "just_ended_0_10s",
        "decay_10_30s",
        "settling_30_60s",
        "settled_60_120s",
        "settled_120_180s",
    )
    step_traj = {}
    for bk in start_b_keys:
        r_vecs = [
            m["stage2_command_response"]["batch_start_step_response_envelope"][bk]["ref_mean"]
            for m in per_machine
            if m["stage2_command_response"]["batch_start_step_response_envelope"][bk]["ref_mean"] is not None
        ]
        e_vecs = [
            m["stage2_command_response"]["batch_start_step_response_envelope"][bk]["eval_mean"]
            for m in per_machine
            if m["stage2_command_response"]["batch_start_step_response_envelope"][bk]["eval_mean"] is not None
        ]
        ex_rates = [
            m["stage2_command_response"]["batch_start_step_response_envelope"][bk][
                "eval_trajectory_exceed_3p5sigma_rate"
            ]
            for m in per_machine
            if m["stage2_command_response"]["batch_start_step_response_envelope"][bk][
                "eval_trajectory_exceed_3p5sigma_rate"
            ]
            is not None
        ]
        step_traj[bk] = {
            "ref_mean_5ch": [round(float(x), 3) for x in np.mean(r_vecs, axis=0)] if r_vecs else None,
            "eval_mean_5ch": [round(float(x), 3) for x in np.mean(e_vecs, axis=0)] if e_vecs else None,
            "eval_exceed_3p5sigma_rate_mean": round(float(np.mean(ex_rates)), 5) if ex_rates else None,
        }

    settle_traj = {}
    for bk in settle_b_keys:
        r_vecs = [
            m["stage2_command_response"]["batch_end_settling_response_envelope"][bk]["ref_mean"]
            for m in per_machine
            if m["stage2_command_response"]["batch_end_settling_response_envelope"][bk]["ref_mean"] is not None
        ]
        e_vecs = [
            m["stage2_command_response"]["batch_end_settling_response_envelope"][bk]["eval_mean"]
            for m in per_machine
            if m["stage2_command_response"]["batch_end_settling_response_envelope"][bk]["eval_mean"] is not None
        ]
        settle_traj[bk] = {
            "ref_mean_5ch": [round(float(x), 3) for x in np.mean(r_vecs, axis=0)] if r_vecs else None,
            "eval_mean_5ch": [round(float(x), 3) for x in np.mean(e_vecs, axis=0)] if e_vecs else None,
        }

    idle_corrs, high_corrs = [], []
    for m in per_machine:
        ref_tp = m["stage2_command_response"]["conditional_tier_profiles"]["reference"]
        for tg, prof in ref_tp.items():
            if "tier0_idle" in tg or tg == "batch_idle" or tg == "idle":
                idle_corrs.append(np.asarray(prof["corr_matrix"], dtype=np.float64))
            elif "tier2_high" in tg or tg == "batch_active" or "reduce" in tg:
                high_corrs.append(np.asarray(prof["corr_matrix"], dtype=np.float64))

    mean_idle_R = (
        [[round(float(v), 4) for v in row] for row in np.mean(idle_corrs, axis=0)]
        if idle_corrs
        else np.eye(5).tolist()
    )
    mean_high_R = (
        [[round(float(v), 4) for v in row] for row in np.mean(high_corrs, axis=0)]
        if high_corrs
        else np.eye(5).tolist()
    )

    scorer_part_by_arm = {}
    for arm in arm_names:
        sc_tot: Counter[str] = Counter()
        for m in per_machine:
            att = m["stage2_command_response"]["observer_attribution_by_arm"].get(arm, {})
            sc_tot.update(att.get("gate1_scorer_episode_participation", {}))
        scorer_part_by_arm[arm] = dict(sc_tot)

    return {
        "cohort": cohort_name,
        "tag_schema": tag_schema,
        "n_machines": len(per_machine),
        "dispersion_summary_vrr_and_sdr": disp_summary,
        "arms_summary": agg_arms,
        "stage2_aggregate": {
            "batch_start_step_trajectory": step_traj,
            "batch_end_settling_trajectory": settle_traj,
            "mean_idle_corr_matrix_5ch": mean_idle_R,
            "mean_high_batch_corr_matrix_5ch": mean_high_R,
            "gate1_scorer_episode_participation_by_arm": scorer_part_by_arm,
        },
    }


def _eval_worker(args_tuple):
    base_dir_str, mid, tag_schema, min_ref, ckpt_path_str = args_tuple
    ckpt_p = pathlib.Path(ckpt_path_str)
    if ckpt_p.exists():
        with ckpt_p.open("r", encoding="utf-8") as cf:
            return json.load(cf), 0.0, True
    t0 = time.perf_counter()
    st = load_single_v2018_stream(pathlib.Path(base_dir_str), mid)
    res = evaluate_single_machine(
        st,
        tag_schema=tag_schema,
        min_context_ref_frames=min_ref,
        uncond_pkl_dir=ckpt_p.parent,
    )
    dt = time.perf_counter() - t0
    ckpt_p.parent.mkdir(parents=True, exist_ok=True)
    with ckpt_p.open("w", encoding="utf-8") as cf:
        json.dump(res, cf)
    return res, dt, False


def evaluate_cohort_parallel(
    base_dir: pathlib.Path,
    target_mids: Sequence[str],
    *,
    cohort_label: str,
    tag_schema: str,
    min_context_ref_frames: int = 200,
    ckpt_dir: pathlib.Path,
) -> List[Dict[str, object]]:
    import concurrent.futures
    import multiprocessing
    import os

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tasks = [
        (
            str(base_dir),
            mid,
            tag_schema,
            min_context_ref_frames,
            str(ckpt_dir / f"ckpt_{cohort_label}_{tag_schema}_{mid}.json"),
        )
        for mid in target_mids
    ]
    n_workers = min(max(1, os.cpu_count() or 2), 2)
    ctx = multiprocessing.get_context("spawn")
    results_by_mid: Dict[str, Dict[str, object]] = {}
    done_cnt = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as pool:
        for m_res, dt_s, from_ckpt in pool.map(_eval_worker, tasks):
            done_cnt += 1
            mid = m_res["machine_id"]
            results_by_mid[mid] = m_res
            tag_note = "cached" if from_ckpt else f"{dt_s:.1f}s"
            print(
                f"[{cohort_label}:{tag_schema} {done_cnt}/{len(target_mids)}] {mid} ({tag_note}) "
                f"M1_notif={m_res['arms']['M1_uncond_Kauto']['evaluation_days5_8']['emitted_notifications']} "
                f"M2_notif={m_res['arms']['M2_context_K1']['evaluation_days5_8']['emitted_notifications']} "
                f"M3_notif={m_res['arms']['M3_context_Kauto']['evaluation_days5_8']['emitted_notifications']}",
                flush=True,
            )
    return [results_by_mid[mid] for mid in target_mids]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", choices=("exploratory", "confirmation"), required=True)
    ap.add_argument("--tag-schema", default="C4_container_x_batch_tier")
    ap.add_argument("--min-context-ref-frames", type=int, default=200)
    ap.add_argument(
        "--out-json",
        type=pathlib.Path,
        required=True,
    )
    args = ap.parse_args()

    repo = pathlib.Path("/home/antigravity/miosync-masa/NSAD")
    b18 = repo / "ALIBABA" / "v2018"
    with (b18 / "stage0_cohort_manifest.json").open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    target_mids = (
        manifest["exploratory_machines"]
        if args.cohort == "exploratory"
        else manifest["confirmation_machines"]
    )
    pm_dir = repo / "results" / "alibaba_context" / "per_machine"
    per_machine = evaluate_cohort_parallel(
        b18,
        target_mids,
        cohort_label=args.cohort,
        tag_schema=args.tag_schema,
        min_context_ref_frames=args.min_context_ref_frames,
        ckpt_dir=pm_dir,
    )

    summary = aggregate_cohort_results(per_machine, args.cohort, args.tag_schema)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with args.out_json.open("w", encoding="utf-8") as f:
        json.dump({"summary": summary}, f, indent=2)

    with (pm_dir / f"v2018_{args.cohort}_{args.tag_schema}_per_machine.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(per_machine, f)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
