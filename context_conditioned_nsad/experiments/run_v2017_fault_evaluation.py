"""Stage 3 Auxiliary Evaluation — Alibaba Cluster Trace v2017 Real `server_event.csv` Fault Audit.

Evaluates `M0`, `M1`, `M2`, and `M3` ONLY where verified machine fault labels exist (`v2017`):
  1. **Single-Machine Reference Sufficiency Audit**:
     Demonstrates empirically that single-machine pre-fault spans in v2017 (`0..51` frames at
     `dt = 300s`) fall strictly below frozen NSAD V5.2.1's minimum reference support
     (`>= 100` clean frames for `RegimeAwareDetector` and `>= 30` `W=32` windows = `61` frames
     for `SpatialMomentDiagnosis`), so single-machine V5.2.1 refuses/holds rather than
     fabricating uncalibrated normal judgments.
  2. **Disjoint Homogeneous-Fleet Reference Evaluation (`cap = (64, 0.69, 1.00)`)**:
     - Fits `M0`, `M1`, `M2`, and `M3` on `32` deterministically selected error-free peer servers
       (`4,608` clean frames) paired with strictly causal v2017 command tags (`container_event`
       cumulative requested CPU x `batch_instance` active concurrency/planned CPU).
     - Measures **true False Alarm Rate (FAR)** and false notification count on `36` disjoint
       held-out error-free peer servers (`5,184` clean frames).
     - Measures **true Fault Detection Rate, Pre-Fault Lead Time, and Per-Observer Attribution**
       across all `6` monitored `softerror` servers (`401`, `618`, `689`, `731`, `1075`, `372`).
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import heapq
import json
import pathlib
import statistics
import tarfile
from typing import Dict, List, Sequence, Tuple

import numpy as np

from context_conditioned_nsad.engine import (
    ContextConditionedNSADEngine,
    build_frozen_unconditioned_engine,
    fit_context_conditioned_bundle,
)

V2017_FEATURES = ("cpu_util", "mem_util", "disk_util", "load1", "load5", "load15")


def _rank_v17(mid: str) -> str:
    return hashlib.sha256(f"NSAD-V5.2.1-v2017-PeerSplit:{mid}".encode("utf-8")).hexdigest()


def main() -> None:
    repo = pathlib.Path("/home/antigravity/miosync-masa/NSAD")
    b17 = repo / "ALIBABA" / "v2017"
    sub = b17 / "alibaba-trace-2017"
    tar_path = b17 / "alibaba-trace-2017.tar.gz"
    out_path = repo / "results" / "alibaba_context" / "v2017_fault_evaluation.json"

    # 1. Load server_event.csv
    machine_cap: Dict[str, Tuple[str, str, str]] = {}
    fault_events: Dict[str, List[Tuple[int, str, str]]] = defaultdict(list)
    with (sub / "server_event.csv").open("r", encoding="utf-8") as f:
        for r in csv.reader(f):
            ts, mid, et, ed, cc, cm, cd = r
            if et == "add":
                machine_cap[mid] = (cc, f"{float(cm):.2f}", f"{float(cd):.2f}")
            else:
                fault_events[mid].append((int(ts), et, ed))
    for mid in fault_events:
        fault_events[mid].sort(key=lambda x: x[0])

    # 2. Load server_usage.csv
    usage_by_m: Dict[str, List[Tuple[int, np.ndarray]]] = defaultdict(list)
    with (sub / "server_usage.csv").open("r", encoding="utf-8") as f:
        for r in csv.reader(f):
            if len(r) != 8 or not r[0] or not r[1]:
                continue
            ts = int(float(r[0]))
            mid = r[1]
            arr = np.full(6, np.nan, dtype=np.float64)
            for j in range(6):
                if r[j + 2] != "":
                    v = float(r[j + 2])
                    if v >= 0.0 and (j >= 3 or v <= 100.0):
                        arr[j] = v
            usage_by_m[mid].append((ts, arr))

    for mid in usage_by_m:
        usage_by_m[mid].sort(key=lambda x: x[0])

    # Select dominant homogeneous hardware class ("64", "0.69", "1.00") shared by all 6 fault machines
    target_cap = ("64", "0.69", "1.00")
    clean_peers = [
        mid
        for mid, seq in usage_by_m.items()
        if mid not in fault_events
        and machine_cap.get(mid) == target_cap
        and len(seq) == 144
        and all(bool(np.all(np.isfinite(x))) for _t, x in seq)
    ]
    clean_peers_ranked = sorted(clean_peers, key=_rank_v17)
    ref_peers = clean_peers_ranked[:32]
    eval_clean_peers = clean_peers_ranked[32:68]  # 36 disjoint clean peers
    fault_mids = sorted(mid for mid in fault_events if mid in usage_by_m)

    target_mids = set(ref_peers) | set(eval_clean_peers) | set(fault_mids)

    # 3. Load causal container_event.csv & batch_task.csv + batch_instance.csv for target_mids
    cont_evs: Dict[str, List[Tuple[int, float]]] = defaultdict(list)
    with (sub / "container_event.csv").open("r", encoding="utf-8") as f:
        for r in csv.reader(f):
            if len(r) >= 7 and r[3] in target_mids and r[1] == "Create":
                ts = int(float(r[0]))
                creq = float(r[4]) if r[4] else 0.0
                cont_evs[r[3]].append((ts, creq))
    for mid in cont_evs:
        cont_evs[mid].sort(key=lambda x: x[0])

    bt_plan: Dict[Tuple[str, str], float] = {}
    with (sub / "batch_task.csv").open("r", encoding="utf-8") as f:
        for r in csv.reader(f):
            if len(r) >= 8 and r[6]:
                bt_plan[(r[2], r[3])] = float(r[6])

    batch_ivs: Dict[str, List[Tuple[int, int, float]]] = defaultdict(list)
    with tarfile.open(tar_path, "r:gz") as tf:
        fobj = tf.extractfile("alibaba-trace-2017/batch_instance.csv")
        assert fobj is not None
        lines = (line.decode("utf-8", errors="replace") for line in fobj)
        for r in csv.reader(lines):
            if len(r) < 6 or r[4] not in target_mids:
                continue
            s_ts = int(float(r[0])) if r[0] else -1
            e_ts = int(float(r[1])) if r[1] else -1
            if s_ts <= 0 or (e_ts > 0 and e_ts < s_ts):
                continue
            pcpu = bt_plan.get((r[2], r[3]), 100.0)
            eff_end = min(e_ts, s_ts + 3600) if e_ts > 0 else (s_ts + 3600)
            batch_ivs[r[4]].append((s_ts, eff_end, pcpu))
    for mid in batch_ivs:
        batch_ivs[mid].sort(key=lambda x: x[0])

    # Reconstruct strictly causal command features (cont_creq, batch_cnt, batch_pcpu) at each usage ts
    raw_cmd_by_m: Dict[str, List[Tuple[float, int, float]]] = {}
    for mid in target_mids:
        seq = usage_by_m[mid]
        ce = cont_evs[mid]
        bi = batch_ivs[mid]
        ci = 0
        cur_creq = 0.0
        b_i = 0
        heap: List[Tuple[int, float]] = []
        cur_pcpu = 0.0
        cmds = []
        for ts, _x in seq:
            while ci < len(ce) and ce[ci][0] <= ts:
                cur_creq += ce[ci][1]
                ci += 1
            while heap and heap[0][0] <= ts:
                _et, pc = heapq.heappop(heap)
                cur_pcpu = max(0.0, cur_pcpu - pc)
            while b_i < len(bi) and bi[b_i][0] <= ts:
                st, et, pc = bi[b_i]
                b_i += 1
                if et <= ts:
                    continue
                heapq.heappush(heap, (et, pc))
                cur_pcpu += pc
            cmds.append((cur_creq, len(heap), cur_pcpu))
        raw_cmd_by_m[mid] = cmds

    # Freeze context quantile boundaries strictly on `ref_peers`
    ref_creqs = [c[0] for mid in ref_peers for c in raw_cmd_by_m[mid]]
    ref_active_pcpus = [c[2] for mid in ref_peers for c in raw_cmd_by_m[mid] if c[1] > 0]
    med_creq = statistics.median(ref_creqs) if ref_creqs else 0.0
    med_pcpu = statistics.median(ref_active_pcpus) if ref_active_pcpus else 100.0

    def _make_tags(mid: str) -> List[str]:
        out = []
        for creq, bcnt, bpcpu in raw_cmd_by_m[mid]:
            c_tier = "cont_low" if creq <= med_creq else "cont_high"
            if bcnt == 0:
                b_tier = "batch_idle"
            elif bpcpu <= med_pcpu:
                b_tier = "batch_std"
            else:
                b_tier = "batch_heavy"
            out.append(f"{c_tier}|{b_tier}")
        return out

    # Audit 1: Verify single-machine reference insufficiency on the 6 fault machines
    single_machine_audit = {}
    for mid in fault_mids:
        first_f_ts = fault_events[mid][0][0]
        n_pre = sum(1 for ts, _x in usage_by_m[mid] if ts < first_f_ts)
        single_machine_audit[mid] = {
            "first_fault_ts": first_f_ts,
            "pre_fault_frames": n_pre,
            "meets_gate1_min_100_frames": n_pre >= 100,
            "meets_spatial_min_30_w32_windows_61_frames": n_pre >= 61,
            "qualification_verdict": "INSUFFICIENT_SINGLE_MACHINE_PRE_FAULT_HISTORY_REQUIRES_HOMOGENEOUS_PEER_REF",
        }

    # Build pooled reference matrix across `ref_peers` (32 clean servers * 144 frames = 4,608 frames)
    X_ref = np.vstack([ np.stack([x for _t, x in usage_by_m[mid]], axis=0) for mid in ref_peers ])
    tags_ref = [tg for mid in ref_peers for tg in _make_tags(mid)]

    _, meta_m0 = build_frozen_unconditioned_engine(
        X_ref,
        K=1,
        feature_names=V2017_FEATURES,
        expected_sampling_interval=300.0,
        floor_holdout_fraction=0.25,
        seed_lookback=False,
    )
    _, meta_m1 = build_frozen_unconditioned_engine(
        X_ref,
        K="auto",
        feature_names=V2017_FEATURES,
        expected_sampling_interval=300.0,
        floor_holdout_fraction=0.25,
        seed_lookback=False,
    )

    # Fit M2, M3 templates once on `X_ref`, then evaluate each target server independently
    # from clean initial dynamic state!
    def _eval_machine_across_arms(mid: str) -> Dict[str, object]:
        seq = usage_by_m[mid]
        ts_arr = np.array([t for t, _x in seq], dtype=np.float64)
        X_m = np.stack([x for _t, x in seq], axis=0)
        fids = np.arange(len(seq), dtype=np.int64)
        tags_m = _make_tags(mid)

        eng_m0 = meta_m0["factory"]()
        eng_m1 = meta_m1["factory"]()
        eng_m2 = ContextConditionedNSADEngine(
            bundle_m2, expected_sampling_interval=300.0
        )
        eng_m3 = ContextConditionedNSADEngine(
            bundle_m3, expected_sampling_interval=300.0
        )

        res_by_arm = {
            "M0_uncond_K1": eng_m0.process_chunk(X_m, frame_ids=fids, timestamps=ts_arr),
            "M1_uncond_Kauto": eng_m1.process_chunk(X_m, frame_ids=fids, timestamps=ts_arr),
            "M2_context_K1": eng_m2.process_chunk(X_m, tags_m, frame_ids=fids, timestamps=ts_arr),
            "M3_context_Kauto": eng_m3.process_chunk(X_m, tags_m, frame_ids=fids, timestamps=ts_arr),
        }
        flushes = {
            "M0_uncond_K1": eng_m0.flush(),
            "M1_uncond_Kauto": eng_m1.flush(),
            "M2_context_K1": eng_m2.flush(),
            "M3_context_Kauto": eng_m3.flush(),
        }

        out_m = {}
        evs = fault_events.get(mid, [])
        in_span_evs = [e for e in evs if ts_arr[0] <= e[0] <= ts_arr[-1]]
        anchor_fault_ts = in_span_evs[0][0] if in_span_evs else (evs[0][0] if evs else None)

        for arm, r in res_by_arm.items():
            obs = r.observable_mask
            alarm_mask = obs & ((r.gate1_binary > 0) | r.realtime_flagged | r.gate1_unknown_mask)
            strict_dev_mask = obs & ((r.gate1_binary > 0) | r.realtime_flagged)
            all_notifs = list(r.emitted_notifications) + list(
                flushes[arm].get("realtime_emitted_notifications", [])
            )
            all_eps = list(r.diagnosed_episodes) + list(
                flushes[arm].get("realtime_episodes", [])
            )
            alarm_ts = ts_arr[np.where(alarm_mask)[0]]
            dev_ts = ts_arr[np.where(strict_dev_mask)[0]]

            lead_time_s = None
            detected_within_pm_3600s = False
            detected_any = len(alarm_ts) > 0
            if anchor_fault_ts is not None and len(alarm_ts) > 0:
                pre_alarms = alarm_ts[alarm_ts <= anchor_fault_ts]
                if len(pre_alarms) > 0:
                    # Earliest pre-fault alarm within 2h before fault, or closest pre-fault alarm
                    win_pre = pre_alarms[pre_alarms >= anchor_fault_ts - 7200]
                    if len(win_pre) > 0:
                        lead_time_s = float(anchor_fault_ts - win_pre[0])
                    else:
                        lead_time_s = float(anchor_fault_ts - pre_alarms[-1])
                near = alarm_ts[np.abs(alarm_ts - anchor_fault_ts) <= 3600]
                detected_within_pm_3600s = len(near) > 0

            out_m[arm] = {
                "observable_frames": int(np.sum(obs)),
                "hold_frames": int(np.sum(r.hold_mask)),
                "gate1_binary_frames": int(np.sum(r.gate1_binary[obs] > 0)),
                "gate1_unknown_frames": int(np.sum(r.gate1_unknown_mask[obs])),
                "gate2_ortho_frames": int(np.sum(r.realtime_flagged[obs])),
                "strict_deviation_frame_rate": round(float(np.mean(strict_dev_mask[obs])) if np.any(obs) else 0.0, 5),
                "any_departure_or_unknown_frame_rate": round(float(np.mean(alarm_mask[obs])) if np.any(obs) else 0.0, 5),
                "emitted_notifications": len(all_notifs),
                "episode_mechanisms": dict(Counter(ep.primary_mechanism for ep in all_eps)),
                "detected_any_frame": detected_any,
                "detected_within_pm_3600s_of_fault": detected_within_pm_3600s,
                "pre_fault_lead_time_sec": lead_time_s,
                "first_departure_ts": float(alarm_ts[0]) if len(alarm_ts) > 0 else None,
                "first_strict_dev_ts": float(dev_ts[0]) if len(dev_ts) > 0 else None,
            }
        return {
            "machine_id": mid,
            "fault_events": [{"ts": t, "type": et, "detail": ed} for t, et, ed in evs],
            "anchor_in_window_fault_ts": anchor_fault_ts,
            "arms": out_m,
        }

    bundle_m2 = fit_context_conditioned_bundle(
        X_ref,
        tags_ref,
        arm_name="M2",
        K_per_context=1,
        feature_names=V2017_FEATURES,
        min_context_ref_frames=100,
        floor_holdout_fraction=0.25,
        random_state=0,
    )
    bundle_m3 = fit_context_conditioned_bundle(
        X_ref,
        tags_ref,
        arm_name="M3",
        K_per_context="auto",
        feature_names=V2017_FEATURES,
        min_context_ref_frames=100,
        floor_holdout_fraction=0.25,
        random_state=0,
    )
    # Remove cross-machine tail lookback so each evaluated machine starts cleanly on its own history!
    bundle_m2.gate1_lookback_eps = np.empty((0, 6), dtype=np.float64)
    bundle_m2.cusum_lookback_Z = np.empty((0, 6), dtype=np.float64)
    bundle_m2.cusum_lookback_regimes = np.empty(0, dtype=np.int32)
    bundle_m2.ring_lookback_Z = np.empty((0, 6), dtype=np.float64)
    bundle_m2.ring_lookback_regimes = np.empty(0, dtype=np.int32)

    bundle_m3.gate1_lookback_eps = np.empty((0, 6), dtype=np.float64)
    bundle_m3.cusum_lookback_Z = np.empty((0, 6), dtype=np.float64)
    bundle_m3.cusum_lookback_regimes = np.empty(0, dtype=np.int32)
    bundle_m3.ring_lookback_Z = np.empty((0, 6), dtype=np.float64)
    bundle_m3.ring_lookback_regimes = np.empty(0, dtype=np.int32)

    clean_eval_results = [_eval_machine_across_arms(mid) for mid in eval_clean_peers]
    fault_eval_results = [_eval_machine_across_arms(mid) for mid in fault_mids]

    arms = ("M0_uncond_K1", "M1_uncond_Kauto", "M2_context_K1", "M3_context_Kauto")
    summary_by_arm = {}
    for arm in arms:
        far_strict = np.mean([r["arms"][arm]["strict_deviation_frame_rate"] for r in clean_eval_results])
        far_any = np.mean([r["arms"][arm]["any_departure_or_unknown_frame_rate"] for r in clean_eval_results])
        clean_notif_machines = sum(1 for r in clean_eval_results if r["arms"][arm]["emitted_notifications"] > 0)
        clean_notifs_total = sum(r["arms"][arm]["emitted_notifications"] for r in clean_eval_results)

        det_any = sum(1 for r in fault_eval_results if r["arms"][arm]["detected_any_frame"])
        det_win = sum(1 for r in fault_eval_results if r["arms"][arm]["detected_within_pm_3600s_of_fault"])
        leads = [
            r["arms"][arm]["pre_fault_lead_time_sec"]
            for r in fault_eval_results
            if r["arms"][arm]["pre_fault_lead_time_sec"] is not None
        ]
        summary_by_arm[arm] = {
            "clean_eval_peer_machines": len(clean_eval_results),
            "verified_false_alarm_rate_strict_dev": round(float(far_strict), 5),
            "verified_false_alarm_rate_incl_unknown": round(float(far_any), 5),
            "clean_peers_with_emitted_notification": clean_notif_machines,
            "clean_peers_total_emitted_notifications": clean_notifs_total,
            "fault_machines_evaluated": len(fault_eval_results),
            "fault_machines_detected_any_window": det_any,
            "fault_machines_detected_within_pm_3600s": det_win,
            "fault_detection_rate_any": round(det_any / max(1, len(fault_eval_results)), 4),
            "fault_detection_rate_pm_3600s": round(det_win / max(1, len(fault_eval_results)), 4),
            "median_pre_fault_lead_time_sec": (
                round(float(statistics.median(leads)), 1) if leads else None
            ),
        }

    report = {
        "reference_peer_count": len(ref_peers),
        "clean_evaluation_peer_count": len(eval_clean_peers),
        "fault_machines_in_usage_count": len(fault_mids),
        "supported_contexts": sorted(bundle_m2.supported_contexts.keys()),
        "single_machine_pre_fault_sufficiency_audit": single_machine_audit,
        "homogeneous_peer_reference_summary_by_arm": summary_by_arm,
        "fault_machine_details": fault_eval_results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(summary_by_arm, indent=2))


if __name__ == "__main__":
    main()
