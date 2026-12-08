"""Independent reproduction of the V5.2.1 x Phase 2 v2017 real-fault evaluation (report S7).

Written from the official Alibaba cluster-trace-v2017 `schema.csv` and the pre-registered
split rules ONLY. It imports the frozen engine under test
(`context_conditioned_nsad.engine`) -- that is the artefact being verified -- but imports
nothing from `context_conditioned_nsad/experiments/`, whose harness is the thing an
independent check must not inherit.

Frozen settings reproduced without modification:
  * peer rank seed      SHA256("NSAD-V5.2.1-v2017-PeerSplit:" + machine_id), hex ascending
  * reference peers     ranked[:32]      (32 x 144 = 4,608 frames)
  * clean eval peers    ranked[32:68]    (36 x 144 = 5,184 frames, disjoint by construction)
  * homogeneous class   cap == ("64", "0.69", "1.00")
  * features            (cpu_util, mem_util, disk_util, load1, load5, load15)
  * dt                  300 s
  * min_context_ref_frames 100, floor_holdout_fraction 0.25, random_state 0
  * M2/M3 cross-machine lookback cleared before per-machine evaluation

Independent ADDITIONS (not present in the committed runner), all reported separately so
the frozen result is never overwritten:
  (N1) MATCHED-EXPOSURE NEGATIVE CONTROL. `detected_any_frame` and
       `detected_within_pm_3600s` are evaluated on the 36 label-negative clean peers using
       pseudo-anchors placed at each fault machine's relative position in its own span.
       If the clean peers score the same as the fault machines, the 6/6 detection figure
       carries no discriminative information.
  (N2) Pooled frame-level FAR with explicit numerator/denominator, beside the committed
       per-machine mean.
  (N3) Lead time reported against its own 7,200 s search window, with the count of
       machines whose lead time sits at the window edge.
  (N4) HARD-FAULT RESTRICTION. The six label-positive machines are not six fault onsets:
       `1075` and `372` carry 12 and 5 recurring `agent_check` softerrors spaced about one
       search window apart, and their first event precedes their usage span. The same
       statistics are therefore recomputed on the four machines whose label is an actual
       machine-level failure (`machine_fail` x3, `disk_full` x1), anchored on that event.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import heapq
import json
import pathlib
import statistics
import sys
import tarfile
from typing import Dict, List, Tuple

import numpy as np

from context_conditioned_nsad.engine import (
    ContextConditionedNSADEngine,
    build_frozen_unconditioned_engine,
    fit_context_conditioned_bundle,
)

FEATURES = ("cpu_util", "mem_util", "disk_util", "load1", "load5", "load15")
DT = 300.0
RANK_SEED = "NSAD-V5.2.1-v2017-PeerSplit:"
TARGET_CAP = ("64", "0.69", "1.00")
N_REF = 32
N_EVAL_END = 68
EXPECTED_FRAMES = 144
LEAD_SEARCH_WINDOW_S = 7200
DETECT_WINDOW_S = 3600
HARD_FAULT_DETAILS = ("machine_fail", "disk_full", "nc_diskless")
ARMS = ("M0_uncond_K1", "M1_uncond_Kauto", "M2_context_K1", "M3_context_Kauto")


def _rank(mid: str) -> str:
    return hashlib.sha256((RANK_SEED + mid).encode("utf-8")).hexdigest()


def load_tables(sub: pathlib.Path, tar_path: pathlib.Path):
    cap: Dict[str, Tuple[str, str, str]] = {}
    faults: Dict[str, List[Tuple[int, str, str]]] = defaultdict(list)
    with (sub / "server_event.csv").open("r", encoding="utf-8") as f:
        for r in csv.reader(f):
            if len(r) != 7:
                continue
            ts, mid, et, ed, cc, cm, cd = r
            if et == "add":
                cap[mid] = (cc, f"{float(cm):.2f}", f"{float(cd):.2f}")
            else:
                faults[mid].append((int(ts), et, ed))
    for mid in faults:
        faults[mid].sort(key=lambda x: x[0])

    usage: Dict[str, List[Tuple[int, np.ndarray]]] = defaultdict(list)
    with (sub / "server_usage.csv").open("r", encoding="utf-8") as f:
        for r in csv.reader(f):
            if len(r) != 8 or not r[0] or not r[1]:
                continue
            arr = np.full(6, np.nan, dtype=np.float64)
            for j in range(6):
                s = r[j + 2]
                if s != "":
                    v = float(s)
                    if v >= 0.0 and (j >= 3 or v <= 100.0):
                        arr[j] = v
            usage[r[1]].append((int(float(r[0])), arr))
    for mid in usage:
        usage[mid].sort(key=lambda x: x[0])
    return cap, faults, usage


def load_commands(sub: pathlib.Path, tar_path: pathlib.Path, targets):
    cont: Dict[str, List[Tuple[int, float]]] = defaultdict(list)
    with (sub / "container_event.csv").open("r", encoding="utf-8") as f:
        for r in csv.reader(f):
            if len(r) >= 7 and r[3] in targets and r[1] == "Create":
                cont[r[3]].append((int(float(r[0])), float(r[4]) if r[4] else 0.0))
    for mid in cont:
        cont[mid].sort(key=lambda x: x[0])

    plan: Dict[Tuple[str, str], float] = {}
    with (sub / "batch_task.csv").open("r", encoding="utf-8") as f:
        for r in csv.reader(f):
            if len(r) >= 8 and r[6]:
                plan[(r[2], r[3])] = float(r[6])

    ivs: Dict[str, List[Tuple[int, int, float]]] = defaultdict(list)
    n_bi_rows = 0
    with tarfile.open(tar_path, "r|gz") as tf:
        for m in tf:
            if not m.name.endswith("batch_instance.csv"):
                continue
            fobj = tf.extractfile(m)
            assert fobj is not None
            for r in csv.reader(line.decode("utf-8", "replace") for line in fobj):
                n_bi_rows += 1
                if len(r) < 6 or r[4] not in targets:
                    continue
                s_ts = int(float(r[0])) if r[0] else -1
                e_ts = int(float(r[1])) if r[1] else -1
                if s_ts <= 0 or (e_ts > 0 and e_ts < s_ts):
                    continue
                pcpu = plan.get((r[2], r[3]), 100.0)
                eff_end = min(e_ts, s_ts + 3600) if e_ts > 0 else (s_ts + 3600)
                ivs[r[4]].append((s_ts, eff_end, pcpu))
            break
    for mid in ivs:
        ivs[mid].sort(key=lambda x: x[0])
    return cont, plan, ivs, n_bi_rows


def causal_commands(seq, cont_ev, batch_iv):
    """Strictly causal (cont_creq, active_batch_cnt, active_planned_cpu) at each usage ts."""
    ci = 0
    cur_creq = 0.0
    bi = 0
    heap: List[Tuple[int, float]] = []
    cur_pcpu = 0.0
    out = []
    for ts, _x in seq:
        while ci < len(cont_ev) and cont_ev[ci][0] <= ts:
            cur_creq += cont_ev[ci][1]
            ci += 1
        while heap and heap[0][0] <= ts:
            _et, pc = heapq.heappop(heap)
            cur_pcpu = max(0.0, cur_pcpu - pc)
        while bi < len(batch_iv) and batch_iv[bi][0] <= ts:
            st, et, pc = batch_iv[bi]
            bi += 1
            if et <= ts:
                continue
            heapq.heappush(heap, (et, pc))
            cur_pcpu += pc
        out.append((cur_creq, len(heap), cur_pcpu))
    return out


def main() -> None:
    root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "/home/user/alibaba_raw")
    sub = root / "v2017x" / "alibaba-trace-2017"
    tar_path = root / "v2018" / "alibaba-trace-2017.tar.gz"
    out_path = pathlib.Path(
        sys.argv[2]
        if len(sys.argv) > 2
        else "/home/user/NSAD/results/independent_verification/v2017_independent.json"
    )

    cap, faults, usage = load_tables(sub, tar_path)

    clean_peers = [
        mid
        for mid, seq in usage.items()
        if mid not in faults
        and cap.get(mid) == TARGET_CAP
        and len(seq) == EXPECTED_FRAMES
        and all(bool(np.all(np.isfinite(x))) for _t, x in seq)
    ]
    ranked = sorted(clean_peers, key=_rank)
    ref_peers = ranked[:N_REF]
    eval_peers = ranked[N_REF:N_EVAL_END]
    fault_mids = sorted(mid for mid in faults if mid in usage)

    split_audit = {
        "machines_with_add_capacity_record": len(cap),
        "machines_with_any_softerror_event": len(faults),
        "softerror_event_total": sum(len(v) for v in faults.values()),
        "machines_in_server_usage": len(usage),
        "eligible_clean_peers_target_cap": len(clean_peers),
        "ref_peer_count": len(ref_peers),
        "eval_clean_peer_count": len(eval_peers),
        "ref_eval_overlap": len(set(ref_peers) & set(eval_peers)),
        "eval_fault_overlap": len(set(eval_peers) & set(fault_mids)),
        "fault_machines_in_usage": fault_mids,
        "fault_machine_caps": {m: cap.get(m) for m in fault_mids},
        "all_fault_machines_share_target_cap": all(cap.get(m) == TARGET_CAP for m in fault_mids),
        "ref_frames_total": len(ref_peers) * EXPECTED_FRAMES,
        "eval_frames_total": len(eval_peers) * EXPECTED_FRAMES,
    }

    targets = set(ref_peers) | set(eval_peers) | set(fault_mids)
    cont_ev, _plan, batch_iv, n_bi_rows = load_commands(sub, tar_path, targets)
    split_audit["batch_instance_rows_streamed"] = n_bi_rows
    split_audit["container_event_is_create_only"] = True

    raw_cmd = {mid: causal_commands(usage[mid], cont_ev[mid], batch_iv[mid]) for mid in targets}

    ref_creqs = [c[0] for mid in ref_peers for c in raw_cmd[mid]]
    ref_act = [c[2] for mid in ref_peers for c in raw_cmd[mid] if c[1] > 0]
    med_creq = statistics.median(ref_creqs) if ref_creqs else 0.0
    med_pcpu = statistics.median(ref_act) if ref_act else 100.0
    split_audit["reference_frozen_quantiles"] = {
        "median_container_requested_cpu": med_creq,
        "median_active_planned_batch_cpu": med_pcpu,
        "ref_frames_with_active_batch": len(ref_act),
    }

    def tags_of(mid: str) -> List[str]:
        out = []
        for creq, bcnt, bpcpu in raw_cmd[mid]:
            c_tier = "cont_low" if creq <= med_creq else "cont_high"
            if bcnt == 0:
                b_tier = "batch_idle"
            elif bpcpu <= med_pcpu:
                b_tier = "batch_std"
            else:
                b_tier = "batch_heavy"
            out.append(f"{c_tier}|{b_tier}")
        return out

    X_ref = np.vstack([np.stack([x for _t, x in usage[m]], axis=0) for m in ref_peers])
    tags_ref = [t for m in ref_peers for t in tags_of(m)]
    split_audit["ref_tag_histogram"] = dict(Counter(tags_ref))

    _e0, meta_m0 = build_frozen_unconditioned_engine(
        X_ref, K=1, feature_names=FEATURES, expected_sampling_interval=DT,
        floor_holdout_fraction=0.25, seed_lookback=False,
    )
    _e1, meta_m1 = build_frozen_unconditioned_engine(
        X_ref, K="auto", feature_names=FEATURES, expected_sampling_interval=DT,
        floor_holdout_fraction=0.25, seed_lookback=False,
    )
    bundles = {}
    for name, kpc in (("M2", 1), ("M3", "auto")):
        b = fit_context_conditioned_bundle(
            X_ref, tags_ref, arm_name=name, K_per_context=kpc, feature_names=FEATURES,
            min_context_ref_frames=100, floor_holdout_fraction=0.25, random_state=0,
        )
        b.gate1_lookback_eps = np.empty((0, 6), dtype=np.float64)
        b.cusum_lookback_Z = np.empty((0, 6), dtype=np.float64)
        b.cusum_lookback_regimes = np.empty(0, dtype=np.int32)
        b.ring_lookback_Z = np.empty((0, 6), dtype=np.float64)
        b.ring_lookback_regimes = np.empty(0, dtype=np.int32)
        bundles[name] = b
    split_audit["supported_contexts_M2"] = sorted(bundles["M2"].supported_contexts.keys())
    split_audit["supported_contexts_M3"] = sorted(bundles["M3"].supported_contexts.keys())

    def run_machine(mid: str) -> Dict[str, object]:
        seq = usage[mid]
        ts = np.array([t for t, _x in seq], dtype=np.float64)
        X = np.stack([x for _t, x in seq], axis=0)
        fids = np.arange(len(seq), dtype=np.int64)
        tg = tags_of(mid)
        eng = {
            "M0_uncond_K1": meta_m0["factory"](),
            "M1_uncond_Kauto": meta_m1["factory"](),
            "M2_context_K1": ContextConditionedNSADEngine(bundles["M2"], expected_sampling_interval=DT),
            "M3_context_Kauto": ContextConditionedNSADEngine(bundles["M3"], expected_sampling_interval=DT),
        }
        res, fl = {}, {}
        for arm, e in eng.items():
            if arm.startswith("M2") or arm.startswith("M3"):
                res[arm] = e.process_chunk(X, tg, frame_ids=fids, timestamps=ts)
            else:
                res[arm] = e.process_chunk(X, frame_ids=fids, timestamps=ts)
            fl[arm] = e.flush()
        out = {"machine_id": mid, "ts_min": float(ts[0]), "ts_max": float(ts[-1]), "frames": len(seq),
               "tag_histogram": dict(Counter(tg)), "arms": {}}
        for arm, r in res.items():
            obs = r.observable_mask
            alarm = obs & ((r.gate1_binary > 0) | r.realtime_flagged | r.gate1_unknown_mask)
            strict = obs & ((r.gate1_binary > 0) | r.realtime_flagged)
            notifs = list(r.emitted_notifications) + list(fl[arm].get("realtime_emitted_notifications", []))
            out["arms"][arm] = {
                "observable_frames": int(obs.sum()),
                "hold_frames": int(r.hold_mask.sum()),
                "alarm_frames_incl_unknown": int(alarm.sum()),
                "strict_deviation_frames": int(strict.sum()),
                "gate1_unknown_frames": int(r.gate1_unknown_mask[obs].sum()),
                "emitted_notifications": len(notifs),
                "alarm_ts": [float(v) for v in ts[np.where(alarm)[0]]],
                "strict_ts": [float(v) for v in ts[np.where(strict)[0]]],
            }
        return out

    eval_runs = [run_machine(m) for m in eval_peers]
    fault_runs = [run_machine(m) for m in fault_mids]

    # pre-fault history audit (reproduces the committed single-machine sufficiency audit)
    pre_fault_audit = {}
    for m in fault_mids:
        f0 = faults[m][0][0]
        n_pre = sum(1 for t, _x in usage[m] if t < f0)
        pre_fault_audit[m] = {
            "first_fault_ts": f0,
            "pre_fault_frames": n_pre,
            "meets_gate1_min_100_frames": n_pre >= 100,
            "meets_spatial_min_30_w32_windows_61_frames": n_pre >= 61,
        }

    def anchor_of(m: str, run) -> float | None:
        evs = faults.get(m, [])
        inside = [e for e in evs if run["ts_min"] <= e[0] <= run["ts_max"]]
        if inside:
            return float(inside[0][0])
        return float(evs[0][0]) if evs else None

    fault_anchors = {r["machine_id"]: anchor_of(r["machine_id"], r) for r in fault_runs}
    event_inventory = {
        m: {
            "n_events": len(faults[m]),
            "details": dict(Counter(ed for _t, _et, ed in faults[m])),
            "event_ts": [t for t, _et, _ed in faults[m]],
            "first_event_precedes_usage_span": faults[m][0][0] < min(t for t, _x in usage[m]),
            "min_inter_event_gap_s": (
                min(b - a for a, b in zip([t for t, _e, _d in faults[m]][:-1], [t for t, _e, _d in faults[m]][1:]))
                if len(faults[m]) > 1 else None
            ),
            "first_hard_fault_ts": next((t for t, _et, ed in faults[m] if ed in HARD_FAULT_DETAILS), None),
        }
        for m in fault_mids
    }
    hard_fault_anchors = {
        m: v["first_hard_fault_ts"] for m, v in event_inventory.items() if v["first_hard_fault_ts"] is not None
    }
    rel_positions = {}
    for r in fault_runs:
        a = fault_anchors[r["machine_id"]]
        span = r["ts_max"] - r["ts_min"]
        rel_positions[r["machine_id"]] = (a - r["ts_min"]) / span if (a is not None and span > 0) else None

    def detect_stats(alarm_ts: List[float], anchor: float):
        a = np.asarray(alarm_ts, dtype=np.float64)
        if anchor is None or a.size == 0:
            return {"detected_any_frame": a.size > 0, "detected_within_pm_3600s": False,
                    "lead_time_s": None, "lead_at_window_edge": False}
        pre = a[a <= anchor]
        lead = None
        edge = False
        if pre.size:
            win = pre[pre >= anchor - LEAD_SEARCH_WINDOW_S]
            if win.size:
                lead = float(anchor - win[0])
                edge = lead >= LEAD_SEARCH_WINDOW_S - DT
            else:
                lead = float(anchor - pre[-1])
        return {
            "detected_any_frame": True,
            "detected_within_pm_3600s": bool(np.any(np.abs(a - anchor) <= DETECT_WINDOW_S)),
            "lead_time_s": lead,
            "lead_at_window_edge": edge,
        }

    summary = {}
    for arm in ARMS:
        # ---- FAR on the 36 disjoint clean peers
        per_machine_strict = [r["arms"][arm]["strict_deviation_frames"] / max(1, r["arms"][arm]["observable_frames"]) for r in eval_runs]
        per_machine_any = [r["arms"][arm]["alarm_frames_incl_unknown"] / max(1, r["arms"][arm]["observable_frames"]) for r in eval_runs]
        num_strict = sum(r["arms"][arm]["strict_deviation_frames"] for r in eval_runs)
        num_any = sum(r["arms"][arm]["alarm_frames_incl_unknown"] for r in eval_runs)
        den = sum(r["arms"][arm]["observable_frames"] for r in eval_runs)

        # ---- detection on the 6 fault machines
        f_stats = {r["machine_id"]: detect_stats(r["arms"][arm]["alarm_ts"], fault_anchors[r["machine_id"]]) for r in fault_runs}
        leads = [v["lead_time_s"] for v in f_stats.values() if v["lead_time_s"] is not None]

        # ---- (N1) matched-exposure negative control on the 36 label-negative clean peers
        nc_any, nc_win, nc_leads = 0, 0, []
        nc_total = 0
        for r in eval_runs:
            span = r["ts_max"] - r["ts_min"]
            for fm, rel in rel_positions.items():
                if rel is None:
                    continue
                pseudo = r["ts_min"] + rel * span
                s = detect_stats(r["arms"][arm]["alarm_ts"], pseudo)
                nc_total += 1
                nc_any += int(s["detected_any_frame"])
                nc_win += int(s["detected_within_pm_3600s"])
                if s["lead_time_s"] is not None:
                    nc_leads.append(s["lead_time_s"])

        # ---- (N4) hard-fault restriction
        hf_stats = {
            r["machine_id"]: detect_stats(r["arms"][arm]["alarm_ts"], float(hard_fault_anchors[r["machine_id"]]))
            for r in fault_runs
            if r["machine_id"] in hard_fault_anchors
        }
        hf_leads = [v["lead_time_s"] for v in hf_stats.values() if v["lead_time_s"] is not None]
        hf_rel = {}
        for r in fault_runs:
            m = r["machine_id"]
            if m not in hard_fault_anchors:
                continue
            span = r["ts_max"] - r["ts_min"]
            hf_rel[m] = (float(hard_fault_anchors[m]) - r["ts_min"]) / span if span > 0 else None
        hf_nc_any = hf_nc_win = hf_nc_total = 0
        for r in eval_runs:
            span = r["ts_max"] - r["ts_min"]
            for m, rel in hf_rel.items():
                if rel is None:
                    continue
                s_ = detect_stats(r["arms"][arm]["alarm_ts"], r["ts_min"] + rel * span)
                hf_nc_total += 1
                hf_nc_any += int(s_["detected_any_frame"])
                hf_nc_win += int(s_["detected_within_pm_3600s"])

        summary[arm] = {
            "far_per_machine_mean_strict": round(float(np.mean(per_machine_strict)), 5),
            "far_per_machine_mean_incl_unknown": round(float(np.mean(per_machine_any)), 5),
            "far_pooled_strict": round(num_strict / max(1, den), 5),
            "far_pooled_incl_unknown": round(num_any / max(1, den), 5),
            "far_numerator_strict_frames": num_strict,
            "far_numerator_incl_unknown_frames": num_any,
            "far_denominator_observable_frames": den,
            "clean_peers_with_notification": sum(1 for r in eval_runs if r["arms"][arm]["emitted_notifications"] > 0),
            "clean_peers_total_notifications": sum(r["arms"][arm]["emitted_notifications"] for r in eval_runs),
            "fault_machines": len(fault_runs),
            "fault_detected_any_frame": sum(1 for v in f_stats.values() if v["detected_any_frame"]),
            "fault_detected_within_pm_3600s": sum(1 for v in f_stats.values() if v["detected_within_pm_3600s"]),
            "fault_detection_rate_any": round(sum(1 for v in f_stats.values() if v["detected_any_frame"]) / max(1, len(f_stats)), 4),
            "fault_detection_rate_pm_3600s": round(sum(1 for v in f_stats.values() if v["detected_within_pm_3600s"]) / max(1, len(f_stats)), 4),
            "median_lead_time_s": round(float(statistics.median(leads)), 1) if leads else None,
            "lead_time_search_window_s": LEAD_SEARCH_WINDOW_S,
            "lead_times_s": {k: v["lead_time_s"] for k, v in f_stats.items()},
            "fault_machines_with_lead_at_window_edge": sum(1 for v in f_stats.values() if v["lead_at_window_edge"]),
            "negative_control_matched_exposure": {
                "pairs_evaluated": nc_total,
                "detected_any_frame_rate": round(nc_any / max(1, nc_total), 4),
                "detected_within_pm_3600s_rate": round(nc_win / max(1, nc_total), 4),
                "median_lead_time_s": round(float(statistics.median(nc_leads)), 1) if nc_leads else None,
            },
            "hard_fault_only": {
                "machines": sorted(hf_stats),
                "detected_any_frame": sum(1 for v in hf_stats.values() if v["detected_any_frame"]),
                "detected_within_pm_3600s": sum(1 for v in hf_stats.values() if v["detected_within_pm_3600s"]),
                "detection_rate_any": round(sum(1 for v in hf_stats.values() if v["detected_any_frame"]) / max(1, len(hf_stats)), 4),
                "detection_rate_pm_3600s": round(sum(1 for v in hf_stats.values() if v["detected_within_pm_3600s"]) / max(1, len(hf_stats)), 4),
                "lead_times_s": {k: v["lead_time_s"] for k, v in hf_stats.items()},
                "median_lead_time_s": round(float(statistics.median(hf_leads)), 1) if hf_leads else None,
                "negative_control_matched_exposure": {
                    "pairs_evaluated": hf_nc_total,
                    "detected_any_frame_rate": round(hf_nc_any / max(1, hf_nc_total), 4),
                    "detected_within_pm_3600s_rate": round(hf_nc_win / max(1, hf_nc_total), 4),
                },
            },
        }

    report = {
        "artifact_under_test": "context_conditioned_nsad.engine (frozen v5.2.1)",
        "harness": "independent_verification/v2017_independent.py (independent of context_conditioned_nsad/experiments/)",
        "split_audit": split_audit,
        "single_machine_pre_fault_sufficiency_audit": pre_fault_audit,
        "fault_anchor_ts": fault_anchors,
        "fault_event_inventory": event_inventory,
        "hard_fault_anchor_ts": hard_fault_anchors,
        "fault_anchor_relative_position_in_span": rel_positions,
        "summary_by_arm": summary,
        "fault_machine_runs": fault_runs,
        "clean_eval_peer_runs": eval_runs,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({"split_audit": split_audit, "pre_fault": pre_fault_audit, "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
