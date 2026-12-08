"""Independent reproduction of the Stage 2 command-response probes (report S5), WITH the
negative control the committed runner omits.

The four perturbations P1-P4 are reproduced exactly as specified in the frozen runner
(same window length, same window-selection predicates, same amplitudes, same clipping).
What is added here, and what the committed runner has no counterpart for:

  (C0) PAIRED NEGATIVE CONTROL. The identical 60-frame window of the identical machine is
       also scored with the telemetry LEFT UNMODIFIED. Every statistic the runner reports
       for a probe window is reported for that same window unperturbed, and the paired
       difference (probe minus control) is reported per window. Without this, a
       `window_detection_rate` of 1.000 cannot be distinguished from a detector that flags
       every 60-frame window it is shown.

  (C1) Per-window records are kept, not only aggregate rates, so paired statistics
       (how many windows improve, how many are unchanged) can be computed.

Everything else is the frozen configuration: schema C5_phase_x_batch_tier,
min_context_ref_frames = 200, reference ts < 259200, evaluation ts >= 345600,
expected_sampling_interval = 10.0, floor_holdout_fraction = 0.25,
enable_retrospective_v51_triage = False for M0/M1, win_len = 60.

Imports the frozen engine (the artefact under test) and the frozen adapter, and this
package's own loader; imports nothing from context_conditioned_nsad/experiments/.
"""
from __future__ import annotations

import argparse
import json
import pathlib
from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np

from context_conditioned_nsad.engine import (
    ContextConditionedNSADEngine,
    build_frozen_unconditioned_engine,
    fit_context_conditioned_bundle,
)
from independent_verification.run_new_cohort_evaluation import (
    T_CAL_END,
    T_REF_END,
    TAG_SCHEMA,
    load_stream,
)

WIN = 60
MIN_CONTEXT_REF_FRAMES = 200
ARMS = ("M0_uncond_K1", "M1_uncond_Kauto", "M2_context_K1", "M3_context_Kauto")
PROBES = (
    "P1_real_highload_replay_during_idle",
    "P2_post_job_settling_retention",
    "P3_intra_command_differential_decoupling",
    "P4_sub_global_efficiency_degradation",
)


def find_window(n: int, finite: np.ndarray, pred, length: int = WIN, min_offset: int = 120) -> Optional[int]:
    run = 0
    for i in range(min_offset, n):
        if bool(finite[i]) and pred(i):
            run += 1
            if run >= length:
                return i - length + 1
        else:
            run = 0
    return None


def window_scores(r, fl, w0: int, w1: int) -> Optional[Dict[str, object]]:
    obs_w = r.observable_mask[w0:w1]
    if not np.any(obs_w):
        return None
    g1_b = r.gate1_binary[w0:w1][obs_w] > 0
    g1_u = r.gate1_unknown_mask[w0:w1][obs_w]
    g2_o = r.realtime_flagged[w0:w1][obs_w]
    any_f = g1_b | g1_u | g2_o
    led_pre = r.frozen_cumulative_ledger[max(0, w0 - 1)]
    led_post = r.frozen_cumulative_ledger[w1 - 1]
    mechs: Counter = Counter()
    scorers: Counter = Counter()
    obs_rows = np.flatnonzero(r.observable_mask)
    if obs_rows.size:
        for ep in list(r.diagnosed_episodes) + list(fl.get("realtime_episodes", [])):
            s = int(obs_rows[min(max(0, int(ep.start_frame)), obs_rows.size - 1)])
            e = int(obs_rows[min(max(0, int(ep.end_frame)), obs_rows.size - 1)])
            if e >= w0 and s <= w1:
                mechs[ep.primary_mechanism] += 1
                for sn in ep.active_gate1_scorers:
                    scorers[sn] += 1
    return {
        "observable_frames_in_window": int(obs_w.sum()),
        "detected": bool(np.any(any_f)),
        "flagged_frame_fraction": float(np.mean(any_f)),
        "gate1_binary_hit": bool(np.any(g1_b)),
        "gate1_unknown_hit": bool(np.any(g1_u)),
        "gate2_ortho_hit": bool(np.any(g2_o)),
        "ledger_delta": (float(led_post - led_pre) if np.isfinite(led_pre) and np.isfinite(led_post) else None),
        "mechanisms": dict(mechs),
        "scorers": dict(scorers),
    }


def run_arms(X: np.ndarray, tags: List[str], fids, ts, meta_m0, meta_m1, b_m2, b_m3):
    e0 = meta_m0["factory"]()
    e1 = meta_m1["factory"]()
    e2 = ContextConditionedNSADEngine(b_m2, expected_sampling_interval=10.0)
    e3 = ContextConditionedNSADEngine(b_m3, expected_sampling_interval=10.0)
    out = {}
    out["M0_uncond_K1"] = (e0.process_chunk(X, frame_ids=fids, timestamps=ts), e0.flush())
    out["M1_uncond_Kauto"] = (e1.process_chunk(X, frame_ids=fids, timestamps=ts), e1.flush())
    out["M2_context_K1"] = (e2.process_chunk(X, tags, frame_ids=fids, timestamps=ts), e2.flush())
    out["M3_context_Kauto"] = (e3.process_chunk(X, tags, frame_ids=fids, timestamps=ts), e3.flush())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--cohort-json", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    with open(a.cohort_json, "r", encoding="utf-8") as f:
        c = json.load(f)
    probe_mids: List[str] = []
    for s in sorted(c["strata_breakdown"]):
        probe_mids.extend(c["strata_breakdown"][s]["reproduced_confirmation_9"][:3])

    data_dir = pathlib.Path(a.data_dir)
    per_window: List[Dict[str, object]] = []
    skipped: Dict[str, str] = {}

    for mid in probe_mids:
        st = load_stream(data_dir, mid)
        ts = st.timestamps
        X = st.X
        tags = st.tags_by_schema[TAG_SCHEMA]
        ref_idx = np.where(ts < T_REF_END)[0]
        eval_idx = np.where(ts >= T_CAL_END)[0]
        if len(eval_idx) < 800:
            skipped[mid] = f"eval_frames={len(eval_idx)}<800"
            continue

        X_ref = X[ref_idx]
        tags_ref = [tags[i] for i in ref_idx]
        fin_ref = np.all(np.isfinite(X_ref), axis=1)
        b_cnt_ref = st.active_batch_count[ref_idx]
        b_pcpu_ref = st.active_batch_plan_cpu[ref_idx]
        p50_q = st.quantiles.ref_active_pcpu_p50
        p85_q = st.quantiles.ref_active_pcpu_p85

        X_eval_full = X[eval_idx]
        fin_eval_full = np.all(np.isfinite(X_eval_full), axis=1)
        b_cnt_full = st.active_batch_count[eval_idx]
        b_pcpu_full = st.active_batch_plan_cpu[eval_idx]

        quiet_full = find_window(len(eval_idx), fin_eval_full, lambda k: int(b_cnt_full[k]) == 0)
        if quiet_full is None:
            quiet_full = find_window(
                len(eval_idx), fin_eval_full, lambda k: float(b_pcpu_full[k]) <= 0.6 * p50_q
            )
        if quiet_full is not None:
            s0 = max(0, quiet_full - 180)
            s1 = min(len(eval_idx), s0 + 600)
            ev_sub = eval_idx[s0:s1]
            idle_start = quiet_full - s0
        else:
            ev_sub = eval_idx[:800]
            idle_start = None

        X_base = X[ev_sub].copy()
        tags_ev = [tags[i] for i in ev_sub]
        ts_ev = ts[ev_sub].astype(np.float64)
        fids_ev = np.arange(len(ev_sub), dtype=np.int64)
        fin_ev = np.all(np.isfinite(X_base), axis=1)
        b_cnt_ev = st.active_batch_count[ev_sub]
        b_pcpu_ev = st.active_batch_plan_cpu[ev_sub]

        std_start = find_window(
            len(ev_sub), fin_ev,
            lambda k: int(b_cnt_ev[k]) > 0 and float(b_pcpu_ev[k]) <= p50_q,
            min_offset=60,
        )
        act_start = find_window(len(ev_sub), fin_ev, lambda k: int(b_cnt_ev[k]) > 0, min_offset=60)

        high_candidates = np.where(fin_ref & (b_cnt_ref > 0) & (b_pcpu_ref >= p85_q))[0]
        high_block: Optional[np.ndarray] = None
        if len(high_candidates) >= WIN:
            best_c = int(high_candidates[int(np.argmax(X_ref[high_candidates, 0]))])
            h0 = min(max(0, best_c - WIN // 2), len(X_ref) - WIN)
            high_block = (
                X_ref[h0 : h0 + WIN].copy()
                if np.all(fin_ref[h0 : h0 + WIN])
                else X_ref[high_candidates[:WIN]].copy()
            )

        std_rows = [
            X_ref[i] for i in range(len(X_ref))
            if bool(fin_ref[i]) and int(b_cnt_ref[i]) > 0 and float(b_pcpu_ref[i]) <= p50_q
        ]
        sd_within = (
            np.maximum(np.std(np.stack(std_rows, axis=0), axis=0), 0.5)
            if len(std_rows) >= 30 else np.ones(5) * 2.0
        )

        _e, meta_m0 = build_frozen_unconditioned_engine(
            X_ref, K=1, feature_names=st.feature_names, expected_sampling_interval=10.0,
            floor_holdout_fraction=0.25, enable_retrospective_v51_triage=False,
        )
        _e, meta_m1 = build_frozen_unconditioned_engine(
            X_ref, K="auto", feature_names=st.feature_names, expected_sampling_interval=10.0,
            floor_holdout_fraction=0.25, enable_retrospective_v51_triage=False,
        )
        b_m2 = fit_context_conditioned_bundle(
            X_ref, tags_ref, arm_name="M2", K_per_context=1, feature_names=st.feature_names,
            min_context_ref_frames=MIN_CONTEXT_REF_FRAMES, floor_holdout_fraction=0.25,
        )
        b_m3 = fit_context_conditioned_bundle(
            X_ref, tags_ref, arm_name="M3", K_per_context="auto", feature_names=st.feature_names,
            min_context_ref_frames=MIN_CONTEXT_REF_FRAMES, floor_holdout_fraction=0.25,
        )

        specs: List[Tuple[str, int, np.ndarray]] = []
        if idle_start is not None and high_block is not None:
            Xp = X_base.copy()
            Xp[idle_start : idle_start + WIN] = high_block
            specs.append((PROBES[0], idle_start, Xp))
        if idle_start is not None:
            Xp = X_base.copy()
            for ch in (1, 4):
                Xp[idle_start : idle_start + WIN, ch] = np.clip(
                    Xp[idle_start : idle_start + WIN, ch] + 14.0, 0.0, 99.0
                )
            specs.append((PROBES[1], idle_start, Xp))
        if act_start is not None:
            Xp = X_base.copy()
            Xp[act_start : act_start + WIN, 0] = np.clip(Xp[act_start : act_start + WIN, 0] + 12.0, 0.0, 99.0)
            Xp[act_start : act_start + WIN, 3] = np.clip(Xp[act_start : act_start + WIN, 3] - 12.0, 0.0, 99.0)
            specs.append((PROBES[2], act_start, Xp))
        t_p4 = std_start if std_start is not None else act_start
        if t_p4 is not None:
            Xp = X_base.copy()
            for ch in (0, 4):
                Xp[t_p4 : t_p4 + WIN, ch] = np.clip(
                    Xp[t_p4 : t_p4 + WIN, ch] + 2.2 * sd_within[ch], 0.0, 99.0
                )
            specs.append((PROBES[3], t_p4, Xp))

        # ---- (C0) the paired negative control: same windows, telemetry UNMODIFIED
        ctrl = run_arms(X_base, tags_ev, fids_ev, ts_ev, meta_m0, meta_m1, b_m2, b_m3)

        for pname, w0, X_mod in specs:
            w1 = w0 + WIN
            probe = run_arms(X_mod, tags_ev, fids_ev, ts_ev, meta_m0, meta_m1, b_m2, b_m3)
            for arm in ARMS:
                sp = window_scores(probe[arm][0], probe[arm][1], w0, w1)
                sc = window_scores(ctrl[arm][0], ctrl[arm][1], w0, w1)
                if sp is None or sc is None:
                    continue
                per_window.append({
                    "machine_id": mid, "probe": pname, "arm": arm,
                    "window_start_in_slice": int(w0),
                    "window_tag_histogram": dict(Counter(tags_ev[w0:w1])),
                    "probe_scores": sp, "control_scores": sc,
                })
        print(f"{mid}: probes={len(specs)} idle={idle_start} act={act_start} std={std_start}", flush=True)

    # ---------------- aggregate, probe vs paired control
    summary: Dict[str, Dict[str, object]] = {}
    for pn in PROBES:
        summary[pn] = {}
        for arm in ARMS:
            rows = [r for r in per_window if r["probe"] == pn and r["arm"] == arm]
            n = len(rows)
            if n == 0:
                summary[pn][arm] = {"evaluated_windows": 0}
                continue
            pd_ = [r["probe_scores"] for r in rows]
            cd_ = [r["control_scores"] for r in rows]
            det_p = sum(1 for s in pd_ if s["detected"])
            det_c = sum(1 for s in cd_ if s["detected"])
            ff_p = float(np.mean([s["flagged_frame_fraction"] for s in pd_]))
            ff_c = float(np.mean([s["flagged_frame_fraction"] for s in cd_]))
            led_p = [s["ledger_delta"] for s in pd_ if s["ledger_delta"] is not None]
            led_c = [s["ledger_delta"] for s in cd_ if s["ledger_delta"] is not None]
            sc_p: Counter = Counter()
            for s in pd_:
                sc_p.update(s["scorers"])
            summary[pn][arm] = {
                "evaluated_windows": n,
                "window_detection_rate": round(det_p / n, 4),
                "control_window_detection_rate": round(det_c / n, 4),
                "window_detection_rate_minus_control": round((det_p - det_c) / n, 4),
                "windows_detected_only_with_probe": sum(
                    1 for p, cc in zip(pd_, cd_) if p["detected"] and not cc["detected"]
                ),
                "windows_detected_in_control_too": sum(
                    1 for p, cc in zip(pd_, cd_) if p["detected"] and cc["detected"]
                ),
                "mean_flagged_frame_fraction": round(ff_p, 4),
                "control_mean_flagged_frame_fraction": round(ff_c, 4),
                "mean_flagged_frame_fraction_minus_control": round(ff_p - ff_c, 4),
                "paired_frame_fraction_increases": sum(
                    1 for p, cc in zip(pd_, cd_)
                    if p["flagged_frame_fraction"] > cc["flagged_frame_fraction"] + 1e-12
                ),
                "paired_frame_fraction_unchanged": sum(
                    1 for p, cc in zip(pd_, cd_)
                    if abs(p["flagged_frame_fraction"] - cc["flagged_frame_fraction"]) <= 1e-12
                ),
                "gate1_unknown_window_hit_rate": round(sum(1 for s in pd_ if s["gate1_unknown_hit"]) / n, 4),
                "control_gate1_unknown_window_hit_rate": round(sum(1 for s in cd_ if s["gate1_unknown_hit"]) / n, 4),
                "gate2_ortho_window_hit_rate": round(sum(1 for s in pd_ if s["gate2_ortho_hit"]) / n, 4),
                "control_gate2_ortho_window_hit_rate": round(sum(1 for s in cd_ if s["gate2_ortho_hit"]) / n, 4),
                "mean_cumulative_ledger_delta": round(float(np.mean(led_p)), 4) if led_p else None,
                "control_mean_cumulative_ledger_delta": round(float(np.mean(led_c)), 4) if led_c else None,
                "mean_ledger_delta_minus_control": (
                    round(float(np.mean(led_p)) - float(np.mean(led_c)), 4) if led_p and led_c else None
                ),
                "top_scorers": dict(sc_p.most_common(6)),
            }

    report = {
        "governance_label": "INDEPENDENT_STAGE2_PROBES_WITH_PAIRED_NEGATIVE_CONTROL",
        "artifact_under_test": "context_conditioned_nsad.engine (frozen v5.2.1)",
        "harness": "independent_verification/stage2_independent.py",
        "probe_machines": probe_mids,
        "skipped_machines": skipped,
        "window_frames": WIN,
        "denominator_note": "window_detection_rate denominator is WINDOWS (one per machine x probe x arm), not frames.",
        "probes_summary": summary,
        "per_window_records": per_window,
    }
    outp = pathlib.Path(a.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    with outp.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
