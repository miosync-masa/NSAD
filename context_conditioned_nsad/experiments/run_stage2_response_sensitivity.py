"""Stage 2 Controlled Command-Response Structural Sensitivity Probes on Real Alibaba v2018 Streams.

NOTE: All four probes below are **explicitly labeled controlled structural perturbations**
applied to real confirmation-cohort server streams during Evaluation (`Days 5-8`), never
conflated with natural unlabeled telemetry or v2017 real `server_event.csv` faults:

  - `P1_real_highload_replay_during_idle`:
      Replays an actual normal high-batch telemetry segment from the *same* server into a
      verified `tier0_idle` command window (`60` frames = `10 min`) — zero synthetic noise!
      Tests immunity to cross-context GMM regime hijack (`M1` vs `M2`/`M3`).
  - `P2_post_job_settling_retention`:
      Simulates incomplete post-job resource release (`+14%` memory & disk I/O retention for
      `60` frames after batch completion returns command state to `tier0_idle`).
  - `P3_intra_command_differential_decoupling`:
      Zero-sum differential decoupling (`+12%` CPU, `-12%` net_out, net common-mode shift = `0`)
      during an active batch window (`60` frames), testing Gate 2 `1^perp` (`TwoStageOrthoCUSUM`)
      and `SpatialMomentDiagnosis` attribution when Gate 1 common-mode projections cancel.
  - `P4_sub_global_efficiency_degradation`:
      Moderate excess resource cost (`+2.2 * sd_within_context` on CPU & disk I/O during
      `tier1_std_batch`) that remains masked inside the wide unconditioned global range
      (`idle`..`high_batch`) but departs from `p_N(x_t | c_t)`.
"""
from __future__ import annotations

from collections import Counter
import json
import pathlib
from typing import Dict, List, Optional, Tuple

import numpy as np

from context_conditioned_nsad.alibaba_adapter import CausalMachineStream
from context_conditioned_nsad.engine import (
    ContextConditionedNSADEngine,
    build_frozen_unconditioned_engine,
    fit_context_conditioned_bundle,
)
from context_conditioned_nsad.experiments.run_comparative_evaluation import (
    T_CAL_END,
    T_REF_END,
    load_v2018_cohort_streams,
)


def _find_contiguous_tag_window(
    tags: List[str],
    finite_mask: np.ndarray,
    predicate,
    length: int = 60,
    min_offset: int = 120,
) -> Optional[int]:
    run = 0
    for i in range(min_offset, len(tags)):
        if bool(finite_mask[i]) and predicate(tags[i]):
            run += 1
            if run >= length:
                return i - length + 1
        else:
            run = 0
    return None


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--tag-schema", default="C5_phase_x_batch_tier")
    args = ap.parse_args()

    repo = pathlib.Path("/home/antigravity/miosync-masa/NSAD")
    b18 = repo / "ALIBABA" / "v2018"
    out_path = repo / "results" / "alibaba_context" / "stage2_response_probes.json"

    with (b18 / "stage0_cohort_manifest.json").open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    # Run across the first 12 confirmation machines (3 per stratum) using the frozen spec
    probe_mids = []
    for sname in sorted(manifest["strata_breakdown"].keys()):
        probe_mids.extend(manifest["strata_breakdown"][sname]["confirmation_9"][:3])

    streams = load_v2018_cohort_streams(b18, probe_mids)
    tag_schema = args.tag_schema
    win_len = 60

    probe_names = (
        "P1_real_highload_replay_during_idle",
        "P2_post_job_settling_retention",
        "P3_intra_command_differential_decoupling",
        "P4_sub_global_efficiency_degradation",
    )
    arm_names = ("M0_uncond_K1", "M1_uncond_Kauto", "M2_context_K1", "M3_context_Kauto")

    agg = {
        pn: {
            arm: {
                "evaluated_windows": 0,
                "detected_windows": 0,
                "mean_flagged_frame_fraction": [],
                "gate1_binary_hit_windows": 0,
                "gate1_unknown_hit_windows": 0,
                "gate2_ortho_hit_windows": 0,
                "scorers_fired": Counter(),
                "mechanisms": Counter(),
                "mean_ledger_delta": [],
            }
            for arm in arm_names
        }
        for pn in probe_names
    }

    for mid in probe_mids:
        st: CausalMachineStream = streams[mid]
        ts = st.timestamps
        X = st.X
        tags = st.tags_by_schema[tag_schema]

        ref_idx = np.where(ts < T_REF_END)[0]
        eval_idx = np.where(ts >= T_CAL_END)[0]
        if len(eval_idx) < 800:
            continue

        X_ref = X[ref_idx]
        tags_ref = [tags[i] for i in ref_idx]
        # Search full Evaluation span for natural quiet (idle, or low-tier <= 0.5*p50) & active windows
        X_eval_full = X[eval_idx]
        fin_eval_full = np.all(np.isfinite(X_eval_full), axis=1)
        b_cnt_full = st.active_batch_count[eval_idx]
        b_pcpu_full = st.active_batch_plan_cpu[eval_idx]
        p50_q = st.quantiles.ref_active_pcpu_p50
        p85_q = st.quantiles.ref_active_pcpu_p85

        quiet_full = _find_contiguous_tag_window(
            list(range(len(eval_idx))),
            fin_eval_full,
            lambda k: int(b_cnt_full[k]) == 0,
            length=win_len,
            min_offset=120,
        )
        if quiet_full is None:
            quiet_full = _find_contiguous_tag_window(
                list(range(len(eval_idx))),
                fin_eval_full,
                lambda k: float(b_pcpu_full[k]) <= 0.6 * p50_q,
                length=win_len,
                min_offset=120,
            )

        # Anchor a 600-frame evaluation slice around `quiet_full` if found, else `eval_idx[:1200]`
        if quiet_full is not None:
            s0 = max(0, quiet_full - 180)
            s1 = min(len(eval_idx), s0 + 600)
            ev_sub = eval_idx[s0:s1]
            idle_start = quiet_full - s0
        else:
            ev_sub = eval_idx[:800]
            idle_start = None

        X_ev_base = X[ev_sub].copy()
        tags_ev = [tags[i] for i in ev_sub]
        ts_ev = ts[ev_sub].astype(np.float64)
        fids_ev = np.arange(len(ev_sub), dtype=np.int64)
        fin_ev = np.all(np.isfinite(X_ev_base), axis=1)
        b_cnt_ev = st.active_batch_count[ev_sub]
        b_pcpu_ev = st.active_batch_plan_cpu[ev_sub]

        std_start = _find_contiguous_tag_window(
            list(range(len(ev_sub))),
            fin_ev,
            lambda k: int(b_cnt_ev[k]) > 0 and float(b_pcpu_ev[k]) <= p50_q,
            length=win_len,
            min_offset=60,
        )
        act_start = _find_contiguous_tag_window(
            list(range(len(ev_sub))),
            fin_ev,
            lambda k: int(b_cnt_ev[k]) > 0,
            length=win_len,
            min_offset=60,
        )

        # Select top-utilization real high-batch (`pcpu >= p85`) frames from Reference on the same server for P1
        fin_ref = np.all(np.isfinite(X_ref), axis=1)
        b_cnt_ref = st.active_batch_count[ref_idx]
        b_pcpu_ref = st.active_batch_plan_cpu[ref_idx]
        high_candidates = np.where(fin_ref & (b_cnt_ref > 0) & (b_pcpu_ref >= p85_q))[0]
        high_burst_block: Optional[np.ndarray] = None
        if len(high_candidates) >= win_len:
            # Pick contiguous 60-frame window around peak real CPU utilization in high_candidates
            best_c = int(high_candidates[int(np.argmax(X_ref[high_candidates, 0]))])
            h0 = min(max(0, best_c - win_len // 2), len(X_ref) - win_len)
            if np.all(fin_ref[h0 : h0 + win_len]):
                high_burst_block = X_ref[h0 : h0 + win_len].copy()
            else:
                high_burst_block = X_ref[high_candidates[:win_len]].copy()

        # Within-context SD of standard active batch in Reference for P4 scaling
        std_ref_rows = [
            X_ref[i]
            for i in range(len(X_ref))
            if bool(fin_ref[i]) and int(b_cnt_ref[i]) > 0 and float(b_pcpu_ref[i]) <= p50_q
        ]
        sd_within_std = (
            np.maximum(np.std(np.stack(std_ref_rows, axis=0), axis=0), 0.5)
            if len(std_ref_rows) >= 30
            else np.ones(5) * 2.0
        )

        # Fit frozen models once per machine
        _, meta_m0 = build_frozen_unconditioned_engine(
            X_ref, K=1, feature_names=st.feature_names, expected_sampling_interval=10.0, floor_holdout_fraction=0.25, enable_retrospective_v51_triage=False
        )
        _, meta_m1 = build_frozen_unconditioned_engine(
            X_ref, K="auto", feature_names=st.feature_names, expected_sampling_interval=10.0, floor_holdout_fraction=0.25, enable_retrospective_v51_triage=False
        )
        b_m2 = fit_context_conditioned_bundle(
            X_ref, tags_ref, arm_name="M2", K_per_context=1, feature_names=st.feature_names, min_context_ref_frames=200, floor_holdout_fraction=0.25
        )
        b_m3 = fit_context_conditioned_bundle(
            X_ref, tags_ref, arm_name="M3", K_per_context="auto", feature_names=st.feature_names, min_context_ref_frames=200, floor_holdout_fraction=0.25
        )

        probe_specs: List[Tuple[str, Optional[int], Optional[np.ndarray]]] = []

        # P1: Replay real peak-batch telemetry from same server into real quiet/idle command window
        if idle_start is not None and high_burst_block is not None:
            Xp1 = X_ev_base.copy()
            Xp1[idle_start : idle_start + win_len] = high_burst_block
            probe_specs.append(("P1_real_highload_replay_during_idle", idle_start, Xp1))

        # P2: Post-job lingering memory & disk I/O retention during idle
        if idle_start is not None:
            Xp2 = X_ev_base.copy()
            Xp2[idle_start : idle_start + win_len, 1] = np.clip(
                Xp2[idle_start : idle_start + win_len, 1] + 14.0, 0.0, 99.0
            )
            Xp2[idle_start : idle_start + win_len, 4] = np.clip(
                Xp2[idle_start : idle_start + win_len, 4] + 14.0, 0.0, 99.0
            )
            probe_specs.append(("P2_post_job_settling_retention", idle_start, Xp2))

        # P3: Balanced differential decoupling (+12% CPU, -12% NET_OUT) during active command
        if act_start is not None:
            Xp3 = X_ev_base.copy()
            Xp3[act_start : act_start + win_len, 0] = np.clip(
                Xp3[act_start : act_start + win_len, 0] + 12.0, 0.0, 99.0
            )
            Xp3[act_start : act_start + win_len, 3] = np.clip(
                Xp3[act_start : act_start + win_len, 3] - 12.0, 0.0, 99.0
            )
            probe_specs.append(("P3_intra_command_differential_decoupling", act_start, Xp3))

        # P4: Moderate within-context efficiency degradation (+2.2 * sd_within) on CPU & disk I/O
        t_p4 = std_start if std_start is not None else act_start
        if t_p4 is not None:
            Xp4 = X_ev_base.copy()
            Xp4[t_p4 : t_p4 + win_len, 0] = np.clip(
                Xp4[t_p4 : t_p4 + win_len, 0] + 2.2 * sd_within_std[0], 0.0, 99.0
            )
            Xp4[t_p4 : t_p4 + win_len, 4] = np.clip(
                Xp4[t_p4 : t_p4 + win_len, 4] + 2.2 * sd_within_std[4], 0.0, 99.0
            )
            probe_specs.append(("P4_sub_global_efficiency_degradation", t_p4, Xp4))

        for pname, w0, X_mod in probe_specs:
            assert w0 is not None and X_mod is not None
            w1 = w0 + win_len

            e0 = meta_m0["factory"]()
            e1 = meta_m1["factory"]()
            e2 = ContextConditionedNSADEngine(b_m2, expected_sampling_interval=10.0)
            e3 = ContextConditionedNSADEngine(b_m3, expected_sampling_interval=10.0)

            res_arms = {
                "M0_uncond_K1": (e0.process_chunk(X_mod, frame_ids=fids_ev, timestamps=ts_ev), e0.flush()),
                "M1_uncond_Kauto": (e1.process_chunk(X_mod, frame_ids=fids_ev, timestamps=ts_ev), e1.flush()),
                "M2_context_K1": (e2.process_chunk(X_mod, tags_ev, frame_ids=fids_ev, timestamps=ts_ev), e2.flush()),
                "M3_context_Kauto": (e3.process_chunk(X_mod, tags_ev, frame_ids=fids_ev, timestamps=ts_ev), e3.flush()),
            }

            for arm, (r, fl) in res_arms.items():
                rec = agg[pname][arm]
                obs_w = r.observable_mask[w0:w1]
                if not np.any(obs_w):
                    continue
                rec["evaluated_windows"] += 1
                g1_b = r.gate1_binary[w0:w1][obs_w] > 0
                g1_u = r.gate1_unknown_mask[w0:w1][obs_w]
                g2_o = r.realtime_flagged[w0:w1][obs_w]
                any_f = g1_b | g1_u | g2_o

                if np.any(any_f):
                    rec["detected_windows"] += 1
                if np.any(g1_b):
                    rec["gate1_binary_hit_windows"] += 1
                if np.any(g1_u):
                    rec["gate1_unknown_hit_windows"] += 1
                if np.any(g2_o):
                    rec["gate2_ortho_hit_windows"] += 1
                rec["mean_flagged_frame_fraction"].append(float(np.mean(any_f)))

                led_pre = r.frozen_cumulative_ledger[max(0, w0 - 1)]
                led_post = r.frozen_cumulative_ledger[w1 - 1]
                if np.isfinite(led_pre) and np.isfinite(led_post):
                    rec["mean_ledger_delta"].append(float(led_post - led_pre))

                obs_rows = np.flatnonzero(r.observable_mask)
                all_eps = list(r.diagnosed_episodes) + list(fl.get("realtime_episodes", []))
                if len(obs_rows) > 0:
                    for ep in all_eps:
                        ep_s = int(obs_rows[min(max(0, int(ep.start_frame)), len(obs_rows) - 1)])
                        ep_e = int(obs_rows[min(max(0, int(ep.end_frame)), len(obs_rows) - 1)])
                        if ep_e >= w0 and ep_s <= w1:
                            rec["mechanisms"][ep.primary_mechanism] += 1
                            for sn in ep.active_gate1_scorers:
                                rec["scorers_fired"][sn] += 1

    out_summary = {}
    for pn in probe_names:
        out_summary[pn] = {}
        for arm in arm_names:
            rec = agg[pn][arm]
            nw = max(1, rec["evaluated_windows"])
            out_summary[pn][arm] = {
                "evaluated_windows": rec["evaluated_windows"],
                "window_detection_rate": round(rec["detected_windows"] / nw, 4),
                "mean_flagged_frame_fraction": round(
                    float(np.mean(rec["mean_flagged_frame_fraction"]))
                    if rec["mean_flagged_frame_fraction"]
                    else 0.0,
                    4,
                ),
                "gate1_binary_window_hit_rate": round(rec["gate1_binary_hit_windows"] / nw, 4),
                "gate1_unknown_window_hit_rate": round(rec["gate1_unknown_hit_windows"] / nw, 4),
                "gate2_ortho_window_hit_rate": round(rec["gate2_ortho_hit_windows"] / nw, 4),
                "mean_cumulative_ledger_delta": round(
                    float(np.mean(rec["mean_ledger_delta"])) if rec["mean_ledger_delta"] else 0.0,
                    4,
                ),
                "top_scorers": dict(rec["scorers_fired"].most_common(6)),
                "top_mechanisms": dict(rec["mechanisms"].most_common(5)),
            }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "note": "Explicitly labeled controlled perturbations on real confirmation-cohort streams; never conflated with natural field events.",
                "window_frames": win_len,
                "probes_summary": out_summary,
            },
            f,
            indent=2,
        )
    print(json.dumps(out_summary, indent=2))


if __name__ == "__main__":
    main()
