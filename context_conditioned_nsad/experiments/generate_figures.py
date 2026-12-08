"""Generate Stage 0-3 figures for Context-Conditioned NSAD V5.2.1 on Alibaba Cluster Traces."""
from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    repo = pathlib.Path("/home/antigravity/miosync-masa/NSAD")
    s0_path = repo / "results" / "alibaba_stage0" / "stage0_qualification_summary.json"
    conf_path = repo / "results" / "alibaba_context" / "v2018_confirmation_summary.json"
    v17_path = repo / "results" / "alibaba_context" / "v2017_fault_evaluation.json"
    fig_dir = repo / "doc" / "figures" / "alibaba_context"
    fig_dir.mkdir(parents=True, exist_ok=True)

    with s0_path.open("r", encoding="utf-8") as f:
        s0 = json.load(f)
    with conf_path.open("r", encoding="utf-8") as f:
        conf = json.load(f)
    with v17_path.open("r", encoding="utf-8") as f:
        v17 = json.load(f)

    # ------------------------------------------------------------------
    # Figure 1: Stage 0 Channel Completeness & Causal Tag Schema Coverage
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))
    mu_s = s0["v2018_table_summaries"]["machine_usage"]
    tot_r = float(mu_s["total_rows"])
    cols = [
        "cpu_util_percent",
        "mem_util_percent",
        "mem_gps",
        "mkpi",
        "net_in",
        "net_out",
        "disk_io_percent",
    ]
    valid_pcts = []
    for c in cols:
        info = mu_s["per_column"][c]
        inv = info["empty"] + info["eq_neg1"] + info["eq_101"] + info["lt0_other"] + info["gt100_other"]
        valid_pcts.append(100.0 * (1.0 - inv / tot_r))

    colors1 = ["#1f77b4" if p > 99.0 else "#d62728" for p in valid_pcts]
    y_pos = np.arange(len(cols))
    ax1.barh(y_pos, valid_pcts, color=colors1, edgecolor="black", alpha=0.88)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(cols, fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 108)
    ax1.set_xlabel("Valid Observation Coverage (% of 246.9M rows)")
    ax1.set_title("Stage 0A: v2018 Telemetry Completeness Audit")
    for idx, val in enumerate(valid_pcts):
        ax1.text(val + 1.0, idx, f"{val:.2f}%", va="center", fontsize=8.5)

    schemas = s0["v2018_cohort_and_context_qualification"]["cohort_join_and_causal_context_audit"][
        "candidate_causal_tag_schemas"
    ]
    s_names = list(schemas.keys())
    sup_rates = [100.0 * schemas[k]["eval_supported_rate_ge_200_ref"] for k in s_names]
    hold_rates = [100.0 * schemas[k]["eval_total_hold_rate_lt_200_ref"] for k in s_names]
    x_s = np.arange(len(s_names))
    short_s = ["C1:Presence", "C2:PlanTier", "C3:TaskType", "C4:Cont×Batch", "C5:Phase×Batch"]
    ax2.bar(x_s, sup_rates, label="Supported (>=200 Ref frames)", color="#2ca02c", alpha=0.88)
    ax2.bar(x_s, hold_rates, bottom=sup_rates, label="Unseen/Thin -> HOLD", color="#ff7f0e", alpha=0.9)
    ax2.set_xticks(x_s)
    ax2.set_xticklabels(short_s, rotation=18, ha="right", fontsize=9)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Evaluation Frames (%)")
    ax2.set_title("Stage 0B: Out-of-Sample Causal Context Coverage")
    ax2.legend(loc="lower right", fontsize=8.5)
    for idx, hr in enumerate(hold_rates):
        ax2.text(idx, 101.5, f"HOLD {hr:.2f}%", ha="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_stage0_completeness_and_coverage.png", dpi=160)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Stage 1 & 3 VRR vs SDR + M0..M3 Confirmation Comparison
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2))
    disp = conf["summary"]["dispersion_summary_vrr_and_sdr"]
    d_keys = ["M1_gmm_evaluation", "M2_tags_evaluation", "M3_tags_x_gmm_evaluation"]
    d_labels = ["M1 (Unsup GMM)", "M2 (Cmd Tag)", "M3 (Cmd Tag × GMM)", "Ferrara Phase-2 Ref"]
    vrr_vals = [100.0 * disp[k]["trace_vrr_mean"] for k in d_keys] + [95.48]
    sdr_vals = [100.0 * disp[k]["trace_sdr_mean"] for k in d_keys] + [78.75]

    xd = np.arange(len(d_labels))
    w = 0.35
    ax1.bar(xd - w / 2, vrr_vals, width=w, label="Variance Reduction Ratio (VRR)", color="#1f77b4")
    ax1.bar(xd + w / 2, sdr_vals, width=w, label="RMS SD Reduction Ratio (SDR)", color="#17becf")
    ax1.set_xticks(xd)
    ax1.set_xticklabels(d_labels, rotation=15, ha="right", fontsize=9)
    ax1.set_ylabel("Reduction Ratio (%)")
    ax1.set_ylim(0, 108)
    ax1.set_title("Stage 1/3A: VRR vs. SDR (36 Confirmation Machines)")
    ax1.legend(loc="upper left", fontsize=8.5)
    for idx, (vv, sv) in enumerate(zip(vrr_vals, sdr_vals)):
        ax1.text(idx - w / 2, vv + 1.2, f"{vv:.1f}%", ha="center", fontsize=7.8)
        ax1.text(idx + w / 2, sv + 1.2, f"{sv:.1f}%", ha="center", fontsize=7.8)

    arms_s = conf["summary"]["arms_summary"]
    arm_keys = ["M0_uncond_K1", "M1_uncond_Kauto", "M2_context_K1", "M3_context_Kauto"]
    arm_lbls = ["M0 (K=1)", "M1 (K=auto)", "M2 (Tag+K=1)", "M3 (Tag+K=auto)"]
    g1_rates = [100.0 * arms_s[a]["eval_gate1_binary_firing_rate_mean"] for a in arm_keys]
    g2_rates = [100.0 * arms_s[a]["eval_gate2_ortho_firing_rate_mean"] for a in arm_keys]
    unk_rates = [100.0 * arms_s[a]["eval_unknown_regime_rate_mean"] for a in arm_keys]
    tr_rates = [100.0 * arms_s[a]["eval_alarm_rate_near_transition_mean"] for a in arm_keys]

    xa = np.arange(len(arm_keys))
    w2 = 0.20
    ax2.bar(xa - 1.5 * w2, g1_rates, width=w2, label="Gate 1 Binary (%)", color="#4c72b0")
    ax2.bar(xa - 0.5 * w2, g2_rates, width=w2, label="Gate 2 1^perp (%)", color="#55a868")
    ax2.bar(xa + 0.5 * w2, unk_rates, width=w2, label="Unknown Support (%)", color="#c44e52")
    ax2.bar(xa + 1.5 * w2, tr_rates, width=w2, label="Near Cmd Switch <=30s (%)", color="#8172b2")
    ax2.set_xticks(xa)
    ax2.set_xticklabels(arm_lbls, fontsize=9)
    ax2.set_ylabel("Unlabeled Production Telemetry Rate (%)")
    ax2.set_title("Stage 1/3B: Firing & Transition Rates (36 Machines)")
    ax2.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_stage1_vrr_sdr_and_confirmation_arms.png", dpi=160)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3: Stage 2 Command-Response Trajectory & Coupling Structure
    # ------------------------------------------------------------------
    s2_agg = conf["summary"]["stage2_aggregate"]
    step_t = s2_agg["batch_start_step_trajectory"]
    start_b_keys = [
        "pre_60_30s",
        "pre_30_0s",
        "onset_0_10s",
        "ramp_10_30s",
        "active_30_60s",
        "active_60_120s",
        "active_120_180s",
    ]
    start_x_lbls = ["-45s", "-15s", "+5s", "+20s", "+45s", "+90s", "+150s"]
    ref_cpu_traj = [
        step_t[bk]["ref_mean_5ch"][0] if step_t[bk]["ref_mean_5ch"] else np.nan
        for bk in start_b_keys
    ]
    eval_cpu_traj = [
        step_t[bk]["eval_mean_5ch"][0] if step_t[bk]["eval_mean_5ch"] else np.nan
        for bk in start_b_keys
    ]
    ref_net_traj = [
        step_t[bk]["ref_mean_5ch"][3] if step_t[bk]["ref_mean_5ch"] else np.nan
        for bk in start_b_keys
    ]
    eval_net_traj = [
        step_t[bk]["eval_mean_5ch"][3] if step_t[bk]["eval_mean_5ch"] else np.nan
        for bk in start_b_keys
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))
    xt = np.arange(len(start_b_keys))
    ax1.plot(xt, ref_cpu_traj, "o-", lw=2.0, label="CPU % (Ref Envelope Mean)", color="#1f77b4")
    ax1.plot(xt, eval_cpu_traj, "s--", lw=1.8, label="CPU % (Eval Out-of-Sample)", color="#aec7e8")
    ax1.plot(xt, ref_net_traj, "^-", lw=2.0, label="Net Out % (Ref Envelope Mean)", color="#2ca02c")
    ax1.plot(xt, eval_net_traj, "v--", lw=1.8, label="Net Out % (Eval Out-of-Sample)", color="#98df8a")
    ax1.axvline(1.5, color="black", ls=":", lw=1.2, label="Batch Start Edge (t=0)")
    ax1.set_xticks(xt)
    ax1.set_xticklabels(start_x_lbls)
    ax1.set_xlabel("Elapsed Time Relative to Batch Command Start")
    ax1.set_ylabel("Telemetry Level (% Normalized)")
    ax1.set_title("Stage 2A: Command Step-Response Trajectory")
    ax1.legend(loc="best", fontsize=8)

    diff_R = np.asarray(s2_agg["mean_high_batch_corr_matrix_5ch"], dtype=np.float64) - np.asarray(
        s2_agg["mean_idle_corr_matrix_5ch"], dtype=np.float64
    )

    short_ch = ["CPU", "MEM", "NET_IN", "NET_OUT", "DISK_IO"]
    im = ax2.imshow(diff_R, cmap="coolwarm", vmin=-0.35, vmax=0.35)
    ax2.set_xticks(range(5))
    ax2.set_xticklabels(short_ch, fontsize=9)
    ax2.set_yticks(range(5))
    ax2.set_yticklabels(short_ch, fontsize=9)
    ax2.set_title("Stage 2B: Coupling Shift ΔR (High-Batch minus Idle)")
    for r_i in range(5):
        for c_i in range(5):
            ax2.text(c_i, r_i, f"{diff_R[r_i, c_i]:+.2f}", ha="center", va="center", fontsize=8.5)
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_stage2_response_and_coupling.png", dpi=160)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 4: Stage 3 Auxiliary v2017 Real-Fault Eval & Model Footprint
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))
    v17_s = v17["homogeneous_peer_reference_summary_by_arm"]
    far_v17 = [100.0 * v17_s[a]["verified_false_alarm_rate_strict_dev"] for a in arm_keys]
    det_v17 = [100.0 * v17_s[a]["fault_detection_rate_any"] for a in arm_keys]

    xv = np.arange(len(arm_keys))
    ax1.bar(xv - 0.18, far_v17, width=0.34, label="Verified Peer False Alarm Rate (%)", color="#e377c2")
    ax1_r = ax1.twinx()
    ax1_r.bar(xv + 0.18, det_v17, width=0.34, label="v2017 softerror Detection Rate (%)", color="#2ca02c", alpha=0.85)
    ax1.set_xticks(xv)
    ax1.set_xticklabels(arm_lbls, fontsize=9)
    ax1.set_ylabel("Clean Peer FAR (%)", color="#c51b7d")
    ax1_r.set_ylabel("Fault Machine Detection Rate (%)", color="#1b7837")
    ax1_r.set_ylim(0, 115)
    ax1.set_title("Stage 3C: v2017 Labeled Fault Detection vs. Peer FAR")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8)

    dyn_kb = [arms_s[a]["mean_dynamic_state_memory_kb"] for a in arm_keys]
    mod_kb = [arms_s[a]["mean_model_footprint_kb"] for a in arm_keys]
    fps = [arms_s[a]["mean_throughput_frames_per_sec"] for a in arm_keys]
    ax2.bar(xv - 0.18, dyn_kb, width=0.34, label="Dynamic State Memory (KB)", color="#1f77b4")
    ax2.bar(xv + 0.18, mod_kb, width=0.34, label="Frozen Model Footprint (KB)", color="#ff7f0e")
    ax2.set_xticks(xv)
    ax2.set_xticklabels(arm_lbls, fontsize=9)
    ax2.set_ylabel("Memory Footprint (KB)")
    ax2.set_title("Stage 3D: State Memory, Model Size & Throughput")
    ax2.legend(loc="upper left", fontsize=8.5)
    for idx, fp_v in enumerate(fps):
        top_y = max(dyn_kb[idx], mod_kb[idx])
        ax2.text(idx, top_y * 1.03, f"{fp_v:,.0f} fr/s", ha="center", fontsize=8)
    ax2.set_ylim(0, max(max(dyn_kb), max(mod_kb)) * 1.18)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_stage3_v2017_faults_and_footprint.png", dpi=160)
    plt.close(fig)
    print(f"Generated 4 figures in {fig_dir}")


if __name__ == "__main__":
    main()
