"""Generate Figure 5 summarizing Stage 2 P1b Counterfactual Command-Tag Swap Results."""
from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    repo = pathlib.Path("/home/antigravity/miosync-masa/NSAD")
    in_p = repo / "results" / "alibaba_context" / "stage2_p1b_tag_swap.json"
    out_p = repo / "doc" / "figures" / "alibaba_context" / "fig5_stage2_p1b_tag_swap.png"

    data = json.loads(in_p.read_text(encoding="utf-8"))
    rate_dist = data["spaces"]["rate_5d"]["distinct_command_tier"]["causal_warmup_256"]
    raw_dist = data["spaces"]["raw_5d"]["distinct_command_tier"]["causal_warmup_256"]

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.8), dpi=160)
    plt.subplots_adjust(hspace=0.38, wspace=0.30)

    arms = ["M0_uncond_K1", "M1_uncond_Kauto", "M2_context_K1", "M3_context_Kauto"]
    arm_labels = ["M0\n(Uncond K=1)", "M1\n(Uncond GMM)", "M2\n(Tag + K=1)", "M3\n(Tag + GMM)"]
    channels = ["unknown", "gate1", "gate2", "combined"]
    ch_labels = ["Unknown", "Gate 1", "Gate 2 (1^perp)", "Combined"]
    colors = ["#4c78a8", "#f58518", "#54a24b", "#e45756"]

    # Panel A: Rate-5D HIGH_OBS_TO_LOW_TAG Frame-Paired Selective Concordance P(Match=0, Mismatch=1)
    ax = axes[0, 0]
    x = np.arange(len(arms))
    width = 0.19
    hi_blk = rate_dist["HIGH_OBS_TO_LOW_TAG"]["arms"]
    for idx, (ch, clab, col) in enumerate(zip(channels, ch_labels, colors)):
        vals = [
            100.0 * hi_blk[a]["channels"][ch]["frame_paired"]["p01_selective_concordance"]
            for a in arms
        ]
        bars = ax.bar(x + (idx - 1.5) * width, vals, width, label=clab, color=col, alpha=0.9)
        for b, v in zip(bars, vals):
            if v >= 1.0:
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    v + 0.7,
                    f"{v:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )
    ax.set_xticks(x)
    ax.set_xticklabels(arm_labels, fontsize=9)
    ax.set_ylabel("Frame Selective Concordance P(0, 1) [%]", fontsize=9.5)
    ax.set_ylim(0, 48)
    ax.set_title(
        "(A) Rate-5D High-Load Waveform (High -> Low Tag, N=5,940 frames)\n"
        "M0/M1 Exact 0.0% Invariance vs M2/M3 Command Selectivity",
        fontsize=9.8,
        fontweight="bold",
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8, loc="upper left", ncol=2)

    # Panel B: Rate-5D Sustained-Window (>=4/60) 2x2 Decomposition for M2 Across Swap Directions
    ax = axes[0, 1]
    dirs = ["HIGH_OBS_TO_LOW_TAG", "HIGH_OBS_TO_IDLE_TAG", "LOW_OBS_TO_HIGH_TAG"]
    dir_labels = [
        "High-Obs:\nHigh -> Low\n(N=99 wins)",
        "High-Obs:\nHigh -> Idle\n(N=99 wins)",
        "Low-Obs:\nLow -> High\n(N=97 wins)",
    ]
    xd = np.arange(len(dirs))
    w2 = 0.22
    for idx, (ch, clab, col) in enumerate(
        [
            ("unknown", "Unknown P(0,1)", "#4c78a8"),
            ("gate1", "Gate 1 P(0,1)", "#f58518"),
            ("gate2", "Gate 2 P(0,1)", "#54a24b"),
            ("combined", "Combined P(0,1)", "#e45756"),
        ]
    ):
        vals = [
            100.0
            * rate_dist[dn]["arms"]["M2_context_K1"]["channels"][ch][
                "window_sustained_ge4_of_60"
            ]["p01_selective_concordance"]
            for dn in dirs
        ]
        bars = ax.bar(xd + (idx - 1.5) * w2 * 0.9, vals, w2 * 0.88, label=clab, color=col)
        for b, v in zip(bars, vals):
            if v >= 1.5:
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    v + 0.8,
                    f"{v:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )
    ax.set_xticks(xd)
    ax.set_xticklabels(dir_labels, fontsize=9)
    ax.set_ylabel("Window Selective Concordance P(0, 1) [%]", fontsize=9.5)
    ax.set_ylim(0, 58)
    ax.set_title(
        "(B) Rate-5D M2 (Tag + K=1) Sustained-Window Selectivity (>=4/60)\n"
        "High->Low: Gate 1/Unknown Lead; Low->High: Gate 2 (1^perp) Leads",
        fontsize=9.8,
        fontweight="bold",
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8, loc="upper right", ncol=2)

    # Panel C: Fixed-Reference Cumulative Deviation Ledger (Matched vs Mismatched + Dominance %)
    ax = axes[1, 0]
    cats = [
        ("HIGH_OBS_TO_LOW_TAG", "M0_uncond_K1", "M0\nHigh->Low"),
        ("HIGH_OBS_TO_LOW_TAG", "M1_uncond_Kauto", "M1\nHigh->Low"),
        ("HIGH_OBS_TO_LOW_TAG", "M2_context_K1", "M2\nHigh->Low"),
        ("HIGH_OBS_TO_IDLE_TAG", "M2_context_K1", "M2\nHigh->Idle"),
        ("LOW_OBS_TO_HIGH_TAG", "M2_context_K1", "M2\nLow->High"),
        ("LOW_OBS_TO_HIGH_TAG", "M3_context_Kauto", "M3\nLow->High"),
    ]
    xc = np.arange(len(cats))
    mat_v = [
        rate_dist[dn]["arms"][am]["fixed_reference_cumulative_ledger"]["matched_mean"]
        for dn, am, _ in cats
    ]
    mis_v = [
        rate_dist[dn]["arms"][am]["fixed_reference_cumulative_ledger"]["mismatched_mean"]
        for dn, am, _ in cats
    ]
    dom_p = [
        100.0 * rate_dist[dn]["arms"][am]["fixed_reference_cumulative_ledger"]["p_mismatch_gt_match"]
        for dn, am, _ in cats
    ]
    ax.bar(xc - 0.17, mat_v, 0.33, label="Matched Tag (True)", color="#72b7b2")
    b2 = ax.bar(xc + 0.17, mis_v, 0.33, label="Mismatched Tag (Swapped)", color="#e45756")
    for b, dp, mv in zip(b2, dom_p, mis_v):
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            mv + 2.0,
            f"P(mis>mat)\n={dp:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.2,
            fontweight="bold" if dp > 50 else "normal",
        )
    ax.set_xticks(xc)
    ax.set_xticklabels([lb for _, _, lb in cats], fontsize=8.5)
    ax.set_ylabel("Mean Window Ledger Increment Delta L", fontsize=9.5)
    ax.set_ylim(0, 140)
    ax.set_title(
        "(C) Rate-5D Fixed-Reference Cumulative Deviation Ledger (Delta L)\n"
        "M2 Escalates Ledger in 91.9%-93.9% of Windows in Both Directions",
        fontsize=9.8,
        fontweight="bold",
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.2, loc="upper left", ncol=2)

    # Panel D: Raw-5D (Monotonic Counters) vs Rate-5D (Causal Rates) Contrast on M2 HIGH->LOW
    ax = axes[1, 1]
    metrics_labels = [
        "Combined\nMatched Fire",
        "Combined\nMismatched Fire",
        "Combined\nFrame P(0,1)",
        "Combined\nWin P(0,1)",
        "Ledger\nP(mis > mat)",
    ]
    m2_raw = raw_dist["HIGH_OBS_TO_LOW_TAG"]["arms"]["M2_context_K1"]
    m2_rat = rate_dist["HIGH_OBS_TO_LOW_TAG"]["arms"]["M2_context_K1"]

    raw_vals = [
        100.0 * m2_raw["channels"]["combined"]["frame_paired"]["matched_fire_rate"],
        100.0 * m2_raw["channels"]["combined"]["frame_paired"]["mismatched_fire_rate"],
        100.0 * m2_raw["channels"]["combined"]["frame_paired"]["p01_selective_concordance"],
        100.0 * m2_raw["channels"]["combined"]["window_sustained_ge4_of_60"]["p01_selective_concordance"],
        100.0 * m2_raw["fixed_reference_cumulative_ledger"]["p_mismatch_gt_match"],
    ]
    rat_vals = [
        100.0 * m2_rat["channels"]["combined"]["frame_paired"]["matched_fire_rate"],
        100.0 * m2_rat["channels"]["combined"]["frame_paired"]["mismatched_fire_rate"],
        100.0 * m2_rat["channels"]["combined"]["frame_paired"]["p01_selective_concordance"],
        100.0 * m2_rat["channels"]["combined"]["window_sustained_ge4_of_60"]["p01_selective_concordance"],
        100.0 * m2_rat["fixed_reference_cumulative_ledger"]["p_mismatch_gt_match"],
    ]
    xm = np.arange(len(metrics_labels))
    br1 = ax.bar(xm - 0.17, raw_vals, 0.33, label="Raw-5D (Monotonic Counters)", color="#9d755d")
    br2 = ax.bar(xm + 0.17, rat_vals, 0.33, label="Rate-5D (Causal Byte Rates)", color="#2b5c8f")
    for bars in (br1, br2):
        for b in bars:
            h = b.get_height()
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                h + 1.5,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.3,
            )
    ax.set_xticks(xm)
    ax.set_xticklabels(metrics_labels, fontsize=8.5)
    ax.set_ylabel("Percentage [%]", fontsize=9.5)
    ax.set_ylim(0, 114)
    ax.set_title(
        "(D) Raw-5D vs Rate-5D on Identical 99 High-Load Windows (M2)\n"
        "Raw Counters Saturate Matched=100%; Rate-5D Unlocks P(0,1) Selectivity",
        fontsize=9.8,
        fontweight="bold",
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.5, loc="upper right")

    fig.suptitle(
        "NSAD V5.2.1 x Phase 2 — Stage 2 P1b Counterfactual Command-Tag Swap (36 Confirmation Servers, Untouched Days 5-8 Waveforms)",
        fontsize=11.5,
        fontweight="bold",
        y=0.985,
    )
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    print(f"Generated {out_p}")


if __name__ == "__main__":
    main()
