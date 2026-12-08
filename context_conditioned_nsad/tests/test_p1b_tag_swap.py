"""Regression and governance tests for Stage 2 P1b counterfactual command-tag swap."""
from __future__ import annotations

import pathlib
import subprocess

import numpy as np

from context_conditioned_nsad.engine import (
    ContextConditionedNSADEngine,
    build_frozen_unconditioned_engine,
    fit_context_conditioned_bundle,
)
from context_conditioned_nsad.experiments.run_stage2_p1b_tag_swap import (
    _run_paired_window_on_arm,
    _summarize_paired_binary,
    exact_two_sided_binomial_p,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def test_verification_targets_and_existing_p1_are_completely_untouched():
    """Ensure `main`, `exp/carbon-context-conditioned-nsad` (`5a09063`), and existing P1 are unchanged."""
    # 1. Verify `exp/carbon-context-conditioned-nsad` still points to `5a09063`
    rev_branch = subprocess.run(
        ["git", "rev-parse", "--short=7", "exp/carbon-context-conditioned-nsad"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert rev_branch == "5a09063", (
        f"Verification branch exp/carbon-context-conditioned-nsad moved: {rev_branch}"
    )

    # 2. Verify zero modification to existing P1 code, existing P1 results, and frozen core vs 5a09063
    diff_existing = subprocess.run(
        [
            "git",
            "diff",
            "5a09063",
            "--",
            "lambda3_detector",
            ":(exclude)lambda3_detector/gate2/streaming_engine.py",
            "phase2_embedded",
            "context_conditioned_nsad/experiments/run_stage2_response_sensitivity.py",
            "results/alibaba_context/stage2_response_probes.json",
            "results/alibaba_context/v2018_confirmation_summary.json",
            "results/alibaba_context/v2018_exploratory_pilot.json",
            "results/alibaba_context/v2017_fault_evaluation.json",
            "results/alibaba_context/v2018_rate_space_diagnostic.json",
            "doc/explorations/alibaba_context_conditioned_nsad_results.md",
            "doc/explorations/alibaba_stage0_data_qualification.md",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert diff_existing.stdout == "", (
        f"Existing verification artifacts modified relative to 5a09063:\n{diff_existing.stdout}"
    )


def test_p1b_bidirectional_tag_swap_and_negative_control_invariance():
    """Verify M0/M1 tag invariance (`diff == 0`) and M2 bidirectional tag-swap selectivity."""
    rng = np.random.default_rng(20261208)
    d = 5
    fnames = ("c0", "c1", "c2", "c3", "c4")

    # Reference data (strictly disjoint from evaluation waveforms):
    # Alternating 100-frame blocks of `cmd_low` (mu=0) and realistic anisotropic `cmd_high`
    # (CPU/Disk rise strongly while Mem/Net shift modestly -> non-zero projection in 1^perp!)
    mu_low = np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    mu_high = np.array([8.0, 1.0, 0.5, 0.5, 4.5], dtype=np.float64)
    n_blocks_ref = 16
    block_len = 100
    X_ref_blocks = []
    tags_ref: list[str] = []
    for b in range(n_blocks_ref):
        if b % 2 == 0:
            X_ref_blocks.append(rng.normal(mu_low, 0.8, size=(block_len, d)))
            tags_ref.extend(["cmd_low"] * block_len)
        else:
            X_ref_blocks.append(rng.normal(mu_high, 0.8, size=(block_len, d)))
            tags_ref.extend(["cmd_high"] * block_len)
    X_ref = np.vstack(X_ref_blocks)

    # Out-of-sample continuous streams (never seen in fit!)
    warm_len = 256
    win_len = 60
    X_warm_for_high = rng.normal(mu_high, 0.8, size=(warm_len, d))
    tags_warm_for_high = ["cmd_high"] * warm_len

    X_warm_for_low = rng.normal(mu_low, 0.8, size=(warm_len, d))
    tags_warm_for_low = ["cmd_low"] * warm_len

    fids_warm = np.arange(warm_len, dtype=np.int64)
    ts_warm = fids_warm.astype(np.float64) * 10.0

    X_eval_high = rng.normal(mu_high, 0.8, size=(win_len, d))
    X_eval_low = rng.normal(mu_low, 0.8, size=(win_len, d))
    fids_eval = np.arange(warm_len, warm_len + win_len, dtype=np.int64)
    ts_eval = fids_eval.astype(np.float64) * 10.0

    _, meta_m0 = build_frozen_unconditioned_engine(
        X_ref,
        K=1,
        feature_names=fnames,
        expected_sampling_interval=10.0,
        floor_holdout_fraction=0.25,
        random_state=0,
        enable_retrospective_v51_triage=False,
    )
    _, meta_m1 = build_frozen_unconditioned_engine(
        X_ref,
        K="auto",
        feature_names=fnames,
        expected_sampling_interval=10.0,
        floor_holdout_fraction=0.25,
        random_state=0,
        enable_retrospective_v51_triage=False,
    )
    b_m2 = fit_context_conditioned_bundle(
        X_ref,
        tags_ref,
        arm_name="M2",
        K_per_context=1,
        feature_names=fnames,
        min_context_ref_frames=200,
        floor_holdout_fraction=0.25,
        random_state=0,
    )

    # 1. Negative controls M0 and M1 MUST be strictly invariant to tag changes
    for arm_name, factory in (("M0", meta_m0["factory"]), ("M1", meta_m1["factory"])):
        out_nc = _run_paired_window_on_arm(
            arm_name=arm_name,
            make_engine=factory,
            is_context_arm=False,
            supported_tags=None,
            X_warm=X_warm_for_high,
            tags_warm=tags_warm_for_high,
            fids_warm=fids_warm,
            ts_warm=ts_warm,
            X_eval=X_eval_high,
            fids_eval=fids_eval,
            ts_eval=ts_eval,
            tag_match="cmd_high",
            tag_swap="cmd_low",
            use_warmup=True,
        )
        assert out_nc["max_abs_diff"] == 0.0
        assert out_nc["ledger_delta_match"] == out_nc["ledger_delta_mismatch"]
        ym, ys = np.asarray(out_nc["channels"]["combined"][0]), np.asarray(
            out_nc["channels"]["combined"][1]
        )
        st = _summarize_paired_binary(ym, ys)
        assert st["p01_selective_concordance"] == 0.0
        assert st["p10_reverse_discordance"] == 0.0

    # 2. M2 MUST selectively fire under Mismatched tag and remain calm under Matched tag in BOTH directions
    make_m2 = lambda: ContextConditionedNSADEngine(
        b_m2, expected_sampling_interval=10.0, enable_retrospective_v51_triage=False
    )
    sup = set(b_m2.supported_contexts.keys())

    for X_w, t_w, X_ev, c_mat, c_mis in (
        (X_warm_for_high, tags_warm_for_high, X_eval_high, "cmd_high", "cmd_low"),
        (X_warm_for_low, tags_warm_for_low, X_eval_low, "cmd_low", "cmd_high"),
    ):
        for use_warm in (True, False):
            out_m2 = _run_paired_window_on_arm(
                arm_name="M2",
                make_engine=make_m2,
                is_context_arm=True,
                supported_tags=sup,
                X_warm=X_w,
                tags_warm=t_w,
                fids_warm=fids_warm,
                ts_warm=ts_warm,
                X_eval=X_ev,
                fids_eval=fids_eval,
                ts_eval=ts_eval,
                tag_match=c_mat,
                tag_swap=c_mis,
                use_warmup=use_warm,
            )
            ym = np.asarray(out_m2["channels"]["combined"][0], dtype=bool)
            ys = np.asarray(out_m2["channels"]["combined"][1], dtype=bool)
            st = _summarize_paired_binary(ym, ys)
            assert st["p01_selective_concordance"] >= 0.75, (
                f"Low selectivity ({c_mat}->{c_mis}, warm={use_warm}): {st}"
            )
            assert st["p10_reverse_discordance"] == 0.0
            assert st["cond_fire_given_matched_silent"] == 1.0
            if not use_warm:
                assert out_m2["ledger_delta_mismatch"] > out_m2["ledger_delta_match"]


def test_exact_two_sided_binomial_p_properties():
    assert exact_two_sided_binomial_p(0, 0) == 1.0
    assert abs(exact_two_sided_binomial_p(10, 10) - 1.0) < 1e-12
    assert abs(exact_two_sided_binomial_p(10, 0) - (2.0 * (0.5**10))) < 1e-12
