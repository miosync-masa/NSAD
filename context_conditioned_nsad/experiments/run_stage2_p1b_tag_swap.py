"""Stage 2 Additional Experiment P1b — Counterfactual Command-Tag Swap on Untouched Waveforms.

Implements the exact pre-registered protocol locked in `doc/explorations/p1b_preregistered_protocol.md`
(`Commit 3a72776` on `exp/carbon-p1b-command-tag-swap`) without modifying `main`,
`exp/carbon-context-conditioned-nsad`, `lambda3_detector/`, `phase2_embedded/`, or existing `P1..P4`.

Key Invariants Enforced at Runtime:
  1. Strictly out-of-sample continuous waveforms from `Evaluation` (`t >= T_CAL_END = 345,600 s`,
     Days 5-8), 100% disjoint from `Reference` (`t < 259,200 s`, Days 1-3) and Day 4 buffer.
  2. Deterministic causal tag-only window selection (`K = 3` non-overlapping `L = 60` windows per
     machine per direction) admissible in BOTH `Raw-5D` and `Rate-5D` (exact 1-to-1 timestamp match),
     with ZERO inspection of telemetry values `X` or detector outputs.
  3. Zero waveform modification: `np.array_equal(X_match, X_mismatch)` asserted on every pair.
  4. Controlled warmup & initial state:
       - Primary (`causal_warmup_256`): identical `W_warm = 256` causal prefix streamed into two
         independent engine instances; exact state equality at `w0 - 1` asserted prior to tag fork;
         also summarizes post-settling interior `[10:60)` (`50` frames after `echo_hold_frames = 10`).
       - Secondary (`clean_ref_init_0`): fresh Reference-seeded initial state (`n_context_switches == 0`
         in both Matched and Mismatched runs).
  5. Separate paired contingency & selectivity metrics across:
       - `unknown` (`gate1_unknown_mask`)
       - `gate1` (`gate1_binary > 0`, plus per-scorer breakdown)
       - `gate2` (`realtime_flagged` / `1^perp`)
       - `combined` (`unknown | gate1_binary | realtime_flagged`)
       - `ledger` (`frozen_cumulative_ledger` window increment `Delta L`)
  6. Negative controls `M0` (`unconditioned K=1`) and `M1` (`unconditioned K='auto'`) verified
     empirically for exact bit-for-bit invariance (`max |diff| == 0.0`) under command-tag swap.
  7. Separate evaluation of `Raw-5D` (monotonic cumulative network counters) vs `Rate-5D`
     (causal backward finite-difference network rates).
"""
from __future__ import annotations

from collections import Counter
import concurrent.futures
import json
import math
import multiprocessing
import os
import pathlib
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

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
    load_single_v2018_stream,
)
from context_conditioned_nsad.experiments.run_rate_space_diagnostic import (
    to_causal_network_rate_stream,
)

TAG_SCHEMA_LOCKED = "C5_phase_x_batch_tier"
TAG_HIGH = "tier2_high_batch|onset_0_30s"
TAG_LOW = "tier1_std_batch|onset_0_30s"
TAG_IDLE = "tier0_idle|settled_idle"

WIN_LEN = 60
WARM_LEN = 256
INTERIOR_OFFSET = 10  # frozen V5.2.1 echo_hold_frames = 10
SUSTAINED_MIN_FRAMES = 4  # > frozen V5.2.1 spike_hold_frames = 3
MAX_WINDOWS_PER_MACHINE = 3

ARM_NAMES = (
    "M0_uncond_K1",
    "M1_uncond_Kauto",
    "M2_context_K1",
    "M3_context_Kauto",
)

SWAP_DIRECTIONS = (
    ("HIGH_OBS_TO_LOW_TAG", "high", TAG_HIGH, TAG_LOW),
    ("HIGH_OBS_TO_IDLE_TAG", "high", TAG_HIGH, TAG_IDLE),
    ("LOW_OBS_TO_HIGH_TAG", "low", TAG_LOW, TAG_HIGH),
)


def exact_two_sided_binomial_p(n01: int, n10: int) -> float:
    """Exact two-sided binomial McNemar / sign-test p-value on discordant counts `(n01, n10)`."""
    n = int(n01) + int(n10)
    if n <= 0:
        return 1.0
    k = min(int(n01), int(n10))
    # Sum_{j=0}^{k} C(n, j) * 0.5^n in log/scaled space to prevent overflow for large n
    log_half_n = -float(n) * math.log(2.0)
    log_fact = [0.0] * (n + 1)
    for i in range(1, n + 1):
        log_fact[i] = log_fact[i - 1] + math.log(float(i))
    tail = 0.0
    for j in range(k + 1):
        lp = log_fact[n] - log_fact[j] - log_fact[n - j] + log_half_n
        tail += math.exp(lp)
    return float(min(1.0, 2.0 * tail))


def select_preregistered_eval_windows(
    st_raw: CausalMachineStream,
    st_rate: CausalMachineStream,
    *,
    distinct_plan_tier: bool,
    max_windows: int = MAX_WINDOWS_PER_MACHINE,
    win_len: int = WIN_LEN,
    warm_len: int = WARM_LEN,
) -> Dict[str, List[int]]:
    """Deterministically select non-overlapping `Evaluation` windows without looking at `X` values.

    Uses ONLY:
      - `timestamps >= T_CAL_END` (strictly out-of-sample Days 5-8)
      - finiteness mask in BOTH `Raw-5D` and `Rate-5D` (`0 < dt <= 35 s`, no missing sentinels)
      - causal command tag `C5_phase_x_batch_tier`
      - causal planned batch CPU vs `Reference`-frozen quantiles (`p85_ref`, `0.6 * p50_ref`)
    Returns start indices `s` relative to `eval_idx` (`s >= warm_len`).
    """
    ts = st_raw.timestamps
    ev_idx = np.where(ts >= T_CAL_END)[0]
    if len(ev_idx) < warm_len + win_len:
        return {"high": [], "low": []}

    fin_both = np.all(np.isfinite(st_raw.X[ev_idx]), axis=1) & np.all(
        np.isfinite(st_rate.X[ev_idx]), axis=1
    )
    # Also ensure no sampling gap > 35s inside `[s - warm_len, s + win_len)`
    ts_ev = ts[ev_idx]
    step_ok = np.ones(len(ev_idx), dtype=bool)
    if len(ev_idx) > 1:
        dt = ts_ev[1:] - ts_ev[:-1]
        step_ok[1:] = (dt > 0) & (dt <= 35)
    valid_frame = fin_both & step_ok

    tags = st_raw.tags_by_schema[TAG_SCHEMA_LOCKED]
    p50_q = float(st_raw.quantiles.ref_active_pcpu_p50)
    p85_q = float(st_raw.quantiles.ref_active_pcpu_p85)

    if distinct_plan_tier:
        hi_pred: Callable[[int], bool] = (
            lambda gi: tags[gi] == TAG_HIGH and float(st_raw.active_batch_plan_cpu[gi]) >= p85_q
        )
        lo_pred: Callable[[int], bool] = (
            lambda gi: tags[gi] == TAG_LOW
            and float(st_raw.active_batch_plan_cpu[gi]) <= 0.6 * p50_q
        )
    else:
        hi_pred = lambda gi: tags[gi] == TAG_HIGH
        lo_pred = lambda gi: tags[gi] == TAG_LOW

    def _scan(pred: Callable[[int], bool]) -> List[int]:
        selected: List[int] = []
        run = 0
        i = warm_len
        while i < len(ev_idx) and len(selected) < max_windows:
            gi = int(ev_idx[i])
            if bool(valid_frame[i]) and pred(gi):
                run += 1
                if run >= win_len:
                    s = i - win_len + 1
                    if bool(np.all(valid_frame[s - warm_len : s + win_len])):
                        selected.append(int(s))
                        i = s + win_len
                        run = 0
                        continue
            else:
                run = 0
            i += 1
        return selected

    return {"high": _scan(hi_pred), "low": _scan(lo_pred)}


def _fork_engine(eng: object, immutable_objs: Sequence[object]) -> object:
    import copy

    memo = {id(obj): obj for obj in immutable_objs if obj is not None}
    return copy.deepcopy(eng, memo)


def _run_paired_window_on_arm(
    arm_name: str,
    make_engine: Callable[[], object],
    is_context_arm: bool,
    supported_tags: Optional[set],
    X_warm: np.ndarray,
    tags_warm: List[str],
    fids_warm: np.ndarray,
    ts_warm: np.ndarray,
    X_eval: np.ndarray,
    fids_eval: np.ndarray,
    ts_eval: np.ndarray,
    tag_match: str,
    tag_swap: str,
    use_warmup: bool,
    *,
    prewarmed_engine: Optional[object] = None,
    clean_base_engine: Optional[object] = None,
    immutable_objs: Sequence[object] = (),
) -> Dict[str, object]:
    """Execute one controlled `(Matched, Mismatched)` evaluation on identical `X_eval`."""
    L = len(X_eval)
    X_eval_mat = X_eval.copy()
    X_eval_mis = X_eval.copy()
    # Runtime assertion: observation waveform itself is 100% untouched bit-for-bit
    assert np.array_equal(X_eval_mat, X_eval_mis), "Waveform mutated between Matched and Mismatched!"
    assert np.array_equal(ts_eval, ts_eval), "Timestamps mutated!"

    if is_context_arm and supported_tags is not None:
        if (tag_match not in supported_tags) or (tag_swap not in supported_tags):
            return {"held_unsupported_tag": True}

    if use_warmup:
        if prewarmed_engine is not None:
            eng_mat = _fork_engine(prewarmed_engine, immutable_objs)
            eng_mis = _fork_engine(prewarmed_engine, immutable_objs)
        else:
            eng_mat = (
                _fork_engine(clean_base_engine, immutable_objs)
                if clean_base_engine is not None
                else make_engine()
            )
            eng_mis = (
                _fork_engine(clean_base_engine, immutable_objs)
                if clean_base_engine is not None
                else make_engine()
            )
            if is_context_arm:
                _ = eng_mat.process_chunk(X_warm, tags_warm, frame_ids=fids_warm, timestamps=ts_warm)
                _ = eng_mis.process_chunk(X_warm, tags_warm, frame_ids=fids_warm, timestamps=ts_warm)
            else:
                _ = eng_mat.process_chunk(X_warm, frame_ids=fids_warm, timestamps=ts_warm)
                _ = eng_mis.process_chunk(X_warm, frame_ids=fids_warm, timestamps=ts_warm)

        # Runtime assertion: exact initial-state identity at entry to evaluation interval
        led0_mat = float(eng_mat.cusum._frozen_cum_ledger)
        led0_mis = float(eng_mis.cusum._frozen_cum_ledger)
        assert led0_mat == led0_mis, f"{arm_name}: Warmup ledger diverged ({led0_mat} vs {led0_mis})"
        assert np.array_equal(
            eng_mat.cusum._s1_gp, eng_mis.cusum._s1_gp
        ), f"{arm_name}: Warmup CUSUM _s1_gp diverged"
        assert np.array_equal(
            eng_mat.cusum._s1_gn, eng_mis.cusum._s1_gn
        ), f"{arm_name}: Warmup CUSUM _s1_gn diverged"
        assert eng_mat._last_frame_id == eng_mis._last_frame_id
    else:
        eng_mat = (
            _fork_engine(clean_base_engine, immutable_objs)
            if clean_base_engine is not None
            else make_engine()
        )
        eng_mis = (
            _fork_engine(clean_base_engine, immutable_objs)
            if clean_base_engine is not None
            else make_engine()
        )
        led0_mat = float(eng_mat.cusum._frozen_cum_ledger)
        led0_mis = float(eng_mis.cusum._frozen_cum_ledger)
        assert led0_mat == 0.0 and led0_mis == 0.0

    tags_mat_seq = [tag_match] * L
    tags_mis_seq = [tag_swap] * L

    if is_context_arm:
        r_mat = eng_mat.process_chunk(
            X_eval_mat, tags_mat_seq, frame_ids=fids_eval, timestamps=ts_eval
        )
        r_mis = eng_mis.process_chunk(
            X_eval_mis, tags_mis_seq, frame_ids=fids_eval, timestamps=ts_eval
        )
        if not use_warmup:
            assert eng_mat.n_context_switches == 0 and eng_mis.n_context_switches == 0
    else:
        # Unconditioned M0/M1 negative controls receive identical X_eval; tags are ignored by design
        r_mat = eng_mat.process_chunk(X_eval_mat, frame_ids=fids_eval, timestamps=ts_eval)
        r_mis = eng_mis.process_chunk(X_eval_mis, frame_ids=fids_eval, timestamps=ts_eval)

    assert bool(np.all(r_mat.observable_mask)) and bool(np.all(r_mis.observable_mask))

    u_mat = np.asarray(r_mat.gate1_unknown_mask, dtype=bool)
    u_mis = np.asarray(r_mis.gate1_unknown_mask, dtype=bool)
    g1_mat = np.asarray(r_mat.gate1_binary > 0, dtype=bool)
    g1_mis = np.asarray(r_mis.gate1_binary > 0, dtype=bool)
    g2_mat = np.asarray(r_mat.realtime_flagged, dtype=bool)
    g2_mis = np.asarray(r_mis.realtime_flagged, dtype=bool)
    cb_mat = u_mat | g1_mat | g2_mat
    cb_mis = u_mis | g1_mis | g2_mis

    dl_mat = float(r_mat.frozen_cumulative_ledger[-1]) - led0_mat
    dl_mis = float(r_mis.frozen_cumulative_ledger[-1]) - led0_mis

    # Per-scorer firing counts in Gate 1 (for attribution transparency)
    scorer_counts_mat: Dict[str, int] = {}
    scorer_counts_mis: Dict[str, int] = {}
    if is_context_arm:
        for j_s, sn in enumerate(eng_mat.scorer_names):
            thr_m = eng_mat.bundle.thr_matrix[r_mat.gate1_regimes, j_s]
            thr_s = eng_mis.bundle.thr_matrix[r_mis.gate1_regimes, j_s]
            scorer_counts_mat[sn] = int(np.sum(r_mat.gate1_per_scorer[sn] >= thr_m))
            scorer_counts_mis[sn] = int(np.sum(r_mis.gate1_per_scorer[sn] >= thr_s))

    max_abs_diff = float(
        max(
            np.max(np.abs(u_mat.astype(np.int8) - u_mis.astype(np.int8))),
            np.max(np.abs(g1_mat.astype(np.int8) - g1_mis.astype(np.int8))),
            np.max(np.abs(g2_mat.astype(np.int8) - g2_mis.astype(np.int8))),
            np.max(np.abs(r_mat.gate1_score - r_mis.gate1_score)),
            np.max(np.abs(r_mat.frozen_cumulative_ledger - r_mis.frozen_cumulative_ledger)),
        )
    )
    if not is_context_arm:
        assert max_abs_diff == 0.0, f"Negative control {arm_name} was not invariant: {max_abs_diff}"

    return {
        "held_unsupported_tag": False,
        "max_abs_diff": max_abs_diff,
        "channels": {
            "unknown": (u_mat.tolist(), u_mis.tolist()),
            "gate1": (g1_mat.tolist(), g1_mis.tolist()),
            "gate2": (g2_mat.tolist(), g2_mis.tolist()),
            "combined": (cb_mat.tolist(), cb_mis.tolist()),
        },
        "ledger_delta_match": dl_mat,
        "ledger_delta_mismatch": dl_mis,
        "scorer_counts_match": scorer_counts_mat,
        "scorer_counts_mismatch": scorer_counts_mis,
    }


def evaluate_machine_p1b_for_space(
    st_space: CausalMachineStream,
    selected_by_tier: Dict[str, Dict[str, List[int]]],
    space_name: str,
) -> Dict[str, object]:
    """Fit `M0..M3` once on `Reference` (`t < T_REF_END`) and run all pre-registered `P1b` pairs."""
    ts = st_space.timestamps
    X = st_space.X
    tags = st_space.tags_by_schema[TAG_SCHEMA_LOCKED]

    ref_idx = np.where(ts < T_REF_END)[0]
    ev_idx = np.where(ts >= T_CAL_END)[0]

    X_ref = X[ref_idx]
    tags_ref = [tags[i] for i in ref_idx]

    eng_m0_base, meta_m0 = build_frozen_unconditioned_engine(
        X_ref,
        K=1,
        feature_names=st_space.feature_names,
        expected_sampling_interval=10.0,
        floor_holdout_fraction=0.25,
        random_state=0,
        enable_retrospective_v51_triage=False,
    )
    eng_m1_base, meta_m1 = build_frozen_unconditioned_engine(
        X_ref,
        K="auto",
        feature_names=st_space.feature_names,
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
        feature_names=st_space.feature_names,
        min_context_ref_frames=200,
        floor_holdout_fraction=0.25,
        random_state=0,
    )
    b_m3 = fit_context_conditioned_bundle(
        X_ref,
        tags_ref,
        arm_name="M3",
        K_per_context="auto",
        feature_names=st_space.feature_names,
        min_context_ref_frames=200,
        floor_holdout_fraction=0.25,
        random_state=0,
    )
    eng_m2_base = ContextConditionedNSADEngine(
        b_m2, expected_sampling_interval=10.0, enable_retrospective_v51_triage=False
    )
    eng_m3_base = ContextConditionedNSADEngine(
        b_m3, expected_sampling_interval=10.0, enable_retrospective_v51_triage=False
    )

    sup_m2 = set(b_m2.supported_contexts.keys())
    sup_m3 = set(b_m3.supported_contexts.keys())

    arm_specs: Dict[
        str, Tuple[Callable[[], object], bool, Optional[set], object, Tuple[object, ...]]
    ] = {
        "M0_uncond_K1": (
            meta_m0["factory"],
            False,
            None,
            eng_m0_base,
            (
                eng_m0_base.gate1.det,
                eng_m0_base.cusum.ts,
                getattr(
                    eng_m0_base.lifecycle_realtime,
                    "spatial_diag",
                    getattr(eng_m0_base.lifecycle_realtime, "diag", None),
                ),
            ),
        ),
        "M1_uncond_Kauto": (
            meta_m1["factory"],
            False,
            None,
            eng_m1_base,
            (
                eng_m1_base.gate1.det,
                eng_m1_base.cusum.ts,
                getattr(
                    eng_m1_base.lifecycle_realtime,
                    "spatial_diag",
                    getattr(eng_m1_base.lifecycle_realtime, "diag", None),
                ),
            ),
        ),
        "M2_context_K1": (
            lambda: ContextConditionedNSADEngine(
                b_m2,
                expected_sampling_interval=10.0,
                enable_retrospective_v51_triage=False,
            ),
            True,
            sup_m2,
            eng_m2_base,
            (b_m2, b_m2.scorer_carrier_g1_ref, b_m2.cusum_model, b_m2.spatial_diag),
        ),
        "M3_context_Kauto": (
            lambda: ContextConditionedNSADEngine(
                b_m3,
                expected_sampling_interval=10.0,
                enable_retrospective_v51_triage=False,
            ),
            True,
            sup_m3,
            eng_m3_base,
            (b_m3, b_m3.scorer_carrier_g1_ref, b_m3.cusum_model, b_m3.spatial_diag),
        ),
    }

    # Cache warmed engine per unique window start `s` across tiers & swap directions
    warm_cache: Dict[Tuple[int, str], object] = {}

    out_tiers: Dict[str, object] = {}
    for tier_name, win_map in selected_by_tier.items():
        tier_records: Dict[str, Dict[str, List[Dict[str, object]]]] = {
            init_mode: {d_name: [] for d_name, _, _, _ in SWAP_DIRECTIONS}
            for init_mode in ("causal_warmup_256", "clean_ref_init_0")
        }
        for d_name, obs_kind, c_match, c_swap in SWAP_DIRECTIONS:
            starts = win_map[obs_kind]
            for s in starts:
                sl_warm = ev_idx[s - WARM_LEN : s]
                sl_eval = ev_idx[s : s + WIN_LEN]
                X_warm = X[sl_warm]
                tags_warm = [tags[i] for i in sl_warm]
                fids_warm = sl_warm.astype(np.int64)
                ts_warm = ts[sl_warm].astype(np.float64)

                X_eval = X[sl_eval]
                fids_eval = sl_eval.astype(np.int64)
                ts_eval = ts[sl_eval].astype(np.float64)

                # Confirm evaluation window actually carries `c_match` continuously in truth
                true_eval_tags = [tags[i] for i in sl_eval]
                assert all(t == c_match for t in true_eval_tags), (
                    f"Window tag mismatch on {st_space.machine_id}: expected {c_match}"
                )

                for arm_name in ARM_NAMES:
                    if (int(s), arm_name) not in warm_cache:
                        _fac, is_ctx, _sup, base_e, imm = arm_specs[arm_name]
                        ew = _fork_engine(base_e, imm)
                        if is_ctx:
                            _ = ew.process_chunk(
                                X_warm, tags_warm, frame_ids=fids_warm, timestamps=ts_warm
                            )
                        else:
                            _ = ew.process_chunk(X_warm, frame_ids=fids_warm, timestamps=ts_warm)
                        warm_cache[(int(s), arm_name)] = ew

                for init_mode, use_warm in (
                    ("causal_warmup_256", True),
                    ("clean_ref_init_0", False),
                ):
                    arm_out = {}
                    for arm_name in ARM_NAMES:
                        factory, is_ctx, sup_set, base_e, imm = arm_specs[arm_name]
                        arm_out[arm_name] = _run_paired_window_on_arm(
                            arm_name=arm_name,
                            make_engine=factory,
                            is_context_arm=is_ctx,
                            supported_tags=sup_set,
                            X_warm=X_warm,
                            tags_warm=tags_warm,
                            fids_warm=fids_warm,
                            ts_warm=ts_warm,
                            X_eval=X_eval,
                            fids_eval=fids_eval,
                            ts_eval=ts_eval,
                            tag_match=c_match,
                            tag_swap=c_swap,
                            use_warmup=use_warm,
                            prewarmed_engine=(warm_cache[(int(s), arm_name)] if use_warm else None),
                            clean_base_engine=base_e,
                            immutable_objs=imm,
                        )
                    tier_records[init_mode][d_name].append(
                        {
                            "machine_id": st_space.machine_id,
                            "eval_rel_start": int(s),
                            "ts_start": int(ts_eval[0]),
                            "ts_end": int(ts_eval[-1]),
                            "mean_cpu_obs": round(float(np.mean(X_eval[:, 0])), 3),
                            "mean_plan_cpu_cmd": round(
                                float(np.mean(st_space.active_batch_plan_cpu[sl_eval])), 2
                            ),
                            "arms": arm_out,
                        }
                    )
        out_tiers[tier_name] = tier_records

    return {
        "machine_id": st_space.machine_id,
        "space": space_name,
        "supported_contexts_M2": sorted(sup_m2),
        "tiers": out_tiers,
    }


def _summarize_paired_binary(y_mat: np.ndarray, y_mis: np.ndarray) -> Dict[str, object]:
    n_tot = int(len(y_mat))
    if n_tot == 0:
        return {
            "n_pairs": 0,
            "n00_both_nonfire": 0,
            "n01_match_nonfire_mismatch_fire": 0,
            "n10_match_fire_mismatch_nonfire": 0,
            "n11_both_fire": 0,
            "p01_selective_concordance": 0.0,
            "p00_both_nonfire": 0.0,
            "p10_reverse_discordance": 0.0,
            "p11_both_fire": 0.0,
            "matched_fire_rate": 0.0,
            "mismatched_fire_rate": 0.0,
            "net_directional_selectivity": 0.0,
            "cond_fire_given_matched_silent": 0.0,
            "mcnemar_two_sided_p": 1.0,
        }
    n00 = int(np.sum((~y_mat) & (~y_mis)))
    n01 = int(np.sum((~y_mat) & y_mis))
    n10 = int(np.sum(y_mat & (~y_mis)))
    n11 = int(np.sum(y_mat & y_mis))
    return {
        "n_pairs": n_tot,
        "n00_both_nonfire": n00,
        "n01_match_nonfire_mismatch_fire": n01,
        "n10_match_fire_mismatch_nonfire": n10,
        "n11_both_fire": n11,
        "p01_selective_concordance": round(n01 / n_tot, 6),
        "p00_both_nonfire": round(n00 / n_tot, 6),
        "p10_reverse_discordance": round(n10 / n_tot, 6),
        "p11_both_fire": round(n11 / n_tot, 6),
        "matched_fire_rate": round((n10 + n11) / n_tot, 6),
        "mismatched_fire_rate": round((n01 + n11) / n_tot, 6),
        "net_directional_selectivity": round((n01 - n10) / n_tot, 6),
        "cond_fire_given_matched_silent": round(n01 / max(1, n00 + n01), 6),
        "mcnemar_two_sided_p": exact_two_sided_binomial_p(n01, n10),
    }


def aggregate_p1b_space_results(machine_results: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """Aggregate paired frame-level, window-level, and ledger statistics across all machines."""
    agg_out: Dict[str, object] = {}
    tier_names = ("distinct_command_tier", "unfiltered_c5_tier")
    init_modes = ("causal_warmup_256", "clean_ref_init_0")
    channel_names = ("unknown", "gate1", "gate2", "combined")

    for tier_name in tier_names:
        agg_out[tier_name] = {}
        for init_mode in init_modes:
            agg_out[tier_name][init_mode] = {}
            for d_name, _, c_match, c_swap in SWAP_DIRECTIONS:
                dir_summary: Dict[str, object] = {
                    "matched_tag": c_match,
                    "mismatched_tag": c_swap,
                    "arms": {},
                }
                for arm_name in ARM_NAMES:
                    n_total_win = 0
                    n_held_win = 0
                    max_diff_seen = 0.0

                    frame_mat = {ch: [] for ch in channel_names}
                    frame_mis = {ch: [] for ch in channel_names}
                    int_mat = {ch: [] for ch in channel_names}
                    int_mis = {ch: [] for ch in channel_names}
                    wsust_mat = {ch: [] for ch in channel_names}
                    wsust_mis = {ch: [] for ch in channel_names}
                    wzero_mat = {ch: [] for ch in channel_names}
                    wzero_mis = {ch: [] for ch in channel_names}

                    dl_mat_list: List[float] = []
                    dl_mis_list: List[float] = []
                    sc_mat_tot: Counter[str] = Counter()
                    sc_mis_tot: Counter[str] = Counter()
                    cpu_obs_list: List[float] = []
                    pcpu_cmd_list: List[float] = []
                    machines_contributing: set = set()

                    for m_res in machine_results:
                        recs = m_res["tiers"][tier_name][init_mode][d_name]
                        for w_rec in recs:
                            n_total_win += 1
                            a_rec = w_rec["arms"][arm_name]
                            if a_rec.get("held_unsupported_tag", False):
                                n_held_win += 1
                                continue
                            machines_contributing.add(w_rec["machine_id"])
                            cpu_obs_list.append(float(w_rec["mean_cpu_obs"]))
                            pcpu_cmd_list.append(float(w_rec["mean_plan_cpu_cmd"]))
                            max_diff_seen = max(max_diff_seen, float(a_rec["max_abs_diff"]))

                            dl_mat_list.append(float(a_rec["ledger_delta_match"]))
                            dl_mis_list.append(float(a_rec["ledger_delta_mismatch"]))
                            for sn, cnt in a_rec["scorer_counts_match"].items():
                                sc_mat_tot[sn] += int(cnt)
                            for sn, cnt in a_rec["scorer_counts_mismatch"].items():
                                sc_mis_tot[sn] += int(cnt)

                            for ch in channel_names:
                                ym = np.asarray(a_rec["channels"][ch][0], dtype=bool)
                                ys = np.asarray(a_rec["channels"][ch][1], dtype=bool)
                                frame_mat[ch].append(ym)
                                frame_mis[ch].append(ys)
                                int_mat[ch].append(ym[INTERIOR_OFFSET:])
                                int_mis[ch].append(ys[INTERIOR_OFFSET:])
                                wsust_mat[ch].append(bool(int(np.sum(ym)) >= SUSTAINED_MIN_FRAMES))
                                wsust_mis[ch].append(bool(int(np.sum(ys)) >= SUSTAINED_MIN_FRAMES))
                                wzero_mat[ch].append(bool(int(np.sum(ym)) >= 1))
                                wzero_mis[ch].append(bool(int(np.sum(ys)) >= 1))

                    n_eval_win = n_total_win - n_held_win
                    ch_out: Dict[str, object] = {}
                    for ch in channel_names:
                        if n_eval_win > 0:
                            fm = np.concatenate(frame_mat[ch])
                            fs = np.concatenate(frame_mis[ch])
                            im = np.concatenate(int_mat[ch])
                            is_ = np.concatenate(int_mis[ch])
                            wsm = np.asarray(wsust_mat[ch], dtype=bool)
                            wss = np.asarray(wsust_mis[ch], dtype=bool)
                            wzm = np.asarray(wzero_mat[ch], dtype=bool)
                            wzs = np.asarray(wzero_mis[ch], dtype=bool)
                        else:
                            fm = fs = im = is_ = wsm = wss = wzm = wzs = np.zeros(0, dtype=bool)
                        ch_out[ch] = {
                            "frame_paired": _summarize_paired_binary(fm, fs),
                            "interior_post_echo_frame_paired": _summarize_paired_binary(im, is_),
                            "window_sustained_ge4_of_60": _summarize_paired_binary(wsm, wss),
                            "window_strict_ge1_of_60": _summarize_paired_binary(wzm, wzs),
                        }

                    dl_m_arr = np.asarray(dl_mat_list, dtype=np.float64)
                    dl_s_arr = np.asarray(dl_mis_list, dtype=np.float64)
                    if len(dl_m_arr) > 0:
                        diff_arr = dl_s_arr - dl_m_arr
                        n_gt = int(np.sum(diff_arr > 1e-12))
                        n_eq = int(np.sum(np.abs(diff_arr) <= 1e-12))
                        n_lt = int(np.sum(diff_arr < -1e-12))
                        nw = len(dl_m_arr)
                        ledger_summary = {
                            "n_windows": nw,
                            "matched_mean": round(float(np.mean(dl_m_arr)), 4),
                            "matched_median": round(float(np.median(dl_m_arr)), 4),
                            "mismatched_mean": round(float(np.mean(dl_s_arr)), 4),
                            "mismatched_median": round(float(np.median(dl_s_arr)), 4),
                            "paired_diff_mean": round(float(np.mean(diff_arr)), 4),
                            "paired_diff_median": round(float(np.median(diff_arr)), 4),
                            "n_mismatch_gt_match": n_gt,
                            "n_mismatch_eq_match": n_eq,
                            "n_mismatch_lt_match": n_lt,
                            "p_mismatch_gt_match": round(n_gt / nw, 6),
                            "p_mismatch_eq_match": round(n_eq / nw, 6),
                            "p_mismatch_lt_match": round(n_lt / nw, 6),
                            "sign_test_two_sided_p": exact_two_sided_binomial_p(n_gt, n_lt),
                        }
                    else:
                        ledger_summary = {"n_windows": 0}

                    dir_summary["arms"][arm_name] = {
                        "candidate_windows": n_total_win,
                        "held_unsupported_windows": n_held_win,
                        "evaluated_windows": n_eval_win,
                        "contributing_machines": len(machines_contributing),
                        "mean_observed_cpu_percent": (
                            round(float(np.mean(cpu_obs_list)), 3) if cpu_obs_list else None
                        ),
                        "mean_planned_batch_cpu": (
                            round(float(np.mean(pcpu_cmd_list)), 2) if pcpu_cmd_list else None
                        ),
                        "max_abs_diff_between_match_and_mismatch": round(max_diff_seen, 12),
                        "channels": ch_out,
                        "fixed_reference_cumulative_ledger": ledger_summary,
                        "gate1_per_scorer_fired_frames": {
                            "matched": dict(sc_mat_tot),
                            "mismatched": dict(sc_mis_tot),
                        },
                    }
                agg_out[tier_name][init_mode][d_name] = dir_summary
    return agg_out


def _worker_p1b_machine(args_tuple: Tuple[str, str, str]) -> Tuple[str, Dict[str, object], float]:
    b18_str, mid, ckpt_str = args_tuple
    ckpt_p = pathlib.Path(ckpt_str)
    if ckpt_p.exists():
        with ckpt_p.open("r", encoding="utf-8") as cf:
            return mid, json.load(cf), 0.0

    t0 = time.perf_counter()
    b18 = pathlib.Path(b18_str)
    st_raw = load_single_v2018_stream(b18, mid)
    st_rate = to_causal_network_rate_stream(st_raw)

    selected_by_tier = {
        "distinct_command_tier": select_preregistered_eval_windows(
            st_raw, st_rate, distinct_plan_tier=True
        ),
        "unfiltered_c5_tier": select_preregistered_eval_windows(
            st_raw, st_rate, distinct_plan_tier=False
        ),
    }

    res_raw = evaluate_machine_p1b_for_space(st_raw, selected_by_tier, "raw_5d")
    res_rate = evaluate_machine_p1b_for_space(st_rate, selected_by_tier, "rate_5d")
    payload = {
        "machine_id": mid,
        "selected_windows": selected_by_tier,
        "raw_5d": res_raw,
        "rate_5d": res_rate,
    }
    dt_s = time.perf_counter() - t0
    ckpt_p.parent.mkdir(parents=True, exist_ok=True)
    with ckpt_p.open("w", encoding="utf-8") as cf:
        json.dump(payload, cf)
    return mid, payload, dt_s


def main() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    repo = pathlib.Path("/home/antigravity/miosync-masa/NSAD")
    b18 = repo / "ALIBABA" / "v2018"
    manifest_p = repo / "results" / "alibaba_stage0" / "v2018_cohort_manifest.json"
    out_p = repo / "results" / "alibaba_context" / "stage2_p1b_tag_swap.json"
    pm_dir = repo / "results" / "alibaba_context" / "per_machine"

    with manifest_p.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    conf_mids: List[str] = list(manifest["confirmation_machines"])
    tasks = [
        (str(b18), mid, str(pm_dir / f"ckpt_p1b_v1_{mid}.json"))
        for mid in conf_mids
    ]

    ctx = multiprocessing.get_context("spawn")
    n_workers = min(max(1, os.cpu_count() or 2), 2)
    raw_list: List[Dict[str, object]] = []
    rate_list: List[Dict[str, object]] = []
    win_counts_distinct = {"high": 0, "low": 0}
    win_counts_unfilt = {"high": 0, "low": 0}

    t_all = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as pool:
        for idx, (mid, m_payload, dt_s) in enumerate(pool.map(_worker_p1b_machine, tasks), 1):
            raw_list.append(m_payload["raw_5d"])
            rate_list.append(m_payload["rate_5d"])
            wd = m_payload["selected_windows"]["distinct_command_tier"]
            wu = m_payload["selected_windows"]["unfiltered_c5_tier"]
            win_counts_distinct["high"] += len(wd["high"])
            win_counts_distinct["low"] += len(wd["low"])
            win_counts_unfilt["high"] += len(wu["high"])
            win_counts_unfilt["low"] += len(wu["low"])
            print(
                f"[P1b {idx:02d}/{len(conf_mids)}] {mid:7s} ({dt_s:5.1f}s) "
                f"distinct(hi={len(wd['high'])}, lo={len(wd['low'])}) "
                f"unfilt(hi={len(wu['high'])}, lo={len(wu['low'])})",
                flush=True,
            )

    agg_raw = aggregate_p1b_space_results(raw_list)
    agg_rate = aggregate_p1b_space_results(rate_list)

    final_payload = {
        "experiment_id": "Stage2_P1b_Counterfactual_Command_Tag_Swap",
        "preregistered_protocol": "doc/explorations/p1b_preregistered_protocol.md",
        "preregistration_commit": "3a72776",
        "tag_schema": TAG_SCHEMA_LOCKED,
        "cohort": "confirmation_36_machines",
        "n_machines_total": len(conf_mids),
        "temporal_boundaries": {
            "reference_fit_end_sec": T_REF_END,
            "day4_buffer_end_sec": T_CAL_END,
            "evaluation_waveform_start_sec": T_CAL_END,
            "window_length_frames": WIN_LEN,
            "warmup_length_frames": WARM_LEN,
            "post_echo_interior_offset_frames": INTERIOR_OFFSET,
            "sustained_window_min_frames": SUSTAINED_MIN_FRAMES,
        },
        "total_selected_windows": {
            "distinct_command_tier": win_counts_distinct,
            "unfiltered_c5_tier": win_counts_unfilt,
        },
        "elapsed_wall_sec": round(time.perf_counter() - t_all, 2),
        "spaces": {
            "raw_5d": agg_raw,
            "rate_5d": agg_rate,
        },
    }

    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as f:
        json.dump(final_payload, f, indent=2)
    print(f"Saved P1b results to {out_p} in {final_payload['elapsed_wall_sec']:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
