"""Acceptance and regression test suite for P1-A Phase 2 ContextConditionedNSADEngine operational lifecycle.

Covers all P1-A requirements:
  1. Continuous execution vs cross-process (`subprocess`) checkpoint save/restore equivalence
     (both `include_fitted_models=True` and `include_fitted_models=False` + external bundle),
     including `PYTHONHASHSEED` independence of all 8 identity fingerprint regions.
  2. Checkpoint save/restore immediately before and immediately after command tag switches.
  3. Checkpoint save/restore during `CONTEXT_UNSEEN_OR_THIN_HOLD` and `REFERENCE_INSUFFICIENT_HOLD`.
  4. Checkpoint save/restore across `notify_comm_loss`, communication gaps, and `NaN` recovery rows.
  5. Inheritance of unmatured retrospective episodes (`< 56` valid frames), open/pending real-time
     episodes, partial scout blocks, and adaptive audit token buckets.
  6. IEEE-754 bit-exact (`tobytes()`) continuity of `frozen_cumulative_ledger` across chained restarts.
  7. Strict rejection of tag-set, tag-to-reference mapping, support threshold, calibration, model,
     feature-count, feature-order, and runtime-config mismatches, plus bidirectional format
     incompatibility with frozen core V5.2.1 `NSADStreamingEngine` checkpoints and state non-mutation
     on failed `load_state_dict`.
  8. Exact equivalence between single-frame `step_frame` and batched `process_chunk`.
  9. Bit-for-bit mathematical non-regression against `origin/main` across `M2`, `M3`, and `|C|=1`.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import os
import pathlib
import pickle
import subprocess
import sys
import tempfile
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pytest

from context_conditioned_nsad import (
    CONTEXT_CHECKPOINT_FORMAT_VERSION,
    CONTEXT_IDENTITY_SCHEMA_VERSION,
    CheckpointIdentityError,
    ContextConditionedFitBundle,
    ContextConditionedNSADEngine,
    OP_CONTEXT_UNSEEN_OR_THIN_HOLD,
    build_frozen_unconditioned_engine,
    fit_context_conditioned_bundle,
)
from lambda3_detector.gate2 import (
    NSADStreamingEngine,
    OP_COMM_LOSS_GAP,
    OP_REJECTED_DUPLICATE,
    OP_REJECTED_OUT_OF_ORDER,
    OP_UNOBSERVABLE_MISSING,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]

CHUNK_ARRAY_FIELDS = (
    "frame_ids",
    "timestamps",
    "observable_mask",
    "hold_mask",
    "normal_confirmed_mask",
    "gate1_score",
    "gate1_binary",
    "gate1_unknown_mask",
    "gate1_regimes",
    "gate1_severity_margin",
    "gate1_state",
    "stage1_ratio",
    "realtime_stage2_ratio",
    "realtime_ratio",
    "realtime_flagged",
    "realtime_stage2_flagged",
    "realtime_audit_flagged",
    "frozen_cumulative_ledger",
    "stabilized_regimes",
    "dominant_sensor",
    "dominant_sign",
    "in_candidate_episode_mask",
    "in_notification_hold_mask",
)


def _make_phase2_dataset(
    seed: int = 20261209,
    d: int = 5,
) -> Tuple[np.ndarray, List[str], Tuple[str, ...]]:
    rng = np.random.default_rng(seed)
    fnames = ("cpu_util", "mem_util", "load_1m", "net_in_rate", "net_out_rate")[:d]
    if d > 5:
        fnames = tuple(list(fnames) + [f"ch_{j}" for j in range(5, d)])

    # Reference period with 3 supported command contexts + 1 thin unsupported tag (< 160 frames)
    x_idle = rng.normal(loc=0.0, scale=0.5, size=(240, d))
    x_low = rng.normal(loc=2.0, scale=0.8, size=(240, d))
    x_low[:, 1] += 0.6 * x_low[:, 0]
    x_high = rng.normal(loc=5.0, scale=1.1, size=(260, d))
    x_high[:, 2] += 0.8 * x_high[:, 0]
    x_thin = rng.normal(loc=-2.0, scale=0.4, size=(40, d))

    X_ref = np.vstack([x_idle, x_low, x_high, x_thin])
    tags_ref = (
        ["IDLE"] * len(x_idle)
        + ["BATCH_LOW"] * len(x_low)
        + ["BATCH_HIGH"] * len(x_high)
        + ["RARE_CALIB"] * len(x_thin)
    )
    return X_ref, tags_ref, fnames


def _make_rich_eval_stream(
    seed: int = 9090,
    d: int = 5,
) -> Tuple[np.ndarray, List[str], np.ndarray, np.ndarray]:
    """Construct a stream exercising switches, anomalies, HOLD, NaN recovery gaps, and maturation."""
    rng = np.random.default_rng(seed)
    seg_idle1 = rng.normal(loc=0.0, scale=0.5, size=(70, d))
    seg_low = rng.normal(loc=2.0, scale=0.8, size=(80, d))
    seg_low[:, 1] += 0.6 * seg_low[:, 0]
    seg_hold = rng.normal(loc=1.0, scale=0.7, size=(12, d))
    seg_high = rng.normal(loc=5.0, scale=1.1, size=(90, d))
    seg_high[:, 2] += 0.8 * seg_high[:, 0]
    seg_idle2 = rng.normal(loc=0.0, scale=0.5, size=(88, d))

    X = np.vstack([seg_idle1, seg_low, seg_hold, seg_high, seg_idle2])
    tags = (
        ["IDLE"] * 70
        + ["BATCH_LOW"] * 80
        + ["UNSEEN_MAINT"] * 12
        + ["BATCH_HIGH"] * 90
        + ["IDLE"] * 88
    )

    # Inject sustained structural/level anomalies so episodes open, hold, mature, and accumulate ledger
    X[40:58, 0] += 4.5
    X[105:128, 3 % d] -= 5.0
    X[195:218, 1 % d] += 6.0
    X[275:290, 2 % d] -= 4.8

    n = len(X)
    fids = np.arange(100, 100 + n, dtype=np.int64)
    ts = fids.astype(np.float64) * 10.0

    # Inject outage + NaN counter-rate recovery row at index 175
    ts[175:] += 90.0
    fids[175:] += 9
    X[175, 3 % d] = np.nan

    return X, tags, fids, ts


def _ep_tuples(recs) -> List[Tuple]:
    return [
        (int(r.episode_id), int(r.start_frame), int(r.end_frame), str(r.primary_mechanism))
        for r in recs
    ]


def _dec_tuples(decs) -> List[Tuple]:
    return [
        (
            int(d.episode_id),
            int(d.start_frame),
            int(d.end_frame),
            str(d.action),
            bool(d.emits_notification),
            None if d.notification_frame is None else int(d.notification_frame),
        )
        for d in decs
    ]


def _retro_upd_tuples(upds) -> List[Tuple]:
    return [
        (
            int(u.start_valid_index),
            int(u.end_valid_index),
            int(u.decision_valid_index),
            np.asarray(u.stage2_ratio_slice, dtype=np.float64).tolist(),
            np.asarray(u.subslack_flagged_slice, dtype=bool).tolist(),
            bool(u.is_extra_audit),
        )
        for u in upds
    ]


def _merge_chunks(outs: Sequence, scorer_names: Sequence[str]) -> Dict[str, object]:
    merged: Dict[str, object] = {
        "operational_status": [st for o in outs for st in o.operational_status],
        "comm_loss_events": [ev for o in outs for ev in o.comm_loss_events],
        "diagnosed_episodes": _ep_tuples([r for o in outs for r in o.diagnosed_episodes]),
        "lifecycle_decisions": _dec_tuples([d for o in outs for d in o.lifecycle_decisions]),
        "emitted_notifications": _dec_tuples([d for o in outs for d in o.emitted_notifications]),
        "retrospective_updates": _retro_upd_tuples(
            [u for o in outs for u in o.retrospective_updates]
        ),
        "retrospective_v51_episodes": _ep_tuples(
            [r for o in outs for r in o.retrospective_v51_episodes]
        ),
        "retrospective_v51_decisions": _dec_tuples(
            [d for o in outs for d in o.retrospective_v51_decisions]
        ),
    }
    for fld in CHUNK_ARRAY_FIELDS:
        merged[fld] = np.concatenate([np.asarray(getattr(o, fld)) for o in outs])
    merged["gate1_per_scorer"] = {
        sn: np.concatenate([np.asarray(o.gate1_per_scorer[sn]) for o in outs])
        for sn in scorer_names
    }
    return merged


def _assert_exact_run_match(
    got: Dict[str, object],
    want: Dict[str, object],
    *,
    got_flush: Dict[str, object],
    want_flush: Dict[str, object],
    got_summary: Dict[str, object],
    want_summary: Dict[str, object],
    float_atol: float = 0.0,
) -> None:
    assert got["operational_status"] == want["operational_status"]
    assert got["comm_loss_events"] == want["comm_loss_events"]
    for fld in CHUNK_ARRAY_FIELDS:
        a = np.asarray(got[fld])
        b = np.asarray(want[fld])
        if np.issubdtype(b.dtype, np.floating):
            np.testing.assert_allclose(a, b, rtol=0.0, atol=float_atol, equal_nan=True)
        else:
            np.testing.assert_array_equal(a, b)
    if float_atol == 0.0:
        # Explicit IEEE-754 raw byte check on frozen_cumulative_ledger
        assert (
            np.asarray(got["frozen_cumulative_ledger"], dtype=np.float64).tobytes()
            == np.asarray(want["frozen_cumulative_ledger"], dtype=np.float64).tobytes()
        )
    for sn, want_arr in want["gate1_per_scorer"].items():
        np.testing.assert_allclose(
            got["gate1_per_scorer"][sn], want_arr, rtol=0.0, atol=float_atol, equal_nan=True
        )
    for key in (
        "diagnosed_episodes",
        "lifecycle_decisions",
        "emitted_notifications",
        "retrospective_updates",
        "retrospective_v51_episodes",
        "retrospective_v51_decisions",
    ):
        assert got[key] == want[key], f"Mismatch on {key}"

    assert _ep_tuples(got_flush["realtime_episodes"]) == _ep_tuples(want_flush["realtime_episodes"])
    assert _dec_tuples(got_flush["realtime_decisions"]) == _dec_tuples(
        want_flush["realtime_decisions"]
    )
    assert _dec_tuples(got_flush["realtime_emitted_notifications"]) == _dec_tuples(
        want_flush["realtime_emitted_notifications"]
    )
    assert _ep_tuples(got_flush["retrospective_v51_episodes"]) == _ep_tuples(
        want_flush["retrospective_v51_episodes"]
    )
    assert _dec_tuples(got_flush["retrospective_v51_decisions"]) == _dec_tuples(
        want_flush["retrospective_v51_decisions"]
    )

    # Compare every operational summary metric (excluding model_footprint_bytes when stripped snapshot is embedded)
    for sk, sv in want_summary.items():
        if sk == "model_footprint_bytes":
            continue
        assert got_summary[sk] == sv, f"operational_summary[{sk!r}] mismatch: {got_summary[sk]} != {sv}"


@pytest.fixture(scope="module")
def fitted_m2_fixture():
    X_ref, tags_ref, fnames = _make_phase2_dataset(seed=20261209, d=5)
    bundle = fit_context_conditioned_bundle(
        X_ref,
        tags_ref,
        arm_name="M2",
        K_per_context=1,
        feature_names=fnames,
        min_context_ref_frames=160,
        random_state=0,
    )
    stream = _make_rich_eval_stream(seed=9090, d=5)
    return bundle, fnames, stream


# ---------------------------------------------------------------------------
# 1. Cross-process save/load equivalence & PYTHONHASHSEED invariance
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("include_models", [True, False])
def test_cross_process_save_load_equivalence_and_hashseed_invariance(
    fitted_m2_fixture, include_models: bool
):
    bundle, fnames, (X, tags, fids, ts) = fitted_m2_fixture
    cut = 137  # unaligned cut inside active stream with maturation queue & non-zero ledger

    # Reference continuous run
    ref_eng = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
    ref_outs = [
        ref_eng.process_chunk(X[i : i + 29], tags[i : i + 29], frame_ids=fids[i : i + 29], timestamps=ts[i : i + 29])
        for i in range(0, len(X), 29)
    ]
    ref_summary = ref_eng.operational_summary()
    ref_flush = ref_eng.flush()
    ref_merged = _merge_chunks(ref_outs, ref_eng.scorer_names)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        data_pkl = tmp / "inputs.pkl"
        ckpt_path = tmp / "phase2_ckpt.pkl"
        part1_pkl = tmp / "part1_out.pkl"
        part2_pkl = tmp / "part2_out.pkl"

        # Save inputs & lambda-free bundle fixture for child OS processes
        from context_conditioned_nsad.engine import _make_picklable_bundle_snapshot

        with data_pkl.open("wb") as fh:
            pickle.dump(
                {
                    "bundle": _make_picklable_bundle_snapshot(bundle),
                    "X": X,
                    "tags": tags,
                    "fids": fids,
                    "ts": ts,
                    "cut": cut,
                    "fnames": fnames,
                    "include_models": include_models,
                },
                fh,
                protocol=pickle.HIGHEST_PROTOCOL,
            )

        writer_code = """
import pathlib, pickle, sys
sys.path.insert(0, sys.argv[1])
from context_conditioned_nsad import ContextConditionedNSADEngine

d = pickle.loads(pathlib.Path(sys.argv[2]).read_bytes())
eng = ContextConditionedNSADEngine(d["bundle"], expected_sampling_interval=10.0)
cut = d["cut"]
outs = []
for i in range(0, cut, 23):
    e = min(cut, i + 23)
    outs.append(eng.process_chunk(d["X"][i:e], d["tags"][i:e], frame_ids=d["fids"][i:e], timestamps=d["ts"][i:e]))
sha = eng.save_checkpoint(sys.argv[3], include_fitted_models=d["include_models"])
pathlib.Path(sys.argv[4]).write_bytes(pickle.dumps({
    "outs": outs,
    "fp": eng.get_identity_fingerprint(),
    "sha": sha,
    "scorer_names": eng.scorer_names,
}, protocol=pickle.HIGHEST_PROTOCOL))
"""

        reader_code = """
import pathlib, pickle, sys
sys.path.insert(0, sys.argv[1])
from context_conditioned_nsad import ContextConditionedNSADEngine

d = pickle.loads(pathlib.Path(sys.argv[2]).read_bytes())
ext_bundle = None if d["include_models"] else d["bundle"]
eng = ContextConditionedNSADEngine.load_checkpoint(
    sys.argv[3],
    bundle=ext_bundle,
    expected_config={"expected_sampling_interval": 10.0, "extra_silent_audit_budget": 0.02},
    expected_feature_names=d["fnames"],
    expected_supported_contexts=("IDLE", "BATCH_LOW", "BATCH_HIGH"),
)
cut = d["cut"]
outs = []
for i in range(cut, len(d["X"]), 19):
    e = min(len(d["X"]), i + 19)
    outs.append(eng.process_chunk(d["X"][i:e], d["tags"][i:e], frame_ids=d["fids"][i:e], timestamps=d["ts"][i:e]))
summary = eng.operational_summary()
fl = eng.flush()
pathlib.Path(sys.argv[4]).write_bytes(pickle.dumps({
    "outs": outs,
    "fp": eng.get_identity_fingerprint(),
    "summary": summary,
    "flush": fl,
}, protocol=pickle.HIGHEST_PROTOCOL))
"""

        env1 = dict(os.environ, PYTHONHASHSEED="101")
        env2 = dict(os.environ, PYTHONHASHSEED="909090")

        subprocess.run(
            [sys.executable, "-c", writer_code, str(REPO_ROOT), str(data_pkl), str(ckpt_path), str(part1_pkl)],
            env=env1,
            check=True,
        )
        subprocess.run(
            [sys.executable, "-c", reader_code, str(REPO_ROOT), str(data_pkl), str(ckpt_path), str(part2_pkl)],
            env=env2,
            check=True,
        )

        p1 = pickle.loads(part1_pkl.read_bytes())
        p2 = pickle.loads(part2_pkl.read_bytes())

        # Identity fingerprint must be 100% deterministic across distinct PYTHONHASHSEED values
        assert p1["fp"] == p2["fp"] == ref_eng.get_identity_fingerprint()
        assert p1["fp"]["schema_version"] == CONTEXT_IDENTITY_SCHEMA_VERSION

        combined = _merge_chunks(p1["outs"] + p2["outs"], p1["scorer_names"])
        _assert_exact_run_match(
            combined,
            ref_merged,
            got_flush=p2["flush"],
            want_flush=ref_flush,
            got_summary=p2["summary"],
            want_summary=ref_summary,
        )


# ---------------------------------------------------------------------------
# 2. Save/restore immediately before and immediately after command switches
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("cut", [69, 70, 71, 161, 162, 163])
def test_checkpoint_immediately_before_and_after_context_switch(fitted_m2_fixture, cut: int):
    """Switches occur at index 70 (IDLE -> BATCH_LOW) and index 162 (UNSEEN_MAINT -> BATCH_HIGH)."""
    bundle, _, (X, tags, fids, ts) = fitted_m2_fixture

    ref_eng = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
    ref_out = ref_eng.process_chunk(X, tags, frame_ids=fids, timestamps=ts)
    ref_sum = ref_eng.operational_summary()
    ref_fl = ref_eng.flush()

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt = pathlib.Path(tmpdir) / f"switch_cut_{cut}.pkl"
        e1 = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
        o1 = e1.process_chunk(X[:cut], tags[:cut], frame_ids=fids[:cut], timestamps=ts[:cut])
        e1.save_checkpoint(ckpt, include_fitted_models=False)

        e2 = ContextConditionedNSADEngine.load_checkpoint(ckpt, bundle=bundle)
        o2 = e2.process_chunk(X[cut:], tags[cut:], frame_ids=fids[cut:], timestamps=ts[cut:])
        s2 = e2.operational_summary()
        fl2 = e2.flush()

        _assert_exact_run_match(
            _merge_chunks([o1, o2], e2.scorer_names),
            _merge_chunks([ref_out], ref_eng.scorer_names),
            got_flush=fl2,
            want_flush=ref_fl,
            got_summary=s2,
            want_summary=ref_sum,
        )


# ---------------------------------------------------------------------------
# 3. Save/restore during HOLD (unseen tag HOLD and reference-insufficient HOLD)
# ---------------------------------------------------------------------------
def test_checkpoint_during_unseen_context_hold_and_reference_insufficient_hold(fitted_m2_fixture):
    """Index 150..161 is UNSEEN_MAINT (HOLD). Cut at 155 and feed pure-HOLD chunk 155..160 first."""
    bundle, _, (X, tags, fids, ts) = fitted_m2_fixture

    ref_eng = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
    ref_out = ref_eng.process_chunk(X, tags, frame_ids=fids, timestamps=ts)
    ref_sum = ref_eng.operational_summary()
    ref_fl = ref_eng.flush()

    assert all(
        ref_out.operational_status[i] == OP_CONTEXT_UNSEEN_OR_THIN_HOLD for i in range(150, 162)
    )
    # Ledger accumulated positive deviation prior to HOLD and must not drop to 0 or NaN during HOLD
    assert float(ref_out.frozen_cumulative_ledger[155]) > 0.0

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt = pathlib.Path(tmpdir) / "mid_hold.pkl"
        e1 = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
        o1 = e1.process_chunk(X[:155], tags[:155], frame_ids=fids[:155], timestamps=ts[:155])
        assert e1.operational_summary()["last_context_tag"] == "UNSEEN_MAINT"
        assert e1.operational_summary()["last_supported_context_tag"] == "BATCH_LOW"
        e1.save_checkpoint(ckpt, include_fitted_models=True)

        e2 = ContextConditionedNSADEngine.load_checkpoint(ckpt)
        # First post-restore chunk consists EXCLUSIVELY of HOLD frames (155..160)
        o2_hold_only = e2.process_chunk(
            X[155:160], tags[155:160], frame_ids=fids[155:160], timestamps=ts[155:160]
        )
        assert all(st == OP_CONTEXT_UNSEEN_OR_THIN_HOLD for st in o2_hold_only.operational_status)
        np.testing.assert_allclose(
            o2_hold_only.frozen_cumulative_ledger,
            ref_out.frozen_cumulative_ledger[155:160],
            rtol=0.0,
            atol=0.0,
        )
        o3 = e2.process_chunk(X[160:], tags[160:], frame_ids=fids[160:], timestamps=ts[160:])
        s2 = e2.operational_summary()
        fl2 = e2.flush()

        _assert_exact_run_match(
            _merge_chunks([o1, o2_hold_only, o3], e2.scorer_names),
            _merge_chunks([ref_out], ref_eng.scorer_names),
            got_flush=fl2,
            want_flush=ref_fl,
            got_summary=s2,
            want_summary=ref_sum,
        )

    # Also verify reference-insufficient bundle HOLD reason and checkpoint round-trip
    thin_bundle = copy.copy(bundle)
    thin_sp = copy.copy(bundle.spatial_diag)
    thin_sp._n_ref = 2  # below min_reference_windows=30
    thin_bundle.spatial_diag = thin_sp
    e_thin = ContextConditionedNSADEngine(thin_bundle, expected_sampling_interval=10.0)
    assert not e_thin.reference_sufficient
    assert "SpatialMomentDiagnosis" in e_thin.operational_summary()["reference_hold_reason"]
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_thin = pathlib.Path(tmpdir) / "thin_hold.pkl"
        o_t1 = e_thin.process_chunk(X[:10], tags[:10], frame_ids=fids[:10], timestamps=ts[:10])
        e_thin.save_checkpoint(ckpt_thin, include_fitted_models=False)
        e_thin2 = ContextConditionedNSADEngine.load_checkpoint(ckpt_thin, bundle=thin_bundle)
        o_t2 = e_thin2.process_chunk(X[10:20], tags[10:20], frame_ids=fids[10:20], timestamps=ts[10:20])
        assert all(o_t1.hold_mask) and all(o_t2.hold_mask)
        assert e_thin2.operational_summary()["operational_status_counts"]["REFERENCE_INSUFFICIENT_HOLD"] == 20


# ---------------------------------------------------------------------------
# 4. Save/restore across communication outage, notify_comm_loss, and NaN recovery row
# ---------------------------------------------------------------------------
def test_checkpoint_across_comm_loss_notify_and_nan_recovery_row(fitted_m2_fixture):
    """Index 175 is a post-outage NaN recovery row (+90s, +9 frame_ids). Test cuts at 175 and 176."""
    bundle, _, (X, tags, fids, ts) = fitted_m2_fixture

    # Continuous baseline with explicit notify_comm_loss at t = ts[174] + 45.0
    hb_ts = float(ts[174]) + 45.0
    ref_eng = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
    ro1 = ref_eng.process_chunk(X[:175], tags[:175], frame_ids=fids[:175], timestamps=ts[:175])
    ev_ref = ref_eng.notify_comm_loss(hb_ts, reason="adapter_watchdog_timeout")
    assert ev_ref["operational_status"] == OP_COMM_LOSS_GAP
    assert ev_ref["is_observable"] is False
    assert ev_ref["normal_confirmed"] is False
    assert ev_ref["outage_duration"] == pytest.approx(45.0)
    assert ev_ref["last_context_tag"] == tags[174]
    ro2 = ref_eng.process_chunk(X[175:], tags[175:], frame_ids=fids[175:], timestamps=ts[175:])
    ref_sum = ref_eng.operational_summary()
    ref_fl = ref_eng.flush()
    ref_merged = _merge_chunks([ro1, ro2], ref_eng.scorer_names)
    # 1 event from notify_comm_loss + 1 event from NaN recovery row at 175 (and no double fire at 176)
    assert ref_sum["n_comm_loss_events"] == 2

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)

        # Cut A: save after notify_comm_loss, right BEFORE NaN recovery row 175
        ckpt_a = tmp / "comm_cut_before_nan.pkl"
        ea1 = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
        ao1 = ea1.process_chunk(X[:175], tags[:175], frame_ids=fids[:175], timestamps=ts[:175])
        ea1.notify_comm_loss(hb_ts, reason="adapter_watchdog_timeout")
        ea1.save_checkpoint(ckpt_a)
        ea2 = ContextConditionedNSADEngine.load_checkpoint(ckpt_a)
        ao2 = ea2.process_chunk(X[175:], tags[175:], frame_ids=fids[175:], timestamps=ts[175:])
        ea2_sum = ea2.operational_summary()
        ea2_fl = ea2.flush()
        _assert_exact_run_match(
            _merge_chunks([ao1, ao2], ea2.scorer_names),
            ref_merged,
            got_flush=ea2_fl,
            want_flush=ref_fl,
            got_summary=ea2_sum,
            want_summary=ref_sum,
        )

        # Cut B: save right AFTER NaN recovery row 175, BEFORE finite row 176
        ckpt_b = tmp / "comm_cut_after_nan.pkl"
        eb1 = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
        bo1 = eb1.process_chunk(X[:175], tags[:175], frame_ids=fids[:175], timestamps=ts[:175])
        eb1.notify_comm_loss(hb_ts, reason="adapter_watchdog_timeout")
        bo_nan = eb1.process_chunk(
            X[175:176], tags[175:176], frame_ids=fids[175:176], timestamps=ts[175:176]
        )
        assert bo_nan.operational_status == [OP_UNOBSERVABLE_MISSING]
        assert len(bo_nan.comm_loss_events) == 1
        eb1.save_checkpoint(ckpt_b)

        eb2 = ContextConditionedNSADEngine.load_checkpoint(ckpt_b)
        bo2 = eb2.process_chunk(X[176:], tags[176:], frame_ids=fids[176:], timestamps=ts[176:])
        # Row 176 (10s after NaN row 175) must NOT emit a duplicate COMM_LOSS_GAP
        assert bo2.comm_loss_events == []
        eb2_sum = eb2.operational_summary()
        eb2_fl = eb2.flush()
        _assert_exact_run_match(
            _merge_chunks([bo1, bo_nan, bo2], eb2.scorer_names),
            ref_merged,
            got_flush=eb2_fl,
            want_flush=ref_fl,
            got_summary=eb2_sum,
            want_summary=ref_sum,
        )


# ---------------------------------------------------------------------------
# 5. Unmatured retrospective episodes, open/pending episodes, and audit state
# ---------------------------------------------------------------------------
def test_unmatured_retrospective_episode_and_active_audit_state_inheritance(fitted_m2_fixture):
    """Save/restore while an anomaly episode is open, scout block is partial, and 56 frames are maturing."""
    bundle, _, (X, tags, fids, ts) = fitted_m2_fixture

    ref_eng = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
    ref_out = ref_eng.process_chunk(X, tags, frame_ids=fids, timestamps=ts)
    ref_sum = ref_eng.operational_summary()
    ref_fl = ref_eng.flush()
    ref_merged = _merge_chunks([ref_out], ref_eng.scorer_names)

    # Cut 115 is inside anomaly [105..128], with partial scout block (115 % 16 != 0) and full 56-item retro queue.
    # Cut 130 is immediately after anomaly close while episode is in pending settlement hold.
    for cut, expect_open in ((115, True), (130, False)):
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = pathlib.Path(tmpdir) / f"mid_ep_{cut}.pkl"
            e1 = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
            o1 = e1.process_chunk(X[:cut], tags[:cut], frame_ids=fids[:cut], timestamps=ts[:cut])

            assert len(e1._retro_maturation_queue) == e1.RETRO_MATURATION_LAG == 56
            assert 0 < e1.cusum._blk_count < 16
            if expect_open:
                assert e1.lifecycle_realtime._open_ep is not None

            e1.save_checkpoint(ckpt)
            e2 = ContextConditionedNSADEngine.load_checkpoint(ckpt)
            assert len(e2._retro_maturation_queue) == 56
            assert e2.cusum._blk_count == e1.cusum._blk_count

            o2 = e2.process_chunk(X[cut:], tags[cut:], frame_ids=fids[cut:], timestamps=ts[cut:])
            s2 = e2.operational_summary()
            fl2 = e2.flush()

            _assert_exact_run_match(
                _merge_chunks([o1, o2], e2.scorer_names),
                ref_merged,
                got_flush=fl2,
                want_flush=ref_fl,
                got_summary=s2,
                want_summary=ref_sum,
            )


# ---------------------------------------------------------------------------
# 6. IEEE-754 bit-exact cumulative ledger across chained sequential restarts
# ---------------------------------------------------------------------------
def test_cumulative_ledger_ieee754_bit_exact_across_multiple_sequential_restarts(
    fitted_m2_fixture,
):
    bundle, _, (X, tags, fids, ts) = fitted_m2_fixture

    ref_eng = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
    ref_out = ref_eng.process_chunk(X, tags, frame_ids=fids, timestamps=ts)

    cuts = [0, 47, 112, 156, 176, 211, len(X)]
    outs = []
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        cur_ckpt = None
        last_eng = None
        for idx in range(len(cuts) - 1):
            a, b = cuts[idx], cuts[idx + 1]
            if cur_ckpt is None:
                eng = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
            else:
                eng = ContextConditionedNSADEngine.load_checkpoint(
                    cur_ckpt, bundle=(bundle if idx % 2 == 1 else None)
                )
            outs.append(
                eng.process_chunk(X[a:b], tags[a:b], frame_ids=fids[a:b], timestamps=ts[a:b])
            )
            cur_ckpt = tmp / f"chain_{idx}.pkl"
            eng.save_checkpoint(cur_ckpt, include_fitted_models=(idx % 2 == 1))
            last_eng = eng

    assert last_eng is not None
    chained_ledger = np.concatenate([o.frozen_cumulative_ledger for o in outs])
    assert chained_ledger.tobytes() == ref_out.frozen_cumulative_ledger.tobytes()
    assert float(last_eng.operational_summary()["frozen_cumulative_ledger"]) == float(
        ref_eng.operational_summary()["frozen_cumulative_ledger"]
    )


# ---------------------------------------------------------------------------
# 7. Identity mismatch rejection matrix & core V5.2.1 format incompatibility
# ---------------------------------------------------------------------------
def test_identity_mismatch_rejection_matrix_and_core_format_incompatibility(fitted_m2_fixture):
    bundle, fnames, (X, tags, fids, ts) = fitted_m2_fixture
    X_ref, tags_ref, _ = _make_phase2_dataset(seed=20261209, d=5)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        p2_ckpt = tmp / "phase2_valid.pkl"
        p2_nomodel_ckpt = tmp / "phase2_nomodel.pkl"
        core_ckpt = tmp / "core_v521.pkl"

        eng = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
        eng.process_chunk(X[:40], tags[:40], frame_ids=fids[:40], timestamps=ts[:40])
        eng.save_checkpoint(p2_ckpt, include_fitted_models=True)
        eng.save_checkpoint(p2_nomodel_ckpt, include_fitted_models=False)

        # (1) Bidirectional format incompatibility with frozen core NSADStreamingEngine
        core_eng, _ = build_frozen_unconditioned_engine(X_ref, K=1, feature_names=fnames)
        core_eng.process_chunk(X[:20], frame_ids=fids[:20], timestamps=ts[:20])
        core_eng.save_checkpoint(core_ckpt, include_fitted_models=True)

        with pytest.raises(ValueError, match="Phase 2 context checkpoint"):
            ContextConditionedNSADEngine.load_checkpoint(core_ckpt)
        with pytest.raises(ValueError):
            NSADStreamingEngine.load_checkpoint(p2_ckpt)

        # (2) Corrupted payload bytes (SHA-256 digest mismatch)
        corrupt_ckpt = tmp / "corrupt.pkl"
        env = pickle.loads(p2_ckpt.read_bytes())
        env["payload_bytes"] = env["payload_bytes"][:-4] + b"\x00\x01\x02\x03"
        corrupt_ckpt.write_bytes(pickle.dumps(env, protocol=pickle.HIGHEST_PROTOCOL))
        with pytest.raises(ValueError, match="SHA256 mismatch"):
            ContextConditionedNSADEngine.load_checkpoint(corrupt_ckpt)

        # (3) include_fitted_models=False without supplying bundle
        with pytest.raises(ValueError, match="include_fitted_models=False"):
            ContextConditionedNSADEngine.load_checkpoint(p2_nomodel_ckpt)

        # (4) Tag set mismatch (tag renamed in bundle and via expected_supported_contexts)
        tags_renamed = ["BATCH_XL" if t == "BATCH_HIGH" else t for t in tags_ref]
        bundle_renamed_tag = fit_context_conditioned_bundle(
            X_ref,
            tags_renamed,
            arm_name="M2",
            K_per_context=1,
            feature_names=fnames,
            min_context_ref_frames=160,
            random_state=0,
        )
        with pytest.raises(CheckpointIdentityError, match="context_schema"):
            ContextConditionedNSADEngine.load_checkpoint(p2_ckpt, bundle=bundle_renamed_tag)
        with pytest.raises(CheckpointIdentityError, match="context_schema"):
            ContextConditionedNSADEngine.load_checkpoint(
                p2_ckpt, expected_supported_contexts=("IDLE", "BATCH_LOW", "WRONG_TAG")
            )

        # (5) Tag-to-reference correspondence swapped (same tag set, swapped PerContextNormalModels)
        bundle_swapped_map = copy.copy(bundle)
        sup_swapped = dict(bundle.supported_contexts)
        cm_low = copy.copy(sup_swapped["BATCH_LOW"])
        cm_high = copy.copy(sup_swapped["BATCH_HIGH"])
        cm_low.tag, cm_high.tag = "BATCH_HIGH", "BATCH_LOW"
        sup_swapped["BATCH_LOW"] = cm_high
        sup_swapped["BATCH_HIGH"] = cm_low
        bundle_swapped_map.supported_contexts = sup_swapped
        with pytest.raises(CheckpointIdentityError, match="context_models|context_schema|calibration_state"):
            ContextConditionedNSADEngine.load_checkpoint(p2_ckpt, bundle=bundle_swapped_map)

        # (6) Support threshold (`min_context_ref_frames`) or `k_mode` (`M3` vs `M2`) mismatch
        bundle_diff_support = copy.copy(bundle)
        bundle_diff_support.min_context_ref_frames = 200
        with pytest.raises(CheckpointIdentityError, match="context_schema"):
            ContextConditionedNSADEngine.load_checkpoint(p2_ckpt, bundle=bundle_diff_support)

        bundle_m3 = fit_context_conditioned_bundle(
            X_ref,
            tags_ref,
            arm_name="M3",
            K_per_context="auto",
            feature_names=fnames,
            min_context_ref_frames=160,
            random_state=0,
        )
        with pytest.raises(CheckpointIdentityError, match="context_schema"):
            ContextConditionedNSADEngine.load_checkpoint(p2_ckpt, bundle=bundle_m3)

        # (7) Per-context calibration mutation (`ll_floor` and `thr_matrix`)
        bundle_cal_mut = copy.copy(bundle)
        bundle_cal_mut.thr_matrix = bundle.thr_matrix.copy() + 0.25
        with pytest.raises(CheckpointIdentityError, match="calibration_state"):
            ContextConditionedNSADEngine.load_checkpoint(p2_ckpt, bundle=bundle_cal_mut)

        # (8) Different machine's reference bundle (identical feature names & tags, different data)
        X_ref_other, tags_ref_other, _ = _make_phase2_dataset(seed=77777, d=5)
        bundle_other_host = fit_context_conditioned_bundle(
            X_ref_other,
            tags_ref_other,
            arm_name="M2",
            K_per_context=1,
            feature_names=fnames,
            min_context_ref_frames=160,
            random_state=0,
        )
        with pytest.raises(CheckpointIdentityError):
            ContextConditionedNSADEngine.load_checkpoint(p2_ckpt, bundle=bundle_other_host)

        # (9) Feature count mismatch (`d=6` vs `d=5`)
        X_ref6, tags_ref6, fnames6 = _make_phase2_dataset(seed=20261209, d=6)
        bundle_d6 = fit_context_conditioned_bundle(
            X_ref6,
            tags_ref6,
            arm_name="M2",
            K_per_context=1,
            feature_names=fnames6,
            min_context_ref_frames=160,
            random_state=0,
        )
        with pytest.raises(CheckpointIdentityError, match="feature_count"):
            ContextConditionedNSADEngine.load_checkpoint(p2_ckpt, bundle=bundle_d6)

        # (10) Feature order permutation (both via bundle and via expected_feature_names)
        perm_names = (fnames[1], fnames[0], *fnames[2:])
        with pytest.raises(CheckpointIdentityError, match="feature_order"):
            ContextConditionedNSADEngine.load_checkpoint(
                p2_ckpt, expected_feature_names=perm_names
            )
        bundle_perm = copy.copy(bundle)
        bundle_perm.feature_names = perm_names
        with pytest.raises(CheckpointIdentityError, match="feature_order"):
            ContextConditionedNSADEngine.load_checkpoint(p2_ckpt, bundle=bundle_perm)

        # (11) Runtime config mismatch (`expected_config`) and unknown config key rejection
        with pytest.raises(CheckpointIdentityError, match="observation_config"):
            ContextConditionedNSADEngine.load_checkpoint(
                p2_ckpt, expected_config={"expected_sampling_interval": 1.0}
            )
        with pytest.raises(CheckpointIdentityError, match="observation_config"):
            ContextConditionedNSADEngine.load_checkpoint(
                p2_ckpt, expected_config={"saddle_frames": 5}
            )
        with pytest.raises(CheckpointIdentityError, match="Unknown expected_config keys"):
            ContextConditionedNSADEngine.load_checkpoint(
                p2_ckpt, expected_config={"nonexistent_option": 123}
            )

        # (12) Failed load_state_dict must NOT mutate an already-running engine's state
        live_eng = ContextConditionedNSADEngine(bundle_other_host, expected_sampling_interval=10.0)
        live_eng.process_chunk(X[:15], tags[:15], frame_ids=fids[:15], timestamps=ts[:15])
        before_sum = live_eng.operational_summary()
        bad_state = eng.get_state_dict()
        with pytest.raises(CheckpointIdentityError):
            live_eng.load_state_dict(bad_state)
        assert live_eng.operational_summary() == before_sum


# ---------------------------------------------------------------------------
# 8. Single-frame `step_frame` vs `process_chunk` exact equivalence
# ---------------------------------------------------------------------------
def test_step_frame_and_process_chunk_exact_equivalence(fitted_m2_fixture):
    bundle, _, (X, tags, fids, ts) = fitted_m2_fixture

    # Inject duplicate and out-of-order rows as well to verify operational parity
    X_m = X[:120].copy()
    tags_m = list(tags[:120])
    fids_m = fids[:120].copy()
    ts_m = ts[:120].copy()
    X_m[25, 0] = np.nan
    fids_m[40] = fids_m[39]
    ts_m[40] = ts_m[39]
    fids_m[55] = fids_m[54] - 3
    ts_m[55] = ts_m[54] - 30.0
    ts_m[85:] += 80.0

    e_step = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
    step_outs = [
        e_step.step_frame(X_m[i], tags_m[i], frame_id=int(fids_m[i]), timestamp=float(ts_m[i]))
        for i in range(len(X_m))
    ]
    sum_step = e_step.operational_summary()
    fl_step = e_step.flush()

    e_chunk1 = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
    chunk1_outs = [
        e_chunk1.process_chunk(
            X_m[i : i + 1],
            [tags_m[i]],
            frame_ids=[int(fids_m[i])],
            timestamps=[float(ts_m[i])],
        )
        for i in range(len(X_m))
    ]
    sum_chunk1 = e_chunk1.operational_summary()
    fl_chunk1 = e_chunk1.flush()

    e_chunk = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
    chunk_outs = [
        e_chunk.process_chunk(
            X_m[i : i + 17],
            tags_m[i : i + 17],
            frame_ids=fids_m[i : i + 17],
            timestamps=ts_m[i : i + 17],
        )
        for i in range(0, len(X_m), 17)
    ]
    sum_chunk = e_chunk.operational_summary()
    fl_chunk = e_chunk.flush()

    assert OP_REJECTED_DUPLICATE in set(sum_step["operational_status_counts"])
    assert OP_REJECTED_OUT_OF_ORDER in set(sum_step["operational_status_counts"])
    # 0-ULP bit-for-bit identity against length-1 process_chunk
    _assert_exact_run_match(
        _merge_chunks(step_outs, e_step.scorer_names),
        _merge_chunks(chunk1_outs, e_chunk1.scorer_names),
        got_flush=fl_step,
        want_flush=fl_chunk1,
        got_summary=sum_step,
        want_summary=sum_chunk1,
        float_atol=0.0,
    )
    # Multi-row dgemm vs single-row dgemv BLAS equivalence within 1e-12 (1-2 ULP)
    _assert_exact_run_match(
        _merge_chunks(step_outs, e_step.scorer_names),
        _merge_chunks(chunk_outs, e_chunk.scorer_names),
        got_flush=fl_step,
        want_flush=fl_chunk,
        got_summary=sum_step,
        want_summary=sum_chunk,
        float_atol=1e-12,
    )

    # Also verify auto-sequence mode (omitted frame_id & timestamp) and multi-row rejection
    e_auto_step = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
    auto_s = [e_auto_step.step_frame(X[i], tags[i]) for i in range(30)]
    auto_s_sum = e_auto_step.operational_summary()
    auto_s_fl = e_auto_step.flush()

    e_auto_chunk = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
    auto_c = [e_auto_chunk.process_chunk(X[:30], tags[:30])]
    auto_c_sum = e_auto_chunk.operational_summary()
    auto_c_fl = e_auto_chunk.flush()
    _assert_exact_run_match(
        _merge_chunks(auto_s, e_auto_step.scorer_names),
        _merge_chunks(auto_c, e_auto_chunk.scorer_names),
        got_flush=auto_s_fl,
        want_flush=auto_c_fl,
        got_summary=auto_s_sum,
        want_summary=auto_c_sum,
        float_atol=1e-12,
    )

    with pytest.raises(ValueError, match="single-frame vector"):
        e_auto_step.step_frame(X[:2], tags[0])


# ---------------------------------------------------------------------------
# 9. Mathematical non-regression against `origin/main` across M2, M3, and |C|=1
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("arm_name,k_mode,single_ctx", [("M2", 1, False), ("M3", "auto", False), ("M2_single", 1, True)])
def test_mathematical_non_regression_against_origin_main(
    arm_name: str, k_mode, single_ctx: bool
):
    base_code = subprocess.run(
        ["git", "show", "origin/main:context_conditioned_nsad/engine.py"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout

    with tempfile.TemporaryDirectory() as tmpdir:
        mod_path = pathlib.Path(tmpdir) / "_origin_main_context_engine.py"
        mod_path.write_text(base_code, encoding="utf-8")
        mod_name = "context_conditioned_nsad._origin_main_context_engine"
        spec = importlib.util.spec_from_file_location(mod_name, mod_path)
        assert spec is not None and spec.loader is not None
        base_mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = base_mod
        try:
            spec.loader.exec_module(base_mod)
        finally:
            sys.modules.pop(mod_name, None)

    X_ref, tags_ref, fnames = _make_phase2_dataset(seed=20261209, d=5)
    X_ev, tags_ev, fids_ev, ts_ev = _make_rich_eval_stream(seed=9090, d=5)
    if single_ctx:
        tags_ref = ["ALL"] * len(X_ref)
        tags_ev = ["ALL"] * len(X_ev)

    b_live = fit_context_conditioned_bundle(
        X_ref,
        tags_ref,
        arm_name=arm_name,
        K_per_context=k_mode,
        feature_names=fnames,
        min_context_ref_frames=160,
        random_state=0,
    )
    b_base = base_mod.fit_context_conditioned_bundle(
        X_ref,
        tags_ref,
        arm_name=arm_name,
        K_per_context=k_mode,
        feature_names=fnames,
        min_context_ref_frames=160,
        random_state=0,
    )

    e_live = ContextConditionedNSADEngine(b_live, expected_sampling_interval=10.0)
    e_base = base_mod.ContextConditionedNSADEngine(b_base, expected_sampling_interval=10.0)

    o_live = e_live.process_chunk(X_ev, tags_ev, frame_ids=fids_ev, timestamps=ts_ev)
    o_base = e_base.process_chunk(X_ev, tags_ev, frame_ids=fids_ev, timestamps=ts_ev)
    fl_live = e_live.flush()
    fl_base = e_base.flush()

    m_live = _merge_chunks([o_live], e_live.scorer_names)
    m_base = _merge_chunks([o_base], e_base.scorer_names)

    assert m_live["operational_status"] == m_base["operational_status"]
    assert m_live["comm_loss_events"] == m_base["comm_loss_events"]
    for fld in CHUNK_ARRAY_FIELDS:
        a = np.asarray(m_live[fld])
        b = np.asarray(m_base[fld])
        if np.issubdtype(b.dtype, np.floating):
            np.testing.assert_allclose(a, b, rtol=0.0, atol=0.0, equal_nan=True)
        else:
            np.testing.assert_array_equal(a, b)
    assert (
        np.asarray(m_live["frozen_cumulative_ledger"], dtype=np.float64).tobytes()
        == np.asarray(m_base["frozen_cumulative_ledger"], dtype=np.float64).tobytes()
    )
    for sn in e_live.scorer_names:
        np.testing.assert_allclose(
            m_live["gate1_per_scorer"][sn],
            m_base["gate1_per_scorer"][sn],
            rtol=0.0,
            atol=0.0,
            equal_nan=True,
        )
    for key in (
        "diagnosed_episodes",
        "lifecycle_decisions",
        "emitted_notifications",
        "retrospective_updates",
        "retrospective_v51_episodes",
        "retrospective_v51_decisions",
    ):
        assert m_live[key] == m_base[key]
    assert _ep_tuples(fl_live["realtime_episodes"]) == _ep_tuples(fl_base["realtime_episodes"])
    assert _ep_tuples(fl_live["retrospective_v51_episodes"]) == _ep_tuples(
        fl_base["retrospective_v51_episodes"]
    )
