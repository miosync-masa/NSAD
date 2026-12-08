"""Regression tests for communication-loss gap ordering vs non-finite rows in ContextConditionedNSADEngine.

Verifies:
1. Post-outage NaN recovery rows record BOTH `COMM_LOSS_GAP` and `UNOBSERVABLE_MISSING_VALUE`.
2. Non-finite timestamps, duplicate inputs, and out-of-order inputs are checked FIRST without spurious gaps.
3. Sequence ID gaps (`id_gap`) trigger `COMM_LOSS_GAP` even on NaN recovery rows.
4. Chunk-split invariance across tag switches, unseen HOLD tags, and NaN recovery rows.
5. Full-replay state restoration preserves watermarks so post-restore outages with NaN recovery rows are detected.
6. Bit-for-bit mathematical non-regression on finite streams against baseline `origin/main`.
"""
from __future__ import annotations

import importlib.util
import pathlib
import subprocess
import sys
import tempfile
from typing import List

import numpy as np
import pytest

from context_conditioned_nsad.engine import (
    ContextConditionedNSADEngine,
    OP_CONTEXT_UNSEEN_OR_THIN_HOLD,
    fit_context_conditioned_bundle,
)
from lambda3_detector.gate2.streaming_engine import (
    OP_COMM_LOSS_GAP,
    OP_REJECTED_DUPLICATE,
    OP_REJECTED_OUT_OF_ORDER,
    OP_UNOBSERVABLE_MISSING,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
RT_FIELDS = (
    "observable_mask",
    "hold_mask",
    "normal_confirmed_mask",
    "gate1_score",
    "gate1_binary",
    "gate1_unknown_mask",
    "gate1_regimes",
    "gate1_severity_margin",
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
)


@pytest.fixture(scope="module")
def context_bundle_and_stream():
    rng = np.random.default_rng(20261208)
    n_per_ctx = 300
    d = 5
    x_low = rng.normal(loc=0.0, scale=0.8, size=(n_per_ctx, d))
    x_high = rng.normal(loc=3.0, scale=1.1, size=(n_per_ctx, d))
    X_ref = np.vstack([x_low, x_high])
    tags_ref = ["LOW"] * n_per_ctx + ["HIGH"] * n_per_ctx

    bundle = fit_context_conditioned_bundle(
        X_ref,
        tags_ref,
        arm_name="M2",
        K_per_context=1,
        feature_names=("cpu", "mem", "load1", "net_in_rate", "net_out_rate"),
        min_context_ref_frames=200,
        random_state=0,
    )

    X_eval = np.vstack(
        [
            rng.normal(loc=0.0, scale=0.8, size=(60, d)),
            rng.normal(loc=3.0, scale=1.1, size=(60, d)),
            rng.normal(loc=0.0, scale=0.8, size=(60, d)),
        ]
    )
    tags_eval = ["LOW"] * 60 + ["HIGH"] * 60 + ["LOW"] * 60
    return bundle, X_eval, tags_eval


def _cat_field(outs, name: str) -> np.ndarray:
    return np.concatenate([np.asarray(getattr(o, name)) for o in outs])


def test_context_engine_nan_recovery_row_records_comm_loss_and_unobservable(context_bundle_and_stream):
    bundle, X_eval, tags_eval = context_bundle_and_stream
    eng = ContextConditionedNSADEngine(
        bundle,
        expected_sampling_interval=10.0,
        comm_loss_gap_multiplier=3.5,
    )

    X = X_eval[:4].copy()
    X[1, 3] = np.nan  # net_in_rate post-gap counter differential masked to NaN
    tags = list(tags_eval[:4])
    fids = np.array([0, 10, 11, 12], dtype=np.int64)
    ts = np.array([0.0, 100.0, 110.0, 120.0], dtype=np.float64)

    res = eng.process_chunk(X, tags, frame_ids=fids, timestamps=ts)

    assert res.operational_status[1] == OP_UNOBSERVABLE_MISSING
    assert not bool(res.observable_mask[1])
    assert not bool(res.normal_confirmed_mask[1])
    assert len(res.comm_loss_events) == 1
    ev = res.comm_loss_events[0]
    assert ev["operational_status"] == OP_COMM_LOSS_GAP
    assert ev["prev_frame_id"] == 0
    assert ev["before_frame_id"] == 10
    assert ev["prev_timestamp"] == pytest.approx(0.0)
    assert ev["resumed_timestamp"] == pytest.approx(100.0)
    assert ev["gap_duration"] == pytest.approx(100.0)
    assert ev["dropped_frames_estimate"] == 9
    assert eng.n_comm_loss_events == 1
    assert eng.op_counts[OP_COMM_LOSS_GAP] == 1
    assert eng.op_counts[OP_UNOBSERVABLE_MISSING] == 1


def test_context_engine_ordering_guards_timestamp_duplicate_out_of_order_and_id_gap(context_bundle_and_stream):
    bundle, X_eval, _ = context_bundle_and_stream
    eng = ContextConditionedNSADEngine(
        bundle,
        expected_sampling_interval=10.0,
        comm_loss_gap_multiplier=3.5,
    )

    eng.process_chunk(X_eval[:1], ["LOW"], frame_ids=[10], timestamps=[100.0])

    x_nan = X_eval[1:2].copy()
    x_nan[0, :] = np.nan

    # Non-finite timestamp rejected before gap check
    r_ts = eng.process_chunk(x_nan, ["LOW"], frame_ids=[900], timestamps=[np.inf])
    assert r_ts.operational_status == [OP_UNOBSERVABLE_MISSING]
    assert r_ts.comm_loss_events == []

    # Duplicate frame_id or timestamp rejected before gap check
    r_dup1 = eng.process_chunk(x_nan, ["LOW"], frame_ids=[10], timestamps=[500.0])
    r_dup2 = eng.process_chunk(x_nan, ["LOW"], frame_ids=[500], timestamps=[100.0])
    assert r_dup1.operational_status == [OP_REJECTED_DUPLICATE]
    assert r_dup2.operational_status == [OP_REJECTED_DUPLICATE]
    assert r_dup1.comm_loss_events == [] and r_dup2.comm_loss_events == []

    # Out-of-order rejected before gap check
    r_ooo = eng.process_chunk(x_nan, ["LOW"], frame_ids=[500], timestamps=[80.0])
    assert r_ooo.operational_status == [OP_REJECTED_OUT_OF_ORDER]
    assert r_ooo.comm_loss_events == []
    assert eng.n_comm_loss_events == 0

    # Sequence ID gap on NaN recovery row with small dt (20s <= 35s, id_gap = 15 > 4)
    r_idgap = eng.process_chunk(x_nan, ["HIGH"], frame_ids=[25], timestamps=[120.0])
    assert r_idgap.operational_status == [OP_UNOBSERVABLE_MISSING]
    assert len(r_idgap.comm_loss_events) == 1
    assert r_idgap.comm_loss_events[0]["prev_frame_id"] == 10
    assert r_idgap.comm_loss_events[0]["before_frame_id"] == 25
    assert r_idgap.comm_loss_events[0]["dropped_frames_estimate"] == 14
    # Because row 25 was non-finite, context tag switch counter must NOT advance on unobservable row
    assert eng.n_context_switches == 0


@pytest.mark.parametrize(
    "schedule",
    [
        [1] * 30,
        [3] * 10,
        [7, 1, 1, 8, 1, 12],  # single-row cuts directly across NaN recovery and HOLD rows
        [15, 15],
        [30],
    ],
)
def test_context_engine_chunk_invariance_across_nan_gaps_switches_and_hold(
    context_bundle_and_stream, schedule
):
    bundle, X_eval, _ = context_bundle_and_stream
    X = X_eval[:30].copy()
    tags = ["LOW"] * 10 + ["HIGH"] * 10 + ["UNSEEN_TAG"] * 4 + ["LOW"] * 6
    fids = np.arange(30, dtype=np.int64)
    ts = fids.astype(np.float64) * 10.0

    # Outage 1 at index 7 (NaN recovery row), Outage 2 at index 18 (NaN recovery row)
    ts[7:] += 90.0
    fids[7:] += 9
    X[7, 4] = np.nan

    ts[18:] += 110.0
    fids[18:] += 11
    X[18, :] = np.nan

    ref_eng = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
    ref_out = ref_eng.process_chunk(X, tags, frame_ids=fids, timestamps=ts)
    assert OP_CONTEXT_UNSEEN_OR_THIN_HOLD in set(ref_out.operational_status)

    eng = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
    outs = []
    pos = 0
    for k in schedule:
        outs.append(
            eng.process_chunk(
                X[pos : pos + k],
                tags[pos : pos + k],
                frame_ids=fids[pos : pos + k],
                timestamps=ts[pos : pos + k],
            )
        )
        pos += k

    assert [st for o in outs for st in o.operational_status] == ref_out.operational_status
    assert [ev for o in outs for ev in o.comm_loss_events] == ref_out.comm_loss_events
    assert eng.op_counts == ref_eng.op_counts
    assert eng.n_comm_loss_events == ref_eng.n_comm_loss_events == 2
    assert eng.n_context_switches == ref_eng.n_context_switches
    assert eng.unseen_tag_counts == ref_eng.unseen_tag_counts

    for field in RT_FIELDS:
        got = _cat_field(outs, field)
        want = np.asarray(getattr(ref_out, field))
        if np.issubdtype(want.dtype, np.floating):
            np.testing.assert_allclose(got, want, rtol=0.0, atol=1e-12, equal_nan=True)
        else:
            np.testing.assert_array_equal(got, want)


def test_context_engine_full_replay_restore_followed_by_outage_with_nan_recovery(
    context_bundle_and_stream,
):
    """Full-replay restart up to cut point preserves watermarks so a post-restart NaN outage is detected."""
    bundle, X_eval, tags_eval = context_bundle_and_stream
    X = X_eval[:24].copy()
    tags = list(tags_eval[:24])
    fids = np.arange(24, dtype=np.int64)
    ts = fids.astype(np.float64) * 10.0

    # Outage before restart (index 6, NaN recovery) and outage immediately at restart resume (index 15, NaN recovery)
    ts[6:] += 80.0
    fids[6:] += 8
    X[6, 3] = np.nan

    ts[15:] += 140.0
    fids[15:] += 14
    X[15, 3] = np.nan

    cont_eng = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
    cont_out = cont_eng.process_chunk(X, tags, frame_ids=fids, timestamps=ts)

    for cut in (7, 15):
        replayed_eng = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
        o_replay = replayed_eng.process_chunk(
            X[:cut], tags[:cut], frame_ids=fids[:cut], timestamps=ts[:cut]
        )
        o_post = replayed_eng.process_chunk(
            X[cut:], tags[cut:], frame_ids=fids[cut:], timestamps=ts[cut:]
        )

        assert o_replay.operational_status + o_post.operational_status == cont_out.operational_status
        assert o_replay.comm_loss_events + o_post.comm_loss_events == cont_out.comm_loss_events
        assert replayed_eng.op_counts == cont_eng.op_counts
        assert replayed_eng.n_comm_loss_events == cont_eng.n_comm_loss_events == 2
        for field in RT_FIELDS:
            got = _cat_field([o_replay, o_post], field)
            want = np.asarray(getattr(cont_out, field))
            if np.issubdtype(want.dtype, np.floating):
                np.testing.assert_allclose(got, want, rtol=0.0, atol=1e-12, equal_nan=True)
            else:
                np.testing.assert_array_equal(got, want)


def test_context_engine_finite_stream_bit_identical_to_origin_main(context_bundle_and_stream):
    """On finite observations (with tag switches, HOLD tags, anomalies, and gaps), outputs match origin/main bit-for-bit."""
    bundle, X_eval, tags_eval = context_bundle_and_stream
    base_code = subprocess.run(
        ["git", "show", "origin/main:context_conditioned_nsad/engine.py"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout

    with tempfile.TemporaryDirectory() as tmpdir:
        mod_path = pathlib.Path(tmpdir) / "_baseline_context_engine.py"
        mod_path.write_text(base_code, encoding="utf-8")
        spec = importlib.util.spec_from_file_location("_baseline_context_engine", mod_path)
        assert spec is not None and spec.loader is not None
        base_mod = importlib.util.module_from_spec(spec)
        sys.modules["_baseline_context_engine"] = base_mod
        try:
            spec.loader.exec_module(base_mod)
        finally:
            sys.modules.pop("_baseline_context_engine", None)

    BaseEngine = base_mod.ContextConditionedNSADEngine
    X = X_eval.copy()
    X[80:95, 0] += 5.0  # anomaly burst
    tags = list(tags_eval)
    tags[125:130] = ["UNSEEN_MODE"] * 5
    fids = np.arange(len(X), dtype=np.int64)
    ts = fids.astype(np.float64) * 10.0
    ts[140:] += 100.0  # finite post-gap recovery

    e_live = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
    e_base = BaseEngine(bundle, expected_sampling_interval=10.0)

    o_live = e_live.process_chunk(X, tags, frame_ids=fids, timestamps=ts)
    o_base = e_base.process_chunk(X, tags, frame_ids=fids, timestamps=ts)

    assert o_live.operational_status == o_base.operational_status
    assert o_live.comm_loss_events == o_base.comm_loss_events
    assert e_live.op_counts == e_base.op_counts
    assert e_live.n_context_switches == e_base.n_context_switches
    for field in RT_FIELDS:
        np.testing.assert_array_equal(
            np.asarray(getattr(o_live, field)),
            np.asarray(getattr(o_base, field)),
        )
    assert len(o_live.diagnosed_episodes) == len(o_base.diagnosed_episodes)
    assert len(o_live.emitted_notifications) == len(o_base.emitted_notifications)
