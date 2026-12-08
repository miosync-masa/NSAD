"""Regression tests for communication-loss gap ordering vs non-finite rows in NSADStreamingEngine.

Verifies:
1. Post-outage NaN recovery rows record BOTH `COMM_LOSS_GAP` and `UNOBSERVABLE_MISSING_VALUE`.
2. Non-finite timestamps, duplicate inputs, and out-of-order inputs are still checked FIRST
   without emitting spurious `COMM_LOSS_GAP` events or advancing watermarks.
3. Sequence ID gaps (`id_gap`) trigger `COMM_LOSS_GAP` even on NaN recovery rows.
4. Chunk-split invariance holds across single-frame, boundary-split, and full-batch schedules.
5. Checkpoint save/restore preserves watermarks and `COMM_LOSS_GAP` detection across post-restore outages.
6. Bit-for-bit mathematical non-regression against frozen `v5.2.1` on finite streams.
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

from lambda3_detector.gate2.streaming_engine import (
    NSADStreamingEngine,
    OP_COMM_LOSS_GAP,
    OP_REJECTED_DUPLICATE,
    OP_REJECTED_OUT_OF_ORDER,
    OP_UNOBSERVABLE_MISSING,
)
from tests.gate2.experiments._v52_fixture import (
    RT_FIELDS_ALL,
    cat,
    fit_models,
    make_world,
    new_engine,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def fitted_world():
    tr, te, truth = make_world(20261208, d=8, n_train=2200, n_test=320)
    return fit_models(tr), te, truth


def _concat_events(outs) -> List[dict]:
    return [ev for o in outs for ev in o.comm_loss_events]


def test_nan_recovery_row_records_both_comm_loss_and_unobservable(fitted_world):
    """0s -> 100s (NaN counter-rate recovery row) -> 110s (finite) must emit COMM_LOSS_GAP at 100s."""
    M, te, _ = fitted_world
    eng = new_engine(M, expected_sampling_interval=10.0, comm_loss_gap_multiplier=3.5)

    X = te[:4].copy()
    X[1, 0] = np.nan  # post-outage counter-rate recovery row masked to NaN
    fids = np.array([0, 10, 11, 12], dtype=np.int64)
    ts = np.array([0.0, 100.0, 110.0, 120.0], dtype=np.float64)

    res = eng.process_chunk(X, frame_ids=fids, timestamps=ts)

    assert res.operational_status[1] == OP_UNOBSERVABLE_MISSING
    assert not bool(res.observable_mask[1])
    assert not bool(res.normal_confirmed_mask[1])
    assert bool(res.observable_mask[0]) and bool(res.observable_mask[2]) and bool(res.observable_mask[3])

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


def test_timestamp_finiteness_duplicate_and_out_of_order_stay_ahead_of_comm_loss(fitted_world):
    """Non-finite timestamps, duplicates, and out-of-order rows must not trigger COMM_LOSS_GAP."""
    M, te, _ = fitted_world
    eng = new_engine(M, expected_sampling_interval=10.0, comm_loss_gap_multiplier=3.5)

    # Initial valid frame at t=100.0, fid=10
    r0 = eng.process_chunk(te[:1], frame_ids=[10], timestamps=[100.0])
    assert len(r0.comm_loss_events) == 0

    # 1) Non-finite timestamp with huge fid jump: rejected as UNOBSERVABLE_MISSING, no gap, no watermark move
    x_nan = te[1:2].copy()
    x_nan[0, 0] = np.nan
    r_bad_ts = eng.process_chunk(x_nan, frame_ids=[999], timestamps=[np.nan])
    assert r_bad_ts.operational_status == [OP_UNOBSERVABLE_MISSING]
    assert len(r_bad_ts.comm_loss_events) == 0
    assert eng.n_comm_loss_events == 0

    # 2) Duplicate fid with huge timestamp jump and NaN payload: REJECTED_DUPLICATE, no gap
    r_dup_id = eng.process_chunk(x_nan, frame_ids=[10], timestamps=[500.0])
    assert r_dup_id.operational_status == [OP_REJECTED_DUPLICATE]
    assert len(r_dup_id.comm_loss_events) == 0

    # 3) Duplicate timestamp with huge fid jump and NaN payload: REJECTED_DUPLICATE, no gap
    r_dup_ts = eng.process_chunk(x_nan, frame_ids=[500], timestamps=[100.0])
    assert r_dup_ts.operational_status == [OP_REJECTED_DUPLICATE]
    assert len(r_dup_ts.comm_loss_events) == 0

    # 4) Out-of-order timestamp with huge fid jump and NaN payload: REJECTED_OUT_OF_ORDER, no gap
    r_ooo = eng.process_chunk(x_nan, frame_ids=[500], timestamps=[90.0])
    assert r_ooo.operational_status == [OP_REJECTED_OUT_OF_ORDER]
    assert len(r_ooo.comm_loss_events) == 0
    assert eng.n_comm_loss_events == 0

    # 5) Genuine NaN recovery row at t=250.0, fid=25 still sees prev_timestamp=100.0, prev_frame_id=10
    r_gap = eng.process_chunk(x_nan, frame_ids=[25], timestamps=[250.0])
    assert r_gap.operational_status == [OP_UNOBSERVABLE_MISSING]
    assert len(r_gap.comm_loss_events) == 1
    assert r_gap.comm_loss_events[0]["prev_frame_id"] == 10
    assert r_gap.comm_loss_events[0]["prev_timestamp"] == pytest.approx(100.0)
    assert r_gap.comm_loss_events[0]["resumed_timestamp"] == pytest.approx(250.0)


def test_sequence_id_gap_on_nan_recovery_row_triggers_comm_loss(fitted_world):
    """ID gap > max(3, round(multiplier)) must emit COMM_LOSS_GAP even when dt <= threshold and row is NaN."""
    M, te, _ = fitted_world
    eng = new_engine(M, expected_sampling_interval=10.0, comm_loss_gap_multiplier=3.5)

    X = te[:3].copy()
    X[1, :] = np.nan
    # dt = 20.0 <= 35.0, but id_gap = 10 - 0 = 10 > 4
    fids = np.array([0, 10, 11], dtype=np.int64)
    ts = np.array([0.0, 20.0, 30.0], dtype=np.float64)

    res = eng.process_chunk(X, frame_ids=fids, timestamps=ts)
    assert res.operational_status[1] == OP_UNOBSERVABLE_MISSING
    assert len(res.comm_loss_events) == 1
    ev = res.comm_loss_events[0]
    assert ev["before_frame_id"] == 10
    assert ev["dropped_frames_estimate"] == 9
    assert eng.n_comm_loss_events == 1


@pytest.mark.parametrize(
    "schedule",
    [
        [1] * 24,
        [2] * 12,
        [5, 1, 1, 5, 6, 1, 5],  # cuts directly around NaN recovery rows at indices 5 and 17
        [6, 6, 6, 6],
        [24],
    ],
)
def test_chunk_split_invariance_with_nan_recovery_gaps(fitted_world, schedule):
    """All chunk boundaries (including single-row NaN recovery chunks) must agree identically."""
    M, te, _ = fitted_world
    X = te[:24].copy()
    ts = np.arange(24, dtype=np.float64) * 10.0
    fids = np.arange(24, dtype=np.int64)

    # Inject two outages whose first resumed row is NaN (indices 5 and 17)
    ts[5:] += 90.0
    fids[5:] += 9
    X[5, 1] = np.nan

    ts[17:] += 120.0
    fids[17:] += 12
    X[17, :] = np.nan

    ref_eng = new_engine(M, expected_sampling_interval=10.0, comm_loss_gap_multiplier=3.5)
    ref_out = ref_eng.process_chunk(X, frame_ids=fids, timestamps=ts)

    eng = new_engine(M, expected_sampling_interval=10.0, comm_loss_gap_multiplier=3.5)
    outs = []
    pos = 0
    for k in schedule:
        outs.append(
            eng.process_chunk(
                X[pos : pos + k],
                frame_ids=fids[pos : pos + k],
                timestamps=ts[pos : pos + k],
            )
        )
        pos += k

    assert [st for o in outs for st in o.operational_status] == ref_out.operational_status
    assert _concat_events(outs) == ref_out.comm_loss_events
    assert eng.op_counts == ref_eng.op_counts
    assert eng.n_comm_loss_events == ref_eng.n_comm_loss_events == 2

    for field in RT_FIELDS_ALL:
        got = cat(outs, field)
        want = np.asarray(getattr(ref_out, field))
        if np.issubdtype(want.dtype, np.floating):
            np.testing.assert_allclose(got, want, rtol=0.0, atol=1e-12, equal_nan=True)
        else:
            np.testing.assert_array_equal(got, want)


def test_post_checkpoint_restore_comm_loss_with_nan_recovery_row(fitted_world):
    """Outages occurring after checkpoint restore (and after saving on a NaN recovery row) match continuous run."""
    M, te, _ = fitted_world
    X = te[:20].copy()
    ts = np.arange(20, dtype=np.float64) * 10.0
    fids = np.arange(20, dtype=np.int64)

    # First outage at index 8 (NaN recovery row), second outage at index 14 (NaN recovery row)
    ts[8:] += 100.0
    fids[8:] += 10
    X[8, 0] = np.nan

    ts[14:] += 150.0
    fids[14:] += 15
    X[14, 2] = np.nan

    cont_eng = new_engine(M, expected_sampling_interval=10.0, comm_loss_gap_multiplier=3.5)
    cont_out = cont_eng.process_chunk(X, frame_ids=fids, timestamps=ts)

    # Cut 1: checkpoint right BEFORE first NaN outage (at index 8); Cut 2: right AFTER first NaN outage (at index 9)
    for cut in (8, 9):
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = pathlib.Path(tmpdir) / f"ckpt_cut_{cut}.pkl"
            e1 = new_engine(M, expected_sampling_interval=10.0, comm_loss_gap_multiplier=3.5)
            o1 = e1.process_chunk(X[:cut], frame_ids=fids[:cut], timestamps=ts[:cut])
            e1.save_checkpoint(ckpt, include_fitted_models=False)

            e2 = NSADStreamingEngine.load_checkpoint(
                ckpt,
                fitted_models=(M["g1"], M["ts"], M["sp"]),
            )
            o2 = e2.process_chunk(X[cut:], frame_ids=fids[cut:], timestamps=ts[cut:])

            assert o1.operational_status + o2.operational_status == cont_out.operational_status
            assert o1.comm_loss_events + o2.comm_loss_events == cont_out.comm_loss_events
            assert e2.op_counts == cont_eng.op_counts
            assert e2.n_comm_loss_events == cont_eng.n_comm_loss_events == 2
            for field in RT_FIELDS_ALL:
                got = cat([o1, o2], field)
                want = np.asarray(getattr(cont_out, field))
                if np.issubdtype(want.dtype, np.floating):
                    np.testing.assert_allclose(got, want, rtol=0.0, atol=1e-12, equal_nan=True)
                else:
                    np.testing.assert_array_equal(got, want)


def test_normal_finite_input_bit_identical_to_frozen_v521_tag(fitted_world):
    """On finite streams (including timestamp gaps), every mathematical output matches frozen tag v5.2.1 bit-for-bit."""
    M, te, _ = fitted_world
    frozen_code = subprocess.run(
        ["git", "show", "v5.2.1:lambda3_detector/gate2/streaming_engine.py"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout

    with tempfile.TemporaryDirectory() as tmpdir:
        mod_path = pathlib.Path(tmpdir) / "_frozen_v521_streaming_engine.py"
        mod_path.write_text(frozen_code, encoding="utf-8")
        mod_name = "lambda3_detector.gate2._frozen_v521_streaming_engine"
        spec = importlib.util.spec_from_file_location(mod_name, mod_path)
        assert spec is not None and spec.loader is not None
        frozen_mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = frozen_mod
        try:
            spec.loader.exec_module(frozen_mod)
        finally:
            sys.modules.pop(mod_name, None)

    FrozenEngine = frozen_mod.NSADStreamingEngine
    kwargs = dict(
        gate2_mu=M["mu"],
        gate2_sd=M["sd"],
        cusum_lookback_X=M["Ztr"][-64:],
        cusum_lookback_regimes=M["tr_reg"][-64:],
        ring_lookback_X=M["Ztr"][-512:],
        ring_lookback_regimes=M["tr_reg"][-512:],
        expected_sampling_interval=10.0,
        comm_loss_gap_multiplier=3.5,
    )
    e_live = NSADStreamingEngine(M["g1"], M["ts"], M["sp"], **kwargs)
    e_frozen = FrozenEngine(M["g1"], M["ts"], M["sp"], **kwargs)

    X = te[:180].copy()
    X[90:115, 2] += 4.5  # include anomaly episode as well as normal segments
    fids = np.arange(180, dtype=np.int64)
    ts = fids.astype(np.float64) * 10.0
    ts[130:] += 80.0  # finite post-gap recovery

    o_live = e_live.process_chunk(X, frame_ids=fids, timestamps=ts)
    o_frozen = e_frozen.process_chunk(X, frame_ids=fids, timestamps=ts)

    assert o_live.operational_status == o_frozen.operational_status
    assert o_live.comm_loss_events == o_frozen.comm_loss_events
    assert e_live.op_counts == e_frozen.op_counts
    for field in RT_FIELDS_ALL:
        a = np.asarray(getattr(o_live, field))
        b = np.asarray(getattr(o_frozen, field))
        np.testing.assert_array_equal(a, b)
    assert len(o_live.diagnosed_episodes) == len(o_frozen.diagnosed_episodes)
    assert len(o_live.emitted_notifications) == len(o_frozen.emitted_notifications)
