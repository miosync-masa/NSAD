"""Permanent regression tests for the facts established by the V5.2 independent QA.

Pre-registration: doc/explorations/v52_final_qa.md. Measured results:
tests/gate2/experiments/v52_*.json.

These tests PIN what was measured. Where a measurement contradicts the
engine's own documented invariant, the test records the divergence as
measured and is named so; it does not assert the invariant, and the frozen
implementation is not patched here. Fixing F10 is the research-and-development
department's call, and when it is fixed `test_f10_*` is the test that must flip.
"""

from __future__ import annotations

import hashlib
import pathlib
import pickle
import sys
import tempfile

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from tests.gate2.experiments._v52_fixture import (  # noqa: E402
    EXTRA_BUDGET, FLOAT_ATOL, PINNED, RT_FIELDS_ALL, assert_pinned, cat,
    chunk_schedule, compare, fit_models, make_world, new_engine, realtime_sets,
    run_streaming, v51_oracle,
)
from lambda3_detector.gate2.streaming_engine import (  # noqa: E402
    CHECKPOINT_FORMAT_VERSION, CheckpointIdentityError, NSADStreamingEngine,
)

SEED = 20261207


@pytest.fixture(scope='module')
def world():
    tr, te, truth = make_world(SEED, n_test=640)
    return {'M': fit_models(tr), 'tr': tr, 'te': te, 'truth': truth}


# ------------------------------------------------------------------ provenance

def test_pinned_module_digests():
    """V5.2.1 keeps V5.1 ortho_cusum.py frozen and pins V5.2.1 streaming_engine.py."""
    got = assert_pinned()
    assert {k: v[:16] for k, v in got.items()} == PINNED, got


def test_v52_is_additive_over_v51():
    """ortho_cusum.py is byte-identical to v5.1-frozen; that is what makes the
    V5.1 batch path a valid oracle for the V5.2/V5.2.1 streaming path."""
    p = pathlib.Path(__file__).resolve().parents[2] / 'lambda3_detector/gate2/ortho_cusum.py'
    dg = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
    assert dg == '73502639a52be83b', dg


# ------------------------------------------------- real-time channel, horizon 0

def test_realtime_channel_is_chunk_invariant_within_tolerance(world):
    """Measured: every real-time field matches the 1-frame run within 1e-9;
    `gate1_severity_margin` differs by at most one ULP (2.22e-15)."""
    M, te = world['M'], world['te']
    _, ref, _ = run_streaming(M, te, chunk_schedule('one', len(te)))
    worst = 0.0
    for name in ('fixed7', 'fixed64', 'fixed333'):
        _, outs, _ = run_streaming(M, te, chunk_schedule(name, len(te)))
        for f in RT_FIELDS_ALL:
            a, b = cat(ref, f), cat(outs, f)
            if a.dtype == bool or np.issubdtype(a.dtype, np.integer):
                assert np.array_equal(a, b), (name, f)
            else:
                assert np.allclose(a, b, rtol=FLOAT_ATOL, atol=FLOAT_ATOL,
                                   equal_nan=True), (name, f)
                worst = max(worst, float(np.nanmax(np.abs(a - b))))
    assert worst < 1e-12, worst


def test_realtime_notification_is_never_delivered_before_its_recorded_frame(world):
    """Recorded time vs delivered time: the chunk that emits a notification must
    already have ingested the frame the notification is recorded at."""
    M, te = world['M'], world['te']
    for name in ('fixed13', 'fixed64', 'fixed333'):
        _, _, dl = run_streaming(M, te, chunk_schedule(name, len(te)))
        assert dl, name
        for d in dl:
            if d['notification_frame'] is not None:
                assert d['delivery_last_index'] >= d['notification_frame'], (name, d)


def test_realtime_channel_does_not_depend_on_the_future(world):
    """Counterfactual futures: three different suffixes, identical prefix output."""
    M, te, rng = world['M'], world['te'], np.random.default_rng(7)
    cut = len(te) // 2
    base = None
    for k in range(3):
        suffix = te[cut:] + (0.0 if k == 0 else float(k) * rng.normal(size=te[cut:].shape))
        stream = np.vstack([te[:cut], suffix])
        _, outs, _ = run_streaming(M, stream, chunk_schedule('fixed16', len(stream)))
        head = {f: cat(outs, f)[:cut] for f in RT_FIELDS_ALL}
        if base is None:
            base = head
        else:
            for f in RT_FIELDS_ALL:
                assert np.allclose(head[f].astype(float), base[f].astype(float),
                                   rtol=0.0, atol=0.0, equal_nan=True), f


# --------------------------------------------- F10: retrospective triage channel

def test_f10_retrospective_channel_is_chunk_invariant():
    """F10 fixed in V5.2.1: decoupling input chunk length from the internal
    `RETRO_MATURATION_LAG = 56` commit clock makes `retrospective_v51_*` episode
    segmentation and notification decisions strictly chunk-invariant and equal
    to the V5.1 batch oracle across all chunk sizes (including >= 56 and >= 128).
    """
    tr, te, truth = make_world(SEED, n_test=900)
    M = fit_models(tr)
    ora = v51_oracle(M, te)
    disagree = {}
    for name in ('one', 'fixed7', 'fixed64', 'fixed112', 'fixed128', 'fixed333', 'fixed500', 'fixed900'):
        eng, outs, _ = run_streaming(M, te, chunk_schedule(name, len(te), truth))
        rep = compare(outs, ora, flush_out=eng.flush())
        if not rep['equivalent']:
            disagree[name] = rep
    assert not disagree, disagree


def test_f10_does_not_touch_the_realtime_channel():
    """The two channels must not be conflated: fixing F10 on the retrospective
    channel leaves every real-time channel output unchanged and chunk-invariant."""
    tr, te, truth = make_world(SEED, n_test=900)
    M = fit_models(tr)
    _, ref, _ = run_streaming(M, te, chunk_schedule('one', len(te)))
    for name in ('fixed128', 'fixed333'):
        _, outs, _ = run_streaming(M, te, chunk_schedule(name, len(te), truth))
        for f in ('realtime_flagged', 'realtime_stage2_flagged', 'realtime_audit_flagged',
                  'normal_confirmed_mask', 'observable_mask'):
            assert np.array_equal(cat(ref, f), cat(outs, f)), (name, f)


# --------------------------------------------------------- checkpoint integrity

def test_restart_continuation_is_bit_identical(world):
    """Measured over four distinct unaligned cut points and real OS process
    restarts; here one in-process cut, same property."""
    M, te = world['M'], world['te']
    n = len(te)
    cut = 193
    _, ref, _ = run_streaming(M, te, [32] * (cut // 32) + [cut % 32]
                              + [13] * ((n - cut) // 13) + [(n - cut) % 13])
    eng = new_engine(M)
    pre, s = [], 0
    while s < cut:
        m = min(32, cut - s)
        ids = np.arange(s, s + m)
        pre.append(eng.process_chunk(te[s:s + m], frame_ids=ids,
                                     timestamps=ids.astype(float)))
        s += m
    with tempfile.TemporaryDirectory() as td:
        ck = pathlib.Path(td) / 'c.pkl'
        eng.save_checkpoint(ck)
        eng2 = NSADStreamingEngine.load_checkpoint(ck)
    post = []
    while s < n:
        m = min(13, n - s)
        ids = np.arange(s, s + m)
        post.append(eng2.process_chunk(te[s:s + m], frame_ids=ids,
                                       timestamps=ids.astype(float)))
        s += m
    # the reference must be driven with the same explicit ids to be comparable
    eng3 = new_engine(M)
    ref2, s = [], 0
    for m in [32] * (cut // 32) + ([cut % 32] if cut % 32 else []) \
            + [13] * ((n - cut) // 13) + ([(n - cut) % 13] if (n - cut) % 13 else []):
        ids = np.arange(s, s + m)
        ref2.append(eng3.process_chunk(te[s:s + m], frame_ids=ids,
                                       timestamps=ids.astype(float)))
        s += m
    for f in RT_FIELDS_ALL:
        got = np.concatenate([cat(pre, f), cat(post, f)])
        assert np.array_equal(got, cat(ref2, f)), f


def test_checkpoint_detects_accidental_corruption():
    tr, te, _ = make_world(SEED + 2, n_test=96)
    M = fit_models(tr)
    eng = new_engine(M)
    eng.process_chunk(te)
    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        ck = tmp / 'c.pkl'
        eng.save_checkpoint(ck)
        env = pickle.loads(ck.read_bytes())
        flipped = bytearray(env['payload_bytes'])
        flipped[len(flipped) // 2] ^= 0xFF
        for name, data in (
            ('flip', pickle.dumps({**env, 'payload_bytes': bytes(flipped)})),
            ('trunc', ck.read_bytes()[:200]),
            ('empty', b''),
            ('badver', pickle.dumps({**env, 'format_version': 'bogus'})),
        ):
            p = tmp / name
            p.write_bytes(data)
            with pytest.raises(Exception):
                NSADStreamingEngine.load_checkpoint(p)


def test_checkpoint_sha256_is_integrity_not_authenticity():
    """Scope statement (trusted storage boundary): unkeyed SHA256 detects
    accidental corruption and operational config/model mismatches, NOT
    adversarial forgery where an attacker with write access recomputes the
    unkeyed digests inside the checkpoint file (`pickle.loads` on untrusted
    paths is arbitrary code execution).
    """
    tr, te, _ = make_world(SEED + 3, n_test=96)
    M = fit_models(tr)
    eng = new_engine(M)
    eng.process_chunk(te)
    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        ck = tmp / 'c.pkl'
        eng.save_checkpoint(ck)
        env = pickle.loads(ck.read_bytes())
        payload = pickle.loads(env['payload_bytes'])
        payload['state']['init_kwargs']['extra_silent_audit_budget'] = 0.95

        # 1. Partial edit without recomputing inner identity_fingerprint is rejected
        stale_raw = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
        stale_p = tmp / 'stale_fp.pkl'
        stale_p.write_bytes(pickle.dumps({
            'format_version': CHECKPOINT_FORMAT_VERSION,
            'sha256': hashlib.sha256(stale_raw).hexdigest(),
            'payload_bytes': stale_raw}))
        with pytest.raises(CheckpointIdentityError, match='observation_config'):
            NSADStreamingEngine.load_checkpoint(stale_p)

        # 2. Adversary with write access who recomputes BOTH unkeyed SHA256 digests is accepted
        payload['state']['identity_fingerprint'] = new_engine(
            M, extra=0.95
        ).get_identity_fingerprint()
        raw = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
        forged = tmp / 'f.pkl'
        forged.write_bytes(pickle.dumps({
            'format_version': CHECKPOINT_FORMAT_VERSION,
            'sha256': hashlib.sha256(raw).hexdigest(),
            'payload_bytes': raw}))
        e2 = NSADStreamingEngine.load_checkpoint(forged)
    assert float(e2._init_kwargs['extra_silent_audit_budget']) == 0.95


def test_f11_model_mismatch_on_restore_is_rejected():
    """F11 fixed in V5.2.1: restoring a checkpoint against a different fitted
    Gate 1, CUSUM, or Spatial model explicitly raises CheckpointIdentityError.
    """
    tr, te, _ = make_world(SEED + 4, n_test=160)
    M = fit_models(tr)
    tr2, _, _ = make_world(SEED + 5, n_test=16)
    M2 = fit_models(tr2)
    eng = new_engine(M)
    eng.process_chunk(te[:96])
    with tempfile.TemporaryDirectory() as td:
        ck = pathlib.Path(td) / 'c.pkl'
        eng.save_checkpoint(ck, include_fitted_models=False)
        for bad_models, expected_tag in (
            ((M2['g1'], M['ts'], M['sp']), 'gate1_model'),
            ((M['g1'], M2['ts'], M['sp']), 'cusum_model'),
            ((M['g1'], M['ts'], M2['sp']), 'spatial_model'),
        ):
            with pytest.raises(CheckpointIdentityError, match=expected_tag):
                NSADStreamingEngine.load_checkpoint(ck, fitted_models=bad_models)


# --------------------------------------------------------- operational validity

def test_unobservable_frames_are_never_reported_normal():
    tr, te, _ = make_world(SEED + 6, n_test=320)
    M = fit_models(tr)
    X = te.copy()
    X[40:43] = np.nan
    X[150] = np.inf
    X[200, 0] = np.nan
    eng = new_engine(M)
    outs, s = [], 0
    while s < len(X):
        outs.append(eng.process_chunk(X[s:s + 32]))
        s += 32
    obs = cat(outs, 'observable_mask')
    norm = cat(outs, 'normal_confirmed_mask')
    hold = cat(outs, 'hold_mask')
    assert int((~obs).sum()) == 5
    assert not np.any(norm & ~obs)
    assert not np.any(norm & hold)


def test_duplicate_and_out_of_order_frames_are_rejected_not_absorbed():
    tr, te, _ = make_world(SEED + 7, n_test=256)
    M = fit_models(tr)
    eng = new_engine(M)
    eng.process_chunk(te[:64], frame_ids=np.arange(64),
                      timestamps=np.arange(64, dtype=float))
    dup = eng.process_chunk(te[32:96], frame_ids=np.arange(32, 96),
                            timestamps=np.arange(32, 96, dtype=float))
    assert 'REJECTED_DUPLICATE_INPUT' in set(dup.operational_status)
    assert not np.any(dup.normal_confirmed_mask & ~dup.observable_mask)
    rev = eng.process_chunk(te[96:160], frame_ids=np.arange(159, 95, -1),
                            timestamps=np.arange(159, 95, -1).astype(float))
    assert 'REJECTED_OUT_OF_ORDER' in set(rev.operational_status)
    assert not np.any(rev.normal_confirmed_mask & ~rev.observable_mask)


def test_rejected_frames_do_not_advance_detector_state():
    """A stream with unobservable rows must leave the same state behind as the
    same stream with those rows simply absent."""
    tr, te, _ = make_world(SEED + 8, n_test=384)
    M = fit_models(tr)
    X = te.copy()
    bad = np.array([70, 71, 200])
    X[bad] = np.nan
    keep = np.ones(len(X), dtype=bool)
    keep[bad] = False
    a_outs, s = [], 0
    ea = new_engine(M)
    while s < len(X):
        a_outs.append(ea.process_chunk(X[s:s + 32]))
        s += 32
    b_outs, s, Xc = [], 0, X[keep]
    eb = new_engine(M)
    while s < len(Xc):
        b_outs.append(eb.process_chunk(Xc[s:s + 32]))
        s += 32
    for f in ('stage1_ratio', 'realtime_ratio', 'realtime_flagged',
              'frozen_cumulative_ledger'):
        a = cat(a_outs, f)[keep]
        b = cat(b_outs, f)
        m = min(len(a), len(b))
        assert np.allclose(a[:m].astype(float), b[:m].astype(float),
                           rtol=0.0, atol=1e-12, equal_nan=True), f


def test_communication_loss_is_recorded_not_filled_in():
    tr, te, _ = make_world(SEED + 9, n_test=256)
    M = fit_models(tr)
    eng = new_engine(M, expected_sampling_interval=1.0)
    eng.process_chunk(te[:128], frame_ids=np.arange(128),
                      timestamps=np.arange(128, dtype=float))
    ev = eng.notify_comm_loss(400.0, reason='heartbeat_timeout')
    assert ev['is_observable'] is False
    assert ev['normal_confirmed'] is False
    assert ev['outage_duration'] > 0
    after = eng.process_chunk(te[128:160], frame_ids=np.arange(128, 160),
                              timestamps=np.arange(500, 532, dtype=float))
    assert not np.any(after.normal_confirmed_mask & ~after.observable_mask)


# --------------------------------------------------------------- state memory

def test_state_memory_is_bounded_not_growing_with_series_length():
    """Measured over 1.05M frames: the end-to-end dynamic state does not trend,
    it oscillates with the live episode population inside a fixed band (975-1226
    KB), while process RSS stays flat. The honest statistic is the OLS slope
    over the whole run and the peak-to-peak band, NOT first-minus-last, which
    for an oscillating quantity reports whatever the run's stopping point
    happens to be. See tests/gate2/experiments/v52_state_bound.py.
    """
    tr, _, _ = make_world(SEED + 10, n_test=16)
    M = fit_models(tr)
    rng = np.random.default_rng(1234)
    eng = new_engine(M)
    frames, sizes, t = [], [], 0
    for k in range(60):
        X = rng.normal(size=(500, tr.shape[1]))
        if k % 7 == 3:
            X[:, 2] += 4.0
        eng.process_chunk(X)
        t += 500
        if k >= 20:
            frames.append(t)
            sizes.append(eng.state_memory_bytes())
    x = np.asarray(frames, dtype=float)
    y = np.asarray(sizes, dtype=float)
    xm = x.mean()
    sxx = float(((x - xm) ** 2).sum())
    slope = float(((x - xm) * (y - y.mean())).sum() / sxx)
    resid = y - (y.mean() + slope * (x - xm))
    se = float(np.sqrt((resid ** 2).sum() / max(1, len(x) - 2) / sxx))
    # no detectable growth with series length, and a bounded band
    assert se == 0.0 or abs(slope / se) < 4.0, (slope * 1e5, se * 1e5)
    assert y.max() - y.min() < 4 * 1024 * 1024, int(y.max() - y.min())
    assert y.min() <= y[-1] <= y.max()


def test_extra_audit_budget_holds_at_every_prefix():
    """The extra bucket's own spend (`extra_audit_evaluated_mask`), not the
    combined audit mask -- the combined mask also counts base-scout audits and
    overstates the spend, which is the error made in the V5 confirmation.
    """
    tr, _, _ = make_world(SEED + 11, n_test=16)
    M = fit_models(tr)
    rng = np.random.default_rng(99)
    eng = new_engine(M, extra=EXTRA_BUDGET)
    for _ in range(40):
        eng.process_chunk(rng.normal(size=(500, tr.shape[1])))
        T = eng.cusum.cumulative_valid_frames
        if T > 0:
            spent = eng.cusum.cumulative_extra_audit_fraction * T
            assert spent <= EXTRA_BUDGET * T + 1e-9, (T, spent)
