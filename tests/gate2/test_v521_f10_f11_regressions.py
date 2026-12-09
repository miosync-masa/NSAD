"""Independent counterexample regression tests for NSAD V5.2.1 pre-production fixes (F10 & F11).

Scope:
  1. F10 (Chunk-boundary independence of retrospective re-analysis):
     - Decouples input chunk length from the internal `RETRO_MATURATION_LAG = 56` commit clock.
     - Proves `retrospective_v51_*` episode segmentation and notification decisions are
       invariant across chunk sizes `< 56`, `== 56`, `> 56`, `== 128 (RETRO_CAP)`, `> 128`,
       random chunking, anomaly-aligned cuts, mid-stream checkpoint restarts, and exploratory SMD.
     - Proves real-time observation arrays and real-time notification outputs remain unchanged.
  2. F11 (Checkpoint & model / calibration / observation-config / feature-order identity):
     - Stores canonical SHA256 fingerprints over fitted models, empirical calibration state,
       observation settings, and feature count/order, rejecting any mismatch on restore via
       `CheckpointIdentityError(ValueError)` before mutating engine state.
     - Preserves the explicit trust-boundary distinction between accidental corruption /
       operational mismatch detection via SHA256 and cryptographic authenticity.
"""

from __future__ import annotations

import copy
import hashlib
import os
import pathlib
import pickle
import subprocess
import sys
import tempfile

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lambda3_detector.gate2 import (  # noqa: E402
    CHECKPOINT_FORMAT_VERSION,
    IDENTITY_SCHEMA_VERSION,
    CheckpointIdentityError,
    NSADStreamingEngine,
)
from tests.gate2.experiments._v52_fixture import (  # noqa: E402
    EXTRA_BUDGET,
    RT_FIELDS_ALL,
    WAKEUP,
    _triage_sets,
    cat,
    chunk_schedule,
    compare,
    fit_models,
    make_world,
    new_engine,
    realtime_sets,
    run_streaming,
    v51_oracle,
)

SEED = 20261207


@pytest.fixture(scope='module')
def f10_world():
    tr, te, truth = make_world(SEED, n_test=900)
    M = fit_models(tr)
    ora = v51_oracle(M, te)
    return {'M': M, 'tr': tr, 'te': te, 'truth': truth, 'ora': ora}


# ---------------------------------------------------------------------------
# F10 Counterexample Regressions
# ---------------------------------------------------------------------------


def test_f10_counterexample_all_chunk_schedules_match_v51_batch_oracle(f10_world):
    """Counterexample from PR #33: chunk lengths >= 56 (e.g. 112) and >= 128
    (128, 333, 500, 900) previously mutated or evicted retrospective ring slots
    before maturation drain. All schedules must now match the V5.1 batch oracle."""
    M, te, truth, ora = (
        f10_world['M'],
        f10_world['te'],
        f10_world['truth'],
        f10_world['ora'],
    )
    schedules = (
        'one',
        'fixed7',
        'fixed16',
        'fixed55',
        'fixed56',
        'fixed57',
        'fixed64',
        'fixed111',
        'fixed112',
        'fixed113',
        'fixed127',
        'fixed128',
        'fixed129',
        'fixed333',
        'fixed500',
        'fixed900',
        'random1',
        'random2',
        'boundary_in_every_anomaly',
    )
    failures = {}
    for name in schedules:
        eng, outs, _ = run_streaming(M, te, chunk_schedule(name, len(te), truth))
        rep = compare(outs, ora, flush_out=eng.flush())
        if not rep['equivalent']:
            failures[name] = rep
    assert not failures, failures


def test_f10_strict_maturation_lag_56_commit_clock_is_chunk_independent(f10_world):
    """Internal retrospective maturation progress `lifecycle_retro_v51._next_t`
    and pending queue depth must depend ONLY on total valid frames ingested `V`,
    strictly enforcing `RETRO_MATURATION_LAG = 56` regardless of chunk boundaries."""
    M, te = f10_world['M'], f10_world['te']
    lag = NSADStreamingEngine.RETRO_MATURATION_LAG
    assert lag == 56

    # Check before lag (V = 55), exact lag boundary (V = 56, 57), and past RETRO_CAP (V = 420)
    for partition in (
        [55, 1, 1, 363],
        [1] * 60 + [180, 180],
        [420],
        [128, 128, 164],
        [333, 87],
    ):
        eng = new_engine(M)
        ingested = 0
        for k in partition:
            out = eng.process_chunk(te[ingested : ingested + k])
            ingested += k
            expected_matured = max(0, ingested - lag)
            expected_queued = min(ingested, lag)
            assert len(eng._retro_maturation_queue) == expected_queued, (partition, ingested)
            assert eng.lifecycle_retro_v51._next_t == expected_matured, (partition, ingested)
            # No retrospective episode/decision emitted before flush can reference frames > ingested - lag - 1
            for rec in out.retrospective_v51_episodes:
                assert int(rec.end_frame) <= ingested - lag - 1, (partition, ingested, rec)
            for dec in out.retrospective_v51_decisions:
                if dec.notification_frame is not None:
                    assert int(dec.notification_frame) <= ingested - lag - 1, (
                        partition,
                        ingested,
                        dec,
                    )


def test_f10_large_chunk_checkpoint_restart_preserves_retrospective_and_realtime(f10_world):
    """Mid-stream checkpoint save/restore between large chunks (333 -> restart -> 257 -> 310)
    must preserve exact retrospective V5.1 equivalence and exact real-time outputs."""
    M, te, ora = f10_world['M'], f10_world['te'], f10_world['ora']
    eng1 = new_engine(M)
    o1 = eng1.process_chunk(te[:333])
    with tempfile.TemporaryDirectory() as td:
        ck = pathlib.Path(td) / 'mid_large_chunk.pkl'
        eng1.save_checkpoint(ck, include_fitted_models=False)
        eng2 = NSADStreamingEngine.load_checkpoint(
            ck, fitted_models=(M['g1'], M['ts'], M['sp'])
        )
    o2 = eng2.process_chunk(te[333:590])
    o3 = eng2.process_chunk(te[590:900])
    fl = eng2.flush()

    outs_split = [o1, o2, o3]
    rep = compare(outs_split, ora, flush_out=fl)
    assert rep['equivalent'], rep

    # Compare real-time arrays and real-time episode/decision sets against uninterrupted [333, 257, 310]
    eng_ref, outs_ref, _ = run_streaming(M, te, [333, 257, 310])
    fl_ref = eng_ref.flush()
    for f in RT_FIELDS_ALL:
        assert np.array_equal(cat(outs_split, f), cat(outs_ref, f)), f
    assert realtime_sets(outs_split, fl) == realtime_sets(outs_ref, fl_ref)
    assert _triage_sets(outs_split, fl) == _triage_sets(outs_ref, fl_ref)


def test_realtime_outputs_and_notifications_are_bit_identical_to_v52_frozen_single_rows(f10_world):
    """Strict non-regression proof: V5.2.1 produces bit-for-bit identical real-time
    observation arrays (`RT_FIELDS_ALL`), real-time episode diagnoses, and real-time
    emitted notifications compared to frozen V5.2 (`v5.2-frozen` / `44ad3bf`)."""
    cp = subprocess.run(
        ['git', 'show', 'v5.2-frozen:lambda3_detector/gate2/streaming_engine.py'],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    if cp.returncode != 0:
        pytest.fail('v5.2-frozen oracle is required')

    import importlib.util
    import types

    mod_name = 'lambda3_detector.gate2._v52_frozen_ref_engine'
    spec = importlib.util.spec_from_loader(mod_name, loader=None)
    v52_mod = types.ModuleType(mod_name)
    v52_mod.__file__ = str(ROOT / 'lambda3_detector/gate2/streaming_engine.py')
    v52_mod.__package__ = 'lambda3_detector.gate2'
    v52_mod.__spec__ = spec
    sys.modules[mod_name] = v52_mod
    try:
        exec(compile(cp.stdout, v52_mod.__file__, 'exec'), v52_mod.__dict__)
        FrozenV52Engine = v52_mod.NSADStreamingEngine

        M, te, truth = f10_world['M'], f10_world['te'], f10_world['truth']
        for sched in ('fixed64', 'fixed128', 'fixed333'):
            lengths = chunk_schedule(sched, len(te), truth)
            eng_new, outs_new, dl_new = run_streaming(M, te, lengths)
            fl_new = eng_new.flush()

            eng_old = FrozenV52Engine(
                M['g1'],
                M['ts'],
                M['sp'],
                wakeup_mode=WAKEUP,
                extra_silent_audit_budget=EXTRA_BUDGET,
                gate2_mu=M['mu'],
                gate2_sd=M['sd'],
                cusum_lookback_X=M['Ztr'][-64:],
                cusum_lookback_regimes=M['tr_reg'][-64:],
                ring_lookback_X=M['Ztr'][-512:],
                ring_lookback_regimes=M['tr_reg'][-512:],
            )
            _, outs_old, dl_old = run_streaming(M, te, [1] * len(te), engine=eng_old)
            fl_old = eng_old.flush()

            for f in RT_FIELDS_ALL:
                a_new = cat(outs_new, f)
                a_old = cat(outs_old, f)
                assert (a_new.dtype, a_new.shape, a_new.tobytes()) == (
                    a_old.dtype, a_old.shape, a_old.tobytes()
                ), (sched, f)
            # Delivery is observable only at a chunk boundary. Map the old
            # single-row delivery to its enclosing candidate chunk.
            ends = np.cumsum(lengths)
            for delivery in dl_old:
                end = int(ends[np.searchsorted(ends, delivery["delivered_after_frames_ingested"])])
                delivery.update(delivered_after_frames_ingested=end, delivery_last_index=end - 1)
            assert dl_new == dl_old, sched
            assert realtime_sets(outs_new, fl_new) == realtime_sets(outs_old, fl_old), sched
    finally:
        sys.modules.pop(mod_name, None)


def test_f10_exploratory_smd_machine_fixed64_vs_fixed500_retrospective_equivalence():
    """Real-data counterexample on exploratory machine-1-4 (first 8000 test frames):
    `fixed64`, `fixed500` (> RETRO_MATURATION_LAG=56 and > RETRO_CAP=128), and the
    V5.1 batch oracle must produce identical retrospective episodes and notification
    decisions without touching any confirmation machines."""
    from tests.gate2.experiments._v52_fixture import (
        FLOAT_ATOL,
        FLOAT_RTOL,
        GATE1_EXACT,
        GATE1_FIELDS,
        GATE2_EXACT,
        GATE2_FLOAT,
    )

    smd_dir = ROOT / 'SMD' if (ROOT / 'SMD' / 'train').exists() else ROOT / 'ServerMachineDataset'
    tr_p = smd_dir / 'train' / 'machine-1-4.txt'
    te_p = smd_dir / 'test' / 'machine-1-4.txt'
    if not (tr_p.exists() and te_p.exists()):
        pytest.skip('Exploratory SMD machine-1-4 dataset not present locally')

    tr_full = np.loadtxt(tr_p, delimiter=',', dtype=np.float64)
    tr = np.vstack(
        [tr_full[0:1200], tr_full[8000:9200], tr_full[16000:17200], tr_full[22000:23200]]
    )
    te = np.loadtxt(te_p, delimiter=',', dtype=np.float64)[16000:18800]
    M = fit_models(tr)
    ora = v51_oracle(M, te)
    pred, oc = ora['pred'], ora['oc']

    eng64, outs64, _ = run_streaming(M, te, chunk_schedule('fixed64', len(te)))
    fl64 = eng64.flush()
    eng500, outs500, _ = run_streaming(M, te, chunk_schedule('fixed500', len(te)))
    fl500 = eng500.flush()

    for label, outs, fl in (('fixed64', outs64, fl64), ('fixed500', outs500, fl500)):
        for sf, bf in GATE1_FIELDS:
            assert np.allclose(
                cat(outs, sf), np.asarray(pred[bf], dtype=float),
                rtol=FLOAT_RTOL, atol=FLOAT_ATOL, equal_nan=True,
            ), (label, sf)
        for sf, bf in GATE1_EXACT:
            assert np.array_equal(cat(outs, sf), np.asarray(pred[bf]).astype(cat(outs, sf).dtype)), (label, sf)
        for sn in pred['per_scorer']:
            a = np.concatenate([np.asarray(o.gate1_per_scorer[sn]) for o in outs])
            b = np.asarray(pred['per_scorer'][sn], dtype=float)
            # Quantized flat SMD intervals have near-zero variance (~1e-16) in JumpScorer denominator
            tol = 1e-7 if sn == 'StreamingJumpScorer' else FLOAT_ATOL
            assert np.allclose(a, b, rtol=tol, atol=tol, equal_nan=True), (label, sn)
        for f in GATE2_FLOAT:
            assert np.allclose(
                cat(outs, f), np.asarray(getattr(oc, f), dtype=float),
                rtol=FLOAT_RTOL, atol=FLOAT_ATOL, equal_nan=True,
            ), (label, f)
        for sf, bf in GATE2_EXACT:
            assert np.array_equal(cat(outs, sf), np.asarray(getattr(oc, bf)).astype(cat(outs, sf).dtype)), (label, sf)

        rep = compare(outs, ora, flush_out=fl)
        assert rep['episodes_only_streaming'] == [], (label, rep)
        assert rep['episodes_only_batch'] == [], (label, rep)
        assert rep['decisions_only_streaming'] == [], (label, rep)
        assert rep['decisions_only_batch'] == [], (label, rep)

    s_eps64, s_dec64 = _triage_sets(outs64, fl64)
    s_eps500, s_dec500 = _triage_sets(outs500, fl500)
    assert len(s_eps64) >= 2, len(s_eps64)
    assert s_eps64 == s_eps500
    assert s_dec64 == s_dec500
    assert realtime_sets(outs64, fl64) == realtime_sets(outs500, fl500)


# ---------------------------------------------------------------------------
# F11 Counterexample Regressions
# ---------------------------------------------------------------------------


def test_f11_counterexample_rejects_model_swap_atomically():
    """Restoring state against any swapped Gate 1, CUSUM, or Spatial model of the
    same dimensionality `d` must raise `CheckpointIdentityError` without mutating
    the target engine's existing live state."""
    tr1, te1, _ = make_world(SEED + 101, d=12, n_test=160)
    tr2, _, _ = make_world(SEED + 102, d=12, n_test=32)
    M1 = fit_models(tr1)
    M2 = fit_models(tr2)

    eng_src = new_engine(M1)
    eng_src.process_chunk(te1[:96])
    st_src = eng_src.get_state_dict()
    assert st_src['identity_fingerprint']['schema_version'] == IDENTITY_SCHEMA_VERSION

    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        ck_slim = tmp / 'slim.pkl'
        ck_full = tmp / 'full.pkl'
        eng_src.save_checkpoint(ck_slim, include_fitted_models=False)
        eng_src.save_checkpoint(ck_full, include_fitted_models=True)

        for bad_tuple, tag in (
            ((M2['g1'], M1['ts'], M1['sp']), 'gate1_model'),
            ((M1['g1'], M2['ts'], M1['sp']), 'cusum_model'),
            ((M1['g1'], M1['ts'], M2['sp']), 'spatial_model'),
        ):
            # 1. Slim checkpoint (`include_fitted_models=False`)
            with pytest.raises(CheckpointIdentityError, match=tag):
                NSADStreamingEngine.load_checkpoint(ck_slim, fitted_models=bad_tuple)

            # 2. Self-contained checkpoint (`include_fitted_models=True`) when caller passes explicit models
            with pytest.raises(CheckpointIdentityError, match=tag):
                NSADStreamingEngine.load_checkpoint(ck_full, fitted_models=bad_tuple)

            # 3. `load_state_dict` onto an existing live engine must reject atomically without mutating state
            live_other = NSADStreamingEngine(
                bad_tuple[0],
                bad_tuple[1],
                bad_tuple[2],
                wakeup_mode=WAKEUP,
                extra_silent_audit_budget=EXTRA_BUDGET,
                gate2_mu=M1['mu'] if tag != 'gate1_model' else M2['mu'],
                gate2_sd=M1['sd'] if tag != 'gate1_model' else M2['sd'],
                cusum_lookback_X=M1['Ztr'][-64:],
                cusum_lookback_regimes=M1['tr_reg'][-64:],
                ring_lookback_X=M1['Ztr'][-512:],
                ring_lookback_regimes=M1['tr_reg'][-512:],
            )
            live_other.process_chunk(te1[:16])
            frames_before = live_other.cusum.cumulative_valid_frames
            with pytest.raises(CheckpointIdentityError, match=tag):
                live_other.load_state_dict(st_src)
            assert live_other.cusum.cumulative_valid_frames == frames_before


def test_f11_counterexample_rejects_single_calibration_parameter_drift():
    """Even when model architecture and matrices are identical, perturbing a single
    calibrated threshold or reference scale must be rejected with `calibration_state`."""
    tr, te, _ = make_world(SEED + 103, d=10, n_test=128)
    M = fit_models(tr)
    eng = new_engine(M)
    eng.process_chunk(te[:64])

    with tempfile.TemporaryDirectory() as td:
        ck = pathlib.Path(td) / 'cal.pkl'
        eng.save_checkpoint(ck, include_fitted_models=False)

        # (a) Gate 1 regime threshold perturbed by 1e-4
        g1_bad = copy.deepcopy(M['g1'])
        k0 = next(iter(g1_bad.det.thresholds_per_regime))
        s0 = next(iter(g1_bad.det.thresholds_per_regime[k0]))
        g1_bad.det.thresholds_per_regime[k0][s0] += 1e-4
        with pytest.raises(CheckpointIdentityError, match='calibration_state'):
            NSADStreamingEngine.load_checkpoint(
                ck, fitted_models=(g1_bad, M['ts'], M['sp'])
            )

        # (b) CUSUM Stage-2 threshold perturbed by 1e-4
        ts_bad = copy.deepcopy(M['ts'])
        ts_bad.stage2_whitened.global_threshold += 1e-4
        with pytest.raises(CheckpointIdentityError, match='calibration_state'):
            NSADStreamingEngine.load_checkpoint(
                ck, fitted_models=(M['g1'], ts_bad, M['sp'])
            )

        # (c) SpatialMomentDiagnosis calibrated Path-A scale perturbed by 1e-4
        sp_bad = copy.deepcopy(M['sp'])
        ak = next(iter(sp_bad._a_scale))
        sp_bad._a_scale[ak] += 1e-4
        with pytest.raises(CheckpointIdentityError, match='calibration_state'):
            NSADStreamingEngine.load_checkpoint(
                ck, fitted_models=(M['g1'], M['ts'], sp_bad)
            )


def test_f11_counterexample_rejects_observation_config_mismatch():
    """Mismatched observation configuration (budget, wakeup_mode, sampling interval,
    hold frames, or Gate-2 standardization) must be rejected on restore."""
    tr, te, _ = make_world(SEED + 104, d=10, n_test=128)
    M = fit_models(tr)
    eng = new_engine(M, extra=0.02)
    eng.process_chunk(te[:64])
    st = eng.get_state_dict()

    # 1. `load_state_dict` onto engines configured with different observation settings
    for bad_kw in (
        {'extra': 0.05},
        {'wakeup': 'C_ewma_plus_frozen_accum'},
        {'expected_sampling_interval': 2.0},
        {'echo_hold_frames': 12},
        {'nonfire_exclude_gate1_binary': False},
    ):
        eng_bad = new_engine(M, **bad_kw)
        with pytest.raises(CheckpointIdentityError, match='observation_config'):
            eng_bad.load_state_dict(st)

    # 2. `load_checkpoint` with caller-asserted `expected_config`
    with tempfile.TemporaryDirectory() as td:
        ck = pathlib.Path(td) / 'cfg.pkl'
        eng.save_checkpoint(ck, include_fitted_models=True)
        with pytest.raises(CheckpointIdentityError, match='observation_config'):
            NSADStreamingEngine.load_checkpoint(
                ck, expected_config={'extra_silent_audit_budget': 0.05}
            )
        with pytest.raises(CheckpointIdentityError, match='observation_config'):
            NSADStreamingEngine.load_checkpoint(
                ck, expected_config={'gate2_mu': M['mu'] + 0.01}
            )
        with pytest.raises(CheckpointIdentityError, match='Unknown expected_config keys'):
            NSADStreamingEngine.load_checkpoint(
                ck, expected_config={'nonexistent_setting': 123}
            )
        # Matching expected_config succeeds cleanly
        ok = NSADStreamingEngine.load_checkpoint(
            ck, expected_config={'extra_silent_audit_budget': 0.02, 'wakeup_mode': WAKEUP}
        )
        assert ok.cusum.cumulative_valid_frames == 64


def test_f11_counterexample_rejects_feature_order_permutation_and_feature_count_change():
    """Feature-order permutations (both named sensor order swaps and unnamed column
    permutations) and feature-count changes must fail explicitly via `CheckpointIdentityError`."""
    d = 10
    names = tuple(f'sensor_{j:02d}' for j in range(d))
    swapped_names = (names[1], names[0]) + names[2:]

    tr, te, _ = make_world(SEED + 105, d=d, n_test=128)
    M = fit_models(tr)
    eng = new_engine(M, feature_names=names)
    eng.process_chunk(te[:64])

    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        ck_full = tmp / 'named_full.pkl'
        ck_slim = tmp / 'named_slim.pkl'
        eng.save_checkpoint(ck_full, include_fitted_models=True)
        eng.save_checkpoint(ck_slim, include_fitted_models=False)

        # (a) Swapped feature_names with identical numeric matrices -> rejected as feature_order mismatch
        with pytest.raises(CheckpointIdentityError, match='feature_order'):
            NSADStreamingEngine.load_checkpoint(
                ck_full, expected_feature_names=swapped_names
            )
        with pytest.raises(CheckpointIdentityError, match='feature_order'):
            NSADStreamingEngine.load_checkpoint(
                ck_slim,
                fitted_models=(M['g1'], M['ts'], M['sp']),
                expected_feature_names=swapped_names,
            )
        eng_swapped = new_engine(M, feature_names=swapped_names)
        with pytest.raises(CheckpointIdentityError, match='feature_order'):
            eng_swapped.load_state_dict(eng.get_state_dict())

        # (b) Unnamed column permutation (`feature_names=None`, columns 0 and 1 permuted in training)
        eng_unnamed = new_engine(M)
        eng_unnamed.process_chunk(te[:64])
        ck_unnamed = tmp / 'unnamed_slim.pkl'
        eng_unnamed.save_checkpoint(ck_unnamed, include_fitted_models=False)

        perm = [1, 0] + list(range(2, d))
        M_perm = fit_models(tr[:, perm])
        with pytest.raises(CheckpointIdentityError, match='feature_order'):
            NSADStreamingEngine.load_checkpoint(
                ck_unnamed, fitted_models=(M_perm['g1'], M_perm['ts'], M_perm['sp'])
            )

        # (c) Feature count mismatch (`d = 10` checkpoint vs `d = 14` models) -> explicit feature_count error
        tr_wide, _, _ = make_world(SEED + 106, d=d + 4, n_test=16)
        M_wide = fit_models(tr_wide)
        with pytest.raises(CheckpointIdentityError, match='feature_count'):
            NSADStreamingEngine.load_checkpoint(
                ck_slim, fitted_models=(M_wide['g1'], M_wide['ts'], M_wide['sp'])
            )

        # Matching feature_names round-trips bit-identically
        restored = NSADStreamingEngine.load_checkpoint(
            ck_slim,
            fitted_models=(M['g1'], M['ts'], M['sp']),
            expected_feature_names=names,
        )
        assert restored.feature_names == names
        o_ref = eng.process_chunk(te[64:128])
        o_res = restored.process_chunk(te[64:128])
        for f in RT_FIELDS_ALL:
            assert np.array_equal(getattr(o_ref, f), getattr(o_res, f)), f


def test_f11_cross_process_hashseed_determinism_and_trust_boundary():
    """Identity fingerprints must be 100% deterministic across separate OS processes
    with different `PYTHONHASHSEED` values, while preserving the documented distinction
    between SHA256 corruption/identity checks and cryptographic authenticity."""
    tr, te, _ = make_world(SEED + 107, d=8, n_test=128)
    M = fit_models(tr)
    names = tuple(f'ch_{i}' for i in range(8))
    eng = new_engine(M, feature_names=names)
    eng.process_chunk(te[:64])
    fp_parent = eng.get_identity_fingerprint()

    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        ck = tmp / 'cross_proc.pkl'
        npy = tmp / 'tail.npy'
        out_p = tmp / 'child_res.pkl'
        eng.save_checkpoint(ck, include_fitted_models=True)
        np.save(npy, te[64:])

        child_code = (
            'import pathlib, pickle, sys, numpy as np\n'
            f'sys.path.insert(0, {str(ROOT)!r})\n'
            'from lambda3_detector.gate2 import NSADStreamingEngine\n'
            f'eng = NSADStreamingEngine.load_checkpoint({str(ck)!r}, expected_feature_names={list(names)!r})\n'
            f'tail = np.load({str(npy)!r})\n'
            'res = eng.process_chunk(tail)\n'
            f'pathlib.Path({str(out_p)!r}).write_bytes(pickle.dumps((eng.get_identity_fingerprint(), res.realtime_ratio, res.gate1_score)))\n'
        )
        env = dict(os.environ, PYTHONHASHSEED='987654321')
        cp = subprocess.run(
            [sys.executable, '-c', child_code],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert cp.returncode == 0, cp.stderr
        fp_child, child_rt, child_g1 = pickle.loads(out_p.read_bytes())
        assert fp_child == fp_parent

        ref_out = eng.process_chunk(te[64:])
        assert np.array_equal(child_rt, ref_out.realtime_ratio)
        assert np.array_equal(child_g1, ref_out.gate1_score)

        # Accidental 1-bit storage corruption is detected via outer SHA256
        env_dict = pickle.loads(ck.read_bytes())
        corrupted_bytes = bytearray(env_dict['payload_bytes'])
        corrupted_bytes[len(corrupted_bytes) // 3] ^= 0x01
        bad_ck = tmp / 'corrupted.pkl'
        bad_ck.write_bytes(
            pickle.dumps({**env_dict, 'payload_bytes': bytes(corrupted_bytes)})
        )
        with pytest.raises(ValueError, match='Checkpoint SHA256 mismatch'):
            NSADStreamingEngine.load_checkpoint(bad_ck)
