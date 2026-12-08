"""Independent regression tests for F10 and F11, written by the QA arm.

These are deliberately separate from tests/gate2/test_v521_f10_f11_regressions.py,
which the development arm wrote alongside the fix. A test written by the author
of a fix cannot establish that the fix works, so these encode the counter-examples
from PR #33 and the pre-registration's pass conditions independently.

Kept small enough to run in the ordinary suite; the full 38-schedule sweep, the
fault matrix and the six-region mutation matrix live in
tests/gate2/experiments/v521_f10_audit.py, v521_f10_faults.py and
v521_f11_identity.py, with their results in the matching JSON files.
"""

from __future__ import annotations

import copy
import pathlib
import pickle
import tempfile

import numpy as np
import pytest

from tests.gate2.experiments._v52_fixture import (
    EXTRA_BUDGET, RT_FIELDS_ALL, WAKEUP, cat, compare, fit_models, make_world,
    new_engine, v51_oracle,
)
from tests.gate2.experiments._v521_fixture import (
    RETRO_CAP, RETRO_LAG, V51_FROZEN_MODULES, V521_STREAMING_DIGEST,
    assert_v521_pinned, run_tracked,
)
from lambda3_detector.gate2.streaming_engine import (
    CHECKPOINT_FORMAT_VERSION, CheckpointIdentityError, NSADStreamingEngine,
)


@pytest.fixture(scope='module')
def world():
    tr, te, truth = make_world(521, d=12, n_train=2500, n_test=900)
    return fit_models(tr), te, truth


def _lengths(n, k):
    out, s = [], 0
    while s < n:
        out.append(min(k, n - s))
        s += k
    return out


def _keys(tracked):
    return sorted(tracked['episodes']), sorted(tracked['decisions'])


# --------------------------------------------------------------- pinning

def test_pinned_artefacts():
    """The V5.1 mathematical core must still be byte-identical, and the engine
    must be the commit this QA was pre-registered against."""
    got = assert_v521_pinned()
    assert got['lambda3_detector/gate2/streaming_engine.py'] == V521_STREAMING_DIGEST
    for path, digest in V51_FROZEN_MODULES.items():
        assert got[path] == digest, path


def test_maturation_lag_constant_is_sane():
    assert 0 <= RETRO_LAG < RETRO_CAP
    assert NSADStreamingEngine.RETRO_MATURATION_LAG == RETRO_LAG


# --------------------------------------------------------------- F10

@pytest.mark.parametrize('k', [1, 7, 55, 56, 57, 64, 112, 127, 128, 129, 333, 900])
def test_f10_retrospective_channel_is_chunk_independent(world, k):
    """PR #33's counter-examples: 112, 128, 333 and 900 diverged from the V5.1
    batch oracle under V5.2. Every schedule must now reproduce it."""
    M, te, _ = world
    ora = v51_oracle(M, te)
    tracked = run_tracked(M, te, _lengths(len(te), k))
    rep = compare(tracked['outs'], ora, flush_out=tracked['flush'])
    assert rep['equivalent'], rep


def test_f10_release_never_precedes_maturation(world):
    """No retrospective item may be released before its own last frame has
    matured on the engine's valid clock."""
    M, te, _ = world
    for k in (1, 16, 64, 500):
        tracked = run_tracked(M, te, _lengths(len(te), k))
        for kind in ('episodes', 'decisions'):
            for key, info in tracked[kind].items():
                if info['released_by'] == 'flush':
                    continue
                assert info['valid_at_release'] - 1 >= info['end_frame'] + RETRO_LAG, (
                    f'{kind} {key} released too early')


def test_f10_random_chunking_matches_fixed_chunking(world):
    """Chunk invariance in its own right, with no oracle involved."""
    M, te, _ = world
    base = _keys(run_tracked(M, te, _lengths(len(te), 64)))
    rng = np.random.default_rng(521_777)
    for _ in range(3):
        lens, s = [], 0
        while s < len(te):
            kk = int(min(rng.integers(1, 400), len(te) - s))
            lens.append(kk)
            s += kk
        assert _keys(run_tracked(M, te, lens)) == base


def test_f10_ring_eviction_guard_does_not_fire_on_a_legitimate_stream(world):
    """V5.2 substituted an implicit zero for an evicted retrospective frame;
    V5.2.1 raises instead. The raise must never fire on a legitimate stream --
    a crash in place of a wrong answer is still a release blocker."""
    M, te, _ = world
    for k in (1, 64, 900):
        run_tracked(M, te, _lengths(len(te), k))      # must not raise


def test_f10_realtime_channel_is_chunk_invariant(world):
    """The horizon-0 channel was already chunk-invariant in V5.2 and must stay so."""
    M, te, _ = world
    ref = None
    for k in (1, 16, 64, 333):
        outs = []
        eng = new_engine(M, extra=EXTRA_BUDGET, wakeup=WAKEUP)
        s = 0
        while s < len(te):
            kk = min(k, len(te) - s)
            outs.append(eng.process_chunk(te[s:s + kk]))
            s += kk
        eng.flush()
        fp = {f: cat(outs, f).tobytes() for f in RT_FIELDS_ALL
              if f != 'gate1_severity_margin'}
        if ref is None:
            ref = fp
        else:
            assert fp == ref, f'real-time channel moved at chunk {k}'


# --------------------------------------------------------------- F11

@pytest.fixture(scope='module')
def checkpoint(world):
    M, te, _ = world
    names = [f'sensor_{i:02d}' for i in range(12)]
    eng = new_engine(M, extra=EXTRA_BUDGET, wakeup=WAKEUP, feature_names=names)
    eng.process_chunk(te[:400])
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / 'ck.pkl'
        eng.save_checkpoint(str(p))
        yield eng, p.read_bytes(), names


def _write(raw, td):
    p = pathlib.Path(td) / 'ck.pkl'
    p.write_bytes(raw)
    return p


def test_f11_honest_restore_is_accepted(checkpoint):
    eng, raw, _ = checkpoint
    with tempfile.TemporaryDirectory() as td:
        back = NSADStreamingEngine.load_checkpoint(_write(raw, td))
    assert back.get_identity_fingerprint() == eng.get_identity_fingerprint()


def test_f11_fingerprint_has_all_six_regions(checkpoint):
    eng, _, _ = checkpoint
    fp = eng.get_identity_fingerprint()
    for key in ('gate1_model_sha256', 'cusum_model_sha256', 'spatial_model_sha256',
                'calibration_state_sha256', 'observation_config_sha256',
                'feature_order_sha256', 'composite_sha256'):
        assert isinstance(fp[key], str) and len(fp[key]) == 64, key


@pytest.mark.parametrize('which', ['g1', 'ts', 'sp'])
def test_f11_a_different_model_of_the_same_dimension_is_rejected(checkpoint, which):
    _, raw, _ = checkpoint
    tr2, _, _ = make_world(9521, d=12, n_train=2500, n_test=900)
    M2 = fit_models(tr2)
    tr1, _, _ = make_world(521, d=12, n_train=2500, n_test=900)
    M1 = fit_models(tr1)
    models = {k: M1[k] for k in ('g1', 'ts', 'sp')}
    models[which] = M2[which]
    with tempfile.TemporaryDirectory() as td:
        with pytest.raises(CheckpointIdentityError):
            NSADStreamingEngine.load_checkpoint(
                _write(raw, td),
                fitted_models=(models['g1'], models['ts'], models['sp']))


def test_f11_a_one_ulp_calibration_change_is_rejected(checkpoint, world):
    """A threshold moved by a single ULP is still a different calibration."""
    M, _, _ = world
    _, raw, _ = checkpoint
    ts = copy.deepcopy(M['ts'])
    ts.global_wakeup_threshold = float(
        np.nextafter(np.float64(ts.global_wakeup_threshold), np.float64(np.inf)))
    with tempfile.TemporaryDirectory() as td:
        with pytest.raises(CheckpointIdentityError):
            NSADStreamingEngine.load_checkpoint(
                _write(raw, td), fitted_models=(M['g1'], ts, M['sp']))


@pytest.mark.parametrize('cfg', [
    {'extra_silent_audit_budget': 0.05},
    {'wakeup_mode': 'A_always_on'},
])
def test_f11_an_observation_config_change_is_rejected(checkpoint, cfg):
    _, raw, _ = checkpoint
    with tempfile.TemporaryDirectory() as td:
        with pytest.raises(CheckpointIdentityError):
            NSADStreamingEngine.load_checkpoint(_write(raw, td), expected_config=cfg)


def test_f11_a_feature_permutation_is_rejected(checkpoint):
    _, raw, names = checkpoint
    swapped = list(names)
    swapped[0], swapped[1] = swapped[1], swapped[0]
    with tempfile.TemporaryDirectory() as td:
        with pytest.raises(CheckpointIdentityError):
            NSADStreamingEngine.load_checkpoint(_write(raw, td),
                                                expected_feature_names=swapped)


def test_f11_a_different_feature_count_is_rejected(checkpoint):
    _, raw, _ = checkpoint
    tr3, _, _ = make_world(521, d=14, n_train=2500, n_test=900)
    M3 = fit_models(tr3)
    with tempfile.TemporaryDirectory() as td:
        with pytest.raises(CheckpointIdentityError) as exc:
            NSADStreamingEngine.load_checkpoint(
                _write(raw, td), fitted_models=(M3['g1'], M3['ts'], M3['sp']))
    assert 'feature_count' in str(exc.value)


def test_f11_rejection_leaves_the_live_engine_untouched(checkpoint):
    """A refused load_state_dict must not half-apply."""
    _, raw, _ = checkpoint
    with tempfile.TemporaryDirectory() as td:
        eng = NSADStreamingEngine.load_checkpoint(_write(raw, td))
    before = pickle.dumps(eng.get_state_dict(), protocol=pickle.HIGHEST_PROTOCOL)
    before_fp = eng.get_identity_fingerprint()
    bad = dict(eng.get_state_dict())
    fp = dict(bad['identity_fingerprint'])
    fp['cusum_model_sha256'] = '0' * 64
    fp['composite_sha256'] = '0' * 64
    bad['identity_fingerprint'] = fp
    with pytest.raises(CheckpointIdentityError):
        eng.load_state_dict(bad)
    assert pickle.dumps(eng.get_state_dict(),
                        protocol=pickle.HIGHEST_PROTOCOL) == before
    assert eng.get_identity_fingerprint() == before_fp


def test_f11_a_checkpoint_without_a_fingerprint_is_rejected(checkpoint):
    """A V5.2-era state dict carries no identity fingerprint and must not be
    restored on the strength of the format version alone."""
    import hashlib
    _, raw, _ = checkpoint
    env = pickle.loads(raw)
    payload = pickle.loads(env['payload_bytes'])
    st = dict(payload['state'])
    st.pop('identity_fingerprint', None)
    payload['state'] = st
    rb = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    newenv = pickle.dumps({'format_version': CHECKPOINT_FORMAT_VERSION,
                           'sha256': hashlib.sha256(rb).hexdigest(),
                           'payload_bytes': rb},
                          protocol=pickle.HIGHEST_PROTOCOL)
    with tempfile.TemporaryDirectory() as td:
        with pytest.raises(CheckpointIdentityError):
            NSADStreamingEngine.load_checkpoint(_write(newenv, td))


def test_f11_an_old_format_envelope_is_rejected(checkpoint):
    _, raw, _ = checkpoint
    env = dict(pickle.loads(raw))
    env['format_version'] = 'nsad_v5.2_stateful_streaming_v1'
    with tempfile.TemporaryDirectory() as td:
        with pytest.raises(ValueError):
            NSADStreamingEngine.load_checkpoint(
                _write(pickle.dumps(env, protocol=pickle.HIGHEST_PROTOCOL), td))


def test_f11_sha256_detects_corruption_but_not_forgery(checkpoint):
    """The documented trust boundary, asserted as it actually is: a flipped bit
    is caught; a writer who recomputes the digest is not. This test exists so
    the limit cannot be quietly lost, not because the limit is a defect."""
    import hashlib
    _, raw, _ = checkpoint
    env = pickle.loads(raw)
    rb = bytearray(env['payload_bytes'])
    rb[len(rb) // 2] ^= 0x01
    corrupt = dict(env)
    corrupt['payload_bytes'] = bytes(rb)
    with tempfile.TemporaryDirectory() as td:
        with pytest.raises(ValueError, match='SHA256'):
            NSADStreamingEngine.load_checkpoint(
                _write(pickle.dumps(corrupt, protocol=pickle.HIGHEST_PROTOCOL), td))
    forged = dict(corrupt)
    forged['sha256'] = hashlib.sha256(bytes(rb)).hexdigest()
    with tempfile.TemporaryDirectory() as td:
        p = _write(pickle.dumps(forged, protocol=pickle.HIGHEST_PROTOCOL), td)
        try:
            NSADStreamingEngine.load_checkpoint(p)
        except Exception as exc:                                  # noqa: BLE001
            # whatever happens, it must NOT be reported as a digest failure:
            # unkeyed SHA256 cannot distinguish this from an honest checkpoint
            assert 'SHA256 mismatch' not in str(exc)


def test_f11_feature_names_do_not_guarantee_correct_sensor_wiring(checkpoint, world):
    """Scope limit, asserted so the specification cannot overstate F11: with no
    feature names supplied, a restore whose input columns are transposed is
    accepted and changes the output. F11 covers model, calibration, config and
    feature-order identity, not physical wiring."""
    M, te, _ = world
    eng = new_engine(M, extra=EXTRA_BUDGET, wakeup=WAKEUP)
    assert eng.feature_names is None
    eng.process_chunk(te[:400])
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / 'nn.pkl'
        eng.save_checkpoint(str(p))
        a = NSADStreamingEngine.load_checkpoint(p)       # accepted
        b = NSADStreamingEngine.load_checkpoint(p)
    swapped = te[400:500].copy()
    swapped[:, [0, 1]] = swapped[:, [1, 0]]
    o_sw = a.process_chunk(swapped)
    o_ok = b.process_chunk(te[400:500])
    assert not np.array_equal(np.asarray(o_sw.realtime_ratio),
                              np.asarray(o_ok.realtime_ratio))
