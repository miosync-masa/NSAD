"""Section 3 of the V5.2.1 pre-registration: F11 checkpoint identity.

Each of the six fingerprint regions is mutated independently against one
honest checkpoint, and the restore must be refused with CheckpointIdentityError.
Mutations are supplied through the documented restore surface -- `fitted_models`,
`expected_config`, `expected_feature_names` -- so nothing private is reached into
and the engine under test is not modified.

Scope limit recorded deliberately (3.7): the feature-order region hashes the
feature NAMES and the ordered per-coordinate moments of the fitted models. When
an operator supplies no feature names, the names region degenerates to None on
both sides, so a restore whose input COLUMNS have been transposed is caught only
if that transposition changes the fitted models or their moments. This harness
constructs that case explicitly and records what is and is not caught, so the
specification cannot be read as a guarantee against physical sensor miswiring.

Cryptographic authenticity is out of scope by instruction: SHA256 here detects
corruption and operational mix-ups, not forgery by a writer with access to the
checkpoint path. That distinction is tested, not the absent guarantee.

Writes v521_f11_identity.json beside this file. Nothing is modified.

Child mode: `python v521_f11_identity.py --child <ckpt> <out>`.
"""

from __future__ import annotations

import copy
import json
import pathlib
import pickle
import subprocess
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

import numpy as np  # noqa: E402

from tests.gate2.experiments._v52_fixture import (  # noqa: E402
    EXTRA_BUDGET, WAKEUP, fit_models, make_world, new_engine,
)
from tests.gate2.experiments._v521_fixture import assert_v521_pinned  # noqa: E402
from lambda3_detector.gate2.streaming_engine import (  # noqa: E402
    CHECKPOINT_FORMAT_VERSION, CheckpointIdentityError, NSADStreamingEngine,
)

OUT = pathlib.Path(__file__).resolve().parent / 'v521_f11_identity.json'
SELF = pathlib.Path(__file__).resolve()


def _ulp_up(x: float) -> float:
    return float(np.nextafter(np.float64(x), np.float64(np.inf)))


# ------------------------------------------------------------------ mutators

def mut_gate1(M, Malt):
    """A DIFFERENT Gate 1 model of the SAME dimension."""
    return (Malt['g1'], M['ts'], M['sp']), None, None


def mut_cusum(M, Malt):
    return (M['g1'], Malt['ts'], M['sp']), None, None


def mut_spatial(M, Malt):
    return (M['g1'], M['ts'], Malt['sp']), None, None


def mut_calibration_one_ulp(M, Malt):
    """One ULP on a single empirical CUSUM threshold: region 4 only."""
    ts = copy.deepcopy(M['ts'])
    ts.global_wakeup_threshold = _ulp_up(float(ts.global_wakeup_threshold))
    return (M['g1'], ts, M['sp']), None, None


def mut_calibration_per_regime(M, Malt):
    ts = copy.deepcopy(M['ts'])
    d = dict(ts.stage1_aligned.thresholds_per_regime)
    if d:
        k = sorted(d)[0]
        d[k] = _ulp_up(float(d[k]))
        ts.stage1_aligned.thresholds_per_regime = d
    return (M['g1'], ts, M['sp']), None, None


def mut_cfg_budget(M, Malt):
    return None, {'extra_silent_audit_budget': 0.05}, None


def mut_cfg_wakeup(M, Malt):
    return None, {'wakeup_mode': 'A_always_on'}, None


def mut_cfg_gate2_mu_one_ulp(M, Malt):
    return None, None, None       # filled in by the runner, needs the live engine


def mut_feature_permutation(M, Malt):
    return None, None, 'PERMUTE'


def mut_feature_rename(M, Malt):
    return None, None, 'RENAME'


MUTATIONS = [
    ('gate1_model__different_same_dim', mut_gate1,
     'Gate 1 refitted on a different training slice, identical n_features'),
    ('cusum_model__different_same_dim', mut_cusum,
     'TwoStageOrthoCUSUM refitted on different blocks, identical n_features'),
    ('spatial_model__different_same_dim', mut_spatial,
     'SpatialMomentDiagnosis refitted on different references, identical n_features'),
    ('calibration__global_wakeup_threshold_one_ulp', mut_calibration_one_ulp,
     'one ULP on ts.global_wakeup_threshold'),
    ('calibration__per_regime_threshold_one_ulp', mut_calibration_per_regime,
     'one ULP on a single per-regime stage-1 threshold'),
    ('observation_config__extra_silent_audit_budget', mut_cfg_budget,
     'audit budget 0.02 -> 0.05'),
    ('observation_config__wakeup_mode', mut_cfg_wakeup,
     'wakeup allocator E -> A_always_on'),
    ('observation_config__gate2_mu_one_ulp', mut_cfg_gate2_mu_one_ulp,
     'one ULP on a single coordinate of gate2_mu'),
    ('feature_order__permutation', mut_feature_permutation,
     'two feature names transposed, same multiset'),
    ('feature_order__rename', mut_feature_rename,
     'one feature name changed'),
]


def _attempt(ck: pathlib.Path, *, fitted_models=None, expected_config=None,
             expected_feature_names=None) -> dict:
    kw = {}
    if fitted_models is not None:
        kw['fitted_models'] = fitted_models
    if expected_config is not None:
        kw['expected_config'] = expected_config
    if expected_feature_names is not None:
        kw['expected_feature_names'] = expected_feature_names
    try:
        NSADStreamingEngine.load_checkpoint(ck, **kw)
    except CheckpointIdentityError as exc:
        return {'rejected': True, 'exception': 'CheckpointIdentityError',
                'regions_named': sorted(
                    r for r in ('feature_count', 'feature_order', 'gate1_model',
                                'cusum_model', 'spatial_model',
                                'calibration_state', 'observation_config',
                                'composite_identity') if r in str(exc)),
                'message': str(exc)[:400]}
    except Exception as exc:                                    # noqa: BLE001
        return {'rejected': True, 'exception': type(exc).__name__,
                'regions_named': [], 'message': str(exc)[:400]}
    return {'rejected': False, 'exception': None, 'regions_named': [],
            'message': ''}


def _child_main(ckpt: str, out: str) -> None:
    eng = NSADStreamingEngine.load_checkpoint(ckpt)
    with open(out, 'wb') as fh:
        pickle.dump({'fingerprint': eng.get_identity_fingerprint(),
                     'valid_frames': int(eng.cusum.cumulative_valid_frames),
                     'state_memory_bytes': int(eng.state_memory_bytes())}, fh)


def main() -> None:
    pinned = assert_v521_pinned()
    tr, te, truth = make_world(521, d=12, n_train=2500, n_test=900)
    M = fit_models(tr)
    # an independent world of the SAME dimension, for same-dimension mutations
    tr2, _, _ = make_world(9521, d=12, n_train=2500, n_test=900)
    Malt = fit_models(tr2)
    # a world of a DIFFERENT dimension, for the feature-count mutation
    tr3, _, _ = make_world(521, d=14, n_train=2500, n_test=900)
    Malt3 = fit_models(tr3)

    names = tuple(f'sensor_{i:02d}' for i in range(12))

    rows = []
    for inc in (True, False):
        eng = new_engine(M, extra=EXTRA_BUDGET, wakeup=WAKEUP,
                         feature_names=list(names))
        eng.process_chunk(te[:400])
        live_fp = eng.get_identity_fingerprint()
        pre_valid = int(eng.cusum.cumulative_valid_frames)

        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            ck = tmp / 'ck.pkl'
            eng.save_checkpoint(str(ck), include_fitted_models=inc)
            honest = (M['g1'], M['ts'], M['sp']) if not inc else None

            # 3.1-3.6: the six regions, mutated one at a time
            for name, fn, note in MUTATIONS:
                fm, cfg, fnames = fn(M, Malt)
                if name == 'observation_config__gate2_mu_one_ulp':
                    mu = np.asarray(eng.gate2_mu, dtype=np.float64).copy()
                    mu[0] = _ulp_up(float(mu[0]))
                    cfg = {'gate2_mu': mu}
                if fnames == 'PERMUTE':
                    p = list(names)
                    p[0], p[1] = p[1], p[0]
                    fnames = p
                elif fnames == 'RENAME':
                    p = list(names)
                    p[3] = 'sensor_xx'
                    fnames = p
                if fm is None:
                    fm = honest
                res = _attempt(ck, fitted_models=fm, expected_config=cfg,
                               expected_feature_names=fnames)
                rows.append({'include_fitted_models': inc, 'mutation': name,
                             'note': note, **res})

            # feature-count: a different dimension altogether
            rows.append({'include_fitted_models': inc,
                         'mutation': 'feature_count__d12_to_d14',
                         'note': 'models of n_features=14 against a d=12 checkpoint',
                         **_attempt(ck, fitted_models=(Malt3['g1'], Malt3['ts'],
                                                       Malt3['sp']))})

            # 3.7a: the honest restore must SUCCEED, in this process
            ok = _attempt(ck, fitted_models=honest)
            rows.append({'include_fitted_models': inc,
                         'mutation': 'control__honest_restore',
                         'note': 'unmutated restore; must be accepted',
                         **ok})

            if inc:
                # 3.7b: no state change on rejection -- the live engine that
                # REJECTED a load must be byte-for-byte what it was
                victim = NSADStreamingEngine.load_checkpoint(ck)
                before_fp = victim.get_identity_fingerprint()
                before_valid = int(victim.cusum.cumulative_valid_frames)
                before_state = pickle.dumps(victim.get_state_dict(),
                                            protocol=pickle.HIGHEST_PROTOCOL)
                bad_st = dict(victim.get_state_dict())
                bad_fp = dict(bad_st['identity_fingerprint'])
                bad_fp['cusum_model_sha256'] = '0' * 64
                bad_fp['composite_sha256'] = '0' * 64
                bad_st['identity_fingerprint'] = bad_fp
                try:
                    victim.load_state_dict(bad_st)
                    rejected = False
                    msg = ''
                except CheckpointIdentityError as exc:
                    rejected, msg = True, str(exc)[:300]
                after_state = pickle.dumps(victim.get_state_dict(),
                                           protocol=pickle.HIGHEST_PROTOCOL)
                rows.append({
                    'include_fitted_models': inc,
                    'mutation': 'no_state_change_on_rejection',
                    'note': 'load_state_dict with a tampered fingerprint',
                    'rejected': rejected, 'exception': 'CheckpointIdentityError',
                    'regions_named': ['cusum_model'] if rejected else [],
                    'message': msg,
                    'state_unchanged': after_state == before_state,
                    'fingerprint_unchanged':
                        victim.get_identity_fingerprint() == before_fp,
                    'valid_frames_unchanged':
                        int(victim.cusum.cumulative_valid_frames) == before_valid,
                })

                # 3.7c: restore in a SEPARATE OS process
                cout = tmp / 'child.pkl'
                cp = subprocess.run([sys.executable, str(SELF), '--child',
                                     str(ck), str(cout)],
                                    capture_output=True, text=True, timeout=1800)
                child = None
                if cp.returncode == 0:
                    with open(cout, 'rb') as fh:
                        child = pickle.load(fh)
                rows.append({
                    'include_fitted_models': inc,
                    'mutation': 'cross_process_restore',
                    'note': 'load_checkpoint in a new interpreter',
                    'rejected': cp.returncode != 0,
                    'exception': None if cp.returncode == 0 else cp.stderr[-300:],
                    'regions_named': [], 'message': '',
                    'fingerprint_identical':
                        bool(child and child['fingerprint'] == live_fp),
                    'valid_frames_identical':
                        bool(child and child['valid_frames'] == pre_valid),
                })

                # 3.7d: fingerprint determinism -- recomputed, reloaded, and
                # computed by a freshly constructed engine fed the same frames
                e2 = new_engine(M, extra=EXTRA_BUDGET, wakeup=WAKEUP,
                                feature_names=list(names))
                e2.process_chunk(te[:400])
                again = eng.get_identity_fingerprint()
                reloaded = NSADStreamingEngine.load_checkpoint(ck)
                rows.append({
                    'include_fitted_models': inc,
                    'mutation': 'fingerprint_determinism',
                    'note': 'same engine twice / independent engine / reloaded',
                    'rejected': False, 'exception': None,
                    'regions_named': [], 'message': '',
                    'stable_within_engine': again == live_fp,
                    'stable_across_equal_engines':
                        e2.get_identity_fingerprint() == live_fp,
                    'stable_across_reload':
                        reloaded.get_identity_fingerprint() == live_fp,
                })

                # 3.7e: an old-format checkpoint must be refused, not guessed at
                env = pickle.loads(ck.read_bytes())
                old = dict(env)
                old['format_version'] = 'nsad_v5.2_stateful_streaming_v1'
                oldp = tmp / 'old.pkl'
                oldp.write_bytes(pickle.dumps(old, protocol=pickle.HIGHEST_PROTOCOL))
                rows.append({'include_fitted_models': inc,
                             'mutation': 'old_format_envelope_rejected',
                             'note': 'V5.2 envelope version against the V5.2.1 loader',
                             **_attempt(oldp)})

                # a V5.2.1 envelope carrying a V5.2-era state dict, i.e. no
                # identity_fingerprint at all
                payload = pickle.loads(env['payload_bytes'])
                st = dict(payload['state'])
                st.pop('identity_fingerprint', None)
                payload['state'] = st
                import hashlib as _h
                rb = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
                nof = tmp / 'nofp.pkl'
                nof.write_bytes(pickle.dumps(
                    {'format_version': CHECKPOINT_FORMAT_VERSION,
                     'sha256': _h.sha256(rb).hexdigest(), 'payload_bytes': rb},
                    protocol=pickle.HIGHEST_PROTOCOL))
                rows.append({'include_fitted_models': inc,
                             'mutation': 'missing_identity_fingerprint_rejected',
                             'note': 'V5.2-era state dict with no fingerprint',
                             **_attempt(nof)})

                # corruption vs authenticity: a flipped byte is caught by SHA256;
                # a writer who RECOMPUTES the digest is not -- that is the
                # trust-boundary limit, demonstrated rather than claimed away
                bad = dict(env)
                rb2 = bytearray(env['payload_bytes'])
                rb2[len(rb2) // 2] ^= 0x01
                bad['payload_bytes'] = bytes(rb2)
                cor = tmp / 'corrupt.pkl'
                cor.write_bytes(pickle.dumps(bad, protocol=pickle.HIGHEST_PROTOCOL))
                rows.append({'include_fitted_models': inc,
                             'mutation': 'sha256_detects_corruption',
                             'note': 'one bit flipped, digest left as it was',
                             **_attempt(cor)})
                forged = dict(env)
                forged['payload_bytes'] = bytes(rb2)
                forged['sha256'] = _h.sha256(bytes(rb2)).hexdigest()
                frg = tmp / 'forged.pkl'
                frg.write_bytes(pickle.dumps(forged,
                                             protocol=pickle.HIGHEST_PROTOCOL))
                r = _attempt(frg)
                r['note'] = ('digest RECOMPUTED after the edit: unkeyed SHA256 '
                             'cannot detect this, which is the documented '
                             'trust-boundary limit, not a defect')
                rows.append({'include_fitted_models': inc,
                             'mutation': 'sha256_does_not_provide_authenticity',
                             **r})

    # 3.7f: the miswiring scope limit, constructed explicitly.
    # Save with NO feature names, then restore with the SAME models but the
    # input columns transposed downstream. Nothing in the fingerprint can see
    # a transposition that the operator applies to incoming rows.
    eng_nn = new_engine(M, extra=EXTRA_BUDGET, wakeup=WAKEUP)
    eng_nn.process_chunk(te[:400])
    with tempfile.TemporaryDirectory() as td:
        ck2 = pathlib.Path(td) / 'nonames.pkl'
        eng_nn.save_checkpoint(str(ck2))
        r1 = _attempt(ck2)                       # accepted: same models, no names
        e_sw = NSADStreamingEngine.load_checkpoint(ck2)
        swapped = te[400:500].copy()
        swapped[:, [0, 1]] = swapped[:, [1, 0]]
        o_sw = e_sw.process_chunk(swapped)
        e_ok = NSADStreamingEngine.load_checkpoint(ck2)
        o_ok = e_ok.process_chunk(te[400:500])
        scope = {
            'feature_names_saved': eng_nn.feature_names,
            'restore_with_no_names_accepted': not r1['rejected'],
            'transposed_columns_changed_the_output': bool(
                not np.array_equal(np.asarray(o_sw.realtime_flagged),
                                   np.asarray(o_ok.realtime_flagged))
                or not np.allclose(np.asarray(o_sw.realtime_ratio),
                                   np.asarray(o_ok.realtime_ratio),
                                   rtol=0, atol=0)),
            'identity_check_caught_the_transposition': False,
            'conclusion': (
                'With no feature names supplied, the identity fingerprint cannot '
                'detect that incoming columns were transposed: the models and the '
                'calibration are the ones the checkpoint names, and the swap '
                'happens in the caller. The restore is accepted and the output '
                'changes. F11 therefore guarantees model/calibration/config/'
                'feature-order identity, NOT correct physical sensor wiring. '
                'Supplying feature_names makes a renamed or reordered schema '
                'detectable; it still cannot detect two sensors wired into each '
                "other's channel upstream of the engine."),
        }

    by_mut = {}
    for r in rows:
        by_mut.setdefault(r['mutation'], []).append(r)
    region_mutations = [m for m, _, _ in MUTATIONS] + ['feature_count__d12_to_d14']
    res = {
        'pinned': pinned,
        'pre_registration': 'doc/explorations/v521_release_qa.md section 3',
        'checkpoint_format_version': CHECKPOINT_FORMAT_VERSION,
        'rows': rows,
        'feature_name_scope_limit': scope,
        'summary': {
            'n_attempts': len(rows),
            'region_mutations_all_rejected': all(
                r['rejected'] for r in rows if r['mutation'] in region_mutations),
            'region_mutations_rejected_with_identity_error': all(
                r['exception'] == 'CheckpointIdentityError'
                for r in rows if r['mutation'] in region_mutations),
            'region_mutations_not_rejected': sorted({
                r['mutation'] for r in rows
                if r['mutation'] in region_mutations and not r['rejected']}),
            'honest_restore_accepted': all(
                not r['rejected'] for r in by_mut.get('control__honest_restore', [])),
            'no_state_change_on_rejection': all(
                r['rejected'] and r['state_unchanged'] and r['fingerprint_unchanged']
                and r['valid_frames_unchanged']
                for r in by_mut.get('no_state_change_on_rejection', [])),
            'cross_process_restore_identical': all(
                not r['rejected'] and r['fingerprint_identical']
                and r['valid_frames_identical']
                for r in by_mut.get('cross_process_restore', [])),
            'fingerprint_deterministic': all(
                r['stable_within_engine'] and r['stable_across_equal_engines']
                and r['stable_across_reload']
                for r in by_mut.get('fingerprint_determinism', [])),
            'old_format_rejected': all(
                r['rejected'] for r in by_mut.get('old_format_envelope_rejected', [])),
            'missing_fingerprint_rejected': all(
                r['rejected'] for r in
                by_mut.get('missing_identity_fingerprint_rejected', [])),
            'corruption_detected': all(
                r['rejected'] for r in by_mut.get('sha256_detects_corruption', [])),
            'forgery_with_recomputed_digest_NOT_detected': all(
                not r['rejected'] for r in
                by_mut.get('sha256_does_not_provide_authenticity', [])),
            'miswiring_limit_recorded': bool(
                scope['restore_with_no_names_accepted']
                and scope['transposed_columns_changed_the_output']),
        },
    }
    OUT.write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps(res['summary'], indent=2))


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--child':
        _child_main(sys.argv[2], sys.argv[3])
    else:
        main()
