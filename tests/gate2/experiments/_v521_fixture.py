"""Independent fixture additions for the V5.2.1 release QA.

Builds on `_v52_fixture` (which carries the fixed V5.1 evaluation conditions)
and adds what this QA needs and PR #33 did not have:

* wider chunk schedules, including lengths either side of
  RETRO_MATURATION_LAG = 56 and RETRO_CAP = 128 and far beyond both;
* per-chunk release tracking, so the retrospective maturation clock can be
  measured directly rather than inferred from equivalence;
* the V5.2 engine at 44ad3bf loaded side by side from git, so real-time
  non-regression is measured against the pre-fix implementation itself.

Nothing here modifies the implementation under test.

Pre-registration: doc/explorations/v521_release_qa.md.
"""

from __future__ import annotations

import hashlib
import importlib.util
import pathlib
import re
import subprocess
import sys
import tempfile
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.gate2.experiments._v52_fixture import (  # noqa: E402,F401
    CUSUM_BLOCK_LEN, EXTRA_BUDGET, FLOAT_ATOL, FLOAT_RTOL, L_BLK,
    MIN_REF_WINDOWS, PINNED, RING_SADDLE, RT_FIELDS_ALL, V51_COMMIT, V51_TAG,
    V52_COMMIT, V52_FROZEN_STREAMING_DIGEST, W_SHORT, WAKEUP, Z_THRESHOLD,
    assert_pinned, cat, chunk_schedule, fit_models, make_world, new_engine,
    v51_oracle,
)

V521_TAG, V521_COMMIT = 'v5.2.1-preprod', '5870e9f'
V521_FROZEN_STREAMING_DIGEST = 'bb128468f909ccb8'
V521_STREAMING_DIGEST = 'cf3473a1303ee842'

# modules that must be byte-identical to v5.1-frozen for the oracle to be valid
V51_FROZEN_MODULES = {
    'lambda3_detector/gate2/ortho_cusum.py': '73502639a52be83b',
    'lambda3_detector/gate2/spatial_moment.py': 'b64de7e6e1837b4b',
    'lambda3_detector/gate2/episode_triage.py': '30dfb58c25acedd6',
    'lambda3_detector/gate2/direct_structural.py': '142df04c078189f0',
}

RETRO_LAG = 56
RETRO_CAP = 128

# PR #33's 16 schedules, verbatim, plus this QA's own additions
PR33_SCHEDULES = ('one', 'fixed7', 'fixed13', 'fixed16', 'fixed64', 'fixed97',
                  'fixed112', 'fixed128', 'fixed333', 'fixed900',
                  'random1', 'random2', 'random3', 'random4', 'random5',
                  'boundary_in_every_anomaly')
PR33_PREVIOUSLY_DIVERGENT = ('fixed112', 'fixed128', 'fixed333', 'fixed900',
                             'random1', 'random3', 'boundary_in_every_anomaly')
# either side of the lag and the ring cap, then far beyond both
THRESHOLD_SCHEDULES = ('fixed55', 'fixed56', 'fixed57',
                       'fixed127', 'fixed128', 'fixed129')
LARGE_SCHEDULES = ('fixed256', 'fixed500', 'fixed1000', 'fixed2048', 'whole')


def assert_v521_pinned() -> Dict[str, str]:
    """Refuse to label anything V5.2.1 unless the bytes are the pinned bytes."""
    got = {}
    for rel, want in list(V51_FROZEN_MODULES.items()) + [
            ('lambda3_detector/gate2/streaming_engine.py', V521_STREAMING_DIGEST)]:
        dg = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        got[rel] = dg
        if dg[:16] != want:
            raise RuntimeError(
                f'{rel} digest {dg[:16]} is not the pinned {want}; refusing to '
                f'label this result V5.2.1.')
    return {k: v[:16] for k, v in got.items()}


def wide_schedule(name: str, n: int, truth=None, *, seed_base: int = 521_000) -> List[int]:
    """`chunk_schedule` plus this QA's own schedules."""
    if name == 'whole':
        return [n]
    if name.startswith('rand400_'):
        rng = np.random.default_rng(seed_base + int(name.split('_')[1]))
        out, s = [], 0
        while s < n:
            k = int(min(rng.integers(1, 401), n - s))
            out.append(k)
            s += k
        return out
    if name.startswith('rand2048_'):
        rng = np.random.default_rng(seed_base + 500 + int(name.split('_')[1]))
        out, s = [], 0
        while s < n:
            k = int(min(rng.integers(1, 2049), n - s))
            out.append(k)
            s += k
        return out
    return chunk_schedule(name, n, truth)


ALL_RANDOM = tuple(f'rand400_{k}' for k in range(6)) + tuple(f'rand2048_{k}' for k in range(6))


# ------------------------------------------------- release tracking for F10 §2.3

def _ep_key(r) -> str:
    return f'{int(r.start_frame)}|{int(r.end_frame)}|{r.primary_mechanism}'


def _dec_key(d) -> str:
    return (f'{int(d.start_frame)}|{int(d.end_frame)}|{d.action}|'
            f'{int(bool(d.emits_notification))}|{d.notification_frame}')


def run_tracked(M, te: np.ndarray, lengths: Sequence[int], *,
                extra: float = EXTRA_BUDGET, wakeup: str = WAKEUP,
                engine=None, frame_ids=None, timestamps=None) -> dict:
    """Feed the stream and record, for every retrospective item, the chunk that
    released it and that chunk's last ingested valid frame index.

    `valid_at_release` is the engine's own cumulative valid-frame count after
    the releasing chunk, so the maturation clock is read on the valid clock and
    not on the raw row count -- rejected rows must not advance it.
    """
    eng = new_engine(M, extra=extra, wakeup=wakeup) if engine is None else engine
    outs: List[object] = []
    ep_release: Dict[str, dict] = {}
    dec_release: Dict[str, dict] = {}
    rt_notif: List[dict] = []
    s = 0
    for ci, k in enumerate(lengths):
        kw = {}
        if frame_ids is not None:
            kw['frame_ids'] = frame_ids[s:s + k]
        if timestamps is not None:
            kw['timestamps'] = timestamps[s:s + k]
        o = eng.process_chunk(te[s:s + k], **kw)
        s += k
        outs.append(o)
        v_after = int(eng.cusum.cumulative_valid_frames)
        for r in o.retrospective_v51_episodes:
            ep_release.setdefault(_ep_key(r), {
                'chunk_index': ci, 'rows_ingested': s, 'valid_at_release': v_after,
                'start_frame': int(r.start_frame), 'end_frame': int(r.end_frame),
                'released_by': 'process_chunk'})
        for d in o.retrospective_v51_decisions:
            dec_release.setdefault(_dec_key(d), {
                'chunk_index': ci, 'rows_ingested': s, 'valid_at_release': v_after,
                'start_frame': int(d.start_frame), 'end_frame': int(d.end_frame),
                'released_by': 'process_chunk'})
        for d in o.emitted_notifications:
            rt_notif.append({'start_frame': int(d.start_frame), 'action': str(d.action),
                             'notification_frame': (None if d.notification_frame is None
                                                    else int(d.notification_frame)),
                             'delivery_last_index': int(s - 1)})
    fl = eng.flush()
    v_final = int(eng.cusum.cumulative_valid_frames)
    for r in fl.get('retrospective_v51_episodes', []) or []:
        ep_release.setdefault(_ep_key(r), {
            'chunk_index': len(lengths), 'rows_ingested': s, 'valid_at_release': v_final,
            'start_frame': int(r.start_frame), 'end_frame': int(r.end_frame),
            'released_by': 'flush'})
    for d in fl.get('retrospective_v51_decisions', []) or []:
        dec_release.setdefault(_dec_key(d), {
            'chunk_index': len(lengths), 'rows_ingested': s, 'valid_at_release': v_final,
            'start_frame': int(d.start_frame), 'end_frame': int(d.end_frame),
            'released_by': 'flush'})
    return {'engine': eng, 'outs': outs, 'flush': fl,
            'episodes': ep_release, 'decisions': dec_release,
            'realtime_notifications': rt_notif,
            'n_valid_frames': v_final, 'n_rows': s}


def lag_violations(tracked: dict, *, lag: int = RETRO_LAG) -> dict:
    """Check pass conditions 2.3.1 and 2.3.2 on the valid clock.

    An item covering frames [a, b] cannot be decided before its own last frame
    has matured, so the earliest legitimate release is `b + lag`; the engine's
    `valid_at_release` is a count, so the last index it covers is that count
    minus one.
    """
    early, late = [], []
    for kind in ('episodes', 'decisions'):
        for key, info in tracked[kind].items():
            need = int(info['end_frame']) + lag
            last_idx = int(info['valid_at_release']) - 1
            if last_idx < need and info['released_by'] != 'flush':
                early.append({'kind': kind, 'key': key, 'last_valid_index': last_idx,
                              'required_at_least': need})
            # "not late": a release must not wait beyond the first chunk that
            # reached `need`; measured by the harness against the schedule in
            # f10_audit, which knows each chunk's cumulative valid count.
    return {'released_before_maturation': early, 'late': late}


# ------------------------------------- the pre-fix V5.2 engine, loaded from git

_V52_CACHE: Optional[dict] = None


def load_v52_engine_module():
    """Materialise the V5.2 engine at 44ad3bf as its own module, for side-by-side
    comparison. The checked-out tree is not touched."""
    global _V52_CACHE
    if _V52_CACHE is not None:
        return _V52_CACHE['module']
    d = pathlib.Path(tempfile.mkdtemp(prefix='nsad_v52_'))
    src = subprocess.run(
        ['git', '-C', str(ROOT), 'show',
         f'{V52_COMMIT}:lambda3_detector/gate2/streaming_engine.py'],
        capture_output=True, check=True).stdout
    dg = hashlib.sha256(src).hexdigest()[:16]
    if dg != V52_FROZEN_STREAMING_DIGEST:
        raise RuntimeError(
            f'V5.2 engine from git has digest {dg}, not the pinned '
            f'{V52_FROZEN_STREAMING_DIGEST}; refusing to use it as a baseline.')
    # The V5.2 engine uses package-relative imports, which cannot resolve for a
    # module loaded by path. Rewrite ONLY its import lines to absolute paths.
    # This is sound because every module it imports is byte-identical between
    # V5.2 and V5.2.1 (asserted by assert_v521_pinned against v5.1-frozen), so
    # the baseline engine runs against exactly the dependencies it was written
    # for. Every rewritten line is recorded and checked to be an import.
    text = src.decode('utf-8')
    rewritten = []

    def _abs(m):
        rewritten.append(m.group(0))
        return f'from lambda3_detector.gate2.{m.group(1)} import'

    text2 = re.sub(r'^from \.(\w+) import', _abs, text, flags=re.MULTILINE)

    def _abs_pkg(m):
        rewritten.append(m.group(0))
        return 'from lambda3_detector.gate2 import'

    text2 = re.sub(r'^from \. import', _abs_pkg, text2, flags=re.MULTILINE)
    if any(not r.startswith('from .') for r in rewritten):
        raise RuntimeError(f'refusing to rewrite a non-import line: {rewritten}')
    body_before = [ln for ln in text.splitlines() if not ln.startswith('from .')]
    body_after = [ln for ln in text2.splitlines()
                  if not ln.startswith('from lambda3_detector.gate2')]
    if body_before != body_after:
        raise RuntimeError('the import rewrite changed a non-import line; refusing')
    p = d / 'v52_streaming_engine.py'
    p.write_text(text2)
    spec = importlib.util.spec_from_file_location('v52_streaming_engine', p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules['v52_streaming_engine'] = mod
    spec.loader.exec_module(mod)
    _V52_CACHE = {'module': mod, 'path': p, 'digest': dg,
                  'original_sha256_16': dg,
                  'import_lines_rewritten': sorted(set(rewritten))}
    return mod


def v52_baseline_provenance() -> dict:
    """What exactly the V5.2 baseline module is, for the record."""
    load_v52_engine_module()
    return {k: v for k, v in _V52_CACHE.items() if k != 'module'} | {
        'path': str(_V52_CACHE['path']),
        'source_commit': V52_COMMIT,
        'note': ('bytes taken from git at V52_COMMIT and digest-verified before '
                 'any rewrite; only package-relative import lines were rewritten '
                 'to absolute, and every dependency module is byte-identical '
                 'between V5.2 and V5.2.1')}


def new_v52_engine(M, *, extra: float = EXTRA_BUDGET, wakeup: str = WAKEUP, **kw):
    """The pre-fix V5.2 engine, same models, same construction arguments."""
    mod = load_v52_engine_module()
    return mod.NSADStreamingEngine(
        M['g1'], M['ts'], M['sp'], wakeup_mode=wakeup, extra_silent_audit_budget=extra,
        gate2_mu=M['mu'], gate2_sd=M['sd'],
        cusum_lookback_X=M['Ztr'][-64:], cusum_lookback_regimes=M['tr_reg'][-64:],
        ring_lookback_X=M['Ztr'][-512:], ring_lookback_regimes=M['tr_reg'][-512:], **kw)


def realtime_fingerprint(outs, rt_notif=None) -> dict:
    """SHA256 of every real-time array, plus the real-time notification set."""
    fp = {}
    for f in RT_FIELDS_ALL:
        a = cat(outs, f)
        fp[f] = hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:32]
    if rt_notif is not None:
        fp['_notifications'] = sorted(
            f"{d['start_frame']}|{d['action']}|{d['notification_frame']}" for d in rt_notif)
    return fp


def compare_arrays(a_outs, b_outs, *, fields=RT_FIELDS_ALL, exact: bool = True) -> dict:
    """Field-by-field comparison of two streaming runs' output arrays."""
    bad = {}
    worst = 0.0
    for f in fields:
        a, b = cat(a_outs, f), cat(b_outs, f)
        if len(a) != len(b):
            bad[f] = {'len_a': int(len(a)), 'len_b': int(len(b))}
            continue
        if a.dtype == bool or np.issubdtype(a.dtype, np.integer):
            nd = int(np.sum(a != b))
            if nd:
                bad[f] = {'n_differing': nd}
        else:
            af, bf = a.astype(float), b.astype(float)
            ne = ~np.isclose(af, bf, rtol=0.0, atol=0.0, equal_nan=True)
            nd = int(ne.sum())
            e = float(np.nanmax(np.abs(af - bf))) if nd else 0.0
            worst = max(worst, e)
            if nd and (exact or e > FLOAT_ATOL):
                bad[f] = {'n_not_bit_identical': nd, 'max_abs_difference': e,
                          'n_outside_tolerance': int(np.sum(
                              ~np.isclose(af, bf, rtol=FLOAT_RTOL, atol=FLOAT_ATOL,
                                          equal_nan=True)))}
    return {'fields_differing': bad, 'max_abs_difference': worst,
            'bit_identical': not bad}
