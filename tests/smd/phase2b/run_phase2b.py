"""Phase 2B — fit one shared model per (group, condition), then infer every
machine of the group with that SAME artifact, each in its own process.

  fit task   (g, cond)  -> models/g{g}_{cond}.pkl (static artifact, gitignored),
                           per_group/g{g}_{cond}.json (summary, provenance,
                           sha256, size), per_group/g{g}_{cond}_ref.npz
                           (in-sample ll, regime, machine index per ref frame)
  infer task (m, cond)  -> loads the artifact bytes, checks sha256, predicts
                           with the machine's own causal buffer, re-hashes
                           the artifact afterwards (must be unchanged), saves
                           per_machine/{m}_{cond}_nsad.npz (+ .json)

B1 uses GroupNSAD (equivalent batched kernel + blockwise reconstruction);
B2 uses the unmodified Phase 2A path (BlockNSAD.fit_blocks, FrozenNSAD._infer).

Usage::
    python -m tests.smd.phase2b.run_phase2b --smoke
    python -m tests.smd.phase2b.run_phase2b --conditions B2 --workers 4
    python -m tests.smd.phase2b.run_phase2b --conditions B1 --workers 4
"""

from __future__ import annotations

import os

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import argparse                       # noqa: E402
import concurrent.futures as cf       # noqa: E402
import json                           # noqa: E402
import multiprocessing as mp          # noqa: E402
import pickle                         # noqa: E402
import resource                       # noqa: E402
import time                           # noqa: E402
import traceback                      # noqa: E402

import numpy as np                    # noqa: E402

from tests.smd.nsad_wrapper import LOOKBACK                              # noqa: E402
from tests.smd.paths import REPO_ROOT                                     # noqa: E402
from tests.smd.phase2a.block_nsad import BlockNSAD                        # noqa: E402
from tests.smd.phase2b import groups as gr                                # noqa: E402
from tests.smd.phase2b.group_nsad import (GroupNSAD, dumps, model_artifact,  # noqa: E402
                                          predict_machine, sha256, fingerprint)
from tests.smd.run_benchmark import _cpu, _pack                           # noqa: E402
from tests.smd.smd_datasets import load_test, load_train                  # noqa: E402

OUT = REPO_ROOT / 'results' / 'smd_phase2b'
MODELS, PERG, PER, LOGS = OUT / 'models', OUT / 'per_group', OUT / 'per_machine', OUT / 'logs'


def _rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def fit_task(task):
    g, cond = task
    log = LOGS / f'fit_g{g}_{cond}.log'
    try:
        pieces = gr.group_pieces(g, cond)
        blocks = gr.load_blocks(pieces)
        ms = gr.group_machines(g)
        mach_idx = np.concatenate([np.full(b - a, ms.index(m), np.int16)
                                   for m, _, a, b in pieces])
        rss0 = _rss()
        w0, c0 = time.perf_counter(), _cpu()
        if cond == 'B1':
            model = GroupNSAD().fit_group(blocks)
        else:
            model = BlockNSAD().fit_blocks(blocks, lookback_train=np.zeros((0, blocks[0].shape[1])))
        w1, c1 = time.perf_counter(), _cpu()
        summ = model.fitted_summary()
        ref_ll, ref_lab = model.ref_ll, model.ref_labels
        art = model_artifact(model)
        b = dumps(art)
        (MODELS / f'g{g}_{cond}.pkl').write_bytes(b)
        np.savez_compressed(PERG / f'g{g}_{cond}_ref.npz', ref_log_likelihood=ref_ll,
                            ref_regime=ref_lab, ref_machine_index=mach_idx,
                            clean_mu=art.det.clean_mu, clean_sd=art.det.clean_sd)
        summ.update(group=g, condition=cond, machines=ms,
                    pieces=[list(p) for p in pieces], n_ref_frames=int(len(ref_ll)),
                    n_blocks=len(pieces), model_sha256=sha256(b), model_bytes=len(b),
                    model_fingerprint=fingerprint(art),
                    implementation='GroupNSAD (equivalent batched kernel + blockwise recon)'
                    if cond == 'B1' else 'BlockNSAD (Phase 2A path)')
        (PERG / f'g{g}_{cond}.json').write_text(json.dumps(summ, indent=1))
        prof = dict(kind='fit', group=g, condition=cond, status='ok',
                    n_ref_frames=int(len(ref_ll)), n_blocks=len(pieces),
                    n_machines=len(ms), K_selected=summ['K_eff'],
                    fit_s=w1 - w0, fit_cpu_s=c1 - c0, model_bytes=len(b),
                    peak_rss_mb=_rss(), rss_before_fit_mb=rss0)
        log.write_text(json.dumps(prof, indent=1) + '\n')
        return prof
    except Exception as e:
        log.write_text(traceback.format_exc())
        return dict(kind='fit', group=g, condition=cond, status=f'error: {type(e).__name__}: {e}')


def infer_task(task):
    m, cond = task
    g = gr.group_of(m)
    log = LOGS / f'infer_{m}_{cond}.log'
    try:
        train, test = load_train(m), load_test(m)
        man = json.loads((PERG / f'g{g}_{cond}.json').read_text())
        rss0 = _rss()
        b = (MODELS / f'g{g}_{cond}.pkl').read_bytes()
        h0 = sha256(b)
        assert h0 == man['model_sha256'], 'artifact hash mismatch'
        model = pickle.loads(b)
        del b
        f0 = fingerprint(model)
        assert f0 == man['model_fingerprint'], 'artifact parameters differ from the fitted model'
        rss_loaded = _rss()
        w0, c0 = time.perf_counter(), _cpu()
        out = predict_machine(model, train, test)
        w1, c1 = time.perf_counter(), _cpu()
        f1 = fingerprint(model)
        trn = (train - model.det.clean_mu) / model.det.clean_sd
        arrs = _pack(out, 'test')
        arrs['train_log_likelihood'] = model.det.gmm.score_samples(trn)
        arrs['train_regimes'] = model.det.gmm.predict(trn).astype(np.int16)
        np.savez_compressed(PER / f'{m}_{cond}_nsad.npz', **arrs)
        info = dict(machine=m, group=g, condition=cond, model_sha256=h0,
                    model_fingerprint=f0, model_fingerprint_after_predict=f1,
                    model_unchanged=f0 == f1,
                    K_eff=man['K_eff'])
        (PER / f'{m}_{cond}_nsad.json').write_text(json.dumps(info, indent=1))
        prof = dict(kind='infer', machine=m, group=g, condition=cond, status='ok',
                    n_test=len(test), inference_s=w1 - w0, inference_cpu_s=c1 - c0,
                    test_fps=len(test) / (w1 - w0), model_unchanged=f0 == f1,
                    rss_before_load_mb=rss0, rss_after_load_mb=rss_loaded,
                    peak_rss_mb=_rss(),
                    runtime_state_bytes=int(min(LOOKBACK, len(train)) * train.shape[1] * 8),
                    n_nonfinite_test_score=int((~np.isfinite(out['score'])).sum()),
                    n_nonfinite_test_ll=int((~np.isfinite(out['log_likelihood'])).sum()))
        log.write_text(json.dumps(prof, indent=1) + '\n')
        return prof
    except Exception as e:
        log.write_text(traceback.format_exc())
        return dict(kind='infer', machine=m, condition=cond, status=f'error: {type(e).__name__}: {e}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--conditions', nargs='*', default=['B2'])
    ap.add_argument('--groups', nargs='*', type=int, default=list(gr.GROUPS))
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    for d in (MODELS, PERG, PER, LOGS):
        d.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        fits, only = [(3, 'B2')], {'machine-3-4'}
    else:
        fits, only = [(g, c) for c in args.conditions for g in sorted(args.groups, reverse=True)], None
    tag = 'smoke' if args.smoke else 'run'
    ctx = mp.get_context('spawn')
    with cf.ProcessPoolExecutor(args.workers, mp_context=ctx, max_tasks_per_child=1) as ex, \
            open(LOGS / f'profile_{tag}.jsonl', 'a') as f:
        def emit(p):
            print(json.dumps(p), flush=True)
            f.write(json.dumps(p) + '\n')
            f.flush()
        pending = set()
        for g, c in fits:
            if not args.smoke and (PERG / f'g{g}_{c}.json').exists():
                emit(dict(kind='fit', group=g, condition=c, status='skipped (exists)'))
                fut = cf.Future()
                fut.set_result(dict(kind='fit', group=g, condition=c, status='ok'))
            else:
                fut = ex.submit(fit_task, (g, c))
            fut.gc = (g, c)
            pending.add(fut)
        while pending:
            done, pending = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
            for fut in done:
                p = fut.result()
                if p.get('kind') == 'fit':
                    if 'fit_s' in p or p['status'].startswith('error'):
                        emit(p)
                    if p['status'] == 'ok':
                        g, c = fut.gc
                        for m in gr.group_machines(g):
                            if only is not None and m not in only:
                                continue
                            if not args.smoke and (PER / f'{m}_{c}_nsad.npz').exists():
                                continue
                            nf = ex.submit(infer_task, (m, c))
                            nf.gc = None
                            pending.add(nf)
                else:
                    emit(p)


if __name__ == '__main__':
    main()
