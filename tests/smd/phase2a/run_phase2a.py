"""Phase 2A — fit each reference condition and predict the full test timeline.

A0 is NOT re-fitted: Phase 1 predictions are reused (identical reference =
official train). One fresh process per (machine, condition) so peak RSS is
per task. Predictions are saved before any evaluation.

Usage::
    python -m tests.smd.phase2a.run_phase2a --smoke
    python -m tests.smd.phase2a.run_phase2a --conditions A1 A2 --workers 4
    python -m tests.smd.phase2a.run_phase2a --conditions L10 L25 L50 L75
"""

from __future__ import annotations

import os

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import argparse            # noqa: E402
import json                # noqa: E402
import multiprocessing as mp   # noqa: E402
import resource            # noqa: E402
import time                # noqa: E402
import traceback           # noqa: E402
from pathlib import Path   # noqa: E402

import numpy as np         # noqa: E402

from tests.smd.paths import REPO_ROOT                    # noqa: E402
from tests.smd.phase2a.block_nsad import BlockNSAD        # noqa: E402
from tests.smd.phase2a.blocks import machine_split, select  # noqa: E402
from tests.smd.run_benchmark import _cpu, _pack           # noqa: E402
from tests.smd.smd_datasets import load_test, load_train, machine_ids  # noqa: E402

OUT = REPO_ROOT / 'results' / 'smd_phase2a'
PER = OUT / 'per_machine'
LOGS = OUT / 'logs'
PRIORITY = ['machine-3-4', 'machine-1-6', 'machine-3-9', 'machine-1-7',
            'machine-1-2', 'machine-2-7']


def reference_blocks(m: str, mi: int, cond: str, train=None, test=None):
    sp = machine_split(mi, m)
    pieces = select(sp, cond)
    train = load_train(m) if train is None else train
    test = load_test(m) if test is None else test
    src = {'train': train, 'test': test}
    blocks = [src[s][a:b] for s, a, b in pieces]
    return sp, pieces, blocks


def run_task(task):
    m, cond = task
    mi = machine_ids().index(m)
    log = LOGS / f'{m}_{cond}.log'
    try:
        train, test = load_train(m), load_test(m)
        sp, pieces, blocks = reference_blocks(m, mi, cond, train, test)
        w0, c0 = time.perf_counter(), _cpu()
        model = BlockNSAD().fit_blocks(blocks, lookback_train=train)
        w1, c1 = time.perf_counter(), _cpu()
        out = model.predict(test)
        w2, c2 = time.perf_counter(), _cpu()
        arrs = _pack(out, 'test')
        arrs['ref_log_likelihood'] = model.ref_ll
        np.savez_compressed(PER / f'{m}_{cond}_nsad.npz', **arrs)
        summ = model.fitted_summary()
        summ['pieces'] = pieces
        summ['n_ref_frames'] = int(sum(b - a for _, a, b in pieces))
        summ['n_blocks'] = len(pieces)
        (PER / f'{m}_{cond}_nsad.json').write_text(json.dumps(summ, indent=1))
        prof = dict(machine=m, condition=cond, status='ok',
                    n_ref_frames=summ['n_ref_frames'], n_blocks=len(pieces),
                    n_test=len(test), n_features=train.shape[1],
                    K_selected=summ['K_eff'], fit_s=w1 - w0, inference_s=w2 - w1,
                    fit_cpu_s=c1 - c0, inference_cpu_s=c2 - c1,
                    test_fps=len(test) / (w2 - w1),
                    peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
                    n_nonfinite_test_score=int((~np.isfinite(out['score'])).sum()),
                    n_nonfinite_test_ll=int((~np.isfinite(out['log_likelihood'])).sum()))
        log.write_text(json.dumps(prof, indent=1) + '\n')
        return prof
    except Exception as e:
        log.write_text(traceback.format_exc())
        return dict(machine=m, condition=cond, status=f'error: {type(e).__name__}: {e}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--conditions', nargs='*', default=['A1', 'A2'])
    ap.add_argument('--machines', nargs='*')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    PER.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    machines = args.machines or (PRIORITY + [m for m in machine_ids() if m not in PRIORITY])
    if args.smoke:
        machines, conds = ['machine-3-4'], ['A1']
    else:
        conds = args.conditions
    # biggest tasks first for load balance: A1/L-large before A2/L-small
    rank = {'A1': 0, 'L75': 1, 'A2': 2, 'L50': 3, 'L25': 4, 'L10': 5}
    tasks = sorted([(m, c) for m in machines for c in conds],
                   key=lambda t: (rank.get(t[1], 9), machines.index(t[0])))
    tasks = [t for t in tasks if args.smoke or not (PER / f'{t[0]}_{t[1]}_nsad.npz').exists()]
    ctx = mp.get_context('spawn')
    tag = 'smoke' if args.smoke else 'run'
    with ctx.Pool(args.workers, maxtasksperchild=1) as pool, \
            open(LOGS / f'profile_{tag}.jsonl', 'a') as f:
        for prof in pool.imap_unordered(run_task, tasks):
            print(json.dumps(prof), flush=True)
            f.write(json.dumps(prof) + '\n')
            f.flush()


if __name__ == '__main__':
    main()
