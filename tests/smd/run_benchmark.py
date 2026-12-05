"""SMD Phase 1 — prediction generation (E1/E2/E4 raw material + profiling).

Label-free by construction: this module imports only train/test loaders.
Labels are read later by ``tests.smd.evaluate``.

For each machine (one fresh worker process per machine, so peak RSS is
per-machine): fit the frozen NSAD on the official train half, predict the
holdout test half, save every per-frame output to
``results/smd_phase1/per_machine/<machine>_nsad.npz`` (gitignored), the fitted
summary to ``<machine>_nsad.json``, and a profile row.

Usage::
    python -m tests.smd.run_benchmark --smoke                 # one machine
    python -m tests.smd.run_benchmark --workers 4             # all 28
    python -m tests.smd.run_benchmark --machines machine-1-1 machine-2-8
"""

from __future__ import annotations

import os

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import argparse          # noqa: E402
import json              # noqa: E402
import multiprocessing as mp   # noqa: E402
import resource          # noqa: E402
import time              # noqa: E402
import traceback         # noqa: E402

import numpy as np       # noqa: E402

from tests.smd.nsad_wrapper import FROZEN_CONFIG, LOOKBACK, FrozenNSAD  # noqa: E402
from tests.smd.paths import LOGS, PER_MACHINE  # noqa: E402
from tests.smd.smd_datasets import load_test, load_train, machine_ids  # noqa: E402


def _cpu() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def _pack(out: dict, prefix: str) -> dict:
    arrs = {}
    for k in ('score', 'binary', 'log_likelihood', 'unknown_mask',
              'regime_confidence', 'state', 'regimes', 'severity_margin'):
        arrs[f'{prefix}_{k}'] = np.asarray(out[k])
    for name, v in out['per_scorer'].items():
        arrs[f'{prefix}_raw_{name}'] = np.asarray(v, dtype=np.float64)
    if 'regime_proba' in out:
        arrs[f'{prefix}_regime_proba'] = np.asarray(out['regime_proba'],
                                                    dtype=np.float32)
    return arrs


def run_machine(machine: str) -> dict:
    log = LOGS / f'{machine}_nsad.log'
    try:
        train, test = load_train(machine), load_test(machine)
        w0, c0 = time.perf_counter(), _cpu()
        model = FrozenNSAD().fit(train)
        w1, c1 = time.perf_counter(), _cpu()
        out = model.predict(test)
        w2, c2 = time.perf_counter(), _cpu()
        arrs = _pack(out, 'test')
        arrs.update(_pack(model.train_out, 'train'))
        np.savez_compressed(PER_MACHINE / f'{machine}_nsad.npz', **arrs)
        summ = model.fitted_summary()
        (PER_MACHINE / f'{machine}_nsad.json').write_text(json.dumps(summ, indent=1))
        peak_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        prof = dict(
            machine=machine, status='ok', n_train=len(train), n_test=len(test),
            n_features=train.shape[1], K_selected=summ['K_eff'],
            fit_s=w1 - w0, inference_s=w2 - w1,
            fit_cpu_s=c1 - c0, inference_cpu_s=c2 - c1,
            test_fps=len(test) / (w2 - w1),
            cpu_util_fit=(c1 - c0) / (w1 - w0),
            cpu_util_inference=(c2 - c1) / (w2 - w1),
            peak_rss_mb=peak_kb / 1024.0,
            n_nonfinite_test_score=int((~np.isfinite(out['score'])).sum()),
            n_nonfinite_test_ll=int((~np.isfinite(out['log_likelihood'])).sum()),
        )
        log.write_text(json.dumps(prof, indent=1) + '\n')
        return prof
    except Exception as e:                 # failures are results too
        tb = traceback.format_exc()
        log.write_text(tb)
        return dict(machine=machine, status=f'error: {type(e).__name__}: {e}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--machines', nargs='*')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    machines = args.machines or machine_ids()
    if args.smoke:
        machines = machines[:1]
    print(f'config={FROZEN_CONFIG} lookback={LOOKBACK}', flush=True)
    ctx = mp.get_context('spawn')
    rows = []
    with ctx.Pool(args.workers, maxtasksperchild=1) as pool:
        for prof in pool.imap_unordered(run_machine, machines):
            print(json.dumps(prof), flush=True)
            rows.append(prof)
    tag = 'smoke' if args.smoke else 'run'
    with open(LOGS / f'profile_{tag}.jsonl', 'a') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')


if __name__ == '__main__':
    main()
