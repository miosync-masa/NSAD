"""Phase 2B-K — GMM capacity diagnostic: fit K = 1..60 once per group on the
B2 reference (identical frames, identical normalization), save every fit.

Plan: doc/explorations/experiment_plan_smd_phase2b_k.md.

GMM settings are the detector's own (``RegimeAwareDetector._fit_gmm_adaptive``):
covariance_type='full', random_state=0, reg_covar=1e-6, max_iter=200,
default n_init/tol/init. One fit per (group, K); K_max conditions only SELECT
among the saved fits (evaluate_k.py), so no fit is repeated. No kernel or other
scorer is computed. No label is read.

Usage::  python -m tests.smd.phase2b_k.fit_k --workers 3
"""

from __future__ import annotations

import os

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import argparse            # noqa: E402
import json                # noqa: E402
import multiprocessing as mp   # noqa: E402
import pickle              # noqa: E402
import resource            # noqa: E402
import time                # noqa: E402
import traceback           # noqa: E402

import numpy as np         # noqa: E402
from sklearn.mixture import GaussianMixture   # noqa: E402

from tests.smd.paths import REPO_ROOT          # noqa: E402
from tests.smd.phase2b import groups as gr     # noqa: E402

OUT = REPO_ROOT / 'results' / 'smd_phase2b_k'
B2 = REPO_ROOT / 'results' / 'smd_phase2b' / 'per_group'
K_GRID = tuple(range(1, 61))
MIN_FRAMES = 50          # FROZEN_CONFIG min_frames_per_regime


def reference(g: int):
    """B2 reference frames of group g, normalized with B2's stored statistics."""
    js = json.loads((B2 / f'g{g}_B2.json').read_text())
    pieces = [tuple(p) for p in js['pieces']]
    raw = [np.asarray(b, dtype=np.float64) for b in gr.load_blocks(pieces)]
    ref = np.load(B2 / f'g{g}_B2_ref.npz')
    mu, sd = ref['clean_mu'], ref['clean_sd']
    clean = np.vstack([(b - mu) / sd for b in raw])
    return clean, mu, sd, ref['ref_machine_index'], pieces


def make_gmm(K: int) -> GaussianMixture:
    return GaussianMixture(n_components=K, covariance_type='full', random_state=0,
                           reg_covar=1e-6, max_iter=200)


def fit_task(task):
    g, K = task
    try:
        clean, *_ = reference(g)
        t0 = time.perf_counter()
        gmm = make_gmm(K).fit(clean)
        fit_s = time.perf_counter() - t0
        labels = gmm.predict(clean)
        sizes = np.bincount(labels, minlength=K)
        b = pickle.dumps(gmm, protocol=pickle.HIGHEST_PROTOCOL)
        (OUT / 'gmm' / f'g{g}_K{K}.pkl').write_bytes(b)
        return dict(group=g, K=K, status='ok', n_ref_frames=len(clean),
                    bic=float(gmm.bic(clean)), aic=float(gmm.aic(clean)),
                    mean_ll=float(gmm.score(clean)), min_cluster=int(sizes.min()),
                    eligible=bool(sizes.min() >= MIN_FRAMES), converged=bool(gmm.converged_),
                    n_iter=int(gmm.n_iter_), fit_s=fit_s, model_bytes=len(b),
                    n_params=int(gmm._n_parameters()),
                    peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)
    except Exception as e:
        return dict(group=g, K=K, status=f'error: {type(e).__name__}: {e}',
                    trace=traceback.format_exc())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--K', nargs='*', type=int, default=list(K_GRID))
    args = ap.parse_args()
    (OUT / 'gmm').mkdir(parents=True, exist_ok=True)
    (OUT / 'logs').mkdir(parents=True, exist_ok=True)
    log = OUT / 'logs' / 'fit_k.jsonl'
    done = set()
    if log.exists():
        for line in log.read_text().splitlines():
            r = json.loads(line)
            if r['status'] == 'ok':
                done.add((r['group'], r['K']))
    tasks = sorted([(g, K) for g in gr.GROUPS for K in args.K if (g, K) not in done],
                   key=lambda t: (-t[1], -t[0]))          # big K first (load balance)
    with mp.get_context('spawn').Pool(args.workers, maxtasksperchild=1) as pool, open(log, 'a') as f:
        for r in pool.imap_unordered(fit_task, tasks):
            f.write(json.dumps(r) + '\n')
            f.flush()
            print(json.dumps({k: v for k, v in r.items() if k != 'trace'}), flush=True)


if __name__ == '__main__':
    main()
