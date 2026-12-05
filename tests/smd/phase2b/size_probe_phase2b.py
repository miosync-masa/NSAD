"""Phase 2B — B0 size probe (plan §3.1/§5 H5): refit Phase 2A A2 for every
machine (fit only, original path), measure the serialized artifact size and
check the fitted summary reproduces the saved Phase 2A A2 fit.

Usage::  python -m tests.smd.phase2b.size_probe_phase2b
"""

from __future__ import annotations

import os

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import json            # noqa: E402
import resource        # noqa: E402
import time            # noqa: E402

import numpy as np     # noqa: E402
import pandas as pd    # noqa: E402

from tests.smd.paths import REPO_ROOT                       # noqa: E402
from tests.smd.phase2a.block_nsad import BlockNSAD           # noqa: E402
from tests.smd.phase2a.run_phase2a import reference_blocks   # noqa: E402
from tests.smd.phase2b.group_nsad import dumps, model_artifact  # noqa: E402
from tests.smd.smd_datasets import machine_ids               # noqa: E402

OUT = REPO_ROOT / 'results' / 'smd_phase2b'
P2A = REPO_ROOT / 'results' / 'smd_phase2a' / 'per_machine'


def main():
    f = OUT / 'b0_size_probe.csv'
    done = set(pd.read_csv(f).machine) if f.exists() else set()
    for mi, m in enumerate(machine_ids()):
        if m in done:
            continue
        _, pieces, blocks = reference_blocks(m, mi, 'A2')
        t0 = time.perf_counter()
        model = BlockNSAD().fit_blocks(blocks, lookback_train=np.zeros((0, 38)))
        fit_s = time.perf_counter() - t0
        s = model.fitted_summary()
        ref = json.loads((P2A / f'{m}_A2_nsad.json').read_text())
        rel = 0.0
        for k, d in ref['thresholds_per_regime'].items():
            for n, v in d.items():
                w = s['thresholds_per_regime'][int(k)][n]
                if np.isfinite(v):
                    rel = max(rel, abs(w - v) / max(abs(v), 1e-300))
                elif v != w:
                    rel = np.inf
        b = dumps(model_artifact(model))
        row = dict(machine=m, condition='A2', n_ref_frames=int(sum(len(x) for x in blocks)),
                   model_bytes=len(b), fit_s=fit_s,
                   process_peak_rss_mb_cumulative=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
                   reproduces_K=s['K_eff'] == ref['K_eff'],
                   reproduces_ll_floor=s['ll_floor'] == ref['ll_floor'],
                   max_rel_threshold_diff=rel)
        pd.DataFrame([row]).to_csv(f, mode='a', header=not f.exists(), index=False)
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
