"""Phase 2B baselines (plan §6): Phase 2A baseline configurations, fitted ONCE
per (group, condition) on the group reference and applied unchanged to every
machine of the group. Controls = Phase 2A A1/A2 baseline rows.

Usage::  python -m tests.smd.phase2b.baselines_phase2b
"""

from __future__ import annotations

import os

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import json            # noqa: E402
import time            # noqa: E402

import numpy as np     # noqa: E402
import pandas as pd    # noqa: E402
from sklearn.ensemble import IsolationForest   # noqa: E402

from tests.baselines.mspc_baselines import MSPCModel          # noqa: E402
from tests.smd.baselines import robust_z                       # noqa: E402
from tests.smd.paths import REPO_ROOT                          # noqa: E402
from tests.smd.phase2a import blocks as bk                     # noqa: E402
from tests.smd.phase2a.evaluate_phase2a import metrics_for     # noqa: E402
from tests.smd.phase2b import groups as gr                     # noqa: E402
from tests.smd.smd_datasets import label_events, load_labels, load_test, machine_ids  # noqa: E402

OUT = REPO_ROOT / 'results' / 'smd_phase2b'
P2A = REPO_ROOT / 'results' / 'smd_phase2a'
METHODS = ('robust_z', 'hotelling_t2', 'pca_spe', 'isolation_forest', 'gmm_likelihood_only')


def main():
    rows = []
    for cond in gr.CONDITIONS:
        for g in gr.GROUPS:
            mf = OUT / 'per_group' / f'g{g}_{cond}.json'
            if not mf.exists():
                print('missing', cond, g)
                continue
            t0 = time.perf_counter()
            pieces = [tuple(p) for p in json.loads(mf.read_text())['pieces']]
            ref = np.vstack(gr.load_blocks(pieces))
            mu, sd = ref.mean(axis=0), ref.std(axis=0) + 1e-10
            zr = (ref - mu) / sd
            rz = robust_z(ref)
            ms = MSPCModel().fit(zr)
            iso = IsolationForest(n_estimators=100, max_samples='auto', random_state=0).fit(zr)
            sref = {'robust_z': rz(ref), 'hotelling_t2': ms.t2(zr), 'pca_spe': ms.spe(zr),
                    'isolation_forest': -iso.score_samples(zr),
                    'gmm_likelihood_only': -np.load(OUT / 'per_group' / f'g{g}_{cond}_ref.npz')['ref_log_likelihood']}
            thr = {k: float(np.percentile(v, 99.0)) for k, v in sref.items()}
            fit_s = time.perf_counter() - t0
            for m in gr.group_machines(g):
                sp = bk.machine_split(machine_ids().index(m), m)
                te = load_test(m)
                zt = (te - mu) / sd
                y = load_labels(m).astype(int)
                em = bk.eval_mask(sp)
                en = em & (y == 0)
                events = label_events(y)
                p = np.load(OUT / 'per_machine' / f'{m}_{cond}_nsad.npz')
                ste = {'robust_z': rz(te), 'hotelling_t2': ms.t2(zt), 'pca_spe': ms.spe(zt),
                       'isolation_forest': -iso.score_samples(zt),
                       'gmm_likelihood_only': -p['test_log_likelihood']}
                for meth in METHODS:
                    r = dict(machine=m, group=g, condition=cond, method=meth, threshold=thr[meth],
                             ref_flag_rate=float((sref[meth] > thr[meth]).mean()),
                             group_fit_s=fit_s, n_ref_frames=len(ref))
                    r.update(metrics_for(ste[meth] > thr[meth], ste[meth], y, em, en, events))
                    rows.append(r)
            print(cond, g, 'baselines done', round(fit_s, 1), flush=True)
    df = pd.DataFrame(rows)
    a = pd.read_csv(P2A / 'baseline_comparison.csv')
    a = a[a.condition.isin(['A1', 'A2'])].copy()
    a['group'] = a.machine.map(gr.group_of)
    df = pd.concat([a, df], ignore_index=True)
    df.to_csv(OUT / 'baseline_comparison.csv', index=False)
    agg = df.groupby(['method', 'condition']).agg(
        auroc_median=('auroc', 'median'), auprc_median=('auprc', 'median'),
        f1_median=('f1', 'median'), fa_median=('fa_per_10k_normal', 'median'),
        worst_auroc=('auroc', 'min'), events_detected=('events_detected', 'sum'))
    agg.to_csv(OUT / 'baseline_summary.csv')
    print(agg.to_string())


if __name__ == '__main__':
    main()
