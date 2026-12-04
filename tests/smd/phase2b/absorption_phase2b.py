"""Phase 2B — regime × machine composition and cross-machine absorption audit
(plan §5 H4). Descriptive; nothing here feeds back into any setting.

Inputs: per_group/g{g}_{cond}_ref.npz (in-sample regime + machine of every
reference frame, shared normalization), per_machine predictions, and
event_table.csv from evaluate_phase2b.

Outputs (results/smd_phase2b/):
  regime_machine_composition.csv   per (cond, group, regime): reference
                                   frames by machine, entropy, effective
                                   machines, dominant share, class
  regime_machine_summary.csv       per (cond, group): H(machine), H(machine|regime),
                                   normalized MI, counts of shared/mixed/specific
  cross_machine_absorption_audit.csv per flagged event (vs A1)

Usage::  python -m tests.smd.phase2b.absorption_phase2b
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from tests.smd.paths import REPO_ROOT
from tests.smd.phase2b import groups as gr
from tests.smd.smd_datasets import load_test

OUT = REPO_ROOT / 'results' / 'smd_phase2b'
PER, PERG = OUT / 'per_machine', OUT / 'per_group'


def H(p):
    p = np.asarray(p, float)
    p = p[p > 0] / p.sum()
    return float(-(p * np.log(p)).sum())


def classify(eff, dom):
    if dom >= 0.8:
        return 'machine-specific'
    if eff >= 2 and dom < 0.5:
        return 'shared'
    return 'mixed'


def nearest(Q, R, chunk=4096):
    """Min Euclidean distance from each row of Q to rows of R."""
    rn = np.einsum('ij,ij->i', R, R)
    out = np.full(len(Q), np.inf)
    for i in range(0, len(Q), 512):
        q = Q[i:i + 512]
        qn = np.einsum('ij,ij->i', q, q)
        best = np.full(len(q), np.inf)
        for j in range(0, len(R), chunk):
            d2 = qn[:, None] + rn[None, j:j + chunk] - 2.0 * q @ R[j:j + chunk].T
            best = np.minimum(best, d2.min(axis=1))
        out[i:i + 512] = np.sqrt(np.maximum(best, 0.0))
    return out


def main():
    comp, summ, aud = [], [], []
    ev = pd.read_csv(OUT / 'event_table.csv')
    for cond in gr.CONDITIONS:
        for g in gr.GROUPS:
            f = PERG / f'g{g}_{cond}_ref.npz'
            if not f.exists():
                continue
            ref = np.load(f)
            ms = gr.group_machines(g)
            lab, mi = ref['ref_regime'], ref['ref_machine_index']
            K = int(lab.max()) + 1
            T = np.zeros((K, len(ms)), int)
            np.add.at(T, (lab, mi), 1)
            # eval-normal test frames: regime by machine (same model)
            Te = np.zeros((K, len(ms)), int)
            for j, m in enumerate(ms):
                pf = PER / f'{m}_{cond}_nsad.npz'
                if pf.exists():
                    from tests.smd.phase2a import blocks as bk
                    from tests.smd.smd_datasets import load_labels, machine_ids
                    sp = bk.machine_split(machine_ids().index(m), m)
                    en = bk.eval_mask(sp) & (load_labels(m) == 0)
                    r = np.load(pf)['test_regimes'][en]
                    np.add.at(Te, (r, np.full(len(r), j)), 1)
            for k in range(K):
                row = T[k]
                eff = float(np.exp(H(row))) if row.sum() else 0.0
                dom = float(row.max() / row.sum()) if row.sum() else np.nan
                comp.append(dict(condition=cond, group=g, regime=k, n_ref_frames=int(row.sum()),
                                 regime_share=float(row.sum() / T.sum()),
                                 effective_machines=eff, dominant_machine=ms[int(row.argmax())],
                                 dominant_share=dom, regime_class=classify(eff, dom),
                                 eval_normal_frames=int(Te[k].sum()),
                                 eval_normal_effective_machines=float(np.exp(H(Te[k]))) if Te[k].sum() else 0.0,
                                 **{f'ref|{m}': int(row[j]) for j, m in enumerate(ms)},
                                 **{f'evalnormal|{m}': int(Te[k, j]) for j, m in enumerate(ms)}))
            hm = H(T.sum(axis=0))
            hmr = float(sum(T[k].sum() / T.sum() * H(T[k]) for k in range(K) if T[k].sum()))
            cls = [classify(float(np.exp(H(T[k]))), T[k].max() / T[k].sum()) for k in range(K) if T[k].sum()]
            summ.append(dict(condition=cond, group=g, K=K, n_machines=len(ms),
                             H_machine=hm, H_machine_given_regime=hmr,
                             normalized_MI=1.0 - hmr / hm if hm > 0 else np.nan,
                             n_shared=cls.count('shared'), n_mixed=cls.count('mixed'),
                             n_machine_specific=cls.count('machine-specific')))
            # ---- cross-machine absorption audit for flagged events -------------
            k = f'{cond}_vs_A1_absorption_flag'
            if k not in ev:
                continue
            fl = ev[(ev.group == g) & ev[k].astype(bool)]
            if fl.empty:
                continue
            mu, sd = ref['clean_mu'], ref['clean_sd']
            pieces = json.loads((PERG / f'g{g}_{cond}.json').read_text())['pieces']
            Rraw = np.vstack(gr.load_blocks([tuple(p) for p in pieces]))
            R = (Rraw - mu) / sd
            del Rraw
            for m, s in fl.groupby('machine'):
                j = ms.index(m)
                own, oth = R[mi == j], R[mi != j]
                te = (load_test(m) - mu) / sd
                p = np.load(PER / f'{m}_{cond}_nsad.npz')
                for _, e in s.iterrows():
                    Q = te[int(e.start):int(e.end)]
                    d_own, d_oth = nearest(Q, own), nearest(Q, oth)
                    rg = int(e[f'{cond}_majority_regime'])
                    row = T[rg]
                    aud.append(dict(
                        condition=cond, group=g, machine=m, event_index=int(e.event_index),
                        start=int(e.start), length=int(e.length),
                        flag_a_lost=bool(e[f'{cond}_vs_A1_flag_a_lost']),
                        flag_b_margin=bool(e[f'{cond}_vs_A1_flag_b_margin']),
                        flag_c_state2_to_0=bool(e[f'{cond}_vs_A1_flag_c_state2_to_0']),
                        flag_d_occupancy=bool(e[f'{cond}_vs_A1_flag_d_occupancy']),
                        A1_margin_median=float(e['A1_margin_median']),
                        cond_margin_median=float(e[f'{cond}_margin_median']),
                        A1_C_occupancy=float(e['A1_C_occupancy']),
                        cond_C_occupancy=float(e[f'{cond}_C_occupancy']),
                        majority_regime=rg, regime_class=classify(float(np.exp(H(row))), row.max() / row.sum()),
                        regime_own_machine_share=float(row[j] / row.sum()),
                        regime_dominant_machine=ms[int(row.argmax())],
                        mean_regime_responsibility=float(p['test_regime_confidence'][int(e.start):int(e.end)].mean()),
                        median_ll=float(np.median(p['test_log_likelihood'][int(e.start):int(e.end)])),
                        frac_nearest_ref_other_machine=float((d_oth < d_own).mean()),
                        median_nn_dist_own=float(np.median(d_own)),
                        median_nn_dist_other=float(np.median(d_oth)),
                        cross_machine_candidate=bool((d_oth < d_own).mean() > 0.5)))
            print(cond, g, 'audited', len(fl), flush=True)
    pd.DataFrame(comp).to_csv(OUT / 'regime_machine_composition.csv', index=False)
    pd.DataFrame(summ).to_csv(OUT / 'regime_machine_summary.csv', index=False)
    pd.DataFrame(aud).to_csv(OUT / 'cross_machine_absorption_audit.csv', index=False)
    print(pd.DataFrame(summ).to_string())


if __name__ == '__main__':
    main()
