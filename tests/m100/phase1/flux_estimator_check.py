"""M100 Phase 1 — §13.6/§13.7 net-flux estimator check (deviation D12).

Post-freeze verification at the user's request, raised by a reader of the published
`cofire.py`. It reads only the pass 2 `--scorers` caches. **Nothing in `cofire.py` is
changed and no published result is overwritten**: every output of this module is a new
`flux_estimator_*.csv`, and the published value is carried in the same row as the
estimator it is compared against.

The defect
----------
`cofire.net_flux` forms ``J_ab = pi_a T_ab - pi_b T_ba`` with

* ``pi`` from **every present frame** (``occ``), and
* ``T`` conditioned on **having a valid successor at the lag** (``T = C / C.sum(1)``),

so ``pi_a T_ab = pi_a C_ab / tot_a``, which equals ``C_ab / C.sum()`` only when
``pi_a = tot_a / sum(tot)``. With missing frames it does not, because an occurrence
whose successor falls in a hole (or past the end of the node's record) is counted in
``occ`` but in no row of ``C``.

Write ``r = (occ_a / tot_a) / (occ_b / tot_b)``, the ratio of the two states' chances of
having a valid successor. Then ``J_pub`` has the sign of ``r C_ab - C_ba`` while the
count asymmetry has the sign of ``C_ab - C_ba``, so, whenever both directions are
observed and ``r`` is defined, the published direction is reversed exactly when

    (C_ab - C_ba) (r C_ab - C_ba) < 0

which has **two branches**: ``C_ab < C_ba`` with ``r > C_ba/C_ab > 1``, and
``C_ab > C_ba`` with ``r < C_ba/C_ab < 1``. A separate case of the same mismatch is a
tie, ``C_ab == C_ba``: the count asymmetry is zero but ``J_pub`` is not, so the published
`flux_per_node`, whose only guard is ``n_ab == 0 and n_ba == 0``, gives a tied node a
direction and scores it as agreement or disagreement.

The estimator compared against
------------------------------
Using the exit-eligible occupancy ``pi_a = tot_a / sum(tot)`` makes ``pi_a T_ab`` equal
``C_ab / C.sum()`` identically, so the flux reduces to ``(C - C.T) / C.sum()``. This is
not a different quantity; it is the same quantity with the two factors put on the same
population. It is **not** a censoring model: where missingness is state-dependent
neither form is adequate, and `flux_estimator_state_retention.csv` is the diagnostic
that says whether that is the case.

Usage::  python -m tests.m100.phase1.flux_estimator_check
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tests.m100.phase1 import data_p1 as dp
from tests.m100.phase1.cofire import LAGS_H, NAMES, grids, load, net_flux, state_label

CONDS = ('M1-A', 'M1-B', 'M1-C1', 'M1-C2', 'M1-I')
CHANNELS = (('native_T0', 'T0'), ('T1', 'T1'))      # (published channel label, load() key)
VIEWS = (('state6', 'state', 64), ('state7_with_unknown', 'state7', 128))
TRIANGLE = ((0, 40), (32, 40), (0, 32))             # none / recon+struct / struct, as emitted a<b


def tally(G: dict, n_states: int, L: int):
    """Count matrix at lag L, all-frame occupancy, and exit-eligible occupancy."""
    C = np.zeros((n_states, n_states), np.int64)
    occ = np.zeros(n_states, np.int64)
    for _, a in G.values():
        v = a[a >= 0]
        np.add.at(occ, v, 1)
        if len(a) <= L:
            continue
        x, y = a[:-L], a[L:]
        ok = (x >= 0) & (y >= 0)
        np.add.at(C, (x[ok], y[ok]), 1)
    return C, occ, C.sum(1)


def J_published(C, occ):
    tot = C.sum(1)
    pi = occ / max(occ.sum(), 1)
    T = np.divide(C, tot[:, None], out=np.full(C.shape, np.nan), where=tot[:, None] > 0)
    return np.nan_to_num(pi[:, None] * T - pi[None, :] * T.T)


def J_exit_eligible(C):
    s = C.sum()
    return (C - C.T) / s if s else np.zeros(C.shape, float)


def branch(c_ab: int, c_ba: int, r: float) -> str:
    """Which of the two reversal branches, or the tie case, a pair sits in."""
    t, p = c_ab - c_ba, r * c_ab - c_ba
    if t == 0:
        return 'tie_given_a_direction' if p != 0 else 'tie'
    if t * p >= 0:
        return 'same_direction'
    return 'reversed_n_ab_lt_n_ba' if t < 0 else 'reversed_n_ab_gt_n_ba'


def minimal_counterexample() -> pd.DataFrame:
    """A _ B A B A at lag 1: A->B once, B->A twice, yet the published flux is +0.20."""
    a = np.array([0, -1, 1, 0, 1, 0])
    G = {0: (np.arange(len(a)), a)}
    f = net_flux(G, 'minimal', 'demo', 2, 0.25, 'counterexample')
    C, occ, tot = tally(G, 2, 1)
    r = (occ[0] / tot[0]) / (occ[1] / tot[1])
    row = dict(sequence='A _ B A B A', lag_frames=1, n_ab=int(C[0, 1]), n_ba=int(C[1, 0]),
               occ_a=int(occ[0]), occ_b=int(occ[1]), tot_a=int(tot[0]), tot_b=int(tot[1]),
               survival_ratio_r=float(r), J_published=float(f.J_ab.iloc[0]),
               J_exit_eligible=float(J_exit_eligible(C)[0, 1]),
               branch=branch(int(C[0, 1]), int(C[1, 0]), float(r)))
    assert abs(row['J_published'] - 0.2) < 1e-12
    assert abs(row['J_exit_eligible'] + 1 / 3) < 1e-12
    return pd.DataFrame([row])


def main() -> None:
    scan, flips, tri, nodes, abl, keep = [], [], [], [], [], []
    for cond in CONDS:
        for chan, key in CHANNELS:
            S = load(cond, key)
            if S is None:
                continue
            F0 = np.column_stack([S[f'f_{x}'].values for x in NAMES])
            pernode = {int(n): grids(g, 'state') for n, g in S.groupby('node')}

            for view, col, ns in VIEWS:
                G = grids(S, col)
                nb = 7 if ns > 64 else 6
                for h in LAGS_H:
                    L = int(round(h * 4))
                    C, occ, tot = tally(G, ns, L)
                    Jp, Jq = J_published(C, occ), J_exit_eligible(C)
                    iu = np.triu_indices(ns, 1)
                    p, q = Jp[iu], Jq[iu]
                    nz = (p != 0) | (q != 0)
                    if not nz.any():
                        continue
                    rev = (np.sign(p) * np.sign(q) < 0) & nz
                    rank = (-np.abs(q)).argsort().argsort() + 1
                    scan.append(dict(condition=cond, channel=chan, view=view, lag_h=h,
                                     n_pairs=int(nz.sum()), n_reversed=int(rev.sum()),
                                     truncated_pct=100 * (1 - C.sum() / max(occ.sum(), 1)),
                                     sum_abs_J_published=float(np.abs(p).sum()),
                                     sum_abs_J_exit_eligible=float(np.abs(q).sum())))
                    for i in np.nonzero(rev)[0]:
                        a, b = int(iu[0][i]), int(iu[1][i])
                        r = ((occ[a] / tot[a]) / (occ[b] / tot[b])
                             if tot[a] and tot[b] and occ[b] else np.nan)
                        flips.append(dict(
                            condition=cond, channel=chan, view=view, lag_h=h,
                            state_a=a, state_b=b, label_a=state_label(a, nb),
                            label_b=state_label(b, nb), n_ab=int(C[a, b]), n_ba=int(C[b, a]),
                            abs_count_difference=int(abs(C[a, b] - C[b, a])),
                            survival_ratio_r=float(r), branch=branch(int(C[a, b]), int(C[b, a]), r),
                            J_published=float(p[i]), J_exit_eligible=float(q[i]),
                            rank_by_abs_J=int(rank[i]),
                            share_of_sum_abs_J=float(abs(q[i]) / np.abs(q[nz]).sum())))

            # the three triangle edges, at the lag the §13.7 claim is made at
            G6 = grids(S, 'state')
            C, occ, tot = tally(G6, 64, 1)
            Jp, Jq = J_published(C, occ), J_exit_eligible(C)
            for a, b in TRIANGLE:
                r = (occ[a] / tot[a]) / (occ[b] / tot[b]) if tot[a] and tot[b] else np.nan
                tri.append(dict(condition=cond, channel=chan, lag_h=0.25,
                                label_a=state_label(a), label_b=state_label(b),
                                n_ab=int(C[a, b]), n_ba=int(C[b, a]),
                                survival_ratio_r=float(r),
                                J_published=float(Jp[a, b]), J_exit_eligible=float(Jq[a, b]),
                                direction_unchanged=bool(np.sign(Jp[a, b]) == np.sign(Jq[a, b]))))

            # per-node reproducibility, with ties separated from absences
            pub = pd.read_csv(dp.RES / 'state_net_flux_per_node.csv')
            pub = pub[(pub.condition == cond) & (pub.channel == chan)]
            for _, rw in pub.iterrows():
                a, b = int(rw.state_a), int(rw.state_b)
                pooled = np.sign(Jq[a, b])
                ag = dis = tie = absent = 0
                for Gn in pernode.values():
                    Cn, _, _ = tally(Gn, 64, 1)
                    if Cn[a, b] == 0 and Cn[b, a] == 0:
                        absent += 1
                    elif Cn[a, b] == Cn[b, a]:
                        tie += 1
                    elif np.sign(Cn[a, b] - Cn[b, a]) == pooled:
                        ag += 1
                    else:
                        dis += 1
                nodes.append(dict(condition=cond, channel=chan, lag_h=0.25,
                                  label_a=state_label(a), label_b=state_label(b),
                                  nodes_total=len(pernode), nodes_agree=ag, nodes_disagree=dis,
                                  nodes_tied=tie, nodes_pair_absent=absent,
                                  agreement_among_determined=(ag / (ag + dis)) if ag + dis else np.nan,
                                  published_nodes_agree=int(rw.nodes_agree),
                                  published_nodes_determined=int(rw.nodes_determined),
                                  published_agreement=float(rw.agreement)))

            # ablation of the redundant pair, both estimators
            pubc = pd.read_csv(dp.RES / 'state_alphabet_collapse.csv')
            for drop in ('recon', 'struct'):
                d = NAMES.index(drop)
                res = {}
                for tag in ('full', 'dropped'):
                    F = F0.copy()
                    if tag == 'dropped':
                        F[:, d] = False
                    T = S.copy()
                    T['s'] = (F * (1 << np.arange(6))).sum(axis=1).astype(int)
                    Cx, occx, _ = tally(grids(T, 's'), 64, 1)
                    res[tag] = (np.abs(J_published(Cx, occx)).sum() / 2,
                                np.abs(J_exit_eligible(Cx)).sum() / 2,
                                int(((np.triu(Cx, 1) + np.tril(Cx, -1)) > 0).sum()))
                qq = pubc[(pubc.condition == cond) & (pubc.channel == chan) & (pubc.dropped == drop)]
                abl.append(dict(condition=cond, channel=chan, dropped=drop,
                                published_flux_retained=float(qq.flux_retained.iloc[0]) if len(qq) else np.nan,
                                flux_retained_published_estimator=res['dropped'][0] / res['full'][0],
                                flux_retained_exit_eligible=res['dropped'][1] / res['full'][1],
                                transitions_retained=res['dropped'][2] / res['full'][2]))

            # Rack 30 diagnostic: per state, what share of its frames has a valid successor
            for h in (0.25, 12.0):
                L = int(round(h * 4))
                C, occ, tot = tally(G6, 64, L)
                for s in np.nonzero(occ)[0]:
                    keep.append(dict(condition=cond, channel=chan, lag_h=h, state=int(s),
                                     label=state_label(int(s)), occupied_frames=int(occ[s]),
                                     exit_eligible_frames=int(tot[s]),
                                     share_retained=tot[s] / occ[s]))

    out = {'flux_estimator_minimal_counterexample': minimal_counterexample(),
           'flux_estimator_scan': pd.DataFrame(scan),
           'flux_estimator_reversed_pairs': pd.DataFrame(flips),
           'flux_estimator_triangle': pd.DataFrame(tri),
           'flux_estimator_per_node': pd.DataFrame(nodes),
           'flux_estimator_ablation': pd.DataFrame(abl),
           'flux_estimator_state_retention': pd.DataFrame(keep)}
    dp.RES.mkdir(parents=True, exist_ok=True)
    for name, df in out.items():
        p = dp.RES / f'{name}.csv'
        assert not p.exists() or p.stat().st_size, p
        df.to_csv(p, index=False)
        print(f'{p.name:52s} {len(df):6d} rows')


if __name__ == '__main__':
    main()
