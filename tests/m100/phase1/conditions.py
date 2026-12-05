"""M100 Phase 1 — the five M1 conditions as feature matrices, and the reference budgets.

Plan: doc/explorations/experiment_plan_m100_phase1.md (§6 conditions, §7 budgets).

A condition turns the per-node 20-feature frame into the matrix the unchanged NSAD/GMM core
consumes. Only reference-period normal-candidate frames are used to estimate anything.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tests.m100.phase1 import data_p1 as dp

CONDITIONS = ('M1-I', 'M1-A', 'M1-B', 'M1-C1', 'M1-C2')
REL_COLS = [r[0] for r in dp.RELATIONS]


def ref_normal(D: dict, nodes=dp.NODES, period='ref') -> dict:
    """node -> DataFrame of that period's normal-candidate frames (20 features)."""
    out = {}
    for n in nodes:
        d = D[n]
        m = d.nc.values & (d.period.values == period)
        out[n] = d.loc[m, dp.FEATS]
    return out


def fit_adapters(D: dict, nodes=dp.NODES):
    """Reference-period calibration per node + the shared relational model (§6)."""
    res = dp.raw_resolution(nodes)
    ref = ref_normal(D, nodes)
    cal = {n: dp.calibrate_node(n, ref[n], res, 'reference_normal_candidates') for n in nodes}
    rel = dp.fit_relational(ref, res)
    return res, cal, rel


def matrix(cond: str, X: pd.DataFrame, node: int, cal: dict, rel, alpha_override=None) -> np.ndarray:
    """Feature matrix of one node's frames under `cond`."""
    if cond in ('M1-I', 'M1-A'):
        return X[dp.FEATS].to_numpy(float)
    Z = cal[node].apply(X)
    if cond == 'M1-B':
        return Z.to_numpy(float)
    R = rel.residuals(X, node, alpha_override)
    if cond == 'M1-C1':
        return R.to_numpy(float)
    if cond == 'M1-C2':
        return pd.concat([Z, R], axis=1).to_numpy(float)
    raise ValueError(cond)


def columns(cond: str) -> list:
    if cond in ('M1-I', 'M1-A', 'M1-B'):
        return list(dp.FEATS)
    if cond == 'M1-C1':
        return list(REL_COLS)
    return list(dp.FEATS) + list(REL_COLS)


# ------------------------------------------------------------------ budgets (§7)
def blocks_per_node(D: dict, nodes=dp.NODES, period='ref') -> dict:
    return {n: dp.node_blocks(D[n], period) for n in nodes}


def budget(D: dict, kind: str, nodes=dp.NODES) -> dict:
    """kind: 'all' (M1-I / matched-per-node) or 'compact' (equal quota, total ~ median N_i).

    Returns node -> list of (start,end) row positions into D[node]."""
    bl = blocks_per_node(D, nodes)
    if kind == 'all':
        return bl
    if kind != 'compact':
        raise ValueError(kind)
    n_i = {n: sum(b - a for a, b in bl[n]) for n in nodes}
    quota = int(np.median(list(n_i.values())) / len(nodes))
    rng = np.random.default_rng(dp.SEED_BLOCKS)
    return {n: dp.stratified_sample(bl[n], D[n].index, quota, rng) for n in nodes}


def frames(D: dict, sel: dict, cond: str, cal: dict, rel, nodes=dp.NODES) -> list:
    """Reference blocks as a list of matrices (one per contiguous block), block order fixed."""
    out = []
    for n in nodes:
        d = D[n]
        for a, b in sel[n]:
            out.append(matrix(cond, d.iloc[a:b], n, cal, rel))
    return out


def block_manifest(D: dict, sel: dict, nodes=dp.NODES) -> pd.DataFrame:
    rows = []
    for n in nodes:
        d = D[n]
        for a, b in sel[n]:
            rows.append(dict(node=n, start=d.index[a], end=d.index[b - 1], frames=b - a,
                             start_pos=a, end_pos=b))
    return pd.DataFrame(rows)
