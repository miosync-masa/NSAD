"""M100 Phase 2 (Rack 30) — the pre-registered conditions as feature matrices, and the budgets.

Plan: ``doc/explorations/experiment_plan_m100_phase2.md`` §6 (conditions), §7 (budgets).

The two conditions are the two *extremes* of the Phase 1 design — one shared model over the whole
rack on raw features, and one model per node — declared here because they bracket the
shared/individual axis, **not** because of how any Rack 0 Phase 1 condition scored. The matrix
arithmetic is Phase 1's, reached by import.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tests.m100.phase2 import data_p2 as dp

CONDITIONS = ('P2-A', 'P2-I')
REL_COLS = [r[0] for r in dp.RELATIONS]


def ref_normal(D: dict, nodes=None, period='ref') -> dict:
    out = {}
    for n in (nodes or dp.NODES):
        d = D[n]
        m = d.nc.values & (d.period.values == period)
        out[n] = d.loc[m, dp.FEATS]
    return out


def fit_adapters(D: dict, nodes=None):
    """Reference-period calibration per node + the shared relational model."""
    nodes = list(nodes or dp.NODES)
    res = dp.raw_resolution(nodes)
    ref = ref_normal(D, nodes)
    cal = {n: dp.calibrate_node(n, ref[n], res, 'reference_normal_candidates') for n in nodes}
    rel = dp.fit_relational(ref, res)
    return res, cal, rel


def matrix(cond: str, X: pd.DataFrame, node: int, cal: dict, rel, alpha_override=None) -> np.ndarray:
    if cond in ('P2-A', 'P2-I'):
        return X[dp.FEATS].to_numpy(float)
    raise ValueError(cond)


def columns(cond: str) -> list:
    return list(dp.FEATS)


def blocks_per_node(D: dict, nodes=None, period='ref') -> dict:
    return {n: dp.node_blocks(D[n], period) for n in (nodes or dp.NODES)}


def budget(D: dict, kind: str, nodes=None) -> dict:
    """kind: 'all' (P2-I / matched-per-node) or 'compact' (equal quota, total ~ median N_i)."""
    nodes = list(nodes or dp.NODES)
    bl = blocks_per_node(D, nodes)
    if kind == 'all':
        return bl
    if kind != 'compact':
        raise ValueError(kind)
    n_i = {n: sum(b - a for a, b in bl[n]) for n in nodes}
    quota = int(np.median(list(n_i.values())) / len(nodes))
    rng = np.random.default_rng(dp.SEED_BLOCKS)
    return {n: dp.stratified_sample(bl[n], D[n].index, quota, rng) for n in nodes}


def frames(D: dict, sel: dict, cond: str, cal: dict, rel, nodes=None) -> list:
    out = []
    for n in (nodes or dp.NODES):
        d = D[n]
        for a, b in sel[n]:
            out.append(matrix(cond, d.iloc[a:b], n, cal, rel))
    return out


def block_manifest(D: dict, sel: dict, nodes=None) -> pd.DataFrame:
    rows = []
    for n in (nodes or dp.NODES):
        d = D[n]
        for a, b in sel[n]:
            rows.append(dict(node=n, start=d.index[a], end=d.index[b - 1], frames=b - a,
                             start_pos=a, end_pos=b))
    return pd.DataFrame(rows)
