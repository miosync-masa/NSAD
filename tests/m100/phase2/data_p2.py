"""M100 Phase 2 (Rack 30) — unified dataset, temporal split, calibration and relational adapters.

Plan: ``doc/explorations/experiment_plan_m100_phase2.md`` (frozen before any model fit).

This is the Rack-30 counterpart of ``tests/m100/phase1/data_p1.py``. The *definitions* are taken
from Phase 1 by direct import, not by copying: the 20 core features (``DIRECT``, ``DERIVED``), the
four relations, the subsystem map, the resolution override, the block constants, the calibration
dataclass and the relational fit are all the Phase 1 objects. What this module re-implements is
only what is rack-specific:

* the rack-30 file loader (Phase 0's ``node_files`` scans ``rack0`` and ``other`` only);
* the normal-candidate rule, applied to **rack 30's own** labels and availability;
* the temporal split, computed from **rack 30's own** normal-candidate frame times.

**No Rack 0 Phase 1 result is read here.** The frozen split constants below were computed by
``python -m tests.m100.phase2.data_p2 --freeze`` from rack-30 label and availability data only,
before any model was fitted, and are then literals. Nothing in this module reads an evaluation
frame or an evaluation-period label to estimate a parameter.
"""

from __future__ import annotations

import re
import sys

import numpy as np
import pandas as pd

from tests.m100.phase0.m100_data import REPO_ROOT
from tests.m100.phase1.data_p1 import (  # identical definitions, imported not copied
    BLOCK, DERIVED, DIRECT, FEATS, GROUP, MIN_BLOCK, N_STRATA, RELATIONS,
    RESOLUTION_OVERRIDE, SEED_BLOCKS, SUBSYSTEMS, NodeCalibration, RelationalModel,
    calibrate_node, fit_relational, members, runs, save_json, stratified_sample,
)

RACK = 30
ANOM = REPO_ROOT / 'M100' / 'anomaly_7541722' / f'rack{RACK}'
RES = REPO_ROOT / 'results' / 'm100_phase2'
CACHE = RES / 'cache'                     # gitignored
FIG = REPO_ROOT / 'doc' / 'figures' / 'm100_phase2'
STEP = pd.Timedelta('15min')

# ---------------------------------------------------------------- normal candidates (plan §4)
# The Phase 0 rule (audit_m100.py), applied to rack 30: a frame is a normal candidate if it is
# present, its Nagios label is exactly 0, no core feature is NaN, and it is at least
# NORMAL_BUFFER away from any frame that is absent, anomalous, unlabelled or feature-incomplete.
# Only runs of at least NORMAL_MIN_LEN are kept.
NORMAL_BUFFER = pd.Timedelta('6h')
NORMAL_MIN_LEN = pd.Timedelta('24h')

# ---------------------------------------------------------------- frozen split (plan §5)
# 60% / 80% quantiles of the pooled rack-30 normal-candidate frame times (18 nodes), rounded down
# to 00:00 UTC, with the same 7-day guard as Phase 1 (>= the longest scorer lookback,
# 500 + 125 + 1 frames = 6.5 d). Written by --freeze; see plan §5.1.
B_CAL = pd.Timestamp('2021-12-12', tz='UTC')
B_EVAL = pd.Timestamp('2022-05-02', tz='UTC')
GUARD = pd.Timedelta('7D')


def node_files() -> dict:
    return {int(f.stem): f for f in sorted(ANOM.glob('*.parquet'), key=lambda p: int(p.stem))}


NODES = tuple(node_files())


def load_node(n: int) -> pd.DataFrame:
    return pd.read_parquet(node_files()[n])


def period_of(idx: pd.DatetimeIndex) -> np.ndarray:
    p = np.where(idx < B_CAL, 'ref', np.where(idx < B_EVAL, 'cal', 'eval')).astype(object)
    g = (((idx >= B_CAL - GUARD) & (idx < B_CAL + GUARD))
         | ((idx >= B_EVAL - GUARD) & (idx < B_EVAL + GUARD)))
    p[g] = 'guard'
    return p


def normal_candidate(out: pd.DataFrame) -> np.ndarray:
    """Phase 0's normal-candidate rule on one node's full grid (returns a boolean array)."""
    lab = out['label']
    bad = (~out.present.values) | (lab.fillna(-1).values > 0) | lab.isna().values | (~out.core_ok.values)
    ok = (lab.fillna(-1).values == 0) & out.present.values & out.core_ok.values
    buf = int(NORMAL_BUFFER / STEP)
    idx = np.flatnonzero(bad)
    if len(idx):
        near = np.zeros(len(out), bool)
        for k in idx:
            near[max(0, k - buf):k + buf + 1] = True
        ok &= ~near
    nc = np.zeros(len(out), bool)
    for s, e in runs(ok):
        if (e - s) * STEP >= NORMAL_MIN_LEN:
            nc[s:e] = True
    return nc


def build_node(n: int) -> pd.DataFrame:
    """Full 15-min grid of rack-30 node n: the same 20 core features as Phase 1, availability
    flags, labels, normal candidates and the frozen period split. Missing rows are NOT filled."""
    d = load_node(n).set_index('timestamp')
    idx = pd.date_range(d.index.min(), d.index.max(), freq=STEP)
    out = pd.DataFrame(index=idx)
    out['present'] = idx.isin(d.index)
    d = d.reindex(idx)
    for f in DIRECT:
        out[f] = d[f'{f}_avg']
    for f, (_, _, rx) in DERIVED.items():
        m = members(d.columns, rx)
        out[f] = d[[f'{x}_avg' for x in m]].mean(axis=1, skipna=False)
        out[f'_nmembers_{f}'] = len(m)
    feats_all = [c for c in d.columns if c != 'value']
    out['all_feature_nan'] = d[feats_all].isna().all(axis=1) & out.present
    out['core_ok'] = out[FEATS].notna().all(axis=1) & out.present
    out['label'] = d['value'].astype('float')
    fans = [c for c in d.columns if re.match(r'^fan\d+_\d+_min$', c)]
    out['fan_min_rpm_min'] = d[fans].min(axis=1)
    out['power_off_like'] = (d[fans].max(axis=1) < 100) & out.present
    for c in fans:
        out[c] = d[c]
    out['nc'] = normal_candidate(out) & out.core_ok.values
    out['period'] = period_of(idx)
    out['node'] = n
    return out


def obs_state(df: pd.DataFrame) -> pd.Series:
    """Mutually exclusive observation state per grid row (the Phase 1 §5.2 definition)."""
    s = pd.Series('nagios_ok', index=df.index, dtype=object)
    s[df.label == 2] = 'nagios_critical'
    s[df.label == 3] = 'nagios_unknown'
    s[df.label == 1] = 'nagios_warning'
    s[df.label.isna()] = 'nagios_label_unavailable'
    s[df.present & ~df.core_ok] = 'physical_data_unavailable'
    s[~df.present] = 'physical_data_unavailable'
    s[df.power_off_like] = 'power_off_like'
    return s


def load_all(rebuild: bool = False) -> dict:
    CACHE.mkdir(parents=True, exist_ok=True)
    out = {}
    for n in NODES:
        p = CACHE / f'node{n}.parquet'
        if rebuild or not p.exists():
            build_node(n).to_parquet(p)
        out[n] = pd.read_parquet(p)
    return out


def node_blocks(df: pd.DataFrame, period: str = 'ref') -> list:
    """Contiguous normal-candidate blocks (start,end) inside `period`; never crosses a gap."""
    m = df.nc.values & (df.period.values == period)
    out = []
    for s, e in runs(m):
        for a in range(s, e, BLOCK):
            b = min(a + BLOCK, e)
            if b - a >= MIN_BLOCK:
                out.append((a, b))
    return out


def raw_resolution(nodes=None, before=None) -> dict:
    """Resolution from the raw `_min` columns of the rack-30 files (reference period only)."""
    nodes = list(nodes or NODES)
    before = before if before is not None else B_CAL - GUARD
    acc = {}
    for n in nodes:
        d = load_node(n)
        d = d[d.timestamp < before]
        for f in FEATS:
            cols = ([f'{f}_min'] if f in DIRECT
                    else [f'{m}_min' for m in members(d.columns, DERIVED[f][2])])
            v = d[cols].values.ravel()
            v = v[np.isfinite(v)]
            acc.setdefault(f, []).append(np.unique(np.round(v, 6)))
    res = {}
    for f in FEATS:
        if f in RESOLUTION_OVERRIDE:
            res[f] = RESOLUTION_OVERRIDE[f]
            continue
        u = np.unique(np.concatenate(acc[f]))
        g = np.diff(u)
        g = g[g > 1e-9]
        res[f] = float(np.median(g)) if len(g) else 1.0
    return res


# ---------------------------------------------------------------- freeze helper (run once)
def freeze_split() -> dict:
    """Compute the 60/80% split boundaries from rack-30 normal-candidate frame times alone.

    Run BEFORE any model fit. Uses labels and availability only; no feature value, no model,
    no Rack 0 Phase 1 result."""
    ts = []
    per = {}
    for n in NODES:
        d = load_node(n).set_index('timestamp')
        idx = pd.date_range(d.index.min(), d.index.max(), freq=STEP)
        o = pd.DataFrame(index=idx)
        o['present'] = idx.isin(d.index)
        d2 = d.reindex(idx)
        for f in DIRECT:
            o[f] = d2[f'{f}_avg']
        for f, (_, _, rx) in DERIVED.items():
            o[f] = d2[[f'{x}_avg' for x in members(d2.columns, rx)]].mean(axis=1, skipna=False)
        o['core_ok'] = o[FEATS].notna().all(axis=1) & o.present
        o['label'] = d2['value'].astype('float')
        nc = normal_candidate(o) & o.core_ok.values
        per[n] = int(nc.sum())
        ts.append(idx[nc])
    # `.values` on a tz-aware index drops the tz, so re-localize: the instants are UTC
    t = pd.DatetimeIndex(np.concatenate([x.values for x in ts])).tz_localize('UTC').sort_values()
    q = {p: t[int(np.floor(p * (len(t) - 1)))].floor('D') for p in (0.60, 0.80)}
    return dict(n_frames=len(t), per_node=per, first=t[0], last=t[-1],
                B_CAL=q[0.60], B_EVAL=q[0.80])


if __name__ == '__main__':
    if '--freeze' in sys.argv:
        f = freeze_split()
        print(f"normal-candidate frames: {f['n_frames']:,} over {len(f['per_node'])} nodes")
        print(f"span {f['first']} .. {f['last']}")
        print(f"B_CAL  = {f['B_CAL']}")
        print(f"B_EVAL = {f['B_EVAL']}")
        for n, v in f['per_node'].items():
            print(f'  node {n}: {v:,}')
