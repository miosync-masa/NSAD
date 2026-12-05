"""M100 Phase 1 — unified dataset, temporal split, calibration and relational adapters.

Plan: doc/explorations/experiment_plan_m100_phase1.md (frozen before any model fit).

Everything here is an INPUT ADAPTER in the sense of doc/architecture.md §13.1: it maps raw
15-min IPMI aggregates to the vectors the unchanged NSAD/GMM core consumes. No adapter reads
evaluation-period data or Nagios labels of the evaluation period to estimate a parameter.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from tests.m100.phase0.m100_data import REPO_ROOT, load_node

RES = REPO_ROOT / 'results' / 'm100_phase1'
CACHE = RES / 'cache'                     # gitignored
FIG = REPO_ROOT / 'doc' / 'figures' / 'm100_phase1'
P0 = REPO_ROOT / 'results' / 'm100_phase0'
NODES = (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 16, 17, 18, 19)
STEP = pd.Timedelta('15min')

# ---------------------------------------------------------------- frozen split (plan §5.1)
# 60% / 80% quantiles of the pooled Phase-0 normal-candidate frame times (16 nodes),
# rounded down to 00:00 UTC. Fixed from label/availability only, before any model fit.
B_CAL = pd.Timestamp('2021-12-25', tz='UTC')
B_EVAL = pd.Timestamp('2022-05-11', tz='UTC')
GUARD = pd.Timedelta('7D')               # >= max scorer lookback (500+125+1 frames = 6.5 d)

# ---------------------------------------------------------------- features (plan §4)
DIRECT = {  # feature -> (group, unit, documented description)
    'total_power': ('Node Power', 'W', 'Total node power consumption'),
    'p0_power': ('CPU Power', 'W', 'Power consumption for the CPU socket 0'),
    'p1_power': ('CPU Power', 'W', 'Power consumption for the CPU socket 1'),
    'p0_io_power': ('CPU Power', 'W', 'Power consumption for the I/O subsystem for the CPU socket 0'),
    'p1_io_power': ('CPU Power', 'W', 'Power consumption for the I/O subsystem for the CPU socket 1'),
    'p0_mem_power': ('Memory Power', 'W', 'Power consumption for the memory subsystem for the CPU socket 0'),
    'p1_mem_power': ('Memory Power', 'W', 'Power consumption for the memory subsystem for the CPU socket 1'),
    'ps0_input_power': ('PSU', 'W', 'Power consumption at the input of power supply 0'),
    'ps1_input_power': ('PSU', 'W', 'Power consumption at the input of power supply 1'),
    'ambient': ('Inlet Temperature', 'degC', 'Temperature at the node inlet'),
    'p0_vdd_temp': ('CPU Thermal', 'degC', 'Temperature of the voltage regulator for the CPU socket 0'),
    'p1_vdd_temp': ('CPU Thermal', 'degC', 'Temperature of the voltage regulator for the CPU socket 1'),
    'pcie': ('PCIe Thermal', 'degC', 'Temperature at the PCIExpress slots'),
    'fan_disk_power': ('Cooling', 'W', 'Power consumption of the disk fan'),
}
DERIVED = {  # derived per-family mean over the members present on the node
    'cpu0_core_temp_mean': ('CPU Thermal', 'degC', r'^p0_core\d+_temp$'),
    'cpu1_core_temp_mean': ('CPU Thermal', 'degC', r'^p1_core\d+_temp$'),
    'gpu_core_temp_mean': ('GPU Thermal', 'degC', r'^gpu\d+_core_temp$'),
    'gpu_mem_temp_mean': ('GPU Thermal', 'degC', r'^gpu\d+_mem_temp$'),
    'dimm_temp_mean': ('Memory Thermal', 'degC', r'^dimm\d+_temp$'),
    'fan_rpm_mean': ('Cooling', 'RPM', r'^fan\d+_\d+$'),
}
FEATS = list(DIRECT) + list(DERIVED)
GROUP = {**{k: v[0] for k, v in DIRECT.items()}, **{k: v[0] for k, v in DERIVED.items()}}
SUBSYSTEMS = ['Node Power', 'CPU Power', 'Memory Power', 'PSU', 'Inlet Temperature', 'CPU Thermal',
              'GPU Thermal', 'Memory Thermal', 'Cooling', 'PCIe Thermal']
# Observed raw quantization of total_power (Phase 0 §2.3): 20 W steps.
RESOLUTION_OVERRIDE = {'total_power': 20.0}

# ---------------------------------------------------------------- relational adapter (plan §6 M1-C)
RELATIONS = [  # name, target, predictors
    ('R1_cpu0', 'cpu0_core_temp_mean', ['p0_power', 'ambient']),
    ('R2_cpu1', 'cpu1_core_temp_mean', ['p1_power', 'ambient']),
    ('R3_psu', 'ps1_input_power', ['ps0_input_power']),
    ('R4_gpu', 'gpu_core_temp_mean', ['total_power', 'ambient']),
]


def members(cols, rx):
    return sorted(c[:-4] for c in cols if c.endswith('_avg') and re.match(rx, c[:-4]))


def build_node(n: int) -> pd.DataFrame:
    """Full 15-min grid of node n: 20 core features (+ _min of raw-valued members for the
    resolution audit), availability flags and labels. Missing rows are NOT filled."""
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
    out['power_off_like'] = (d[fans].max(axis=1) < 100) & out.present     # every fan stopped in window
    for c in fans:
        out[c] = d[c]
    seg = pd.read_csv(P0 / 'normal_candidate_segments.csv', parse_dates=['start', 'end'])
    nc = np.zeros(len(idx), bool)
    for _, r in seg[seg.node == n].iterrows():
        nc |= (idx >= r.start) & (idx < r.end)
    out['nc'] = nc & out.core_ok.values
    out['period'] = period_of(idx)
    out['node'] = n
    return out


def period_of(idx: pd.DatetimeIndex) -> np.ndarray:
    p = np.where(idx < B_CAL, 'ref', np.where(idx < B_EVAL, 'cal', 'eval')).astype(object)
    g = ((idx >= B_CAL - GUARD) & (idx < B_CAL + GUARD)) | ((idx >= B_EVAL - GUARD) & (idx < B_EVAL + GUARD))
    p[g] = 'guard'
    return p


def obs_state(df: pd.DataFrame) -> pd.Series:
    """Mutually exclusive observation state per grid row (plan §5.2)."""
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


def runs(mask) -> list:
    m = np.r_[False, np.asarray(mask, bool), False].astype(int)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


# ---------------------------------------------------------------- reference blocks (plan §7)
BLOCK = 384               # frames (4 days); segments are cut into <= BLOCK pieces
MIN_BLOCK = 96            # a remainder shorter than 24 h is dropped
N_STRATA = 10
SEED_BLOCKS = 20261206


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


def stratified_sample(blocks: list, idx: pd.DatetimeIndex, quota: int, rng) -> list:
    """Time-stratified sample of whole blocks until >= quota frames (plan §7)."""
    if not blocks:
        return []
    t = np.array([idx[a].value for a, _ in blocks], dtype=float)
    edges = np.quantile(t, np.linspace(0, 1, N_STRATA + 1))
    strata = np.clip(np.searchsorted(edges, t, side='right') - 1, 0, N_STRATA - 1)
    order = [list(rng.permutation(np.flatnonzero(strata == k))) for k in range(N_STRATA)]
    chosen, tot = [], 0
    while tot < quota and any(order):
        for k in range(N_STRATA):
            if order[k] and tot < quota:
                i = order[k].pop()
                chosen.append(blocks[i])
                tot += blocks[i][1] - blocks[i][0]
    return sorted(chosen)


# ---------------------------------------------------------------- calibration (plan §6 M1-B)
def resolution(D: dict, nodes, period='ref') -> dict:
    """Per-feature sensor resolution: smallest positive gap between distinct raw sample values
    (the window `_min` columns hold raw 20 s sample values), pooled over nodes, reference
    period only. Derived means inherit the member resolution (not divided by n)."""
    res = {}
    for f in FEATS:
        if f in RESOLUTION_OVERRIDE:
            res[f] = RESOLUTION_OVERRIDE[f]
            continue
        if f == 'fan_rpm_mean':
            vals = np.concatenate([D[n].loc[D[n].period == period, [c for c in D[n].columns if c.startswith('fan') and c.endswith('_min') and c != 'fan_min_rpm_min']].values.ravel()
                                   for n in nodes])
        else:
            vals = None
        if vals is None:
            res[f] = float('nan')
            continue
        u = np.unique(np.round(vals[np.isfinite(vals) & (vals > 0)], 6))
        g = np.diff(u)
        res[f] = float(g[g > 0].min()) if len(g) else 1.0
    return res


def raw_resolution(nodes, period='ref') -> dict:
    """Resolution from the raw `_min` columns of the parquet files (reference period)."""
    res = {}
    acc = {}
    for n in nodes:
        d = load_node(n)
        d = d[d.timestamp < B_CAL - GUARD]
        for f in FEATS:
            if f in DIRECT:
                cols = [f'{f}_min']
            else:
                cols = [f'{m}_min' for m in members(d.columns, DERIVED[f][2])]
            v = d[cols].values.ravel()
            v = v[np.isfinite(v)]
            acc.setdefault(f, []).append(np.unique(np.round(v, 6)))
    for f in FEATS:
        if f in RESOLUTION_OVERRIDE:
            res[f] = RESOLUTION_OVERRIDE[f]
            continue
        u = np.unique(np.concatenate(acc[f]))
        g = np.diff(u)
        g = g[g > 1e-9]
        res[f] = float(np.median(g)) if len(g) else 1.0     # typical step between raw levels
    return res


@dataclass
class NodeCalibration:
    node: int
    median: dict
    scale: dict
    iqr: dict
    floored: dict
    n_frames: int
    source: str

    def apply(self, X: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({f: (X[f] - self.median[f]) / self.scale[f] for f in FEATS}, index=X.index)


def calibrate_node(n: int, X: pd.DataFrame, res: dict, source: str) -> NodeCalibration:
    """z = (x - median) / scale, scale = max(IQR, resolution) (plan §6 M1-B)."""
    med = {f: float(X[f].median()) for f in FEATS}
    iqr = {f: float(X[f].quantile(.75) - X[f].quantile(.25)) for f in FEATS}
    scale = {f: max(iqr[f], res[f]) for f in FEATS}
    floored = {f: bool(iqr[f] < res[f]) for f in FEATS}
    return NodeCalibration(n, med, scale, iqr, floored, len(X), source)


# ---------------------------------------------------------------- relational adapter (plan §6 M1-C)
@dataclass
class RelationalModel:
    beta: dict = field(default_factory=dict)      # relation -> {predictor: coef}
    alpha: dict = field(default_factory=dict)     # relation -> {node: intercept}
    alpha_pop: dict = field(default_factory=dict)  # relation -> median intercept over training nodes
    sigma: dict = field(default_factory=dict)     # relation -> pooled robust residual scale
    diag: list = field(default_factory=list)

    def residuals(self, X: pd.DataFrame, node: int, alpha_override: dict | None = None) -> pd.DataFrame:
        out = {}
        for name, y, xs in RELATIONS:
            a = (alpha_override or {}).get(name, self.alpha[name].get(node, self.alpha_pop[name]))
            pred = a + sum(self.beta[name][x] * X[x] for x in xs)
            out[name] = (X[y] - pred) / self.sigma[name]
        return pd.DataFrame(out, index=X.index)

    def node_alpha(self, X: pd.DataFrame) -> dict:
        """Intercepts of a (new) node from its own normal data, shared beta fixed."""
        return {name: float(np.median(X[y] - sum(self.beta[name][x] * X[x] for x in xs)))
                for name, y, xs in RELATIONS}


def fit_relational(frames: dict, res: dict) -> RelationalModel:
    """Fixed-effects (within-node) OLS for shared beta; node intercepts = median residual;
    sigma = pooled IQR/1.349 of residuals. frames: node -> DataFrame of reference frames."""
    M = RelationalModel()
    for name, y, xs in RELATIONS:
        Yw, Xw = [], []
        for n, X in frames.items():
            Yw.append(X[y].values - X[y].values.mean())
            Xw.append(X[xs].values - X[xs].values.mean(axis=0))
        Yw, Xw = np.concatenate(Yw), np.vstack(Xw)
        b, *_ = np.linalg.lstsq(Xw, Yw, rcond=None)
        M.beta[name] = {x: float(v) for x, v in zip(xs, b)}
        M.alpha[name] = {n: float(np.median(X[y] - X[xs].values @ b)) for n, X in frames.items()}
        M.alpha_pop[name] = float(np.median(list(M.alpha[name].values())))
        r = np.concatenate([X[y] - M.alpha[name][n] - X[xs].values @ b for n, X in frames.items()])
        q75, q25 = np.percentile(r, [75, 25])
        M.sigma[name] = max(float((q75 - q25) / 1.349), res[y] / 2)
        # diagnostics: collinearity, predictor spread vs resolution, per-node betas, R^2
        cc = np.corrcoef(Xw.T)[0, 1] if len(xs) > 1 else np.nan
        r2 = 1 - np.var(Yw - Xw @ b) / np.var(Yw)
        for n, X in frames.items():
            xi = X[xs].values - X[xs].values.mean(axis=0)
            yi = X[y].values - X[y].values.mean()
            bi, *_ = np.linalg.lstsq(xi, yi, rcond=None)
            spread = {x: float(X[x].quantile(.95) - X[x].quantile(.05)) for x in xs}
            M.diag.append(dict(relation=name, node=n, n=len(X), **{f'beta_node_{x}': float(v) for x, v in zip(xs, bi)},
                               **{f'beta_shared_{x}': M.beta[name][x] for x in xs},
                               **{f'p90_range_{x}': spread[x] for x in xs},
                               **{f'range_over_resolution_{x}': spread[x] / res[x] for x in xs},
                               alpha=M.alpha[name][n], within_r2_pooled=float(r2), predictor_corr_within=float(cc),
                               resid_iqr_node=float(np.subtract(*np.percentile(yi - xi @ b, [75, 25])))))
    return M


def save_json(obj, path):
    path.write_text(json.dumps(obj, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))
