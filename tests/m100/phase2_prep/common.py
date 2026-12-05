"""M100 Phase 2 preparation (Rack 30) — shared paths, constants and loaders.

DATA PREPARATION AND DESCRIPTIVE AUDIT ONLY. Nothing in this package fits a GMM, an NSAD
detector, an anomaly model or a classifier, and no detection metric is computed.

Conventions (inherited from Phase 0 / 0B, verified there against ``step1.py``):

* 15-min window ``[t, t+15 min)`` is labelled ``t`` (``resample('15T', origin='start_day')``,
  closed/label left). A row labelled ``t`` is therefore only *known* at ``tau = t + 15 min``.
  Every "online-safe" quantity below is defined at ``tau`` (window end) and uses only
  information with time stamp ``<= tau``.
* Nagios ``value``: 0 OK, 1 WARNING, 2 CRITICAL, 3 UNKNOWN, NA = no Nagios record.
* PM100 (Zenodo 10127767) holds only **exclusive-node** jobs (about 30% of raw M100 jobs,
  Phase 0B §3). "No PM100 job on a node" therefore does NOT mean the node is idle.
* PM100 node IDs = anomaly-dataset node IDs for racks 0 and 30 (Phase 0B, CONFIRMED).
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
RACK = 30
ANOM_DIR = REPO_ROOT / 'M100' / 'anomaly_7541722' / f'rack{RACK}'
PM100_FILE = REPO_ROOT / 'M100' / 'pm100_10127767' / 'job_table.parquet'
RAW_JT_JULY = REPO_ROOT / 'M100' / 'raw_7588815_probe' / '20-07' / 'job_table__job_info_marconi100.parquet'
P0B = REPO_ROOT / 'results' / 'm100_phase0b'
RES = REPO_ROOT / 'results' / 'm100_phase2_prep'
CACHE = RES / 'cache'                       # gitignored (large derived tables)
WIN = pd.Timedelta('15min')
WIN_S = 900

# Physical thresholds (declared heuristics, same as Phase 0 / 0B; not tuned on labels)
IDLE_W = 440.0          # total_power_avg < 440 W  -> "idle-like" power level
HIGH_W = 1000.0         # total_power_avg > 1000 W -> "high" power level
FAN_OFF_RPM = 100.0     # all 8 fans' window min < 100 RPM -> power-off-like window
PM100_GAP_H = 6.0       # >= 6 h without any system-wide PM100 job start -> coverage gap

FANS = [f'fan{m}_{k}' for m in range(4) for k in range(2)]
GPUS = [0, 1, 3, 4]     # sensor ids present in the files (doc says 0..3; Phase 0 §2.3)


def node_files() -> dict[int, Path]:
    return {int(f.stem): f for f in sorted(ANOM_DIR.glob('*.parquet'), key=lambda p: int(p.stem))}


def nodes_hash(nodes) -> str:
    s = ','.join(str(int(n)) for n in sorted(nodes))
    return hashlib.sha1(s.encode()).hexdigest()[:12]


# --------------------------------------------------------------------------- node features
def derive_node_features(x: pd.DataFrame) -> pd.DataFrame:
    """Map one rack-30 node file (15-min aggregates) to the Phase-2 observation features.

    Only documented IPMI columns are used. Derived columns are sums/means/min/max across
    sensors of the SAME window, so they are available at the window end like the inputs.
    """
    c = x.columns
    o = pd.DataFrame({'window_start': x['timestamp']})
    f32 = lambda s: s.astype('float32')
    # ---- power
    for a in ('avg', 'min', 'max'):
        o[f'total_power_{a}'] = f32(x[f'total_power_{a}'])
    o['psu_input_power_avg'] = f32(x['ps0_input_power_avg'] + x['ps1_input_power_avg'])
    o['ps0_input_power_avg'] = f32(x['ps0_input_power_avg'])
    o['ps1_input_power_avg'] = f32(x['ps1_input_power_avg'])
    o['cpu_power_avg'] = f32(x['p0_power_avg'] + x['p1_power_avg'])
    o['cpu_power_max'] = f32(x['p0_power_max'] + x['p1_power_max'])  # upper bound (maxima need not coincide)
    o['p0_power_avg'] = f32(x['p0_power_avg'])
    o['p1_power_avg'] = f32(x['p1_power_avg'])
    o['mem_power_avg'] = f32(x['p0_mem_power_avg'] + x['p1_mem_power_avg'])
    o['io_power_avg'] = f32(x['p0_io_power_avg'] + x['p1_io_power_avg'])
    # ---- CPU core temperatures (core sensor sets differ between nodes; Phase 0 §2.3)
    core_avgs_all = []
    for s in (0, 1):
        cores = sorted({m.group(1) for m in (re.match(rf'^(p{s}_core\d+_temp)_avg$', k) for k in c) if m})
        A = x[[f'{k}_avg' for k in cores]]
        Mx = x[[f'{k}_max' for k in cores]]
        Mn = x[[f'{k}_min' for k in cores]]
        core_avgs_all.append(A)
        o[f'p{s}_coretemp_mean_avg'] = f32(A.mean(axis=1, skipna=True))
        o[f'p{s}_coretemp_mincore_avg'] = f32(A.min(axis=1, skipna=True))
        o[f'p{s}_coretemp_maxcore_avg'] = f32(A.max(axis=1, skipna=True))
        o[f'p{s}_coretemp_min_min'] = f32(Mn.min(axis=1, skipna=True))
        o[f'p{s}_coretemp_max_max'] = f32(Mx.max(axis=1, skipna=True))
        o[f'p{s}_n_core_sensors'] = np.int8(len(cores))
    o['cpu_coretemp_mean_avg'] = f32(o[['p0_coretemp_mean_avg', 'p1_coretemp_mean_avg']].mean(axis=1, skipna=False))
    o['p0_vdd_temp_avg'] = f32(x['p0_vdd_temp_avg'])
    o['p1_vdd_temp_avg'] = f32(x['p1_vdd_temp_avg'])
    # ---- GPU temperatures (individually + mean)
    for g in GPUS:
        o[f'gpu{g}_core_temp_avg'] = f32(x[f'gpu{g}_core_temp_avg'])
        o[f'gpu{g}_core_temp_max'] = f32(x[f'gpu{g}_core_temp_max'])
        o[f'gpu{g}_mem_temp_avg'] = f32(x[f'gpu{g}_mem_temp_avg'])
    o['gpu_core_temp_mean_avg'] = f32(x[[f'gpu{g}_core_temp_avg' for g in GPUS]].mean(axis=1, skipna=False))
    o['gpu_core_temp_max_max'] = f32(x[[f'gpu{g}_core_temp_max' for g in GPUS]].max(axis=1, skipna=False))
    o['gpu_mem_temp_mean_avg'] = f32(x[[f'gpu{g}_mem_temp_avg' for g in GPUS]].mean(axis=1, skipna=False))
    # ---- memory temperature
    dimm = [k for k in c if re.match(r'^dimm\d+_temp_avg$', k)]
    o['dimm_temp_mean_avg'] = f32(x[dimm].mean(axis=1, skipna=False))
    o['dimm_temp_max_max'] = f32(x[[k.replace('_avg', '_max') for k in dimm]].max(axis=1, skipna=False))
    # ---- inlet / PCIe
    for a in ('avg', 'min', 'max'):
        o[f'ambient_{a}'] = f32(x[f'ambient_{a}'])
    o['pcie_avg'] = f32(x['pcie_avg'])
    # ---- fans (each of the 8 individually + mean/min/max across fans)
    for f in FANS:
        o[f'{f}_avg'] = f32(x[f'{f}_avg'])
        o[f'{f}_min'] = f32(x[f'{f}_min'])
    FA = x[[f'{f}_avg' for f in FANS]]
    FM = x[[f'{f}_min' for f in FANS]]
    o['fan_mean_avg'] = f32(FA.mean(axis=1, skipna=False))
    o['fan_minfan_avg'] = f32(FA.min(axis=1, skipna=False))
    o['fan_maxfan_avg'] = f32(FA.max(axis=1, skipna=False))
    o['fan_min_min'] = f32(FM.min(axis=1, skipna=False))
    o['fan_max_min'] = f32(FM.max(axis=1, skipna=False))
    o['n_fans_min_below_100'] = (FM < FAN_OFF_RPM).sum(axis=1).astype('int8')
    o['n_fans_min_valid'] = FM.notna().sum(axis=1).astype('int8')
    # ---- label + missingness
    o['nagios_value'] = x['value'].astype('Int8')
    feats = [k for k in c if k not in ('timestamp', 'value')]
    o['all_features_nan'] = x[feats].isna().all(axis=1).values
    o['n_feature_cols_nan'] = x[feats].isna().sum(axis=1).astype('int16').values
    return o


KEY_FEATURES = ['total_power_avg', 'psu_input_power_avg', 'cpu_power_avg', 'mem_power_avg',
                'cpu_coretemp_mean_avg', 'gpu_core_temp_mean_avg', 'dimm_temp_mean_avg',
                'ambient_avg', 'fan_mean_avg']


def load_node_features(node: int) -> pd.DataFrame:
    x = pd.read_parquet(node_files()[node])
    return derive_node_features(x)


def full_grid(t0: pd.Timestamp, t1: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(t0, t1, freq=WIN, tz='UTC', name='window_start')


# --------------------------------------------------------------------------- PM100
PM100_META = ['job_id', 'nodes', 'start_time', 'end_time', 'run_time', 'submit_time', 'time_limit',
              'num_nodes_req', 'num_nodes_alloc', 'num_cores_req', 'num_cores_alloc', 'num_gpus_req',
              'num_gpus_alloc', 'mem_req', 'mem_alloc', 'cores_allocated', 'partition', 'qos', 'shared',
              'job_state', 'node_power_consumption', 'cpu_power_consumption', 'mem_power_consumption']


def load_pm100_all_times() -> pd.DataFrame:
    return pd.read_parquet(PM100_FILE, columns=['start_time', 'end_time', 'run_time'])


def pm100_coverage(all_jobs: pd.DataFrame) -> dict:
    """System-wide PM100 coverage boundaries (from job start times only).

    * left-censored: jobs that started before the first PM100 start are not in PM100, and may run
      up to the longest observed run time, so [first_start, first_start + max_run_time) is
      only partially covered;
    * right edge: no job starting after the last PM100 start is included;
    * start gaps: stretches >= PM100_GAP_H with no PM100 job start anywhere in the system
      (system outage or PM100 data gap; not distinguishable here).
    """
    st = all_jobs['start_time'].sort_values().reset_index(drop=True)
    first, last = st.iloc[0], st.iloc[-1]
    max_rt = pd.Timedelta(seconds=int(all_jobs['run_time'].max()))
    d = st.diff()
    gi = np.where(d > pd.Timedelta(hours=PM100_GAP_H))[0]
    gaps = [(st.iloc[i - 1], st.iloc[i]) for i in gi]
    return {'first_start': first, 'last_start': last, 'max_run_time': max_rt,
            'censored_until': first + max_rt, 'start_gaps': gaps}


def coverage_class(ws: pd.Series, cov: dict) -> pd.Series:
    """Per window start -> 'job_info_unavailable' | 'pm100_left_censored' | 'pm100_start_gap' | 'pm100_covered'."""
    tau = ws + WIN
    out = pd.Series('job_info_unavailable', index=ws.index, dtype=object)
    inside = (ws >= cov['first_start'].floor('15min')) & (tau <= cov['last_start'].floor('15min'))
    out[inside] = 'pm100_covered'
    out[inside & (ws < cov['censored_until'])] = 'pm100_left_censored'
    for a, b in cov['start_gaps']:
        out[inside & (tau > a) & (ws < b)] = 'pm100_start_gap'
    return out


def parse_cores_on_node(s: str, node: int):
    m = re.search(rf'(?:^|[{{,\s]){node}:\s*(\d+)', s or '')
    return int(m.group(1)) if m else np.nan


def window_overlaps(start_s: np.ndarray, end_s: np.ndarray):
    """For intervals [start, end) in seconds since epoch -> (row index, window start s, overlap s).

    Zero-length intervals yield one row with overlap 0 (window containing the start).
    """
    w0 = np.floor(start_s / WIN_S).astype(np.int64)
    w1 = np.floor(np.maximum(end_s - 1e-6, start_s) / WIN_S).astype(np.int64)
    n = w1 - w0 + 1
    idx = np.repeat(np.arange(len(start_s)), n)
    off = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    win = w0[idx] + off
    ov = np.minimum(end_s[idx], (win + 1) * WIN_S) - np.maximum(start_s[idx], win * WIN_S)
    return idx, win * WIN_S, np.clip(ov, 0, WIN_S)


EPOCH = pd.Timestamp('1970-01-01', tz='UTC')


def ts_to_s(t) -> np.ndarray:
    return np.asarray((pd.Series(t) - EPOCH).dt.total_seconds().values, dtype=float)


def s_to_ts(s) -> pd.Series:
    return pd.to_datetime(np.asarray(s, dtype='int64'), unit='s', utc=True)
