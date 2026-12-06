"""The Gate 1 / Gate 2a comparison of audit section 17, run exactly as pre-registered.

Every parameter comes from section 17.4 and is a module constant below. Labels are
read only in `episodes()` and `capture()`, after every selection has been made.

Run:  PYTHONPATH=. python tests/gate2/experiments/gate1_vs_gate2a.py
Writes: tests/gate2/experiments/gate1_vs_gate2a.json  (kept whatever it says)
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from lambda3_detector.gate2 import (  # noqa: E402
    DirectStructuralDiagnosis,
)
from lambda3_detector.gate2.direct_structural import (  # noqa: E402
    CONSISTENT,
    DEVIATION,
    HOLD,
    UNCOMPUTABLE,
)

# ------------------------------------------------- section 17.4, fixed in advance
W = 32                              # window length, frames (8 h on a 15-min grid)
B_CAL = pd.Timestamp('2021-12-25', tz='UTC')
MAX_REF_WINDOWS = 200
Z_THRESHOLD = 4.0                   # shipped default
MIN_REF_WINDOWS = 30                # shipped default
MIN_AXES = 4                        # shipped default
SEVERE_Q = 0.90                     # quantile of the frozen engine's severity_margin
EPISODE_GAP = 4                     # frames; merge label runs separated by <= 1 h

FEATURES = [
    'total_power', 'p0_power', 'p1_power', 'p0_io_power', 'p1_io_power',
    'p0_mem_power', 'p1_mem_power', 'ps0_input_power', 'ps1_input_power',
    'ambient', 'p0_vdd_temp', 'p1_vdd_temp', 'pcie', 'fan_disk_power',
]
assert W >= 4 * len(FEATURES) - 24, 'section 17.4: W must not leave the Gram rank-starved'

CACHE = pathlib.Path(__file__).resolve().parents[3] / 'results/m100_phase2/cache'
OUT = pathlib.Path(__file__).resolve().parent / 'gate1_vs_gate2a.json'


# --------------------------------------------------------------------- helpers

def node_frame(node: int) -> pd.DataFrame:
    df = pd.read_parquet(CACHE / f'node{node}.parquet',
                         columns=FEATURES + ['present', 'core_ok'])
    df.index = pd.to_datetime(df.index, utc=True)
    return df


def reference_standardiser(df: pd.DataFrame):
    """Mean/sd from the reference period only. An eval statistic would leak."""
    ref = df[df.index < B_CAL]
    ok = ref['present'].to_numpy() & ref['core_ok'].to_numpy()
    X = ref.loc[ok, FEATURES].to_numpy(dtype=float)
    X = X[np.isfinite(X).all(axis=1)]
    if X.shape[0] < W * MIN_REF_WINDOWS:
        return None, None, X.shape[0]
    mu, sd = X.mean(axis=0), X.std(axis=0)
    sd = np.where(sd <= 1e-12, 1.0, sd)
    return mu, sd, X.shape[0]


def reference_windows(df: pd.DataFrame, mu, sd):
    """Non-overlapping W-frame windows from < B_CAL, selected by TIME only."""
    ref = df[df.index < B_CAL]
    ok = ref['present'].to_numpy() & ref['core_ok'].to_numpy()
    X = ref.loc[ok, FEATURES].to_numpy(dtype=float)
    X = X[np.isfinite(X).all(axis=1)]
    Z = (X - mu) / sd
    out = []
    for s in range(0, len(Z) - W + 1, W):
        if len(out) >= MAX_REF_WINDOWS:
            break
        out.append(Z[s:s + W])
    return out


def window_at(df: pd.DataFrame, ts: pd.Timestamp, mu, sd):
    """The W usable frames ending at ts. None when there are not W of them."""
    hist = df.loc[:ts]
    ok = hist['present'].to_numpy() & hist['core_ok'].to_numpy()
    X = hist.loc[ok, FEATURES].to_numpy(dtype=float)
    X = X[np.isfinite(X).all(axis=1)]
    if X.shape[0] < W:
        return None
    return (X[-W:] - mu) / sd


def episodes(lab: pd.Series):
    """Maximal runs of label != 0, merging gaps <= EPISODE_GAP frames.

    Labels enter here and in capture() only, after every selection is made.
    """
    idx = lab.index
    on = (lab.fillna(0) != 0).to_numpy()
    runs, i, n = [], 0, len(on)
    while i < n:
        if not on[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and on[j + 1]:
            j += 1
        runs.append([i, j])
        i = j + 1
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] - 1 <= EPISODE_GAP:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return [(idx[a], idx[b]) for a, b in merged]


def capture(notified: set, eps) -> int:
    return sum(1 for a, b in eps if any(a <= t <= b for t in notified))


# ------------------------------------------------------------------------ run

def main() -> dict:
    t0 = time.time()
    ev = pd.read_parquet(CACHE / 'nsad_eval_P2-A.parquet')
    ev['timestamp'] = pd.to_datetime(ev['timestamp'], utc=True)

    per_node, skipped = [], []
    for node in sorted(ev['node'].unique()):
        e = ev[ev['node'] == node].sort_values('timestamp').set_index('timestamp')
        df = node_frame(int(node))
        mu, sd, n_ref_frames = reference_standardiser(df)
        if mu is None:
            skipped.append({'node': int(node), 'reason': 'reference period too short',
                            'ref_frames': int(n_ref_frames),
                            'needed': W * MIN_REF_WINDOWS})
            continue
        refs = reference_windows(df, mu, sd)
        diag = DirectStructuralDiagnosis(min_reference_windows=MIN_REF_WINDOWS,
                                         z_threshold=Z_THRESHOLD,
                                         min_axes_for_decision=MIN_AXES).fit(refs)

        alarms = e[e['state'] == 1]
        eps = episodes(e['label'])
        if len(alarms) == 0:
            per_node.append({'node': int(node), 'n_alarms': 0, 'n_episodes': len(eps),
                             'n_reference_windows': len(refs)})
            continue

        sev_cut = float(np.nanquantile(alarms['severity_margin'].to_numpy(), SEVERE_Q))
        outcomes, severe = {}, {}
        for ts in alarms.index:
            Zw = window_at(df, ts, mu, sd)
            v = diag.diagnose(Zw) if Zw is not None else None
            outcomes[ts] = v.outcome if v is not None else UNCOMPUTABLE
            severe[ts] = bool(alarms.at[ts, 'severity_margin'] >= sev_cut)

        strict = {t for t, o in outcomes.items() if o == DEVIATION}
        bypass = strict | {t for t in outcomes if severe[t]}

        row = {
            'node': int(node), 'n_alarms': len(alarms), 'n_episodes': len(eps),
            'n_reference_windows': len(refs), 'n_reference_frames': int(n_ref_frames),
            'severity_cut': sev_cut,
            'outcome_counts': {k: int(sum(1 for o in outcomes.values() if o == k))
                               for k in (CONSISTENT, DEVIATION, HOLD, UNCOMPUTABLE)},
            'capture_gate1_full': capture(set(alarms.index), eps),
        }
        for name, sel in (('strict', strict), ('bypass', bypass)):
            n_sel = len(sel)
            row[f'n_{name}'] = n_sel
            row[f'capture_{name}'] = capture(sel, eps)
            # equal budget: Gate 1 truncated to the same count by its own score
            top = set(alarms['score'].nlargest(n_sel).index) if n_sel else set()
            row[f'capture_gate1_top_{name}'] = capture(top, eps)
        per_node.append(row)

    def tot(k):
        return int(sum(r.get(k, 0) for r in per_node))

    summary = {
        'pre_registration': 'gate2_stage1_audit.md section 17 (commit 2fad575)',
        'params': {'W': W, 'B_CAL': str(B_CAL), 'max_ref_windows': MAX_REF_WINDOWS,
                   'z_threshold': Z_THRESHOLD, 'min_reference_windows': MIN_REF_WINDOWS,
                   'min_axes_for_decision': MIN_AXES, 'severe_quantile': SEVERE_Q,
                   'episode_gap_frames': EPISODE_GAP, 'n_features': len(FEATURES)},
        'nodes_run': len(per_node), 'nodes_skipped': skipped,
        'totals': {k: tot(k) for k in (
            'n_alarms', 'n_episodes', 'capture_gate1_full',
            'n_strict', 'capture_strict', 'capture_gate1_top_strict',
            'n_bypass', 'capture_bypass', 'capture_gate1_top_bypass')},
        'outcome_totals': {k: int(sum(r.get('outcome_counts', {}).get(k, 0)
                                      for r in per_node))
                           for k in (CONSISTENT, DEVIATION, HOLD, UNCOMPUTABLE)},
        'per_node': per_node,
        'elapsed_s': round(time.time() - t0, 1),
    }
    OUT.write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == '__main__':
    s = main()
    t = s['totals']
    print(json.dumps({'totals': t, 'outcomes': s['outcome_totals'],
                      'skipped': s['nodes_skipped'], 'elapsed_s': s['elapsed_s']}, indent=2))
