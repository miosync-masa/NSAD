"""Harness audit items 1, 2 and 6 of section 19.5, measured on the real data.

Not a comparison and it revises nothing in sections 17-18. It answers three of
the seven carried-forward requirements with numbers instead of expectations.

* **Item 1** -- section 17.4 filtered the reference on `present & core_ok`, which
  is availability. Phase 0's own normal-candidate definition (label == 0,
  present, no feature NaN, >= 6 h from any label > 0 / NaN label / missing row,
  contiguous runs >= 24 h) is reapplied here, because its artifact covers nodes
  2-19 and Rack 30's are 601-619.
* **Item 2** -- the span the first 200 non-overlapping windows actually cover.
* **Item 6** -- whether an out-of-sample `severity_margin` exists at all.

Run:  PYTHONPATH=. python tests/gate2/experiments/harness_audit_items.py
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
CACHE = HERE.parents[2] / 'results/m100_phase2/cache'
OUT = HERE / 'harness_audit_items.json'

B_CAL = pd.Timestamp('2021-12-25', tz='UTC')
B_EVAL = pd.Timestamp('2022-05-11', tz='UTC')
STEP = pd.Timedelta('15min')
NORMAL_BUFFER = pd.Timedelta('6h')      # audit_m100.NORMAL_BUFFER
NORMAL_MIN_LEN = pd.Timedelta('24h')    # audit_m100.NORMAL_MIN_LEN
W, MAX_REF_WINDOWS = 32, 200

FEATURES = [
    'total_power', 'p0_power', 'p1_power', 'p0_io_power', 'p1_io_power',
    'p0_mem_power', 'p1_mem_power', 'ps0_input_power', 'ps1_input_power',
    'ambient', 'p0_vdd_temp', 'p1_vdd_temp', 'pcie', 'fan_disk_power',
]


def _runs(mask) -> list:
    m = np.asarray(mask)
    out, i, n = [], 0, len(m)
    while i < n:
        if not m[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and m[j + 1]:
            j += 1
        out.append((i, j + 1))
        i = j + 1
    return out


def normal_candidate_mask(g: pd.DataFrame) -> np.ndarray:
    """Phase 0's definition, reproduced verbatim from audit_m100.py."""
    present = g['present'].to_numpy()
    lab = g['label']
    feat_nan = g[FEATURES].isna().any(axis=1).to_numpy()
    bad = ~present | (lab.fillna(-1) > 0).to_numpy() | lab.isna().to_numpy() | feat_nan
    ok = (lab.fillna(-1) == 0).to_numpy() & present & ~feat_nan
    bad_idx = np.flatnonzero(bad)
    if len(bad_idx):
        buf = int(NORMAL_BUFFER / STEP)
        near = np.zeros(len(g), bool)
        for k in bad_idx:
            near[max(0, k - buf):k + buf + 1] = True
        ok &= ~near
    keep = np.zeros(len(g), bool)
    n_seg = 0
    for s, e in _runs(ok):
        if (e - s) * STEP >= NORMAL_MIN_LEN:
            keep[s:e] = True
            n_seg += 1
    return keep, n_seg


def main() -> dict:
    per_node = []
    for p in sorted(CACHE.glob('node6*.parquet')):
        node = p.stem.replace('node', '')
        df = pd.read_parquet(p, columns=FEATURES + ['present', 'core_ok', 'label'])
        df.index = pd.to_datetime(df.index, utc=True)
        g = df[df.index < B_CAL]

        feat_nan = g[FEATURES].isna().any(axis=1).to_numpy()
        s174 = g['present'].to_numpy() & g['core_ok'].to_numpy() & ~feat_nan
        normal, n_seg = normal_candidate_mask(g)

        ts = pd.DatetimeIndex(g.index[s174])
        n_avail = len(ts) // W
        last_used = ts[min(MAX_REF_WINDOWS, n_avail) * W - 1]
        span_days = (ts[-1] - ts[0]).days

        per_node.append({
            'node': node,
            'item1_frames_section_17_4': int(s174.sum()),
            'item1_frames_normal_candidate': int(normal.sum()),
            'item1_ratio': round(float(normal.sum()) / max(1, int(s174.sum())), 4),
            'item1_n_segments': n_seg,
            'item1_windows_normal': int(normal.sum()) // W,
            'item2_span_days': span_days,
            'item2_windows_available': n_avail,
            'item2_covered_days': (last_used - ts[0]).days,
            'item2_frac_of_span': round((last_used - ts[0]).days / max(1, span_days), 4),
            'item2_first': str(ts[0].date()),
            'item2_last_window_used': str(last_used.date()),
            'item2_span_end': str(ts[-1].date()),
        })

    t = pd.DataFrame(per_node)
    ev = pd.read_parquet(CACHE / 'nsad_eval_P2-A.parquet', columns=['timestamp'])
    ev['timestamp'] = pd.to_datetime(ev['timestamp'], utc=True)
    used_end = pd.Timestamp(max(r['item2_last_window_used'] for r in per_node), tz='UTC')
    eval_start = ev['timestamp'].min()

    out = {
        'note': 'measurement only; revises nothing in sections 17-18',
        'item1_normal_candidates': {
            'definition': 'audit_m100.py: label==0, present, no feature NaN, '
                          '>=6h from any label>0/NaN/missing, contiguous >=24h',
            'artifact_covers_nodes': '2-19 (results/m100_phase0), not Rack 30 601-619',
            'total_frames_section_17_4': int(t.item1_frames_section_17_4.sum()),
            'total_frames_normal_candidate': int(t.item1_frames_normal_candidate.sum()),
            'ratio': round(float(t.item1_frames_normal_candidate.sum())
                           / float(t.item1_frames_section_17_4.sum()), 4),
            'worst_node': t.loc[t.item1_ratio.idxmin(), 'node'],
            'worst_ratio': float(t.item1_ratio.min()),
            'min_windows_under_stricter_filter': int(t.item1_windows_normal.min()),
            'affordable': bool(t.item1_windows_normal.min() >= MAX_REF_WINDOWS),
        },
        'item2_reference_coverage': {
            'span_days': int(t.item2_span_days.median()),
            'windows_available_median': int(t.item2_windows_available.median()),
            'windows_used': MAX_REF_WINDOWS,
            'frac_of_span_median': float(t.item2_frac_of_span.median()),
            'frac_of_span_range': [float(t.item2_frac_of_span.min()),
                                   float(t.item2_frac_of_span.max())],
            'last_window_used': str(used_end.date()),
            'eval_start': str(eval_start.date()),
            'axis_reference_age_days': int((eval_start - used_end).days),
            'age_at_b_cal_days': int((eval_start - B_CAL).days),
        },
        'item6_severe_bypass': {
            'eval_parquet_span': [str(ev.timestamp.min().date()), str(ev.timestamp.max().date())],
            'rows_before_b_eval': int((ev.timestamp < B_EVAL).sum()),
            'total_rows': int(len(ev)),
            'out_of_sample_severity_available': False,
            'conclusion': 'no out-of-sample severity_margin on disk; the next design '
                          'regenerates it over the calibration period or uses no bypass',
        },
        'per_node': per_node,
    }
    OUT.write_text(json.dumps(out, indent=2))
    return out


if __name__ == '__main__':
    o = main()
    print(json.dumps({k: v for k, v in o.items() if k != 'per_node'}, indent=2))
