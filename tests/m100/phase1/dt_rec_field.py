"""Field Delta-t_rec: how long after reconstruction does structural clear, on real data?

The pulse test (§A3.1) showed that a known deformation, released completely and with no object
dynamics behind it, reproduces the §13.7 ordering in the same direction and at about twice the
field rate, and that its own answer for the size of the gap is **+1 frame** in 47 of 49 runs —
the difference between the two memory bounds T+W and T+W-1. §13.7 recorded *which* scorer cleared
last but never the size of the gap, so the two cannot yet be compared on the same quantity. This
module measures the field distribution.

It reads only the pass 2 `--scorers` caches, which already carry each scorer's ratio to its own
**production per-regime** threshold, so the field side needs no re-thresholding. Nothing frozen is
touched and no §13 output is overwritten.

Two termination rules are applied to the same runs and reported side by side.

* **pulse rule** (the one fixed in §A3 before any pulse was run, applied here unchanged): a scorer
  is *off* at the first frame whose ratio is below 1 and which is followed by W consecutive frames
  all below 1; the off time is that first frame. A run not resolved by T+4W is censored. A frame
  needed by the hold window that is absent from the grid makes the run censored for missing data,
  which is counted separately from censoring by the rule.
* **legacy rule** (§13.6/§13.7 `set_clear_order`): the bit still up in the single state-run
  immediately following the composite run is the one that cleared last. It is a one-step look and
  measures no gap at all; it is reported so that the new numbers can be read against the published
  ones.

Re-crossings after a scorer is declared off are counted, not merged: the pre-registered rule says
the original off time stands and a re-crossing opens a new episode.

Usage::  python -m tests.m100.phase1.dt_rec_field
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tests.m100.phase1 import data_p1 as dp

W = 20
HORIZON = 4 * W                  # T + 4W, pre-registered censoring horizon
CONDS = ('M1-A', 'M1-B', 'M1-C1', 'M1-C2', 'M1-I')
RECON = 'ratio_StreamingReconstructionScorer'
STRUCT = 'ratio_StreamingStructuralScorer'
RAW_R = 'raw_StreamingReconstructionScorer'
RAW_S = 'raw_StreamingStructuralScorer'


def node_grids(S: pd.DataFrame):
    """Per node: the two ratio series on the node's own 15-min grid; NaN marks an absent frame."""
    out = {}
    for n, g in S.groupby('node'):
        g = g.sort_values('timestamp')
        t = pd.DatetimeIndex(g.timestamp)
        idx = pd.date_range(t.min(), t.max(), freq=dp.STEP)
        pos = idx.get_indexer(t)
        r = np.full(len(idx), np.nan)
        s = np.full(len(idx), np.nan)
        r[pos] = g[RECON].to_numpy(float)
        s[pos] = g[STRUCT].to_numpy(float)
        out[int(n)] = (idx, r, s)
    return out


def off_time(v: np.ndarray, start: int, stop: int):
    """The pre-registered rule. Returns (frame, status)."""
    n = len(v)
    missing = False
    for t in range(start, min(stop, n - 1) + 1):
        win = v[t:t + W]
        if len(win) < W:
            return None, 'censored_record_end'
        if np.isnan(win).any():
            missing = True
            continue
        if (win < 1.0).all():
            return t, 'resolved'
    return None, 'censored_missing' if missing else 'censored_rule'


def main() -> None:
    runs, thr_rows = [], []
    for cond in CONDS:
        p = dp.CACHE / f'nsad_scorers_{cond}.parquet'
        if not p.exists():
            continue
        S = pd.read_parquet(p)

        # production per-regime thresholds, recovered as raw / ratio (item 2)
        for nm, raw, rat in (('recon', RAW_R, RECON), ('struct', RAW_S, STRUCT)):
            for k, g in S.groupby('regime'):
                m = (g[rat].to_numpy(float) > 0) & np.isfinite(g[raw].to_numpy(float))
                if not m.any():
                    continue
                th = g[raw].to_numpy(float)[m] / g[rat].to_numpy(float)[m]
                thr_rows.append(dict(condition=cond, scorer=nm, regime=int(k), n_frames=int(m.sum()),
                                     threshold_median=float(np.median(th)),
                                     threshold_min=float(th.min()), threshold_max=float(th.max())))

        for n, (idx, r, s) in node_grids(S).items():
            both = (r >= 1.0) & (s >= 1.0)
            both = np.where(np.isnan(r) | np.isnan(s), False, both)
            d = np.diff(np.concatenate(([0], both.view(np.int8), [0])))
            for i, j in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
                T = j - 1                                   # last frame on which both are up
                ro, rst = off_time(r, i, T + HORIZON)
                so, sst = off_time(s, i, T + HORIZON)
                rec = dict(condition=cond, node=n, start_frame=i, T_last_both=T,
                           cofire_frames=j - i, cofire_hours=(j - i) * .25,
                           recon_off=ro, struct_off=so, recon_status=rst, struct_status=sst,
                           recon_recovery_frames=(ro - T) if ro is not None else None,
                           struct_recovery_frames=(so - T) if so is not None else None)
                rec['delta_t_rec_frames'] = (so - ro) if (ro is not None and so is not None) else None
                rec['status'] = ('resolved' if rst == 'resolved' and sst == 'resolved'
                                 else f'{rst}|{sst}')
                rec['order'] = (None if rec['delta_t_rec_frames'] is None else
                                'together' if so == ro else 'struct_last' if so > ro else 'recon_last')
                # re-crossings after each declared off, inside the horizon
                for nm, v, o in (('recon', r, ro), ('struct', s, so)):
                    if o is None:
                        rec[f'{nm}_refires'] = None
                        continue
                    tail = v[o:min(T + HORIZON + W, len(v))]
                    up = np.where(np.isnan(tail), False, tail >= 1.0)
                    rec[f'{nm}_refires'] = int((np.diff(up.astype(np.int8)) == 1).sum())
                # legacy one-step rule, on the same run
                nxt = j
                if nxt < len(r) and not (np.isnan(r[nxt]) or np.isnan(s[nxt])):
                    pr, ps = r[nxt] >= 1.0, s[nxt] >= 1.0
                    rec['legacy_cleared_last'] = ('together' if pr == ps else
                                                  'recon' if pr else 'struct')
                else:
                    rec['legacy_cleared_last'] = 'censored'
                runs.append(rec)

    R = pd.DataFrame(runs)
    dp.RES.mkdir(parents=True, exist_ok=True)
    R.to_csv(dp.RES / 'dt_rec_field_runs.csv', index=False)
    pd.DataFrame(thr_rows).to_csv(dp.RES / 'dt_rec_production_thresholds.csv', index=False)

    x = R.delta_t_rec_frames.dropna()
    summ = []
    for cond, g in R.groupby('condition'):
        y = g.delta_t_rec_frames.dropna()
        summ.append(dict(condition=cond, runs=len(g), resolved=len(y),
                         censored_rule=int(g.status.str.contains('censored_rule').sum()),
                         censored_missing=int(g.status.str.contains('censored_missing').sum()),
                         censored_record_end=int(g.status.str.contains('record_end').sum()),
                         at_plus_1=float((y == 1).mean()), at_zero=float((y == 0).mean()),
                         positive=float((y > 0).mean()), negative=float((y < 0).mean()),
                         abs_ge_2=float((y.abs() >= 2).mean()), abs_ge_W=float((y.abs() >= W).mean()),
                         median=float(y.median()), p05=float(y.quantile(.05)),
                         p95=float(y.quantile(.95)), minimum=float(y.min()), maximum=float(y.max()),
                         refires_recon=int(g.recon_refires.fillna(0).sum()),
                         refires_struct=int(g.struct_refires.fillna(0).sum())))
    D = pd.DataFrame(summ)
    D.to_csv(dp.RES / 'dt_rec_field_summary.csv', index=False)

    pn = (R.dropna(subset=['delta_t_rec_frames'])
          .groupby(['condition', 'node'])
          .agg(runs=('delta_t_rec_frames', 'size'),
               at_plus_1=('delta_t_rec_frames', lambda v: float((v == 1).mean())),
               median=('delta_t_rec_frames', 'median'),
               struct_last=('order', lambda v: float((v == 'struct_last').mean())))
          .reset_index())
    pn.to_csv(dp.RES / 'dt_rec_field_per_node.csv', index=False)

    st = (R.dropna(subset=['delta_t_rec_frames'])
          .assign(bucket=lambda f: pd.cut(f.cofire_frames, [0, 1, 5, 20, 10 ** 6],
                                          labels=['1', '2-5', '6-20', '>20']))
          .groupby(['bucket'], observed=True)
          .agg(runs=('delta_t_rec_frames', 'size'),
               at_plus_1=('delta_t_rec_frames', lambda v: float((v == 1).mean())),
               median=('delta_t_rec_frames', 'median'),
               struct_last=('order', lambda v: float((v == 'struct_last').mean())),
               recon_last=('order', lambda v: float((v == 'recon_last').mean())))
          .reset_index())
    st.to_csv(dp.RES / 'dt_rec_field_by_cofire_duration.csv', index=False)

    hist = (x.value_counts().sort_index().rename('runs').rename_axis('delta_t_rec_frames')
            .reset_index())
    hist.to_csv(dp.RES / 'dt_rec_field_histogram.csv', index=False)

    print(f'composite runs: {len(R)}   resolved: {len(x)}')
    print(D.to_string(index=False))
    print()
    print('pooled:  +1 %.4f   0 %.4f   >0 %.4f   <0 %.4f   |.|>=2 %.4f   |.|>=W %.4f'
          % ((x == 1).mean(), (x == 0).mean(), (x > 0).mean(), (x < 0).mean(),
             (x.abs() >= 2).mean(), (x.abs() >= W).mean()))
    print(st.to_string(index=False))


if __name__ == '__main__':
    main()
