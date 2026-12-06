"""M100 — field and bench on one observable and one rule (response-matrix plan, §A3.2).

This module computes nothing new. It joins what `dt_rec_field.py` measured on the frozen pass 2
caches to what `pulse_test.py` measured on the bench, and it exists because the two were first
compared on quantities that are not the same quantity:

* the **input** duration L of the artificial deformation is a bench-only knob, and is measured in
  `pulse_runs.csv` to be almost uninformative about what the instrument shows (at L = 1 the
  observed co-firing run is already ~W frames long);
* the **observed co-firing run duration** — the maximal interval in which both ratios are at or
  above 1 — exists on both sides and is therefore what the two are stratified on here;
* and the §13.7 one-step clear-order rule and the pre-registered A3 termination rule are different
  rules, so a ratio under one must not be set beside a ratio under the other.

It also prints the legacy rule beside the pre-registered one on the field runs, which is how the
published §13.7 counts are checked against the runs this programme enumerates.

Usage::  python -m tests.m100.phase1.dt_rec_unify
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tests.m100.phase1 import data_p1 as dp

BUCKETS = ('1', '2-5', '6-20', '>20')


def bucket(k: float) -> str:
    return '1' if k <= 1 else '2-5' if k <= 5 else '6-20' if k <= 20 else '>20'


def _stats(G: pd.DataFrame) -> dict:
    x = G.delta_t_rec_frames
    sl, rl = int((G.order == 'struct_last').sum()), int((G.order == 'recon_last').sum())
    return dict(n=len(G), at_plus_1=float((x == 1).mean()), at_zero=float((x == 0).mean()),
                pos_ge_2=float((x >= 2).mean()), neg_le_m2=float((x <= -2).mean()),
                abs_ge_2=float((x.abs() >= 2).mean()), median=float(x.median()),
                struct_last=float((G.order == 'struct_last').mean()),
                recon_last=float((G.order == 'recon_last').mean()),
                struct_last_over_recon_last=(sl / rl if rl else np.nan))


def main() -> None:
    F = pd.read_csv(dp.RES / 'dt_rec_field_runs.csv')
    B = pd.read_csv(dp.RES / 'pulse_runs.csv')
    Fd = F[F.delta_t_rec_frames.notna()].assign(bucket=lambda g: g.cofire_frames.map(bucket))
    Bd = B[B.order.notna()].assign(bucket=lambda g: g.cofire_frames.map(bucket))

    rows = [dict(bucket=b, side=nm, **(_stats(G) if len(G) else dict(n=0)))
            for b in BUCKETS
            for nm, G in (('field', Fd[Fd.bucket == b]), ('bench', Bd[Bd.bucket == b]))]
    rows += [dict(bucket='all', side=nm, **_stats(G)) for nm, G in (('field', Fd), ('bench', Bd))]
    U = pd.DataFrame(rows)
    U.to_csv(dp.RES / 'dt_rec_unified_comparison.csv', index=False)

    dist = pd.DataFrame({'field_runs': Fd.bucket.value_counts(),
                         'bench_runs': Bd.bucket.value_counts()}).reindex(BUCKETS).fillna(0).astype(int)
    for c in ('field', 'bench'):
        dist[f'{c}_share'] = (dist[f'{c}_runs'] / dist[f'{c}_runs'].sum()).round(4)
    print('=== the one observable both sides have: the observed co-firing run duration ===')
    print(dist.to_string())
    print('\nfield  median %.0f frames, p05 %.0f, p95 %.0f, max %d'
          % (Fd.cofire_frames.median(), Fd.cofire_frames.quantile(.05),
             Fd.cofire_frames.quantile(.95), Fd.cofire_frames.max()))
    print('bench  median %.0f frames, p05 %.0f, p95 %.0f, max %d'
          % (Bd.cofire_frames.median(), Bd.cofire_frames.quantile(.05),
             Bd.cofire_frames.quantile(.95), Bd.cofire_frames.max()))
    ov = Fd.bucket.isin(['6-20', '>20'])
    print('field runs inside a bucket the bench reaches: %d/%d = %.1f %%'
          % (ov.sum(), len(Fd), 100 * ov.mean()))
    print('\n=== L is not that observable: bench, observed duration by input duration ===')
    print(Bd.groupby('duration_frames').cofire_frames.agg(['count', 'min', 'median', 'max']).to_string())
    print('\n=== stratified on it, under the one pre-registered rule ===')
    print(U.to_string(index=False, float_format=lambda v: f'{v:.3f}'))
    print('\n=== field: the legacy one-step rule beside the pre-registered rule ===')
    print(pd.crosstab(Fd.order, Fd.legacy_cleared_last, margins=True).to_string())
    named = Fd[Fd.legacy_cleared_last.isin(['struct', 'recon'])]
    agree = (((named.order == 'struct_last') & (named.legacy_cleared_last == 'struct'))
             | ((named.order == 'recon_last') & (named.legacy_cleared_last == 'recon'))).mean()
    print('\nagreement where the legacy rule names a scorer: %.4f (n=%d)' % (agree, len(named)))
    print('\nlegacy, per condition:')
    print(pd.crosstab(Fd.condition, Fd.legacy_cleared_last).to_string())
    print('\npre-registered, per condition:')
    print(pd.crosstab(Fd.condition, Fd.order).to_string())
    print('\ndt_rec_unified_comparison.csv  %d rows' % len(U))


if __name__ == '__main__':
    main()
