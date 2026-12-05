"""Phase 0B — brief availability check of downloaded anomaly-dataset racks (usage only).

For each extracted rack (``M100/anomaly_7541722/rack<k>/``) and month: number of rows, rows with
all features NaN, label distribution of ``value`` (Nagios batchs::client::state: 0 OK, 1 WARNING,
2 CRITICAL, 3 UNKNOWN, NA = no record), and the fraction of rows with ``total_power_avg`` > 1000 W
and in 440–1000 W (same heuristic bins as Phase 0 §3.1). No detector is run.

Run: ``python -m tests.m100.phase0b.rack_availability [rack ...]``
Writes ``results/m100_phase0b/rack_availability_by_month.csv`` and ``rack_availability_nodes.csv``.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from tests.m100.phase0b.pm100_audit import RESULTS, REPO_ROOT

ANOM = REPO_ROOT / 'M100' / 'anomaly_7541722'


def main(racks=None):
    if racks is None:
        racks = sorted(int(p.name[4:]) for p in ANOM.glob('rack*') if p.is_dir())
    rows, nrows = [], []
    for r in racks:
        files = sorted((ANOM / f'rack{r}').glob('*.parquet'), key=lambda p: int(p.stem))
        present = [int(f.stem) for f in files]
        for f in files:
            x = pd.read_parquet(f)
            feats = [c for c in x.columns if c not in ('timestamp', 'value')]
            allnan = x[feats].isna().all(axis=1)
            x['month'] = x['timestamp'].dt.strftime('%Y-%m')
            x['allnan'] = allnan
            nrows.append({'rack': r, 'node': int(f.stem), 'rows': len(x), 'n_feature_cols': len(feats),
                          'first': str(x['timestamp'].min()), 'last': str(x['timestamp'].max()),
                          'frac_all_nan': float(allnan.mean()),
                          'frac_label_na': float(x['value'].isna().mean()),
                          'frac_label_gt0_of_labelled': float((x['value'] > 0).sum() / max(1, x['value'].notna().sum())),
                          'frac_power_gt_1000W': float((x['total_power_avg'] > 1000).mean())})
            g = x.groupby('month')
            for m, gm in g:
                v = gm['value']
                p = gm['total_power_avg']
                rows.append({'rack': r, 'node': int(f.stem), 'month': m, 'rows': len(gm),
                             'all_nan_rows': int(gm['allnan'].sum()),
                             'label_ok': int((v == 0).sum()), 'label_warning': int((v == 1).sum()),
                             'label_critical': int((v == 2).sum()), 'label_unknown': int((v == 3).sum()),
                             'label_na': int(v.isna().sum()),
                             'power_gt_1000W': int((p > 1000).sum()),
                             'power_440_1000W': int(((p >= 440) & (p <= 1000)).sum()),
                             'power_valid': int(p.notna().sum())})
        print(f'rack {r}: node files {present}; missing from rack table range '
              f'{sorted(set(range(20 * r, 20 * r + 20)) - set(present))}')
    D = pd.DataFrame(rows)
    N = pd.DataFrame(nrows)
    agg = D.groupby(['rack', 'month']).sum(numeric_only=True).drop(columns='node').reset_index()
    agg['frac_power_gt_1000W'] = agg['power_gt_1000W'] / agg['power_valid'].replace(0, np.nan)
    agg['frac_power_440_1000W'] = agg['power_440_1000W'] / agg['power_valid'].replace(0, np.nan)
    lab = agg[['label_ok', 'label_warning', 'label_critical', 'label_unknown']].sum(axis=1)
    agg['frac_anomalous_of_labelled'] = (agg['label_critical'] + agg['label_warning'] + agg['label_unknown']) / lab.replace(0, np.nan)
    agg.to_csv(RESULTS / 'rack_availability_by_month.csv', index=False)
    N.to_csv(RESULTS / 'rack_availability_nodes.csv', index=False)
    pd.set_option('display.width', 250)
    print(N.round(4).to_string())
    print(agg[['rack', 'month', 'rows', 'all_nan_rows', 'label_ok', 'label_critical', 'label_unknown', 'label_na',
               'frac_anomalous_of_labelled', 'frac_power_gt_1000W', 'frac_power_440_1000W']].round(4).to_string())


if __name__ == '__main__':
    main([int(a) for a in sys.argv[1:]] or None)
