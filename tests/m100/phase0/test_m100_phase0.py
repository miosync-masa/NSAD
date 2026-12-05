"""M100 Phase 0 integrity tests. Skipped when the (gitignored) data are not present.

Run::  python -m pytest tests/m100/phase0 -q
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from tests.m100.phase0.m100_data import DATA, RESULTS, describe, ipmi_doc, load_node, node_files

pytestmark = pytest.mark.skipif(not (DATA / '0.tar').exists(), reason='M100 data not downloaded')


def test_tarball_checksums_match_zenodo():
    man = json.loads((RESULTS / 'dataset_manifest.json').read_text())
    for k, t in man['tarballs'].items():
        assert t['md5_verified'], k
        assert t['bytes'] == t['zenodo_bytes']


def test_rack0_node_ids_and_grid():
    nodes = [n for n in node_files() if n < 980]
    assert nodes == [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 16, 17, 18, 19]
    for n in nodes:
        d = load_node(n)
        t = d.timestamp
        assert t.is_monotonic_increasing and not t.duplicated().any()
        assert ((t.dt.minute % 15 == 0) & (t.dt.second == 0)).all()
        assert set(d.value.dropna().astype(int).unique()) <= {0, 1, 2, 3}


def test_every_metric_documented_and_classified():
    doc = ipmi_doc()
    fd = pd.read_csv(RESULTS / 'feature_dictionary.csv')
    agg = fd[fd.is_aggregate_statistic == True]                                        # noqa: E712
    assert (agg.description != 'NOT DOCUMENTED').all()
    assert agg.feature_group.isin(['Power', 'Thermal', 'Cooling', 'Other']).all()
    assert describe('total_power', doc)['unit'] == 'W'
    # 'unspecified' metric is not assigned a physical group
    assert set(agg[agg.base_metric.str.startswith('gv100card')].feature_group) == {'Other'}


def test_normal_candidates_exclude_labels_and_gaps():
    seg = pd.read_csv(RESULTS / 'normal_candidate_segments.csv', parse_dates=['start', 'end'])
    for n, s in seg.groupby('node'):
        d = load_node(n).set_index('timestamp')
        for _, r in s.head(5).iterrows():
            w = d.loc[r.start:r.end - pd.Timedelta('15min')]
            assert len(w) == r.rows                                   # no missing rows
            assert (w.value == 0).all()                               # only OK labels
            assert not w.drop(columns='value').isna().any().any()     # no feature NaN
