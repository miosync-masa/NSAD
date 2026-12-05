"""M100 Phase 2 preparation (Rack 30) — unit and integrity tests.

Pure-logic tests always run; tests on derived tables are skipped when the gitignored cache is absent.
Run::  python -m pytest tests/m100/phase2_prep -q
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.m100.phase2_prep.candidates import rg_days
from tests.m100.phase2_prep.common import (CACHE, RES, coverage_class, parse_cores_on_node, s_to_ts, ts_to_s,
                                           window_overlaps)

T = lambda s: pd.Timestamp(s, tz='UTC')


def test_window_overlaps_left_closed_grid():
    st = ts_to_s(pd.Series([T('2020-07-01 00:10'), T('2020-07-01 01:00')]))
    en = ts_to_s(pd.Series([T('2020-07-01 00:40'), T('2020-07-01 01:00')]))   # second: zero length
    idx, ws, ov = window_overlaps(st, en)
    got = list(zip(idx, s_to_ts(ws.astype(np.int64)).strftime('%H:%M'), ov))
    assert got == [(0, '00:00', 300.0), (0, '00:15', 900.0), (0, '00:30', 600.0), (1, '01:00', 0.0)]


def test_job_ending_on_boundary_does_not_touch_next_window():
    idx, ws, ov = window_overlaps(ts_to_s(pd.Series([T('2020-07-01 00:00')])), ts_to_s(pd.Series([T('2020-07-01 00:30')])))
    assert len(idx) == 2 and ov.tolist() == [900.0, 900.0]


def test_coverage_class():
    cov = {'first_start': T('2020-05-05 15:56'), 'last_start': T('2020-10-13 04:47'),
           'censored_until': T('2020-05-07 02:44'), 'start_gaps': [(T('2020-08-01 14:20'), T('2020-08-04 11:41'))]}
    ws = pd.Series([T('2020-04-01'), T('2020-05-06'), T('2020-07-01'), T('2020-08-02'), T('2020-10-13 04:45'), T('2020-10-20')])
    assert coverage_class(ws, cov).tolist() == ['job_info_unavailable', 'pm100_left_censored', 'pm100_covered',
                                                'pm100_start_gap', 'job_info_unavailable', 'job_info_unavailable']


def test_parse_cores_on_node():
    s = '{900: 128, 915: 64, 9: 32}'
    assert parse_cores_on_node(s, 915) == 64 and parse_cores_on_node(s, 9) == 32 and np.isnan(parse_cores_on_node(s, 15))


def test_rowgroup_local_days():
    d = rg_days(T('2020-07-06 22:00'), T('2020-07-13 22:00'))
    assert len(d) == 7 and str(d[0].date()) == '2020-07-07'


@pytest.mark.skipif(not (RES / 'column_dictionary.csv').exists(), reason='outputs not generated')
def test_post_job_columns_never_allowed_online():
    D = pd.read_csv(RES / 'column_dictionary.csv')
    b = D['availability_class'].str.startswith('b_')
    assert not D.loc[b, 'allowed_for_online_regime_selection'].any()
    assert not D.loc[D['role'].str.startswith('LABEL'), 'allowed_for_online_regime_selection'].any()
    for c in ('job_end', 'job_run_time_s', 'job_final_state', 'job_mean_node_power_per_node', 'dom_job_end'):
        assert D.loc[D['column'] == c, 'availability_class'].str.startswith('b_').all(), c


@pytest.mark.skipif(not (CACHE / 'rack30_obs.parquet').exists(), reason='cache not generated')
def test_obs_grid_and_coverage_invariants():
    O = pd.read_parquet(CACHE / 'rack30_obs.parquet', columns=['node_id', 'window_start', 'row_present', 'job_info_coverage',
                                                               'max_job_overlap_fraction', 'time_since_last_job_end_s'])
    assert O['node_id'].nunique() == 18
    assert not O.duplicated(['node_id', 'window_start']).any()
    out = O['job_info_coverage'] == 'job_info_unavailable'
    assert O.loc[out, 'time_since_last_job_end_s'].isna().all()
    assert (O.loc[~out, 'max_job_overlap_fraction'].between(0, 1)).all()
    L = pd.read_parquet(CACHE / 'rack30_job_window_long.parquet',
                        columns=['window_start', 'job_elapsed_at_window_end_s', 'job_end_if_known_at_window_end'])
    assert (L['job_elapsed_at_window_end_s'] > 0).all()
    k = L['job_end_if_known_at_window_end'].notna()
    assert (L.loc[k, 'job_end_if_known_at_window_end'] <= L.loc[k, 'window_start'] + pd.Timedelta('15min')).all()
