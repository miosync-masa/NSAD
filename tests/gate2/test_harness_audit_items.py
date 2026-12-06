"""Harness audit items 1, 2 and 6, pinned so the next design cannot lose them.

These are facts about the Rack 30 artifacts on disk, measured by
`tests/gate2/experiments/harness_audit_items.py`. They are pinned here because
each one changes what a future comparison may do, and because one of them
corrects a figure I published myself.

Skipped rather than failed where the artifacts are absent: they are gitignored
bulk data, so a clone without them must not report a red suite.
"""

from __future__ import annotations

import json
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
RESULT = ROOT / 'tests/gate2/experiments/harness_audit_items.json'
CACHE = ROOT / 'results/m100_phase2/cache'

pytestmark = pytest.mark.skipif(
    not RESULT.exists(), reason='harness_audit_items.json not generated in this checkout')


@pytest.fixture(scope='module')
def res():
    return json.loads(RESULT.read_text())


# ------------------------------------------------- item 1: normality vs availability

def test_item1_section_17_4s_reference_was_availability_not_normality(res):
    """17.7 % of what section 17 called reference was not a normal candidate."""
    a = res['item1_normal_candidates']
    assert a['total_frames_section_17_4'] == 864850
    assert a['total_frames_normal_candidate'] == 712088
    assert a['ratio'] == pytest.approx(0.8234, abs=5e-5)
    assert a['worst_node'] == '615'
    assert a['worst_ratio'] == pytest.approx(0.7506, abs=5e-5)


def test_item1_the_stricter_definition_is_affordable(res):
    """The reason to fix it: the correct filter does not starve the reference.

    Every node still yields at least 503 windows of 32, against the 200 section
    17.4 took and the 30 Gate 2a requires. So the only thing that stood in the
    way was not knowing Phase 0's artifact covers nodes 2-19 and not 601-619.
    """
    a = res['item1_normal_candidates']
    assert a['min_windows_under_stricter_filter'] == 503
    assert a['affordable'] is True
    assert '2-19' in a['artifact_covers_nodes']


# ----------------------------------------------- item 2: how little span was covered

def test_item2_the_reference_covered_a_sixth_of_its_own_span(res):
    b = res['item2_reference_coverage']
    assert b['span_days'] == 655
    assert b['windows_used'] == 200
    assert b['windows_available_median'] == 1541          # 13 % of them were used
    assert b['frac_of_span_median'] == pytest.approx(0.1542, abs=5e-5)
    assert b['frac_of_span_range'][1] < 0.16


def test_item2_corrects_the_five_month_figure_i_published_in_18_3(res):
    """Section 18.3 said the drift was against a reference five months old.

    That is right for the standardisation, which used the whole reference
    period, and wrong for the axis reference: the windows that set each axis's
    median and MAD ended 2020-06-19/20 while the eval period starts 2022-05-09.
    The measured 18.6 % deviation rate stands; what it is drift *over* is nearly
    two years.
    """
    b = res['item2_reference_coverage']
    assert b['age_at_b_cal_days'] == 135                  # what I wrote: 4.4 months
    assert b['axis_reference_age_days'] == 688            # what it actually was
    assert b['axis_reference_age_days'] / b['age_at_b_cal_days'] > 5.0
    assert b['last_window_used'] < '2020-07'
    assert b['eval_start'] > '2022-05'


# --------------------------------------------- item 6: the bypass cannot be calibrated

def test_item6_no_out_of_sample_severity_margin_exists_on_disk(res):
    """So the severe bypass cannot be pre-calibrated, and that is a blocker.

    Section 17.4 took a per-node 90th percentile of severity_margin over that
    node's own alarms -- the data it then gated. The honest alternative is not
    available from these artifacts.
    """
    c = res['item6_severe_bypass']
    assert c['out_of_sample_severity_available'] is False
    assert c['rows_before_b_eval'] == 3087                # guard overlap only
    assert c['total_rows'] == 239320
    assert c['rows_before_b_eval'] / c['total_rows'] < 0.02
    assert c['eval_parquet_span'][0] == '2022-05-09'


# ------------------------------------------------------------------- the harness itself

def test_the_normal_candidate_definition_matches_phase_0s_constants():
    """Reproduced verbatim, so a drift in either copy is caught."""
    src = (ROOT / 'tests/gate2/experiments/harness_audit_items.py').read_text()
    phase0 = (ROOT / 'tests/m100/phase0/audit_m100.py').read_text()
    for const in ("NORMAL_BUFFER = pd.Timedelta('6h')",
                  "NORMAL_MIN_LEN = pd.Timedelta('24h')"):
        assert const in src, const
        assert const.split(' = ')[0] in phase0


def test_the_measurement_is_reproducible_from_the_artifacts():
    """Re-run one node and check it against the stored number, if the data is here."""
    if not CACHE.exists():
        pytest.skip('Rack 30 cache not in this checkout')
    import sys
    sys.path.insert(0, str(ROOT / 'tests/gate2/experiments'))
    import pandas as pd
    import harness_audit_items as H

    df = pd.read_parquet(CACHE / 'node615.parquet',
                         columns=H.FEATURES + ['present', 'core_ok', 'label'])
    df.index = pd.to_datetime(df.index, utc=True)
    g = df[df.index < H.B_CAL]
    keep, n_seg = H.normal_candidate_mask(g)

    stored = next(r for r in json.loads(RESULT.read_text())['per_node'] if r['node'] == '615')
    assert int(keep.sum()) == stored['item1_frames_normal_candidate']
    assert n_seg == stored['item1_n_segments'] == 22
