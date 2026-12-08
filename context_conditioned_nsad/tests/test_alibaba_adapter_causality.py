"""Prefix-causality regression tests for `alibaba_adapter.build_causal_machine_stream`."""
from __future__ import annotations

import numpy as np

from context_conditioned_nsad.alibaba_adapter import (
    CausalBatchInterval,
    CausalContainerEvent,
    build_causal_machine_stream,
    classify_dag_stage,
)


def test_dag_stage_classification():
    assert classify_dag_stage("M1") == "M"
    assert classify_dag_stage("R2_1") == "R"
    assert classify_dag_stage("J4_1_2") == "J"
    assert classify_dag_stage("task_LTg0MTUwNTA5") == "I"


def test_future_end_time_and_future_events_never_leak_into_online_context_tags():
    """Mutating `completion_edge_time > T_cut` or adding events `> T_cut` must leave prefix `<= T_cut` identical."""
    raw_usage = [
        (t, ("25", "60", "", "", "10.0", "12.0", "4.0"))
        for t in range(0, 600, 10)
    ]
    t_ref_end = 200
    t_cut = 350

    cont_a = [
        CausalContainerEvent(0, "c_1", "app_1", "started", 400.0, 400.0, 3.0),
        CausalContainerEvent(120, "c_2", "app_2", "started", 800.0, 800.0, 6.0),
        CausalContainerEvent(420, "c_2", "app_2", "stopped", 800.0, 800.0, 6.0),
    ]
    # Mutated future container schedule after t_cut=350
    cont_b = [
        CausalContainerEvent(0, "c_1", "app_1", "started", 400.0, 400.0, 3.0),
        CausalContainerEvent(120, "c_2", "app_2", "started", 800.0, 800.0, 6.0),
        CausalContainerEvent(360, "c_3", "app_9", "started", 3200.0, 3200.0, 25.0),
    ]

    # Instance starting at t=300 is still active at t_cut=350.
    # In A it terminates at t=370; in B it terminates at t=590 (or never terminates: None),
    # and B adds massive future jobs at t=360.
    batch_a = [
        CausalBatchInterval(40, 90, "1", "M", 100.0, 0.5, 4, 1, True),
        CausalBatchInterval(130, 180, "1", "R", 400.0, 2.0, 8, 1, True),
        CausalBatchInterval(300, 370, "1", "M", 200.0, 1.0, 2, 1, True),
    ]
    batch_b = [
        CausalBatchInterval(40, 90, "1", "M", 100.0, 0.5, 4, 1, True),
        CausalBatchInterval(130, 180, "1", "R", 400.0, 2.0, 8, 1, True),
        CausalBatchInterval(300, None, "1", "M", 200.0, 1.0, 2, 1, True),
        CausalBatchInterval(360, 500, "6", "I", 1600.0, 10.0, 64, 1, True),
    ]

    sa = build_causal_machine_stream("m_test", raw_usage, cont_a, batch_a, t_ref_end=t_ref_end)
    sb = build_causal_machine_stream("m_test", raw_usage, cont_b, batch_b, t_ref_end=t_ref_end)

    pre = sa.timestamps <= t_cut
    assert int(pre.sum()) == 36
    assert sa.quantiles == sb.quantiles
    np.testing.assert_array_equal(sa.active_batch_count[pre], sb.active_batch_count[pre])
    np.testing.assert_array_equal(sa.active_batch_plan_cpu[pre], sb.active_batch_plan_cpu[pre])
    np.testing.assert_array_equal(sa.active_container_cpu_req[pre], sb.active_container_cpu_req[pre])
    np.testing.assert_array_equal(sa.elapsed_since_batch_start[pre], sb.elapsed_since_batch_start[pre])
    np.testing.assert_array_equal(sa.elapsed_since_batch_end[pre], sb.elapsed_since_batch_end[pre])

    n_pre = int(pre.sum())
    for schema_name in sa.tags_by_schema:
        assert sa.tags_by_schema[schema_name][:n_pre] == sb.tags_by_schema[schema_name][:n_pre], (
            f"Future information leaked into prefix <= {t_cut} for schema {schema_name}"
        )


def test_unclosed_end_time_expires_via_reference_calibrated_lease_without_zombie_accumulation():
    """Unclosed `completion_edge_time=None` rows must expire after `ref_active_lease_sec` and remain prefix-causal."""
    raw_usage = [
        (t, ("20", "55", "", "", "8.0", "9.0", "3.0"))
        for t in range(0, 3000, 10)
    ]
    t_ref_end = 500
    # Reference tasks have durations <= 60s -> ref_active_lease_sec clamps to min 900s.
    # Unclosed task starts at t=600 -> active during [600, 1490], expires at t=1500 (`600 + 900`)!
    batch_unclosed = [
        CausalBatchInterval(50, 110, "1", "M", 100.0, 0.5, 2, 1, True),
        CausalBatchInterval(200, 250, "1", "R", 300.0, 1.5, 4, 1, True),
        CausalBatchInterval(600, None, "1", "M", 500.0, 2.0, 4, 1, True),
    ]
    # Compare against a task starting at t=600 whose future completion occurs at t=2500 (> 600 + 900)
    batch_very_late = [
        CausalBatchInterval(50, 110, "1", "M", 100.0, 0.5, 2, 1, True),
        CausalBatchInterval(200, 250, "1", "R", 300.0, 1.5, 4, 1, True),
        CausalBatchInterval(600, 2500, "1", "M", 500.0, 2.0, 4, 1, True),
    ]

    su = build_causal_machine_stream("m_lease", raw_usage, [], batch_unclosed, t_ref_end=t_ref_end)
    sl = build_causal_machine_stream("m_lease", raw_usage, [], batch_very_late, t_ref_end=t_ref_end)

    assert su.quantiles.ref_active_lease_sec == 900
    # Active at t=1000 (`1000 < 1500`), back to idle at t=1500 (`1500 >= 600 + 900`) without fake end edge!
    idx_1000 = int(np.where(su.timestamps == 1000)[0][0])
    idx_1500 = int(np.where(su.timestamps == 1500)[0][0])
    assert su.active_batch_count[idx_1000] == 1
    assert su.active_batch_count[idx_1500] == 0
    assert not bool(su.batch_end_edge_mask[idx_1500])

    # Prefix <= 2000 (even AFTER lease expiry at 1500, before real end 2500!) is 100% identical!
    pre = su.timestamps <= 2000
    n_pre = int(pre.sum())
    np.testing.assert_array_equal(su.active_batch_count[pre], sl.active_batch_count[pre])
    for schema_name in su.tags_by_schema:
        assert su.tags_by_schema[schema_name][:n_pre] == sl.tags_by_schema[schema_name][:n_pre]

