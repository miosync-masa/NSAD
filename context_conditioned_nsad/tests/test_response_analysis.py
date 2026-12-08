"""Unit tests for Stage 2 command-response trajectory and coupling structure analyzer."""
from __future__ import annotations

import numpy as np

from context_conditioned_nsad.alibaba_adapter import (
    CausalBatchInterval,
    CausalContainerEvent,
    build_causal_machine_stream,
)
from context_conditioned_nsad.response_analysis import analyze_machine_command_response


def test_command_response_envelopes_and_intra_context_correlations():
    rng = np.random.default_rng(314)
    raw_usage = []
    # Two batch jobs in Reference [0..600) and two in Evaluation [900..1500)
    batch_ivs = [
        CausalBatchInterval(100, 220, "1", "M", 150.0, 1.0, 4, 1, True),
        CausalBatchInterval(350, 480, "1", "R", 400.0, 2.0, 8, 1, True),
        CausalBatchInterval(1000, 1120, "1", "M", 150.0, 1.0, 4, 1, True),
        CausalBatchInterval(1250, 1380, "1", "R", 400.0, 2.0, 8, 1, True),
    ]
    cont_evs = [
        CausalContainerEvent(0, "c_1", "app_1", "started", 800.0, 800.0, 5.0),
    ]

    for t in range(0, 1500, 10):
        in_job = (100 <= t < 220) or (350 <= t < 480) or (1000 <= t < 1120) or (1250 <= t < 1380)
        base = 55.0 if in_job else 15.0
        z = rng.normal(0.0, 1.5, size=5)
        cpu = np.clip(base + z[0], 0.0, 99.0)
        mem = np.clip(40.0 + (10.0 if in_job else 0.0) + z[1], 0.0, 99.0)
        nin = np.clip(10.0 + (20.0 if in_job else 0.0) + 0.8 * z[0] + 0.4 * z[2], 0.0, 99.0)
        nout = np.clip(10.0 + (25.0 if in_job else 0.0) + 0.8 * z[0] + 0.4 * z[3], 0.0, 99.0)
        dio = np.clip(5.0 + (8.0 if in_job else 0.0) + z[4], 0.0, 99.0)
        raw_usage.append((t, (f"{cpu:.2f}", f"{mem:.2f}", "", "", f"{nin:.2f}", f"{nout:.2f}", f"{dio:.2f}")))

    stream = build_causal_machine_stream(
        "m_synth", raw_usage, cont_evs, batch_ivs, t_ref_end=600
    )
    resp = analyze_machine_command_response(
        stream, tag_schema="C2_batch_plan_tier", t_ref_end=600, t_cal_end=900
    )

    assert resp["machine_id"] == "m_synth"
    ref_tp = resp["conditional_tier_profiles"]["reference"]
    assert "tier0_idle" in ref_tp
    idle_cpu_med = ref_tp["tier0_idle"]["telemetry_median"][0]
    assert 10.0 <= idle_cpu_med <= 20.0

    # Active batch correlation between CPU (0) and NET_OUT (3) should be positive
    act_tags = [k for k in ref_tp if k != "tier0_idle"]
    assert len(act_tags) >= 1
    corr_mat = np.asarray(ref_tp[act_tags[0]]["corr_matrix"])
    assert corr_mat.shape == (5, 5)
    assert corr_mat[0, 3] > 0.3
