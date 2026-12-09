"""C4 conformance: the incident-accounting contract, measured on real engines.

Each test states one clause of
`doc/operations/comm_loss_incident_accounting_contract_ja.md` and checks it
against engine output rather than against a fixture, so the contract cannot
drift away from the implementation it describes.
"""
from __future__ import annotations

import inspect

import numpy as np
import pytest

from context_conditioned_nsad.engine import (
    ContextConditionedNSADEngine,
    build_frozen_unconditioned_engine,
    fit_context_conditioned_bundle,
)
from tests.freeze_guards import comm_loss_accounting as acc

FEATURES = ("f0", "f1", "f2", "f3")
EXPECTED_DT = 10.0
COMM_MULTIPLIER = 3.5
TAG = "tier0_idle|settled_idle"


@pytest.fixture(scope="module")
def reference():
    rng = np.random.default_rng(20261209)
    n = 900
    X = np.empty((n, len(FEATURES)), dtype=np.float64)
    tags = []
    for i in range(n):
        if (i // 150) % 2 == 0:
            X[i] = rng.normal([0.10, 0.05, 0.02, 0.30], 0.02)
            tags.append(TAG)
        else:
            X[i] = rng.normal([0.55, 0.40, 0.25, 0.60], 0.04)
            tags.append("tier1_std_batch|steady_active")
    return X, tags


@pytest.fixture(scope="module")
def bundle(reference):
    X_ref, tags_ref = reference
    return fit_context_conditioned_bundle(
        X_ref,
        tags_ref,
        arm_name="accounting",
        K_per_context=1,
        feature_names=FEATURES,
        min_context_ref_frames=200,
        random_state=0,
    )


@pytest.fixture
def make_engine(reference, bundle):
    X_ref, _ = reference

    def _make(arm: str):
        if arm == "core":
            engine, _meta = build_frozen_unconditioned_engine(
                X_ref,
                K=1,
                feature_names=FEATURES,
                expected_sampling_interval=EXPECTED_DT,
                comm_loss_gap_multiplier=COMM_MULTIPLIER,
                random_state=0,
            )
            return engine
        return ContextConditionedNSADEngine(
            bundle,
            expected_sampling_interval=EXPECTED_DT,
            comm_loss_gap_multiplier=COMM_MULTIPLIER,
        )

    return _make


def _feed(engine, rows, *, is_phase2=False):
    rng = np.random.default_rng(99)
    X = np.empty((len(rows), len(FEATURES)), dtype=np.float64)
    fids = np.empty(len(rows), dtype=np.int64)
    ts = np.empty(len(rows), dtype=np.float64)
    for i, (kind, fid, t) in enumerate(rows):
        X[i] = rng.normal([0.10, 0.05, 0.02, 0.30], 0.02)
        if kind == "nan":
            X[i, 2] = np.nan
        fids[i] = fid
        ts[i] = t
    if is_phase2:
        return engine.process_chunk(X, [TAG] * len(rows), frame_ids=fids, timestamps=ts)
    return engine.process_chunk(X, frame_ids=fids, timestamps=ts)


# --------------------------------------------------- clause 1: one outage, one incident

@pytest.mark.parametrize("arm", ["core", "phase2"])
@pytest.mark.parametrize("recovery", ["ok", "nan"], ids=["finite_recovery", "nonfinite_recovery"])
def test_notification_plus_recovery_row_is_one_incident(make_engine, arm, recovery) -> None:
    """Two events, one physical outage -- for both recovery-row kinds.

    This is the clause the engines cannot satisfy on their own: the raw event
    count is 2 either way, and before PR #46 the non-finite case reported 1,
    so an integrator counting raw events would have seen the incident rate
    change when the patch landed without any change in reality.
    """
    engine = make_engine(arm)
    is_phase2 = arm == "phase2"
    _feed(engine, [("ok", 0, 0.0)], is_phase2=is_phase2)

    notifications = []
    if hasattr(engine, "notify_comm_loss"):
        notifications.append(engine.notify_comm_loss(100.0))
    else:
        pytest.skip(f"{arm} exposes no notify_comm_loss; the clause cannot arise")

    result = _feed(engine, [(recovery, 1, 100.0)], is_phase2=is_phase2)
    summary = acc.account([result.comm_loss_events], notifications, expected_dt=EXPECTED_DT)

    assert summary["raw_event_count"] == 2, f"expected two raw events, got {summary}"
    assert summary["incident_count"] == 1, (
        f"the correlation rule failed to collapse one physical outage: {summary}"
    )
    assert summary["double_counted_events"] == 1
    incident = summary["incidents"][0]
    assert sorted(incident["sources"]) == [acc.NOTIFY, acc.RECOVERY_ROW]
    assert incident["duration"] == pytest.approx(100.0)
    assert incident["confirmed_resumed"] is True


@pytest.mark.parametrize("arm", ["core", "phase2"])
def test_independent_outages_stay_separate_incidents(make_engine, arm) -> None:
    """The rule must not over-collapse: three outages are three incidents."""
    engine = make_engine(arm)
    result = _feed(
        engine,
        [("ok", 0, 0.0), ("ok", 1, 100.0), ("ok", 2, 110.0), ("ok", 3, 400.0),
         ("ok", 4, 410.0), ("ok", 5, 900.0)],
        is_phase2=(arm == "phase2"),
    )
    summary = acc.account([result.comm_loss_events], (), expected_dt=EXPECTED_DT)
    assert summary["raw_event_count"] == 3, summary
    assert summary["incident_count"] == 3, f"distinct outages were merged: {summary}"
    assert summary["double_counted_events"] == 0
    assert [round(i["duration"]) for i in summary["incidents"]] == [100, 290, 490]
    assert all(i["confirmed_resumed"] for i in summary["incidents"])


def test_repeated_heartbeat_notifications_during_one_outage_are_one_incident(make_engine) -> None:
    """Three heartbeat timeouts in one outage must not read as three incidents."""
    engine = make_engine("core")
    _feed(engine, [("ok", 0, 0.0)])
    notifications = [engine.notify_comm_loss(t) for t in (50.0, 90.0, 130.0)]
    summary = acc.account([], notifications, expected_dt=EXPECTED_DT)
    assert summary["raw_event_count"] == 3
    assert summary["incident_count"] == 1, summary
    incident = summary["incidents"][0]
    assert incident["duration"] == pytest.approx(130.0), "the longest report must win"
    assert incident["confirmed_resumed"] is False, (
        "no row has been accepted, so resumption is not confirmed"
    )


@pytest.mark.parametrize("arm", ["core", "phase2"])
def test_rejected_and_unusable_rows_cannot_split_or_merge_an_incident(make_engine, arm) -> None:
    """Rows that do not advance the watermark must not affect the count."""
    engine = make_engine(arm)
    result = _feed(
        engine,
        [
            ("ok", 0, 0.0),
            ("ok", 1, 10.0),
            ("ok", 1, 10.0),            # duplicate
            ("ok", 0, 5.0),             # out of order
            ("ok", 2, float("nan")),    # unusable timestamp
            ("nan", 3, 200.0),          # outage, non-finite recovery row
            ("ok", 4, 210.0),
        ],
        is_phase2=(arm == "phase2"),
    )
    statuses = list(result.operational_status)
    assert statuses[2] == "REJECTED_DUPLICATE_INPUT"
    assert statuses[3] == "REJECTED_OUT_OF_ORDER"
    assert statuses[4] == "UNOBSERVABLE_MISSING_VALUE"
    summary = acc.account([result.comm_loss_events], (), expected_dt=EXPECTED_DT)
    assert summary["incident_count"] == 1, summary
    assert summary["incidents"][0]["duration"] == pytest.approx(190.0), (
        "the outage must be measured from the last ACCEPTED observation (t=10), "
        f"not from a rejected or unusable row: {summary}"
    )


# ------------------------------------------- clause 2: op_counts is not a denominator

@pytest.mark.parametrize("arm", ["core", "phase2"])
def test_event_counts_are_not_a_frame_denominator(make_engine, arm) -> None:
    engine = make_engine(arm)
    if not hasattr(engine, "operational_summary"):
        pytest.skip(f"{arm} exposes no operational_summary")
    result = _feed(
        engine,
        [("ok", 0, 0.0), ("nan", 1, 100.0), ("ok", 2, 110.0), ("ok", 3, 120.0)],
        is_phase2=(arm == "phase2"),
    )
    summary = engine.operational_summary()
    n_rows = len(result.operational_status)
    view = acc.observation_denominator(summary, rows_ingested=n_rows)

    # Every row carries exactly one frame status, so the per-frame counts total
    # the rows fed in -- COMM_LOSS_GAP excluded, because it is not one of them.
    assert view["frame_status_total"] == n_rows, view
    assert view["comm_loss_events_is_not_a_denominator"] >= 1
    assert view["op_counts_sum_is_not_a_frame_total"] == n_rows + view[
        "comm_loss_events_is_not_a_denominator"
    ], (
        "this assertion is the contract clause: op_counts mixes one event count "
        "into per-frame status counts, so its sum exceeds the row total by "
        f"exactly the event count and must never be used as a denominator: {view}"
    )
    assert view["op_counts_sum_is_not_a_frame_total"] != n_rows
    # The valid-observation denominator counts accepted rows only, so the NaN
    # recovery row is excluded from it.
    assert view["valid_observation_denominator"] == n_rows - 1, view
    assert view["n_comm_loss_events"] == view["comm_loss_events_is_not_a_denominator"]


# ------------------------------------------- clause 3: the Phase 2 API difference

def test_phase2_now_exposes_the_notification_api_the_contract_describes(
    make_engine,
) -> None:
    """INTEGRATION BRANCH ONLY -- the post-P1-A form of the Phase 2 clause.

    On the V5.2.2 candidate this test asserts the opposite: that Phase 2 has no
    `notify_comm_loss`, so the contract cannot claim a capability that is
    absent. P1-A (PR #51) adds it, which is exactly what that assertion was
    built to catch. The replacement here is what the contract's section 5 has to
    become -- the API is present, so the correlation rule must be shown to hold
    for the events it returns, not merely declared inapplicable.
    """
    phase2 = make_engine("phase2")
    missing = [
        name
        for name in ("notify_comm_loss", "operational_summary", "step_frame",
                     "save_checkpoint", "load_checkpoint", "get_state_dict",
                     "load_state_dict")
        if not hasattr(phase2, name)
    ]
    assert not missing, missing

    # P1-A's port is signature-compatible with the core engine: the caller
    # supplies only `current_timestamp` and the watermark is read from the
    # engine, so a caller cannot invent one.
    core = make_engine("core")
    phase2_params = list(inspect.signature(phase2.notify_comm_loss).parameters)
    core_params = list(inspect.signature(core.notify_comm_loss).parameters)
    assert phase2_params == core_params, (phase2_params, core_params)

    # The clause itself: a notification and the recovery row that follows it
    # describe one incident, by the same watermark rule as the core engine.
    _feed(phase2, [("ok", 0, 0.0), ("ok", 1, 10.0)], is_phase2=True)
    watermark = 10.0
    returned = phase2.notify_comm_loss(current_timestamp=watermark + 300.0)
    assert returned["last_valid_timestamp"] == watermark, (
        returned["last_valid_timestamp"], watermark,
    )
    assert returned["outage_duration"] == 300.0

    notification = acc.normalise_notification(returned)
    row = acc.OutageEvent(
        source=acc.RECOVERY_ROW, watermark=watermark,
        resumed_at=watermark + 300.0, duration=300.0,
        dropped_frames_estimate=29, reason=None,
        before_frame_id=1,
    )
    incidents = acc.correlate([notification, row])
    assert len(incidents) == 1, [i.watermark for i in incidents]
    assert incidents[0].n_events == 2
    assert incidents[0].confirmed_resumed is True

    # And the notification is counted once, in both ledgers, exactly as the
    # core engine counts it -- so the contract's arithmetic carries over.
    summary = phase2.operational_summary()
    assert summary["n_comm_loss_events"] == 1, summary["n_comm_loss_events"]
    assert summary["operational_status_counts"].get("COMM_LOSS_GAP") == 1, \
        summary["operational_status_counts"]
