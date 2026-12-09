"""C1 tier 1: the V5.2.2 communication-outage behaviour, stated as invariants.

A byte pin says "these bytes"; it cannot say "this decision". The difference
matters here because `process_chunk` must stay open to additive feature work
(Phase 2 lifecycle and checkpointing append to it) while the outage decision
itself must not move by a single comparison operator.

I1  the outage predicate is exactly the frozen decision, in both engines;
I2  the outage block and the watermark update run after the non-finite
    timestamp guard and before the non-finite feature early-return;
I3  the behaviour that ordering exists to produce, measured on real engines.
"""
from __future__ import annotations

import numpy as np
import pytest

from context_conditioned_nsad.engine import (
    ContextConditionedNSADEngine,
    build_frozen_unconditioned_engine,
    fit_context_conditioned_bundle,
)
from tests.freeze_guards import _comm_loss_invariants as inv
from tests.freeze_guards import _git
from tests.freeze_guards._freeze_manifest import (
    COMM_LOSS_PREDICATE,
    CONTEXT_ENGINE,
    CORE_ENGINE,
    ENGINES_WITH_COMM_LOSS,
)

ENGINE_CLASSES = {
    CORE_ENGINE: "NSADStreamingEngine",
    CONTEXT_ENGINE: "ContextConditionedNSADEngine",
}

FEATURES = ("f0", "f1", "f2", "f3")
EXPECTED_DT = 10.0
COMM_MULTIPLIER = 3.5
THRESHOLD = EXPECTED_DT * COMM_MULTIPLIER  # 35.0 s
TAG_A = "tier0_idle|settled_idle"
TAG_B = "tier1_std_batch|steady_active"


# ----------------------------------------------------------------- I1 and I2

@pytest.mark.parametrize("path", sorted(ENGINES_WITH_COMM_LOSS))
def test_outage_predicate_is_the_frozen_decision(path: str) -> None:
    src = (_git.REPO_ROOT / path).read_text(encoding="utf-8")
    predicates = inv.comm_loss_predicates(src)
    assert len(predicates) == 1, (
        f"{path}: expected exactly one outage predicate, found {len(predicates)}: {predicates}"
    )
    assert predicates[0] == COMM_LOSS_PREDICATE, (
        f"{path}: outage predicate changed.\n  frozen: {COMM_LOSS_PREDICATE}\n  found:  {predicates[0]}"
    )


@pytest.mark.parametrize("path", sorted(ENGINES_WITH_COMM_LOSS))
def test_outage_and_watermark_precede_the_nonfinite_feature_return(path: str) -> None:
    src = (_git.REPO_ROOT / path).read_text(encoding="utf-8")
    report = inv.analyse(src, ENGINE_CLASSES[path])
    roles = report["roles"]
    missing = [name for name, index in roles.items() if index is None]
    assert not missing, f"{path}: could not locate {missing} in the Pass-1 loop -- guard would be vacuous"
    assert roles["nonfinite_timestamp_guard"] < roles["comm_loss_block"], (
        f"{path}: the non-finite timestamp guard must run before the outage check, "
        f"or an unusable timestamp would be differenced against the watermark"
    )
    assert roles["duplicate_or_out_of_order_guard"] < roles["comm_loss_block"], (
        f"{path}: rejected input must not be able to raise an outage event"
    )
    assert roles["comm_loss_block"] < roles["watermark_frame_id"], (
        f"{path}: the outage check must read the watermark before it is advanced"
    )
    assert roles["comm_loss_block"] < roles["watermark_timestamp"], (
        f"{path}: the outage check must read the watermark before it is advanced"
    )
    assert max(roles["watermark_frame_id"], roles["watermark_timestamp"]) < roles[
        "nonfinite_feature_early_return"
    ], (
        f"{path}: this is the V5.2.2 fix itself. While the non-finite feature "
        f"early-return runs first, a post-outage recovery row that is itself "
        f"non-finite returns before the outage is ever recorded, and the outage "
        f"is lost."
    )


# ------------------------------------------------------------------------ I3

@pytest.fixture(scope="module")
def reference():
    rng = np.random.default_rng(20261209)
    n = 900
    X = np.empty((n, len(FEATURES)), dtype=np.float64)
    tags = []
    for i in range(n):
        if (i // 150) % 2 == 0:
            X[i] = rng.normal([0.10, 0.05, 0.02, 0.30], 0.02)
            tags.append(TAG_A)
        else:
            X[i] = rng.normal([0.55, 0.40, 0.25, 0.60], 0.04)
            tags.append(TAG_B)
    return X, tags


@pytest.fixture(scope="module")
def bundle(reference):
    """Fitting the context bundle is the slow part, so it is fitted once."""
    X_ref, tags_ref = reference
    return fit_context_conditioned_bundle(
        X_ref,
        tags_ref,
        arm_name="guard",
        K_per_context=1,
        feature_names=FEATURES,
        min_context_ref_frames=200,
        random_state=0,
    )


@pytest.fixture
def make_engine(reference, bundle):
    """A FRESH engine per test.

    Sharing one engine across tests would let an earlier test's watermark decide
    a later test's outcome, which is how an operational-state test quietly stops
    testing what it names.
    """
    X_ref, _tags_ref = reference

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


def _rows(kinds, rng):
    """(X, frame_ids, timestamps) from a list of (kind, frame_id, timestamp)."""
    X = np.empty((len(kinds), len(FEATURES)), dtype=np.float64)
    fids = np.empty(len(kinds), dtype=np.int64)
    ts = np.empty(len(kinds), dtype=np.float64)
    for i, (kind, fid, t) in enumerate(kinds):
        X[i] = rng.normal([0.10, 0.05, 0.02, 0.30], 0.02)
        if kind == "nan":
            X[i, 1] = np.nan
        fids[i] = fid
        ts[i] = t
    return X, fids, ts


def _run(engine, kinds, *, tag=TAG_A, is_phase2=False):
    rng = np.random.default_rng(4242)
    X, fids, ts = _rows(kinds, rng)
    if is_phase2:
        return engine.process_chunk(X, [tag] * len(kinds), frame_ids=fids, timestamps=ts)
    return engine.process_chunk(X, frame_ids=fids, timestamps=ts)


@pytest.mark.parametrize("arm", ["core", "phase2"])
def test_nan_recovery_row_after_an_outage_records_both_statuses(make_engine, arm) -> None:
    """The defect PR #46 fixed, measured rather than assumed."""
    engine = make_engine(arm)
    result = _run(
        engine,
        [("ok", 0, 0.0), ("nan", 1, 100.0), ("ok", 2, 110.0)],
        is_phase2=(arm == "phase2"),
    )
    events = list(result.comm_loss_events)
    assert len(events) == 1, f"{arm}: expected one outage event, got {len(events)}"
    assert events[0]["gap_duration"] == pytest.approx(100.0)
    assert events[0]["before_frame_id"] == 1, (
        f"{arm}: the outage must be attributed to the recovery row itself"
    )
    statuses = list(result.operational_status)
    assert statuses[1] == "UNOBSERVABLE_MISSING_VALUE"
    assert not bool(result.observable_mask[1])
    assert not bool(result.normal_confirmed_mask[1])
    assert "COMM_LOSS_GAP" not in statuses, (
        f"{arm}: COMM_LOSS_GAP is an operational event, never a frame status"
    )


@pytest.mark.parametrize("arm", ["core", "phase2"])
@pytest.mark.parametrize(
    "dt,expect_event",
    [(THRESHOLD - 0.1, False), (THRESHOLD, False), (THRESHOLD + 0.1, True)],
    ids=["just_below", "exactly_at", "just_above"],
)
def test_threshold_comparison_stays_strict(make_engine, arm, dt, expect_event) -> None:
    """`dt > threshold`, not `>=`. A one-operator change is a behaviour change."""
    result = _run(
        make_engine(arm),
        [("ok", 0, 0.0), ("ok", 1, dt)],
        is_phase2=(arm == "phase2"),
    )
    n = len(result.comm_loss_events)
    assert n == (1 if expect_event else 0), f"{arm}: dt={dt} gave {n} events"


@pytest.mark.parametrize("arm", ["core", "phase2"])
def test_non_finite_timestamp_neither_fires_nor_advances_the_watermark(make_engine, arm) -> None:
    engine = make_engine(arm)
    result = _run(
        engine,
        [("ok", 0, 0.0), ("ok", 1, 10.0), ("ok", 2, float("nan")), ("ok", 3, 20.0)],
        is_phase2=(arm == "phase2"),
    )
    assert list(result.operational_status)[2] == "UNOBSERVABLE_MISSING_VALUE"
    # Row 3 at t=20.0 is only accepted if row 2 did not move the watermark to NaN.
    assert list(result.operational_status)[3] != "REJECTED_OUT_OF_ORDER"
    assert len(result.comm_loss_events) == 0, f"{arm}: an unusable timestamp raised an outage event"
