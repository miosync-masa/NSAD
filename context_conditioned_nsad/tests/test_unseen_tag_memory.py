"""Synthetic regressions for explicit unseen/thin tag memory probes."""

import sys
from dataclasses import asdict

import numpy as np
import pytest

from context_conditioned_nsad import (
    ContextConditionedNSADEngine,
    OP_CONTEXT_UNSEEN_OR_THIN_HOLD,
    fit_context_conditioned_bundle,
)
from context_conditioned_nsad.diagnostics import unseen_tag_memory


@pytest.fixture(scope="module")
def bundle():
    return fit_context_conditioned_bundle(
        np.random.default_rng(76).standard_normal((1040, 5)),
        ["supported"] * 1024 + ["thin"] * 16,
        arm_name="M2",
        K_per_context=1,
        feature_names=tuple("abcde"),
    )


def test_counts_by_identity_not_equality(bundle):
    engine = ContextConditionedNSADEngine(bundle)
    counts = engine.unseen_tag_counts
    empty = unseen_tag_memory(engine)
    assert empty["total_bytes"] == empty["dict_bytes"] == sys.getsizeof(counts)
    assert empty["tag_count"] == empty["unique_value_objects"] == 0

    shared, distinct = int("1234567"), int("1234567")
    assert shared == distinct and shared is not distinct
    counts.update({"a": shared, "b": shared, "未登録": distinct})
    report = unseen_tag_memory(engine)
    assert report["tag_count"] == 3
    assert report["dict_bytes"] == sys.getsizeof(counts)
    assert report["key_bytes"] == sum(map(sys.getsizeof, counts))
    assert report["value_bytes"] == sys.getsizeof(shared) + sys.getsizeof(distinct)
    assert report["unique_value_objects"] == 2
    assert report["repeated_value_refs"] == 1
    assert report["repeated_value_bytes"] == sys.getsizeof(shared)
    objects = {id(obj): obj for obj in (counts, *counts.keys(), *counts.values())}
    assert report["total_bytes"] == sum(map(sys.getsizeof, objects.values()))


def test_same_frames_different_cardinality(bundle):
    repeated, unique = (ContextConditionedNSADEngine(bundle) for _ in range(2))
    tags = [f"u{i:05}" for i in range(512)]
    frames = np.zeros((len(tags), 5))
    for engine, stream in ((repeated, [tags[-1]] * len(tags)), (unique, tags)):
        result = engine.process_chunk(frames, stream)
        assert result.operational_status == [OP_CONTEXT_UNSEEN_OR_THIN_HOLD] * len(tags)
    small, large = map(unseen_tag_memory, (repeated, unique))
    assert (small["tag_count"], large["tag_count"]) == (1, len(tags))
    assert small["total_bytes"] < large["total_bytes"]
    assert repeated.dynamic_state_memory_bytes() == unique.dynamic_state_memory_bytes()
    assert repeated.state_memory_bytes() == unique.state_memory_bytes()


def test_no_implicit_scan(bundle):
    class NoScan(dict):
        def fail(self):
            raise AssertionError("unexpected diagnostic scan")

        __iter__ = __sizeof__ = keys = items = values = copy = fail

    engine = ContextConditionedNSADEngine(bundle)
    engine.unseen_tag_counts = NoScan()
    engine.step_frame(np.zeros(5), "new")
    engine.process_chunk(np.zeros((3, 5)), ["supported", "thin", "new"])
    assert engine.state_memory_bytes() == engine.dynamic_state_memory_bytes()
    assert engine.unseen_tag_counts == {"new": 2, "thin": 1}


@pytest.mark.parametrize("include_models", [True, False])
def test_probe_preserves_summary_checkpoint_and_continuation(bundle, tmp_path, include_models):
    engine = ContextConditionedNSADEngine(bundle)
    engine.process_chunk(np.zeros((4, 5)), ["supported", "new", "thin", "new"])
    summary = engine.operational_summary()
    size = engine.dynamic_state_memory_bytes()
    before, after = tmp_path / "before", tmp_path / "after"
    engine.save_checkpoint(before, include_fitted_models=include_models)

    report = unseen_tag_memory(engine)
    assert report["tag_count"] == 2
    assert engine.operational_summary() == summary
    assert engine.state_memory_bytes() == engine.dynamic_state_memory_bytes() == size
    engine.save_checkpoint(after, include_fitted_models=include_models)
    assert after.read_bytes() == before.read_bytes()

    restored = ContextConditionedNSADEngine.load_checkpoint(
        after, bundle=None if include_models else bundle
    )
    assert restored.unseen_tag_counts == {"new": 2, "thin": 1}
    frames = np.random.default_rng(77).standard_normal((256, 5))
    frames[120:125] = 10.0
    tags = ["supported"] * len(frames)
    tags[24], tags[49], tags[155] = "thin", "new", "fresh"
    expected = engine.process_chunk(frames, tags)
    unseen_tag_memory(restored)
    actual = restored.process_chunk(frames, tags)
    np.testing.assert_equal(asdict(actual), asdict(expected))
    actual_flush, expected_flush = restored.flush(), engine.flush()
    assert actual_flush.keys() == expected_flush.keys()
    for key, records in expected_flush.items():
        np.testing.assert_equal(
            [asdict(record) for record in actual_flush[key]], [asdict(record) for record in records]
        )
    assert restored.unseen_tag_counts == {"new": 3, "thin": 2, "fresh": 1}
    assert report["tag_count"] == 2
