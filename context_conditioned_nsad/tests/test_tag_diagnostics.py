"""Compatibility with the independently pinned Phase 2 engine, including v2 both ways."""

import hashlib
import io
import os
import pickle
import subprocess
import sys
import zipfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from context_conditioned_nsad import (
    ContextConditionedNSADEngine as Engine,
    OP_CONTEXT_UNSEEN_OR_THIN_HOLD,
    fit_context_conditioned_bundle,
)

# Keep this oracle independent of the working tree's segment comparison target.
APPROVED = "7488de579fedbf010197177f6051329190a045d0"
ENGINE_SHA256 = "b942354ab664bdd86b4d9fc669b413c79d897b96c4cff62b4f8dfc844bb28c01"


def _fit():
    return fit_context_conditioned_bundle(
        np.random.default_rng(76).standard_normal((1040, 5)),
        ["supported"] * 1024 + ["thin"] * 16,
        arm_name="M2",
        K_per_context=1,
        feature_names=tuple("abcde"),
    )


@pytest.fixture(scope="module")
def bundle():
    return _fit()


def test_live_alias_replacement_and_restore(bundle):
    from context_conditioned_nsad.diagnostics import unseen_tag_memory

    engine = Engine(bundle)
    original = engine.unseen_tag_counts
    row = np.zeros(5)
    engine.step_frame(row, "first")
    assert original == {"first": 1}

    replacement = {"別": 17}
    engine.unseen_tag_counts = replacement
    replacement["thin"] = 3
    engine.step_frame(row, "thin")
    assert engine.unseen_tag_counts is replacement
    assert original == {"first": 1}
    assert replacement == {"別": 17, "thin": 4}
    assert unseen_tag_memory(engine)["tag_count"] == 2
    summary = engine.operational_summary()
    assert summary["n_context_hold_frames"] == 2
    assert summary["unseen_tag_counts"] == replacement
    summary["unseen_tag_counts"].clear()
    state = engine.get_state_dict()
    assert state["unseen_tag_counts"] == {"別": 17, "thin": 4}
    replacement.clear()
    engine.load_state_dict(state)
    restored = engine.unseen_tag_counts
    assert restored is not replacement and restored is not state["unseen_tag_counts"]
    state["unseen_tag_counts"].clear()
    engine.step_frame(row, "別")
    assert restored == {"別": 18, "thin": 4}
    assert replacement == {}
    del engine.unseen_tag_counts
    engine.unseen_tag_counts = original
    engine.step_frame(row, "first")
    assert original == {"first": 2}


@pytest.mark.parametrize("distinct", [False, True])
def test_exact_large_counts(bundle, distinct):
    engine = Engine(bundle)
    counts = engine.unseen_tag_counts
    frames = np.zeros((128, 5))
    for start in range(0, 16384, 128):
        tags = [f"u{i if distinct else 0:011d}" for i in range(start, start + 128)]
        result = engine.process_chunk(frames, tags)
        assert result.operational_status == [OP_CONTEXT_UNSEEN_OR_THIN_HOLD] * 128
    expected = {f"u{i:011d}": 1 for i in range(16384)} if distinct else {"u00000000000": 16384}
    assert engine.unseen_tag_counts is counts
    assert counts == engine.operational_summary()["unseen_tag_counts"] == expected
    assert engine.get_state_dict()["unseen_tag_counts"] == expected
    assert engine.operational_summary()["n_context_hold_frames"] == 16384


def _save_prefix(root, bundle, own):
    engine = Engine(bundle)
    tags = ["supported", "thin", "未登録", "supported", "thin", "未登録"]
    out = engine.process_chunk(np.zeros((len(tags), 5)), tags)
    event = engine.notify_comm_loss(120.0)
    assert engine.unseen_tag_counts == {"thin": 2, "未登録": 2}
    for models in (True, False):
        engine.save_checkpoint(root / f"{own}-{models}", include_fitted_models=models)
    return engine, (asdict(out), event, engine.operational_summary(), tuple(engine.get_state_dict()))


def _continue(engine):
    frames = np.random.default_rng(77).standard_normal((256, 5))
    frames[120:125] = 10
    tags = ["supported"] * len(frames)
    tags[24], tags[49], tags[155] = "thin", "未登録", "fresh"
    output = engine.process_chunk(frames, tags)
    flushed = {key: [asdict(x) for x in rows] for key, rows in engine.flush().items()}
    summary = engine.operational_summary()
    assert summary["unseen_tag_counts"] == {"thin": 3, "未登録": 3, "fresh": 1}
    assert summary["n_context_hold_frames"] == 7
    return asdict(output), flushed, summary


def _compare_continuations(root, bundle, peer, engine):
    direct = _continue(engine)
    resumed = []
    for models in (True, False):
        restored = Engine.load_checkpoint(root / f"{peer}-{models}", bundle=None if models else bundle)
        result = _continue(restored)
        # Embedded snapshots omit training scratch space. Compare model footprint
        # between versions on the same path below, separately from diagnostics.
        for key in direct[2].keys() - {"model_footprint_bytes"}:
            assert result[2][key] == direct[2][key]
        np.testing.assert_equal(result[:2], direct[:2])
        resumed.append(result)
    return direct, resumed


def test_approved_engine_and_bidirectional_v2(bundle, tmp_path):
    repo = Path(__file__).resolve().parents[2]
    source = subprocess.check_output(
        [
            "git", "archive", "--format=zip", APPROVED, "lambda3_detector",
            "context_conditioned_nsad/__init__.py", "context_conditioned_nsad/engine.py",
        ],
        cwd=repo,
    )
    old = tmp_path / "approved"
    with zipfile.ZipFile(io.BytesIO(source)) as archive:
        archive.extractall(old)
    engine, prefix = _save_prefix(tmp_path, bundle, "candidate")
    # Use the original package name in a separate interpreter for pickle restore.
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), str(tmp_path)],
        cwd=old,
        env={**os.environ, "PYTHONPATH": str(old)},
        check=True,
    )
    oracle = pickle.loads((tmp_path / "oracle").read_bytes())
    comparison = _compare_continuations(tmp_path, bundle, "approved", engine)
    np.testing.assert_equal((prefix, comparison), oracle)


if __name__ == "__main__":
    import context_conditioned_nsad.engine as frozen

    directory = Path(sys.argv[1])
    path = Path(frozen.__file__).resolve()
    assert path == directory / "approved" / "context_conditioned_nsad" / "engine.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == ENGINE_SHA256
    reference = _fit()
    original, before = _save_prefix(directory, reference, "approved")
    after = _compare_continuations(directory, reference, "candidate", original)
    (directory / "oracle").write_bytes(pickle.dumps((before, after)))
