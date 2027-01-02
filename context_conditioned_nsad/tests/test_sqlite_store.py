"""Synthetic contract probes. No private data or external database server."""

from dataclasses import asdict, dataclass
import hashlib
import sqlite3

import numpy as np
import pytest

from context_conditioned_nsad.engine import (
    ContextConditionedNSADEngine as Engine,
    fit_context_conditioned_bundle,
    build_frozen_unconditioned_engine,
)
from context_conditioned_nsad.sqlite_store import SQLiteSession, StoreError


@dataclass
class Envelope:
    value: object


@pytest.fixture(scope="module", params=["core", "context"])
def model(request, tmp_path_factory):
    path = tmp_path_factory.mktemp("source") / "native"
    x = np.random.default_rng(76).normal(size=(1616, 5))
    kw = dict(feature_names=tuple("abcde"), random_state=0)
    if request.param == "context":
        e = Engine(
            fit_context_conditioned_bundle(
                x, ["ok"] * 1600 + ["thin"] * 16, arm_name="M2", K_per_context=1, **kw
            )
        )
        e.step_frame(x[0], "legacy", frame_id=0, timestamp=0.0)
    else:
        e, _ = build_frozen_unconditioned_engine(x, K=1, **kw)
        e.step_frame(x[0], frame_id=0, timestamp=0.0)
    assert e.reference_sufficient
    e.save_checkpoint(path)
    return (
        type(e),
        path,
        dict(
            kind=request.param,
            stream="s",
            generation="1",
            seed_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        ),
    )


@pytest.mark.parametrize("cut", range(8))
def test_recovery_at_every_boundary(tmp_path, model, cut):
    cls, seed, opts = model
    direct = cls.load_checkpoint(seed)
    db = tmp_path / "test ?#.db"
    current = SQLiteSession.create(db, seed, position=1, operations=3, **opts)
    for i, tag in enumerate(("ok", "thin", "猫", None, "ok", "猫", "end"), 1):
        if i == cut + 1:
            assert current.commit() == i
            current.close()
            current = SQLiteSession.resume(db, min_position=i, **opts)
        if tag == "end":
            expected, actual = direct.flush(), current.flush(i)
        elif tag is None:
            expected, actual = direct.notify_comm_loss(40.0), current.notify_comm_loss(
                i, 40.0
            )
        else:
            args = (np.full(5, float(i)),) + ((tag,) if cls is Engine else ())
            kw = dict(timestamp=i * 10.0, frame_id=i)
            expected = asdict(direct.step_frame(*args, **kw))
            actual = asdict(current.step_frame(i, *args, **kw))
        np.testing.assert_equal(asdict(Envelope(actual)), asdict(Envelope(expected)))
    assert current.committed == 8
    current.close()
    with SQLiteSession.resume(db, min_position=8, **opts) as s:
        assert s.finished and s.flush(7) is None
        with pytest.raises(StoreError):
            s.notify_comm_loss(8, 90.0)
        assert s.notify_comm_loss(4, 40.0) is None
        with pytest.raises(StoreError):
            s.notify_comm_loss(4, 40.0, "changed")
        if cls is Engine:
            assert (
                s.operational_summary()["unseen_tag_counts"] == direct.unseen_tag_counts
            )
        s.export_checkpoint(tmp_path / "native")
        restored = cls.load_checkpoint(tmp_path / "native")
        assert restored.op_counts == direct.op_counts
        s.backup(tmp_path / "backup")
    with SQLiteSession.resume(tmp_path / "backup", min_position=8, **opts) as s:
        assert s.committed == 8


def test_frontier_and_corruption(tmp_path, model):
    cls, seed, opts = model
    path = tmp_path / "db"
    with SQLiteSession.create(path, seed, position=1, **opts) as a:
        with SQLiteSession.resume(path, min_position=1, **opts) as b:
            a.notify_comm_loss(1, 10.0)
            assert a.commit() == 2
            b.notify_comm_loss(1, 20.0)
            with pytest.raises(StoreError, match="stale"):
                b.commit()
            with pytest.raises(StoreError, match="failed"):
                b.notify_comm_loss(2, 30.0)
    for wrong in (dict(generation="2"), dict(stream="x"), dict(seed_sha256="0" * 64)):
        with pytest.raises(StoreError):
            SQLiteSession.resume(path, min_position=1, **(opts | wrong))
    with pytest.raises(StoreError):
        SQLiteSession.resume(path, min_position=3, **opts)
    with sqlite3.connect(path) as c:
        c.execute("DELETE FROM receipt")
    with pytest.raises(StoreError):
        SQLiteSession.resume(path, min_position=1, **opts)


def test_reserve_before_mutation(tmp_path, model):
    cls, seed, opts = model
    if cls is not Engine:
        with SQLiteSession.create(tmp_path / "core", seed, position=1, **opts) as s:
            with pytest.raises(StoreError):
                s.step_frame(1, np.zeros(5), "unexpected")
        return
    db = tmp_path / "db"
    with SQLiteSession.create(db, seed, position=1, octets=26, **opts) as s:
        x = np.zeros(5)
        with pytest.raises(StoreError):
            s.step_frame(1, x, "猫" * 6, frame_id=1, timestamp=1.0)
        s.step_frame(1, x, "a", frame_id=1, timestamp=1.0)
        s.step_frame(2, x, "猫", frame_id=2, timestamp=2.0)
        assert (s.position, s.committed) == (3, 2)
        assert s.operational_summary()["unseen_tag_counts"] == {
            "legacy": 1,
            "a": 1,
            "猫": 1,
        }
    with SQLiteSession.resume(db, min_position=2, octets=26, **opts) as s:
        assert s.step_frame(1, x, "a", frame_id=1, timestamp=1.0) is None
        with pytest.raises(StoreError):
            s.step_frame(1, x + 1, "a", frame_id=1, timestamp=1.0)
        s.step_frame(2, x, "猫", frame_id=2, timestamp=2.0)
        assert s.commit() == 3
        assert s.operational_summary()["unseen_tag_counts"]["猫"] == 1
        s.step_frame(3, x, "a", frame_id=3, timestamp=3.0)
        s.step_frame(4, x, "b", frame_id=4, timestamp=4.0)
        assert s.committed == 5
