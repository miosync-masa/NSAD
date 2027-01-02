"""Opt-in single-writer recovery for trusted, local NSAD deployments.

The native engine owns every decision. Only the returned committed position
acknowledges input. Outputs are provisional until covered by that position.
See docs/sqlite-session.md for the replay and storage assumptions.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import pickle
import sqlite3
import struct
import tempfile

import numpy as np

from context_conditioned_nsad.engine import (
    ContextConditionedNSADEngine,
    OP_CONTEXT_UNSEEN_OR_THIN_HOLD as HOLD,
)
from lambda3_detector.gate2.streaming_engine import NSADStreamingEngine


class StoreError(RuntimeError):
    """Invalid store, stale writer or conflicting input."""


_ENGINES = {"context": ContextConditionedNSADEngine, "core": NSADStreamingEngine}
_FORMAT = "nsad-sqlite-1"
_MAX = 2**63 - 1
_SCHEMA = (
    "CREATE TABLE origin(id INTEGER PRIMARY KEY CHECK(id=1), seed BLOB NOT NULL)",
    "CREATE TABLE head(id INTEGER PRIMARY KEY CHECK(id=1), start INTEGER, pos INTEGER,"
    " chain BLOB, finished INTEGER, state BLOB, seal BLOB)",
    "CREATE TABLE receipt(seq INTEGER PRIMARY KEY, digest BLOB NOT NULL, held TEXT)",
    "CREATE TABLE counts(tag TEXT PRIMARY KEY NOT NULL, n INTEGER NOT NULL "
    "CHECK(typeof(n)='integer' AND n>0))",
)


def _require(ok, message):
    if not ok:
        raise StoreError(message)


def _sha(data):
    return hashlib.sha256(data).digest()


def _encode(*args):
    return json.dumps(
        args, ensure_ascii=True, separators=(",", ":"), allow_nan=False
    ).encode("ascii")


def _advance(chain, seq, digest, tag):
    return _sha(chain + _encode(seq, digest.hex(), tag))


def _head(start, pos, chain, finished, state):
    seal = _sha(_encode(start, pos, int(finished)) + chain + state)
    return start, pos, chain, int(finished), state, seal


def _exclusive(path):
    os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))


class _Delta:
    """Hook the existing HOLD decision. Never materialize history during a save."""

    def __init__(self):
        self.counts = {}
        self.held = None
        self.used = 0

    def record_hold(self, tag):
        _require(self.held is None, "multiple HOLD records in one step")
        self.held = tag
        if tag not in self.counts:
            self.used += 12 + len(tag.encode())
        self.counts[tag] = self.counts.get(tag, 0) + 1

    def snapshot(self):
        return {}


class SQLiteSession:
    """Own a private engine and a single local WAL connection. Use create/resume."""

    @classmethod
    def create(cls, path, checkpoint, *, position, **options):
        """Import a trusted self-contained checkpoint at a caller-attested position."""
        _require(type(position) is int and 0 <= position < _MAX, "invalid position")
        seed = Path(checkpoint).read_bytes()
        return cls(path, initial=(position, seed), **options)

    @classmethod
    def resume(cls, path, *, min_position, **options):
        """Open existing state only. Supply at least the last acknowledged position."""
        _require(
            type(min_position) is int and 0 <= min_position <= _MAX, "invalid floor"
        )
        return cls(path, floor=min_position, **options)

    def __init__(
        self,
        path,
        *,
        kind,
        stream,
        generation,
        seed_sha256,
        operations=2048,
        keys=2048,
        octets=1048576,
        initial=None,
        floor=None,
    ):
        _require((initial is None) != (floor is None), "use create or resume")
        _require(
            kind in _ENGINES
            and all(type(x) is str and x for x in (stream, generation, seed_sha256)),
            "identity",
        )
        _require(
            all(type(x) is int and x > 0 for x in (operations, keys, octets)),
            "invalid limits",
        )
        self._limits = operations, keys, octets
        self._context = kind == "context"
        self._pending = []
        self._delta = _Delta()
        self._failed = False
        self._path = Path(path).parent.resolve() / Path(path).name
        _require(not self._path.is_symlink(), "symlink")
        if initial is not None:
            self._check_target(self._path)
            _exclusive(self._path)
        self._db = db = sqlite3.connect(
            self._path.as_uri() + "?mode=rw", uri=True, timeout=0, isolation_level=None
        )
        try:
            mode = "PRAGMA journal_mode" + ("=WAL" if initial is not None else "")
            _require(db.execute(mode).fetchone() == ("wal",), "WAL required")
            for name, value in (
                ("synchronous", 2),
                ("fullfsync", 1),
                ("wal_autocheckpoint", 1000),
            ):
                db.execute(f"PRAGMA {name}={value}")
                _require(db.execute(f"PRAGMA {name}").fetchone() == (value,), name)
            db.execute("BEGIN IMMEDIATE")
            if initial is not None:
                start, seed = initial
                for statement in _SCHEMA:
                    db.execute(statement)
                db.execute("INSERT INTO origin VALUES(1,?)", (seed,))
            else:
                _require(
                    db.execute("PRAGMA integrity_check").fetchall() == [("ok",)],
                    "SQLite integrity",
                )
                seed = db.execute("SELECT seed FROM origin WHERE id=1").fetchone()
                _require(seed, "missing origin")
                seed = seed[0]
                row = db.execute(
                    "SELECT start,pos,chain,finished,state,seal " "FROM head WHERE id=1"
                ).fetchone()
                _require(row and row[1] >= floor, "absent or regressed frontier")
                start = row[0]
            _require(_sha(seed).hex() == seed_sha256, "seed mismatch")
            chain = _sha(_encode(_FORMAT, kind, stream, generation, seed_sha256, start))
            # Use native model, runtime and numerical-identity checks on exact seed bytes.
            with tempfile.TemporaryDirectory(dir=self._path.parent) as tmp:
                native = Path(tmp) / "seed"
                native.write_bytes(seed)
                self._engine = _ENGINES[kind].load_checkpoint(native)

            baseline = self._engine.unseen_tag_counts if self._context else {}
            _require(
                all(type(v) is int and v > 0 for v in baseline.values()),
                "invalid initial counts",
            )
            if self._context:
                _require(
                    sum(baseline.values()) == self._engine.op_counts[HOLD],
                    "inconsistent initial counts",
                )
                self._engine._tag_diagnostics = self._delta
            if initial is not None:
                db.executemany("INSERT INTO counts VALUES(?,?)", baseline.items())
                row = _head(start, start, chain, False, self._snapshot())
                db.execute("INSERT INTO head VALUES(1,?,?,?,?,?,?)", row)
            else:
                pos = start
                for seq, digest, tag in db.execute(
                    "SELECT seq,digest,held FROM receipt ORDER BY seq"
                ):
                    _require(seq == pos, "receipt gap")
                    chain = _advance(chain, seq, digest, tag)
                    pos += 1
                _require(
                    row == _head(start, pos, chain, row[3], row[4])
                    and row[3] in (0, 1),
                    "identity or state integrity",
                )
                self._verify_counts(baseline)
                state = pickle.loads(row[4])  # trusted storage only
                self._engine.load_state_dict(state)
                if self._context:
                    _require(not self._engine.unseen_tag_counts, "duplicate history")
                    self._engine._tag_diagnostics = self._delta
                    total = db.execute(
                        "SELECT coalesce(sum(n),0) FROM counts"
                    ).fetchone()
                    _require(total[0] == self._engine.op_counts[HOLD], "HOLD mismatch")
            self._start, self._pos, self._chain, self._finished, _, self._seal = row
            db.execute("COMMIT")
        except BaseException:
            db.close()
            raise

    def _verify_counts(self, baseline):
        # A missing index row must not disappear from a join.
        db = self._db
        for tag, n in db.execute(
            "SELECT held,count(*) FROM receipt WHERE held IS NOT NULL GROUP BY held"
        ):
            expected = n + baseline.pop(tag, 0)
            _require(
                db.execute("SELECT n FROM counts WHERE tag=?", (tag,)).fetchone()
                == (expected,),
                "receipt/count mismatch",
            )
        for tag, n in baseline.items():
            _require(
                db.execute("SELECT n FROM counts WHERE tag=?", (tag,)).fetchone()
                == (n,),
                "migration count mismatch",
            )
        if not self._context:
            _require(
                db.execute("SELECT 1 FROM counts LIMIT 1").fetchone() is None
                and db.execute(
                    "SELECT 1 FROM receipt WHERE held IS NOT NULL LIMIT 1"
                ).fetchone()
                is None,
                "unexpected core counts",
            )

    def _snapshot(self):
        if self._context:
            _require(
                self._engine._tag_diagnostics is self._delta, "detached diagnostics"
            )
        return pickle.dumps(self._engine.get_state_dict(), protocol=5)

    def _ready(self):
        _require(not self._failed, "closed or failed, resume required")

    @property
    def committed(self):
        self._ready()
        return self._pos

    @property
    def position(self):
        return self.committed + len(self._pending)

    @property
    def finished(self):
        self._ready()
        return bool(self._finished)

    def step_frame(
        self, seq, x_raw, context_tag=None, *, frame_id=None, timestamp=None
    ):
        """Return the native result or None for an identical committed replay."""
        _require(
            (type(context_tag) is str if self._context else context_tag is None)
            and (frame_id is None or type(frame_id) is int),
            "tag or frame",
        )
        x = np.array(x_raw, dtype=np.float64, copy=True)
        _require(x.ndim == 1, "one vector required")
        stamp = None if timestamp is None else float(timestamp)
        ts = None if stamp is None else struct.pack(">d", stamp).hex()
        digest = _sha(
            _encode("frame", context_tag, frame_id, ts) + x.astype(">f8").tobytes()
        )
        args = (x, context_tag) if self._context else (x,)
        return self._apply(
            seq,
            digest,
            context_tag,
            False,
            lambda: self._engine.step_frame(*args, frame_id=frame_id, timestamp=stamp),
        )

    def notify_comm_loss(self, seq, timestamp, reason="heartbeat_timeout"):
        _require(type(reason) is str, "reason")
        t = float(timestamp)
        return self._apply(
            seq,
            _sha(_encode("loss", struct.pack(">d", t).hex(), reason)),
            None,
            False,
            lambda: self._engine.notify_comm_loss(t, reason),
        )

    def flush(self, seq):
        """Close the finite stream as one operation and commit it."""
        return self._apply(seq, _sha(b"flush"), None, True, self._engine.flush)

    def _apply(self, seq, digest, tag, end, invoke):
        self._ready()
        _require(type(seq) is int and self._start <= seq < _MAX, "invalid position")
        if seq < self._pos:
            row = self._db.execute(
                "SELECT digest FROM receipt WHERE seq=?", (seq,)
            ).fetchone()
            _require(row == (digest,), "conflicting replay")
            return None
        _require(
            seq == self.position and not self._finished, "gap, pending replay or end"
        )
        ops, keys, octets = self._limits
        delta = self._delta
        if tag is not None and tag not in self._engine.bundle.supported_contexts:
            if tag not in delta.counts:
                cost = 12 + len(tag.encode())
                _require(cost <= octets, "tag exceeds budget")
                if delta.used + cost > octets:
                    self.commit()  # still at the previous engine prefix
        try:
            delta.held = None
            result = invoke()
            if tag is not None:
                expected = result.operational_status == [HOLD]
                _require(delta.held == (tag if expected else None), "HOLD routing")
            self._pending.append((seq, digest, delta.held))
            self._finished = end
            if (
                end
                or len(self._pending) >= ops
                or len(delta.counts) >= keys
                or delta.used >= octets
            ):
                self.commit()
            return result
        except BaseException:
            self._failed = True
            raise

    def _check_head(self):
        current = self._db.execute("SELECT seal FROM head WHERE id=1").fetchone()
        _require(current == (self._seal,), "stale frontier")

    def commit(self):
        """Return the acknowledged next operation position only after COMMIT."""
        self._ready()
        db = self._db
        try:
            db.execute("BEGIN IMMEDIATE")
            self._check_head()
            if not self._pending:
                db.execute("COMMIT")
                return self._pos
            pos = self.position
            chain = self._chain
            for entry in self._pending:
                chain = _advance(chain, *entry)
            row = _head(self._start, pos, chain, self._finished, self._snapshot())
            db.executemany("INSERT INTO receipt VALUES(?,?,?)", self._pending)
            db.executemany(
                "INSERT INTO counts VALUES(?,?) ON CONFLICT(tag) "
                "DO UPDATE SET n=n+excluded.n",
                self._delta.counts.items(),
            )
            db.execute(
                "UPDATE head SET start=?,pos=?,chain=?,finished=?,state=?,seal=? "
                "WHERE id=1",
                row,
            )
            db.execute("COMMIT")
            self._pos, self._chain, self._seal = pos, chain, row[-1]
            self._pending.clear()
            self._delta.counts.clear()
            self._delta.used = 0
            return pos
        except BaseException:
            self._failed = True
            if db.in_transaction:
                db.rollback()
            raise

    def _check_target(self, path):
        for suffix in ("", "-shm", "-wal", "-journal"):
            _require(not os.path.lexists(str(path) + suffix), "target exists")
        _require(
            path.resolve()
            not in [Path(str(self._path) + s) for s in ("-wal", "-shm", "-journal")],
            "reserved sidecar",
        )

    def _full(self, action):
        self._ready()
        self._db.execute("BEGIN")
        try:
            self._check_head()
            if self._context:
                counts = dict(self._db.execute("SELECT tag,n FROM counts"))
                for tag, n in self._delta.counts.items():
                    counts[tag] = counts.get(tag, 0) + n
                self._engine.unseen_tag_counts = counts
            return action()
        finally:
            if self._context:
                self._engine._tag_diagnostics = self._delta
            self._db.rollback()

    def operational_summary(self):
        """Full history, including provisional operations."""
        return self._full(self._engine.operational_summary)

    def export_checkpoint(self, path):
        """Export a committed native checkpoint to a fresh destination."""
        _require(self.position == self.committed, "commit first")
        path = Path(path)
        self._check_target(path)
        return self._full(lambda: self._engine.save_checkpoint(path))

    def backup(self, path):
        """Create a consistent SQLite backup while quiescent, including WAL commits."""
        _require(self.position == self.committed, "commit first")
        path = Path(path)
        self._check_target(path)
        _exclusive(path)
        destination = sqlite3.connect(path)
        try:
            self._check_head()
            self._db.backup(destination)
        finally:
            destination.close()

    def close(self):
        """Discard provisional work. No implicit acknowledgement."""
        self._failed = True
        self._db.close()

    def __enter__(self):
        self._ready()
        return self

    def __exit__(self, *exc):
        self.close()
