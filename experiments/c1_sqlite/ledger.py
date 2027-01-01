"""C1: synchronous, replayable, single-writer experiment. No NSAD imports."""

import hashlib
import sqlite3
import struct
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

# Model-external checkpoint, one repeated unknown tag (Issue #76).
REFERENCE_BYTES = 152_243
MAX_INT = (1 << 63) - 1
HEADER = struct.Struct(
    ">QQQQ"
)  # next operation, valid observations, losses, last symbol
UPSERT = """INSERT INTO counts VALUES(?,?)
            ON CONFLICT(tag) DO UPDATE SET n = n + excluded.n"""
SCHEMA = """
CREATE TABLE counts(tag TEXT NOT NULL UNIQUE, n INTEGER NOT NULL
    CHECK(typeof(n)='integer' AND n>0));
CREATE TABLE head(id INTEGER PRIMARY KEY CHECK(id=1), stream TEXT NOT NULL,
    generation INTEGER NOT NULL, pos INTEGER NOT NULL, total INTEGER NOT NULL,
    snapshot BLOB NOT NULL);
CREATE TABLE receipt(start INTEGER PRIMARY KEY, stop INTEGER NOT NULL UNIQUE,
    content BLOB NOT NULL, seal BLOB NOT NULL);
"""


class Refused(RuntimeError):
    pass


@dataclass(frozen=True)
class Limits:
    operations: int
    keys: int
    octets: int

    def __post_init__(self):
        if min(self.operations, self.keys, self.octets) <= 0:
            raise ValueError("nonpositive budget")


def snapshot(pos, valid, losses, symbol, size):
    """Only the header is meaningful. Change the padding every commit."""
    header = HEADER.pack(pos, valid, losses, symbol)
    return header + hashlib.shake_128(header).digest(size - len(header))


def seal(total, state):
    return hashlib.sha256(struct.pack(">Q", total) + state).digest()


def encode(kind, tag, budget):
    if kind not in ("hold", "valid", "loss") or type(tag) is not str:
        raise Refused("bad operation")
    if kind != "hold" and tag:
        raise Refused("unexpected tag")
    if len(tag) + 12 > budget and kind == "hold":
        raise Refused("oversized tag")
    data = tag.encode("utf-8")
    if len(data) + 12 > budget and kind == "hold":
        raise Refused("oversized tag")
    return data


def feed(h, kind, data):
    h.update(kind.encode("ascii") + struct.pack(">I", len(data)))
    h.update(data)


@contextmanager
def transaction(db, begin):
    db.execute(begin)
    try:
        yield
        db.execute("COMMIT")
    except BaseException:
        if db.in_transaction:
            db.rollback()
        raise


class Ledger:
    """Serial calls only. R1/R2 are write-cost controls with no restart contract."""

    def __init__(
        self,
        path,
        mode,
        limits,
        *,
        create,
        stream="synthetic",
        generation=1,
        size=REFERENCE_BYTES,
        cache=2048,
        hook=None,
    ):
        if mode not in ("R1", "R2", "R3") or (mode == "R1" and limits.operations != 1):
            raise ValueError("bad mode/batch")
        if size < HEADER.size or cache < 1 or not 0 < generation <= MAX_INT:
            raise ValueError("bad parameters")
        if not create and mode != "R3":
            raise Refused("control has no restore state")
        self.mode, self.limits, self.size = mode, limits, size
        self.identity = (stream, generation)
        self.hook = hook
        self.stopped = self.busy = False
        self.p = self.q = self.total = self.valid = self.losses = self.symbol = 0
        self._clear()
        path = Path(path)
        if create:
            path.touch(exist_ok=False)
        self.db = db = sqlite3.connect(
            path.resolve().as_uri() + "?mode=rw",
            uri=True,
            isolation_level=None,
            timeout=0.0,
        )
        try:
            journal = db.execute(
                "PRAGMA journal_mode=WAL" if create else "PRAGMA journal_mode"
            ).fetchone()[0]
            db.execute("PRAGMA synchronous=FULL")
            db.execute("PRAGMA fullfsync=ON")
            db.execute("PRAGMA mmap_size=0")
            db.execute(f"PRAGMA cache_size=-{int(cache)}")
            db.execute("PRAGMA wal_autocheckpoint=1000")
            if journal != "wal" or db.execute("PRAGMA synchronous").fetchone()[0] != 2:
                raise Refused("WAL/FULL required")
            if create:
                db.executescript(SCHEMA)
                if mode == "R3":
                    db.execute(
                        "INSERT INTO head VALUES(1,?,?,0,0,?)",
                        (*self.identity, snapshot(0, 0, 0, 0, size)),
                    )
            else:
                self._restore()
        except BaseException:
            db.close()
            raise

    def close(self):
        # Never auto-save on close. The caller explicitly commits before ACK.
        self.db.close()
        self.stopped = True

    def _clear(self):
        self.delta = {}
        self.used = 0
        self.digest = hashlib.sha256()

    def _restore(self):
        with transaction(self.db, "BEGIN"):
            row = self.db.execute(
                "SELECT stream,generation,pos,total,snapshot FROM head"
            ).fetchone()
            if row is None or row[:2] != self.identity or len(row[4]) != self.size:
                raise Refused("identity or state size")
            self.p, self.total, state = row[2:]
            self.q, self.valid, self.losses, self.symbol = HEADER.unpack_from(state)
            tip = self.db.execute(
                "SELECT stop,seal FROM receipt ORDER BY stop DESC LIMIT 1"
            ).fetchone()
            if (
                self.p != self.q
                or self.total + self.valid + self.losses != self.q
                or tip != ((self.q, seal(self.total, state)) if self.q else None)
            ):
                raise Refused("inconsistent checkpoint")

    def _ready(self):
        if self.stopped or self.busy:
            raise Refused("intake stopped")

    def apply(self, offset, kind, tag=""):
        self._ready()
        if type(offset) is not int or offset != self.q or offset >= MAX_INT:
            raise Refused("noncontiguous operation")
        data = encode(kind, tag, self.limits.octets)
        if kind == "hold":
            new = tag not in self.delta
            cost = len(data) + 12
            if new and self.used + cost > self.limits.octets:
                self.commit("before_bytes")
            if new:
                self.used += cost
            self.delta[tag] = self.delta.get(tag, 0) + 1
            self.total += 1
        elif kind == "valid":
            self.valid += 1
        else:
            self.losses += 1
        # Toy dynamics never reads the accumulated diagnostics.
        self.symbol = {"hold": 1, "valid": 2, "loss": 3}[kind]
        self.q += 1
        if self.mode == "R3":
            feed(self.digest, kind, data)
        if self.used == self.limits.octets:
            self.commit("bytes")
        elif len(self.delta) == self.limits.keys:
            self.commit("keys")
        elif self.q - self.p == self.limits.operations:
            self.commit("operations")

    def _check_position(self):
        row = self.db.execute(
            "SELECT stream,generation,pos FROM head WHERE id=1"
        ).fetchone()
        if row != (*self.identity, self.p):
            raise Refused("stale writer or wrong stream")

    def commit(self, reason="explicit"):
        self._ready()
        if self.p == self.q:
            return self.p
        self.busy = True
        try:
            if self.hook:
                self.hook("before")
            with transaction(self.db, "BEGIN IMMEDIATE"):
                if self.mode == "R3":
                    self._check_position()
                self.db.executemany(UPSERT, self.delta.items())
                if self.hook:
                    self.hook("counts")
                if self.mode == "R3":
                    state = snapshot(
                        self.q, self.valid, self.losses, self.symbol, self.size
                    )
                    self.db.execute(
                        "UPDATE head SET pos=?,total=?,snapshot=? WHERE id=1",
                        (self.q, self.total, state),
                    )
                    if self.hook:
                        self.hook("state")
                    self.db.execute(
                        "INSERT INTO receipt VALUES(?,?,?,?)",
                        (self.p, self.q, self.digest.digest(), seal(self.total, state)),
                    )
            if self.hook:
                self.hook("before_ack")
            self.p = self.q
            self._clear()
            return self.p
        except BaseException:
            # Even a lost COMMIT reply is ambiguous. No in-place retry or live view.
            self.stopped = True
            raise
        finally:
            self.busy = False

    def confirm(self, start, operations):
        """Re-ACK only a previously committed, identical batch after reopening."""
        self._ready()
        if self.mode != "R3":
            raise Refused("no receipt")
        h = hashlib.sha256()
        stop = start
        for kind, tag in operations:
            feed(h, kind, encode(kind, tag, self.limits.octets))
            stop += 1
        with transaction(self.db, "BEGIN"):
            self._check_position()
            row = self.db.execute(
                "SELECT stop,content FROM receipt WHERE start=?", (start,)
            ).fetchone()
            if row != (stop, h.digest()):
                raise Refused("unconfirmed range or changed content")
        return stop

    def light(self):
        self._ready()
        return self.p, self.q, self.total, len(self.delta), self.used

    def query(self, tag=None):
        self._ready()
        with transaction(self.db, "BEGIN"):
            if self.mode == "R3":
                self._check_position()
            if tag is not None:
                row = self.db.execute(
                    "SELECT n FROM counts WHERE tag=?", (tag,)
                ).fetchone()
                return (row[0] if row else 0) + self.delta.get(tag, 0)
            result = dict(self.db.execute("SELECT tag,n FROM counts ORDER BY rowid"))
            for t, n in self.delta.items():
                result[t] = result.get(t, 0) + n
            if sum(result.values()) != self.total:
                raise Refused("count mismatch")
            return result
