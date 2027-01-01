"""C1 replay / failure checks on disposable local databases (POSIX, CPython >= 3.11)."""

import csv
import multiprocessing
import os
import signal
import sqlite3
import sys
import tempfile
from collections import Counter
from contextlib import closing
from pathlib import Path
from time import perf_counter_ns

from ledger import Ledger, Limits, Refused

PREFIX = [("hold", "tag"), ("valid", ""), ("hold", "薄"), ("loss", "")]
BATCH = [
    ("hold", "tag"),
    ("hold", "x" * 120000),
    ("valid", ""),
    ("loss", ""),
    ("hold", "é"),
    ("hold", "e\u0301"),
    ("hold", "a\0b"),
    ("hold", "a"),
    ("loss", ""),
]
TAIL = [("valid", ""), ("hold", "tag"), ("loss", ""), ("valid", ""), ("hold", "薄")]
STREAM = PREFIX + BATCH + TAIL
LO = len(PREFIX)
HI = LO + len(BATCH)
BUDGET = Limits(64, 32, 131072)


def require(ok, why):
    if not ok:
        raise AssertionError(why)


def rejects(fn, exc=Refused):
    try:
        fn()
    except exc as error:
        return error
    raise AssertionError("accepted prohibited operation")


def open_db(path, fresh=False, **kwargs):
    return Ledger(path, "R3", BUDGET, create=fresh, cache=32, **kwargs)


def advance(db, end):
    for i in range(db.q, end):
        db.apply(i, *STREAM[i])


def compare(db, ops):
    # Independent continuous fold, no Ledger/snapshot/schema calls in the oracle.
    counts = Counter()
    valid = losses = last = 0
    for kind, tag in ops:
        if kind == "valid":
            valid += 1
            last = 2
        elif kind == "loss":
            losses += 1
            last = 3
        else:
            counts[tag] += 1
            last = 1
    require(
        (db.p, db.q, db.total, db.valid, db.losses, db.symbol)
        == (len(ops), len(ops), sum(counts.values()), valid, losses, last),
        "state",
    )
    require(list(db.query().items()) == list(counts.items()), "keys/counts/order")
    require(
        db.db.execute("PRAGMA integrity_check").fetchall() == [("ok",)], "integrity"
    )


def crash(path, point, pipe):
    def hook(step):
        if point == step:
            pipe.send(step)
            os.kill(os.getpid(), signal.SIGKILL)

    with closing(open_db(path, hook=hook)) as db:
        advance(db, HI)
        db.commit()


def kill_case(path, point):
    ctx = multiprocessing.get_context("spawn")
    read, write = ctx.Pipe(duplex=False)
    child = ctx.Process(target=crash, args=(path, point, write))
    child.start()
    write.close()
    child.join(30)
    if child.is_alive():
        child.kill()
        child.join()
        raise AssertionError("child timeout")
    require(child.exitcode == -signal.SIGKILL and read.recv() == point, "wrong exit")
    read.close()
    child.close()


def interrupted(path, case):
    with closing(open_db(path)) as db:
        advance(db, HI)
        frozen = (db.light(), db.delta.copy(), db.digest.digest())
        with closing(sqlite3.connect(path, isolation_level=None)) as other:
            if case == "full":
                pages = db.db.execute("PRAGMA page_count").fetchone()[0]
                require(
                    db.db.execute(f"PRAGMA max_page_count={pages}").fetchone()
                    == (pages,),
                    "page limit",
                )
                expected = sqlite3.SQLITE_FULL
            elif case == "read_only":
                db.db.execute("PRAGMA query_only=ON")
                expected = sqlite3.SQLITE_READONLY
            else:
                other.execute("BEGIN IMMEDIATE")
                expected = sqlite3.SQLITE_BUSY
            err = rejects(db.commit, sqlite3.Error)
            require(err.sqlite_errorcode == expected, err.sqlite_errorname)
            require(db.stopped and not db.db.in_transaction, "not stopped")
            require(
                frozen
                == (
                    (db.p, db.q, db.total, len(db.delta), db.used),
                    db.delta,
                    db.digest.digest(),
                ),
                "pending changes lost",
            )
            rejects(lambda: db.apply(HI, "valid"))
            rejects(db.commit)
            rejects(db.query)
        return err.sqlite_errorname


def challenge(path, case):
    with closing(open_db(path, True)) as db:
        advance(db, LO)
        db.commit()
    if case.startswith("kill_"):
        point = case[5:]
        kill_case(path, point)
        return (HI if point == "before_ack" else LO), "SIGKILL"
    if case in ("full", "read_only", "locked"):
        return LO, interrupted(path, case)
    if case == "identity":
        for arg in [{"stream": "other"}, {"generation": 2}, {"size": 4096}]:
            rejects(lambda arg=arg: open_db(path, **arg))
        return LO, "refused"
    with closing(open_db(path)) as db:
        advance(db, HI)
        if case == "stale":
            with closing(open_db(path)) as other:
                advance(other, HI)
                other.commit()
            rejects(db.commit)
            require(db.stopped, "stale position")
        elif case == "reentrant":
            seen = []

            def check_busy(point):
                seen.append(point)
                rejects(lambda: db.apply(HI, "valid"))
                rejects(db.query)
                rejects(db.commit)

            db.hook = check_busy
            db.commit()
            require(len(seen) == 4, "missing commit hooks")
        elif case == "lost_reply":

            def lost(point):
                if point == "before_ack":
                    raise OSError("lost reply")

            db.hook = lost
            rejects(db.commit, OSError)
            require(db.stopped and db.p == LO and db.q == HI and db.delta, "ambiguous")
            rejects(db.commit)
        else:
            db.commit()
            if case == "changed":
                # Same positions, counts and final mock state. Different ordering.
                wrong = BATCH.copy()
                wrong[2], wrong[3] = wrong[3], wrong[2]
                for ops in [wrong, BATCH[:-1], [("hold", "changed")] + BATCH[1:]]:
                    rejects(lambda ops=ops: db.confirm(LO, ops))
                rejects(lambda: db.confirm(LO + 1, BATCH[1:]))
                for i in (LO, HI + 1):
                    rejects(lambda i=i: db.apply(i, "valid"))
            else:
                require(case == "duplicate", "case")
                for _ in range(2):
                    require(db.confirm(LO, BATCH) == HI, "re-ACK")
    return HI, case


def recovery(path, case):
    expected, signal_name = challenge(path, case)
    start = perf_counter_ns()
    with closing(open_db(path)) as db:
        elapsed = (perf_counter_ns() - start) / 1e6
        require(db.p == expected, "unexpected durable range")
        compare(db, STREAM[:expected])
        if expected == LO:
            rejects(lambda: db.confirm(LO, BATCH))
            advance(db, HI)
            db.commit()
        require(db.confirm(LO, BATCH) == HI, "bad receipt")
        compare(db, STREAM[:HI])
        advance(db, len(STREAM))
        db.commit()
    with closing(open_db(path)) as db:
        require(db.confirm(LO, BATCH) == HI, "historical receipt")
        compare(db, STREAM)
    return case, signal_name, expected, len(STREAM), elapsed, "MATCH"


def boundaries(path):
    with closing(Ledger(path, "R3", Limits(4, 2, 30), create=True)) as db:
        sql = []
        db.db.set_trace_callback(sql.append)
        db.apply(0, "hold", "a")
        db.apply(1, "hold", "a")
        db.apply(2, "valid")
        require(db.light() == (0, 3, 2, 1, 13) and not sql, "per-event DB use")
        db.apply(3, "loss")
        require(db.p == 4, "operation budget")
        db.apply(4, "hold", "é")
        db.apply(5, "hold", "漢")
        require(db.p == 6, "key limit")
        db.apply(6, "hold", "b" * 17)
        db.apply(7, "hold", "a")  # flush BEFORE exceeding 30 bytes
        require(db.light() == (7, 8, 6, 1, 13), "byte reservation")
        require(db.query("a") == 3, "point view")
        out = db.query()
        out.clear()
        require(db.query()["a"] == 3, "snapshot alias")
        db.commit()
        rejects(lambda: db.apply(8, "hold", "漢" * 7))
        require(db.p == db.q == 8, "oversize advanced")
        db.apply(8, "hold", "漢" * 6)
        require(db.p == 9, "exact byte limit")
        db.apply(9, "valid")
        db.apply(10, "loss")
        require(not db.delta, "empty delta")
        db.commit()
    ops = [
        ("hold", "a"),
        ("hold", "a"),
        ("valid", ""),
        ("loss", ""),
        ("hold", "é"),
        ("hold", "漢"),
        ("hold", "b" * 17),
        ("hold", "a"),
        ("hold", "漢" * 6),
        ("valid", ""),
        ("loss", ""),
    ]
    with closing(open_db(path)) as db:
        compare(db, ops)
    return "boundaries", "zero_delta", 11, 11, None, "MATCH"


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in (
        "kill_before",
        "kill_counts",
        "kill_state",
        "kill_before_ack",
        "lost_reply",
        "duplicate",
        "changed",
        "full",
        "read_only",
        "locked",
        "stale",
        "identity",
        "reentrant",
        "boundaries",
    ):
        with tempfile.TemporaryDirectory(dir=out) as d:
            path = Path(d) / "fault.sqlite"
            rows.append(
                boundaries(path) if case == "boundaries" else recovery(path, case)
            )
            print(rows[-1])
    with (out / "faults.csv").open("x", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(
            [
                (
                    "case",
                    "injection",
                    "restored_next",
                    "final_next",
                    "restore_ms",
                    "oracle",
                ),
                *rows,
            ]
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
