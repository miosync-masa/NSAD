"""Derived from C2.6 run.py. Add the ending process clock, use the SONAR-08 schedule."""

import sys, os, json, hashlib, time, gc, tempfile, traceback
from collections import Counter
from pathlib import Path
from time import perf_counter_ns as ns, process_time_ns as cpu
import bench  # Resolve the frozen C2 helper before fixture prepends C1.
from outer import Outer, REC, HEADER
from adapter import Session, Limits
from fixture import WORK, bundle, step, HOLD, frame_bytes
from measure import warm, io, rss
from verify import digest, decoded, oracle_state

from paths08 import case, schedule
import platform, sqlite3

SHA = hashlib.sha256
assert __debug__
POINTS = "p elapsed_ns pause_ns pause_cpu_ns payload_B distinct changed_bytes reason cpu_end_ns".split()


class Trace:
    recording = False

    def commit(self, *args):
        if not self.recording:
            return super().commit(*args)
        a2 = isinstance(self, Outer)
        keys = len(self.engine.unseen_tag_counts) if a2 else len(self.delta)
        cost = 0 if a2 else self.used
        c = cpu()
        start = ns()
        p = super().commit(*args)
        end = ns()
        c1 = cpu()
        self.events.append(
            (
                p,
                end - self.t0,
                end - start,
                c1 - c,
                self.v2size if a2 else self.bytes,
                keys,
                cost,
                args[0] if args else "interval",
                c1 - self.c0,
            )
        )
        return p


class A(Trace, Outer):
    pass


class B(Trace, Session):
    pass


def sources(c):
    L = c["L"]
    make = lambda x: step("u%011d" % x)
    pre = [make(0)] if c["pre"] == 1 else [make(i + 1) for i in range(c["pre"])]
    ops = []
    counts = Counter(o.tag for o in pre)
    changes = 0
    last = pre[-1].tag
    new = 0
    for j, (k, d, add) in enumerate(zip(c["Kj"], c["Dj"], c["add"])):
        if c["study"] == "II":
            row = [make(1 + ((j * d + (i % d)) % 2048)) for i in range(L)]
        else:
            assert 2 * add <= L
            row = [
                make(new + i // 2 + 1 if i % 2 == 0 and i < 2 * add else 0)
                for i in range(L)
            ]
            new += add
        part = Counter(o.tag for o in row)
        counts.update(part)
        assert (len(counts), len(part)) == (k, d)
        for o in row:
            changes += o.tag != last
            last = o.tag
        ops.extend(row)
    h = SHA()
    total = 0
    for seq in (pre, ops):
        for op in seq:
            buf = frame_bytes(op.wire())
            total += len(buf)
            h.update(buf)
    return pre, ops, counts, h.hexdigest(), total, changes


def trial(c, arm, logged, b, path):
    a2 = arm == "A2"
    warm(b)
    pre, ops, target, source, octets, changes = sources(c)
    n, L, p0 = c["N"], c["L"], len(pre)
    assert len(ops) == n
    limits = Limits(L, 2048, 262144)

    def opened(restore):
        if a2:
            return (A if logged else Outer)(path, b, restore)
        return (B if logged else Session)(path, b, create=not restore, limits=limits)

    a = opened(False)
    for i, op in enumerate(pre):
        a.apply(i, op)
    if a.p != p0:
        a.commit()
    assert a.q == a.p == p0
    if not a2:
        settings = {
            key: a.db.execute("pragma " + key).fetchone()[0]
            for key in [
                "journal_mode",
                "synchronous",
                "fullfsync",
                "wal_autocheckpoint",
                "page_size",
            ]
        }
        assert settings["journal_mode"] == "wal" and settings["synchronous"] == 2
    else:
        settings = {}
    if logged:
        a.events = []
        a.recording = True
    gc.collect()
    r0 = rss()
    w0 = io()
    utc = time.time_ns()
    cpu0 = cpu()
    t0 = ns()
    if logged:
        a.t0 = t0
        a.c0 = cpu0
    if a2:
        stop = p0 + L
        for i, op in enumerate(ops, p0):
            a.apply(i, op)
            if i + 1 == stop:
                a.commit()
                stop += L
    else:
        for i, op in enumerate(ops, p0):
            a.apply(i, op)
    wall = ns() - t0
    spent = cpu() - cpu0
    w1 = io()
    r1 = rss()
    assert a.p == a.q == n + p0
    points = a.events if logged else []
    cuts = [p0 + j * L for j in range(1, c["M"] + 1)]
    if logged:
        assert [v[0] for v in points] == cuts
        assert [v[5] for v in points] == c["Kj" if a2 else "Dj"]
        if not a2:
            assert [v[6] for v in points] == [24 * d for d in c["Dj"]]

    def validate(a):
        if a2:
            receipts = [(s, t, h.hex()) for s, t, h, _ in REC.iter_unpack(a.logs)]
            counts, state = oracle_state(a.engine)
        else:
            receipts = [
                (s, t, h.hex())
                for s, t, h in a.db.execute(
                    "select start,stop,content from receipt order by start"
                )
            ]
            counts, state = a.counts(), a._state()
        assert [(s, t) for s, t, h in receipts] == list(
            zip([0, p0] + cuts[:-1], [p0] + cuts)
        )
        assert a.p == n + p0 == a.engine.op_counts[HOLD] and counts == target
        return dict(
            receipts=digest(receipts),
            history=digest(dict(counts)),
            dynamics=digest(decoded(state, "final", arm)),
            binding=a.binding.hex(),
        )

    v = validate(a)
    if a2:
        assert path.stat().st_size == HEADER.size + 32 + len(a.logs) + a.v2size
    else:
        a.close()
    a = opened(True)
    assert v == validate(a)
    v["next"] = digest(a.apply(a.p, step("IDLE")))
    if not a2:
        a.close()
    return dict(
        input_sha=source,
        input_B=octets,
        switches=changes,
        checks=v,
        utc_start_ns=utc,
        wall_ns=wall,
        cpu_ns=spent,
        os_write_B=w1["write_bytes"] - w0["write_bytes"],
        rss_start=r0,
        rss_end=r1,
        sqlite=settings,
        columns=POINTS,
        points=points,
    )


def emit(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, separators=(",", ":"), allow_nan=False)


def wait(children):
    results = [os.waitpid(pid, 0)[1] for pid in children]
    if any(results):
        raise RuntimeError(results)


def fork(fn, *args):
    pid = os.fork()
    if pid:
        return pid
    try:
        fn(*args)
    except BaseException:
        traceback.print_exc()
        os._exit(1)
    os._exit(0)


def execute(b, meta, name):
    print(time.strftime("%T"), name.stem, flush=True)
    with tempfile.TemporaryDirectory(dir=WORK) as d:
        r = trial(case(meta["case"]), meta["arm"], meta["logged"], b, Path(d) / "head")
        emit(name, {**meta, **r})


def main():
    root = Path(sys.argv[1]).resolve()
    root.mkdir()
    assert (
        SHA((WORK / "fixture.v2").read_bytes()).hexdigest()
        == "814354a93a16643e2ec5242520665a7c5521c4cc44e2b14032c9c2e6992473aa"
    )
    core = sorted(os.sched_getaffinity(0))[1]
    os.sched_setaffinity(0, {core})
    b = bundle()
    assert len(os.listdir("/proc/self/task")) == 1
    emit(
        root / "config.json",
        dict(
            python=platform.python_version(),
            kernel=platform.release(),
            sqlite=sqlite3.sqlite_version,
            core=core,
            fixture=SHA((WORK / "fixture.v2").read_bytes()).hexdigest(),
            runner=SHA(Path(__file__).read_bytes()).hexdigest(),
            schedule=list(schedule()),
            wall="perf_counter_ns",
            cpu="process_time_ns",
            fs="overlay",
            pre=1,
            tags_B=12,
            limits=[1024, 2048, 262144],
        ),
    )
    pairs = {}
    for no, (rep, key, arm) in enumerate(schedule()):
        name = root / f"{key}-{rep}-{arm}.json"
        meta = dict(rep=rep, case=key, arm=arm, logged=True, order=no)
        wait([fork(execute, b, meta, name)])
        d = json.loads(name.read_bytes())
        ident = (d["input_sha"], d["checks"])
        assert pairs.setdefault(key, ident) == ident
    print("36 runs matched", flush=True)


if __name__ == "__main__":
    main()
