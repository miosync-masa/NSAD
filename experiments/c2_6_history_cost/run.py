"""Isolated Linux C2.6 runner. Use only trusted synthetic fixtures."""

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

PLAN = Path("plan.json")
SHA = hashlib.sha256
assert (
    __debug__
    and SHA(PLAN.read_bytes()).hexdigest()
    == "5ec94abf7791b8dc34ea2f13660882eed859dcd68d6b9f6220249028ef9dfd90"
)
plan = json.loads(PLAN.read_bytes())
cases = {c["case"]: c for c in plan["cases"]}
data = Path(os.environ.get("C26_PATH", "data"))
POINTS = (
    "p elapsed_ns pause_ns pause_cpu_ns payload_B distinct changed_bytes reason".split()
)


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
        self.events.append(
            (
                p,
                end - self.t0,
                end - start,
                cpu() - c,
                self.v2size if a2 else self.bytes,
                keys,
                cost,
                args[0] if args else "interval",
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
        r = trial(cases[meta["case"]], meta["arm"], meta["logged"], b, Path(d) / "head")
        emit(name, {**meta, **r})


def lane(b, group, index, core):
    os.sched_setaffinity(0, {core})
    for block in plan["blocks"]:
        if block["group"] != group or (block["rep"] - 1) % 3 != index:
            continue
        pairs = {}
        for order, job in enumerate(block["tasks"]):
            case = job["case"]
            name = (
                data
                / "raw"
                / f"{group}-{case}-r{block['rep']:02}-{job['arm']}-{int(job['logged'])}.json"
            )
            meta = dict(group=group, rep=block["rep"], order=order, core=core, **job)
            wait([fork(execute, b, meta, name)])
            r = json.loads(name.read_bytes())
            check = (r["input_sha"], r["checks"])
            assert pairs.setdefault(case, check) == check, (case, pairs[case], check)


def main():
    b = bundle()
    assert len(os.listdir("/proc/self/task")) == 1
    if sys.argv[1:] == ["smoke"]:
        for c in (plan["cases"][0], plan["cases"][9]):
            m = 2
            case = dict(
                c, N=m * c["L"], M=m, **{k: c[k][:m] for k in ["add", "Kj", "Dj"]}
            )
            with tempfile.TemporaryDirectory(dir=WORK) as d:
                x, y = [trial(case, a, True, b, Path(d) / a) for a in ("A2", "B")]
                assert x["checks"] == y["checks"], (x["checks"], y["checks"])
                print(case["case"], x["points"], y["points"])
        return
    assert sys.argv[1:] == ["run"]
    cpus = sorted(os.sched_getaffinity(0))
    lanes = [1, 2, 4] if {1, 2, 4} <= set(cpus) else cpus[:3]
    assert len(lanes) == 3
    (data / "raw").mkdir(parents=True, exist_ok=False)
    emit(
        data / "start.json",
        dict(
            utc_start_ns=time.time_ns(),
            cores=lanes,
            runner=SHA(Path(__file__).read_bytes()).hexdigest(),
            fixture=SHA((WORK / "fixture.v2").read_bytes()).hexdigest(),
        ),
    )
    for group in ("I", "II", "III", "LOG"):
        wait([fork(lane, b, group, i, core) for i, core in enumerate(lanes)])
    emit(data / "end.json", dict(utc_end_ns=time.time_ns()))


if __name__ == "__main__":
    main()
