"""Run with trusted C2 synthetic fixture only. Single foreground writer and a separate background file."""

import gc
import hashlib
import os
import random
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from time import perf_counter_ns as now
from time import process_time_ns as cpu

import observe as o
from fixture import WORK
from measure import mkops, warm
from verify import receipt

from common import *

place = {"overlay": WORK, "tmpfs": Path("/dev/shm")}
parts = schedule()


def usage():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return round(r.ru_utime * 1e6), round(r.ru_stime * 1e6)


def before(on=True):
    u, s = usage() if on else (None, None)
    c = cpu()
    w = now()
    return w, c, u, s


def after(on=True):
    w = now()
    c = cpu()
    u, s = usage() if on else (None, None)
    return w, c, u, s


def loadinfo():
    mem = {
        k.split(":")[0]: int(k.split()[1])
        for k in Path("/proc/meminfo").read_text().splitlines()
        if k.startswith(("Dirty:", "Writeback:", "MemAvailable:"))
    }
    free = [shutil.disk_usage(d).free for d in place.values()]
    limit = int(Path("/sys/fs/cgroup/memory.max").read_text())
    cg = limit - int(Path("/sys/fs/cgroup/memory.current").read_text())
    assert min(free) >= 2**30 and cg >= 4 * 2**30
    return dict(mono=now(), free_B=free, room_B=cg, kib=mem, load=os.getloadavg())


def rest():
    a = loadinfo()
    for i in range(12):
        time.sleep(1)
        b = loadinfo()
        if b["kib"]["Writeback"] <= 8192 and b["kib"]["Dirty"] <= 524288:
            return dict(pre=a, post=b, wait=i + 1)
    raise ValueError("writeback timeout")


def checkenv():
    assert sys.platform == "linux" and __debug__
    assert (
        sha(WORK / "fixture.v2")
        == "814354a93a16643e2ec5242520665a7c5521c4cc44e2b14032c9c2e6992473aa"
    )
    assert os.sched_getaffinity(0) >= {1, 2}
    assert len({p.stat().st_dev for p in place.values()}) == 2
    for fs, p in place.items():
        assert (
            subprocess.check_output(
                ["findmnt", "-T", str(p), "-n", "-o", "FSTYPE"], text=True
            ).strip()
            == fs
        )
    loadinfo()


def write_file(root, payload, pieces):
    offset = 0
    with tempfile.NamedTemporaryFile(dir=root, delete=False) as f:
        for n in pieces:
            assert f.write(payload[offset : offset + n]) == n
            offset += n
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, root / "background")
    fd = os.open(root, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return offset


def follower(rd, ready, folder, n, mode):
    os.sched_setaffinity(0, {2})
    buf = memoryview(random.Random(SEED).randbytes(parts[n - 1]["bytes"]))
    identity = hashlib.sha256(buf).hexdigest()
    pieces = [[p[k] for k in ["head", "receipts", "v2", "trailer"]] for p in parts[:n]]
    data = []
    with tempfile.TemporaryDirectory(dir=place[mode or "tmpfs"]) as d:
        root = Path(d)
        os.write(ready, b"r")
        os.close(ready)
        first = before()
        for j, piece in enumerate(pieces, 1):
            assert os.read(rd, 1) == bytes([j])
            st = before()
            sent = write_file(root, buf, piece) if mode else 0
            en = after()
            data.append(dict(j=j, start=st, end=en, request=sent))
        final = after()
        if mode:
            assert (root / "background").read_bytes() == buf.tobytes()
        assert not os.read(rd, 1)
        os.close(rd)
    put(
        folder / "follow.json",
        dict(start=first, end=final, events=data, sha=identity, mode=mode, core=2),
    )


def start_helper(folder, n, mode):
    rd, wr = os.pipe()
    ready, signal_fd = os.pipe()

    def child():
        os.close(wr)
        os.close(ready)
        follower(rd, signal_fd, folder, n, mode)

    pid = o.fork(child)
    os.close(rd)
    os.close(signal_fd)
    os.set_blocking(wr, False)
    assert os.read(ready, 1) == b"r"
    os.close(ready)
    return pid, wr


class Clock:
    points = None

    def commit(self, *args):
        if self.points is None:
            return super().commit(*args)
        j = len(self.points) + 1
        st = before(self.measure)
        if self.fd is not None:
            assert os.write(self.fd, bytes([j])) == 1
        p = super().commit(*args)
        en = after(self.measure)
        self.points.append(
            dict(
                j=j,
                p=p,
                start=st,
                end=en,
                payload=self.v2size if isinstance(self, o.Outer) else self.bytes,
            )
        )
        return p


class Full(Clock, o.Outer):
    pass


class Diff(Clock, o.Session):
    pass


def validate(z, ops, expected, cuts, arm):
    assert z.p == z.q == len(ops) == z.engine.op_counts[o.HOLD]
    if arm == "A2":
        counts, state = o.oracle_state(z.engine)
        rec = [(l, r, h) for l, r, h, _ in o.REC.iter_unpack(z.logs)]
    else:
        counts, state = z.counts(), z._state()
        rec = list(
            z.db.execute("select start,stop,content from receipt order by start")
        )
    if expected is not None:
        assert counts == expected
    else:
        assert len(counts) == len(ops) and all(counts[op.tag] == 1 for op in ops)
    for (a, b, h), l, r in zip(rec, [0] + cuts[:-1], cuts, strict=True):
        assert (a, b, h) == (l, r, receipt(z.binding, l, ops[l:r]))
    z.points = None
    digest = o.digest(o.decoded(state, "end", arm))
    nxt = o.digest(z.apply(z.p, o.step("IDLE")))
    if arm == "B":
        z.close()
    return dict(
        receipts=o.digest([(a, b, h.hex()) for a, b, h in rec]),
        dynamics=digest,
        binding=z.binding.hex(),
        next=nxt,
    )


def run(root, b, job):
    env = rest()
    print(time.strftime("%T"), job["id"], "start", flush=True)
    os.sched_setaffinity(0, {1})
    isE = job["study"] == "E"
    pilot = job["study"] == "pilot"
    name = job["label"]
    arm = job["arm"]
    main = "overlay" if isE or name in ("P0", "P1") else "tmpfs"
    bg = {"P3": "overlay", "P4": "tmpfs"}.get(name)
    with tempfile.TemporaryDirectory(dir=place[main]) as d:
        folder = Path(d)
        path = folder / "head"
        pid = fd = None
        if not isE:
            pid, fd = start_helper(folder, 8 if pilot else 123, bg)
        warm(b)
        if isE:
            c = case(name)
            pre, ops, counts, source, _, _ = o.sources(c)
            cuts = [1 + j * 1024 for j in range(65)]
        else:
            n = 65536 if pilot else 1000000
            pre = []
            counts = None
            ops = mkops(dict(kind="tag", k=n, n=n))
            cuts = [p["p"] for p in parts if p["p"] <= n]
            h = hashlib.sha256()
            for op in ops:
                h.update(o.frame_bytes(op.wire()))
            source = h.hexdigest()
            if not pilot:
                assert (
                    source
                    == "37ebe024ef42dbb8497c3aae8a8194d43a7bec4d9d0179284e7dc6a935cd46ea"
                )

        def opened(restore):
            if arm == "A2":
                return Full(path, b, restore)
            return Diff(
                path, b, create=not restore, limits=o.Limits(1024, 2048, 262144)
            )

        a = opened(False)
        if isE:
            a.apply(0, pre[0])
            a.commit()
            assert a.p == a.q == 1
        if arm == "B":
            assert (
                a.db.execute("pragma synchronous").fetchone()[0] == 2
                and a.db.execute("pragma journal_mode").fetchone()[0] == "wal"
            )
        a.fd = fd
        a.points = []
        a.measure = job["measure"]
        gc.collect()
        status = loadinfo()
        utc = time.time_ns()
        limit = 1025 if isE else 8192
        st = before()
        if arm == "A2":
            for i, op in enumerate(ops, len(pre)):
                a.apply(i, op)
                if i + 1 == limit:
                    a.commit()
                    limit += 1024 if isE else 8192
            if a.q != a.p:
                a.commit()
        else:
            for i, op in enumerate(ops, 1):
                a.apply(i, op)
        en = after()
        follow = None
        join = 0
        if fd is not None:
            os.close(fd)
            o.wait([pid])
            join = now() - en[0]
            follow = load(folder / "follow.json")
        pts = a.points
        assert [t["p"] for t in pts] == cuts[len(pre) :]
        if not isE:
            assert all(t["payload"] == p["v2"] for t, p in zip(pts, parts))
            assert path.stat().st_size == parts[len(pts) - 1]["bytes"]
            assert [v["request"] for v in follow["events"]] == [
                p["bytes"] if bg else 0 for p in parts[: len(pts)]
            ]
        allops = pre + ops if pre else ops
        v = validate(a, allops, counts, cuts, arm)
        assert v == validate(opened(True), allops, counts, cuts, arm)
    endload = loadinfo()
    o.emit(
        root / (job["id"] + ".json"),
        dict(
            **job,
            host=env,
            at_start=status,
            after=endload,
            utc=utc,
            main=main,
            source=source,
            start=st,
            end=en,
            points=pts,
            checks=v,
            follow=follow,
            join_ns=join,
        ),
    )
    print(time.strftime("%T"), job["id"], "verified", flush=True)


def main():
    mode = sys.argv[1]
    assert mode in ("pilot", "AD", "E")
    root = Path(mode)
    checkenv()
    root.mkdir()
    b = o.bundle()
    assert len(os.listdir("/proc/self/task")) == 1
    seen = {}
    for job in load(mode + ".json"):
        checkenv()
        o.wait([o.fork(run, root, b, job)])
        r = load(root / (job["id"] + ".json"))
        ident = (r["source"], r["checks"])
        assert seen.setdefault(job["label"] if mode == "E" else mode, ident) == ident
    print(mode, "COMPLETE", flush=True)


if __name__ == "__main__":
    main()
