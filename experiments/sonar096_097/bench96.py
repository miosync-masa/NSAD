"""New synthetic runs only. Import experiment adapters, never alter the product."""

import os, sys, gc, time, random, tempfile, struct, hashlib, json
from pathlib import Path
from time import perf_counter_ns as now
import run95 as base
from run95 import before, after, parts, o, place, loadinfo
from common import load, put
from recorder import Capture

PACK = struct.Struct(">BQ")
W = Path(os.environ["W"])


def child(rd, wr, ack, ready, folder, mode, n):
    os.close(wr)
    os.close(ack)
    os.sched_setaffinity(0, {2})
    buf = memoryview(random.Random(7609501).randbytes(parts[n - 1]["bytes"]))
    identity = hashlib.sha256(buf).hexdigest()
    events = []
    with tempfile.TemporaryDirectory(dir=place[mode or "tmpfs"]) as d:
        root = Path(d)
        os.write(ready, b"r")
        os.close(ready)
        st = before()
        for k in range(n):
            p = parts[k]
            j, due = PACK.unpack(os.read(rd, PACK.size))
            recv = now()
            assert j == k + 1
            if due > recv:
                time.sleep((due - recv) / 1e9)
            a = before()
            sent = (
                base.write_file(
                    root, buf, [p[v] for v in ["head", "receipts", "v2", "trailer"]]
                )
                if mode
                else 0
            )
            z = after()
            events.append(dict(j=j, received=recv, due=due, start=a, end=z, sent=sent))
        en = after()
        assert not os.read(rd, 1)
        # Parent closes the pipe after its last clock. No file readback during that clock.
        if mode:
            assert (root / "background").read_bytes() == buf.tobytes()
    put(
        folder / "f.json",
        dict(mode=mode, events=events, buffer=identity, start=st, end=en),
    )


class Fore(o.Outer):
    def commit(self):
        j = len(self.pts) + 1
        st = before(self.measure)

        def tell(t):
            due = t + self.delay[j - 1]
            notice = now()
            assert os.write(self.fd, PACK.pack(j, due)) == PACK.size
            return notice, now(), due

        if self.phase != 1:
            msg = tell(st[0])
        p = super().commit()
        en = after(self.measure)
        if self.phase == 1:
            msg = tell(en[0])
        self.pts.append(
            dict(j=j, p=p, payload=self.v2size, start=st, end=en, notice=msg)
        )
        return p


def one(root, b, job):
    h = base.rest()
    print(time.strftime("%T"), job["id"], "start", flush=True)
    os.sched_setaffinity(0, {1})
    media = {"P3": "overlay", "P4": "tmpfs", "N": None}[job["label"]]
    n = len(job["delay"])
    with tempfile.TemporaryDirectory(dir=place["tmpfs"]) as d:
        folder = Path(d)
        rd, wr = os.pipe()
        ack, ready = os.pipe()
        pid = o.fork(child, rd, wr, ack, ready, folder, media, n)
        os.close(rd)
        os.close(ready)
        os.set_blocking(wr, False)
        assert os.read(ack, 1) == b"r"
        os.close(ack)
        base.warm(b)
        total = parts[n - 1]["p"]
        ops = base.mkops(dict(kind="tag", k=total, n=total))
        sha = hashlib.sha256()
        for x in ops:
            sha.update(o.frame_bytes(x.wire()))
        source = sha.hexdigest()
        if n == 123:
            assert (
                source
                == "37ebe024ef42dbb8497c3aae8a8194d43a7bec4d9d0179284e7dc6a935cd46ea"
            )
        path = folder / "head"
        a = Fore(path, b, False)
        a.pts = []
        a.phase = job["phase"]
        a.delay = job["delay"]
        a.fd = wr
        a.measure = job["measure"]
        cuts = [x["p"] for x in parts[:n]]
        gc.collect()
        host = loadinfo()
        cap = Capture(job["id"], a, False, job["capture"])
        limit = 8192
        start = before()
        for i, op in enumerate(ops):
            a.apply(i, op)
            if i + 1 == limit:
                a.commit()
                cap.size(i + 1)
                limit += 8192
        if a.q != a.p:
            a.commit()
            cap.size(total)
        end = after()
        os.close(wr)
        o.wait([pid])
        join = now() - end[0]
        seal = cap.finish(n, start[0], end[0])
        bg = load(folder / "f.json")
        assert [p["p"] for p in a.pts] == cuts and len(bg["events"]) == n
        assert path.stat().st_size == parts[n - 1]["bytes"]
        for p, y, t in zip(a.pts, bg["events"], parts[:n], strict=True):
            assert p["payload"] == t["v2"] and y["sent"] == (t["bytes"] if media else 0)
            assert y["due"] == p["notice"][2] and y["start"][0] >= y["due"]
        v = base.validate(a, ops, None, cuts, "A2")
        assert v == base.validate(Fore(path, b, True), ops, None, cuts, "A2")
    put(
        root / (job["id"] + ".json"),
        dict(
            **job,
            start=start,
            end=end,
            points=a.pts,
            follow=bg,
            join_ns=join,
            host=h,
            at_start=host,
            after=loadinfo(),
            source=source,
            checks=v,
            sealed=seal,
        ),
    )
    print(time.strftime("%T"), job["id"], "OK", flush=True)


def run(name):
    order = load(name + ".json")
    root = Path(name)
    root.mkdir()
    b = o.bundle()
    assert len(os.listdir("/proc/self/task")) == 1
    seen = {}
    for j in order:
        limits(name)
        base.checkenv()
        o.wait([o.fork(one, root, b, j)])
        r = load(root / (j["id"] + ".json"))
        ident = (r["source"], r["checks"], r["follow"]["buffer"])
        assert seen.setdefault(len(j["delay"]), ident) == ident
    print(name, "COMPLETE", flush=True)


def limits(name):
    f = W / "start.time"
    if not f.exists():
        f.write_text(str(now()))
    assert now() - int(f.read_text()) < 9500 * 10**9


if __name__ == "__main__":
    run(sys.argv[1])
