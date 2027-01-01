"""Synthetic benchmark. Write service stamps to a separate scoring area."""

import ctypes, gc, hashlib, mmap, os, struct, sys, tempfile, time
from pathlib import Path
import run95 as b
from run95 import o, now
from bench96 import limits
from plan97 import *
from recorder import Capture
from stream import Online, wc

W = Path(os.environ["W"])
packet = struct.Struct(">BH")
FRAME = struct.Struct(">BQ")


def bind():
    shared = mmap.mmap(-1, 8)
    return ctypes.c_uint64.from_buffer(shared)


def pressure(rd, wr, a, s, marker, dest):
    # A single competing process on CPU1. Nonblocking signals, 5 ms duty cycle.
    import select

    os.close(wr)
    os.close(a)
    os.sched_setaffinity(0, {1})
    os.write(s, b"+")
    os.close(s)
    seq = []
    cycles = []
    data = b"Q" * 65536
    while True:
        msg = os.read(rd, packet.size)
        if not msg:
            break
        j, duty = packet.unpack(msg)
        assert j == len(seq) + 1
        recv = now()
        first = last = None
        count = 0
        while duty and not select.select([rd], [], [], 0)[0]:
            pos = marker.value
            t = now()
            if first == None:
                first = [t, pos >> 16, pos % 65536]
            while True:
                hashlib.sha256(data).digest()
                count += 1
                if now() - t >= 5000 * duty:
                    break
            last = now()
            cycles.append([j, t, last])
            select.select([rd], [], [], max(0, (t + 5000000 - now()) / 1e9))
        seq.append(
            dict(j=j, received=recv, duty=duty, first=first, last=last, chunks=count)
        )
    put(dest, dict(events=seq, cycles=cycles))


def perform(root, truth, bundle, job, models):
    env = b.rest()
    print(time.strftime("%T"), job["id"], "start", flush=True)
    os.sched_setaffinity(0, {1})
    a2 = job["arm"] == "A2"
    mark = bind()
    rd, wr = os.pipe()
    ack, s = os.pipe()
    with tempfile.TemporaryDirectory(dir=b.place["overlay"]) as name:
        dest = Path(name)
        pid = o.fork(pressure, rd, wr, ack, s, mark, dest / "loads.json")
        os.close(rd)
        os.close(s)
        assert os.read(ack, 1) == b"+"
        os.close(ack)
        os.set_blocking(wr, False)
        msg_rd, msg_wr = os.pipe()
        os.set_blocking(msg_wr, False)
        b.warm(bundle)
        pre, ops, target, source, total, changes = o.sources(spec(job["path"]))

        def opened(loadback):
            if a2:
                return b.Full(dest / "head", bundle, loadback)
            return b.Diff(
                dest / "head",
                bundle,
                create=not loadback,
                limits=o.Limits(1024, 2048, 262144),
            )

        a = opened(False)
        a.apply(0, pre[0])
        a.commit()
        if not a2:
            assert a.db.execute("pragma synchronous").fetchone()[0] == 2
            assert a.db.execute("pragma journal_mode").fetchone()[0] == "wal"
        a.measure = True
        a.points = []
        a.fd = None
        gc.collect()
        host = b.loadinfo()
        c = Capture(job["id"], a, not a2, job.get("instrument", True))
        if not a2 and c.live:
            # Sample live delta capacity before the commit clears it.
            a.hook = lambda session, stage: (
                c.size(session.q) if stage == "before" else None
            )
        policy = Online(models[job["arm"]])
        service = []
        alarms = []
        launch = b.before()
        for j in range(1, 65):
            ix = 1024 * (j - 1)
            duty = job["duty"][j - 1]
            release = now()
            if job["label"] != "idle":
                assert os.write(wr, packet.pack(j, duty)) == packet.size
            sent = now()
            for t in range(ix, ix + 1024):
                a.apply(t + 1, ops[t])
                mark.value = ((t + 1) << 16) | (j - 1)
            if a2:
                a.commit()
            end = now()
            mark.value = ((ix + 1024) << 16) | j
            service.append([release, sent, end])
            if j < 64:
                # Availability is after emission of the causal decision to an external FD.
                enter = now()
                v = policy.step(*wc(a.points[-1]))
                decision = now()
                assert os.write(msg_wr, FRAME.pack(j, v["mask"])) == FRAME.size
                available = now()
                alarms.append(
                    dict(
                        j=j,
                        p=j * 1024,
                        enter=enter,
                        decision=decision,
                        available=available,
                        **v,
                    )
                )
            c.size(a.q)
        finish = b.after()
        os.close(msg_wr)
        os.close(wr)
        assert os.read(msg_rd, 4096) == b"".join(
            FRAME.pack(t["j"], t["mask"]) for t in alarms
        )
        os.close(msg_rd)
        o.wait([pid])
        if not a2:
            a.hook = None
        sealed = c.finish(64, launch[0], finish[0])
        loads = load(dest / "loads.json")
        assert len(loads["events"]) == (0 if job["label"] == "idle" else 64)
        pts = a.points
        cuts = [1 + 1024 * j for j in range(65)]
        assert [t["p"] for t in pts] == cuts[1:]
        chk = b.validate(a, pre + ops, target, cuts, job["arm"])
        assert chk == b.validate(opened(True), pre + ops, target, cuts, job["arm"])
    put(
        root / (job["id"] + ".json"),
        dict(
            id=job["id"],
            host=env,
            at_start=host,
            end=b.loadinfo(),
            source=source,
            checks=chk,
            sealed=sealed,
            points=pts,
            alarms=alarms,
            loop=[launch, finish],
        ),
    )
    put(truth / (job["id"] + ".json"), dict(id=job["id"], service=service, loads=loads))
    print(time.strftime("%T"), job["id"], "OK", flush=True)


def do(stage):
    from learn import initial

    models = load("model.json") if stage in ["test97", "choose97"] else initial()
    root = Path(stage)
    truth = W / ("labels-" + stage)
    root.mkdir()
    truth.mkdir()
    assert load(stage + ".json") == schedule97(stage)
    bundle = o.bundle()
    assert len(os.listdir("/proc/self/task")) == 1
    seen = {}
    for job in schedule97(stage):
        limits(stage)
        b.checkenv()
        o.wait([o.fork(perform, root, truth, bundle, job, models)])
        r = load(root / (job["id"] + ".json"))
        ident = (r["source"], r["checks"])
        assert seen.setdefault(job["path"], ident) == ident
    print(stage, "COMPLETE", flush=True)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        do(arg)
