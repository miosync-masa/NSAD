"""C2.5 local experiment, all input objects built before the trial clock."""

import os, sys, resource, json, hashlib, math, gc, tempfile, platform, struct, statistics, shutil, traceback, time
from pathlib import Path
from time import perf_counter_ns as ns
from fixture import Engine, WORK, REPORT, bundle, step, loss, HOLD, Op, synthetic, check
from adapter import Limits
from outer import Timed, Outer, HEADER, REC
from bench import current, peak


def rss():
    if sys.platform == "linux":
        return current()
    if sys.platform == "darwin":
        import subprocess

        try:
            return (
                int(
                    subprocess.check_output(
                        ["ps", "-o", "rss=", "-p", str(os.getpid())]
                    )
                )
                * 1024
            )
        except Exception:
            return None
    return None


def io():
    try:
        return {
            k: int(v)
            for k, v in (
                s.split(":") for s in Path("/proc/self/io").read_text().splitlines()
            )
        }
    except OSError:
        return {}


def length(path):
    try:
        return path.stat().st_size
    except FileNotFoundError:
        return 0


def signature(seq):
    h = hashlib.sha256()
    for v in seq:
        h.update(struct.pack(">Q", v))
    return h.hexdigest()


def limits(c):
    n = int(c["n"])
    f = c["cap"]
    return Limits(
        int(c["bop"]),
        2048 if f == "bounded" else n + 1,
        262144 if f == "bounded" else max(262144, 24 * (n + 1)),
    )


def mkops(c):
    n, k, case = c["n"], c["k"], c["kind"]
    if case != "mix":
        return [step("u%011d" % (j % k)) for j in range(n)]
    a = synthetic.build_stream([("IDLE", n // 2), ("BATCH", n - n // 2)], seed=87)
    ops = []
    for j, (tag, x) in enumerate(zip(a.tags, a.X)):
        if j and j % 1024 == 0:
            ops.append(loss(10.0 * j - 1.0))
        ops.append(
            step(("u%011d" % j) if j % 4 == 0 else "thin" if j % 4 == 1 else tag, x=x)
        )
    return ops


def plan(ops, lim, initial):
    seen = set(initial)
    delta = set()
    sizes = 0
    last = 0
    cuts = []

    def add(i, why):
        nonlocal last, sizes
        if last < i:
            cuts.append((i, len(seen), len(delta), sizes, why))
            last = i
            sizes = 0
            delta.clear()

    for j, op in enumerate(ops, 1):
        tag = op.tag
        if op.kind == "step" and tag not in ("IDLE", "ONLINE", "BATCH"):
            if tag not in delta:
                n = 12 + len(tag.encode())
                if n + sizes > lim.octets:
                    add(j - 1, "before_bytes")
                sizes += n
                delta.add(tag)
                seen.add(tag)
        if sizes == lim.octets:
            add(j, "bytes")
        elif len(delta) == lim.keys:
            add(j, "keys")
        elif j - last == lim.operations:
            add(j, "operations")
    add(len(ops), "tail")
    return cuts


def pct(x, p):
    return sorted(x)[math.ceil(len(x) * p) - 1] if x else None


def warm(b):
    e = Engine(b)
    for op in [step("IDLE"), step("u00000000000")]:
        op.invoke(e)
    e.get_state_dict()
    del e
    gc.collect()


def trial(c, mode, trialid, order, d, b):
    warm(b)
    lim = limits(c)
    history = c.get("pre", 0)
    ops = mkops(c)
    seedops = [step("u%011d" % j) for j in range(history)]
    cuts = plan(ops, lim, [op.tag for op in seedops])
    expected = [history + v[0] for v in cuts]
    check(len(ops) and expected[-1] == len(ops) + history, "bad schedule")
    inp = hashlib.sha256()
    from fixture import frame_bytes

    for seq in [seedops, ops]:
        for op in seq:
            inp.update(frame_bytes(op.wire()))
    detail = {} if c.get("detail") else None
    dest = d / "current"
    checkpoint = d / "active"
    checkpoint.mkdir()
    gc.collect()
    boot = ns()
    if mode == "A2":
        a = Outer(dest, b)
        e = a.engine
    elif mode == "B":
        a = Timed(dest, b, limits=lim, create=True)
        e = a.engine
    else:
        e = Engine(b)
    init = ns() - boot
    pre_cuts = set()
    if history:
        pre_cuts = {p[0] for p in plan(seedops, lim, [])}
        for i, op in enumerate(seedops):
            if mode in ("A1", "A0"):
                op.invoke(e)
            else:
                a.apply(i, op)
            if i + 1 in pre_cuts:
                if mode in ("A2", "B"):
                    a.commit()
                elif mode == "A1":
                    e.save_checkpoint(dest, include_fitted_models=False)
        if mode == "B":
            assert {r[0] for r in a.db.execute("SELECT stop FROM receipt")} == pre_cuts
        if mode == "A2":
            assert {r[1] for r in REC.iter_unpack(a.logs)} == pre_cuts
    points = []
    if mode == "B":
        a.record = True
        a.timed_p = history
        points = a.points
    if mode in ("B", "A2"):
        a.detail = detail
    if detail is not None:
        orig = Op.invoke

        def timed(op, engine):
            t = ns()
            out = orig(op, engine)
            detail["invoke"] = detail.get("invoke", 0) + ns() - t
            return out

        Op.invoke = timed
    gc.collect()
    if detail is not None:
        # Extra callbacks only in diagnostic runs. Never in paired decisions.
        def sample(k):
            x = rss()
            if x is not None:
                detail[k] = max(x, detail.get(k, 0))

        if mode == "A2":
            a.hook = lambda stage: (
                sample("commit_resident_B") if stage == "before" else None
            )
        if mode == "B":

            def b_hook(db, stage):
                if stage == "before":
                    sample("normal_resident_B")
                if stage == "counts":
                    sample("commit_resident_B")

            a.hook = b_hook
        if mode == "A2":
            saved = a.commit

            def profsave():
                sample("normal_resident_B")
                return saved()

            a.commit = profsave
    prior = rss()
    init_io = io()
    origin = time.time_ns()
    t0 = ns()
    if mode == "A0":
        for op in ops:
            op.invoke(e)
        stop = ns()
    elif mode == "B":
        for j, op in enumerate(ops, history):
            a.apply(j, op)
        if a.q > a.p:
            a.commit("tail")
        stop = points[-1][1]
    else:
        nxt = iter(expected)
        target = next(nxt)
        if mode == "A1":
            for j, op in enumerate(ops, history + 1):
                op.invoke(e)
                if j == target:
                    t = ns()
                    e.save_checkpoint(dest, include_fitted_models=False)
                    end = ns()
                    points.append((j, end, end - t, length(dest), 0, "public"))
                    target = next(nxt, None)
        else:
            for j, op in enumerate(ops, history + 1):
                a.apply(j - 1, op)
                if j == target:
                    t = ns()
                    p = a.commit()
                    end = ns()
                    points.append((p, end, end - t, a.v2size, a.overhead, "pack"))
                    target = next(nxt, None)
        stop = points[-1][1]
    end_io = io()
    endrss, high = rss(), peak()
    if detail is not None:
        Op.invoke = orig
    positions = [u[0] for u in points]
    first = next(
        ((i, x, y) for i, (x, y) in enumerate(zip(expected, positions)) if x != y), None
    )
    if mode != "A0":
        check(
            expected == positions, f"position {first} {len(expected)} {len(positions)}"
        )
    ack = stop - t0
    logical = 0
    series = []
    prev = t0
    for j, (p, end, hold, size, extra, why) in enumerate(points):
        _, k, keys, used, scheduled = cuts[j]
        if mode == "B":
            check(why == scheduled, "limit")
        overhead = 0
        if mode == "B":
            logical += size + used + REC.size + 32 + 16
        elif mode == "A2":
            overhead = HEADER.size + REC.size * (j + 1 + len(pre_cuts)) + 32
            logical += size + overhead
        else:
            logical += size
        series.append(
            dict(
                p=p,
                K=k,
                changed_keys=keys,
                delta_B=used,
                elapsed_ns=end - t0,
                interval_ns=end - prev,
                pause_ns=hold,
                payload_B=size,
                container_B=overhead,
                pack_overhead_ns=extra,
                cause=why,
                schedule=scheduled,
            )
        )
        prev = end
    wal = length(Path(str(dest) + "-wal"))
    db = length(dest)
    ckpt = None
    walinfo = None
    close0 = ns()
    if mode == "B":
        walinfo = a.db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        ckpt = ns() - close0
        check(walinfo == (0, 0, 0), "wal")
        a.close()
    closed = ns() - close0
    on_disk = length(dest)
    close_io = io()
    if mode == "A2":
        check(
            on_disk == series[-1]["payload_B"] + series[-1]["container_B"], "outer size"
        )
    total = e.op_counts[HOLD]
    if detail is not None and mode == "A2":
        del a.commit, saved
    if mode in ("A2", "B"):
        del a
    if mode != "A0":
        del e
    gc.collect()
    reopen = first_ns = None
    if mode != "A0":
        s = ns()
        if mode == "A1":
            e = Engine.load_checkpoint(dest, bundle=b)
        elif mode == "A2":
            a = Outer(dest, b, True)
            e = a.engine
        elif mode == "B":
            a = Timed(dest, b, create=False, limits=lim)
            e = a.engine
        reopen = ns() - s
        check(
            e.op_counts[HOLD] == total and (mode == "A1" or a.p == expected[-1]),
            "restored",
        )
    if detail is not None:
        # Detach instrumentation from first observation and from the separate summary.
        Op.invoke = orig
        if mode != "A0":
            nxt = step("IDLE")
            now = ns()
            if mode == "A1":
                nxt.invoke(e)
            else:
                a.apply(expected[-1], nxt)
            detail["direct_first_ns"] = ns() - now
            if mode == "B":
                a.close()
                a = Timed(dest, b, create=False, limits=lim)
                e = a.engine
            elif mode == "A2":
                a = Outer(dest, b, True)
                e = a.engine
            else:
                e = Engine.load_checkpoint(dest, bundle=b)
    rss_reopen = rss()
    s = ns()
    summary = a.summary() if mode == "B" else e.operational_summary()
    summary_time = ns() - s
    full_rss = rss()
    full_peak = peak()
    counts = summary["unseen_tag_counts"]
    check(sum(counts.values()) == total and len(counts) == cuts[-1][1], "counts")
    del summary, counts
    if mode != "A0":
        nxt = step("IDLE")
        s = ns()
        out = nxt.invoke(e) if mode == "A1" else a.apply(expected[-1], nxt)
        first_ns = ns() - s
        if mode == "B":
            a.close()
    holds = [u[2] for u in points]

    def bytes_(v):
        return (v["write_bytes"] - init_io["write_bytes"]) if v else None

    return dict(
        **c,
        trial=trialid,
        arm=mode,
        order=order,
        clock_ns=origin,
        init_ns=init,
        ack_ns=ack,
        elapsed_close_ns=ack + closed,
        ops=len(ops),
        frames_s=c["n"] * 1e9 / ack,
        holds=total,
        final_K=cuts[-1][1],
        commits=len(points),
        cuts_sha=signature(expected),
        actual_sha=signature(positions) if positions else None,
        input_sha=inp.hexdigest(),
        first_difference=first,
        pause_ns=sum(holds),
        p50_ns=pct(holds, 0.5),
        p95_ns=pct(holds, 0.95),
        max_ns=max(holds, default=None),
        close_ns=closed,
        wal_reclaim_ns=ckpt,
        rss_initial=prior,
        rss_current=endrss,
        rss_peak=high,
        rss_reopen=rss_reopen,
        rss_summary=full_rss,
        peak_summary=full_peak,
        payload_B=points[-1][3] if points else None,
        file_B=db,
        wal_B=wal,
        receipt_B=(len(points) + len(pre_cuts)) * REC.size
        if mode in ("A2", "B")
        else 0,
        needed_before_close_B=db + wal,
        needed_closed_B=on_disk,
        logical_bytes=logical,
        os_write_B=bytes_(end_io),
        os_write_close_B=bytes_(close_io),
        restart_ns=reopen,
        first_ns=first_ns,
        summary_ns=summary_time,
        detail_ns=detail,
        series=series,
    )
