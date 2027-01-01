import json, sqlite3, signal, tempfile, sys, subprocess, os, hashlib
from pathlib import Path
from fixture import (
    Engine,
    WORK,
    REPORT,
    MINI,
    bundle,
    check,
    step,
    loss,
    END,
    mixed,
    HOLD,
    Op,
)
from adapter import Session, Refused, Limits
from outer import Outer, extract, Timed, encode
from verify import (
    normalized,
    digest,
    oracle_state,
    refuses,
    receipt,
    same,
    CURRENT,
    RAW,
)

PIN = Limits(256, 2048, 26)


def crash(path, arm, point):
    def kill(*args):
        if args[-1] == point:
            print("kill", arm, point, a.q, a.engine._auto_seq_counter, flush=True)
            os.kill(os.getpid(), signal.SIGKILL)

    b = bundle()
    a = (
        Outer(path, b, hook=kill)
        if arm == "A2"
        else Timed(path, b, create=True, limits=PIN, hook=kill)
    )
    a.apply(0, MINI[0])
    if arm == "A2":
        a.commit()
    else:
        a.apply(1, MINI[1])
    raise AssertionError("missed fault")


def checkeq(e, a, db=None):
    h, s = oracle_state(e)
    u, v = oracle_state(a) if db is None else (db.counts(), db._state())
    check(
        list(h.items()) == list(u.items()) and sum(h.values()) == v["op_counts"][HOLD],
        "counts",
    )
    same(v, s, "live state")


def recover(path, arm, b):
    return (
        Outer(path, b, True)
        if arm == "A2"
        else Timed(path, b, create=False, limits=PIN)
    )


def checkfault(path, arm, point, b):
    proc = subprocess.run(
        [sys.executable, "-B", __file__, str(path), arm, point],
        stdout=subprocess.PIPE,
        text=True,
    )
    check(
        proc.returncode == -signal.SIGKILL
        and proc.stdout.strip().endswith(point + " 1 1"),
        "fault trigger",
    )
    if arm == "A2" and not path.exists():
        a = Outer(path, b)
    else:
        a = recover(path, arm, b)
    p = int(point == "before_ack")
    check(a.p == p, "crash prefix")
    if p:
        check(a.confirm(0, MINI[:1]) == 1, "lost ack")
        refuses(lambda: a.confirm(0, [step("a", x=(1, 2, 3, 4, 5))]))
        refuses(lambda: a.apply(0, MINI[0]))
    else:
        refuses(lambda: a.confirm(0, MINI[:1]))
    e = Engine(b)
    for i, op in enumerate(MINI):
        out = op.invoke(e)
        if i >= p:
            same(a.apply(i, op), out, "output")
        checkeq(e, a.engine, a if arm == "B" else None)
    a.commit()
    if arm == "B":
        a.close()
    r = recover(path, arm, b)
    checkeq(e, r.engine, r if arm == "B" else None)
    check(r.p == 6 and r.ended and r.engine.op_counts[HOLD] == 2, "tail")
    if arm == "B":
        r.close()
    return dict(
        arm=arm,
        point=point,
        signal="SIGKILL",
        expect_p=p,
        actual_p=p,
        final=6,
        cat_count=1,
        wrong_replay_refused=bool(p),
    )


def compare(name, ops, lim, b, d):
    x = Engine(b)
    y = Engine(b)
    pa = d / (name + ".a")
    pb = d / (name + ".db")
    legacy = d / (name + ".v2")
    a = Outer(pa, b)
    r = Timed(pb, b, create=True, limits=lim)
    cuts = []

    def save():
        p = a.commit()
        y.save_checkpoint(legacy, include_fitted_models=False)
        expected = legacy.read_bytes()
        pos, total, logs, data, end = extract(pa, a.binding)
        check(data == expected and p == pos, "native bytes")
        check(x.op_counts[HOLD] == total == r.total and p == r.p, "p,total")
        cuts.append(p)
        for arm, path in [("A1", legacy), ("A2", pa), ("B", pb)]:
            if arm == "A1":
                n = None
                e = Engine.load_checkpoint(path, bundle=b)
            else:
                n = recover(path, arm, b)
                check(n.p == p, "position")
                e = n.engine
                for start, stop in zip([0] + cuts, cuts):
                    check(n.confirm(start, ops[start:stop]) == stop, "receipt")
                if p:
                    mod = list(ops[: cuts[0]])
                    mod[0] = step("a", ts=599.0)
                    refuses(lambda: n.confirm(0, mod))
            checkeq(x, e, n if arm == "B" else None)
            if p < len(ops):
                xx = Engine(b)
                xx.load_state_dict(x.get_state_dict())
                op = ops[p]
                out = op.invoke(e) if n is None else n.apply(p, op)
                same(out, op.invoke(xx), "tail")
            if arm == "B":
                n.close()

    for i, op in enumerate(ops):
        CURRENT.update(case=name, p=i + 1)
        if (
            r.used
            and op.kind == "step"
            and op.tag not in b.supported_contexts
            and op.tag not in r.delta
            and r.used + 12 + len(op.tag.encode()) > lim.octets
        ):
            # Separate check for B's own before_bytes using the crash case and live commit trace.
            r.commit()
            save()
        u = op.invoke(x)
        for out in [op.invoke(y), a.apply(i, op), r.apply(i, op)]:
            same(out, u, "output")
        checkeq(x, r.engine, r)
        checkeq(x, a.engine)
        if r.p == i + 1:
            save()
    if a.p != len(ops):
        r.commit()
        save()
    expected = x.operational_summary()
    for z in [a.engine.operational_summary(), y.operational_summary(), r.summary()]:
        same(z, expected, "summary")
    r.close()
    return dict(
        case=name,
        positions=cuts,
        ops=len(ops),
        holds=x.op_counts[HOLD],
        first_difference=None,
        native_v2_identical_at_every_cut=True,
    )


def main(smoke=False):
    b = bundle()
    out = dict(checks=[], faults=[], first_difference=None)
    try:
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            d = Path(tmp)
            for name, ops, lim in [
                ("mini", MINI, PIN),
                ("mixed", mixed(), Limits(32, 8, 200)),
                (
                    "unique",
                    [step("u%011d" % i) for i in range(33)],
                    Limits(16, 8, 2048),
                ),
            ][: 1 if smoke else None]:
                out["checks"].append(compare(name, ops, lim, b, d))
            for arm, points in [
                ("A2", ["before", "before_ack"]),
                ("B", ["state", "before_ack"]),
            ][: 0 if smoke else None]:
                for p in points:
                    CURRENT.update(case=arm + p, p=1)
                    out["faults"].append(checkfault(d / (arm + p), arm, p, b))
            got = []

            def hook(db, phase):
                if phase == "state":
                    got.append([db.q, db.engine._auto_seq_counter])

            a = Timed(d / "bound", b, create=True, limits=PIN, hook=hook)
            a.apply(0, MINI[0])
            a.apply(1, MINI[1])
            a.commit()
            a.close()
            check(got == [[1, 1], [2, 2]], "byte skew")
            out["a_cat"] = got
            # Untouched v2 only, and a corruption of an experimental copy.
            e = Engine(b)
            f = d / "repro"
            e.save_checkpoint(f, include_fitted_models=False)
            t = Engine.load_checkpoint(f, bundle=b)
            same(step("IDLE").invoke(e), step("IDLE").invoke(t), "output")
            import pickle

            raw = []
            for eng in [e, t]:
                a = eng.get_state_dict()["lifecycle_realtime_state"]["diag_ring"]
                raw.append(
                    [len(a), hashlib.sha256(a).hexdigest(), digest(pickle.loads(a))]
                )
            check(raw[0][-1] == raw[1][-1], "dtype")
            out["raw_vs_restored"] = raw
            env = pickle.loads(f.read_bytes())
            q = bytearray(env["payload_bytes"])
            q[100] ^= 1
            env["payload_bytes"] = bytes(q)
            f.write_bytes(pickle.dumps(env))
            refuses(lambda: Engine.load_checkpoint(f, bundle=b), "SHA256", ValueError)
            out["corrupt_v2"] = "rejected"
        out["pass"] = True
    except BaseException as exc:
        out["first_difference"] = {**CURRENT, "error": repr(exc)}
        raise
    finally:
        (REPORT / "pre.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    if sys.argv[1:] == ["smoke"]:
        main(True)
    elif len(sys.argv) > 1:
        crash(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
    else:
        main()
