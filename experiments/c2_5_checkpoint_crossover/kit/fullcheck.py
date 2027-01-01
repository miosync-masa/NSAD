"""Independent comparisons with a large history; no wall time enters estimates."""

from measure import mkops, plan, limits, bundle, Engine, WORK, REPORT, check, step, HOLD
from outer import Outer, Timed, extract, REC
from pre import same, checkeq, refuses, CURRENT
from pathlib import Path
import json, hashlib, tempfile


def run(b, d, record):
    c = record["settings"]
    ops = mkops(c)
    lim = limits(c)
    planned = [x[0] for x in plan(ops, lim, [])]
    expected = set(planned)
    oracle = Engine(b)
    public = Engine(b)
    durable = Outer(d / "A2", b)
    delta = Timed(d / "B", b, create=True, limits=lim)
    checked = 0
    prev = 0
    for p, op in enumerate(ops, 1):
        CURRENT.update(case=c["kind"], p=p)
        v = op.invoke(oracle)
        for u in (op.invoke(public), durable.apply(p - 1, op), delta.apply(p - 1, op)):
            same(u, v, "output")
        if p == len(ops):
            delta.commit("tail")
        if p not in expected:
            check(delta.p == prev, "early cut")
            continue
        durable.commit()
        public.save_checkpoint(d / "A1", include_fitted_models=False)
        pos, nh, logs, v2, _ = extract(d / "A2", durable.binding)
        check(
            v2 == (d / "A1").read_bytes()
            and pos == delta.p == p == durable.p
            and nh == delta.total == oracle.op_counts[HOLD],
            "prefix",
        )
        restored = Engine.load_checkpoint(d / "A1", bundle=b)
        a = Outer(d / "A2", b, True)
        db = Timed(d / "B", b, create=False, limits=lim)
        check(db.p == a.p == p, "read position")
        for obj in [a, db]:
            check(obj.confirm(prev, ops[prev:p]) == p, "receipt")
            if prev:
                check(obj.confirm(0, ops[: planned[0]]) == planned[0], "first receipt")
        for engine, view in [
            (public, None),
            (restored, None),
            (a.engine, None),
            (db.engine, db),
        ]:
            checkeq(oracle, engine, view)
        ctrl = Engine(b)
        ctrl.load_state_dict(oracle.get_state_dict())
        after = step("IDLE")
        nxt = after.invoke(ctrl)
        for val in [after.invoke(restored), a.apply(p, after), db.apply(p, after)]:
            same(val, nxt, "resume")
        db.close()
        record["cuts"].append(
            dict(
                p=p,
                keys=len(oracle.unseen_tag_counts),
                holds=nh,
                v2=hashlib.sha256(v2).hexdigest(),
                prefix_ok=True,
                next_supported_ok=True,
            )
        )
        prev = p
    if c["kind"] == "tag":
        import pickle
        from fixture import END
        from outer import encode

        def sizes(e):
            return {
                "state_pickle_B": len(pickle.dumps(e.get_state_dict(), protocol=5)),
                "v2_B": len(encode(e)),
            }

        record["size_bridge"] = {"p100000": sizes(oracle)}
        END.invoke(oracle)
        record["size_bridge"]["p100001_with_flush"] = sizes(oracle)
    delta.close()
    check(planned == [x["p"] for x in record["cuts"]], "all cuts")
    record["positions"] = planned
    record["ops"] = len(ops)
    record["pass"] = True


if __name__ == "__main__":
    a = {"cases": [], "first_difference": None, "pass": False}
    out = REPORT / "fullcheck.json"
    assert not out.exists()
    try:
        b = bundle()
        for kind, n, k, bop in [
            ("tag", 100000, 100000, 4096),
            ("mix", 4096, 1024, 2048),
        ]:
            r = dict(
                settings=dict(kind=kind, n=n, k=k, bop=bop, cap="bounded"), cuts=[]
            )
            a["cases"].append(r)
            with tempfile.TemporaryDirectory(dir=WORK) as tmp:
                run(b, Path(tmp), r)
            print("check", kind, len(r["cuts"]), flush=True)
        a["pass"] = True
    except Exception as ex:
        a["first_difference"] = {**CURRENT, "error": repr(ex)}
        raise
    finally:
        out.write_text(json.dumps(a, indent=1))
