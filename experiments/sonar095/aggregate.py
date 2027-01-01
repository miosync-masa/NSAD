"""Deterministic public endpoint/report tables. No product imports."""

import sys
import functools
import numpy as np
import metrics as m
from common import *
from design import jobs, budget
from predict import old, predict, MODELS

m.schedule = functools.lru_cache(None)(schedule)


def trials(study):
    n = 3 if study == "pilot" else budget()[study]["selected"]
    order = jobs(study, n)
    assert order == load(study + ".json")
    assert len(list(Path(study).glob("*.json"))) == len(order)
    seen = {}
    prev = 0
    for job in order:
        r = load(Path(study) / (job["id"] + ".json"))
        assert all(r[k] == v for k, v in job.items())
        assert (
            prev
            < r["host"]["pre"]["mono"]
            < r["at_start"]["mono"]
            <= r["start"][0]
            < r["end"][0]
            < r["after"]["mono"]
        )
        prev = r["after"]["mono"]
        key = r["label"] if study == "E" else study
        ident = (r["source"], r["checks"])
        assert seen.setdefault(key, ident) == ident
        if study == "E":
            assert r["main"] == "overlay" and r["follow"] is None
            assert [p["p"] for p in r["points"]] == [1 + j * 1024 for j in range(1, 65)]
        else:
            assert r["main"] == ("overlay" if r["label"] in ("P0", "P1") else "tmpfs")
            mode = {"P3": "overlay", "P4": "tmpfs"}.get(r["label"])
            assert r["follow"]["mode"] == mode
            s = m.schedule()[: (123 if study == "AD" else 8)]
            assert len(s) == len(r["points"]) == len(r["follow"]["events"])
            for a, p, b in zip(s, r["points"], r["follow"]["events"]):
                assert p["j"] == a["j"] == b["j"] and a["p"] == p["p"]
                assert p["payload"] == a["v2"]
                assert b["request"] == (a["bytes"] if mode else 0)
        yield r


def calibration(out):
    short = []
    for r in trials("pilot"):
        total = (r["end"][0] - r["start"][0]) * 1e-9
        stop = sum(z["end"][0] - z["start"][0] for z in r["points"]) * 1e-9
        short.append(
            dict(
                id=r["id"],
                block=r["block"],
                label=r["label"],
                timer=r["measure"],
                total_s=total,
                inside_s=stop,
                outside_s=total - stop,
            )
        )
    save(out / "pilot.csv", short)
    diff = []
    for b in range(1, 5):
        a = {t["timer"]: t for t in short if t["label"] == "timer" and t["block"] == b}
        diff.append(
            dict(
                block=b,
                **{
                    k: a[True][k] - a[False][k]
                    for k in ["total_s", "inside_s", "outside_s"]
                },
            )
        )
    save(out / "overhead.csv", diff)
    return {k: ci([d[k] for d in diff]) for k in ["total_s", "inside_s", "outside_s"]}


def collect(name, out):
    rr = []
    pp = []
    bg = []
    hr = []
    data = []
    for r in trials(name):
        d, parts, events = m.extract(r)
        a = r["at_start"]
        d.update(utc_ns=r["utc"], main=r["main"], source=r["source"], **r["checks"])
        d.update(
            max_pending=max((e["pending_at_trigger"] for e in events), default=None),
            max_delay=max((e["delay"] for e in events), default=None),
            negative_inside_R=sum(e["phase"] == "inside" and e["R"] < 0 for e in parts),
            negative_outside_R=sum(
                e["phase"] != "inside" and e["R"] < 0 for e in parts
            ),
        )
        if name == "AD":
            d["buffer"] = r["follow"]["sha"]
            d["main_B"] = sum(v["payload"] + 105 + 80 * v["j"] for v in r["points"])
            assert d["main_B"] == 1086400579
            assert (
                d["source"]
                == "37ebe024ef42dbb8497c3aae8a8194d43a7bec4d9d0179284e7dc6a935cd46ea"
            )
            assert all(e["actual"] == e["planned"] for e in events)
            assert (
                abs(
                    sum(
                        e["inside"] + e["outside"] + e["after"] - e["W"] for e in events
                    )
                )
                < 1e-7
            )
            bg.extend(events)
        else:
            r0 = dict(path=r["label"], arm=r["arm"], rep=r["block"], id=r["id"])
            for k in m.METRICS:
                r0[k] = np.array([p[k] * 1000 for p in parts if p["phase"] == "inside"])
                assert len(r0[k]) == 64
            data.append(r0)
        for k, v in [
            ("before_wait", r["host"]["pre"]),
            ("ready", r["host"]["post"]),
            ("start", a),
            ("after", r["after"]),
        ]:
            hr.append(
                dict(
                    id=r["id"],
                    stage=k,
                    wait=r["host"]["wait"],
                    mono=v["mono"],
                    load1=v["load"][0],
                    load5=v["load"][1],
                    load15=v["load"][2],
                    free_overlay_B=v["free_B"][0],
                    free_shm_B=v["free_B"][1],
                    cg_room_B=v["room_B"],
                    **v["kib"],
                )
            )
        for p in parts:
            p["state_B"] = (
                r["points"][p["j"] - 1]["payload"] if p["phase"] == "inside" else None
            )
        rr.append(d)
        pp.extend(parts)
    save(out / (name + "_runs.csv"), rr)
    save(out / (name + "_phases.csv"), pp)
    save(out / (name + "_host.csv"), hr)
    if bg:
        assert len({d["buffer"] for d in rr}) == 1
        save(out / "background.csv", bg)
    return rr, pp, data


def ad(out):
    runs, points, _ = collect("AD", out)
    b, stats, g, thirds, clean = m.blocks(runs, points)
    for arr, title in [
        (b, "blocks"),
        (stats, "contrasts"),
        (g, "G"),
        (thirds, "thirds"),
        (clean, "gaps"),
    ]:
        save(out / (title + ".csv"), arr)
    by = []
    for block in sorted(set(r["block"] for r in runs)):
        for group in ("complete", "pending"):
            v = [
                q
                for q in clean
                if q["block"] == block
                and (q["P3_pending"] == 0 and q["P4_pending"] == 0)
                == (group == "complete")
            ]
            by.append(
                dict(
                    block=block,
                    group=group,
                    n=len(v),
                    actual_overlap_n=sum(
                        max(q["P3_busy"], q["P4_busy"]) > 0 for q in v
                    ),
                    **{
                        k: sum(q[k] for q in v) if v else None
                        for k in ["P3-P4", "O-T", "P3-T", "P4-T", "P3_busy", "P4_busy"]
                    },
                )
            )
    save(out / "gap_groups.csv", by)
    main = {r["contrast"]: r for r in stats if r["metric"] == "outside_W"}
    support = all(main[k]["direction"] == "positive" for k in ["P3-P4", "P3-T", "O-T"])
    both = main["P3-P4"]["within_margin"] and all(
        main[k]["direction"] == "positive" for k in ["P3-T", "P4-T"]
    )
    return dict(
        outside_W=main,
        return_supported=support,
        common_load_candidate=both,
        runs=len(runs),
        commits=len(runs) * 123,
        main_B=sum(r["main_B"] for r in runs),
        helper_B=sum(r["helper_actual"] for r in runs),
        max_abs_clock_error_s=max(t["max_abs_error"] for t in runs),
        negative_R=sum(t["R"] < 0 for t in points),
        pending_at_end=sum(t["uncompleted"] for t in runs),
    )


def accuracy(out):
    rr, points, test = collect("E", out)
    params = {}
    aold = old()
    process = [dict(r, C=r["process"], R=r["W"] - r["process"]) for r in test]
    ref = [r for r in test if r["path"] not in FIT]
    groups = []
    reps = []
    for source, train, runs, models in [
        ("08", aold, test, MODELS),
        ("process", aold, process, MODELS),
        ("refit", test, ref, MODELS + ["WUS"]),
    ]:
        a, v, p = predict(train, runs, models, source)
        if source == "08":
            assert a == load("prior/frozen.json")
        params[source] = a
        save(out / ("errors_" + source + ".csv"), v)
        save(out / ("predictions_" + source + ".csv"), p)
        for arm in ARMS:
            vals = [x for x in v if x["arm"] == arm]
            known = SEEN if source == "refit" else FIT + SEEN
            for k, paths in [("novel", NEW), ("known", known)] + [
                (k, [k]) for k in known + NEW
            ]:
                sub = [s for s in vals if s["path"] in paths]
                each = []
                for rep in sorted(set(s["rep"] for s in sub)):
                    g = [x for x in sub if x["rep"] == rep]
                    assert len(g) == len(paths)
                    y = {m: mean(d[m] for d in g) for m in models}
                    d = mean(x["gain"] for x in g)
                    each.append(d)
                    reps.append(
                        dict(
                            source=source,
                            arm=arm,
                            group=k,
                            rep=rep,
                            gain=d,
                            W=y["W"],
                            WC=y["WC"],
                            WUS=y.get("WUS"),
                            relative=d / y["W"],
                            wins=sum(x["gain"] > 0 for x in g),
                        )
                    )
                vals0 = {
                    h: mean(x[h] for x in sub) if h in models else None
                    for h in MODELS + ["WUS"]
                }
                t = m.outcome(ci(each), 0.05)
                groups.append(
                    dict(
                        source=source,
                        arm=arm,
                        group=k,
                        **vals0,
                        **t,
                        relative=t["mean"] / vals0["W"],
                        runs=len(sub),
                        run_wins=sum(q["gain"] > 0 for q in sub),
                        max_equiv_error=max(q["max_equiv_error"] for q in sub),
                    )
                )
    save(out / "MAE.csv", groups)
    save(out / "MAE_rep.csv", reps)
    put(out / "coefficients.json", params)
    return dict(
        primary=next(
            x
            for x in groups
            if (x["source"], x["arm"], x["group"]) == ("08", "B", "novel")
        ),
        max_equiv_error_ms=max(x["max_equiv_error"] for x in groups),
        runs=len(test),
        max_abs_clock_error_s=max(r["max_abs_error"] for r in rr),
    )


def main(out):
    assert __debug__
    assert load("sizing.json") == budget()
    assert rows("segments.csv") == [
        {k: str(v) for k, v in z.items()} for z in schedule()
    ]
    out.mkdir()
    decision = dict(
        parent=BASE,
        old_prediction=PRED,
        scope="exploratory",
        plan="152f7521310844e1b0a2744db2a4abaae24d62c0",
        old_fit_sha=sha("prior/frozen.json"),
        sizing=budget(),
        overhead=calibration(out),
        AD=ad(out),
        E=accuracy(out),
        S10="unopened",
        product_change=False,
    )
    put(out / "decision.json", decision)
    print(decision["AD"]["outside_W"]["P3-P4"], decision["E"]["primary"])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
