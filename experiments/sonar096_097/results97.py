"""Score locked, emitted alerts against disjoint service records."""

import random, sys, hashlib, math
import numpy as np
from scoring import *
from learn import fit
from metrics import clock


def quant(ys):
    return dict(
        zip(
            ("min", "q25", "median", "q75", "max"),
            [float(v) for v in np.quantile(ys, [0, 0.25, 0.5, 0.75, 1])]
            if ys
            else [None] * 5,
        )
    )


def ratio(n, d):
    return n / d if d else None


def compare(arm, base, details, blocks, ok):
    # paired cluster bootstrap over the complete matched input block
    left, right = [
        {
            r["event"]: r
            for r in details
            if r["arm"] == arm and r["kind"] == "active" and r["method"] == k
        }
        for k in ("div", base)
    ]
    assert set(left) == set(right)
    paired = []
    timely = lambda q: int(q["status"] == "timely")
    for key, x in left.items():
        y = right[key]
        both = timely(x) * timely(y)
        paired.append(
            dict(
                arm=arm,
                block=x["block"],
                event=key,
                control=base,
                div=timely(x),
                baseline=timely(y),
                lead_difference_s=x["L2_s"] - y["L2_s"] if both else None,
                lead_ops=x["ops"] - y["ops"] if both else None,
                lead_commits=x["commits"] - y["commits"] if both else None,
            )
        )
    clusters = []
    for b in blocks:
        z = [p for p in paired if p["block"] == b]
        tx = sum(v["div"] for v in z)
        ty = sum(v["baseline"] for v in z)
        clusters.append(
            dict(
                arm=arm,
                block=b,
                n=len(z),
                div=tx,
                baseline=ty,
                diff=ratio(tx - ty, len(z)),
            )
        )
    both = [x for x in paired if x["div"] and x["baseline"]]
    rng = random.Random(769759)
    samples = []
    leads = []
    ops = []
    for _ in range(10000):
        perm = rng.choices(blocks, k=len(blocks))
        v = [p for b in perm for p in paired if p["block"] == b]
        if v:
            samples.append(mean(p["div"] - p["baseline"] for p in v))
        u = [p for p in v if p["lead_difference_s"] != None]
        if u:
            leads.append(median(x["lead_difference_s"] for x in u))
            ops.append(median(x["lead_ops"] for x in u))

    def interval(t):
        return [float(z) for z in np.quantile(t, [0.025, 0.975])] if t else [None, None]

    lo, hi = interval(samples)
    d = mean(p["div"] - p["baseline"] for p in paired) if paired else None
    decision = (
        "no_events"
        if d == None
        else "budget_failed"
        if not ok
        else "insufficient_blocks"
        if sum(c["n"] > 0 for c in clusters) < 5
        else "positive"
        if lo > 0 and d >= 0.10
        else "opposite"
        if hi < 0 and d <= -0.10
        else "unresolved"
    )
    return (
        dict(
            arm=arm,
            baseline=base,
            n=len(paired),
            both=len(both),
            div_only=sum(p["div"] > p["baseline"] for p in paired),
            baseline_only=sum(p["div"] < p["baseline"] for p in paired),
            neither=sum(p["div"] == p["baseline"] == 0 for p in paired),
            diff=d,
            low=lo,
            high=hi,
            draws=len(samples),
            budget_both=ok,
            decision=decision,
            joint_median_s=quant([x["lead_difference_s"] for x in both])["median"],
            joint_median_ops=quant([x["lead_ops"] for x in both])["median"],
            joint_median_commits=quant([x["lead_commits"] for x in both])["median"],
            joint_ci_s=interval(leads),
            joint_ci_ops=interval(ops),
            joint_draws=len(leads),
        ),
        paired,
        clusters,
    )


def save_empty(p, v, keys):
    if v:
        save(p, v)
    else:
        p.write_text(keys + chr(10))


def summarize(root):
    root.mkdir()
    mods = load("model.json")
    winners = load("choice.json")
    assert mods == fit(Path("labels-cal97")) and winners == select(
        Path("labels-choose97")
    )
    for name in SEEDS:
        assert schedule97(name) == load(name + ".json")
    assert load("freeze.json") == freeze()
    totals = []
    details = []
    events = []
    emitted = []
    windows = []
    work = []
    evidence = []
    cal = []
    for j in schedule97("cal97"):
        x = original(j["id"])
        scores = replay(mods[j["arm"]], x["points"][:-1])
        cal.append(
            dict(
                id=j["id"],
                arm=j["arm"],
                **{
                    k: sum(int(bool(d["mask"] & (1 << i))) for d in scores)
                    for i, k in enumerate(POL)
                },
            )
        )
    save(root / "normal_calibration.csv", cal)
    for job in schedule97("test97"):
        id = job["id"]
        arm = job["arm"]
        r = original(id)
        q = load(Path("labels-test97") / (id + ".json"))
        x = score(job, mods[arm], q)
        ee, hh, dd, tt, msec, t0 = x
        events += ee
        details += dd
        emitted += hh
        totals += tt
        cmds = q["loads"]["events"]
        h = {k: job[k] for k in ["id", "block", "path", "arm", "label"]}
        n = [v for v in r["alarms"]]
        start = r["loop"][0][0]
        full = clock(*r["loop"])
        lat = [
            (w["available"] - r["points"][i]["end"][0]) / 1e6 for i, w in enumerate(n)
        ]
        gaps = []
        for i, t in enumerate(r["points"]):
            v = clock(t["start"], t["end"])
            g = clock(r["points"][i - 1]["end"] if i else r["loop"][0], t["start"])
            w = n[i] if i < 63 else None
            intervals = q["service"][i]
            tr = cmds[i] if cmds else None
            windows.append(
                dict(
                    **h,
                    j=i + 1,
                    p=(i + 1) * 1024,
                    service_start_ns=intervals[0],
                    service_end_ns=intervals[2],
                    service_ms=msec[i],
                    trigger_ns=intervals[1] if tr else None,
                    load_ns=tr["first"][0] if tr and tr["first"] else None,
                    W=v["W"],
                    C=v["C"],
                    R=v["R"],
                    U=v["U"],
                    S=v["S"],
                    process=v["process"],
                    gap_W=g["W"],
                    gap_C=g["C"],
                    gap_U=g["U"],
                    gap_S=g["S"],
                    gap_R=g["R"],
                    ta=w["available"] if w else None,
                    latency_ms=lat[i] if w else None,
                    compute_us=(w["decision"] - w["enter"]) / 1e3 if w else None,
                    emit_us=(w["available"] - w["decision"]) / 1e3 if w else None,
                    **{
                        k: w[k] if w else None
                        for k in ["pred_W", "pred_WC", "mask"] + POL
                    },
                )
            )
        work.append(
            dict(
                **h,
                start_ns=start,
                **full,
                t0=t0[0],
                p0=t0[1],
                j0=t0[2],
                first_request=next((r["j"] for r in cmds if r["duty"]), None),
                active_rows=sum(v["first"] != None for v in cmds),
                planned_rows=sum(x > 0 for x in job["duty"]),
                act_ms=sum(y - x for _, x, y in q["loads"]["cycles"]) / 1e6,
                active_events=tt[0]["active"],
                natural_events=tt[0]["natural"],
                lat50_ms=median(lat),
                latmax_ms=max(lat),
                source=r["source"],
                **r["checks"],
            )
        )
        evidence.append(
            dict(
                **h,
                negative=not ee,
                no_active=not tt[0]["active"],
                excluded=False,
                unapplied=sum(v["duty"] > 0 and v["first"] == None for v in cmds),
            )
        )
    for z in [work, windows, totals]:
        assert z
    save(root / "runs.csv", work)
    save(root / "points.csv", windows)
    save(root / "all_methods.csv", totals)
    save(root / "inclusion.csv", evidence)
    save_empty(root / "events.csv", events, "id,event,t0,t1,t2")
    save_empty(root / "alarms.csv", emitted, "id,method,n,p,ta,status")
    save_empty(root / "links.csv", details, "id,method,event,kind,status")
    armstats = []
    rates = []
    leads = []
    pairs = []
    blocks = []
    for arm in ARMS97:
        policy = winners["selection"][arm]
        for k in POL:
            series = [z for z in totals if z["arm"] == arm and z["method"] == k]
            obs = [z for z in details if z["arm"] == arm and z["method"] == k]
            active = [z for z in obs if z["kind"] == "active"]
            success = [z for z in active if z["status"] == "timely"]
            norm = [z for z in series if z["label"] in ORDINARY]
            neg = [z for z in series if z["active"] + z["natural"] == 0]
            n0 = sum(r["alarms"] for r in norm)
            exposure = 64 * len(norm)
            wall = sum(r["exposure_s"] for r in norm)
            allcalls = sum(z["alarms"] for z in series)
            rates.append(
                dict(
                    arm=arm,
                    method=k,
                    n=len(active),
                    timely=len(success),
                    hit=ratio(len(success), len(active)),
                    shift=sum(z["shift_timely"] for z in active),
                    short=sum(z["status"] == "short" for z in active),
                    late=sum(z["status"] == "late" for z in active),
                    miss=sum(z["status"] == "miss" for z in active),
                    pre=sum(z["before_action"] for z in active),
                    before1=sum(z["L1_s"] > 0 for z in success),
                    natural=len(obs) - len(active),
                    natural_tp=sum(t["timely"] for t in series) - len(success),
                    alarms=allcalls,
                    unmatched=sum(z["unmatched"] for z in series),
                    precision=ratio(len(success), allcalls),
                    normal=n0,
                    normal_stops=exposure,
                    normal_s=wall,
                    per1000=n0 * 1000 / exposure,
                    per_hour=n0 * 3600 / wall,
                    budget=n0 * 1000 <= exposure,
                    negative_runs=len(neg),
                    negative_calls=sum(z["alarms"] for z in neg),
                )
            )
            for field in ["L2_s", "L1_s", "after0_s", "ops", "commits"]:
                leads.append(
                    dict(
                        arm=arm,
                        method=k,
                        field=field,
                        n=len(success),
                        **quant([z[field] for z in success]),
                    )
                )
            for qfield, thresholds in [
                ("L2_s", [0, 0.1, 1, 5, 10]),
                ("commits", [1, 3, 5]),
            ]:
                for h in thresholds:
                    count = sum(
                        v["status"] in ("short", "timely")
                        and (v[qfield] > 0 if h == 0 else v[qfield] >= h)
                        for v in active
                    )
                    armstats.append(
                        dict(
                            arm=arm,
                            method=k,
                            field=qfield,
                            h=h,
                            count=count,
                            n=len(active),
                            fraction=ratio(count, len(active)),
                        )
                    )
        ok = all(
            r["budget"]
            for r in rates
            if r["arm"] == arm and r["method"] in ("div", policy)
        )
        comp, t, u = compare(arm, policy, details, list(range(1, 9)), ok)
        pairs += t
        blocks += u
        put(root / (arm + ".json"), comp)
    save(root / "rates.csv", rates)
    save(root / "leads.csv", leads)
    save(root / "reach.csv", armstats)
    save_empty(root / "paired.csv", pairs, "arm,event,div,baseline")
    save(root / "blocks.csv", blocks)
    print("Scored", len(work), "runs", len(events), "events")


def freeze():
    m = load("model.json")
    x = {}
    check = {}
    for j in schedule97("test97"):
        k = j["id"]
        r = original(k)
        assert r["id"] == k and r["sealed"]["id"] == k
        ident = (r["source"], r["checks"])
        assert check.setdefault(j["path"], ident) == ident
        check_prefix(m[j["arm"]], r["points"])
        assert all(
            all(t[u] == v for u, v in d.items())
            for t, d in zip(
                r["alarms"], replay(m[j["arm"]], r["points"][:-1]), strict=True
            )
        )
        x[k] = sha(Path("test97") / (k + ".json"))
    return dict(
        code={
            k: sha(k)
            for k in (
                "model.json",
                "choice.json",
                "test97.json",
                "stream.py",
                "scoring.py",
                "results97.py",
            )
        },
        records=x,
        prefix_tests=len(x) * 5,
    )


if __name__ == "__main__":
    if sys.argv[1] == "lock":
        put("freeze.json", freeze())
    else:
        summarize(Path(sys.argv[1]))
