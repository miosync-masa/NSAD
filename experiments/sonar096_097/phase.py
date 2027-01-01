"""Raw public clocks only. A gap j starts at end of stop j and ends at stop j+1."""

from common import *
from metrics import clock, overlap, METRICS
from statistics import median
from allocate import plan96
import sys


def desc(a):
    r = ci(a)
    return dict(
        **r,
        dz=r["mean"] / r["sd"] if r["sd"] else None,
        direction="positive"
        if r["low"] > 0
        else "opposite"
        if r["high"] < 0
        else "unresolved",
    )


def union(a, b, spans):
    # End before start at the same instant.
    points = []
    for s, t in spans:
        if min(b, t) > max(a, s):
            points.extend([(max(s, a), 1), (min(b, t), -1)])
    on = mx = ns = 0
    prev = a
    for cur, change in sorted(points):
        if on:
            ns += cur - prev
        on += change
        mx = max(mx, on)
        prev = cur
    assert on == 0 and 0 <= ns <= b - a
    return ns / 1e9, mx, len(points) // 2


def one(r):
    h = {k: r[k] for k in ["id", "order", "block", "phase", "label"]}
    total = clock(r["start"], r["end"])
    pts = r["points"]
    bg = r["follow"]
    jobs = bg["events"]
    assert len(jobs) == len(pts)
    work = [(j["start"][0], j["end"][0]) for j in jobs if j["sent"]]
    ns = [(p["start"][0], p["end"][0]) for p in pts]
    ph = []

    def add(kind, j, a, b, n):
        sec, mx, c = union(a[0], b[0], work)
        ph.append(
            dict(
                **h,
                kind=kind,
                j=j,
                operations=n,
                begin_ns=a[0],
                end_ns=b[0],
                busy_s=sec,
                occupancy=sec / ((b[0] - a[0]) / 1e9) if b[0] > a[0] else None,
                peak=mx,
                requests=c,
                **clock(a, b),
            )
        )

    add("first", 0, r["start"], pts[0]["start"], pts[0]["p"])
    ev = []
    for i, (p, k, s) in enumerate(zip(pts, jobs, schedule()[: len(pts)], strict=True)):
        a, b = k["start"][0], k["end"][0]
        u, v, d = p["notice"]
        trigger = p["end" if r["phase"] == 1 else "start"][0]
        assert d == trigger + r["delay"][i] == k["due"]
        assert (
            k["j"] == p["j"] == s["j"] and p["payload"] == s["v2"] and p["p"] == s["p"]
        )
        assert k["sent"] == (s["bytes"] if r["label"] != "N" else 0)
        assert (
            u <= k["received"] <= a and a >= d and (not i or jobs[i - 1]["end"][0] <= a)
        )
        add("stop", i + 1, p["start"], p["end"], 0)
        if i + 1 < len(pts):
            add("gap", i + 1, p["end"], pts[i + 1]["start"], pts[i + 1]["p"] - p["p"])
        stop = union(a, b, ns)[0]
        tail = overlap(a, b, ns[-1][1], r["end"][0]) / 1e9
        after = max(0, b - max(a, r["end"][0])) / 1e9
        ev.append(
            dict(
                **h,
                j=i + 1,
                trigger_ns=trigger,
                notify_ns=u,
                notify_done_ns=v,
                cost_ns=v - u,
                received_ns=k["received"],
                due_ns=d,
                begin_ns=a,
                end_ns=b,
                queue_s=(k["received"] - u) / 1e9,
                overshoot_s=(a - d) / 1e9,
                pending=sum(t["end"][0] > u for t in jobs[:i]),
                plan_B=s["bytes"] if bg["mode"] else 0,
                sent_B=k["sent"],
                in_stop_s=stop,
                in_gap_s=round((b - a) / 1e9 - stop - tail - after, 9),
                in_tail_s=tail,
                after_s=after,
                **clock(k["start"], k["end"]),
            )
        )
    add("tail", len(pts), pts[-1]["end"], r["end"], 0)
    gaps = [v for v in ph if v["kind"] == "gap"]
    stats = {}
    for m in METRICS:
        for kind in ["first", "stop", "gap", "tail"]:
            stats[kind + "_" + m] = sum(v[m] for v in ph if v["kind"] == kind)
        stats["total_" + m] = total[m]
        stats["outside_" + m] = total[m] - stats["stop_" + m]
        stats["complete_gap_" + m] = sum(v[m] for v in gaps if v["operations"] == 8192)
        assert abs(sum(z[m] for z in ph) - total[m]) < 1e-7
    sec = sum(q["busy_s"] for q in gaps)
    if work:
        assert abs(sec - sum(q["in_gap_s"] for q in ev)) < 1e-7
    bgall = clock(bg["start"], bg["end"])
    run = dict(
        **h,
        **stats,
        **{"child_" + k: v for k, v in bgall.items()},
        primary_s=stats["gap_W"],
        gap_overlap=sec,
        frac=sec / stats["gap_W"],
        hit=sum(z["busy_s"] > 0 for z in gaps),
        stop_overlap=sum(z["busy_s"] for z in ph if z["kind"] == "stop"),
        clear_n=sum(k["end"][0] <= p["end"][0] for p, k in zip(pts[:-1], jobs[:-1])),
        tail_after=sum(k["after_s"] for k in ev),
        left=sum(k["end_ns"] > r["end"][0] for k in ev),
        max_pending=max(q["pending"] for q in ev),
        signal_s=sum(t["cost_ns"] for t in ev) / 1e9,
        join_s=r["join_ns"] / 1e9,
        main_B=sum(v["payload"] + 105 + 80 * v["j"] for v in pts),
        bg_B=sum(e["sent_B"] for e in ev),
        max_clock_error=max(abs(v["clock_error"]) for v in ph),
        neg_R=sum(v["R"] < 0 for v in ph),
    )
    return run, ph, ev


def records(study):
    jobs = load(study + ".json")
    assert jobs == plan96(study)
    if study == "test96" and not Path("test96/test96-010.json").exists():
        assert load("interruption.json")["id"] == "test96-010"
        jobs = [j for j in jobs if j["id"] != "test96-010"]
    data = [load(Path(study) / (q["id"] + ".json")) for q in jobs]
    for q, r in zip(jobs, data):
        assert all(q[k] == r[k] for k in q)
        assert (r["sealed"] is not None) == q["capture"]
        assert (
            r["follow"]["mode"]
            == {"N": None, "P3": "overlay", "P4": "tmpfs"}[q["label"]]
        )
    assert (
        len({(r["source"], str(r["checks"]), r["follow"]["buffer"]) for r in data}) == 1
    )
    return data


def calibrate():
    t = records("cal96")
    pair = []
    for i in range(4):
        a, b = sorted(t[4 + 2 * i : 6 + 2 * i], key=lambda r: r["capture"])
        pair.append(
            dict(
                pair=i + 1,
                without_s=clock(a["start"], a["end"])["W"],
                with_s=clock(b["start"], b["end"])["W"],
            )
        )
    return pair


def run(root):
    assert union(2, 10, [(0, 5), (4, 8), (9, 12)]) == (7e-9, 2, 3)
    root.mkdir()
    rs = []
    pts = []
    events = []
    for r in records("test96"):
        a, b, c = one(r)
        assert (
            len(c) == 123 and a["main_B"] == 1086400579 and b[-3]["operations"] == 576
        )
        rs.append(a)
        pts += b
        events += c
    save(root / "runs.csv", rs)
    save(root / "windows.csv", pts)
    save(root / "requests.csv", events)
    save(
        root / "edges.csv",
        [t for t in pts if t["kind"] in ["first", "tail"] or t["operations"] == 576],
    )
    save(root / "overhead.csv", calibrate())
    out = []
    comparisons = []
    prior = []
    for block in (1, 2, 3):
        raw = {(r["label"], r["phase"]): r for r in rs if r["block"] == block}
        assert len(raw) == 9 or (block == 2 and len(raw) == 8 and ("P3", 1) not in raw)
        for field in ["gap_" + i for i in METRICS] + [
            "complete_gap_W",
            "total_W",
            "outside_W",
            "stop_W",
            "gap_overlap",
            "frac",
            "signal_s",
        ]:

            def x(k, f):
                return raw.get(("P" + k if k != "N" else k, f), {}).get(field)

            def sub(u, v):
                return u - v if u != None and v != None else None

            row = {"block": block, "measure": field}
            for p in range(3):
                for u, v in [("3", "4"), ("3", "N"), ("4", "N")]:
                    row[f"{u}-{v}@{p}"] = sub(x(u, p), x(v, p))
            for p in [1, 2]:
                for u in ["3", "4", "N"]:
                    row[f"{u}@{p}-0"] = sub(x(u, p), x(u, 0))
                row["DID" + str(p)] = sub(row[f"3-4@{p}"], row["3-4@0"])
                for u in ["3", "4"]:
                    row[f"{u}-N_DID{p}"] = sub(row[f"{u}@{p}-0"], row[f"N@{p}-0"])
            out.append(row)
        for p in range(3):
            g = {
                (v["label"], v["j"]): v
                for v in pts
                if v["block"] == block and v["phase"] == p and v["kind"] == "gap"
            }
            for lab in ["P3", "P4"]:
                if (lab, p) not in raw:
                    continue
                for i in range(1, 123):
                    a = g[lab, i]
                    z = g["N", i]
                    e = events[rs.index(raw[lab, p]) * 123 + i - 1]
                    assert e["j"] == i and e["id"] == raw[lab, p]["id"]
                    comparisons.append(
                        dict(
                            block=block,
                            label=lab,
                            phase=p,
                            j=i,
                            overlap=a["busy_s"],
                            cleared=e["end_ns"] <= a["begin_ns"],
                            dW=a["W"] - z["W"],
                            dU=a["U"] - z["U"],
                            dS=a["S"] - z["S"],
                            dR=a["R"] - z["R"],
                        )
                    )
                    if p == 2:
                        hit = [
                            k
                            for k in range(1, 123)
                            if overlap(
                                g[lab, k]["begin_ns"],
                                g[lab, k]["end_ns"],
                                e["begin_ns"],
                                e["end_ns"],
                            )
                        ]
                        pre = max(
                            [
                                k
                                for k in range(1, 123)
                                if g[lab, k]["end_ns"] <= e["begin_ns"]
                            ],
                            default=None,
                        )
                        for role, k in [
                            ("previous", pre),
                            ("first_overlap", hit[0] if hit else None),
                            ("next", hit[-1] + 1 if hit and hit[-1] < 122 else None),
                        ]:
                            prior.append(
                                dict(
                                    block=block,
                                    label=lab,
                                    request=i,
                                    role=role,
                                    gap=k,
                                    delta=g[lab, k]["W"] - g["N", k]["W"]
                                    if k
                                    else None,
                                )
                            )
    stats = []
    for field in dict.fromkeys(q["measure"] for q in out):
        for k in list(out[0])[2:]:
            stats.append(
                dict(
                    measure=field,
                    contrast=k,
                    **desc(
                        [r[k] for r in out if r["measure"] == field and r[k] != None]
                    ),
                )
            )
    save(root / "blocks.csv", out)
    save(root / "effects.csv", stats)
    save(root / "aligned.csv", comparisons)
    save(root / "phi2.csv", prior)
    local = []
    for a in ["P3", "P4"]:
        for group in ["previous", "first_overlap", "next"]:
            for b in range(1, 4):
                x = [
                    r["delta"]
                    for r in prior
                    if r["block"] == b
                    and r["role"] == group
                    and r["label"] == a
                    and r["delta"] != None
                ]
                local.append(
                    dict(
                        label=a,
                        group=group,
                        block=b,
                        n=len(x),
                        mean_s=mean(x) if x else None,
                    )
                )
    save(root / "phi2_summary.csv", local)

    def effect(k):
        return next(v for v in stats if v["measure"] == "gap_W" and v["contrast"] == k)

    moved = all(
        t[k] > 0
        for t in out
        if t["measure"] == "gap_overlap"
        for k in ["3@1-0", "4@1-0"]
        if t[k] != None
    )
    result = dict(
        moved=moved,
        primary=effect("DID1"),
        scope="exploratory",
        blocks=effect("DID1")["n"],
        sign=effect("DID1")["direction"] if moved else "invalid",
        needed=load("budget96.json")["need"],
        n=len(rs),
        main_B=sum(x["main_B"] for x in rs),
        helper_B=sum(x["bg_B"] for x in rs),
    )
    put(root / "decision.json", result)
    print(result)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
