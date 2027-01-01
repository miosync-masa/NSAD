"""Public endpoint arithmetic. All time columns in seconds unless suffixed."""

import math, itertools
from statistics import median
from common import *

METRICS = ["W", "U", "S", "C", "R", "process", "clock_error"]


def clock(a, b):
    assert a[0] <= b[0] and a[1] <= b[1]
    w = (b[0] - a[0]) / 1e9
    p = (b[1] - a[1]) / 1e9
    u = (b[2] - a[2]) / 1e6
    s = (b[3] - a[3]) / 1e6
    return dict(W=w, U=u, S=s, C=u + s, R=w - u - s, process=p, clock_error=u + s - p)


def contrast(m):
    o = (m["P0"] + m["P1"]) / 2
    t = (m["P2a"] + m["P2b"]) / 2
    return {
        "P3-P4": m["P3"] - m["P4"],
        "O-T": o - t,
        "P3-T": m["P3"] - t,
        "P4-T": m["P4"] - t,
        "P0-P1": m["P0"] - m["P1"],
        "P2a-P2b": m["P2a"] - m["P2b"],
    }


def outcome(c, margin):
    return dict(
        **c,
        margin=margin,
        direction=status(c),
        within_margin=(c["low"] > -margin and c["high"] < margin),
    )


def overlap(a, b, s, t):
    return max(0, min(b, t) - max(a, s))


def extract(r):
    h = dict(
        id=r["id"],
        block=r["block"],
        order=r["order"],
        arm=r["arm"],
        label=r["label"],
        study=r["study"],
    )
    pts = r["points"]
    total = clock(r["start"], r["end"])
    parts = []
    prior = r["start"]
    events = []
    bg = r["follow"]
    jobs = []
    if bg:
        jobs = bg["events"]
        assert len(jobs) == len(pts)
    work = [(e["start"][0], e["end"][0]) for e in jobs if e["request"]]
    for j, t in enumerate(pts):
        a = t["start"]
        b = t["end"]
        for group, l, v in [("outside", prior, a), ("inside", a, b)]:
            hit = sum(overlap(l[0], v[0], s, u) for s, u in work)
            assert 0 <= hit <= v[0] - l[0]
            parts.append(
                dict(
                    **h,
                    j=j + 1,
                    p=t["p"],
                    phase=group,
                    begin_ns=l[0],
                    end_ns=v[0],
                    busy=hit / 1e9,
                    remaining=(v[0] - l[0] - hit) / 1e9,
                    **clock(l, v),
                )
            )
        if jobs:
            e = jobs[j]
            ts = e["start"][0]
            te = e["end"][0]
            assert (
                e["j"] == j + 1
                and ts >= a[0]
                and (not j or jobs[j - 1]["end"][0] <= ts)
            )
            trailing = overlap(ts, te, r["end"][0], te)
            inside = sum(overlap(ts, te, k["start"][0], k["end"][0]) for k in pts)
            events.append(
                dict(
                    **h,
                    j=j + 1,
                    mode=bg["mode"] or "notify",
                    planned=schedule()[j]["bytes"] if bg["mode"] else 0,
                    actual=e["request"],
                    pending_at_trigger=sum(k["end"][0] > a[0] for k in jobs[:j]),
                    delay=(ts - a[0]) / 1e9,
                    begin_ns=ts,
                    end_ns=te,
                    inside=inside / 1e9,
                    outside=(te - ts - inside - trailing) / 1e9,
                    after=trailing / 1e9,
                    **clock(e["start"], e["end"]),
                )
            )
        prior = b
    a, b = prior, r["end"]
    hit = sum(overlap(a[0], b[0], s, u) for s, u in work)
    parts.append(
        dict(
            **h,
            j=len(pts) + 1,
            p=pts[-1]["p"],
            phase="tail",
            begin_ns=a[0],
            end_ns=b[0],
            busy=hit / 1e9,
            remaining=(b[0] - a[0] - hit) / 1e9,
            **clock(a, b),
        )
    )
    for i, v in enumerate(parts):
        v["pending"] = (
            sum(q["end"][0] > v["begin_ns"] for q in jobs[: v["j"] - 1])
            if v["phase"] == "outside"
            else None
        )
    roll = {}
    for k in METRICS:
        v = sum(p[k] for p in parts if p["phase"] == "inside")
        assert abs(total[k] - sum(p[k] for p in parts)) < 1e-7
        roll.update(
            {
                "total_" + k: total[k],
                "inside_" + k: v,
                "outside_" + k: total[k] - v,
                "pre_" + k: parts[0][k],
                "between_" + k: total[k] - v - parts[0][k] - parts[-1][k],
                "tail_" + k: parts[-1][k],
            }
        )
    outside = [v for v in parts if v["phase"] != "inside"]
    roll["outside_overlap"] = sum(v["busy"] for v in outside)
    roll["outside_uncovered"] = sum(v["remaining"] for v in outside)
    roll["empty_gap_n"] = sum(v["busy"] == 0 for v in outside[1:-1])
    roll["clean_after_n"] = sum(
        not any(te > v["begin_ns"] for ts, te in work if ts < v["end_ns"])
        and not any(q["end"][0] > v["begin_ns"] for q in jobs[: v["j"] - 1])
        for v in outside[1:-1]
    )
    roll["uncompleted"] = sum(t["end"][0] > b[0] for t in jobs)
    roll["join_s"] = r["join_ns"] / 1e9
    for f in ["after", "actual", "planned", "inside", "outside"]:
        roll["helper_" + f] = sum(e[f] for e in events)
    if bg:
        for k, v in clock(bg["start"], bg["end"]).items():
            roll["helper_" + k] = v
        assert roll["helper_actual"] == roll["helper_planned"]
        if work:
            assert abs(roll["outside_overlap"] - roll["helper_outside"]) < 1e-8
    roll["max_abs_error"] = max(abs(p["clock_error"]) for p in parts)
    return dict(**h, **roll), parts, events


def blocks(runs, points):
    B = []
    windows = []
    late = []
    clean = []
    for b in sorted(set(r["block"] for r in runs)):
        rr = [r for r in runs if r["block"] == b]
        assert len(rr) == 6
        for k in [
            f"{g}_{m}" for g in ["inside", "outside", "total"] for m in METRICS
        ] + ["outside_overlap", "outside_uncovered"]:
            raw = {r["label"]: r[k] for r in rr}
            B.append(dict(block=b, metric=k, **raw, **contrast(raw)))
        for side in ["inside", "outside"]:
            p = {
                name: [
                    t
                    for t in points
                    if t["block"] == b and t["phase"] == side and t["label"] == name
                ]
                for name in AD
            }
            if side == "outside":
                for j in range(1, 123):
                    clean.append(
                        dict(
                            block=b,
                            prior_commit=j,
                            P3_busy=p["P3"][j]["busy"],
                            P4_busy=p["P4"][j]["busy"],
                            P3_pending=p["P3"][j]["pending"],
                            P4_pending=p["P4"][j]["pending"],
                            **contrast({name: p[name][j]["W"] for name in AD}),
                        )
                    )
            if len(p["P0"]) != 123:
                continue
            for m in METRICS[:5]:
                x = {name: [v[m] for v in p[name]] for name in AD}
                f = {name: median(z[:12]) for name, z in x.items()}
                t = {name: median(z[110:122]) for name, z in x.items()}
                g = {name: t[name] - f[name] for name in AD}
                windows.append(dict(block=b, phase=side, metric=m, **g, **contrast(g)))
                diffs = [
                    contrast({name: x[name][j] for name in AD}) for j in range(123)
                ]
                for i in range(3):
                    for key in diffs[0]:
                        z = [r[key] for r in diffs[41 * i : 41 * (i + 1)]]
                        late.append(
                            dict(
                                block=b,
                                phase=side,
                                metric=m,
                                third=i + 1,
                                contrast=key,
                                total=sum(z),
                                median=median(z),
                                positive=sum(q > 0 for q in z),
                                negative=sum(q < 0 for q in z),
                                ties=z.count(0),
                            )
                        )
    stats = []
    for m in dict.fromkeys(t["metric"] for t in B):
        for k in contrast(dict.fromkeys(AD, 0)):
            x = [t[k] for t in B if t["metric"] == m]
            c = ci(x)
            stats.append(
                dict(
                    metric=m,
                    contrast=k,
                    **outcome(c, 3),
                    dz=c["mean"] / c["sd"] if c["sd"] else None,
                )
            )
    return B, stats, windows, late, clean
