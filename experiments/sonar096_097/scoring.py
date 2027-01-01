"""Independent service truth, then causal alarm matching. No internal counter imports."""

from plan97 import *
from stream import *
from learn import original
from math import floor
from statistics import median


def truth(job, record, model):
    # Ground truth defined here solely by independent service endpoints and load starts.
    s = record["service"]
    assert len(s) == 64 and record["id"] == job["id"]
    assert all(
        a <= b < c and (not i or s[i - 1][2] < a) for i, (a, b, c) in enumerate(s)
    )
    spent = [(e - b) / 1e6 for b, _, e in s]
    work = record["loads"]["cycles"]
    loads = [t for t in record["loads"]["events"] if t["first"] is not None]
    if job["label"] == "idle":
        assert not work and not loads
    else:
        assert [t["duty"] for t in record["loads"]["events"]] == job["duty"]
    assert all(s[j - 1][0] <= x < y for j, x, y in work)
    assert len(work) == sum(
        t["first"] != None and sum(j == t["j"] for j, x, y in work) for t in loads
    )
    actual = loads[0]["first"] if loads else [None] * 3
    if loads:
        assert actual[0] == work[0][1]
    t0, p0, j0 = actual
    # Pair consecutive exceedances, merge interruptions shorter than 12 service batches.
    hi = [d > model["critical_ms"] for d in spent]
    lo = [d > model["warning_ms"] for d in spent]
    episodes = []
    for i in range(63):
        if not (hi[i] and hi[i + 1]):
            continue
        if episodes and i - episodes[-1][1] - 1 < 12:
            episodes[-1][1] = i + 1
        else:
            episodes.append([i, i + 1])
    ev = []
    for r, (i, k) in enumerate(episodes, 1):
        l = i
        while l > 0 and lo[l - 1]:
            l -= 1
        # Only a planned challenge overlapping the first critical interval, or
        # starting earlier and still ongoing there, is intervention-associated.
        triggered = (
            job["label"] in LOAD
            and t0 is not None
            and t0 < s[i][2]
            and work[-1][2] > s[i][0]
        )
        use = triggered and any(y > s[i][0] and x < s[i][2] for j, x, y in work)
        ev.append(
            dict(
                event=job["id"] + "-" + str(r),
                kind="active" if use else "natural",
                t0=t0 if use else None,
                j0=j0 if use else None,
                p0=p0 if use else None,
                j1=l,
                p1=l * 1024,
                t1=s[l][0],
                confirm1=s[l + 1][2],
                j2=i,
                p2=i * 1024,
                t2=s[i][0],
                confirm2=s[i + 1][2],
                end=s[k][2],
                last=k + 1,
            )
        )
    return ev, spent, actual


def score(job, model, labels, frozen=True):
    ident = job["id"]
    data = original(ident)
    s = labels["service"]
    ev, spent, actual = truth(job, labels, model)
    h = {k: job[k] for k in ["id", "arm", "block", "path", "label"]}
    pts = data["points"]
    assert len(pts) == 64
    assert [p["p"] for p in pts] == [1 + 1024 * i for i in range(1, 65)]
    decisions = replay(model, pts[:-1])
    log = data["alarms"]
    assert len(log) == 63
    for i, (d, t) in enumerate(zip(decisions, log, strict=True)):
        assert t["j"] == i + 1 and t["p"] == 1024 * (i + 1)
        assert (
            pts[i]["end"][0]
            <= s[i][2]
            <= t["enter"]
            <= t["decision"]
            <= t["available"]
            < s[i + 1][0]
        )
        if frozen:
            assert all(t[k] == v for k, v in d.items())
    assert all(a <= p["start"][0] <= p["end"][0] <= b for p, (a, _, b) in zip(pts, s))
    hits = []
    details = []
    totals = []
    for i, k in enumerate(POL):
        calls = [
            dict(
                **h,
                method=k,
                n=a["j"],
                p=a["p"],
                ta=a["available"],
                value=d[k],
                link=None,
                status="unmatched",
            )
            for a, d in zip(log, decisions)
            if d["mask"] & (1 << i)
        ]

        def eligible(a, e):
            return (
                (e["t0"] == None or a["ta"] >= e["t0"])
                and 0 <= e["j2"] - a["n"] < 12
                and e["t2"] - a["ta"] > 1
            )

        pending = []
        for e in ev:
            early = next((a for a in calls if not a["link"] and eligible(a, e)), None)
            if early:
                early["link"] = e["event"]
                early["status"] = "timely" if e["j2"] - early["n"] >= 1 else "short"
            pending.append((e, early))
        # Early pairing has priority. Late = first emitted alert during the episode.
        taken = set()
        for e, early in pending:
            use = early
            if not use:
                use = next(
                    (
                        a
                        for a in calls
                        if not a["link"]
                        and e["t2"] <= a["ta"] <= e["end"]
                        and (e["t0"] == None or a["ta"] >= e["t0"])
                    ),
                    None,
                )
                if use:
                    use.update(link=e["event"], status="late")
            state = use["status"] if use else "miss"

            def diff(t):
                return (t - use["ta"]) * 1e-9 if use else None

            pre = (
                sum(0 <= e["j2"] - a["n"] < 12 and a["ta"] < e["t0"] for a in calls)
                if e["t0"] != None
                else 0
            )
            # Circular shift of event start and the eligible pre-window by 16 batches.
            idx = next(
                (
                    a["n"]
                    for a in calls
                    if a["n"] not in taken
                    and any(
                        1 + (b["j"] - 1 + 16) % 64 == a["n"]
                        and eligible(dict(ta=b["available"], n=b["j"]), e)
                        and e["j2"] > b["j"]
                        for b in log
                    )
                ),
                None,
            )
            if idx:
                taken.add(idx)
            details.append(
                dict(
                    **h,
                    method=k,
                    event=e["event"],
                    kind=e["kind"],
                    status=state,
                    ta=use["ta"] if use else None,
                    n=use["n"] if use else None,
                    pa=use["p"] if use else None,
                    L2_s=diff(e["t2"]),
                    L1_s=diff(e["t1"]),
                    after0_s=-diff(e["t0"]) if use and e["t0"] != None else None,
                    commits=e["j2"] - use["n"] if use else None,
                    ops=e["p2"] - use["p"] if use else None,
                    before_action=pre,
                    shift_timely=int(idx != None),
                )
            )
        hits += calls
        totals.append(
            dict(
                **h,
                method=k,
                alarms=len(calls),
                unmatched=sum(not v["link"] for v in calls),
                active=sum(e["kind"] == "active" for e in ev),
                natural=sum(e["kind"] == "natural" for e in ev),
                active_tp=sum(
                    v["method"] == k
                    and v["kind"] == "active"
                    and v["status"] == "timely"
                    for v in details
                ),
                timely=sum(v["status"] == "timely" for v in calls),
                exposure_s=(s[-1][2] - s[0][0]) * 1e-9,
            )
        )
    return [dict(**h, **v) for v in ev], hits, details, totals, spent, actual


def select(base):
    models = load("model.json")
    table = []
    winners = {}
    for arm in ARMS97:
        pooled = []
        for row in schedule97("choose97"):
            if row["arm"] == arm:
                pooled += score(row, models[arm], load(base / (row["id"] + ".json")))[3]
        for k in BASELINES:
            x = [r for r in pooled if r["method"] == k]
            table.append(
                dict(
                    arm=arm,
                    method=k,
                    timely=sum(q["active_tp"] for q in x),
                    events=sum(q["active"] for q in x),
                    other=sum(q["alarms"] - q["active_tp"] for q in x),
                )
            )
        winners[arm] = max(
            [t for t in table if t["arm"] == arm],
            key=lambda v: (v["timely"], -v["other"]),
        )["method"]
    return dict(selection=winners, choice=table)


if __name__ == "__main__":
    import sys

    put("choice.json", select(Path(sys.argv[1])))
