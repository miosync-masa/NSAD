"""Post-plan diagnostics. Do not select, censor or relabel an event here."""

from summaries import *
import sys


def audit_public(root):
    p = root / "phase"
    s = root / "warning"
    wr = rows(p / "windows.csv")
    segments = []
    notices = []
    for r in rows(p / "runs.csv"):
        a = fetch(wr, id=r["id"])
        item = {k: r[k] for k in ("id", "block", "phase", "label", "order")}
        start = next(row for row in a if row["kind"] == "first")
        gaps = fetch(a, kind="gap")
        for lo, hi in [(1, 41), (42, 82), (83, 121)]:
            sub = gaps[lo - 1 : hi]
            assert all(int(x["operations"]) == 8192 for x in sub)
            segments.append(
                dict(
                    **item,
                    first_gap=lo,
                    last_gap=hi,
                    n=len(sub),
                    untreated_s=start["W"],
                    busy=sum(float(x["busy_s"]) > 0 for x in sub),
                    **{
                        k + "_median_s": median(float(x[k]) for x in sub)
                        for k in ("W", "U", "S", "R")
                    },
                )
            )
        if r["label"] == "N":
            notices.append(
                dict(**item, untreated_s=start["W"], gap_W=r["gap_W"], gap_U=r["gap_U"])
            )
    save(p / "segments.csv", segments)
    save(p / "natural.csv", notices)
    ledger = []
    for job in load("cal96.json"):
        datum = original(job["id"])
        cost = sum(a["bytes"] for a in schedule()[: len(datum["points"])])
        ledger.append(
            dict(
                id=job["id"],
                arm="A2",
                state_B=sum(a["payload"] for a in datum["points"]),
                main_logical_B=cost,
                child_B=sum(b["sent"] for b in datum["follow"]["events"]),
            )
        )
    for stage in SEEDS:
        for job in schedule97(stage):
            datum = original(job["id"])
            points = datum["points"]
            state = sum(a["payload"] for a in points)
            assert len(points) == 64
            # 97 already has the initial receipt in A2. C2 uses a logical
            # payload estimate only: 24 bytes per changed tag + 80 per receipt.
            extra = (
                sum(105 + 80 * (2 + i) for i in range(64))
                if job["arm"] == "A2"
                else sum(24 * d + 80 for d in spec(job["path"])["Dj"])
            )
            ledger.append(
                dict(
                    id=job["id"],
                    arm=job["arm"],
                    state_B=state,
                    main_logical_B=state + extra,
                    child_B=0,
                )
            )
    save(root / "auxiliary_volume.csv", ledger)
    assert sum(x["main_logical_B"] + x["child_B"] for x in ledger) < 5000000000
    position = rows(s / "points.csv")
    clocks = []
    for a in ARMS97:
        data = fetch(position, arm=a)
        for k, series in [
            (
                "C-process us",
                [1e6 * (float(x["C"]) - float(x["process"])) for x in data],
            ),
            ("R ms", [1000 * float(x["R_s"]) for x in data]),
            ("compute us", [float(x["compute_us"]) for x in data if x["ta"]]),
            ("emit us", [float(x["emit_us"]) for x in data if x["ta"]]),
            ("latency ms", [float(x["latency_ms"]) for x in data if x["ta"]]),
        ]:
            clocks.append(
                dict(
                    arm=a,
                    measure=k,
                    n=len(series),
                    negative=sum(v < 0 for v in series),
                    **quant(series),
                    p95=float(np.quantile(series, 0.95)),
                )
            )
    save(s / "costs.csv", clocks)

    # Example information as seen online. Neither condition nor truth is an input.
    profile = []
    cases = load(root / "decision.json")["examples"]
    for case in cases:
        if case["method"] == "div":
            # Reference illustration only. Never replace a missing primary success.
            case["min_delay"] = min(
                fetch(
                    rows(s / "links.csv"),
                    arm="B",
                    kind="active",
                    method="div",
                    status="late",
                ),
                key=lambda r: -float(r["L2_s"]),
                default=None,
            )
        for slot in ["best", "false", "min_delay"]:
            if slot not in case:
                continue
            token = case[slot]
            if token is None:
                continue
            k = case["method"]
            history = fetch(position, id=token["id"])[: int(token["n"])]
            q = history[-1]
            assert q["ta"] == token["ta"] and int(q["mask"]) & (1 << POL.index(k))
            profile.append(
                dict(
                    id=q["id"],
                    slot=slot,
                    method=k,
                    known_n=q["j"],
                    p=q["p"],
                    ta=q["ta"],
                    last_W_ms=1000 * float(q["W"]),
                    last_C_ms=1000 * float(q["C"]),
                    sum_W_ms=1000 * sum(float(x["W"]) for x in history),
                    sum_C_ms=1000 * sum(float(x["C"]) for x in history),
                    **{t: q[t] for t in ["pred_W", "pred_WC", *POL]},
                )
            )
    save_empty(s / "examples.csv", profile, "id,slot,method")
    opportunities = rows(s / "opportunities.csv")
    valid = []
    for z in opportunities:
        if int(z["opportunities"]) > 0:
            ev = pick(rows(s / "events.csv"), event=z["event"])
            for j in range(int(z["earliest"]), int(z["latest"]) + 1):
                v = pick(position, id=ev["id"], j=j)
                assert (
                    int(ev["t0"]) <= int(v["ta"]) < int(ev["t2"]) - 1
                    and 1 <= int(ev["j2"]) - j < 12
                )
                valid.append(
                    dict(
                        event=z["event"],
                        arm=z["arm"],
                        j=j,
                        available_ns=v["ta"],
                        div_ms=v["div"],
                        threshold_ms=load("model.json")[z["arm"]]["threshold"]["div"],
                    )
                )
    assert len(valid) == sum(int(z["opportunities"]) for z in opportunities)
    save_empty(
        s / "eligible_positions.csv",
        valid,
        "event,arm,j,available_ns,div_ms,threshold_ms",
    )
    print("Public records checked")


if __name__ == "__main__":
    audit_public(Path(sys.argv[1]))
