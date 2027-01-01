"""Post-scoring descriptive tables and front page. No reclassification or threshold search."""

import sys
from common import *
from statistics import median
from metrics import clock
from plan97 import *
from stream import POL
from learn import original
from scoring import *
from results97 import quant, compare, save_empty
import numpy as np


def fetch(v, **kw):
    return [r for r in v if all(r[k] == str(a) for k, a in kw.items())]


def pick(v, **kw):
    sub = fetch(v, **kw)
    assert len(sub) == 1, (len(sub), kw)
    return sub[0]


def nullable(x):
    return None if x == "" else float(x)


def examples(links, alarms, runs, arm, k):
    matched = fetch(links, arm=arm, method=k, kind="active")
    successes = fetch(matched, status="timely")
    failed = [x for x in matched if x["status"] == "miss"]
    not_timely = [x for x in matched if x["status"] != "timely"]
    normal = [d for d in fetch(alarms, arm=arm, method=k) if d["label"] in ORDINARY]

    def since_start(t):
        return int(t["ta"]) - int(pick(runs, id=t["id"])["start_ns"])

    def token(m):
        return (
            None
            if m is None
            else {
                key: m.get(key)
                for key in ["id", "event", "ta", "method", "status", "L2_s", "n", "ops"]
            }
        )

    return dict(
        arm=arm,
        method=k,
        best=token(max(successes, key=lambda r: float(r["L2_s"]), default=None)),
        missed=token(next(iter(failed or not_timely), None)),
        false=token(min(normal, key=since_start, default=None)),
    )


def main(root):
    p = root / "phase"
    s = root / "warning"
    load96 = rows(p / "runs.csv")
    eff = rows(p / "effects.csv")
    roll = []
    for label in ["N", "P3", "P4"]:
        for ph in range(3):
            r = fetch(load96, label=label, phase=ph)
            roll.append(
                dict(
                    label=label,
                    phase=ph,
                    runs=len(r),
                    gaps=len(r) * 122,
                    hit=sum(int(a["hit"]) for a in r),
                    max_pending=max(int(a["max_pending"]) for a in r),
                    **{
                        k: mean(float(v[k]) for v in r)
                        for k in (
                            "gap_W",
                            "gap_U",
                            "gap_S",
                            "gap_R",
                            "frac",
                            "gap_overlap",
                            "stop_overlap",
                            "tail_after",
                            "signal_s",
                            "join_s",
                        )
                    },
                )
            )
    save(p / "exposure.csv", roll)
    comps = rows(p / "aligned.csv")
    grp = []
    for k in ["P3", "P4"]:
        for b in [1, 2, 3]:
            for ph in range(3):
                batch = fetch(comps, block=b, label=k, phase=ph)
                if not batch:
                    continue
                for klass in ["overlap", "clear", "other"]:
                    sub = [
                        z
                        for z in batch
                        if (
                            "overlap"
                            if float(z["overlap"]) > 0
                            else "clear"
                            if z["cleared"] == "True"
                            else "other"
                        )
                        == klass
                    ]
                    grp.append(
                        dict(
                            label=k,
                            block=b,
                            phase=ph,
                            type=klass,
                            n=len(sub),
                            mean_dW=mean(float(x["dW"]) for x in sub) if sub else None,
                        )
                    )
    save(p / "by_overlap.csv", grp)
    links = rows(s / "links.csv")
    alarms = rows(s / "alarms.csv")
    runs = rows(s / "runs.csv")
    rates = rows(s / "rates.csv")
    leads = rows(s / "leads.csv")
    choice = load("choice.json")["selection"]
    paired = rows(s / "paired.csv")
    examples0 = [examples(links, alarms, runs, "B", k) for k in POL]
    bycondition = []
    for a in ARMS97:
        for k in POL:
            for dim, xs in [("label", LOAD), ("path", NEW97)]:
                for name in xs:
                    m = fetch(links, arm=a, method=k, kind="active", **{dim: name})
                    bycondition.append(
                        dict(
                            arm=a,
                            method=k,
                            dimension=dim,
                            group=name,
                            n=len(m),
                            **{
                                j: len(fetch(m, status=j))
                                for j in ("timely", "short", "late", "miss")
                            },
                        )
                    )
    save(s / "by_condition.csv", bycondition)
    # All controls, without selecting again or superseding the locked primary contrast.
    other = []
    for arm in ARMS97:
        recs = [
            dict(
                v,
                block=int(v["block"]),
                L2_s=nullable(v["L2_s"]),
                ops=nullable(v["ops"]),
                commits=nullable(v["commits"]),
            )
            for v in fetch(links, arm=arm, kind="active")
        ]
        for k in BASELINES:
            ok = all(
                pick(rates, arm=arm, method=m)["budget"] == "True" for m in ("div", k)
            )
            comp, _, _ = compare(arm, k, recs, list(range(1, 9)), ok)
            comp.pop("decision")
            other.append(comp)
    save(s / "all_controls.csv", other)
    visibility = []
    for stage in ["cal96", "test96", *SEEDS]:
        for j in load(stage + ".json"):
            if (
                j["id"] == "test96-010"
                and not (Path(stage) / (j["id"] + ".json")).exists()
            ):
                visibility.append(
                    dict(
                        id=j["id"],
                        status="interrupted",
                        arm="A2",
                        sha256=None,
                        ordered=None,
                        calls=None,
                    )
                )
                continue
            x = original(j["id"])
            seal = x["sealed"]
            visibility.append(
                dict(
                    id=j["id"],
                    status="closed" if seal else "disabled_by_design",
                    arm=j.get("arm", "A2"),
                    sha256=seal["sha256"] if seal else None,
                    ordered=seal["ordered_inside_capture"] if seal else None,
                    calls=seal["sync_events"] if seal else None,
                )
            )
    save(root / "capture_inventory.csv", visibility)
    measure = []
    for t in schedule97("meter97"):
        a = original(t["id"])
        measure.append(
            dict(
                id=t["id"],
                arm=t["arm"],
                on=t["instrument"],
                pair=t["block"],
                **clock(*a["loop"]),
            )
        )
    save(s / "overhead.csv", measure)
    checkpoints = rows(s / "points.csv")
    positions = []
    for e in rows(s / "events.csv"):
        if e["kind"] != "active":
            continue
        possible = [
            int(t["j"])
            for t in fetch(checkpoints, id=e["id"])
            if t["ta"]
            and int(e["t0"]) <= int(t["ta"]) < int(e["t2"]) - 1
            and 1 <= int(e["j2"]) - int(t["j"]) < 12
        ]
        positions.append(
            dict(
                arm=e["arm"],
                block=e["block"],
                event=e["event"],
                label=e["label"],
                critical_before_load=int(e["t2"]) <= int(e["t0"]),
                opportunities=len(possible),
                earliest=min(possible, default=None),
                latest=max(possible, default=None),
            )
        )
    save_empty(
        s / "opportunities.csv",
        positions,
        "arm,block,event,label,critical_before_load,opportunities,earliest,latest",
    )
    machine = {
        "phase": load(p / "decision.json"),
        "transfer": {},
        "examples": examples0,
        "S10": "SEALED",
    }
    for a in ARMS97:
        calls = fetch(checkpoints, arm=a)
        lat = [float(v["latency_ms"]) for v in calls if v["ta"]]
        d = load(s / (a + ".json"))
        t = pick(rates, arm=a, method="div")
        joint = pick(leads, arm=a, method="div", field="L2_s")
        checks = fetch(runs, arm=a)
        for path in NEW97:
            assert (
                len(
                    {
                        str(
                            {
                                k: z[k]
                                for k in (
                                    "source",
                                    "next",
                                    "receipts",
                                    "dynamics",
                                    "binding",
                                )
                            }
                        )
                        for z in fetch(runs, path=path)
                    }
                )
                == 1
            )
        machine["transfer"][a] = dict(
            **d,
            warning=(
                "no_events"
                if not d["n"]
                else "budget_failed"
                if t["budget"] != "True"
                else "observed"
                if int(t["timely"])
                else "none_observed"
            ),
            timely=int(t["timely"]),
            false_alarms=int(t["normal"]),
            normal_stops=int(t["normal_stops"]),
            success_median_s=nullable(joint["median"]),
            missed=int(t["miss"]),
            late=int(t["late"]),
            short=int(t["short"]),
            lag_ms=quant(lat),
            active_negative=sum(
                v["label"] in LOAD and int(v["active_events"]) == 0 for v in checks
            ),
        )
    put(root / "decision.json", machine)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
