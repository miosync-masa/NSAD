"""Secondary reading aids only. Reconstruct from endpoint tables after primary scoring."""

import sys
from statistics import median
from common import rows, save, mean, Path, ci


def describe(root):
    clocks = []
    for study in ("AD", "E"):
        p = rows(root / (study + "_phases.csv"))
        t = rows(root / (study + "_runs.csv"))
        for phase in ("inside", "outside", "tail", "total"):
            if phase == "total":
                diffs = [float(r["total_clock_error"]) for r in t]
                neg = sum(float(r["total_R"]) < 0 for r in t)
            else:
                diffs = [float(r["clock_error"]) for r in p if r["phase"] == phase]
                neg = sum(float(r["R"]) < 0 for r in p if r["phase"] == phase)
            a = sorted(abs(d) * 1e6 for d in diffs)
            clocks.append(
                dict(
                    study=study,
                    phase=phase,
                    n=len(diffs),
                    neg_R=neg,
                    median_abs_us=median(a),
                    max_abs_us=max(a),
                    signed_mean_us=mean(diffs) * 1e6,
                )
            )
    save(root / "clock_check.csv", clocks)
    bg = rows(root / "background.csv")
    cut = {
        (r["id"], r["j"]): r
        for r in rows(root / "AD_phases.csv")
        if r["phase"] == "inside"
    }
    calls = []
    for tag in ("P3", "P4"):
        s = [r for r in bg if r["label"] == tag]
        clearance = [
            (int(cut[r["id"], r["j"]]["end_ns"]) - int(r["end_ns"])) / 1e6 for r in s
        ]
        byrun = {
            id: sum(float(r["W"]) for r in s if r["id"] == id)
            for id in sorted({r["id"] for r in s})
        }
        calls.append(
            dict(
                label=tag,
                n=len(s),
                n_runs=len(byrun),
                sum_B=sum(int(r["actual"]) for r in s),
                mean_sum_s=mean(byrun.values()),
                early_n=sum(m > 0 for m in clearance),
                min_clear_ms=min(clearance),
                median_clear_ms=median(clearance),
                max_clear_ms=max(clearance),
            )
        )
    save(root / "clearance.csv", calls)
    bypath = []
    xs = rows(root / "errors_refit.csv")
    for arm in ["A2", "B"]:
        for path in ["bow", "twin", "fall", "novel", "middle"]:
            q = [
                x
                for x in xs
                if x["arm"] == arm
                and (x["path"] == path or (path == "novel" and x["path"] != "middle"))
            ]
            reps = sorted({x["rep"] for x in q})
            for left in ("W", "WC"):
                v = [
                    mean(float(x[left]) - float(x["WUS"]) for x in q if x["rep"] == j)
                    for j in reps
                ]
                bypath.append(
                    dict(arm=arm, group=path, comparison=left + "-WUS", **ci(v))
                )
    save(root / "refit_check.csv", bypath)

    # Post-hoc support diagnostic. No fitting or changes to the decisions.
    from predict import old, FIT
    from itertools import accumulate

    support = []
    curves = rows(root / "E_phases.csv")
    forecasts = rows(root / "predictions_08.csv")
    for arm in ["A2", "B"]:
        src = [
            list(accumulate(t["R"][:-1]))
            for t in old()
            if t["arm"] == arm and t["path"] in FIT
        ]
        assert len(src) == 9
        for q in rows(root / "errors_08.csv"):
            if q["arm"] != arm:
                continue
            r = list(
                accumulate(
                    float(t["R"]) * 1e3
                    for t in curves
                    if t["id"] == q["id"] and t["phase"] == "inside"
                )
            )[:-1]
            pred = [x for x in forecasts if x["id"] == q["id"]]
            assert len(r) == len(pred) == 63
            support.append(
                dict(
                    id=q["id"],
                    rep=q["rep"],
                    arm=arm,
                    path=q["path"],
                    old_R63_min_ms=float(min(y[-1] for y in src)),
                    old_R63_max_ms=float(max(y[-1] for y in src)),
                    R63_ms=r[-1],
                    above_at_j=sum(int(z > max(a)) for z, a in zip(r, zip(*src))),
                    below_at_j=sum(int(z < min(a)) for z, a in zip(r, zip(*src))),
                    signed_W_ms=mean(float(x["W"]) - float(x["y_ms"]) for x in pred),
                    signed_WC_ms=mean(float(x["WC"]) - float(x["y_ms"]) for x in pred),
                    gain=q["gain"],
                )
            )
    save(root / "transfer_support.csv", support)


if __name__ == "__main__":
    describe(Path(sys.argv[1]))
