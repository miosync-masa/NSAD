"""Frozen model transfer and measured wall-clock partition. No internal labels."""

import itertools
import os
import sys

import numpy as np
import pandas as pd

from audit import c26, dest, load, read, write


def train():
    # Frozen C2.6 collect resolves plan.json relative to its working directory.
    old = os.getcwd()
    sys.path.insert(0, str(c26))
    try:
        os.chdir(c26)
        import analyse as a

        trials = pd.read_csv("results/trials.csv", dtype={"family": str})
        fit = a.collapse(trials[trials.group != "LOG"])
        past = a.collapse(pd.read_csv("results/c25.csv"))
        expected = pd.read_csv("results/coefficients.csv")
        stored = pd.read_csv("results/predictions.csv")
    finally:
        os.chdir(old)
    weights = {}
    records = []
    for arm, model in [("A2", "M2"), ("B", "M3")]:
        inp = fit[fit.arm == arm]
        assert len(inp) == 46
        cols = a.F[model]
        b, rank, _condition = a.fit(
            inp[cols].values.astype(float), inp[a.TARGET].values.astype(float)
        )
        assert rank == 3
        chk = (
            expected[(expected.arm == arm) & (expected.model == model)]
            .pivot(index="feature", columns="target", values="estimate")
            .loc[cols, a.TARGET]
        )
        np.testing.assert_allclose(chk, b, rtol=1e-11, atol=1e-12)
        weights[arm] = b
        for j, target in enumerate(a.TARGET):
            records.append(
                {
                    "arm": arm,
                    "model": model,
                    "target": target,
                    "x": cols,
                    "coefficients": b[:, j].tolist(),
                    "training": inp.case.to_list(),
                }
            )
        cross = past[past.arm == arm]
        saved = stored[
            (stored.arm == arm)
            & (stored.model == model)
            & stored.split.str.startswith("c25_")
        ].pivot(index="case", columns="target", values="predicted")
        np.testing.assert_allclose(
            cross[cols].values @ b,
            saved.loc[cross.case, a.TARGET].values,
            rtol=1e-10,
            atol=1e-9,
        )
    # Refit the distinct primary holdout (never use its predictions as transfer).
    test = fit[(fit.family == "bursts") | ((fit.group == "I") & (fit.family == "D"))]
    r = fit[(fit.arm == "B") & ~fit.case.isin(test.case)]
    h = test[test.arm == "B"]
    b, _, _ = a.fit(r[a.F["M3"]].values.astype(float), r[a.TARGET].values.astype(float))
    err = h.logical_B.values - (h[a.F["M3"]].values @ b)[:, 2]
    assert len(h) == 10
    write(
        "fit.json",
        {
            "transfer": records,
            "holdout_B": {
                "cases": h.case.to_list(),
                "measured_minus_M3_B": err.tolist(),
                "MAE_B": float(np.mean(abs(err))),
            },
        },
    )
    return weights


def save(n, f):
    f.to_csv(dest / (n + ".csv"), index=False, lineterminator="\n")


def profile():
    f = pd.read_csv(dest / "focus_cuts.csv")
    w = train()
    runs = pd.read_csv(dest / "runs.csv").set_index("id")
    out = []
    blk = []
    paths = []
    for name, d in f.groupby("id", sort=False):
        a = d.arm.iat[0]
        t = runs.loc[name]
        m = len(d)
        assert m == t.M and m > 40
        x = d[["ops", "K" if a == "A2" else "D"]].copy()
        x.insert(1, "commit", 1.0)
        exp = x.values @ w[a]
        totalpred = np.array([t.N, m, t.H if a == "A2" else t.D]) @ w[a]
        np.testing.assert_allclose(exp.sum(axis=0), totalpred)
        r = {
            "id": name,
            "case": t["case"],
            "arm": a,
            "rep": t.rep,
            "N": t.N,
            "K": t.K,
            "M": t.M,
            "H": t.H,
            "D": t.D,
            "cap": t.cap,
            "tail_ns": t.tail_ns,
        }
        z = d[
            ["id", "j", "p", "ops", "K", "D", "start_ns", "elapsed_ns", "logical_B"]
        ].copy()
        z["tail_ns"] = 0
        z.iloc[-1, z.columns.get_loc("tail_ns")] = t.tail_ns
        for i, (key, ns) in enumerate(
            [("wall", "interval_ns"), ("pause", "pause_ns"), ("outside", "outside_ns")]
        ):
            raw = d[ns] + (z.tail_ns if key != "pause" else 0)
            assert raw.sum() == t[key + "_ns"]
            ys = raw.values / 1e9
            yhat = exp[:, i] if i < 2 else exp[:, 0] - exp[:, 1]
            r[key] = t[key + "_ns"] / 1e9
            r[key + "_hat"] = totalpred[i] if i < 2 else totalpred[0] - totalpred[1]
            r[key + "_res"] = r[key] - r[key + "_hat"]
            for suffix, val in [("", ys), ("_hat", yhat), ("_res", ys - yhat)]:
                z[key + suffix] = val
                z[key + suffix + "_cum"] = np.cumsum(val)
                assert abs(r[key + suffix] - val.sum()) < 1e-8
        for suffix in ("", "_hat", "_res"):
            np.testing.assert_allclose(
                z["wall" + suffix],
                z["pause" + suffix] + z["outside" + suffix],
                atol=1e-10,
            )
        dec = int(np.ceil(m / 10))
        blockmed = z.pause.iloc[: m // 20 * 20].values.reshape(-1, 20)
        blockmed = np.median(blockmed, axis=1)
        jump = np.diff(blockmed)
        at = int(np.argmax(abs(jump)))
        r.update(
            first10_med=z.pause.head(dec).median(),
            last10_med=z.pause.tail(dec).median(),
            max_pause=z.pause.max(),
            top5_share=z.pause.nlargest(5).sum() / z.pause.sum(),
            last10_share=z.pause.tail(dec).sum() / z.pause.sum(),
            end_ops=int(d.ops.iat[-1]),
            end_pause=z.pause.iat[-1],
            last_full=z.pause.iat[-2],
            step_before_end=(at + 1) * 20,
            step_s=jump[at],
            positive_steps=int((jump > 0).sum()),
            steps=len(jump),
        )
        for i, idx in enumerate(np.array_split(np.arange(m), 4), 1):
            g = z.iloc[idx]
            blk.append(
                dict(
                    id=name,
                    quartile=i,
                    j0=g.j.min(),
                    j1=g.j.max(),
                    k0=g.K.min(),
                    k1=g.K.max(),
                    med_pause=g.pause.median(),
                    **{
                        k: g[k].sum()
                        for k in [
                            "wall",
                            "pause",
                            "outside",
                            "wall_res",
                            "pause_res",
                            "outside_res",
                        ]
                    },
                )
            )
        out.append(r)
        paths.append(z)
    metrics = pd.DataFrame(out)
    save("sonar_runs", metrics)
    save("quarters", pd.DataFrame(blk))
    save("trace", pd.concat(paths, ignore_index=True))
    d = metrics[metrics.id.str.startswith("long8/l3000000_3000000_8192/")]
    a = d[d.arm == "A2"].sort_values("rep")
    b = d[d.arm == "B"].sort_values("rep")
    assert len(a) == 3
    med = a.median(numeric_only=True)
    assert round(med.wall_res, 2) == 695.93
    pairs = []
    for key in ("wall", "pause", "outside"):
        x = a[key].values
        y = b[key].values
        pairs.append(
            {
                "target": key,
                "A2_minus_B": (x - y).tolist(),
                "pair_median": float(np.median(x - y)),
                "difference_of_medians": float(np.median(x) - np.median(y)),
            }
        )
    # C2.6 B versus D uses the same arm and same repetition, within a CPU.
    q = metrics[metrics.id.str.startswith("I-I-")].copy()
    for arm in ["A2", "B"]:
        z = q[q.arm == arm].pivot(index="rep", columns="case", values="wall")
        pairs.append(
            {
                "target": arm + "_path_B_minus_D",
                "paired": (z.iloc[:, 0] - z.iloc[:, 1]).tolist(),
                "pair_median": float((z.iloc[:, 0] - z.iloc[:, 1]).median()),
                "difference_of_medians": float(
                    z.iloc[:, 0].median() - z.iloc[:, 1].median()
                ),
            }
        )
    write("paired.json", pairs)
    z = (
        metrics.groupby(["case", "arm"], as_index=False)
        .median(numeric_only=True)
        .drop(columns=["rep"])
    )
    save("descriptive_medians", z)
    tab = f[f.id.str.contains("I-I-")].copy()
    tab["code"] = tab.id.str[4]
    sums = (
        tab.groupby(["arm", "code", "id"])[
            [k for k in f if k.endswith("_B") and k not in ["diff_B", "unassigned_B"]]
        ]
        .sum()
        .reset_index()
    )
    assert sums.groupby(["arm", "code"]).logical_B.nunique().eq(1).all()
    table = sums.drop(columns="id").groupby(["arm", "code"]).first()
    save("same_H", table.reset_index())
    compare = []
    for t in read(dest / "runs.csv"):
        if t["group"] == "I" and t["arm"] == "A2" and t["rep"] == "1":
            compare.append(t)
    compare = sorted(compare, key=lambda t: t["case"])
    slope = [
        (int(u["logical_B"]) - int(v["logical_B"])) / (int(u["H"]) - int(v["H"]))
        for u, v in itertools.pairwise(compare[:3])
    ]
    checks = load(dest / "bytes.json")
    counts = sum(c["exact_cuts"] for c in checks)
    v = {
        x: float(med[x])
        for x in med.index
        if x.startswith(("wall", "pause", "outside"))
    }
    write(
        "decision.json",
        {
            "status": "exploratory_reanalysis",
            "base": "30403e875e29d24a6a976928f4a1f3df1707ceb8",
            "plan": "b0ad7cdfc7f9caa3176a7e5ed9fc5cb5dacf0f27",
            "bytes": checks,
            "all_hold": "exact within scope"
            if not sum(t["wrong"] for t in checks)
            else "differences",
            "exact_cuts": counts,
            "mixed": "partial; non-HOLD dynamic state excluded",
            "c26_tolerance_5pct": "unchanged, not established",
            "local_slope_AB_BC": slope,
            "holdout_C2_M3_MAE_B": load(dest / "fit.json")["holdout_B"]["MAE_B"],
            "holdout_formula_MAE_B": 0
            if all(
                x["wrong"] == 0
                for x in checks
                if x["version"] == "C26" and x["arm"] == "B"
            )
            else None,
            "transfer_A2_long8_marginal_medians": v,
            "median_run": a.loc[a.wall == med.wall, "id"].iat[0],
            "observed_partition_checked": True,
            "local_predictions": "additive model allocation only",
            "attribution": "unresolved",
            "sonar_08_to_10": "plan only",
        },
    )


if __name__ == "__main__":
    profile()
