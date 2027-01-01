"""Paired equivalence, series-level fits and leakage-free holdouts."""

import json, itertools
import numpy as np
import pandas as pd
from scipy.stats import t
from collect import out, root, save, plan

F = {
    "M0": ["N"],
    "M1": ["N", "M", "final_K"],
    "M2": ["N", "M", "H"],
    "M3": ["N", "M", "D"],
    "M4": ["N", "M", "H", "D"],
    "M5": ["N", "M", "H", "D", "payload_B"],
}
TARGET = ["wall_s", "pause_s", "logical_B"]
ARM = ["A2", "B"]
COMPARE = [
    "wall_s",
    "pause_s",
    "logical_B",
    "p50_ms",
    "p95_ms",
    "max_ms",
    "pause_cpu_s",
    "cpu_s",
]
DIAG = [
    "K_sd",
    "D_sd",
    "switches",
    "offcpu_s",
    "payload_B",
    "os_write_B",
    "pause_cpu_s",
    "H",
    "D",
    "N",
    "M",
]


def contrast(x, y):
    x, y = np.array(x), np.array(y)
    assert len(x) == len(y) >= 3 and min(x) > 0 and min(y) > 0
    z = np.log(x / y)
    m = z.mean()
    se = z.std(ddof=1) / np.sqrt(len(x))
    r = dict(
        pairs=len(z),
        ratio=np.exp(m),
        med_diff=np.median(x - y),
        left_less=sum(x < y),
        left_more=sum(x > y),
    )
    for level in (90, 95):
        h = t.ppf((1 + level / 100) / 2, len(z) - 1) * se
        r[f"lo{level}"], r[f"hi{level}"] = np.exp(m - h), np.exp(m + h)
    r["direction"] = (
        "greater" if r["lo95"] > 1 else "less" if r["hi95"] < 1 else "unresolved"
    )
    for k in (2, 5, 10):
        margin = k / 100
        r[f"eq{k}"] = r["lo90"] > 1 - margin and r["hi90"] < 1 + margin
        if se > 0 and np.ptp(z) > 0:
            r[f"p{k}"] = max(
                t.sf((m - np.log(1 - margin)) / se, len(z) - 1),
                t.cdf((m - np.log(1 + margin)) / se, len(z) - 1),
            )
        else:
            r[f"p{k}"] = np.nan  # deterministic ratios, no sampling p
    return r


def paired(frame):
    stats = []
    for study, levels in [
        ("I", list("ABCD")),
        ("II", ["1", "16", "128", "512", "1024", "2048"]),
    ]:
        for a in ARM:
            for metric in COMPARE:
                x = frame[(frame.group == study) & (frame.arm == a)].pivot(
                    index="rep", columns="family", values=metric
                )
                assert len(x) == 12 and not x.isna().any().any()
                for left, right in itertools.combinations(levels, 2):
                    stats.append(
                        dict(
                            group=study,
                            arm=a,
                            target=metric,
                            left=left,
                            right=right,
                            **contrast(x[left], x[right]),
                        )
                    )
    save("ratios", pd.DataFrame(stats))
    lg = frame[frame.group == "LOG"].pivot(
        index=["arm", "rep"], columns="logged", values="wall_s"
    )
    q = lg.reset_index()[["arm", "rep"]].copy()
    q["instrumented_s"] = lg[True].values
    q["plain_s"] = lg[False].values
    q["change_pct"] = 100 * (lg[True].values / lg[False].values - 1)
    save("overhead", q)
    return pd.DataFrame(stats)


def collapse(data):
    # One vote per input series; response medians within method.
    base = ["case", "arm", "family"]
    m = data.groupby(base, as_index=False, sort=True).median(numeric_only=True)
    m = m.drop(
        columns=["rep", "core", "order", "utc_start_ns", "logged"], errors="ignore"
    )
    m["trials"] = data.groupby(base, sort=True).size().values
    for c in ["group", "subset"]:
        if c in data:
            m[c] = m["case"].map(data.groupby("case")[c].first())
    assert m.groupby("case").size().eq(2).all()
    for f in F["M4"] + ["final_K"]:
        assert data.groupby("case")[f].nunique().eq(1).all()
    return m


def fit(x, y):
    norm = np.linalg.norm(x, axis=0)
    norm[norm == 0] = 1
    u, _, rank, s = np.linalg.lstsq(x / norm, y, rcond=None)
    return u / norm[:, None], rank, s[0] / s[-1] if s[-1] else np.inf


def fit_all(m):
    rng = np.random.default_rng(plan["seed"])
    n = len(m) // 2
    idx = rng.integers(n, size=(2000, n))
    coefs = []
    diag = []
    cors = []
    for a in ARM:
        sub = m[m.arm == a].sort_values("case")
        y = sub[TARGET].values.astype(float)
        for name, cols in F.items():
            x = sub[cols].values.astype(float)
            b, rank, cond = fit(x, y)
            assert rank == len(cols)
            boot = []
            for ids in idx:
                bc, r, _ = fit(x[ids], y[ids])
                if r == len(cols):
                    boot.append(bc)
            lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
            z = x - x.mean(0)
            z /= np.linalg.norm(z, axis=0)
            for j, col in enumerate(cols):
                rem = np.delete(z, j, axis=1)
                rem = z[:, j] - rem @ np.linalg.lstsq(rem, z[:, j], rcond=None)[0]
                diag.append(
                    dict(
                        arm=a,
                        model=name,
                        feature=col,
                        rank=rank,
                        uncentered_scaled_condition=cond,
                        centered_vif=1 / (rem @ rem),
                    )
                )
                for h, target in enumerate(TARGET):
                    coefs.append(
                        dict(
                            arm=a,
                            model=name,
                            target=target,
                            feature=col,
                            estimate=b[j, h],
                            lo95=lo[j, h],
                            hi95=hi[j, h],
                            full_rank_boot=len(boot),
                            rank_dropped=len(idx) - len(boot),
                        )
                    )
        for one, two in itertools.combinations(
            ["N", "M", "final_K", "H", "D", "payload_B"], 2
        ):
            cors.append(
                dict(arm=a, left=one, right=two, correlation=sub[one].corr(sub[two]))
            )
    save("coefficients", pd.DataFrame(coefs))
    save("collinearity", pd.DataFrame(diag))
    save("correlations", pd.DataFrame(cors))
    return pd.DataFrame(coefs)


def splits(m, old):
    # Input-level holes shared by both arms. No replicate leakage.
    main = (m.group.eq("III") & m.family.eq("bursts")) | (
        m.group.eq("I") & m.family.eq("D")
    )
    yield "primary", "D+bursts", m[~main], m[main]
    for family, other in [
        ("early", "A"),
        ("even", None),
        ("late", "C"),
        ("bursts", "D"),
    ]:
        test = m.group.eq("III") & m.family.eq(family)
        gap = m.group.eq("I") & m.family.eq(other)
        yield "family", family, m[~(test | gap)], m[test]
    for n in sorted(m[m.group == "III"].N.unique()):
        test = m.N.eq(n)
        yield "scale", str(int(n)), m[~test], m[test]
    for subset, d in old.groupby("subset"):
        yield "c25_" + subset, subset, m, d
    yield "fit_only", "all", m, m


def predict(m, old):
    predictions = []
    for trial, fold, train, test in splits(m, old):
        if trial != "fit_only":
            assert not set(train.case) & set(test.case)
        for a in ARM:
            fitset = train[train.arm == a]
            check = test[test.arm == a]
            for name, features in F.items():
                b, r, cond = fit(
                    fitset[features].values.astype(float),
                    fitset[TARGET].values.astype(float),
                )
                assert r == len(features)
                yhat = check[features].values @ b
                for i, (_, row) in enumerate(check.iterrows()):
                    for j, target in enumerate(TARGET):
                        predictions.append(
                            dict(
                                split=trial,
                                fold=fold,
                                train=len(fitset),
                                case=row["case"],
                                family=row["family"],
                                arm=a,
                                model=name,
                                target=target,
                                measured=row[target],
                                predicted=yhat[i, j],
                                residual=row[target] - yhat[i, j],
                            )
                        )
    pred = pd.DataFrame(predictions)
    save("predictions", pred)
    metrics = []
    for (trial, a, name, target), q in pred.groupby(
        ["split", "arm", "model", "target"]
    ):
        y = q.measured.values
        e = q.residual.values
        den = ((y - y.mean()) ** 2).sum()
        metrics.append(
            dict(
                split=trial,
                arm=a,
                model=name,
                target=target,
                cases=len(e),
                MAE=np.mean(abs(e)),
                RMSE=np.sqrt(np.mean(e**2)),
                R2=1 - e @ e / den if den > 0 else np.nan,
                bias=e.mean(),
                negative_predictions=int((q.predicted < 0).sum()),
            )
        )
    metrics = pd.DataFrame(metrics)
    save("metrics", metrics)
    # Winner on paired per-trial differences (rather than difference of two marginal medians).
    return pred, metrics


def winners(p, alltrials):
    paired = alltrials.pivot(index=["case", "pair"], columns="arm", values=TARGET)
    true = (
        (paired.xs("A2", level=1, axis=1) - paired.xs("B", level=1, axis=1))
        .groupby("case")
        .median()
    )
    est = p.pivot(
        index=["split", "fold", "case", "target"],
        columns=["arm", "model"],
        values="predicted",
    )
    deltas = est["A2"] - est["B"]
    cells = deltas.reset_index()
    cells["initial_M2_M3"] = (est["A2"]["M2"] - est["B"]["M3"]).values
    cells["actual"] = [true.loc[r.case, r.target] for r in cells.itertuples()]
    save("advantages", cells)
    rows = []
    for (split, target), q in cells.groupby(["split", "target"]):
        for name in [*F, "initial_M2_M3"]:
            e = q[name] - q.actual
            hits = np.sign(q[name]) == np.sign(q.actual)
            rows.append(
                dict(
                    split=split,
                    target=target,
                    model=name,
                    cases=len(q),
                    correct=hits.sum(),
                    accuracy=hits.mean(),
                    C2_faster=sum(q.actual > 0),
                    A2_faster=sum(q.actual < 0),
                    ties=sum(q.actual == 0),
                    predicted_C2=sum(q[name] > 0),
                    gap_MAE=abs(e).mean(),
                )
            )
    win = pd.DataFrame(rows)
    save("direction", win)
    return win


def residuals(p, m):
    rho = []
    for (s, a, name, target), q in p[
        p.split.isin(["fit_only", "scale", "family", "primary"])
    ].groupby(["split", "arm", "model", "target"]):
        d = q.merge(m, on=["case", "arm", "family"])
        for field in DIAG:
            if d[field].nunique() > 1 and d.residual.nunique() > 1:
                rho.append(
                    dict(
                        split=s,
                        arm=a,
                        model=name,
                        target=target,
                        feature=field,
                        spearman=d[field].rank().corr(d.residual.rank()),
                        n=len(d),
                    )
                )
    save("residual_corr", pd.DataFrame(rho))
    tab = (
        p[p.split.isin(["family", "scale"])]
        .groupby(["split", "family", "arm", "model", "target"])
        .residual.agg(["size", "mean", "median", "min", "max"])
        .reset_index()
    )
    save("residual_family", tab)


def verdict(df, m, ratios, win, metrics):
    def equivalent(sel):
        return {str(k): bool(sel["eq" + str(k)].all()) for k in [2, 5, 10]}

    def to_dict(f):
        return json.loads(f.to_json(orient="records", double_precision=13))

    dec = dict(
        source=plan["base"],
        seed=plan["seed"],
        design_commit="57cea6b68fc7676acfd19625f0a90bc243b38347",
        trials=len(df),
        series=len(m) // 2,
        primary="I-B / I-D",
        alpha_one_sided=0.05,
        margins=[0.02, 0.05, 0.10],
        status="exploratory",
        validation="same state, counts, next output, input, receipt coverage and positions across methods; II d=1 different across inputs by design",
        exclusions="LOG cost controls separate. No missing run.",
        paths={},
        elapsed_wall_s=(
            json.loads((root / "end.json").read_bytes())["utc_end_ns"]
            - json.loads((root / "start.json").read_bytes())["utc_start_ns"]
        )
        / 1e9,
    )
    for a in ARM:
        dec["paths"][a] = {}
        for target in TARGET:
            r = ratios[
                (ratios.group == "I") & (ratios.arm == a) & (ratios.target == target)
            ]
            assert len(r) == 6
            dec["paths"][a][target] = dict(
                all_six=equivalent(r),
                B_D=to_dict(r[(r.left == "B") & (r.right == "D")])[0],
            )
    dec["observed"] = dict(
        logged=int(df.logged.sum()),
        recorded_cuts=int(df.loc[df.logged, "M"].sum()),
        main_pairs=len(df[df.group != "LOG"]) // 2,
        wall_order_C2_equivalent_5pct=dec["paths"]["B"]["wall_s"]["all_six"]["5"],
        study2_16_vs_2048=to_dict(
            ratios[
                (ratios.group == "II")
                & (ratios.left == "16")
                & (ratios.right == "2048")
                & ratios.target.isin(TARGET)
            ]
        ),
        study1_A_vs_C=to_dict(
            ratios[
                (ratios.group == "I")
                & (ratios.left == "A")
                & (ratios.right == "C")
                & ratios.target.isin(TARGET)
            ]
        ),
    )
    dec["direction"] = to_dict(
        win[
            (win.target == "wall_s")
            & win.split.isin(["primary", "scale", "family", "c25_historical"])
        ]
    )
    dec["forecast"] = to_dict(
        metrics[metrics.split.isin(["primary", "scale", "family", "c25_historical"])]
    )
    dec["limitations"] = [
        "M5 uses measured payload and is explanatory only",
        "Power loss and other devices not tested",
        "No production switching or threshold",
    ]
    (out / "decision.json").write_text(
        json.dumps(dec, indent=2, allow_nan=False) + "\n"
    )


def main():
    assert __debug__
    df = pd.read_csv(out / "trials.csv", dtype={"family": str})
    old = pd.read_csv(out / "c25.csv")
    r = paired(df)
    trials = df[df.group != "LOG"]
    m = collapse(trials)
    save("series", m)
    o = collapse(old)
    save("old_series", o)
    fit_all(m)
    p, met = predict(m, o)
    win = winners(p, pd.concat([trials, old], ignore_index=True))
    residuals(p, m)
    verdict(df, m, r, win, met)
    print(len(m) // 2, "new +", len(o) // 2, "historical paths")


if __name__ == "__main__":
    main()
