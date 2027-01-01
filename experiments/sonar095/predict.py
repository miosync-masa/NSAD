"""All forecasts for stop j use only earlier stops. Unit ms."""

from collections import defaultdict

import numpy as np

from common import *

MODELS = ["W", "C", "WC", "WR", "last"]


def old():
    runs = defaultdict(list)
    for r in rows(PRE / "tables/fresh_points.csv"):
        w = float(r["pause_ms"])
        c = 1000 * float(r["CPU"])
        runs[r["id"]].append((w, c))
    out = []
    for name, v in runs.items():
        path, i, arm = name.split("-")
        w, c = np.array(v).T
        out.append(dict(id=name, path=path, arm=arm, rep=int(i), W=w, C=c, R=w - c))
    return out


def features(r, m):
    cols = [np.ones(63)]
    for k in m:
        v = r[k][:-1]
        cols.extend([np.cumsum(v), v])
    return np.column_stack(cols)


def fit(train, m):
    x = np.vstack([features(r, m) for r in train])
    y = np.hstack([r["W"][1:] for r in train])
    norm = np.linalg.norm(x, axis=0)
    b, _, rank, s = np.linalg.lstsq(x / norm, y, rcond=None)
    assert rank == x.shape[1]
    return b / norm, int(rank), float(s[0] / s[-1])


def predict(train, test, models, source):
    params = []
    per = []
    pts = []
    for a in ARMS:
        tr = [r for r in train if r["arm"] == a and r["path"] in FIT]
        assert (
            len(set(sum(r["path"] == p for r in tr) for p in FIT)) == 1 and len(tr) > 0
        )
        lines = {}
        for k in models:
            if k == "last":
                continue
            coef, rank, cond = fit(tr, k)
            lines[k] = coef
            loo = [fit([r for r in tr if r["path"] != p], k)[0] for p in FIT]
            params.append(
                dict(
                    source=source,
                    arm=a,
                    model=k,
                    n=len(tr),
                    rank=rank,
                    cond=cond,
                    coef=coef.tolist(),
                    leave_out_path={p: v.tolist() for p, v in zip(FIT, loo)},
                    max_relative_norm_drift=float(
                        max(np.linalg.norm(v - coef) for v in loo)
                        / np.linalg.norm(coef)
                    ),
                )
            )
        for r in test:
            if r["arm"] != a:
                continue
            info = dict(source=source, arm=a, path=r["path"], rep=r["rep"], id=r["id"])
            y = r["W"][1:]
            Y = {
                k: (r["W"][:-1] if k == "last" else features(r, k) @ lines[k])
                for k in models
            }
            err = {k: np.abs(v - y) for k, v in Y.items()}
            d = {k: float(v.mean()) for k, v in err.items()}
            eq = float(abs(Y["WR"] - Y["WC"]).max())
            assert eq < 1e-7
            per.append(
                dict(
                    **info,
                    **d,
                    gain=d["W"] - d["WC"],
                    relative=(d["W"] - d["WC"]) / d["W"],
                    max_equiv_error=eq,
                )
            )
            for j in range(63):
                row = dict(**info, j=j + 2, y_ms=y[j])
                for k in models:
                    row[k] = Y[k][j]
                    row["err_" + k] = err[k][j]
                pts.append(row)
    return params, per, pts


def replay(out):
    out.mkdir()
    rr = old()
    params, per, pts = predict(
        rr, [r for r in rr if r["path"] in ("middle", "ramp")], MODELS, "08"
    )
    for a, target in zip(ARMS, [[5.9606, 5.9445, 5.9345], [3.8429, 3.8541, 3.7445]]):
        q = [r for r in per if r["arm"] == a]
        v = [mean(r[m] for r in q) for m in ["C", "W", "WC"]]
        print(a, v, ci([r["gain"] for r in q]))
        assert all(abs(b - z) < 0.00005 for b, z in zip(target, v))
    put(out / "frozen.json", params)
    save(out / "legacy_mae.csv", per)
    save(out / "legacy_forecast.csv", pts)
    late = []
    for i in range(1, 4):
        a = rows(PRE / "media/endpoints.csv")
        w = [
            [float(r["wall_s"]) for r in a if r["medium"] == m and int(r["pair"]) == i]
            for m in ["overlay", "tmpfs"]
        ]
        for j, d in enumerate(np.split(np.subtract(*w), 3)):
            late.append(
                dict(
                    pair=i,
                    third=j + 1,
                    sum_s=float(d.sum()),
                    median_s=float(np.median(d)),
                    positive=int((d > 0).sum()),
                )
            )
    save(out / "legacy_thirds.csv", late)
    print(late[-1])


if __name__ == "__main__":
    import sys

    replay(Path(sys.argv[1]))
