"""Rank clocks for descriptive alignment and one-step predictions separately."""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from dataset import all6, clocks, new, old
from paths08 import HOLD, REF


def rmse(d):
    return np.sqrt(np.mean(np.square(d)))


def centers(x):
    return (np.cumsum(x) - x / 2) / sum(x)


def shift(y):
    # j is the last cut on the left. Ties go to the earliest.
    m = np.median(np.lib.stride_tricks.sliding_window_view(y, 4), axis=1)
    delta = m[4:] - m[:-4]
    q = np.argmax(abs(delta))
    return (
        int(q) + 4,
        delta[q],
        int(np.sign(delta[q])) if abs(delta[q]) >= 0.2 * np.median(y) else 0,
    )


def base(a):
    return {
        k: a[k] for k in ["origin", "arm", "case", "family", "id", "rep", "N", "L", "M"]
    }


def band(a):
    if a["origin"] == "S08":
        return (
            "new_hold"
            if a["family"] in HOLD
            else "new_reference"
            if a["family"] in REF
            else "new_repeat"
        )
    if a["origin"] == "C26":
        return "archive_" + a["study"]
    return "large_" + a["family"]


def peers(a, all_runs):
    g = [
        r
        for r in all_runs
        if all(a[k] == r[k] for k in ["origin", "N", "L", "study", "arm"])
    ]
    if a["origin"] == "S08" and a["family"] != "repeat":
        return [r for r in g if r["family"] in REF and a["family"] != r["family"]]
    if a["origin"] == "C26":
        return [r for r in g if r["family"] != a["family"]]
    return [r for r in g if a["case"] == r["case"] and a["id"] != r["id"]]


def waveform(a, others):
    # Evaluate all templates at each original target cut. No resampling of the outcome.
    y = a["y"]
    normalized = y / y.mean()
    pos, amp, direction = a["change"]
    groups = [
        [r for r in others if r["case"] == c]
        for c in sorted({r["case"] for r in others})
    ]

    def med(func):
        return np.median(
            [np.median([func(r) for r in group], axis=0) for group in groups], axis=0
        )

    # One vote per reference growth path. Missing/tied direction abstains.
    votes = [np.sign(sum(r["change"][2] for r in group)) for group in groups]
    vote = int(np.sign(sum(votes)))
    common = np.ones(len(y), dtype=bool)
    pending = []
    for clock, x in a["x"].items():
        u = centers(x)

        def interp(r, norm, u=u, clock=clock):
            target = r["y"]
            return np.interp(
                u, centers(r["x"][clock]), target / (target.mean() if norm else 1)
            )

        low = max(centers(r["x"][clock])[0] for r in others)
        hi = min(centers(r["x"][clock])[-1] for r in others)
        common &= (u >= low) & (u <= hi)
        estimate = med(lambda r: interp(r, True))
        raw = med(lambda r: interp(r, False))
        values = []
        if vote:
            for group, major in zip(groups, votes, strict=True):
                if major != vote:
                    continue
                ph = [
                    sum(r["x"][clock][: r["change"][0]]) / sum(r["x"][clock])
                    for r in group
                    if r["change"][2] == vote
                ]
                values.append(np.median(ph))
        cp = None
        if values:
            cp = int(
                np.argmin(
                    abs((np.cumsum(x) / sum(x))[3 : len(y) - 4] - np.median(values))
                )
                + 4
            )
        why = (
            "target_weak"
            if not direction
            else "reference_abstain"
            if not vote
            else "opposite"
            if vote != direction
            else "located"
        )
        ae = abs(pos - cp) if why == "located" else None
        row = dict(
            **base(a),
            band=band(a),
            clock=clock,
            ref_runs=len(others),
            ref_paths=len(groups),
            mean_pause_ms=y.mean(),
            sd_pause_ms=y.std(),
            norm_rmse=rmse(estimate - normalized),
            flat_rmse=rmse(normalized - 1),
            raw_rmse_ms=rmse(raw - y),
            empirical_first=pos,
            shift_ms=amp,
            direction=direction,
            predicted_sign=vote,
            predicted_cut=cp,
            location_status=why,
            location_error=ae,
        )
        for tol in [2, 4, 8]:
            row[f"within_{tol}"] = int(ae is not None and ae <= tol)
        pending.append((row, estimate))
    for row, estimate in pending:
        row.update(
            common_n=common.sum(),
            common_share=common.mean(),
            common_rmse=rmse((estimate - normalized)[common]) if common.any() else None,
        )
    return [v[0] for v in pending]


def features(a, clock, mode):
    x = a["x"][clock]
    return np.column_stack(
        [
            np.ones(len(x) - 1),
            np.cumsum(x)[:-1],
            x[1:] if mode == "scheduled" else x[:-1],
        ]
    )


def fit(train, clock, mode):
    m = []
    y = []
    for a in train:
        wt = 1 / np.sqrt((a["M"] - 1) * sum(r["case"] == a["case"] for r in train))
        m.append(features(a, clock, mode) * wt)
        y.append(a["y"][1:] * wt)
    m = np.vstack(m)
    y = np.hstack(y)
    scale = np.linalg.norm(m, axis=0)
    b, _, rank, s = np.linalg.lstsq(m / scale, y, rcond=None)
    # One fixed cadence in the fresh-only sensitivity. The scaled least
    # squares projection is unique on this support; the coefficients aren't.
    assert rank == 3 or (
        rank == 2 and clock == "N" and {r["L"] for r in train} == {1024}
    )
    return b / scale, s[0] / s[-1] if rank == 3 else None, rank


def predict(a, source, mode, clock, coeff, avg, limits):
    y = a["y"][1:]
    if clock == "mean":
        yhat = np.full_like(y, avg)
    elif clock == "last":
        yhat = a["y"][:-1]
    else:
        z = features(a, clock, mode)
        yhat = z @ coeff
    neg = (yhat < 0).sum()
    diff = yhat.clip(min=0) - y
    return dict(
        **base(a),
        band=band(a),
        train=source,
        mode=mode,
        clock=clock,
        points=len(y),
        negative_predictions=neg,
        mae_ms=abs(diff).mean(),
        rmse_ms=rmse(diff),
        obs_mean_ms=y.mean(),
        obs_sd_ms=y.std(),
        error_sd_ms=diff.std(),
        pred_minus_obs_ms=diff.mean(),
        observed_minus_predicted_sum_s=-diff.sum() / 1000,
        above_train_fraction=(
            np.any(z[:, 1:] > limits, axis=1).mean() if coeff is not None else None
        ),
    )


def estimate(all_runs):
    scores = []
    params = []
    for arm in ("A2", "B"):
        armset = [a for a in all_runs if a["arm"] == arm]
        for source in ["C26", "fresh_reference"]:
            train = [
                a
                for a in armset
                if (
                    a["origin"] == "C26"
                    if source == "C26"
                    else band(a) == "new_reference"
                )
            ]
            cases = sorted({r["case"] for r in train})
            assert len(cases) == (46 if source == "C26" else 3)
            avg = np.mean(
                [
                    np.mean([a["y"][1:].mean() for a in train if a["case"] == name])
                    for name in cases
                ]
            )
            test = [
                a
                for a in armset
                if a["origin"] != "C26"
                and (source == "C26" or band(a) in ("new_hold", "new_repeat"))
            ]
            for mode in ["lag", "scheduled"]:
                used = (
                    (clocks if source == "C26" else all6)
                    if mode == "lag"
                    else clocks[:4]
                )
                for k in [*used, "mean", "last"]:
                    coef = limits = None
                    if k in used:
                        coef, cond, rank = fit(train, k, mode)
                        limits = np.vstack([features(t, k, mode) for t in train])[
                            :, 1:
                        ].max(axis=0)
                        params.append(
                            {
                                "arm": arm,
                                "train": source,
                                "mode": mode,
                                "clock": k,
                                "rank": rank,
                                "condition_scaled": cond,
                                "intercept": coef[0],
                                "cum": coef[1],
                                "increment": coef[2],
                                "upper_x": limits[0],
                                "upper_step": limits[1],
                                "n_cases": len(cases),
                                "n_runs": len(train),
                                "mean_ms": avg,
                            }
                        )
                    for a in test:
                        if k in ("mean", "last") or k in a["x"]:
                            scores.append(
                                predict(a, source, mode, k, coef, avg, limits)
                            )
    return pd.DataFrame(scores), pd.DataFrame(params)


def summarize(frame, keys, fields):
    # A held-out path counts once irrespective of the number of measurements on it.
    per = frame.groupby(keys + ["arm", "case"])[fields].mean().reset_index()
    return per.groupby(keys + ["arm"])[fields].mean().reset_index()


def output(root, name, table):
    table.to_csv(root / (name + ".csv"), index=False, float_format="%.12g")


def compare(root):
    arch = old()
    fresh = new()
    all_runs = arch + fresh
    curves = []
    for a in all_runs:
        a["change"] = shift(a["y"])
        if a["origin"] == "S08":
            t = pd.DataFrame(
                {
                    "id": a["id"],
                    "j": np.arange(1, a["M"] + 1),
                    "p": a["p"],
                    "start_ns": a["start"],
                    "end_ns": a["end"],
                    "pause_ms": a["y"],
                    **a["x"],
                }
            )
            for name, v in a["x"].items():
                t["cumulative_" + name] = np.cumsum(v)
                t["phase_" + name] = centers(v)
            curves.append(t)
    output(root, "fresh_points", pd.concat(curves))
    shape = pd.DataFrame([s for a in all_runs for s in waveform(a, peers(a, all_runs))])
    output(root, "shape", shape)
    fields = [
        "norm_rmse",
        "flat_rmse",
        "raw_rmse_ms",
        "common_rmse",
        "common_share",
        "mean_pause_ms",
        "sd_pause_ms",
    ]
    s = summarize(shape, ["band", "clock"], fields)
    loc = (
        shape.groupby(["band", "clock", "arm"])
        .agg(
            runs=("id", "size"),
            same_direction=("location_error", "count"),
            mean_abs_cuts=("location_error", "mean"),
            within_2=("within_2", "sum"),
            within_4=("within_4", "sum"),
            within_8=("within_8", "sum"),
            weak=("location_status", lambda x: (x == "target_weak").sum()),
            opposite=("location_status", lambda x: (x == "opposite").sum()),
            ref_abstain=("location_status", lambda x: (x == "reference_abstain").sum()),
        )
        .reset_index()
    )
    short = s.merge(loc)
    output(root, "alignment", short)
    scores, params = estimate(all_runs)
    output(root, "forecast", scores)
    output(root, "coefficients", params)
    trials = scores[scores.train == "C26"].copy()
    trials.loc[trials.band == "new_reference", "band"] = "new_hold"
    trials = trials[trials.band == "new_hold"].copy()
    trials["band"] = "new_scale_all5"
    stats = summarize(
        pd.concat([scores, trials]),
        ["band", "train", "mode", "clock"],
        [
            "mae_ms",
            "rmse_ms",
            "pred_minus_obs_ms",
            "observed_minus_predicted_sum_s",
            "error_sd_ms",
            "above_train_fraction",
        ],
    )
    output(root, "errors", stats)
    output(
        root,
        "shape_by_path",
        shape.groupby(["arm", "band", "case", "clock"])[fields].mean().reset_index(),
    )
    # Report all singular or nearly proportional clocks, with each run as a unit.
    rows = []
    for a in all_runs:
        for c, d in itertools.combinations(a["x"], 2):
            x, z = centers(a["x"][c]), centers(a["x"][d])
            rows.append(
                dict(
                    **base(a),
                    left=c,
                    right=d,
                    phase_max=abs(x - z).max(),
                    fraction_r=np.corrcoef(x, z)[0, 1],
                )
            )
    output(root, "collinearity", pd.DataFrame(rows))

    def records(t):
        return json.loads(t.to_json(orient="records", double_precision=12))

    result = {
        "scope": "passive; no private instrumentation",
        "n_archival": len(arch),
        "n_new": len(fresh),
        "n_new_points": sum(r["M"] for r in fresh),
        "logical_bytes": sum(int(r["logical"]) for r in fresh),
        "all_checks_match": True,
        "schema": "N, H, D, bytes, CPU within commit; process covers the whole loop in fresh runs only",
        "shape": records(
            short[short.band == "new_hold"].sort_values(["arm", "norm_rmse"])
        ),
        "transfer": records(
            stats[
                (stats.train == "C26")
                & (stats.band == "new_hold")
                & (stats["mode"] == "lag")
            ].sort_values(["arm", "mae_ms"])
        ),
    }
    (root / "score.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    target = Path(sys.argv[1])
    target.mkdir()
    compare(target)
