"""Public commit clocks only. No internal detail tables or diagnostic hooks."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from paths08 import case, schedule

here = Path(__file__).resolve().parent
base = here.parent / "c2_7a_sonar07"
prev = here.parent / "c2_6_history_cost"
sys.path.insert(0, str(base))
from profiles import current, forecast
from wire import Predictor


def load(path):
    return json.loads(path.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify():
    for root, names in [
        (
            base,
            [
                "profiles.py",
                "wire.py",
                "schema.json",
                "results/cuts.csv.gz",
                "results/runs.csv",
                "results/focus_cuts.csv",
            ],
        ),
        (prev, ["plan.json", "results/points.csv", "results/trials.csv", "run.py"]),
    ]:
        m = {
            p: h
            for h, p in [
                r.split("  ", 1) for r in (root / "SHA256SUMS").read_text().splitlines()
            ]
        }
        for p in names:
            assert sha(root / p) == m[p], p


clocks = ["N", "H", "D", "bytes", "CPU"]
all6 = clocks + ["process"]


def pack(meta, g):
    g = g.sort_values("j")
    steps = np.arange(len(g)) + 1
    end = g.elapsed_ns.to_numpy()
    pause = g.pause_ns.to_numpy()
    p = g.p.to_numpy()
    k = g.K.to_numpy()
    d = g.D.to_numpy()
    b = g.pred_B.to_numpy()
    assert np.array_equal(g.j, steps)
    assert np.all(end - pause >= np.r_[0, end[:-1]]) and np.all(pause > 0)
    assert end[-1] <= meta["wall_ns"] and p[-1] == meta["N"] + meta["pre"]
    ops = np.diff(p, prepend=meta["pre"])
    assert np.all(ops > 0) and np.all(ops <= meta["L"])
    assert np.array_equal(b, g.logical_B)
    f = {"N": ops, "H": k, "D": d, "bytes": b}
    if "pause_cpu_ns" in g:
        f["CPU"] = g.pause_cpu_ns.to_numpy() / 1e9
        assert f["CPU"].sum() <= meta["cpu_ns"] / 1e9
    if "cpu_end_ns" in g:
        f["process"] = np.diff(g.cpu_end_ns.to_numpy(), prepend=0) / 1e9
        assert (
            np.all(f["process"] >= f["CPU"]) and g.cpu_end_ns.iloc[-1] <= meta["cpu_ns"]
        )
    assert all(min(a) > 0 for a in f.values())
    return dict(
        **meta,
        M=len(p),
        ops=ops,
        x=f,
        y=pause / 1e6,
        start=end - pause,
        end=end,
        p=p,
        logical=b.sum(),
    )


def old():
    verify()
    original = pd.read_csv(
        prev / "results/points.csv",
        usecols=[
            "id",
            "j",
            "p",
            "pause_cpu_ns",
            "pause_ns",
            "K",
            "D",
            "elapsed_ns",
            "logical_B",
        ],
    )
    data = pd.read_csv(
        base / "results/cuts.csv.gz",
        usecols=[
            "version",
            "id",
            "j",
            "p",
            "pause_ns",
            "K",
            "D",
            "elapsed_ns",
            "logical_B",
            "pred_B",
        ],
    )
    t = pd.read_csv(
        prev / "results/trials.csv",
        usecols=["id", "family", "pause_cpu_s", "cpu_s"],
        dtype={"family": str},
    ).set_index("id")
    hist = pd.read_csv(base / "results/runs.csv")
    merged = data[data.version == "C26"].merge(original, validate="one_to_one")
    assert len(merged) == len(original) == 81984
    groups = dict(list(merged.groupby("id")))
    large = dict(
        list(
            data[
                (data.version == "C25") & data.id.str.startswith(("long8/", "large8/"))
            ].groupby("id")
        )
    )
    out = []
    for m in hist.itertuples():
        if m.id in groups and m.group != "LOG":
            g = groups[m.id]
            v = t.loc[m.id]
            family = v.family
            cpu_ns = round(v.cpu_s * 1e9)
            assert abs(g.pause_cpu_ns.sum() - v.pause_cpu_s * 1e9) < 1
        elif m.id in large:
            family = "unique" if m.K == m.N else "repeat"
            cpu_ns = None
            g = large[m.id]
        else:
            continue
        out.append(
            pack(
                {
                    "origin": m.version,
                    "id": m.id,
                    "study": m.group,
                    "case": m.case,
                    "family": family,
                    "rep": m.rep,
                    "arm": m.arm,
                    "N": m.N,
                    "L": m.bop,
                    "pre": m.pre,
                    "wall_ns": m.wall_ns,
                    "cpu_ns": cpu_ns,
                },
                g,
            )
        )
    assert len(out) == 480 and len([a for a in out if a["origin"] == "C26"]) == 456
    return out


def new():
    prefix = here / "passive"
    cfg = load(prefix / "config.json")
    assert cfg["runner"] == sha(here / "observe.py")
    pr = Predictor(base / "schema.json")
    out = []
    check = {}
    for order, (rep, name, arm) in enumerate(schedule()):
        c = case(name)
        path = prefix / f"{name}-{rep}-{arm}.json"
        rec = load(path)
        assert (rec["order"], rec["case"], rec["rep"], rec["arm"]) == (
            order,
            name,
            rep,
            arm,
        )
        ident = (rec["input_sha"], rec["checks"])
        assert check.setdefault(name, ident) == ident
        g = pd.DataFrame(rec["points"], columns=rec["columns"])
        plan = list(forecast(pr, arm, current(c)))
        assert len(g) == len(plan) == 64
        for k in ("p", "K", "D", "pred_B"):
            if k == "p":
                assert g.p.tolist() == [v[k] for v in plan]
            g[k] = [v[k] for v in plan]
        assert np.array_equal(g.distinct, g.K if arm == "A2" else g.D)
        g["j"] = np.arange(1, 65)
        g["logical_B"] = g.payload_B + (
            105 + 80 * (1 + g.j) if arm == "A2" else 128 + g.changed_bytes
        )
        out.append(
            pack(
                {
                    "origin": "S08",
                    "id": path.stem,
                    "study": "fresh",
                    "case": name,
                    "family": name,
                    "rep": rep,
                    "arm": arm,
                    "N": c["N"],
                    "L": c["L"],
                    "pre": 1,
                    "wall_ns": rec["wall_ns"],
                    "cpu_ns": rec["cpu_ns"],
                },
                g,
            )
        )
    return out
