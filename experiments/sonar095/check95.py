"""Reconcile the original public media records, all inputs to the comparison and lag indexing."""

from common import *
from predict import old, features
import numpy as np


def check():
    assert __debug__
    # This whitelist contains no private instrument tables.
    checkfiles = dict(
        (name, h)
        for h, name in (
            line.split() for line in (PRE / "SHA256SUMS").read_text().splitlines()
        )
    )
    for name in (
        "media/endpoints.csv",
        "media/runs.csv",
        "tables/fresh_points.csv",
        "observe.py",
        "paths08.py",
    ):
        assert sha(PRE / name) == checkfiles[name]
    oldruns = rows(PRE / "media/runs.csv")
    pts = rows(PRE / "media/endpoints.csv")
    assert len(oldruns) == 6 and len(pts) == 738
    q = {}
    s = schedule()
    assert [x["p"] for x in s] == [*range(8192, 1000001, 8192), 1000000]
    for r in oldruns:
        side = r["medium"]
        i = r["pair"]
        a = [v for v in pts if (v["pair"], v["medium"]) == (i, side)]
        assert len(a) == 123
        assert all(
            (int(x["p"]), int(x["logical_B"])) == (p["p"], p["bytes"])
            for p, x in zip(s, a)
        )
        assert sum(int(x["ops"]) for x in a) == 1000000 and int(a[-1]["ops"]) == 576
        pause = sum((int(x["end_ns"]) - int(x["start_ns"])) * 1e-9 for x in a)
        ot = float(r["loop_s"]) - pause
        assert (
            abs(pause - float(r["pause_s"])) < 2e-8
            and abs(ot - float(r["outside_s"])) < 2e-8
        )
        q[i, side] = ot
    print(
        "Legacy outside O-T seconds",
        [round(q[i, "overlay"] - q[i, "tmpfs"], 6) for i in "123"],
    )
    t = old()[0]
    # Future y cannot be present in the design row for this prediction.
    for col in ["W", "C"]:
        v = t[col].copy()
        for i in [1, 24, 63]:
            w = v.copy()
            w[i:] += 99
            x = features(t, "WC")
            m = features(dict(t, **{col: w}), "WC")
            assert np.array_equal(x[:i], m[:i])
            assert i == 63 or not np.array_equal(x[i], m[i])
    assert (
        sha("prior/frozen.json")
        == "dc1fa44a76f55904842888d3b5af99f762b3268fc09b9672d7d3d745e6a21072"
    )
    assert len(set(tuple(case(p)["add"]) for p in PATHS)) == 7
    assert tuple(4 * j - 2 for j in range(1, 65)) not in {
        tuple(case(p)["add"]) for p in NEW
    }
    print("OK old clocks, lag indexing, distinct schedules")


if __name__ == "__main__":
    check()
