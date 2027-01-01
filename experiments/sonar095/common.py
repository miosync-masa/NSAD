"""SONAR-09.5 experiment specification and tables. No instrumented payload access."""

import csv
import hashlib
import json
from itertools import accumulate
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

BASE = "ac83c204a1f4da250344fcc1c5e009b46349bd07"
PRED = "5a57dd618032abd2615d9f2b54ddc157c81a939d"
PRE = Path("../sonar08")
SEED = 7609501
AD = ["P0", "P1", "P2a", "P2b", "P3", "P4"]
FIT = ["early", "even", "late"]
SEEN = ["middle"]
NEW = ["bow", "twin", "fall"]
PATHS = FIT + SEEN + NEW
ARMS = ["A2", "B"]


def load(p):
    return json.loads(Path(p).read_bytes())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def put(p, o):
    with Path(p).open("x") as f:
        json.dump(o, f, ensure_ascii=False, allow_nan=False, indent=1)
        f.write("\n")


def rows(p):
    with Path(p).open() as f:
        return list(csv.DictReader(f))


def save(p, a):
    with Path(p).open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(a[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(a)


def ci(a):
    from scipy.stats import t

    s = stdev(a)
    half = t.ppf(0.975, len(a) - 1) * s / sqrt(len(a))
    return {
        "n": len(a),
        "mean": mean(a),
        "sd": s,
        "low": float(mean(a) - half),
        "high": float(mean(a) + half),
        "wins": sum(int(v > 0) for v in a),
    }


def status(c):
    return "positive" if c["low"] > 0 else "opposite" if c["high"] < 0 else "unresolved"


def case(name):
    assert name in PATHS
    add = [
        {
            "early": 512 * (j <= 16),
            "even": 128,
            "late": 512 * (j > 48),
            "middle": 512 * (24 < j <= 40),
            "fall": 258 - 4 * j,
            "twin": 512 * (9 <= j <= 16 or 49 <= j <= 56),
            "bow": 8 * min(j - 1, 64 - j) + 4,
        }[name]
        for j in range(1, 65)
    ]
    assert sum(add) == 8192 and max(add) <= 512
    return {
        "study": "095",
        "family": name,
        "pre": 1,
        "L": 1024,
        "N": 65536,
        "M": 64,
        "add": add,
        "Kj": [v + 1 for v in accumulate(add)],
        "Dj": [x + 1 for x in add],
    }


def schedule():
    g = [
        r
        for r in rows(PRE / "media/endpoints.csv")
        if r["pair"] == "1" and r["medium"] == "overlay"
    ]
    a = []
    for j, r in enumerate(g, 1):
        n = int(r["logical_B"])
        a.append(
            dict(
                j=j,
                p=int(r["p"]),
                head=73,
                receipts=80 * j,
                v2=n - 105 - 80 * j,
                trailer=32,
                bytes=n,
            )
        )
    assert len(a) == 123 and sum(x["bytes"] for x in a) == 1086400579
    return a
