"""Immutable schedules. Only the collector and independent scorer see the stimulus."""

from common import *
import random
from itertools import accumulate

ARMS97 = ["A2", "B"]
SEEDS = {
    "check97": 769703,
    "meter97": 769707,
    "train97": 769711,
    "cal97": 769723,
    "choose97": 769737,
    "test97": 769751,
}
ORDINARY = ["idle", "notify", "variation"]
LOAD = ["ramp", "shock", "blip"]
NEW97 = ["cross", "ladder", "notch", "stairs"]


def spec(path):
    if path in PATHS:
        return case(path)
    x = {
        "cross": [32, 192, 224, 64] * 16,
        "ladder": [32, 64, 96, 128, 160, 192, 224, 128] * 8,
        "notch": [192] * 16 + [64] * 32 + [192] * 16,
        "stairs": [32] * 16 + [96] * 16 + [160] * 16 + [224] * 16,
    }[path]
    assert sum(x) == 8192 and max(x) <= 512 and len(x) == 64
    return dict(
        study="97",
        family=path,
        N=65536,
        M=64,
        L=1024,
        pre=1,
        add=x,
        Kj=[i + 1 for i in accumulate(x)],
        Dj=[1 + i for i in x],
    )


def pattern(label, g):
    d = [0] * 64
    start = g.randint(11, 28)
    length = g.randint(8, 15)
    climb = g.randint(9, 18)
    peak = g.randint(860, 990)
    if label == "variation":
        for j in range(64):
            d[j] = g.randint(1, 110)
    if label == "blip":
        for j in range(start, start + g.randint(1, 4)):
            d[j] = g.randint(320, 660)
    if label == "ramp":
        for t in range(climb):
            d[start + t] = round(peak * (t + 1) / climb)
        start += climb
    if label in ("ramp", "shock"):
        for t in range(length):
            d[start + t] = peak
    return d


def schedule97(stage):
    g = random.Random(SEEDS[stage])
    groups = []
    if stage == "meter97":
        return [
            dict(
                id=f"meter97-{i + 1:03d}",
                block=i // 4 + 1,
                arm=a,
                path="even",
                label="notify",
                duty=[0] * 64,
                seed=SEEDS[stage],
                instrument=bool(v),
            )
            for i, (a, v) in enumerate(
                [
                    ("B", 0),
                    ("B", 1),
                    ("A2", 1),
                    ("A2", 0),
                    ("A2", 0),
                    ("A2", 1),
                    ("B", 1),
                    ("B", 0),
                ]
            )
        ]
    if stage == "check97":
        groups = [("even", ["notify", "ramp"])]
    if stage == "train97":
        groups = [(p, ["notify"]) for p in FIT + SEEN]
    if stage == "cal97":
        groups = [(p, [ORDINARY[j % 3]]) for j, p in enumerate((FIT + SEEN) * 4)]
    if stage == "choose97":
        groups = [(p, LOAD) for p in ("early", "middle")]
    if stage == "test97":
        groups = [(p, ORDINARY + LOAD) for _ in range(2) for p in g.sample(NEW97, 4)]
    out = []
    for b, (path, labels) in enumerate(groups, 1):
        signals = {k: pattern(k, g) for k in labels}
        order = [(k, a) for k in labels for a in ARMS97]
        g.shuffle(order)
        for k, a in order:
            out.append(
                dict(
                    id=stage + "-%03d" % (len(out) + 1),
                    block=b,
                    path=path,
                    arm=a,
                    label=k,
                    duty=signals[k],
                    seed=SEEDS[stage],
                )
            )
    return out


if __name__ == "__main__":
    import sys

    for k in sys.argv[1:]:
        put(k + ".json", schedule97(k))
