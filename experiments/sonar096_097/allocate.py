import random, math, sys
from common import *
from statistics import median
from itertools import product
from pathlib import Path


def delays():
    ph = rows("../sonar095/results/AD_phases.csv")
    g = [
        [
            float(v["W"])
            for v in ph
            if v["phase"] == "inside"
            and int(v["j"]) == i
            and v["label"] in ["P2a", "P2b", "P3", "P4"]
        ]
        for i in range(1, 124)
    ]
    return [round(median(z) * 1e9) for z in g]


def plan96(stage):
    pilot = stage == "cal96"
    seed = 769601 if pilot else 769602
    rng = random.Random(seed)
    meds = delays()
    if pilot:
        order = [[("P3", 0, 1, 1), ("P3", 1, 1, 1), ("P3", 2, 1, 1), ("P4", 2, 1, 1)]]
        for u in (0, 1, 1, 0):
            order[0].extend([("N", 0, u, u), ("N", 0, 1 - u, 1 - u)])
    else:
        # Stratified Latin assignment. Each phase x load appears once in each third of a block over three blocks.
        ids = list(product(["P3", "P4", "N"], range(3)))
        rng.shuffle(ids)
        order = []
        for k in range(3):
            a = []
            for l in range(3):
                w = (l - k) % 3
                z = ids[3 * w : 3 * w + 3]
                rng.shuffle(z)
                a.extend([(*v, 1, 1) for v in z])
            order.append(a)
    out = []
    for b, seq in enumerate(order, 1):
        n = 8 if pilot else 123
        draw = [round(t * rng.uniform(0.50, 1.50)) for t in meds[:n]]
        for dest, phase, c, m in seq:
            idx = len(out) + 1
            out.append(
                dict(
                    id=f"{stage}-{idx:03}",
                    block=b,
                    order=idx,
                    label=dest,
                    phase=phase,
                    delay=draw if phase == 2 else [0] * n,
                    measure=bool(m),
                    capture=bool(c),
                    seed=seed,
                )
            )
    return out


if __name__ == "__main__":
    step = sys.argv[1]
    orders = plan96(step)
    put(step + ".json", orders)
    if step == "test96":
        s = stdev(
            float(r["P3-P4"])
            for r in rows("../sonar095/results/blocks.csv")
            if r["metric"] == "outside_W"
        )
        put(
            "budget96.json",
            dict(
                sd=s,
                assumed_sd=s * math.sqrt(2),
                minimum_s=8,
                blocks=3,
                need=math.ceil((2.802 * s * math.sqrt(2) / 8) ** 2),
                B=45 * 1086400579,
            ),
        )
