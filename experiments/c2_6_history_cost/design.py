"""C2.6 design. Run before measuring. No engine imports."""

from pathlib import Path
import json, random, hashlib, shutil, math, itertools, os

BASE = "99344c979fc6a1c4c0323b82239162b943a922a4"
SEED = 7626001
FAMILIES = ["early", "even", "late", "bursts"]


def case(s, c, n, L, pre, new, D=None):
    M = n // L
    assert L * M == n
    if s == "I":
        pos = {
            "A": range(10),
            "B": range(45, 55),
            "C": range(90, 100),
            "D": [*range(5), *range(95, 100)],
        }[c]
    if s == "III":
        q = math.ceil(M / 4)
        pos = {
            "early": range(q),
            "late": range(M - q, M),
            "even": range(M),
            "bursts": range(0, M, 4),
        }[c]
    add = [0] * M
    if new:
        for j, p in enumerate(pos):
            add[p] = (j + 1) * new // len(pos) - j * new // len(pos)
    k = list(itertools.accumulate(add, initial=pre))[1:]
    d = [D or a + 1 for a in add]
    assert max(d) <= min(L, 2048)
    if s == "I":
        assert (
            sum(k) == {"A": 955100, "B": 505100, "C": 55100, "D": 505100}[c]
            and sum(d) == 10100
        )
    return dict(
        case=f"{s}-{c}-{n}-{L}",
        study=s,
        family=c,
        N=n,
        L=L,
        M=M,
        pre=pre,
        final_K=k[-1],
        H=sum(k),
        D=sum(d),
        Kj=k,
        Dj=d,
        add=add,
    )


def cases():
    x = [case("I", c, 204800, 2048, 1, 10000) for c in "ABCD"]
    x += [
        case("II", str(d), 262144, 2048, 2048, 0, d)
        for d in [1, 16, 128, 512, 1024, 2048]
    ]
    for n, new in [(98304, 3000), (303104, 10000), (999424, 40000)]:
        for L in (1024, 2048, 8192):
            for c in FAMILIES:
                x.append(case("III", c, n, L, 1, new))
    return x


def jobs(x):
    # Within a block, same CPU, cyclic orders, balanced A2-first vs B-first.
    g = random.Random(SEED)
    orders = []
    for study in ["I", "II", "III", "LOG"]:
        for r in range(12 if study in ("I", "II") else 3):
            specs = [u for u in x if u["study"] == study]
            if study == "LOG":
                specs = [x[1]]
            if study == "III":
                g.shuffle(specs)
            else:
                specs = specs[r % len(specs) :] + specs[: r % len(specs)]
            tasks = []
            for i, t in enumerate(specs):
                flip = (r + x.index(t)) % 2
                if study == "LOG":
                    order = [("A2", True), ("A2", False), ("B", False), ("B", True)]
                    if r % 2:
                        order.reverse()
                    if r == 2:
                        order = order[2:] + order[:2]
                else:
                    order = [("A2", True), ("B", True)][:: (1 if flip == 0 else -1)]
                tasks.extend([dict(case=t["case"], arm=a, logged=b) for a, b in order])
            orders.append(dict(group=study, rep=r + 1, tasks=tasks))
    return orders


def estimate(x, order):
    out = {}
    for g in order:
        b = out.setdefault(
            g["group"], dict(arms=0, operations=0, write_B=0, planning_core_s=0)
        )
        for job in g["tasks"]:
            t = next(c for c in x if c["case"] == job["case"])
            a = job["arm"] == "A2"
            m = t["M"]
            n = t["N"]
            w = 196608 * m + (
                18 * t["H"] + 105 * m + 40 * m * (m + 3) if a else 24 * t["D"] + 128 * m
            )
            b["arms"] += 1
            b["operations"] += n
            b["write_B"] += w
            b["planning_core_s"] += math.ceil(
                n * 0.000105
                + m * 0.027
                + (t["H"] * 0.0000009 if a else t["D"] * 0.000003)
                + 2
            )
    return out


if __name__ == "__main__":
    x = cases()
    o = jobs(x)
    plan = dict(
        base=BASE,
        seed=SEED,
        cases=x,
        blocks=o,
        projections=estimate(x, o),
        free_B=shutil.disk_usage(".").free,
    )
    with open("plan.json", "x") as f:
        json.dump(plan, f, indent=1)
    print(plan["projections"], plan["free_B"])
