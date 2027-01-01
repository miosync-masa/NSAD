"""Schedules only. No fitting or measurements."""

from itertools import accumulate

REF = ["early", "even", "late"]
HOLD = ["middle", "ramp"]
ALL = REF + HOLD + ["repeat"]


def case(name):
    assert name in ALL
    add = []
    for j in range(1, 65):
        counts = {
            "early": 512 * (j <= 16),
            "late": 512 * (j > 48),
            "middle": 512 * (24 < j <= 40),
            "even": 128,
            "ramp": 4 * j - 2,
            "repeat": 0,
        }
        add.append(counts[name])
    assert sum(add) == (8192 if name != "repeat" else 0)
    return {
        "study": "08",
        "family": name,
        "pre": 1,
        "L": 1024,
        "N": 65536,
        "M": 64,
        "add": add,
        "Kj": [1 + x for x in accumulate(add)],
        "Dj": [1 + x for x in add],
    }


def schedule():
    for i in range(3):
        for n, name in enumerate(ALL[2 * i :] + ALL[: 2 * i]):
            for arm in ["A2", "B"] if (i + n) % 2 == 0 else ["B", "A2"]:
                yield i + 1, name, arm
