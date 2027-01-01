"""Generate the randomized design from the fixed calibration rule."""

import os
import platform
import random
import shutil
import sqlite3
import sys
import time

from common import *


def ad_order(seed, m):
    # randomized Williams rows. Distinct predecessors and distinct column assignments.
    rng = random.Random(seed)
    labels = rng.sample(AD, 6)
    offsets = rng.sample(range(6), m)
    return [[labels[(v + off) % 6] for v in [0, 1, 5, 2, 4, 3]] for off in offsets]


def jobs(study, m):
    result = []

    def add(rep, name, arm, mode=True):
        no = len(result) + 1
        result.append(
            dict(
                study=study,
                block=rep,
                order=no,
                label=name,
                arm=arm,
                measure=mode,
                id=f"{study}-{no:03}-{rep}-{name}-{arm}",
            )
        )

    if study == "E":
        g = random.Random(SEED + 2)
        for i in range(m):
            for path in g.sample(PATHS, len(PATHS)):
                for arm in ARMS[:: (-1 if (i + PATHS.index(path)) % 2 else 1)]:
                    add(i + 1, path, arm)
    else:
        for i, order in enumerate(ad_order(SEED + (study == "pilot"), m)):
            for name in order:
                add(i + 1, name, "A2")
        if study == "pilot":
            for i in range(4):
                for enabled in [False, True] if i in (0, 3) else [True, False]:
                    add(i + 1, "timer", "A2", enabled)
    return result


def env():
    import numpy as np
    import scipy

    return dict(
        base=BASE,
        seed=SEED,
        kernel=platform.release(),
        arch=platform.machine(),
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        sqlite=sqlite3.sqlite_version,
        cpu_max=Path("/sys/fs/cgroup/cpu.max").read_text().strip(),
        memory_max=int(Path("/sys/fs/cgroup/memory.max").read_text()),
        cpus=sorted(os.sched_getaffinity(0)),
        wall_resolution_s=time.get_clock_info("perf_counter").resolution,
        process_resolution_s=time.get_clock_info("process_time").resolution,
        ru_unit="microsecond",
        resources=["RUSAGE_SELF"],
        free_B=[shutil.disk_usage(d).free for d in [os.environ["C2_WORK"], "/dev/shm"]],
        fixture_sha=sha(Path(os.environ["C2_WORK"]) / "fixture.v2"),
        sealed="No separately labelled S10 instrument file in the fixed archive tree. No internal traces opened.",
    )


def budget():
    import math

    pilot = [load(p) for p in sorted(Path("pilot").glob("pilot-*.json"))]
    assert len(pilot) == 26
    gaps = []
    for b in range(1, 4):
        d = {}
        for r in pilot:
            if r["label"] == "timer" or r["block"] != b:
                continue
            points = r["points"]
            d[r["label"]] = (
                r["end"][0]
                - r["start"][0]
                - sum(u["end"][0] - u["start"][0] for u in points)
            ) * 1e-9
        gaps.append(d["P3"] - d["P4"])
    past = [float(r["gain"]) for r in rows("prior/legacy_mae.csv") if r["arm"] == "B"]

    def rule(s, delta, lo, hi):
        need = math.ceil((2.802 * s / delta) ** 2)
        return dict(
            sd=s,
            target=delta,
            normal_approx=need,
            minimum=lo,
            cap=hi,
            selected=max(lo, min(hi, need)),
            precision_limited=need > hi,
        )

    return dict(
        short_differences=gaps,
        AD=rule(stdev(gaps) * 1000000 / 65536, 6, 3, 4),
        E=rule(stdev(past), 0.11, 4, 5),
    )


if __name__ == "__main__":
    if sys.argv[1] == "plan":
        put("environment.json", env())
        save("segments.csv", schedule())
        put("pilot.json", jobs("pilot", 3))
    else:
        b = budget()
        put("sizing.json", b)
        for mode in ["AD", "E"]:
            put(mode + ".json", jobs(mode, b[mode]["selected"]))
        print(b)
