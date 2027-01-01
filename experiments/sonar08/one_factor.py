"""SONAR-09. Only the destination changes. Public commit endpoints only."""

import csv
import gc
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from time import perf_counter_ns as wall
from time import process_time_ns as cpu

import observe as obs
from calibrate import PIN, TARGETS, assess, preflight
from measure import mkops, signature, warm
from verify import receipt

folder = Path("contrast")
casefile = Path("../c2_5_checkpoint_crossover/kit/large8.json")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def contract():
    with Path("../c2_7a_sonar07/results/focus_cuts.csv").open() as f:
        ref = [
            (int(r["p"]), int(r["pred_B"]))
            for r in csv.DictReader(f)
            if r["id"] == "large8/l1000000_1000000_8192/01-A2"
        ]
    assert len(ref) == 123 and sum(b for _, b in ref) == 1086400579
    return ref


def run(b, rep, medium, order):
    spec = json.loads(casefile.read_bytes())[0]
    assert (
        spec["n"] == spec["k"] == 1000000 and spec["bop"] == 8192 and not spec["detail"]
    )
    print(time.strftime("%T"), rep, medium, "start", flush=True)
    ref = contract()
    warm(b)
    ops = mkops(spec)
    cuts = [p for p, _ in ref]
    assert cuts == list(range(8192, 1000001, 8192)) + [1000000]
    assert (
        signature(cuts)
        == "1295518fb11a5331ac9bfd6be4eb348aa3fcf7c9cdf10fe6d101351842031c55"
    )
    h = hashlib.sha256()
    for op in ops:
        h.update(obs.frame_bytes(op.wire()))
    assert (
        h.hexdigest()
        == "37ebe024ef42dbb8497c3aae8a8194d43a7bec4d9d0179284e7dc6a935cd46ea"
    )
    with tempfile.TemporaryDirectory(dir=TARGETS[medium]) as tmp:
        path = Path(tmp) / "head"
        a = obs.A(path, b)
        assert a.detail is None and a.hook is None
        a.recording = True
        a.events = []
        gc.collect()
        limit = 8192
        start = time.time_ns()
        a.c0 = cpu()
        a.t0 = wall()
        for i, op in enumerate(ops):
            a.apply(i, op)
            if i + 1 == limit:
                a.commit()
                limit += 8192
        if a.q != a.p:
            a.commit()
        end = wall() - a.t0
        spent = cpu() - a.c0
        arr = a.events
        assert a.p == a.q == 1000000 and len(arr) == 123
        assert [(r[0], r[4] + 105 + 80 * j) for j, r in enumerate(arr, 1)] == ref
        assert all(r[5] == r[0] for r in arr) and path.stat().st_size == ref[-1][1]

        def check(z):
            assert z.p == z.q == 1000000
            counts, state = obs.oracle_state(z.engine)
            assert z.engine.op_counts[obs.HOLD] == len(counts) == 1000000
            assert all(counts[o.tag] == 1 for o in ops)
            return [
                obs.digest(obs.decoded(state, "final", "A2")),
                hashlib.sha256(z.logs).hexdigest(),
                z.binding.hex(),
                obs.digest(ahead(z)),
            ]

        def ahead(z):
            return z.apply(z.p, obs.step("IDLE"))

        for log, l, r in zip(
            obs.REC.iter_unpack(a.logs), [0] + cuts[:-1], cuts, strict=True
        ):
            assert log[:3] == (l, r, receipt(a.binding, l, ops[l:r]))
        v = check(a)
        z = obs.Outer(path, b, restore=True)
        assert check(z) == v
    data = dict(
        rep=rep,
        medium=medium,
        order=order,
        start_utc_ns=start,
        input_sha=h.hexdigest(),
        checks=v,
        wall_ns=end,
        cpu_ns=spent,
        columns=obs.POINTS,
        points=arr,
    )
    obs.emit(folder / "runs" / f"{rep}-{medium}.json", data)
    print(time.strftime("%T"), rep, medium, "verified", round(end / 1e9, 3), flush=True)


def main():
    cfg = json.loads((folder / "calibration.json").read_bytes())
    assert cfg["sha"] == sha(Path("calibrate.py")) and cfg["pin"] == PIN
    assert cfg["eligible"] and assess(cfg["total_ns"])["eligible"]
    assert cfg["core"] == preflight()
    assert (
        sha(Path("observe.py"))
        == json.loads(Path("passive/config.json").read_bytes())["runner"]
    )
    (folder / "runs").mkdir()
    jobs = [
        (r, m)
        for r in (1, 2, 3)
        for m in (["overlay", "tmpfs"] if r != 2 else ["tmpfs", "overlay"])
    ]
    obs.emit(
        folder / "design.json",
        dict(sha=sha(Path(__file__)), core=cfg["core"], jobs=jobs, precommit=PIN),
    )
    b = obs.bundle()
    assert len(os.listdir("/proc/self/task")) == 1
    identity = None
    for order, (rep, m) in enumerate(jobs):
        assert preflight() == cfg["core"]
        obs.wait([obs.fork(run, b, rep, m, order)])
        r = json.loads((folder / "runs" / f"{rep}-{m}.json").read_bytes())
        if identity is None:
            identity = r["checks"]
        assert identity == r["checks"]
    print("3 matched pairs")


if __name__ == "__main__":
    main()
