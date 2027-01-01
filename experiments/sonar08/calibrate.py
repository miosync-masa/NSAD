"""One-shot public endpoint contrast. No checkpoint or engine internals."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from time import perf_counter_ns as now

PIN = "5a57dd618032abd2615d9f2b54ddc157c81a939d"
TARGETS = {"overlay": Path(os.environ["C2_WORK"]), "tmpfs": Path("/dev/shm")}


def preflight():
    assert sys.platform.startswith("linux") and __debug__
    assert (
        hashlib.sha256((TARGETS["overlay"] / "fixture.v2").read_bytes()).hexdigest()
        == "814354a93a16643e2ec5242520665a7c5521c4cc44e2b14032c9c2e6992473aa"
    )
    core = json.loads(Path("passive/config.json").read_text())["core"]
    assert core in os.sched_getaffinity(0)
    os.sched_setaffinity(0, {core})
    assert len({d.stat().st_dev for d in TARGETS.values()}) == 2
    for m, p in TARGETS.items():
        assert (
            subprocess.check_output(
                ["findmnt", "-T", str(p), "-n", "-o", "FSTYPE"], text=True
            ).strip()
            == m
        )
        assert shutil.disk_usage(p).free >= 2**30
    return core


def assess(rows):
    assert len(rows) == 6
    ratio = median(r["tmpfs"] / r["overlay"] for r in rows)
    gain = median(r["overlay"] - r["tmpfs"] for r in rows)
    wins = sum(r["overlay"] > r["tmpfs"] for r in rows)
    return {
        "ratio": ratio,
        "gain_ns": gain,
        "wins": wins,
        "eligible": wins >= 5 and ratio <= 0.80 and gain >= 1000000,
    }


def main():
    folder = Path("contrast")
    folder.mkdir()
    core = preflight()
    assert (
        subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() == PIN
    )
    data = bytes(range(256)) * 65536
    with ExitStack() as stack:
        paths = {
            k: Path(stack.enter_context(tempfile.TemporaryDirectory(dir=d)))
            for k, d in TARGETS.items()
        }
        rows = []

        def run(m):
            base = paths[m]
            st = now()
            with tempfile.NamedTemporaryFile(dir=base, delete=False) as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.replace(f.name, base / "head")
            fd = os.open(base, os.O_DIRECTORY | os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
            elapsed = now() - st
            assert (base / "head").read_bytes() == data
            return elapsed

        warm = {k: run(k) for k in paths}
        for i in range(6):
            rows.append({m: run(m) for m in list(paths)[:: (-1 if i % 2 else 1)]})
    result = dict(
        pin=PIN,
        sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        core=core,
        bytes=len(data),
        warm_ns=warm,
        total_ns=rows,
        **assess(rows),
    )
    (folder / "calibration.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
