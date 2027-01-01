"""Reproducible C1 experiments. One fresh child process and database per measurement."""

import argparse
import array
import csv
import json
import os
import platform
import resource
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import tracemalloc
from collections import Counter
from pathlib import Path
from time import perf_counter_ns as clock

from ledger import REFERENCE_BYTES, Ledger, Limits

DISTRIBUTIONS = ("one", "cycle", "unique", "skew", "unicode")
BATCHES = (64, 256, 1024, 4096)


def tag_for(i, dist):
    if dist == "one":
        i = 0
    elif dist == "cycle":
        i %= 100
    elif dist == "skew":
        i = i % 16 if i % 5 else 16 + i // 5
    elif dist == "unicode":
        return "運転⚙️Δ" * 16 + f"/{i:08d}"
    return f"tag-{i:08d}"


def rss():
    if sys.platform == "linux":
        return int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf(
            "SC_PAGE_SIZE"
        )
    # On macOS report only peak RSS, queried separately.
    return None


def high_water():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )


def io():
    try:
        fields = dict(s.split() for s in Path("/proc/self/io").read_text().splitlines())
        return int(fields["write_bytes:"])
    except (OSError, KeyError):
        return None


def size(path):
    return path.stat().st_size if path.is_file() else 0


def quantile(values, p):
    # Nearest rank
    import math

    return values[math.ceil(p * len(values)) - 1] / 1e6


def median_us(call, n):
    times = []
    for _ in range(n):
        start = clock()
        result = call()
        times.append(clock() - start)
        del result
    return statistics.median(times) / 1000


class Measured(Ledger):
    def commit(self, reason="explicit"):
        if self.p == self.q:
            return super().commit(reason)
        peak = max(self.peak, self.used)
        keys = max(self.keys, len(self.delta))
        if self.profile:
            self.outside_peak = max(
                self.outside_peak, tracemalloc.get_traced_memory()[1]
            )
            tracemalloc.reset_peak()
            before = tracemalloc.get_traced_memory()[0]
        start = clock()
        pos = super().commit(reason)
        elapsed = clock() - start
        if self.profile:
            _live, top = tracemalloc.get_traced_memory()
            self.transient = max(self.transient, top - before)
            self.py_peak = max(self.py_peak, top, self.outside_peak)
        self.peak, self.keys = peak, keys
        self.reasons[reason] += 1
        self.latencies.write(elapsed.to_bytes(8, sys.byteorder))
        return pos


def run(directory, label, mode, rows, dist, batch, nkeys, cap, state, cache, profile):
    path = directory / "bench.sqlite"
    wal = directory / "bench.sqlite-wal"
    latency = directory / "times.bin"
    opts = {
        "mode": mode,
        "limits": Limits(batch, nkeys, cap),
        "size": state,
        "cache": cache,
    }
    out = {
        "series": label,
        "mode": mode,
        "rows": rows,
        "distribution": dist,
        "batch": batch if mode != "R0" else "",
        "keys_limit": nkeys if mode != "R0" else "",
        "byte_limit": cap if mode != "R0" else "",
        "state_B": state if mode == "R3" else 0,
        "cache_KiB": cache if mode != "R0" else "",
        "traced": int(profile),
        "rss_initial_B": rss(),
    }
    if profile:
        tracemalloc.start()
    t = clock()
    if mode == "R0":
        counts = {}
    else:
        db = Measured(path, create=True, **opts)
        db.peak = db.keys = db.transient = db.py_peak = db.outside_peak = 0
        db.reasons = Counter()
        db.profile = profile
        db.latencies = latency.open("wb")
    out["init_ms"] = (clock() - t) / 1e6
    if mode != "R0":
        for pragma in (
            "journal_mode",
            "synchronous",
            "fullfsync",
            "page_size",
            "cache_size",
            "mmap_size",
            "wal_autocheckpoint",
        ):
            out[pragma] = db.db.execute("PRAGMA " + pragma).fetchone()[0]
        if db.db.execute("PRAGMA fullfsync").fetchone()[0] != 1:
            raise RuntimeError("fullfsync setting")
    b0 = io()
    t = clock()
    if mode == "R0":
        for i in range(rows):
            tag = tag_for(i, dist)
            counts[tag] = counts.get(tag, 0) + 1
    else:
        for i in range(rows):
            db.apply(i, "hold", tag_for(i, dist))
        db.commit()
    seconds = (clock() - t) / 1e9
    out.update(
        seconds=seconds, us_per_row=seconds * 1e6 / rows, rows_per_s=rows / seconds
    )
    if profile:
        live, top = tracemalloc.get_traced_memory()
        out.update(
            python_end_B=live, python_peak_B=max(top, 0 if mode == "R0" else db.py_peak)
        )
        if mode != "R0":
            out["commit_tmp_peak_B"] = db.transient
        tracemalloc.stop()
    out.update(rss_end_B=rss(), rss_peak_B=high_water())
    if mode != "R0":
        out.update(
            delta_peak_B=db.peak,
            delta_keys_peak=db.keys,
            by_keys=db.reasons["keys"],
            by_bytes=db.reasons["before_bytes"] + db.reasons["bytes"],
            by_ops=db.reasons["operations"],
            by_end=db.reasons["explicit"],
            main_B=size(path),
            wal_B=size(wal),
            journal_B=size(directory / "bench.sqlite-journal"),
        )
        t = clock()
        checkpoint = db.db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        out["truncate_ms"] = (clock() - t) / 1e6
        if checkpoint[0] or size(wal):
            raise RuntimeError("checkpoint busy")
        b1 = io()
        if b0 is not None and b1 is not None:
            out["process_write_B"] = b1 - b0
        db.latencies.close()
        raw = array.array("Q")
        raw.frombytes(latency.read_bytes())
        ordered = sorted(raw)
        out.update(
            db_final_B=size(path),
            commits=len(raw),
            pause_s=sum(raw) / 1e9,
            commit_p50_ms=quantile(ordered, 0.5),
            commit_p95_ms=quantile(ordered, 0.95),
            commit_p99_ms=quantile(ordered, 0.99),
            commit_max_ms=ordered[-1] / 1e6,
        )
        if mode == "R3":
            db.close()
            t = clock()
            db = Ledger(path, create=False, **opts)
            out["reopen_ms"] = (clock() - t) / 1e6
            if db.light() != (rows, rows, rows, 0, 0):
                raise RuntimeError("reopen")
    target = tag_for(0, dist)
    out["light_us"] = median_us(
        db.light if mode != "R0" else lambda: (rows, rows, len(counts)), 101
    )
    out["point_us"] = median_us(
        (lambda: db.query(target)) if mode != "R0" else lambda: counts[target], 101
    )
    t = clock()
    all_counts = db.query() if mode != "R0" else counts.copy()
    out["full_ms"] = (clock() - t) / 1e6
    out["all_peak_B"] = high_water()
    out["distinct"] = len(all_counts)
    if mode != "R0":
        db.close()
    # Outside the measurements. Check counts and first-seen order, not just totals.
    expected = Counter(tag_for(i, dist) for i in range(rows))
    if all_counts != expected or any(
        a != b for a, b in zip(all_counts, expected, strict=True)
    ):
        raise RuntimeError("history mismatch")
    out["exact"] = 1
    return out


def cases(plan):
    def case(
        label,
        mode,
        rows,
        d,
        b=1024,
        k=2048,
        cap=262144,
        s=REFERENCE_BYTES,
        cache=2048,
        trace=False,
    ):
        return [label, mode, rows, d, b, k, cap, s, cache, trace]

    if plan == "smoke":
        for mode in ("R0", "R1", "R2", "R3"):
            yield case(
                "smoke", mode, 129, "unicode", 1 if mode == "R1" else 64, trace=True
            )
        return
    if plan == "extras":
        for mode in ("R0", "R3"):
            for d in DISTRIBUTIONS:
                yield case("memory", mode, 16384, d, trace=True)
            yield case("memory", mode, 100000, "unique", trace=True)
            yield case("memory", mode, 1000000, "unique", trace=True)
        for cache in (256, 8192):
            yield case("cache", "R3", 100000, "unique", cache=cache)
        for s in (4096, 270088, 1048576):
            yield case("state", "R3", 100000, "unique", s=s)
        for k, cap in ((32, 262144), (2048, 4096), (2048, 16384)):
            yield case("limit", "R3", 16384, "unicode", k=k, cap=cap)
        return
    for n in (16384, 100000, 1000000):
        if plan == "r1":
            if n == 16384:
                for d in DISTRIBUTIONS:
                    yield case("matrix", "R1", n, d, 1)
            continue
        for d in DISTRIBUTIONS:
            if plan == "extended":
                if n > 16384:
                    yield case("matrix", "R1", n, d, 1)
                if n != 1000000:
                    continue
            else:
                yield case("matrix", "R0", n, d)
            for b in BATCHES:
                if (plan == "extended") != (n == 1000000 and b < 1024):
                    continue
                for mode in ("R2", "R3"):
                    yield case("matrix", mode, n, d, b)


def environment(d):
    fs = None
    if sys.platform == "linux":
        fs = subprocess.check_output(
            ["stat", "-f", "-c", "%T", str(d)], text=True
        ).strip()
    elif sys.platform == "darwin":
        # Report only FS type. Never retain paths, device IDs or host names.
        mount = (
            subprocess.check_output(["df", "-P", str(d)], text=True)
            .splitlines()[-1]
            .split()[0]
        )
        for line in subprocess.check_output(["mount"], text=True).splitlines():
            if line.startswith(mount + " on "):
                fs = line.rsplit(" (", 1)[-1].split(",")[0]
    return {
        "os": platform.system(),
        "kernel": platform.release(),
        "arch": platform.machine(),
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
        "filesystem": fs,
        "cpu_count": os.cpu_count(),
        "rss_current": sys.platform == "linux",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "plan", choices=["matrix", "r1", "extras", "extended", "smoke", "child"]
    )
    parser.add_argument("out", type=Path)
    parser.add_argument("spec", nargs="?")
    a = parser.parse_args()
    if a.plan == "child":
        print(json.dumps(run(a.out, *json.loads(a.spec))))
        return
    a.out.mkdir(parents=True, exist_ok=True)
    env = environment(a.out)
    manifest = a.out / "environment.json"
    if manifest.exists() and json.loads(manifest.read_text()) != env:
        raise RuntimeError("mixed environments")
    manifest.write_text(json.dumps(env, indent=2) + "\n")
    with (a.out / (a.plan + ".jsonl")).open("x") as log:
        for spec in cases(a.plan):
            with tempfile.TemporaryDirectory(dir=a.out) as scratch:
                line = subprocess.check_output(
                    [sys.executable, __file__, "child", scratch, json.dumps(spec)],
                    text=True,
                )
            log.write(line)
            log.flush()
            m = json.loads(line)
            print(*spec[:5], round(m["seconds"], 3), flush=True)
    rows = [
        json.loads(s) for s in (a.out / (a.plan + ".jsonl")).read_text().splitlines()
    ]
    fields = dict.fromkeys(k for row in rows for k in row)
    with (a.out / (a.plan + ".csv")).open("x", newline="") as f:
        writer = csv.DictWriter(f, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
