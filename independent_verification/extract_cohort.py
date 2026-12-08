"""Independent extraction of raw rows for a machine cohort, straight from the official archives.

Writes, under `--out`, exactly the per-machine files the frozen adapter expects:
    <mid>_usage.csv      machine_usage rows for that machine (9 columns, official order)
    <mid>_intervals.csv  joined batch intervals, 10 columns:
                         machine_id, start_time, end_time, task_type, dag_stage,
                         plan_cpu, plan_mem, instance_num, seq_no, has_explicit_plan
    container_meta.csv   container_meta rows for the cohort (8 columns, official order)

The join is batch_instance x batch_task on (job_name, task_name), taken from the official schema.
Memory is bounded: the distinct join keys are written to disk and de-duplicated with `sort -u`,
never held in a Python set, because batch_instance has 1.35e9 rows cluster-wide.

`end_time` is carried through as the COMPLETION EDGE only; the frozen adapter is what decides
whether it is observable at time t, and it is never read as a future value here.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import tarfile
import time
from typing import Dict, Iterator, List, Set, Tuple

RAW = pathlib.Path("/home/user/alibaba_raw/v2018")


def stream_csv(archive: str, member_hint: str) -> Iterator[str]:
    found = False
    with tarfile.open(RAW / archive, "r|gz") as tf:
        for member in tf:
            if not (member.isfile() and member_hint in member.name):
                continue
            fh = tf.extractfile(member)
            if fh is None:
                continue
            found = True
            for raw in fh:
                yield raw.decode("utf-8", "replace").rstrip("\r\n")
            break
    if not found:
        raise FileNotFoundError(f"no member matching {member_hint!r} in {archive}")


def classify_dag_stage(task_name: str) -> str:
    """A priori DAG stage from `batch_task.task_name`, per the official batch-workload note."""
    if not task_name or task_name.startswith("task_"):
        return "I"
    c0 = task_name[0]
    return c0 if c0 in ("M", "R", "J") else "I"


def extract_usage(mids: Set[str], out: pathlib.Path) -> Dict[str, int]:
    handles = {m: (out / f"{m}_usage.csv").open("w", encoding="utf-8") for m in mids}
    counts = {m: 0 for m in mids}
    rows = 0
    t0 = time.perf_counter()
    try:
        for line in stream_csv("machine_usage.tar.gz", "machine_usage"):
            if not line:
                continue
            i = line.find(",")
            if i <= 0:
                continue
            mid = line[:i]
            if mid not in handles:
                continue
            p = line.split(",")
            if len(p) != 9:
                continue
            handles[mid].write(line + "\n")
            counts[mid] += 1
            rows += 1
    finally:
        for h in handles.values():
            h.close()
    print(f"  usage rows written: {rows:,} ({time.perf_counter() - t0:.0f}s)", flush=True)
    return counts


def extract_container_meta(mids: Set[str], out: pathlib.Path) -> int:
    rows = 0
    with (out / "container_meta.csv").open("w", encoding="utf-8") as fo:
        for line in stream_csv("container_meta.tar.gz", "container_meta"):
            if not line:
                continue
            p = line.split(",")
            if len(p) != 8 or p[1] not in mids:
                continue
            fo.write(line + "\n")
            rows += 1
    print(f"  container_meta rows written: {rows:,}", flush=True)
    return rows


def extract_batch_instance_pass_a(
    mids: Set[str], out: pathlib.Path
) -> Tuple[int, pathlib.Path, pathlib.Path]:
    """Filter batch_instance to the cohort; write raw rows and the join keys, both to disk."""
    raw_p = out / "_bi_raw.csv"
    keys_p = out / "_bi_keys.txt"
    rows = 0
    scanned = 0
    t0 = time.perf_counter()
    with raw_p.open("w", encoding="utf-8") as fr, keys_p.open("w", encoding="utf-8") as fk:
        for line in stream_csv("batch_instance.tar.gz", "batch_instance"):
            scanned += 1
            if scanned % 200_000_000 == 0:
                print(
                    f"    batch_instance: {scanned:,} rows scanned, {rows:,} kept "
                    f"({time.perf_counter() - t0:.0f}s)",
                    flush=True,
                )
            if not line:
                continue
            p = line.split(",")
            if len(p) != 14 or p[7] not in mids:
                continue
            # instance_name, task_name, job_name, task_type, status, start_time, end_time,
            # machine_id, seq_no, total_seq_no, cpu_avg, cpu_max, mem_avg, mem_max
            fr.write(
                f"{p[7]},{p[5]},{p[6]},{p[3]},{p[1]},{p[2]},{p[8]}\n"
            )  # mid,start,end,task_type,task_name,job_name,seq_no
            fk.write(f"{p[2]}\x01{p[1]}\n")
            rows += 1
    print(
        f"  batch_instance: {scanned:,} scanned, {rows:,} kept "
        f"({time.perf_counter() - t0:.0f}s)",
        flush=True,
    )
    uniq_p = out / "_bi_keys_uniq.txt"
    subprocess.run(
        ["sort", "-u", "-S", "2G", "-T", str(out), "-o", str(uniq_p), str(keys_p)],
        check=True,
    )
    keys_p.unlink()
    n_keys = sum(1 for _ in uniq_p.open("r", encoding="utf-8"))
    print(f"  distinct (job_name, task_name) keys: {n_keys:,}", flush=True)
    return rows, raw_p, uniq_p


def extract_batch_task(uniq_p: pathlib.Path, out: pathlib.Path) -> Dict[str, Tuple]:
    """Load only the batch_task rows whose (job_name, task_name) the cohort actually uses."""
    wanted: Set[str] = set()
    with uniq_p.open("r", encoding="utf-8") as f:
        for line in f:
            wanted.add(line.rstrip("\n"))
    print(f"  batch_task join keys to match: {len(wanted):,}", flush=True)
    lookup: Dict[str, Tuple[int, float, float, str]] = {}
    scanned = 0
    for line in stream_csv("batch_task.tar.gz", "batch_task"):
        scanned += 1
        if not line:
            continue
        p = line.split(",")
        if len(p) != 9:
            continue
        # task_name, instance_num, job_name, task_type, status, start_time, end_time,
        # plan_cpu, plan_mem
        k = f"{p[2]}\x01{p[0]}"
        if k not in wanted:
            continue
        try:
            inum = int(p[1])
        except ValueError:
            inum = 0
        try:
            pcpu = float(p[7]) if p[7] else 0.0
        except ValueError:
            pcpu = 0.0
        try:
            pmem = float(p[8]) if p[8] else 0.0
        except ValueError:
            pmem = 0.0
        lookup[k] = (inum, pcpu, pmem, p[3])
    print(f"  batch_task: {scanned:,} scanned, {len(lookup):,} matched", flush=True)
    return lookup


def join_intervals(
    mids: Set[str], raw_p: pathlib.Path, lookup: Dict[str, Tuple], out: pathlib.Path
) -> Dict[str, int]:
    handles = {m: (out / f"{m}_intervals.csv").open("w", encoding="utf-8") for m in mids}
    counts = {m: 0 for m in mids}
    unmatched = 0
    try:
        with raw_p.open("r", encoding="utf-8") as f:
            for line in f:
                p = line.rstrip("\n").split(",")
                if len(p) != 7:
                    continue
                mid, s_t, e_t, tt_inst, task_name, job_name, seq = p
                k = f"{job_name}\x01{task_name}"
                hit = lookup.get(k)
                if hit is None:
                    unmatched += 1
                    inum, pcpu, pmem, tt = 0, 0.0, 0.0, (tt_inst or "unk")
                    has_plan = 0
                else:
                    inum, pcpu, pmem, tt = hit
                    has_plan = 1 if (pcpu > 0.0 or pmem > 0.0) else 0
                dag = classify_dag_stage(task_name)
                try:
                    s_i = int(s_t)
                except ValueError:
                    continue
                try:
                    e_i = int(e_t)
                except ValueError:
                    e_i = 0
                handles[mid].write(
                    f"{mid},{s_i},{e_i},{tt or 'unk'},{dag},{pcpu:g},{pmem:g},"
                    f"{inum},{seq or 0},{has_plan}\n"
                )
                counts[mid] += 1
    finally:
        for h in handles.values():
            h.close()
    print(
        f"  intervals written: {sum(counts.values()):,} "
        f"(batch_task-unmatched: {unmatched:,})",
        flush=True,
    )
    return counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort-json", required=True)
    ap.add_argument("--cohort-key", default="new_confirmation_cohort_36")
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-batch", action="store_true")
    ap.add_argument("--only-batch", action="store_true")
    a = ap.parse_args()

    with open(a.cohort_json, "r", encoding="utf-8") as f:
        mids = set(json.load(f)[a.cohort_key])
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"cohort: {len(mids)} machines -> {out}", flush=True)

    t0 = time.perf_counter()
    u_counts: Dict[str, int] = {m: 0 for m in mids}
    c_rows = 0
    if not a.only_batch:
        print("[1/4] machine_usage", flush=True)
        u_counts = extract_usage(mids, out)
        print("[2/4] container_meta", flush=True)
        c_rows = extract_container_meta(mids, out)
    i_counts: Dict[str, int] = {m: 0 for m in mids}
    if not a.skip_batch:
        print("[3/4] batch_instance (21.2 GB, single streaming pass)", flush=True)
        _n, raw_p, uniq_p = extract_batch_instance_pass_a(mids, out)
        print("[4/4] batch_task join", flush=True)
        lookup = extract_batch_task(uniq_p, out)
        i_counts = join_intervals(mids, raw_p, lookup, out)
        raw_p.unlink()
        uniq_p.unlink()

    manifest = {
        "cohort_machines": sorted(mids),
        "usage_rows_per_machine": u_counts,
        "interval_rows_per_machine": i_counts,
        "container_meta_rows": c_rows,
        "wall_clock_seconds": round(time.perf_counter() - t0, 1),
    }
    mf = out / ("extraction_manifest_batch.json" if a.only_batch else "extraction_manifest.json")
    with mf.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps({k: manifest[k] for k in ("container_meta_rows", "wall_clock_seconds")}))


if __name__ == "__main__":
    main()
