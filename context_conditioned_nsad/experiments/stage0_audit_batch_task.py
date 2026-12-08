"""Stage 0 — Reproducible full-table audit of Alibaba v2018 `batch_task.csv` (~802 MB).

Reads `batch_task.csv` from `stdin` (e.g. `tar -xzO -f batch_task.tar.gz`) and verifies:
  - `(job_name, task_name)` primary-key uniqueness across all 14.3M tasks
  - DAG stage prefix distribution (`M*` Map, `R*` Reduce, `J*` Join, `task_*` non-DAG)
  - `task_type`, `status`, `instance_num`, `plan_cpu`, and `plan_mem` distributions
  - missingness and timestamp anomaly counts (`start_time <= 0`, `end_time <= 0`, `end_time < start_time`).

No NSAD model or anomaly detector is fitted or executed in Stage 0.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import pathlib
import sys


def main() -> None:
    out_path = pathlib.Path(
        sys.argv[1]
        if len(sys.argv) > 1
        else "/home/antigravity/miosync-masa/NSAD/ALIBABA/v2018/batch_task_audit.json"
    )
    rows = 0
    malformed = 0
    status_cnt: Counter[str] = Counter()
    ttype_cnt: Counter[str] = Counter()
    pcpu_top: Counter[str] = Counter()
    pmem_bins: Counter[str] = Counter()
    inum_bins: Counter[str] = Counter()
    dag_prefix: Counter[str] = Counter()
    empty_pcpu = 0
    empty_pmem = 0
    neg_pcpu = 0
    neg_pmem = 0
    gt100_pmem = 0
    zero_start = 0
    zero_end = 0
    end_lt_start = 0
    key_hashes: list[int] = []

    for line in sys.stdin:
        parts = line.rstrip("\r\n").split(",")
        if len(parts) != 9:
            malformed += 1
            continue
        rows += 1
        tname, inum, jname, ttype, st, s_t, e_t, pcpu, pmem = parts
        status_cnt[st] += 1
        ttype_cnt[ttype] += 1

        if not tname:
            dag_prefix["empty"] += 1
        elif tname.startswith("task_"):
            dag_prefix["non_dag_task_"] += 1
        elif tname[0] in ("M", "R", "J"):
            dag_prefix[f"dag_{tname[0]}"] += 1
        else:
            dag_prefix["other"] += 1

        h = int.from_bytes(
            hashlib.blake2b((jname + "\0" + tname).encode("utf-8"), digest_size=8).digest(),
            "little",
        )
        key_hashes.append(h)

        s_i = int(s_t) if s_t else -1
        e_i = int(e_t) if e_t else -1
        if s_i <= 0:
            zero_start += 1
        if e_i <= 0:
            zero_end += 1
        if s_i > 0 and e_i > 0 and e_i < s_i:
            end_lt_start += 1

        if inum:
            iv = int(inum)
            if iv <= 1:
                inum_bins["1"] += 1
            elif iv <= 10:
                inum_bins["2..10"] += 1
            elif iv <= 100:
                inum_bins["11..100"] += 1
            elif iv <= 1000:
                inum_bins["101..1000"] += 1
            else:
                inum_bins[">1000"] += 1
        else:
            inum_bins["empty"] += 1

        if not pcpu:
            empty_pcpu += 1
        else:
            if float(pcpu) < 0:
                neg_pcpu += 1
            pcpu_top[pcpu] += 1

        if not pmem:
            empty_pmem += 1
        else:
            mv = float(pmem)
            if mv < 0:
                neg_pmem += 1
            elif mv > 100:
                gt100_pmem += 1
            if mv <= 0.1:
                pmem_bins["<=0.1"] += 1
            elif mv <= 0.5:
                pmem_bins["(0.1,0.5]"] += 1
            elif mv <= 1.0:
                pmem_bins["(0.5,1.0]"] += 1
            elif mv <= 5.0:
                pmem_bins["(1.0,5.0]"] += 1
            else:
                pmem_bins[">5.0"] += 1

    key_hashes.sort()
    dup_keys = sum(1 for i in range(1, len(key_hashes)) if key_hashes[i] == key_hashes[i - 1])
    out = {
        "rows": rows,
        "malformed": malformed,
        "approx_duplicate_job_task_keys": dup_keys,
        "status_counts": dict(status_cnt),
        "task_type_counts": dict(ttype_cnt),
        "dag_prefix_counts": dict(dag_prefix),
        "instance_num_bins": dict(inum_bins),
        "top_15_plan_cpu": pcpu_top.most_common(15),
        "plan_mem_bins": dict(pmem_bins),
        "empty_plan_cpu": empty_pcpu,
        "empty_plan_mem": empty_pmem,
        "neg_plan_cpu": neg_pcpu,
        "neg_plan_mem": neg_pmem,
        "gt100_plan_mem": gt100_pmem,
        "zero_or_empty_start_time": zero_start,
        "zero_or_empty_end_time": zero_end,
        "end_lt_start": end_lt_start,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
