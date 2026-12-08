"""Stage 0 — Reproducible structural & causal audit of Alibaba v2018 `machine_meta.csv` and `container_meta.csv`.

Records:
  - `machine_meta.csv`: unique machines, hardware homogeneity (`cpu_num`, `mem_size`),
    failure domains (`failure_domain_1`, `failure_domain_2`), status counts & transitions
    (`USING` vs `IMPORT_INSTALLING`), proving absence of online machine-fault records in v2018.
  - `container_meta.csv`: unique containers, machines, `app_du` groups, status transitions
    (`started`, `stopped`, `allocated`, `unknow`), container-to-machine migration count,
    per-machine container placement concurrency (`n_started`, `sum_cpu_request`, `sum_cpu_limit`,
    `sum_mem_size`, `n_distinct_app_du`), and dynamic placement-change frequency per machine.

No NSAD model or anomaly detector is fitted or executed in Stage 0.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import json
import pathlib


def main() -> None:
    base = pathlib.Path("/home/antigravity/miosync-masa/NSAD/ALIBABA/v2018")

    # 1. machine_meta.csv
    mm_rows = 0
    mm_by_m: dict[str, list[tuple[int, str, str, int, float, str]]] = defaultdict(list)
    mm_status: Counter[str] = Counter()
    mm_cfg: Counter[str] = Counter()
    fd1_set: set[str] = set()
    fd2_set: set[str] = set()

    with (base / "machine_meta.csv").open("r", encoding="utf-8") as f:
        for r in csv.reader(f):
            mm_rows += 1
            mid, ts, fd1, fd2, cpu, mem, st = (
                r[0],
                int(r[1]),
                r[2],
                r[3],
                int(r[4]),
                float(r[5]),
                r[6],
            )
            mm_by_m[mid].append((ts, fd1, fd2, cpu, mem, st))
            mm_status[st] += 1
            mm_cfg[f"cpu={cpu},mem={mem:g}"] += 1
            fd1_set.add(fd1)
            fd2_set.add(fd2)

    status_change_machines = []
    non_using_machines = []
    config_change_machines = []
    fd_change_machines = []
    for mid, seq in sorted(mm_by_m.items()):
        seq.sort(key=lambda x: x[0])
        sts = [x[5] for x in seq]
        cfgs = [(x[3], x[4]) for x in seq]
        fds = [(x[1], x[2]) for x in seq]
        if any(s != "USING" for s in sts):
            non_using_machines.append({"machine_id": mid, "statuses": sts})
        if len(set(sts)) > 1:
            status_change_machines.append(mid)
        if len(set(cfgs)) > 1:
            config_change_machines.append(mid)
        if len(set(fds)) > 1:
            fd_change_machines.append(mid)

    mm_summary = {
        "rows": mm_rows,
        "unique_machines": len(mm_by_m),
        "distinct_failure_domain_1": len(fd1_set),
        "distinct_failure_domain_2": len(fd2_set),
        "status_counts": dict(mm_status),
        "hardware_configs": dict(mm_cfg),
        "status_change_machine_count": len(status_change_machines),
        "config_change_machine_count": len(config_change_machines),
        "failure_domain_change_machine_count": len(fd_change_machines),
        "non_using_machines": non_using_machines,
    }

    # 2. container_meta.csv — causal state reconstruction per machine
    cm_rows = 0
    cm_status: Counter[str] = Counter()
    cm_events_by_m: dict[str, list[tuple[int, str, str, str, float, float, float]]] = defaultdict(list)
    c_machines: dict[str, set[str]] = defaultdict(set)
    apps: set[str] = set()

    with (base / "container_meta.csv").open("r", encoding="utf-8") as f:
        for r in csv.reader(f):
            cm_rows += 1
            cid, mid, ts, app, st, creq, clim, mem = (
                r[0],
                r[1],
                int(r[2]),
                r[3],
                r[4],
                float(r[5]),
                float(r[6]),
                float(r[7]),
            )
            cm_status[st] += 1
            apps.add(app)
            c_machines[cid].add(mid)
            cm_events_by_m[mid].append((ts, cid, app, st, creq, clim, mem))

    # Replay causal container placement state per machine
    per_machine_container_profile = {}
    placement_changes_list = []
    peak_cpu_req_list = []
    peak_n_started_list = []

    for mid in sorted(mm_by_m.keys()):
        evs = sorted(cm_events_by_m.get(mid, []), key=lambda x: x[0])
        active: dict[str, tuple[str, float, float, float]] = {}
        n_changes = 0
        prev_sig = (0, 0.0)
        peak_n = 0
        peak_creq = 0.0
        peak_mem = 0.0
        idx = 0
        while idx < len(evs):
            cur_ts = evs[idx][0]
            while idx < len(evs) and evs[idx][0] == cur_ts:
                _, cid, app, st, creq, clim, mem = evs[idx]
                if st == "started":
                    active[cid] = (app, creq, clim, mem)
                else:
                    active.pop(cid, None)
                idx += 1
            cur_n = len(active)
            cur_creq = sum(v[1] for v in active.values())
            cur_mem = sum(v[3] for v in active.values())
            sig = (cur_n, round(cur_creq, 2))
            if cur_ts > 0 and sig != prev_sig:
                n_changes += 1
            prev_sig = sig
            peak_n = max(peak_n, cur_n)
            peak_creq = max(peak_creq, cur_creq)
            peak_mem = max(peak_mem, cur_mem)

        placement_changes_list.append(n_changes)
        peak_cpu_req_list.append(peak_creq)
        peak_n_started_list.append(peak_n)
        per_machine_container_profile[mid] = {
            "event_rows": len(evs),
            "post_t0_placement_changes": n_changes,
            "peak_started_containers": peak_n,
            "peak_cpu_request": round(peak_creq, 2),
            "peak_mem_request_pct": round(peak_mem, 2),
        }

    placement_changes_list.sort()
    peak_cpu_req_list.sort()
    peak_n_started_list.sort()
    nm = len(mm_by_m)

    cm_summary = {
        "rows": cm_rows,
        "unique_containers": len(c_machines),
        "unique_machines_with_containers": len(cm_events_by_m),
        "machines_without_containers": nm - len(cm_events_by_m),
        "orphan_machines_not_in_machine_meta": len(set(cm_events_by_m.keys()) - set(mm_by_m.keys())),
        "migrated_containers_across_machines": sum(1 for s in c_machines.values() if len(s) > 1),
        "unique_app_du": len(apps),
        "status_counts": dict(cm_status),
        "machines_with_post_t0_placement_changes": sum(1 for c in placement_changes_list if c > 0),
        "post_t0_placement_changes_p50_p90_max": [
            placement_changes_list[nm // 2],
            placement_changes_list[int(0.90 * (nm - 1))],
            placement_changes_list[-1],
        ],
        "peak_started_containers_p10_p50_p90_max": [
            peak_n_started_list[int(0.10 * (nm - 1))],
            peak_n_started_list[nm // 2],
            peak_n_started_list[int(0.90 * (nm - 1))],
            peak_n_started_list[-1],
        ],
        "peak_cpu_request_p10_p50_p90_max": [
            peak_cpu_req_list[int(0.10 * (nm - 1))],
            peak_cpu_req_list[nm // 2],
            peak_cpu_req_list[int(0.90 * (nm - 1))],
            peak_cpu_req_list[-1],
        ],
    }

    out = {
        "machine_meta_summary": mm_summary,
        "container_meta_summary": cm_summary,
        "per_machine_container_profile": per_machine_container_profile,
    }
    with (base / "meta_tables_audit.json").open("w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({"machine_meta": mm_summary, "container_meta": cm_summary}, indent=2))


if __name__ == "__main__":
    main()
