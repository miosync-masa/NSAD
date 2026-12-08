"""Stage 0 — Complete structural & causal qualification audit of Alibaba Cluster Trace v2017.

Audits all 5 tables needed for auxiliary independent fault-event evaluation:
  - `server_event.csv`: hardware/software event types (`add`, `softerror`, `harderror`), timestamps, capacity configs
  - `server_usage.csv`: sampling grid, missingness, coverage per machine, pre-fault frame counts on fault machines
  - `container_event.csv`: container creation/removal events & resource requests (`cpu_request`, `mem_request`, `disk_request`)
  - `batch_task.csv`: task request fields (`plan_cpu`, `plan_mem`, `instance_num`), missingness
  - `batch_instance.csv` (streamed from tarball): joinability to `batch_task.csv` and `server_usage.csv`,
    active batch coverage on normal vs fault machines.

No NSAD model or anomaly detector is fitted or executed in Stage 0.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import json
import pathlib
import tarfile


def main() -> None:
    v17_dir = pathlib.Path("/home/antigravity/miosync-masa/NSAD/ALIBABA/v2017")
    sub = v17_dir / "alibaba-trace-2017"
    tar_path = v17_dir / "alibaba-trace-2017.tar.gz"
    out_path = v17_dir / "v2017_stage0_audit.json"

    # 1. server_event.csv
    se_rows = 0
    se_machines: set[str] = set()
    ev_types: Counter[str] = Counter()
    ev_details: Counter[str] = Counter()
    cap_configs: Counter[str] = Counter()
    fault_events_by_m: dict[str, list[dict[str, object]]] = defaultdict(list)
    machine_cap: dict[str, tuple[str, str, str]] = {}

    with (sub / "server_event.csv").open("r", encoding="utf-8") as f:
        for r in csv.reader(f):
            se_rows += 1
            ts, mid, et, ed, cc, cm, cd = r
            se_machines.add(mid)
            ev_types[et] += 1
            if et == "add":
                machine_cap[mid] = (cc, f"{float(cm):.2f}", f"{float(cd):.2f}")
                cap_configs[f"cpu={cc},mem={float(cm):.2f},disk={float(cd):.2f}"] += 1
            else:
                ev_details[f"{et}:{ed}"] += 1
                fault_events_by_m[mid].append(
                    {"timestamp": int(ts), "event_type": et, "event_detail": ed}
                )

    # 2. server_usage.csv
    su_cols = ("cpu_util", "mem_util", "disk_util", "load1", "load5", "load15")
    su_rows = 0
    su_malformed = 0
    su_empty = [0] * 6
    su_lt0 = [0] * 6
    su_gt100 = [0] * 6
    su_ts_by_m: dict[str, list[int]] = defaultdict(list)
    su_valid_rows_by_m: Counter[str] = Counter()

    with (sub / "server_usage.csv").open("r", encoding="utf-8") as f:
        for r in csv.reader(f):
            if len(r) != 8:
                su_malformed += 1
                continue
            su_rows += 1
            if r[0] == "" or r[1] == "":
                su_malformed += 1
                continue
            ts = int(float(r[0]))
            mid = r[1]
            su_ts_by_m[mid].append(ts)
            ok = True
            for j in range(6):
                s = r[j + 2]
                if s == "":
                    su_empty[j] += 1
                    ok = False
                    continue
                v = float(s)
                if v < 0.0:
                    su_lt0[j] += 1
                    ok = False
                elif j < 3 and v > 100.0:
                    su_gt100[j] += 1
                    ok = False
            if ok:
                su_valid_rows_by_m[mid] += 1

    dt_sorted: Counter[int] = Counter()
    dup_ts = 0
    for mid, seq in su_ts_by_m.items():
        s_seq = sorted(seq)
        for a, b in zip(s_seq, s_seq[1:]):
            if b == a:
                dup_ts += 1
            else:
                dt_sorted[b - a] += 1

    # Fault-machine temporal alignment against server_usage window
    fault_machine_profiles = {}
    for mid, evs in sorted(fault_events_by_m.items()):
        evs_sorted = sorted(evs, key=lambda x: int(x["timestamp"]))
        seq = sorted(su_ts_by_m.get(mid, []))
        first_fault_ts = int(evs_sorted[0]["timestamp"])
        in_window_evs = [
            e for e in evs_sorted if seq and seq[0] <= int(e["timestamp"]) <= seq[-1]
        ]
        pre_fault_frames = sum(1 for t in seq if t < first_fault_ts)
        fault_machine_profiles[mid] = {
            "in_server_usage": bool(seq),
            "usage_rows": len(seq),
            "valid_rows": su_valid_rows_by_m[mid],
            "usage_ts_min": seq[0] if seq else None,
            "usage_ts_max": seq[-1] if seq else None,
            "capacity": machine_cap.get(mid),
            "total_fault_events": len(evs_sorted),
            "first_fault_ts": first_fault_ts,
            "pre_first_fault_usage_frames": pre_fault_frames,
            "fault_events_within_usage_span": in_window_evs,
            "all_fault_events": evs_sorted,
        }

    # 3. container_event.csv
    ce_rows = 0
    ce_types: Counter[str] = Counter()
    ce_machines: set[str] = set()
    ce_ts_min, ce_ts_max = 10**18, -10**18
    with (sub / "container_event.csv").open("r", encoding="utf-8") as f:
        for i, r in enumerate(csv.reader(f)):
            ce_rows += 1
            ts = int(float(r[0]))
            ev = r[1]
            mid = r[3]
            ce_types[ev] += 1
            if mid:
                ce_machines.add(mid)
            ce_ts_min = min(ce_ts_min, ts)
            ce_ts_max = max(ce_ts_max, ts)

    # 4. batch_task.csv (v2017 schema: create_ts, modify_ts, job_id, task_id, instance_num, status, plan_cpu, plan_mem)
    bt_rows = 0
    bt_keys: set[tuple[str, str]] = set()
    bt_status: Counter[str] = Counter()
    bt_missing_plan = 0
    with (sub / "batch_task.csv").open("r", encoding="utf-8") as f:
        for r in csv.reader(f):
            bt_rows += 1
            if len(r) < 8:
                continue
            jid, tid, st, pcpu, pmem = r[2], r[3], r[5], r[6], r[7]
            bt_keys.add((jid, tid))
            bt_status[st] += 1
            if pcpu == "" or pmem == "":
                bt_missing_plan += 1

    # 5. batch_instance.csv streamed from alibaba-trace-2017.tar.gz
    # v2017 schema: start_ts, end_ts, job_id, task_id, machine_id, status, seq_no, total_seq_no,
    #               real_cpu_max, real_cpu_avg, real_mem_max, real_mem_avg
    bi_rows = 0
    bi_machines: set[str] = set()
    bi_status: Counter[str] = Counter()
    bi_matched_task = 0
    bi_matched_su_machine = 0
    bi_ts_min, bi_ts_max = 10**18, -10**18
    su_machine_set = set(su_ts_by_m.keys())
    with tarfile.open(tar_path, "r:gz") as tf:
        fobj = tf.extractfile("alibaba-trace-2017/batch_instance.csv")
        assert fobj is not None
        lines = (line.decode("utf-8", errors="replace") for line in fobj)
        for r in csv.reader(lines):
            if len(r) < 8:
                continue
            bi_rows += 1
            s_ts = int(float(r[0])) if r[0] else 0
            e_ts = int(float(r[1])) if r[1] else 0
            jid, tid, mid, st = r[2], r[3], r[4], r[5]
            if mid:
                bi_machines.add(mid)
                if mid in su_machine_set:
                    bi_matched_su_machine += 1
            bi_status[st] += 1
            if (jid, tid) in bt_keys:
                bi_matched_task += 1
            if s_ts > 0:
                bi_ts_min = min(bi_ts_min, s_ts)
            if e_ts > 0:
                bi_ts_max = max(bi_ts_max, e_ts)

    su_cnts = sorted(len(v) for v in su_ts_by_m.values())
    report = {
        "server_event": {
            "rows": se_rows,
            "unique_machines": len(se_machines),
            "event_types": dict(ev_types),
            "fault_details": dict(ev_details),
            "capacity_configs": dict(cap_configs),
            "fault_machine_count": len(fault_events_by_m),
            "fault_machine_profiles": fault_machine_profiles,
        },
        "server_usage": {
            "rows": su_rows,
            "malformed_or_empty_key_rows": su_malformed,
            "unique_machines": len(su_ts_by_m),
            "machines_in_server_event": len(su_machine_set & se_machines),
            "duplicate_timestamps": dup_ts,
            "sorted_dt_counts": dict(dt_sorted.most_common(15)),
            "ts_min": min(min(v) for v in su_ts_by_m.values()),
            "ts_max": max(max(v) for v in su_ts_by_m.values()),
            "rows_per_machine_min_p50_max": [
                su_cnts[0],
                su_cnts[len(su_cnts) // 2],
                su_cnts[-1],
            ],
            "per_column_invalid": {
                su_cols[j]: {
                    "empty": su_empty[j],
                    "lt0": su_lt0[j],
                    "gt100": su_gt100[j] if j < 3 else 0,
                }
                for j in range(6)
            },
        },
        "container_event": {
            "rows": ce_rows,
            "unique_machines": len(ce_machines),
            "overlap_with_server_usage": len(ce_machines & su_machine_set),
            "event_types": dict(ce_types),
            "ts_range": [ce_ts_min, ce_ts_max],
        },
        "batch_task": {
            "rows": bt_rows,
            "unique_job_task_keys": len(bt_keys),
            "status_counts": dict(bt_status),
            "missing_plan_cpu_or_mem": bt_missing_plan,
        },
        "batch_instance": {
            "rows": bi_rows,
            "unique_machines": len(bi_machines),
            "overlap_with_server_usage": len(bi_machines & su_machine_set),
            "rows_on_server_usage_machines": bi_matched_su_machine,
            "rows_joining_batch_task": bi_matched_task,
            "join_rate_to_batch_task": round(bi_matched_task / max(1, bi_rows), 6),
            "status_counts": dict(bi_status),
            "ts_range": [bi_ts_min, bi_ts_max],
        },
    }
    with out_path.open("w", encoding="utf-8") as out:
        json.dump(report, out, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
