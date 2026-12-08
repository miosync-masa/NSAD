"""Stage 0 — Cohort cross-table joinability, sampling cadence, causal command vs usage,
and per-context sample/recurrence qualification audit on Alibaba Cluster Trace v2018.

Strictly descriptive Stage-0 qualification:
  - Fits NO NSAD detector and evaluates NO anomaly scores.
  - Audits exact `(machine_id, timestamp)` alignment, sorted `dt` cadence, duplicate timestamps,
    and channel completeness across `cohort_machine_usage.csv`.
  - Audits exact `(job_name, task_name)` joinability between `cohort_batch_instance.csv`
    and `batch_task.tar.gz`, plus requested (`plan_cpu`, `plan_mem`, `cpu_request`) vs
    actual consumption relationships.
  - Reconstructs strictly causal command context `c_t` (using ONLY events with timestamp `<= t`)
    across the chronological split:
      * Reference   : [0, 259200)       (Days 1-3, 72h)
      * Calibration : [259200, 345600)  (Day 4,    24h)
      * Evaluation  : [345600, 691200]  (Days 5-8, 96h)
    and quantifies per-context sample counts, dwell durations, switch rates, and
    reference-to-evaluation coverage / unseen-context rates across candidate causal tag schemas.
"""
from __future__ import annotations

import bisect
from collections import Counter, defaultdict
import csv
import heapq
import json
import math
import pathlib
import statistics
import subprocess


T_REF_END = 259200      # 72h (Days 1-3)
T_CAL_END = 345600      # 96h (Day 4 end)
MIN_REF_FRAMES_PER_TAG = 200


def _load_cohort_usage(path: pathlib.Path):
    by_m: dict[str, list[tuple[int, list[str]]]] = defaultdict(list)
    with path.open("r", encoding="utf-8") as f:
        for r in csv.reader(f):
            if len(r) != 9:
                continue
            by_m[r[0]].append((int(float(r[1])), r[2:]))
    return by_m


def _load_cohort_containers(meta_csv: pathlib.Path, cohort_set: set[str]):
    by_m: dict[str, list[tuple[int, str, str, str, float, float, float]]] = defaultdict(list)
    with meta_csv.open("r", encoding="utf-8") as f:
        for r in csv.reader(f):
            mid = r[1]
            if mid not in cohort_set:
                continue
            by_m[mid].append(
                (int(r[2]), r[0], r[3], r[4], float(r[5]), float(r[6]), float(r[7]))
            )
    for mid in by_m:
        by_m[mid].sort(key=lambda x: x[0])
    return by_m


def _load_cohort_instances_and_join_tasks(
    cohort_inst_csv: pathlib.Path, batch_task_targz: pathlib.Path
):
    needed_keys: set[tuple[str, str]] = set()
    raw_inst_rows = 0
    with cohort_inst_csv.open("r", encoding="utf-8") as f:
        for r in csv.reader(f):
            if len(r) != 14:
                continue
            raw_inst_rows += 1
            needed_keys.add((r[2], r[1]))  # (job_name, task_name)

    # Stream batch_task.tar.gz via C tar/gzip and keep only needed_keys
    task_map: dict[tuple[str, str], tuple[str, int, float, float]] = {}
    proc = subprocess.Popen(
        ["tar", "-I", "igzip", "-xO", "-f", str(batch_task_targz)],
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        parts = line.rstrip("\r\n").split(",")
        if len(parts) != 9:
            continue
        tname, inum, jname, ttype, _st, _st_t, _en_t, pcpu, pmem = parts
        key = (jname, tname)
        if key in needed_keys:
            iv = int(inum) if inum else 1
            cv = float(pcpu) if pcpu else float("nan")
            mv = float(pmem) if pmem else float("nan")
            task_map[key] = (ttype, iv, cv, mv)
    proc.wait()

    inst_by_m: dict[str, list[tuple[int, int, str, float, float, int, float, float]]] = defaultdict(list)
    matched_rows = 0
    missing_plan_rows = 0
    ttype_mismatch_rows = 0
    usable_interval_rows = 0
    skipped_bad_ts_rows = 0
    cpu_req_vs_avg_ratios: list[float] = []

    joined_cache_path = cohort_inst_csv.parent / "cohort_joined_batch_intervals.csv"
    with cohort_inst_csv.open("r", encoding="utf-8") as f, joined_cache_path.open(
        "w", encoding="utf-8"
    ) as cache_out:
        for r in csv.reader(f):
            if len(r) != 14:
                continue
            _iname, tname, jname, ttype_i, _st, s_s, e_s, mid, seq_s, _tseq_s, cavg_s, _cmax_s, _mavg_s, _mmax_s = r
            key = (jname, tname)
            tinfo = task_map.get(key)
            pcpu = float("nan")
            pmem = float("nan")
            inum_v = 1
            ttype_t = ""
            if tinfo is not None:
                matched_rows += 1
                ttype_t, inum_v, pcpu, pmem = tinfo
                if ttype_i and ttype_t and ttype_i != ttype_t:
                    ttype_mismatch_rows += 1
                if math.isnan(pcpu) or math.isnan(pmem):
                    missing_plan_rows += 1
                elif pcpu > 0 and cavg_s and float(cavg_s) >= 0:
                    cpu_req_vs_avg_ratios.append(float(cavg_s) / pcpu)

            s_ts = int(s_s) if s_s else -1
            e_ts = int(e_s) if e_s else -1
            if s_ts <= 0 or (e_ts > 0 and e_ts < s_ts):
                skipped_bad_ts_rows += 1
                continue
            usable_interval_rows += 1
            eff_end = e_ts if e_ts > 0 else 10**12
            seq_no = int(seq_s) if seq_s else 1
            c_clean = 0.0 if math.isnan(pcpu) else pcpu
            m_clean = 0.0 if math.isnan(pmem) else pmem
            has_plan = 0 if (tinfo is None or math.isnan(pcpu) or math.isnan(pmem)) else 1
            tt_clean = ttype_i or ttype_t or "unk"
            if not tname or tname.startswith("task_"):
                dag_s = "I"
            elif tname[0] in ("M", "R", "J"):
                dag_s = tname[0]
            else:
                dag_s = "I"
            # Physically strip EX_POST_FORBIDDEN columns (status, total_seq_no, cpu_avg/max, mem_avg/max)
            cache_out.write(
                f"{mid},{s_ts},{e_ts},{tt_clean},{dag_s},{c_clean:g},{m_clean:g},{inum_v},{seq_no},{has_plan}\n"
            )
            inst_by_m[mid].append(
                (s_ts, eff_end, tt_clean, c_clean, m_clean, seq_no, float(has_plan), float(e_ts))
            )

    n_matched_keys = len(task_map)
    n_needed_keys = len(needed_keys)
    task_map.clear()
    needed_keys.clear()
    for mid in inst_by_m:
        inst_by_m[mid].sort(key=lambda x: x[0])

    cpu_req_vs_avg_ratios.sort()
    nr = len(cpu_req_vs_avg_ratios)
    join_summary = {
        "cohort_instance_rows": raw_inst_rows,
        "distinct_needed_job_task_keys": n_needed_keys,
        "matched_keys_in_batch_task": n_matched_keys,
        "matched_instance_rows": matched_rows,
        "instance_join_rate": round(matched_rows / max(1, raw_inst_rows), 6),
        "matched_rows_with_missing_plan_cpu_or_mem": missing_plan_rows,
        "task_type_mismatch_rows": ttype_mismatch_rows,
        "usable_causal_interval_rows": usable_interval_rows,
        "skipped_nonpositive_or_inverted_ts_rows": skipped_bad_ts_rows,
        "actual_cpu_avg_over_plan_cpu_quantiles": (
            {
                "p10": round(cpu_req_vs_avg_ratios[int(0.10 * (nr - 1))], 4),
                "p50": round(cpu_req_vs_avg_ratios[nr // 2], 4),
                "p90": round(cpu_req_vs_avg_ratios[int(0.90 * (nr - 1))], 4),
                "p99": round(cpu_req_vs_avg_ratios[int(0.99 * (nr - 1))], 4),
            }
            if nr > 0
            else {}
        ),
    }
    return inst_by_m, join_summary


def _load_cached_joined_intervals(
    joined_cache_path: pathlib.Path, prev_audit_json: pathlib.Path
):
    from context_conditioned_nsad.alibaba_adapter import CausalBatchInterval

    inst_by_m: dict[str, list[CausalBatchInterval]] = defaultdict(list)
    unclosed_rows = 0
    with joined_cache_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\r\n").split(",")
            if len(parts) != 10:
                continue
            mid, s_s, e_s, tt, dag_s, pc_s, pm_s, inum_s, seq_s, hp_s = parts
            e_i = int(e_s)
            if e_i <= 0:
                unclosed_rows += 1
            inst_by_m[mid].append(
                CausalBatchInterval(
                    start_time=int(s_s),
                    completion_edge_time=e_i if e_i > 0 else None,
                    task_type=tt,
                    dag_stage=dag_s,
                    plan_cpu=float(pc_s),
                    plan_mem=float(pm_s),
                    instance_num=int(inum_s),
                    seq_no=int(seq_s),
                    has_explicit_plan=(hp_s == "1"),
                )
            )
    join_summary = {}
    if prev_audit_json.exists():
        with prev_audit_json.open("r", encoding="utf-8") as pf:
            prev = json.load(pf)
            join_summary = dict(prev.get("batch_instance_to_batch_task_join", {}))
    join_summary["unclosed_end_time_le_0_rows"] = unclosed_rows
    return inst_by_m, join_summary


def main() -> None:
    from context_conditioned_nsad.alibaba_adapter import (
        CausalBatchInterval,
        CausalContainerEvent,
        build_causal_machine_stream,
    )

    base = pathlib.Path("/home/antigravity/miosync-masa/NSAD/ALIBABA/v2018")
    with (base / "stage0_cohort_manifest.json").open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    cohort_ids = manifest["exploratory_machines"] + manifest["confirmation_machines"]
    cohort_set = set(cohort_ids)

    usage_by_m = _load_cohort_usage(base / "cohort_machine_usage.csv")
    cont_raw_by_m = _load_cohort_containers(base / "container_meta.csv", cohort_set)
    joined_cache_path = base / "cohort_joined_batch_intervals.csv"
    audit_json_path = base / "stage0_cohort_join_and_context_audit.json"

    if joined_cache_path.exists() and joined_cache_path.stat().st_size > 100_000_000:
        inst_by_m, join_summary = _load_cached_joined_intervals(joined_cache_path, audit_json_path)
    else:
        raw_inst_by_m, join_summary = _load_cohort_instances_and_join_tasks(
            base / "cohort_batch_instance.csv", base / "batch_task.tar.gz"
        )
        inst_by_m, join_summary_cached = _load_cached_joined_intervals(
            joined_cache_path, audit_json_path
        )
        join_summary["unclosed_end_time_le_0_rows"] = join_summary_cached["unclosed_end_time_le_0_rows"]

    # Audit sorted dt, duplicates, channel completeness, and causal context tags
    sorted_dt_counts: Counter[int] = Counter()
    dup_ts_total = 0
    unsorted_machines = 0
    col_names = (
        "cpu_util_percent",
        "mem_util_percent",
        "mem_gps",
        "mkpi",
        "net_in",
        "net_out",
        "disk_io_percent",
    )
    col_valid_cnt = [0] * 7
    total_unique_frames = 0

    tag_schemas = (
        "C1_batch_presence",
        "C2_batch_plan_tier",
        "C3_dag_stage_family",
        "C4_container_x_batch_tier",
        "C5_phase_x_batch_tier",
    )
    schema_stats = {
        sn: {
            "machines_evaluated": 0,
            "ref_distinct_tags_sum": 0,
            "eval_distinct_tags_sum": 0,
            "eval_frames_total": 0,
            "eval_frames_supported_ge_200_ref": 0,
            "eval_frames_thin_ref_1_to_199": 0,
            "eval_frames_unseen_in_ref": 0,
            "eval_tag_switches": 0,
            "dwell_lengths": [],
        }
        for sn in tag_schemas
    }

    corr_batch_cpu_vs_util = []
    ref_lease_secs = []

    for mid in cohort_ids:
        raw_seq = usage_by_m.get(mid, [])
        if not raw_seq:
            continue
        if any(raw_seq[i][0] > raw_seq[i + 1][0] for i in range(len(raw_seq) - 1)):
            unsorted_machines += 1
        sorted_seq = sorted(raw_seq, key=lambda x: x[0])

        dedup_seq: list[tuple[int, list[str]]] = []
        for ts, vals in sorted_seq:
            if dedup_seq and dedup_seq[-1][0] == ts:
                dup_ts_total += 1
                continue
            if dedup_seq:
                sorted_dt_counts[ts - dedup_seq[-1][0]] += 1
            dedup_seq.append((ts, vals))

        for _ts, vals in dedup_seq:
            total_unique_frames += 1
            for j in range(7):
                s = vals[j]
                if s == "":
                    continue
                v = float(s)
                if v < 0.0 or (j != 3 and v > 100.0):
                    continue
                col_valid_cnt[j] += 1

        c_evs = [
            CausalContainerEvent(ts, cid, app, st, creq, clim, mem)
            for ts, cid, app, st, creq, clim, mem in cont_raw_by_m.get(mid, [])
        ]
        stream = build_causal_machine_stream(
            mid,
            raw_seq,
            c_evs,
            inst_by_m.get(mid, []),
            t_ref_end=T_REF_END,
            use_all_7_channels=False,
        )
        ref_lease_secs.append(int(stream.quantiles.ref_active_lease_sec))

        cpu_col = stream.X[:, 0]
        valid_u = ~ (cpu_col != cpu_col)  # not NaN
        xs_p = stream.active_batch_plan_cpu[valid_u]
        ys_u = cpu_col[valid_u]
        if len(xs_p) > 100:
            mx = float(xs_p.mean())
            my = float(ys_u.mean())
            dx = xs_p - mx
            dy = ys_u - my
            vx = float((dx * dx).sum())
            vy = float((dy * dy).sum())
            if vx > 1e-9 and vy > 1e-9:
                corr_batch_cpu_vs_util.append(float((dx * dy).sum()) / math.sqrt(vx * vy))

        ts_arr = stream.timestamps
        for sn in tag_schemas:
            tags = stream.tags_by_schema[sn]
            st = schema_stats[sn]
            st["machines_evaluated"] += 1
            ref_counts = Counter(tags[i] for i in range(len(tags)) if int(ts_arr[i]) < T_REF_END)
            eval_seq = [tags[i] for i in range(len(tags)) if int(ts_arr[i]) >= T_CAL_END]
            eval_counts = Counter(eval_seq)
            st["ref_distinct_tags_sum"] += len(ref_counts)
            st["eval_distinct_tags_sum"] += len(eval_counts)
            st["eval_frames_total"] += len(eval_seq)
            for tag in eval_seq:
                rc = ref_counts.get(tag, 0)
                if rc >= MIN_REF_FRAMES_PER_TAG:
                    st["eval_frames_supported_ge_200_ref"] += 1
                elif rc > 0:
                    st["eval_frames_thin_ref_1_to_199"] += 1
                else:
                    st["eval_frames_unseen_in_ref"] += 1
            if eval_seq:
                run_len = 1
                for a, b in zip(eval_seq, eval_seq[1:]):
                    if b != a:
                        st["eval_tag_switches"] += 1
                        st["dwell_lengths"].append(run_len)
                        run_len = 1
                    else:
                        run_len += 1
                st["dwell_lengths"].append(run_len)

    schema_report = {}
    for sn, st in schema_stats.items():
        nm = max(1, st["machines_evaluated"])
        etot = max(1, st["eval_frames_total"])
        dw = sorted(st["dwell_lengths"])
        schema_report[sn] = {
            "machines": st["machines_evaluated"],
            "mean_ref_distinct_tags": round(st["ref_distinct_tags_sum"] / nm, 2),
            "mean_eval_distinct_tags": round(st["eval_distinct_tags_sum"] / nm, 2),
            "eval_supported_rate_ge_200_ref": round(st["eval_frames_supported_ge_200_ref"] / etot, 5),
            "eval_thin_ref_rate_1_to_199": round(st["eval_frames_thin_ref_1_to_199"] / etot, 5),
            "eval_unseen_tag_rate": round(st["eval_frames_unseen_in_ref"] / etot, 5),
            "eval_total_hold_rate_lt_200_ref": round(
                (st["eval_frames_thin_ref_1_to_199"] + st["eval_frames_unseen_in_ref"]) / etot, 5
            ),
            "mean_eval_switches_per_machine": round(st["eval_tag_switches"] / nm, 1),
            "eval_dwell_frames_p50_p90": (
                [dw[len(dw) // 2], dw[int(0.90 * (len(dw) - 1))]] if dw else []
            ),
        }

    corr_batch_cpu_vs_util.sort()
    nc = len(corr_batch_cpu_vs_util)
    ref_lease_secs.sort()
    nl = len(ref_lease_secs)
    report = {
        "cohort_machines_audited": len(cohort_ids),
        "total_unique_timestamp_frames": total_unique_frames,
        "unsorted_machines_in_raw_csv": unsorted_machines,
        "duplicate_timestamp_rows_removed": dup_ts_total,
        "sorted_dt_top_15": sorted_dt_counts.most_common(15),
        "per_channel_valid_coverage_rate": {
            col_names[j]: round(col_valid_cnt[j] / max(1, total_unique_frames), 6)
            for j in range(7)
        },
        "batch_instance_to_batch_task_join": join_summary,
        "reference_calibrated_active_lease_sec_quantiles": (
            {
                "min": ref_lease_secs[0],
                "p50": ref_lease_secs[nl // 2],
                "max": ref_lease_secs[-1],
            }
            if nl > 0
            else {}
        ),
        "causal_plan_cpu_vs_cpu_util_pearson_r_quantiles": (
            {
                "p10": round(corr_batch_cpu_vs_util[int(0.10 * (nc - 1))], 4),
                "p50": round(corr_batch_cpu_vs_util[nc // 2], 4),
                "p90": round(corr_batch_cpu_vs_util[int(0.90 * (nc - 1))], 4),
            }
            if nc > 0
            else {}
        ),
        "candidate_causal_tag_schemas": schema_report,
    }
    with audit_json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
