"""Stage 0 — Formal Causal Column Availability Registry & Telemetry Sentinel Sanitizer.

Enforces the core Stage-0 causality boundary across Alibaba Cluster Trace v2018 and v2017:
  - `TELEMETRY_OBSERVABLE_AT_T`  : Machine response `x_t` observed at `time_stamp == t`.
  - `CAUSAL_COMMAND_AT_T`        : Known a priori command / configuration / resource request
                                   available at or before `t` (`event_ts <= t`).
  - `CAUSAL_COMPLETION_EDGE_AT_T`: Job/instance termination timestamp observable ONLY once
                                   `0 < end_time <= t` (strictly masked while `end_time > t`).
  - `EX_POST_FORBIDDEN`          : Post-run outcomes, future retry counts (`total_seq_no`),
                                   run-summary statistics (`cpu_avg`, `cpu_max`, `mem_avg`,
                                   `mem_max`), and external evaluation fault labels.
                                   NEVER permitted inside online context tags `c_t` or NSAD inputs.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

TELEMETRY_OBSERVABLE_AT_T = "TELEMETRY_OBSERVABLE_AT_T"
CAUSAL_COMMAND_AT_T = "CAUSAL_COMMAND_AT_T"
CAUSAL_COMPLETION_EDGE_AT_T = "CAUSAL_COMPLETION_EDGE_AT_T"
JOIN_KEY_OR_TIMESTAMP = "JOIN_KEY_OR_TIMESTAMP"
EX_POST_FORBIDDEN = "EX_POST_FORBIDDEN"

VALID_AVAILABILITY_CLASSES = frozenset(
    {
        TELEMETRY_OBSERVABLE_AT_T,
        CAUSAL_COMMAND_AT_T,
        CAUSAL_COMPLETION_EDGE_AT_T,
        JOIN_KEY_OR_TIMESTAMP,
        EX_POST_FORBIDDEN,
    }
)


@dataclass(frozen=True)
class ColumnAuditSpec:
    table: str
    column: str
    index: int
    availability: str
    unit_or_domain: str
    rationale: str


V2018_COLUMN_SPECS: Tuple[ColumnAuditSpec, ...] = (
    # machine_meta.csv
    ColumnAuditSpec("v2018.machine_meta", "machine_id", 0, JOIN_KEY_OR_TIMESTAMP, "uid (m_1..m_4034)", "Primary machine join key"),
    ColumnAuditSpec("v2018.machine_meta", "time_stamp", 1, JOIN_KEY_OR_TIMESTAMP, "seconds", "Snapshot timestamp (usable iff <= t)"),
    ColumnAuditSpec("v2018.machine_meta", "failure_domain_1", 2, CAUSAL_COMMAND_AT_T, "rack/domain id", "Static physical placement domain"),
    ColumnAuditSpec("v2018.machine_meta", "failure_domain_2", 3, CAUSAL_COMMAND_AT_T, "zone id", "Higher-level failure domain"),
    ColumnAuditSpec("v2018.machine_meta", "cpu_num", 4, CAUSAL_COMMAND_AT_T, "logical cores (all 96)", "Hardware capacity (constant 96 across all 4,034 machines)"),
    ColumnAuditSpec("v2018.machine_meta", "mem_size", 5, CAUSAL_COMMAND_AT_T, "normalized [0,100] (all 100)", "Hardware memory capacity (constant 100 across all 4,034 machines)"),
    ColumnAuditSpec("v2018.machine_meta", "status", 6, CAUSAL_COMMAND_AT_T, "USING | IMPORT_INSTALLING", "Administrative state at time_stamp <= t (0 online fault transitions in v2018)"),
    # machine_usage.csv
    ColumnAuditSpec("v2018.machine_usage", "machine_id", 0, JOIN_KEY_OR_TIMESTAMP, "uid", "Machine join key"),
    ColumnAuditSpec("v2018.machine_usage", "time_stamp", 1, JOIN_KEY_OR_TIMESTAMP, "seconds", "Telemetry observation timestamp t"),
    ColumnAuditSpec("v2018.machine_usage", "cpu_util_percent", 2, TELEMETRY_OBSERVABLE_AT_T, "[0, 100] %", "Observed host CPU utilization at t"),
    ColumnAuditSpec("v2018.machine_usage", "mem_util_percent", 3, TELEMETRY_OBSERVABLE_AT_T, "[0, 100] %", "Observed host memory utilization at t"),
    ColumnAuditSpec("v2018.machine_usage", "mem_gps", 4, TELEMETRY_OBSERVABLE_AT_T, "[0, 100] norm", "Normalized memory bandwidth at t (audit checks channel missingness)"),
    ColumnAuditSpec("v2018.machine_usage", "mkpi", 5, TELEMETRY_OBSERVABLE_AT_T, ">= 0 count", "Cache misses per thousand instructions at t (audit checks channel missingness)"),
    ColumnAuditSpec("v2018.machine_usage", "net_in", 6, TELEMETRY_OBSERVABLE_AT_T, "[0, 100] norm", "Normalized incoming network traffic at t"),
    ColumnAuditSpec("v2018.machine_usage", "net_out", 7, TELEMETRY_OBSERVABLE_AT_T, "[0, 100] norm", "Normalized outgoing network traffic at t"),
    ColumnAuditSpec("v2018.machine_usage", "disk_io_percent", 8, TELEMETRY_OBSERVABLE_AT_T, "[0, 100] % (-1, 101 invalid)", "Observed disk I/O utilization at t; -1 and 101 mapped to NaN"),
    # container_meta.csv
    ColumnAuditSpec("v2018.container_meta", "container_id", 0, JOIN_KEY_OR_TIMESTAMP, "uid", "Container identifier"),
    ColumnAuditSpec("v2018.container_meta", "machine_id", 1, JOIN_KEY_OR_TIMESTAMP, "uid", "Host machine assigned to container"),
    ColumnAuditSpec("v2018.container_meta", "time_stamp", 2, JOIN_KEY_OR_TIMESTAMP, "seconds", "Container lifecycle state-change timestamp (causal LOCF for <= t)"),
    ColumnAuditSpec("v2018.container_meta", "app_du", 3, CAUSAL_COMMAND_AT_T, "deploy unit id", "Service deploy-unit group known upon container placement"),
    ColumnAuditSpec("v2018.container_meta", "status", 4, CAUSAL_COMMAND_AT_T, "started|stopped|allocated|unknow", "Causal container state as of most recent time_stamp <= t"),
    ColumnAuditSpec("v2018.container_meta", "cpu_request", 5, CAUSAL_COMMAND_AT_T, "100 = 1 core", "Requested CPU reservation known upon container allocation"),
    ColumnAuditSpec("v2018.container_meta", "cpu_limit", 6, CAUSAL_COMMAND_AT_T, "100 = 1 core", "Configured CPU cgroup limit known upon container allocation"),
    ColumnAuditSpec("v2018.container_meta", "mem_size", 7, CAUSAL_COMMAND_AT_T, "[0, 100] norm", "Requested container memory fraction known upon allocation"),
    # batch_task.csv
    ColumnAuditSpec("v2018.batch_task", "task_name", 0, CAUSAL_COMMAND_AT_T, "string (M*/R*/J*/task_*)", "Join key + a priori DAG stage prefix (Map/Reduce/Join/Independent)"),
    ColumnAuditSpec("v2018.batch_task", "instance_num", 1, CAUSAL_COMMAND_AT_T, "bigint >= 1", "Planned task parallelism specified at task submission"),
    ColumnAuditSpec("v2018.batch_task", "job_name", 2, JOIN_KEY_OR_TIMESTAMP, "uid", "Parent batch job key"),
    ColumnAuditSpec("v2018.batch_task", "task_type", 3, CAUSAL_COMMAND_AT_T, "1..12", "Workload class specified at task submission"),
    ColumnAuditSpec("v2018.batch_task", "status", 4, EX_POST_FORBIDDEN, "Terminated|Failed|Running|Waiting", "Final trace-end task status — leaks future failure/completion"),
    ColumnAuditSpec("v2018.batch_task", "start_time", 5, CAUSAL_COMMAND_AT_T, "seconds", "Task start timestamp (usable iff 0 < start_time <= t)"),
    ColumnAuditSpec("v2018.batch_task", "end_time", 6, EX_POST_FORBIDDEN, "seconds", "Whole-task completion across all instances — unknown while instances run"),
    ColumnAuditSpec("v2018.batch_task", "plan_cpu", 7, CAUSAL_COMMAND_AT_T, "100 = 1 core", "A priori requested CPU per instance specified at submission"),
    ColumnAuditSpec("v2018.batch_task", "plan_mem", 8, CAUSAL_COMMAND_AT_T, "[0, 100] norm", "A priori requested memory per instance specified at submission"),
    # batch_instance.csv
    ColumnAuditSpec("v2018.batch_instance", "instance_name", 0, JOIN_KEY_OR_TIMESTAMP, "uid", "Instance identifier"),
    ColumnAuditSpec("v2018.batch_instance", "task_name", 1, JOIN_KEY_OR_TIMESTAMP, "string", "Foreign key to batch_task.task_name"),
    ColumnAuditSpec("v2018.batch_instance", "job_name", 2, JOIN_KEY_OR_TIMESTAMP, "uid", "Foreign key to batch_task.job_name"),
    ColumnAuditSpec("v2018.batch_instance", "task_type", 3, CAUSAL_COMMAND_AT_T, "1..12", "A priori task workload type"),
    ColumnAuditSpec("v2018.batch_instance", "status", 4, EX_POST_FORBIDDEN, "Terminated|Failed|Interrupted|...", "Final execution outcome — strictly forbidden in online c_t"),
    ColumnAuditSpec("v2018.batch_instance", "start_time", 5, CAUSAL_COMMAND_AT_T, "seconds", "Instance dispatch/start on host machine (active once 0 < start_time <= t)"),
    ColumnAuditSpec("v2018.batch_instance", "end_time", 6, CAUSAL_COMPLETION_EDGE_AT_T, "seconds", "Observable ONLY once 0 < end_time <= t; strictly masked while end_time > t"),
    ColumnAuditSpec("v2018.batch_instance", "machine_id", 7, JOIN_KEY_OR_TIMESTAMP, "uid", "Host machine on which instance executes"),
    ColumnAuditSpec("v2018.batch_instance", "seq_no", 8, CAUSAL_COMMAND_AT_T, "bigint >= 1", "Attempt index of this execution, known when dispatched at start_time"),
    ColumnAuditSpec("v2018.batch_instance", "total_seq_no", 9, EX_POST_FORBIDDEN, "bigint >= seq_no", "Total lifetime retries including future retries > t — strictly forbidden!"),
    ColumnAuditSpec("v2018.batch_instance", "cpu_avg", 10, EX_POST_FORBIDDEN, "100 = 1 core", "Post-completion mean CPU over [start_time, end_time] — strictly forbidden!"),
    ColumnAuditSpec("v2018.batch_instance", "cpu_max", 11, EX_POST_FORBIDDEN, "100 = 1 core", "Post-completion max CPU over [start_time, end_time] — strictly forbidden!"),
    ColumnAuditSpec("v2018.batch_instance", "mem_avg", 12, EX_POST_FORBIDDEN, "[0, 100] norm", "Post-completion mean memory over [start_time, end_time] — strictly forbidden!"),
    ColumnAuditSpec("v2018.batch_instance", "mem_max", 13, EX_POST_FORBIDDEN, "[0, 100] norm", "Post-completion max memory over [start_time, end_time] — strictly forbidden!"),
)


V2018_ALL_7_TELEMETRY_NAMES: Tuple[str, ...] = (
    "cpu_util_percent",
    "mem_util_percent",
    "mem_gps",
    "mkpi",
    "net_in",
    "net_out",
    "disk_io_percent",
)

V2018_CORE_5_TELEMETRY_NAMES: Tuple[str, ...] = (
    "cpu_util_percent",
    "mem_util_percent",
    "net_in",
    "net_out",
    "disk_io_percent",
)


def sanitize_v2018_telemetry_row(
    raw_7_fields: Tuple[str, ...], *, use_all_7: bool = False
) -> np.ndarray:
    """Convert raw v2018 `machine_usage` string fields into float64 `x_t`, mapping sentinels to `NaN`.

    Rules (`schema.txt` + Stage 0 audit):
      - Empty strings `""` -> `np.nan`
      - Percentage / normalized `[0, 100]` channels (`cpu_util_percent`, `mem_util_percent`,
        `mem_gps`, `net_in`, `net_out`, `disk_io_percent`): values `< 0` (including `-1`) or
        `> 100` (including `101`) -> `np.nan`.
      - `mkpi` (index 3, cache misses per 1,000 instructions): values `< 0` -> `np.nan`
        (unbounded above 100 by physical definition).
      - Frozen `NSADStreamingEngine` classifies any frame containing `np.nan` as
        `OP_UNOBSERVABLE_MISSING` and never fabricates a normal confirmation.
    """
    indices = (0, 1, 2, 3, 4, 5, 6) if use_all_7 else (0, 1, 4, 5, 6)
    out = np.full(len(indices), np.nan, dtype=np.float64)
    for out_j, src_j in enumerate(indices):
        s = raw_7_fields[src_j]
        if not s:
            continue
        v = float(s)
        if not np.isfinite(v) or v < 0.0:
            continue
        if src_j != 3 and v > 100.0:
            continue
        out[out_j] = v
    return out


def assert_column_causal_admissible(table: str, column: str) -> None:
    """Raise `PermissionError` if `(table, column)` is `EX_POST_FORBIDDEN` or unknown."""
    lookup: Dict[Tuple[str, str], ColumnAuditSpec] = {
        (spec.table, spec.column): spec for spec in V2018_COLUMN_SPECS
    }
    key = (table, column)
    if key not in lookup:
        raise KeyError(f"Unregistered column {key!r} — Stage 0 qualification required before use")
    spec = lookup[key]
    if spec.availability == EX_POST_FORBIDDEN:
        raise PermissionError(
            f"Causal leakage violation: {table}.{column} is EX_POST_FORBIDDEN ({spec.rationale})"
        )
