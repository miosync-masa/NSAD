"""Strictly Causal Command-Context & Telemetry Stream Adapter for Alibaba Cluster Traces.

Enforces causal prefix invariance (`c_t` depends ONLY on events occurring at `<= t`):
  - Container placement state at `t` uses causal Last-Observation-Carried-Forward (LOCF) over
    `container_meta` rows with `time_stamp <= t`.
  - Active batch command state at `t` includes an instance `i` iff `0 < start_time_i <= t` and
    it has NOT yet terminated at or before `t` (`end_time_i <= 0` or `end_time_i > t`).
    Crucially, while `end_time_i > t`, the adapter NEVER reads `end_time_i`'s numeric value,
    remaining duration `end_time_i - t`, final `status`, `total_seq_no`, or ex-post `cpu_avg`/
    `cpu_max`/`mem_avg`/`mem_max`!
  - Termination edges (`last_batch_end_ts`) update ONLY once `0 < end_time_i <= t` has already passed.
  - All continuous resource tier boundaries (`ref_active_pcpu_median`, `ref_active_pcpu_p80`,
    `ref_container_creq_nominal`) are calibrated STRICTLY on the Reference window `[0, t_ref_end)`
    and frozen thereafter for Calibration and Evaluation.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import heapq
import math
import statistics
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .causal_schema import (
    V2018_ALL_7_TELEMETRY_NAMES,
    V2018_CORE_5_TELEMETRY_NAMES,
    assert_column_causal_admissible,
    sanitize_v2018_telemetry_row,
)


@dataclass(frozen=True)
class CausalBatchInterval:
    """A priori command parameters of one batch instance dispatched onto a host machine."""

    start_time: int
    completion_edge_time: Optional[int]  # Observable ONLY once `0 < completion_edge_time <= t`
    task_type: str                       # '1'..'12' or 'unk'
    dag_stage: str                       # 'M' (Map), 'R' (Reduce), 'J' (Join), 'I' (Independent)
    plan_cpu: float                      # 100.0 = 1 core (0.0 if unspecified in batch_task)
    plan_mem: float                      # [0, 100] normalized
    instance_num: int                    # planned task parallelism
    seq_no: int                          # attempt index known at start_time
    has_explicit_plan: bool


@dataclass(frozen=True)
class CausalContainerEvent:
    """Causal container lifecycle state update on a host machine at `time_stamp`."""

    time_stamp: int
    container_id: str
    app_du: str
    status: str         # 'started' | 'stopped' | 'allocated' | 'unknow'
    cpu_request: float  # 100.0 = 1 core
    cpu_limit: float
    mem_size: float


@dataclass(frozen=True)
class FrozenContextQuantiles:
    """Reference-only frozen boundaries for discretizing continuous resource requests."""

    t_ref_end: int
    ref_active_pcpu_p50: float
    ref_active_pcpu_p85: float
    ref_container_creq_nominal: float
    ref_active_lease_sec: int = 1800


@dataclass
class CausalMachineStream:
    """Time-ordered machine telemetry `X` paired with strictly causal command state & tags."""

    machine_id: str
    timestamps: np.ndarray                 # (N,) int64 monotonic strictly increasing
    X: np.ndarray                          # (N, d) float64 with sentinels mapped to NaN
    feature_names: Tuple[str, ...]
    duplicate_timestamps_dropped: int
    quantiles: FrozenContextQuantiles
    # Per-frame causal command observables (all strictly causal at `timestamps[i]`):
    active_batch_count: np.ndarray         # (N,) int32
    active_batch_plan_cpu: np.ndarray      # (N,) float64
    active_batch_plan_mem: np.ndarray      # (N,) float64
    active_container_count: np.ndarray     # (N,) int32
    active_container_cpu_req: np.ndarray   # (N,) float64
    active_container_mem_req: np.ndarray   # (N,) float64
    dominant_dag_stage: List[str]          # len N: 'none' | 'M' | 'R' | 'J' | 'I'
    dominant_task_type: List[str]          # len N
    elapsed_since_batch_start: np.ndarray  # (N,) int64 seconds (>= 0, or 10**9 if none yet)
    elapsed_since_batch_end: np.ndarray    # (N,) int64 seconds (>= 0, or 10**9 if none yet)
    batch_start_edge_mask: np.ndarray      # (N,) bool: >=1 instance started in (t_{i-1}, t_i]
    batch_end_edge_mask: np.ndarray        # (N,) bool: >=1 instance ended in (t_{i-1}, t_i]
    container_change_edge_mask: np.ndarray # (N,) bool: container placement changed in (t_{i-1}, t_i]
    # Candidate causal tag sequences:
    tags_by_schema: Dict[str, List[str]]


def classify_dag_stage(task_name: str) -> str:
    """Extract a priori DAG stage from `batch_task.task_name`."""
    if not task_name:
        return "I"
    if task_name.startswith("task_"):
        return "I"
    c0 = task_name[0]
    if c0 in ("M", "R", "J"):
        return c0
    return "I"


def build_causal_machine_stream(
    machine_id: str,
    raw_usage_rows: Sequence[Tuple[int, Sequence[str]]],
    container_events: Sequence[CausalContainerEvent],
    batch_intervals: Sequence[CausalBatchInterval],
    *,
    t_ref_end: int = 259200,
    use_all_7_channels: bool = False,
) -> CausalMachineStream:
    """Reconstruct strictly causal telemetry + command-context stream for one machine."""
    # Verify governance registry allows every command field we touch
    for tbl, col in (
        ("v2018.container_meta", "status"),
        ("v2018.container_meta", "cpu_request"),
        ("v2018.container_meta", "mem_size"),
        ("v2018.batch_task", "plan_cpu"),
        ("v2018.batch_task", "plan_mem"),
        ("v2018.batch_task", "task_type"),
        ("v2018.batch_task", "task_name"),
        ("v2018.batch_instance", "start_time"),
        ("v2018.batch_instance", "seq_no"),
    ):
        assert_column_causal_admissible(tbl, col)

    sorted_usage = sorted(raw_usage_rows, key=lambda r: int(r[0]))
    dedup_ts: List[int] = []
    dedup_x: List[np.ndarray] = []
    dup_dropped = 0
    for ts_raw, fields7 in sorted_usage:
        ts_i = int(ts_raw)
        if dedup_ts and dedup_ts[-1] == ts_i:
            dup_dropped += 1
            continue
        dedup_ts.append(ts_i)
        dedup_x.append(
            sanitize_v2018_telemetry_row(tuple(str(s) for s in fields7), use_all_7=use_all_7_channels)
        )

    n = len(dedup_ts)
    fnames = V2018_ALL_7_TELEMETRY_NAMES if use_all_7_channels else V2018_CORE_5_TELEMETRY_NAMES
    ts_arr = np.asarray(dedup_ts, dtype=np.int64)
    X_arr = np.stack(dedup_x, axis=0) if n > 0 else np.empty((0, len(fnames)), dtype=np.float64)

    c_evs = sorted(container_events, key=lambda e: int(e.time_stamp))
    b_ivs = sorted(
        [iv for iv in batch_intervals if iv.start_time > 0],
        key=lambda iv: int(iv.start_time),
    )

    # Calibrate causal maximum active lease STRICTLY from instances that BOTH started and
    # completed inside Reference `[0, t_ref_end)` (zero future leakage!). Any instance whose
    # trace stop event was dropped (`end_time <= 0`, 3,118,461 rows cluster-wide) or not observed
    # within `tau_lease_ref` expires silently without emitting a synthetic completion edge.
    ref_completed_durs = sorted(
        int(iv.completion_edge_time) - int(iv.start_time)
        for iv in b_ivs
        if iv.completion_edge_time is not None
        and 0 < int(iv.start_time) <= int(iv.completion_edge_time) < int(t_ref_end)
    )
    if ref_completed_durs:
        p999_idx = int(0.999 * (len(ref_completed_durs) - 1))
        tau_lease_ref = max(900, min(7200, int(ref_completed_durs[p999_idx])))
    else:
        tau_lease_ref = 1800

    act_b_cnt = np.zeros(n, dtype=np.int32)
    act_b_pcpu = np.zeros(n, dtype=np.float64)
    act_b_pmem = np.zeros(n, dtype=np.float64)
    act_c_cnt = np.zeros(n, dtype=np.int32)
    act_c_creq = np.zeros(n, dtype=np.float64)
    act_c_mreq = np.zeros(n, dtype=np.float64)
    dom_stage: List[str] = ["none"] * n
    dom_ttype: List[str] = ["none"] * n
    el_start = np.full(n, 10**9, dtype=np.int64)
    el_end = np.full(n, 10**9, dtype=np.int64)
    b_start_edge = np.zeros(n, dtype=bool)
    b_end_edge = np.zeros(n, dtype=bool)
    c_chg_edge = np.zeros(n, dtype=bool)

    c_idx = 0
    active_cont: Dict[str, Tuple[str, float, float, float]] = {}
    prev_c_sig: Optional[Tuple[int, float]] = None

    b_idx = 0
    # Heap stores `(eff_end_ts, tie_idx, plan_cpu, plan_mem, dag_stage, task_type, has_real_end)`
    # NOTE: `eff_end_ts` is popped ONLY when `eff_end_ts <= ts`! While `eff_end_ts > ts`,
    # its value is never read or used anywhere in state or tag computation!
    active_heap: List[Tuple[int, int, float, float, str, str, bool]] = []
    cur_pcpu = 0.0
    cur_pmem = 0.0
    stage_cnt: Counter[str] = Counter()
    ttype_cnt: Counter[str] = Counter()
    last_start = -1
    last_end = -1
    tie_counter = 0

    for i in range(n):
        ts = int(ts_arr[i])

        # 1. Causal container updates at `time_stamp <= ts`
        while c_idx < len(c_evs) and c_evs[c_idx].time_stamp <= ts:
            ev = c_evs[c_idx]
            c_idx += 1
            if ev.status == "started":
                active_cont[ev.container_id] = (
                    ev.app_du,
                    float(ev.cpu_request),
                    float(ev.cpu_limit),
                    float(ev.mem_size),
                )
            else:
                active_cont.pop(ev.container_id, None)

        c_cnt_now = len(active_cont)
        c_creq_now = sum(v[1] for v in active_cont.values())
        c_mreq_now = sum(v[3] for v in active_cont.values())
        c_sig = (c_cnt_now, round(c_creq_now, 2))
        if prev_c_sig is not None and c_sig != prev_c_sig:
            c_chg_edge[i] = True
        prev_c_sig = c_sig

        # 2. Expire batch instances whose completion edge or unrenewed lease has ALREADY passed (`eff_end <= ts`)
        ended_here = False
        while active_heap and active_heap[0][0] <= ts:
            end_t, _tie, pc, pm, stg, tt, has_real = heapq.heappop(active_heap)
            cur_pcpu = max(0.0, cur_pcpu - pc)
            cur_pmem = max(0.0, cur_pmem - pm)
            stage_cnt[stg] -= 1
            if stage_cnt[stg] <= 0:
                stage_cnt.pop(stg, None)
            ttype_cnt[tt] -= 1
            if ttype_cnt[tt] <= 0:
                ttype_cnt.pop(tt, None)
            if has_real:
                ended_here = True
                if end_t > last_end:
                    last_end = end_t

        # 3. Admit batch instances starting at `start_time <= ts`
        started_here = False
        while b_idx < len(b_ivs) and b_ivs[b_idx].start_time <= ts:
            iv = b_ivs[b_idx]
            b_idx += 1
            if iv.completion_edge_time is not None and 0 < iv.completion_edge_time < iv.start_time:
                continue
            started_here = True
            if iv.start_time > last_start:
                last_start = iv.start_time
            lease_deadline = int(iv.start_time) + tau_lease_ref
            has_real = (
                iv.completion_edge_time is not None
                and 0 < int(iv.completion_edge_time) <= lease_deadline
            )
            eff_end = int(iv.completion_edge_time) if has_real else lease_deadline
            if eff_end <= ts:
                # Started and already finished (or lease-expired) between previous sample and `ts`
                if has_real:
                    ended_here = True
                    if eff_end > last_end:
                        last_end = eff_end
                continue
            tie_counter += 1
            heapq.heappush(
                active_heap,
                (eff_end, tie_counter, iv.plan_cpu, iv.plan_mem, iv.dag_stage, iv.task_type, has_real),
            )
            cur_pcpu += iv.plan_cpu
            cur_pmem += iv.plan_mem
            stage_cnt[iv.dag_stage] += 1
            ttype_cnt[iv.task_type] += 1

        if i > 0 and started_here:
            b_start_edge[i] = True
        if i > 0 and ended_here:
            b_end_edge[i] = True

        act_c_cnt[i] = c_cnt_now
        act_c_creq[i] = c_creq_now
        act_c_mreq[i] = c_mreq_now
        act_b_cnt[i] = len(active_heap)
        act_b_pcpu[i] = cur_pcpu
        act_b_pmem[i] = cur_pmem
        if stage_cnt:
            dom_stage[i] = sorted(stage_cnt.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        if ttype_cnt:
            dom_ttype[i] = sorted(ttype_cnt.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        if last_start >= 0:
            el_start[i] = ts - last_start
        if last_end >= 0:
            el_end[i] = ts - last_end

    # Fit frozen resource request quantiles STRICTLY on Reference `[0, t_ref_end)`
    ref_mask = ts_arr < int(t_ref_end)
    ref_active_pcpu = [
        float(act_b_pcpu[i]) for i in range(n) if bool(ref_mask[i]) and act_b_cnt[i] > 0
    ]
    if ref_active_pcpu:
        ref_active_pcpu.sort()
        na = len(ref_active_pcpu)
        p50 = float(ref_active_pcpu[na // 2])
        p85 = float(ref_active_pcpu[int(0.85 * (na - 1))])
    else:
        p50 = 150.0
        p85 = 400.0

    ref_creq = [float(act_c_creq[i]) for i in range(n) if bool(ref_mask[i])]
    c_nom = float(statistics.median(ref_creq)) if ref_creq else 0.0

    quantiles = FrozenContextQuantiles(
        t_ref_end=int(t_ref_end),
        ref_active_pcpu_p50=p50,
        ref_active_pcpu_p85=max(p85, p50 + 50.0),
        ref_container_creq_nominal=c_nom,
        ref_active_lease_sec=tau_lease_ref,
    )

    # Construct strictly causal tag schemas
    tags_c1: List[str] = []
    tags_c2: List[str] = []
    tags_c3: List[str] = []
    tags_c4: List[str] = []
    tags_c5: List[str] = []

    for i in range(n):
        nb = int(act_b_cnt[i])
        pc = float(act_b_pcpu[i])
        cc = float(act_c_creq[i])
        stg = dom_stage[i]
        ds = int(el_start[i])
        de = int(el_end[i])

        # C1: Binary batch presence
        t1 = "batch_idle" if nb == 0 else "batch_active"

        # C2: 3-tier causal planned batch CPU tier (edges frozen in Reference!)
        if nb == 0:
            t2 = "tier0_idle"
        elif pc <= quantiles.ref_active_pcpu_p50:
            t2 = "tier1_std_batch"
        else:
            t2 = "tier2_high_batch"

        # C3: DAG stage / workload family
        if nb == 0:
            t3 = "idle"
        elif stg == "M":
            t3 = "dag_map"
        elif stg in ("R", "J"):
            t3 = "dag_reduce_join"
        else:
            t3 = "independent_task"

        # C4: Container commitment band x batch tier
        if abs(cc - c_nom) <= 200.0:
            c_band = "cont_nominal"
        elif cc < c_nom - 200.0:
            c_band = "cont_reduced"
        else:
            c_band = "cont_elevated"
        t4 = f"{c_band}|{t2}"

        # C5: Causal lifecycle phase x batch tier
        if nb > 0 and ds <= 30:
            ph = "onset_0_30s"
        elif nb > 0:
            ph = "steady_active"
        elif de <= 60:
            ph = "settling_0_60s"
        else:
            ph = "settled_idle"
        t5 = f"{t2}|{ph}"

        tags_c1.append(t1)
        tags_c2.append(t2)
        tags_c3.append(t3)
        tags_c4.append(t4)
        tags_c5.append(t5)

    return CausalMachineStream(
        machine_id=machine_id,
        timestamps=ts_arr,
        X=X_arr,
        feature_names=fnames,
        duplicate_timestamps_dropped=dup_dropped,
        quantiles=quantiles,
        active_batch_count=act_b_cnt,
        active_batch_plan_cpu=act_b_pcpu,
        active_batch_plan_mem=act_b_pmem,
        active_container_count=act_c_cnt,
        active_container_cpu_req=act_c_creq,
        active_container_mem_req=act_c_mreq,
        dominant_dag_stage=dom_stage,
        dominant_task_type=dom_ttype,
        elapsed_since_batch_start=el_start,
        elapsed_since_batch_end=el_end,
        batch_start_edge_mask=b_start_edge,
        batch_end_edge_mask=b_end_edge,
        container_change_edge_mask=c_chg_edge,
        tags_by_schema={
            "C1_batch_presence": tags_c1,
            "C2_batch_plan_tier": tags_c2,
            "C3_dag_stage_family": tags_c3,
            "C4_container_x_batch_tier": tags_c4,
            "C5_phase_x_batch_tier": tags_c5,
        },
    )
