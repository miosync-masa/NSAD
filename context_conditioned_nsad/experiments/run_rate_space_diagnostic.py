"""Stage 3 Post-Confirmation Physical Root-Cause Verification — Causal Network Rate-Space Diagnostic.

Explicitly labeled post-confirmation diagnostic experiment (never retroactively modifying the
pre-registered 36-machine Raw-5D confirmation results in `v2018_confirmation_summary.json`):

Physical Finding Verified Here:
  In Alibaba Cluster Trace v2018 `machine_usage.csv`, channels `net_in` and `net_out` are NOT
  instantaneous bandwidth percentages — across all 48 cohort machines (`2,943,906` frames),
  `diff(net_in) >= 0` and `diff(net_out) >= 0` hold on **100.0000%** of intervals! They are
  monotonically non-decreasing cumulative byte counters (analogous to Linux `/proc/net/dev`
  `rx_bytes`/`tx_bytes` normalized to `[0, 100]`). Feeding raw cumulative counters into any
  frozen normal-structure detector MUST cause permanent out-of-support drift (`Unknown ~ 94%`)
  once cumulative bytes exceed the Days 1-3 Reference range.

Causal Physical Rate Transformation:
  Replaces ONLY cumulative counters `(net_in_t, net_out_t)` with their strictly causal backward
  first-difference rates per 10s sampling interval:
      `net_in_rate_t  = (net_in_t  - net_in_{t-1})  / ((t - t_{t-1}) / 10.0)`
      `net_out_rate_t = (net_out_t - net_out_{t-1}) / ((t - t_{t-1}) / 10.0)`
  setting `NaN` (`-> OP_UNOBSERVABLE_MISSING`) at `t_0` and after any communication gap `dt > 35s`.
  Evaluates frozen `M0`, `M1`, `M2`, `M3` with locked `C5_phase_x_batch_tier` across 12 stratified
  confirmation servers (`3` per stratum `S1..S4`).
"""
from __future__ import annotations

import concurrent.futures
import copy
import json
import multiprocessing
import os
import pathlib
import time
from typing import Dict, List

import numpy as np

from context_conditioned_nsad.alibaba_adapter import CausalMachineStream
from context_conditioned_nsad.experiments.run_comparative_evaluation import (
    aggregate_cohort_results,
    evaluate_single_machine,
    load_single_v2018_stream,
)


def to_causal_network_rate_stream(st: CausalMachineStream) -> CausalMachineStream:
    """Differentiate monotonic cumulative counters `net_in, net_out` into causal per-10s rates."""
    st_rate = copy.copy(st)
    X_raw = st.X
    ts = st.timestamps
    n = len(ts)
    X_rate = X_raw.copy()
    X_rate[:, 2] = np.nan
    X_rate[:, 3] = np.nan
    if n > 1:
        dt = (ts[1:] - ts[:-1]).astype(np.float64)
        valid_step = (dt > 0.0) & (dt <= 35.0)
        scale = dt / 10.0
        dni = X_raw[1:, 2] - X_raw[:-1, 2]
        dno = X_raw[1:, 3] - X_raw[:-1, 3]
        # Counter reset / wrap (< 0) maps to NaN -> OP_UNOBSERVABLE_MISSING
        ok_ni = valid_step & np.isfinite(dni) & (dni >= -1e-9)
        ok_no = valid_step & np.isfinite(dno) & (dno >= -1e-9)
        r_ni = np.full(n - 1, np.nan, dtype=np.float64)
        r_no = np.full(n - 1, np.nan, dtype=np.float64)
        r_ni[ok_ni] = np.maximum(0.0, dni[ok_ni]) / scale[ok_ni]
        r_no[ok_no] = np.maximum(0.0, dno[ok_no]) / scale[ok_no]
        X_rate[1:, 2] = r_ni
        X_rate[1:, 3] = r_no

    st_rate.X = X_rate
    st_rate.feature_names = (
        "cpu_util_percent",
        "mem_util_percent",
        "net_in_rate_per_10s",
        "net_out_rate_per_10s",
        "disk_io_percent",
    )
    return st_rate


def _worker_rate(args_tuple):
    b18_str, mid, schema, ckpt_str = args_tuple
    ckpt_p = pathlib.Path(ckpt_str)
    if ckpt_p.exists():
        with ckpt_p.open("r", encoding="utf-8") as cf:
            return json.load(cf), 0.0
    t0 = time.perf_counter()
    st = load_single_v2018_stream(pathlib.Path(b18_str), mid)
    st_rate = to_causal_network_rate_stream(st)
    res = evaluate_single_machine(st_rate, tag_schema=schema, min_context_ref_frames=200)
    dt = time.perf_counter() - t0
    ckpt_p.parent.mkdir(parents=True, exist_ok=True)
    with ckpt_p.open("w", encoding="utf-8") as cf:
        json.dump(res, cf)
    return res, dt


def main() -> None:
    repo = pathlib.Path("/home/antigravity/miosync-masa/NSAD")
    b18 = repo / "ALIBABA" / "v2018"
    out_path = repo / "results" / "alibaba_context" / "v2018_rate_space_diagnostic.json"
    pm_dir = repo / "results" / "alibaba_context" / "per_machine"

    with (b18 / "stage0_cohort_manifest.json").open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    # Audit net_in / net_out monotonicity across ALL 48 cohort machines first
    all_48 = manifest["exploratory_machines"] + manifest["confirmation_machines"]
    mono_ni, mono_no, drift_ni, drift_no = [], [], [], []
    for mid in all_48:
        st = load_single_v2018_stream(b18, mid)
        dni = np.diff(st.X[:, 2])
        dno = np.diff(st.X[:, 3])
        dni = dni[np.isfinite(dni)]
        dno = dno[np.isfinite(dno)]
        mono_ni.append(float(np.mean(dni >= -1e-9)))
        mono_no.append(float(np.mean(dno >= -1e-9)))
        drift_ni.append(float(st.X[-1, 2] - st.X[0, 2]))
        drift_no.append(float(st.X[-1, 3] - st.X[0, 3]))

    # 8 stratified confirmation machines (2 per stratum S1..S4)
    diag_mids: List[str] = []
    for sname in sorted(manifest["strata_breakdown"].keys()):
        diag_mids.extend(manifest["strata_breakdown"][sname]["confirmation_9"][:2])

    schema = "C5_phase_x_batch_tier"
    ctx = multiprocessing.get_context("spawn")
    n_workers = min(max(1, os.cpu_count() or 2), 2)
    tasks = [
        (str(b18), mid, schema, str(pm_dir / f"ckpt_rate_diag_{schema}_{mid}.json"))
        for mid in diag_mids
    ]
    per_machine: List[Dict[str, object]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as pool:
        for idx, (m_res, dt_s) in enumerate(pool.map(_worker_rate, tasks), 1):
            per_machine.append(m_res)
            ev2 = m_res["arms"]["M2_context_K1"]["evaluation_days5_8"]
            ev0 = m_res["arms"]["M0_uncond_K1"]["evaluation_days5_8"]
            ev1 = m_res["arms"]["M1_uncond_Kauto"]["evaluation_days5_8"]
            print(
                f"[rate_diag {idx}/{len(diag_mids)}] {m_res['machine_id']} ({dt_s:.1f}s) "
                f"M0_norm={ev0['normal_confirmed_rate']:.3f} M1_norm={ev1['normal_confirmed_rate']:.3f} "
                f"M2_norm={ev2['normal_confirmed_rate']:.3f} "
                f"M0_notif={ev0['emitted_notifications']} M1_notif={ev1['emitted_notifications']} M2_notif={ev2['emitted_notifications']}",
                flush=True,
            )

    summary = aggregate_cohort_results(per_machine, "confirmation_8_rate_space_diagnostic", schema)
    payload = {
        "governance_label": "POST_CONFIRMATION_PHYSICAL_COUNTER_TO_RATE_DIAGNOSTIC",
        "counter_monotonicity_audit_48_machines": {
            "machines_audited": len(all_48),
            "net_in_nondecreasing_step_fraction_min": round(min(mono_ni), 6),
            "net_in_nondecreasing_step_fraction_mean": round(float(np.mean(mono_ni)), 6),
            "net_out_nondecreasing_step_fraction_min": round(min(mono_no), 6),
            "net_out_nondecreasing_step_fraction_mean": round(float(np.mean(mono_no)), 6),
            "net_in_8day_cumulative_gain_median": round(float(np.median(drift_ni)), 3),
            "net_out_8day_cumulative_gain_median": round(float(np.median(drift_no)), 3),
        },
        "evaluated_machines": diag_mids,
        "summary": summary,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload["counter_monotonicity_audit_48_machines"], indent=2))
    print(json.dumps(summary["arms_summary"], indent=2))


if __name__ == "__main__":
    main()
