"""Independent M0-M3 evaluation on the pre-registered NEW 36-machine confirmation cohort.

Settings are the frozen ones, unchanged: schema `C5_phase_x_batch_tier`,
`min_context_ref_frames = 200`, reference `ts < 259200` (days 1-3), calibration
`259200 <= ts < 345600` (day 4), evaluation `ts >= 345600` (days 5-8), K=1 for M0/M2 and
K='auto' for M1/M3. No threshold or schema is re-selected.

Two things are done differently from the runner under test, both deliberate and both recorded:

  1. The causal rate transform selects `net_in` / `net_out` BY NAME from `feature_names`
     instead of by hardcoded column index 2 and 3. Same arithmetic, same causality rules
     (backward difference, measured dt, NaN at t0 / dt<=0 / dt>35s / non-finite / negative).
  2. The dispersion metrics (VRR / SDR) are computed on ONE frame set shared by every arm --
     the intersection of the arms' observable masks -- and, separately, on each arm's own
     observable mask, so the size of the frame-set mismatch in the runner under test can be
     quantified rather than assumed. Both aggregations (unit-weighted trace and equal-channel)
     are reported for both frame sets.

Every rate denominator is stated in the output.
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from context_conditioned_nsad.alibaba_adapter import (
    CausalBatchInterval,
    CausalContainerEvent,
    CausalMachineStream,
    build_causal_machine_stream,
)
from context_conditioned_nsad.engine import (
    ContextConditionedNSADEngine,
    build_frozen_unconditioned_engine,
    fit_context_conditioned_bundle,
)
from context_conditioned_nsad.metrics import compute_conditioning_dispersion_metrics

T_REF_END = 259_200
T_CAL_END = 345_600
TAG_SCHEMA = "C5_phase_x_batch_tier"
MIN_CONTEXT_REF_FRAMES = 200
CHUNK = 2048
REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]

RATE_SUFFIX = "_rate_per_10s"
MAX_DT_SEC = 35.0
NOMINAL_DT_SEC = 10.0


# ----------------------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------------------
def load_stream(data_dir: pathlib.Path, mid: str) -> CausalMachineStream:
    usage_rows: List[Tuple[int, List[str]]] = []
    with (data_dir / f"{mid}_usage.csv").open("r", encoding="utf-8") as f:
        for r in csv.reader(f):
            if len(r) == 9 and r[0] == mid:
                usage_rows.append((int(float(r[1])), r[2:]))

    cont: List[CausalContainerEvent] = []
    with (data_dir / "container_meta.csv").open("r", encoding="utf-8") as f:
        for r in csv.reader(f):
            if len(r) == 8 and r[1] == mid:
                cont.append(
                    CausalContainerEvent(
                        time_stamp=int(r[2]), container_id=r[0], app_du=r[3], status=r[4],
                        cpu_request=float(r[5]), cpu_limit=float(r[6]), mem_size=float(r[7]),
                    )
                )

    ivs: List[CausalBatchInterval] = []
    ipath = data_dir / f"{mid}_intervals.csv"
    if ipath.exists():
        with ipath.open("r", encoding="utf-8") as f:
            for line in f:
                p = line.rstrip("\r\n").split(",")
                if len(p) != 10 or p[0] != mid:
                    continue
                e_ts = int(p[2])
                ivs.append(
                    CausalBatchInterval(
                        start_time=int(p[1]),
                        completion_edge_time=(e_ts if e_ts > 0 else None),
                        task_type=p[3], dag_stage=p[4],
                        plan_cpu=float(p[5]), plan_mem=float(p[6]),
                        instance_num=int(p[7]), seq_no=int(p[8]),
                        has_explicit_plan=(p[9] == "1"),
                    )
                )
    return build_causal_machine_stream(
        mid, usage_rows, cont, ivs, t_ref_end=T_REF_END, use_all_7_channels=False
    )


# ----------------------------------------------------------------------------------------
# Causal rate transform, selecting channels BY NAME
# ----------------------------------------------------------------------------------------
def to_causal_rate_stream(
    st: CausalMachineStream, channels: Sequence[str] = ("net_in", "net_out")
) -> Tuple[CausalMachineStream, Dict[str, object]]:
    import copy

    names = list(st.feature_names)
    idx = [names.index(c) for c in channels if c in names]
    missing = [c for c in channels if c not in names]
    out = copy.copy(st)
    X = st.X.copy()
    ts = st.timestamps
    n = len(ts)
    audit: Dict[str, object] = {
        "channels_converted": [names[j] for j in idx],
        "channels_requested_but_absent": missing,
        "selected_by": "feature_names lookup, not a hardcoded column index",
    }
    for j in idx:
        X[:, j] = np.nan
    if n > 1 and idx:
        dt = (ts[1:] - ts[:-1]).astype(np.float64)
        valid = (dt > 0.0) & (dt <= MAX_DT_SEC)
        scale = dt / NOMINAL_DT_SEC
        stats: Dict[str, Dict[str, int]] = {}
        for j in idx:
            d = st.X[1:, j] - st.X[:-1, j]
            ok = valid & np.isfinite(d) & (d >= -1e-9)
            r = np.full(n - 1, np.nan, dtype=np.float64)
            r[ok] = np.maximum(0.0, d[ok]) / scale[ok]
            X[1:, j] = r
            stats[names[j]] = {
                "steps_total": int(n - 1),
                "steps_converted": int(ok.sum()),
                "steps_nan_duplicate_or_backward_ts": int((dt <= 0.0).sum()),
                "steps_nan_comm_gap_over_35s": int((dt > MAX_DT_SEC).sum()),
                "steps_nan_nonfinite_diff": int((~np.isfinite(d)).sum()),
                "steps_nan_negative_diff_counter_reset": int(
                    (np.isfinite(d) & (d < -1e-9)).sum()
                ),
                "steps_strictly_positive_diff": int(
                    (np.isfinite(d) & (d > 1e-9)).sum()
                ),
                "nondecreasing_step_fraction": round(
                    float(np.mean(d[np.isfinite(d)] >= -1e-9)) if np.any(np.isfinite(d)) else float("nan"),
                    6,
                ),
                "strictly_positive_step_fraction": round(
                    float(np.mean(d[np.isfinite(d)] > 1e-9)) if np.any(np.isfinite(d)) else float("nan"),
                    6,
                ),
            }
        audit["per_channel"] = stats
    out.X = X
    out.feature_names = tuple(
        (nm + RATE_SUFFIX) if k in idx else nm for k, nm in enumerate(names)
    )
    return out, audit


# ----------------------------------------------------------------------------------------
# Streaming helpers
# ----------------------------------------------------------------------------------------
_COLLECT = (
    "observable_mask", "hold_mask", "normal_confirmed_mask", "gate1_binary",
    "gate1_unknown_mask", "realtime_flagged", "realtime_stage2_flagged",
    "frozen_cumulative_ledger", "gate1_regimes",
)


def _run(eng, X, tags, fids, ts) -> Dict[str, object]:
    acc: Dict[str, list] = {k: [] for k in _COLLECT}
    n_notif = 0
    n_eps = 0
    t0 = time.perf_counter()
    for a in range(0, len(X), CHUNK):
        b = min(len(X), a + CHUNK)
        if tags is None:
            r = eng.process_chunk(X[a:b], frame_ids=fids[a:b], timestamps=ts[a:b])
        else:
            r = eng.process_chunk(
                X[a:b], list(tags[a:b]), frame_ids=fids[a:b], timestamps=ts[a:b]
            )
        for k in _COLLECT:
            acc[k].append(np.asarray(getattr(r, k)))
        n_notif += len(r.emitted_notifications)
        n_eps += len(r.diagnosed_episodes)
    fl = eng.flush()
    n_notif += len(fl.get("realtime_emitted_notifications", []))
    n_eps += len(fl.get("realtime_episodes", []))
    out: Dict[str, object] = {k: np.concatenate(v) if v else np.empty(0) for k, v in acc.items()}
    out["emitted_notifications"] = n_notif
    out["diagnosed_episodes"] = n_eps
    out["seconds"] = time.perf_counter() - t0
    return out


def _arm_rates(o: Dict[str, object], n_frames: int) -> Dict[str, object]:
    obs = o["observable_mask"].astype(bool)
    hold = o["hold_mask"].astype(bool)
    den = int(obs.sum())
    base: Dict[str, object] = {
        "frames_in_period": int(n_frames),
        "observable_frames": den,
        "hold_frames": int(hold.sum()),
        "context_coverage_observable_over_frames": round(den / max(1, n_frames), 6),
        "hold_rate_over_frames": round(int(hold.sum()) / max(1, n_frames), 6),
        "emitted_notifications": int(o["emitted_notifications"]),
        "diagnosed_episodes": int(o["diagnosed_episodes"]),
        "denominator_note": "all rates below are per OBSERVABLE frame in the period",
    }
    if den == 0:
        return base
    base.update({
        "unknown_rate": round(float(o["gate1_unknown_mask"].astype(bool)[obs].mean()), 6),
        "normal_confirmed_rate": round(
            float(o["normal_confirmed_mask"].astype(bool)[obs].mean()), 6
        ),
        "gate1_binary_firing_rate": round(float((o["gate1_binary"] > 0)[obs].mean()), 6),
        "gate2_ortho_firing_rate": round(float(o["realtime_flagged"].astype(bool)[obs].mean()), 6),
        "gate2_stage2_firing_rate": round(
            float(o["realtime_stage2_flagged"].astype(bool)[obs].mean()), 6
        ),
    })
    led = o["frozen_cumulative_ledger"]
    fin = led[np.isfinite(led)]
    if fin.size:
        base["frozen_cumulative_ledger_final"] = round(float(fin[-1]), 4)
        base["frozen_cumulative_ledger_monotone"] = bool(np.all(np.diff(fin) >= -1e-9))
    return base


def _dispersion(X: np.ndarray, tags: Sequence[str], mask: np.ndarray) -> Dict[str, object]:
    d = compute_conditioning_dispersion_metrics(
        X[mask], [tags[i] for i in np.flatnonzero(mask)]
    )
    return {
        "n_valid_frames": d["n_valid_frames"],
        "n_supported_groups": d["n_supported_groups"],
        "supported_frame_fraction": round(float(d.get("supported_frame_fraction", float("nan"))), 6),
        "trace_vrr": round(float(d["trace_vrr"]), 6),
        "trace_sdr": round(float(d["trace_sdr"]), 6),
        "mean_channel_vrr": round(float(d["mean_channel_vrr"]), 6),
        "mean_channel_sdr": round(float(d["mean_channel_sdr"]), 6),
        "per_channel_vrr": [round(float(x), 6) for x in d["per_channel_vrr"]],
    }


def evaluate_machine(st: CausalMachineStream, *, rate_space: bool) -> Dict[str, object]:
    rate_audit: Dict[str, object] = {}
    if rate_space:
        st, rate_audit = to_causal_rate_stream(st)

    ts = st.timestamps
    X = st.X
    tags = st.tags_by_schema[TAG_SCHEMA]
    ref = np.where(ts < T_REF_END)[0]
    cal = np.where((ts >= T_REF_END) & (ts < T_CAL_END))[0]
    ev = np.where(ts >= T_CAL_END)[0]
    if len(ref) < 400 or len(ev) < 400:
        return {"machine_id": st.machine_id, "skipped": "insufficient reference or evaluation frames",
                "ref_frames": int(len(ref)), "eval_frames": int(len(ev))}

    X_ref, tags_ref = X[ref], [tags[i] for i in ref]
    X_ev, tags_ev = X[ev], [tags[i] for i in ev]
    X_cal, tags_cal = X[cal], [tags[i] for i in cal]
    f_cal, t_cal = cal.astype(np.int64), ts[cal].astype(np.float64)
    f_ev, t_ev = ev.astype(np.int64), ts[ev].astype(np.float64)

    eng0, meta0 = build_frozen_unconditioned_engine(
        X_ref, K=1, feature_names=st.feature_names, expected_sampling_interval=10.0,
        floor_holdout_fraction=0.25, random_state=0, enable_retrospective_v51_triage=False,
    )
    eng1, meta1 = build_frozen_unconditioned_engine(
        X_ref, K="auto", feature_names=st.feature_names, expected_sampling_interval=10.0,
        floor_holdout_fraction=0.25, random_state=0, enable_retrospective_v51_triage=False,
    )
    b2 = fit_context_conditioned_bundle(
        X_ref, tags_ref, arm_name="M2", K_per_context=1, feature_names=st.feature_names,
        min_context_ref_frames=MIN_CONTEXT_REF_FRAMES, floor_holdout_fraction=0.25,
        random_state=0,
    )
    b3 = fit_context_conditioned_bundle(
        X_ref, tags_ref, arm_name="M3", K_per_context="auto", feature_names=st.feature_names,
        min_context_ref_frames=MIN_CONTEXT_REF_FRAMES, floor_holdout_fraction=0.25,
        random_state=0,
    )
    eng2 = ContextConditionedNSADEngine(
        b2, expected_sampling_interval=10.0, enable_retrospective_v51_triage=False
    )
    eng3 = ContextConditionedNSADEngine(
        b3, expected_sampling_interval=10.0, enable_retrospective_v51_triage=False
    )

    # Day 4 calibration pass, then days 5-8 evaluation, on one continuous stateful engine each.
    _run(eng0, X_cal, None, f_cal, t_cal)
    _run(eng1, X_cal, None, f_cal, t_cal)
    _run(eng2, X_cal, tags_cal, f_cal, t_cal)
    _run(eng3, X_cal, tags_cal, f_cal, t_cal)
    o0 = _run(eng0, X_ev, None, f_ev, t_ev)
    o1 = _run(eng1, X_ev, None, f_ev, t_ev)
    o2 = _run(eng2, X_ev, tags_ev, f_ev, t_ev)
    o3 = _run(eng3, X_ev, tags_ev, f_ev, t_ev)

    arms = {
        "M0_uncond_K1": (o0, meta0),
        "M1_uncond_Kauto": (o1, meta1),
        "M2_context_K1": (o2, None),
        "M3_context_Kauto": (o3, None),
    }
    out_arms: Dict[str, object] = {}
    for name, (o, meta) in arms.items():
        rec = _arm_rates(o, len(X_ev))
        if meta is not None and isinstance(meta, dict):
            rec["model_footprint_bytes"] = int(meta.get("model_footprint_bytes", 0))
            rec["k_eff"] = int(meta.get("k_eff", -1))
        rec["seconds"] = round(float(o["seconds"]), 3)
        out_arms[name] = rec
    out_arms["M2_context_K1"]["model_footprint_bytes"] = int(b2.model_footprint_bytes())
    out_arms["M3_context_Kauto"]["model_footprint_bytes"] = int(b3.model_footprint_bytes())
    out_arms["M2_context_K1"]["supported_contexts"] = len(b2.supported_contexts)
    out_arms["M3_context_Kauto"]["supported_contexts"] = len(b3.supported_contexts)
    out_arms["M3_context_Kauto"]["total_composite_regimes"] = int(b3.total_composite_regimes)

    # Dispersion: one shared frame set for every arm, plus each arm's own mask.
    masks = {k: arms[k][0]["observable_mask"].astype(bool) for k in arms}
    shared = masks["M0_uncond_K1"].copy()
    for m in masks.values():
        shared &= m
    gmm_tags = {
        "M1_uncond_Kauto": [f"gmm_{int(r)}" for r in o1["gate1_regimes"]],
        "M3_context_Kauto": [f"ctx_reg_{int(r)}" for r in o3["gate1_regimes"]],
    }
    disp: Dict[str, object] = {
        "shared_frame_set_frames": int(shared.sum()),
        "shared_frame_set_fraction_of_eval": round(float(shared.mean()), 6),
        "note": (
            "shared_* uses the intersection of all four arms' observable masks, so the arms "
            "are compared on identical frames; own_mask_* uses each arm's own observable mask, "
            "which is what the runner under test does for M1 and M3 but not for M2."
        ),
    }
    for arm, tg in (
        ("M1_uncond_Kauto", gmm_tags["M1_uncond_Kauto"]),
        ("M2_context_K1", list(tags_ev)),
        ("M3_context_Kauto", gmm_tags["M3_context_Kauto"]),
    ):
        disp[f"shared_{arm}"] = _dispersion(X_ev, tg, shared)
        disp[f"own_mask_{arm}"] = _dispersion(X_ev, tg, masks[arm])
    disp["unmasked_M2_context_K1"] = _dispersion(
        X_ev, list(tags_ev), np.ones(len(X_ev), dtype=bool)
    )

    return {
        "machine_id": st.machine_id,
        "space": "rate" if rate_space else "counter",
        "feature_names": list(st.feature_names),
        "frames_total": int(len(X)),
        "ref_frames": int(len(ref)),
        "cal_frames": int(len(cal)),
        "eval_frames": int(len(ev)),
        "distinct_tags_reference": len(set(tags_ref)),
        "distinct_tags_evaluation": len(set(tags_ev)),
        "rate_transform_audit": rate_audit,
        "arms": out_arms,
        "dispersion": disp,
    }


def aggregate(per: List[Dict[str, object]], label: str) -> Dict[str, object]:
    ok = [r for r in per if "arms" in r]
    arms = ("M0_uncond_K1", "M1_uncond_Kauto", "M2_context_K1", "M3_context_Kauto")
    metrics = (
        "unknown_rate", "normal_confirmed_rate", "gate1_binary_firing_rate",
        "gate2_ortho_firing_rate", "gate2_stage2_firing_rate",
        "context_coverage_observable_over_frames", "hold_rate_over_frames",
    )
    summary: Dict[str, object] = {
        "label": label,
        "machines_evaluated": len(ok),
        "machines_skipped": len(per) - len(ok),
        "arms_summary": {},
        "dispersion_summary": {},
    }
    for a in arms:
        rec: Dict[str, object] = {}
        for m in metrics:
            v = [float(r["arms"][a][m]) for r in ok if m in r["arms"][a]]
            if v:
                rec[f"mean_{m}"] = round(float(np.mean(v)), 6)
                rec[f"median_{m}"] = round(float(np.median(v)), 6)
                lo, hi = np.percentile(v, [2.5, 97.5]) if len(v) > 2 else (min(v), max(v))
                rec[f"p2_5_{m}"] = round(float(lo), 6)
                rec[f"p97_5_{m}"] = round(float(hi), 6)
        rec["total_emitted_notifications"] = int(
            sum(int(r["arms"][a]["emitted_notifications"]) for r in ok)
        )
        rec["total_diagnosed_episodes"] = int(
            sum(int(r["arms"][a]["diagnosed_episodes"]) for r in ok)
        )
        rec["machines_with_any_notification"] = int(
            sum(1 for r in ok if int(r["arms"][a]["emitted_notifications"]) > 0)
        )
        led_mono = [bool(r["arms"][a].get("frozen_cumulative_ledger_monotone", True)) for r in ok]
        rec["ledger_monotone_on_all_machines"] = bool(all(led_mono))
        summary["arms_summary"][a] = rec

    for key in ("shared", "own_mask"):
        for a in ("M1_uncond_Kauto", "M2_context_K1", "M3_context_Kauto"):
            k = f"{key}_{a}"
            for stat in ("trace_vrr", "mean_channel_vrr", "trace_sdr", "mean_channel_sdr",
                         "supported_frame_fraction"):
                v = [float(r["dispersion"][k][stat]) for r in ok
                     if k in r["dispersion"] and np.isfinite(r["dispersion"][k][stat])]
                if v:
                    summary["dispersion_summary"].setdefault(k, {})[f"mean_{stat}"] = round(
                        float(np.mean(v)), 6
                    )
    v = [float(r["dispersion"]["unmasked_M2_context_K1"]["trace_vrr"]) for r in ok]
    if v:
        summary["dispersion_summary"]["unmasked_M2_context_K1"] = {
            "mean_trace_vrr": round(float(np.mean(v)), 6)
        }
    sf = [float(r["dispersion"]["shared_frame_set_fraction_of_eval"]) for r in ok]
    if sf:
        summary["shared_frame_set_fraction_of_eval_mean"] = round(float(np.mean(sf)), 6)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--cohort-json", required=True)
    ap.add_argument("--cohort-key", default="new_confirmation_cohort_36")
    ap.add_argument("--space", choices=["rate", "counter", "both"], default="both")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    data_dir = pathlib.Path(a.data_dir)
    with open(a.cohort_json, "r", encoding="utf-8") as f:
        mids = list(json.load(f)[a.cohort_key])
    if a.limit:
        mids = mids[: a.limit]

    spaces = ["rate", "counter"] if a.space == "both" else [a.space]
    payload: Dict[str, object] = {
        "governance_label": "INDEPENDENT_NEW_COHORT_EVALUATION_PREREGISTERED_RULE",
        "cohort_key": a.cohort_key,
        "cohort_machines": mids,
        "frozen_settings": {
            "tag_schema": TAG_SCHEMA,
            "min_context_ref_frames": MIN_CONTEXT_REF_FRAMES,
            "t_ref_end": T_REF_END,
            "t_cal_end": T_CAL_END,
            "arms": "M0 K=1, M1 K=auto, M2 tag+K=1, M3 tag+K=auto",
            "re_selection_performed": "none",
        },
        "per_machine": {},
        "summary": {},
    }
    t0 = time.perf_counter()
    for sp in spaces:
        per: List[Dict[str, object]] = []
        for i, mid in enumerate(mids, 1):
            try:
                st = load_stream(data_dir, mid)
                r = evaluate_machine(st, rate_space=(sp == "rate"))
            except Exception as exc:  # recorded, never silently dropped
                r = {"machine_id": mid, "skipped": f"{type(exc).__name__}: {exc}"}
            per.append(r)
            tag = r.get("skipped", "ok")
            n2 = r.get("arms", {}).get("M2_context_K1", {})
            print(
                f"[{sp} {i}/{len(mids)}] {mid} {tag} "
                f"M2_norm={n2.get('normal_confirmed_rate','-')} "
                f"M2_unk={n2.get('unknown_rate','-')} "
                f"M2_notif={n2.get('emitted_notifications','-')} "
                f"({time.perf_counter() - t0:.0f}s)",
                flush=True,
            )
        payload["per_machine"][sp] = per
        payload["summary"][sp] = aggregate(per, f"new_confirmation_36_{sp}_space")

    payload["wall_clock_seconds"] = round(time.perf_counter() - t0, 1)
    out_p = pathlib.Path(a.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload["summary"], indent=2)[:6000])


if __name__ == "__main__":
    main()
