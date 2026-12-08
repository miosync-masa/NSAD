"""Independent throughput measurement on REAL Alibaba v2018 streams (report S8).

The committed figure under audit is 3,380.9 frames/s. The Layer-A engineering profile was
measured on synthetic streams (1,251 f/s at chunk=1 up to 2,711 f/s at chunk=1024) and is
therefore not frame-comparable. This measures the same quantity on the real trace, on the
same single-container single-thread setup, so the committed number can be checked against
a like-for-like measurement.

Reported per arm and per chunk size: wall-clock seconds, frames, frames/s, and the number
of observable frames, so a throughput figure can never be read without its denominator.
Reference fitting time is reported separately from streaming time -- the committed figure
is a streaming figure and must not absorb fitting cost.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time
from typing import Dict, List

import numpy as np

from context_conditioned_nsad.engine import (
    ContextConditionedNSADEngine,
    build_frozen_unconditioned_engine,
    fit_context_conditioned_bundle,
)
from independent_verification.run_new_cohort_evaluation import (
    T_CAL_END,
    T_REF_END,
    TAG_SCHEMA,
    load_stream,
)

ARMS = ("M0_uncond_K1", "M1_uncond_Kauto", "M2_context_K1", "M3_context_Kauto")
CHUNKS = (1, 64, 1024, 4096)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--cohort-json", required=True)
    ap.add_argument("--cohort-key", default="new_confirmation_cohort_36")
    ap.add_argument("--machines", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    with open(a.cohort_json, "r", encoding="utf-8") as f:
        mids = sorted(json.load(f)[a.cohort_key])[: a.machines]
    data_dir = pathlib.Path(a.data_dir)

    per_machine: List[Dict[str, object]] = []
    for mid in mids:
        st = load_stream(data_dir, mid)
        ts_all, X_all = st.timestamps, st.X
        tags_all = st.tags_by_schema[TAG_SCHEMA]
        ref_idx = np.where(ts_all < T_REF_END)[0]
        ev_idx = np.where(ts_all >= T_CAL_END)[0]
        X_ref = X_all[ref_idx]
        tags_ref = [tags_all[i] for i in ref_idx]

        t0 = time.perf_counter()
        _e, meta_m0 = build_frozen_unconditioned_engine(
            X_ref, K=1, feature_names=st.feature_names, expected_sampling_interval=10.0,
            floor_holdout_fraction=0.25)
        fit_m0 = time.perf_counter() - t0
        t0 = time.perf_counter()
        _e, meta_m1 = build_frozen_unconditioned_engine(
            X_ref, K="auto", feature_names=st.feature_names, expected_sampling_interval=10.0,
            floor_holdout_fraction=0.25)
        fit_m1 = time.perf_counter() - t0
        t0 = time.perf_counter()
        b_m2 = fit_context_conditioned_bundle(
            X_ref, tags_ref, arm_name="M2", K_per_context=1, feature_names=st.feature_names,
            min_context_ref_frames=200, floor_holdout_fraction=0.25, random_state=0)
        fit_m2 = time.perf_counter() - t0
        t0 = time.perf_counter()
        b_m3 = fit_context_conditioned_bundle(
            X_ref, tags_ref, arm_name="M3", K_per_context="auto", feature_names=st.feature_names,
            min_context_ref_frames=200, floor_holdout_fraction=0.25, random_state=0)
        fit_m3 = time.perf_counter() - t0

        X, ts = X_all[ev_idx], ts_all[ev_idx].astype(np.float64)
        tags = [tags_all[i] for i in ev_idx]
        fids = np.arange(len(X), dtype=np.int64)

        rec: Dict[str, object] = {
            "machine_id": mid,
            "reference_frames": int(len(ref_idx)),
            "evaluation_frames": int(len(ev_idx)),
            "reference_fit_seconds": {"M0": round(fit_m0, 3), "M1": round(fit_m1, 3),
                                      "M2": round(fit_m2, 3), "M3": round(fit_m3, 3)},
            "streaming": {},
        }
        for arm in ARMS:
            rec["streaming"][arm] = {}
            for c in CHUNKS:
                if arm == "M0_uncond_K1":
                    eng, ctx = meta_m0["factory"](), False
                elif arm == "M1_uncond_Kauto":
                    eng, ctx = meta_m1["factory"](), False
                elif arm == "M2_context_K1":
                    eng, ctx = ContextConditionedNSADEngine(b_m2, expected_sampling_interval=10.0), True
                else:
                    eng, ctx = ContextConditionedNSADEngine(b_m3, expected_sampling_interval=10.0), True
                obs = 0
                t0 = time.perf_counter()
                i = 0
                while i < len(X):
                    j = min(len(X), i + c)
                    if ctx:
                        r = eng.process_chunk(X[i:j], tags[i:j], frame_ids=fids[i:j], timestamps=ts[i:j])
                    else:
                        r = eng.process_chunk(X[i:j], frame_ids=fids[i:j], timestamps=ts[i:j])
                    obs += int(np.asarray(r.observable_mask).sum())
                    i = j
                eng.flush()
                el = time.perf_counter() - t0
                rec["streaming"][arm][f"chunk_{c}"] = {
                    "frames": int(len(X)),
                    "observable_frames": obs,
                    "wall_clock_s": round(el, 3),
                    "frames_per_s": round(len(X) / el, 1),
                    "observable_frames_per_s": round(obs / el, 1),
                }
                print(f"{mid} {arm} chunk={c}: {len(X)/el:.1f} f/s", flush=True)
        per_machine.append(rec)

    agg: Dict[str, Dict[str, float]] = {}
    for arm in ARMS:
        agg[arm] = {}
        for c in CHUNKS:
            k = f"chunk_{c}"
            fr = sum(r["streaming"][arm][k]["frames"] for r in per_machine)
            se = sum(r["streaming"][arm][k]["wall_clock_s"] for r in per_machine)
            agg[arm][k] = round(fr / se, 1) if se > 0 else None

    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump({
            "governance_label": "INDEPENDENT_ALIBABA_THROUGHPUT",
            "note": "Streaming time only; reference fitting reported separately and never folded in.",
            "committed_figure_under_audit_frames_per_s": 3380.9,
            "machines": mids,
            "pooled_frames_per_s": agg,
            "per_machine": per_machine,
        }, f, indent=2)
    print(json.dumps(agg, indent=2))


if __name__ == "__main__":
    main()
