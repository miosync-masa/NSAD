"""Independent online-causality tests on REAL Alibaba v2018 streams (report S2).

Layer A covered these on synthetic streams (A-2 prefix stability, A-5 chunking
invariance). This module repeats them on real confirmation-cohort telemetry, where the
tag sequence, the missing-data pattern and the dt distribution are the trace's own, and
adds the counterfactual-future test the committed runner has no counterpart for.

T1 PREFIX STABILITY. Run the engine on the first n frames and on the first N frames
   (n < N). Every per-frame decision on the shared prefix must be identical. A detector
   that peeks ahead cannot pass this.

T2 COUNTERFACTUAL FUTURE. Take the full stream, replace every frame AFTER a cut with a
   large perturbation, and require every decision at or before the cut to be unchanged.
   T1 proves "no information from frames you have not been given"; T2 proves "no
   information from frames you have been given but that lie in the future".

T3 CHUNKING INVARIANCE on the real stream: chunk sizes 1, 7, 256, 2048 and one ragged
   schedule must give identical discrete decisions.

T4 COVERAGE / HOLD DENOMINATORS measured on the real stream, per arm, with the numerator
   and denominator both printed, so the coverage figures can be audited rather than
   assumed.

Discrete fields are compared bit-exact. Continuous fields are compared at 1e-12, which is
the tolerance the pre-registration records (addendum A-1): per-tag GMM evaluation takes a
different BLAS path for a 1-row batch than for a multi-row batch, and the observed spread
is <= 1.33e-15.
"""
from __future__ import annotations

import argparse
import json
import pathlib
from typing import Dict, List, Sequence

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

RTOL = ATOL = 1e-12
EXACT_FIELDS = (
    "gate1_binary",
    "gate1_unknown_mask",
    "realtime_flagged",
    "observable_mask",
    "hold_mask",
)
CONT_FIELDS = ("frozen_cumulative_ledger",)
ARMS = ("M0_uncond_K1", "M1_uncond_Kauto", "M2_context_K1", "M3_context_Kauto")


def _get(r, name):
    return np.asarray(getattr(r, name))


def _fields_present(r) -> List[str]:
    return [f for f in EXACT_FIELDS if hasattr(r, f)]


def compare_prefix(ra, rb, n: int) -> Dict[str, object]:
    """ra over >= n frames, rb over >= n frames: compare the first n."""
    out = {"frames_compared": int(n), "exact_mismatch": {}, "continuous_max_abs_diff": {}}
    for f in _fields_present(ra):
        a = _get(ra, f)[:n]
        b = _get(rb, f)[:n]
        bad = int(np.sum(a != b))
        if bad:
            out["exact_mismatch"][f] = bad
    for f in CONT_FIELDS:
        if hasattr(ra, f) and hasattr(rb, f):
            a = _get(ra, f)[:n].astype(np.float64)
            b = _get(rb, f)[:n].astype(np.float64)
            m = np.isfinite(a) & np.isfinite(b)
            out["continuous_max_abs_diff"][f] = float(np.max(np.abs(a[m] - b[m]))) if np.any(m) else 0.0
            nanmis = int(np.sum(np.isfinite(a) != np.isfinite(b)))
            if nanmis:
                out["exact_mismatch"][f + "__finiteness"] = nanmis
    out["passed"] = (not out["exact_mismatch"]) and all(
        v <= ATOL for v in out["continuous_max_abs_diff"].values()
    )
    return out


def make_runner(arm: str, meta_m0, meta_m1, b_m2, b_m3):
    def run(X: np.ndarray, tags: Sequence[str], ts: np.ndarray, chunks: Sequence[int] | None = None):
        if arm == "M0_uncond_K1":
            eng = meta_m0["factory"]()
            ctx = False
        elif arm == "M1_uncond_Kauto":
            eng = meta_m1["factory"]()
            ctx = False
        elif arm == "M2_context_K1":
            eng = ContextConditionedNSADEngine(b_m2, expected_sampling_interval=10.0)
            ctx = True
        else:
            eng = ContextConditionedNSADEngine(b_m3, expected_sampling_interval=10.0)
            ctx = True
        n = len(X)
        fids = np.arange(n, dtype=np.int64)
        if chunks is None:
            chunks = [n]
        parts = []
        i = 0
        ci = 0
        while i < n:
            c = int(chunks[ci % len(chunks)])
            ci += 1
            j = min(n, i + max(1, c))
            if ctx:
                parts.append(eng.process_chunk(X[i:j], list(tags[i:j]), frame_ids=fids[i:j], timestamps=ts[i:j]))
            else:
                parts.append(eng.process_chunk(X[i:j], frame_ids=fids[i:j], timestamps=ts[i:j]))
            i = j
        eng.flush()
        if len(parts) == 1:
            return parts[0]

        class Cat:
            pass

        cat = Cat()
        for f in list(EXACT_FIELDS) + list(CONT_FIELDS):
            if all(hasattr(p, f) for p in parts):
                setattr(cat, f, np.concatenate([_get(p, f) for p in parts]))
        return cat

    return run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--cohort-json", required=True)
    ap.add_argument("--cohort-key", default="new_confirmation_cohort_36")
    ap.add_argument("--machines", type=int, default=3)
    ap.add_argument("--eval-frames", type=int, default=3000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    with open(a.cohort_json, "r", encoding="utf-8") as f:
        mids = sorted(json.load(f)[a.cohort_key])[: a.machines]

    data_dir = pathlib.Path(a.data_dir)
    results: List[Dict[str, object]] = []

    for mid in mids:
        st = load_stream(data_dir, mid)
        ts_all = st.timestamps
        X_all = st.X
        tags_all = st.tags_by_schema[TAG_SCHEMA]
        ref_idx = np.where(ts_all < T_REF_END)[0]
        ev_idx = np.where(ts_all >= T_CAL_END)[0][: a.eval_frames]
        if len(ev_idx) < 1000:
            continue
        X_ref = X_all[ref_idx]
        tags_ref = [tags_all[i] for i in ref_idx]

        _e, meta_m0 = build_frozen_unconditioned_engine(
            X_ref, K=1, feature_names=st.feature_names, expected_sampling_interval=10.0,
            floor_holdout_fraction=0.25,
        )
        _e, meta_m1 = build_frozen_unconditioned_engine(
            X_ref, K="auto", feature_names=st.feature_names, expected_sampling_interval=10.0,
            floor_holdout_fraction=0.25,
        )
        b_m2 = fit_context_conditioned_bundle(
            X_ref, tags_ref, arm_name="M2", K_per_context=1, feature_names=st.feature_names,
            min_context_ref_frames=200, floor_holdout_fraction=0.25, random_state=0,
        )
        b_m3 = fit_context_conditioned_bundle(
            X_ref, tags_ref, arm_name="M3", K_per_context="auto", feature_names=st.feature_names,
            min_context_ref_frames=200, floor_holdout_fraction=0.25, random_state=0,
        )

        X = X_all[ev_idx]
        tags = [tags_all[i] for i in ev_idx]
        ts = ts_all[ev_idx].astype(np.float64)
        n = len(X)
        cuts = [c for c in (137, 400, 1013, n // 2) if 0 < c < n]

        rec: Dict[str, object] = {"machine_id": mid, "eval_frames": n, "arms": {}}
        for arm in ARMS:
            run = make_runner(arm, meta_m0, meta_m1, b_m2, b_m3)
            full = run(X, tags, ts)

            t1 = {}
            for c in cuts:
                pre = run(X[:c], tags[:c], ts[:c])
                t1[str(c)] = compare_prefix(full, pre, c)

            t2 = {}
            for c in cuts:
                Xc = X.copy()
                fin = np.all(np.isfinite(Xc[c:]), axis=1)
                Xc[c:][fin] = np.clip(Xc[c:][fin] + 40.0, 0.0, 99.0)
                alt = run(Xc, tags, ts)
                t2[str(c)] = compare_prefix(full, alt, c)

            t3 = {}
            for label, sched in (("chunk_1", [1]), ("chunk_7", [7]), ("chunk_256", [256]),
                                 ("chunk_2048", [2048]), ("ragged", [1, 3, 17, 40, 2, 9, 128])):
                got = run(X, tags, ts, chunks=sched)
                t3[label] = compare_prefix(full, got, n)

            obs = _get(full, "observable_mask")
            hold = _get(full, "hold_mask") if hasattr(full, "hold_mask") else np.zeros(n, bool)
            t4 = {
                "total_frames": int(n),
                "observable_frames": int(obs.sum()),
                "coverage_observable_over_total": round(float(obs.sum()) / n, 6),
                "hold_frames": int(hold.sum()),
                "hold_over_total": round(float(hold.sum()) / n, 6),
                "hold_over_observable": round(float((hold & obs).sum()) / max(1, int(obs.sum())), 6),
            }

            rec["arms"][arm] = {
                "T1_prefix_stability": t1,
                "T2_counterfactual_future": t2,
                "T3_chunking_invariance": t3,
                "T4_coverage_hold_denominators": t4,
                "all_passed": all(v["passed"] for v in list(t1.values()) + list(t2.values()) + list(t3.values())),
            }
            print(f"{mid} {arm}: passed={rec['arms'][arm]['all_passed']}", flush=True)
        results.append(rec)

    verdict = {
        "T1_prefix_stability": all(v["passed"] for r in results for am in r["arms"].values() for v in am["T1_prefix_stability"].values()),
        "T2_counterfactual_future": all(v["passed"] for r in results for am in r["arms"].values() for v in am["T2_counterfactual_future"].values()),
        "T3_chunking_invariance": all(v["passed"] for r in results for am in r["arms"].values() for v in am["T3_chunking_invariance"].values()),
    }
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump({
            "governance_label": "INDEPENDENT_REAL_STREAM_ONLINE_CAUSALITY",
            "artifact_under_test": "context_conditioned_nsad.engine (frozen v5.2.1)",
            "tolerances": {"discrete": "bit-exact", "continuous_rtol_atol": RTOL},
            "machines": mids,
            "verdict": verdict,
            "per_machine": results,
        }, f, indent=2)
    print(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()
