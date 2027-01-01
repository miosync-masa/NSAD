"""Independent engineering profile: throughput, single-frame latency, memory, state boundedness.

Measures what section 8 of the assignment asks for, on independently generated synthetic streams,
and records the measurement conditions alongside every number so that the figures cannot be read
as machine-count guarantees.

Also separates, by reading the implementation rather than the prose:
  * which operating specifications are DEMONSTRATED by the code as it stands, and
  * which are UNVERIFIED PoC design conditions (a QPS context tag, a 30-60 s switch debounce,
    a 200-frame-per-tag calibration requirement).
"""
from __future__ import annotations

import gc
import json
import pathlib
import time
import tracemalloc
from typing import Dict, List

import numpy as np

from context_conditioned_nsad.diagnostics import unseen_tag_memory
from context_conditioned_nsad.engine import (
    ContextConditionedNSADEngine,
    fit_context_conditioned_bundle,
)
from independent_verification.synthetic import (
    CONTEXT_SPECS,
    FEATURE_NAMES,
    build_stream,
    reference_stream,
)

MIN_REF = 200
REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "results" / "independent_verification" / "engineering_profile.json"


def _bundle():
    ref = reference_stream(seed=20261208, per_tag=1600)
    return fit_context_conditioned_bundle(
        ref.X, ref.tags, arm_name="M2", K_per_context=1, feature_names=FEATURE_NAMES,
        min_context_ref_frames=MIN_REF, random_state=0,
    ), ref


def _throughput(bundle, chunk: int, n_frames: int) -> Dict[str, float]:
    s = build_stream(
        [("IDLE", n_frames // 4), ("BATCH", n_frames // 4),
         ("ONLINE", n_frames // 4), ("IDLE", n_frames - 3 * (n_frames // 4))],
        seed=99,
    )
    eng = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
    # Warm up so the first-call cost of lazy allocation is not charged to the measurement.
    eng.process_chunk(s.X[:chunk], list(s.tags[:chunk]),
                      frame_ids=s.frame_ids[:chunk], timestamps=s.timestamps[:chunk])
    eng2 = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
    gc.collect()
    t0 = time.perf_counter()
    for a in range(0, len(s.X), chunk):
        b = min(len(s.X), a + chunk)
        eng2.process_chunk(s.X[a:b], list(s.tags[a:b]),
                           frame_ids=s.frame_ids[a:b], timestamps=s.timestamps[a:b])
    eng2.flush()
    el = time.perf_counter() - t0
    return {
        "chunk_frames": int(chunk),
        "frames": int(len(s.X)),
        "elapsed_seconds": round(el, 4),
        "frames_per_second": round(len(s.X) / el, 1),
        "context_switches_in_stream": len(s.switch_indices),
    }


def _latency(bundle, n: int = 3000) -> Dict[str, float]:
    """Per-frame wall clock when frames arrive one at a time (the online worst case)."""
    s = build_stream([("IDLE", n // 3), ("BATCH", n // 3), ("ONLINE", n - 2 * (n // 3))],
                     seed=1234)
    eng = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
    lat: List[float] = []
    for i in range(len(s.X)):
        t0 = time.perf_counter()
        eng.process_chunk(s.X[i : i + 1], [s.tags[i]],
                          frame_ids=s.frame_ids[i : i + 1], timestamps=s.timestamps[i : i + 1])
        lat.append((time.perf_counter() - t0) * 1000.0)
    a = np.asarray(lat[50:], dtype=np.float64)  # drop warm-up frames
    return {
        "frames_measured": int(a.size),
        "mean_ms": round(float(a.mean()), 4),
        "p50_ms": round(float(np.percentile(a, 50)), 4),
        "p99_ms": round(float(np.percentile(a, 99)), 4),
        "p99_9_ms": round(float(np.percentile(a, 99.9)), 4),
        "max_ms": round(float(a.max()), 4),
        "single_frame_throughput_fps": round(1000.0 / float(a.mean()), 1),
    }


def _process_rss_bytes() -> int | None:
    """Current process RSS where Linux exposes it, unavailable elsewhere."""
    try:
        with open("/proc/self/smaps_rollup", "rb") as stream:
            for line in stream:
                if line.startswith(b"Rss:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def _state_growth(bundle, n: int = 60000, probe_every: int = 5000) -> Dict[str, object]:
    """Only the original dynamic-state estimate participates in the boundedness check."""
    tags = ("IDLE", "BATCH", "ONLINE")
    eng = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
    pts = []
    seen = 0
    rng = np.random.default_rng(321)
    while seen < n:
        seg_tag = tags[int(rng.integers(0, 3))]
        seg_len = int(rng.integers(200, 900))
        s = build_stream([(seg_tag, seg_len)], seed=int(rng.integers(0, 2**31)),
                         start_frame=seen)
        eng.process_chunk(s.X, s.tags, frame_ids=s.frame_ids, timestamps=s.timestamps)
        seen += seg_len
        if seen // probe_every > len(pts):
            pts.append({
                "frames_processed": int(seen),
                "dynamic_state_bytes": int(eng.dynamic_state_memory_bytes()),
                "retro_queue_len": int(len(eng._retro_maturation_queue)),
                "process_rss_bytes": _process_rss_bytes(),
                "unseen_tag_memory": unseen_tag_memory(eng),
            })
    vals = [p["dynamic_state_bytes"] for p in pts]
    return {
        "probe_points": pts,
        "first_probe_bytes": int(vals[0]),
        "last_probe_bytes": int(vals[-1]),
        "max_bytes": int(max(vals)),
        "growth_ratio_last_over_first": round(vals[-1] / max(1, vals[0]), 6),
        "bounded": bool(max(vals) <= 1.25 * vals[0]),
    }


def _footprint(bundle) -> Dict[str, object]:
    eng = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
    return {
        "model_footprint_bytes": int(bundle.model_footprint_bytes()),
        "dynamic_state_bytes_at_start": int(eng.dynamic_state_memory_bytes()),
        "supported_contexts": int(len(bundle.supported_contexts)),
        "total_composite_regimes": int(bundle.total_composite_regimes),
        "channels": int(len(bundle.clean_mu)),
    }


def _many_machines(bundle, n_machines: int = 200) -> Dict[str, object]:
    """Hold one engine per machine simultaneously and step them all, as an online mixer would."""
    gc.collect()
    tracemalloc.start()
    base = tracemalloc.get_traced_memory()[0]
    engines = [
        ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
        for _ in range(n_machines)
    ]
    after_alloc = tracemalloc.get_traced_memory()[0]
    s = build_stream([("IDLE", 120), ("BATCH", 120), ("ONLINE", 120)], seed=4567)
    t0 = time.perf_counter()
    for i in range(len(s.X)):
        for eng in engines:
            eng.process_chunk(s.X[i : i + 1], [s.tags[i]],
                              frame_ids=s.frame_ids[i : i + 1],
                              timestamps=s.timestamps[i : i + 1])
    el = time.perf_counter() - t0
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    dyn = sum(e.dynamic_state_memory_bytes() for e in engines)
    total_frames = len(s.X) * n_machines
    return {
        "n_machines_held_simultaneously": int(n_machines),
        "frames_per_machine": int(len(s.X)),
        "total_frames_stepped": int(total_frames),
        "elapsed_seconds": round(el, 3),
        "aggregate_frames_per_second": round(total_frames / el, 1),
        "python_heap_bytes_for_engines": int(after_alloc - base),
        "python_heap_peak_bytes": int(peak),
        "sum_dynamic_state_bytes": int(dyn),
        "mean_dynamic_state_bytes_per_machine": int(dyn / n_machines),
        "note": (
            "Single process, single thread, one shared frozen bundle. A real mixer would hold "
            "one bundle per machine class, not per machine; this is a lower bound on memory and "
            "an upper bound on per-machine throughput cost."
        ),
    }


def _spec_provenance() -> Dict[str, object]:
    """Separate demonstrated behaviour from unverified PoC design conditions, by code reading."""
    return {
        "demonstrated_by_the_implementation": {
            "min_context_ref_frames_default_200": (
                "context_conditioned_nsad/engine.py: fit_context_conditioned_bundle default "
                "min_context_ref_frames=200; a tag below it is excluded from "
                "supported_contexts and every frame carrying it is held "
                "(OP_CONTEXT_UNSEEN_OR_THIN_HOLD). Verified by "
                "independent_verification/test_causal_invariants.py::"
                "test_s6_thin_reference_context_is_held_not_modelled."
            ),
            "comm_loss_detection_at_3_5x_sampling_interval": (
                "ContextConditionedNSADEngine.__init__ comm_loss_gap_multiplier=3.5 with "
                "expected_sampling_interval=10.0 -> 35 s gap threshold."
            ),
            "duplicate_and_out_of_order_rejection": (
                "process_chunk rejects a frame whose id or timestamp does not strictly "
                "advance; verified independently."
            ),
            "ledger_preservation_across_switches_and_holds": (
                "The cumulative ledger is a monotone watermark carried onto held rows; "
                "verified independently."
            ),
        },
        "unverified_poc_design_conditions": {
            "qps_context_tag": (
                "No QPS-derived tag exists in the implementation. The frozen schema used in "
                "the confirmation runs is C5_phase_x_batch_tier, built from batch phase and "
                "batch tier. A QPS tag for an online mixed-workload machine is a design "
                "proposal with no code and no measurement behind it."
            ),
            "switch_debounce_30_to_60_s": (
                "grep over context_conditioned_nsad/ finds no debounce, dwell-time or "
                "hysteresis logic on context_tags: process_chunk applies a new tag on the "
                "very next frame. The independently measured switch-boundary elevation (see "
                "central_hypothesis_probe.json) is the reason such a debounce is wanted, but "
                "it is NOT implemented, so no debounced behaviour has been demonstrated."
            ),
            "200_frames_per_tag_calibration_in_the_field": (
                "The 200-frame figure is the reference-period support threshold, measured on "
                "an 8-day trace replay. Whether 200 frames of field telemetry per tag suffice "
                "to calibrate a per-tag normal model on real equipment is untested here."
            ),
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    bundle, ref = _bundle()
    out: Dict[str, object] = {
        "governance_label": "INDEPENDENT_VERIFICATION_ENGINEERING_PROFILE",
        "measurement_conditions": {
            "host": "single cloud container, single process, single thread",
            "channels": len(FEATURE_NAMES),
            "operating_conditions": sorted(CONTEXT_SPECS.keys()),
            "reference_frames": int(len(ref.X)),
            "arm": "M2_context_K1",
            "numpy": np.__version__,
            "note": (
                "Throughput is measured on synthetic streams, not on the Alibaba trace, so it "
                "is not comparable frame-for-frame with the 3,380.9 frames/s figure reported "
                "for the trace replay. It bounds the engine's own cost, not a machine count."
            ),
        },
        "model_footprint": _footprint(bundle),
        "throughput_by_chunk_size": [
            _throughput(bundle, chunk, 24000) for chunk in (1, 16, 64, 256, 1024)
        ],
        "single_frame_latency": _latency(bundle),
        "long_run_state_boundedness": _state_growth(bundle),
        "many_machines_simultaneous_context_state": _many_machines(bundle),
        "specification_provenance": _spec_provenance(),
    }
    out["wall_clock_seconds"] = round(time.perf_counter() - t0, 2)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k: out[k] for k in (
        "model_footprint", "throughput_by_chunk_size", "single_frame_latency",
        "long_run_state_boundedness", "many_machines_simultaneous_context_state",
    )}, indent=2)[:4000])


if __name__ == "__main__":
    main()
