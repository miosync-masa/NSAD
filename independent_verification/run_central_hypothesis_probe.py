"""Independent replicated experiment: command-conditioned normality vs. splice artifact.

Central hypothesis under test (verbatim from the assignment):
    "ある運転条件では正常な観測軌跡でも、別の運転条件において正常とは限らない。"

Runs on an independently generated synthetic cluster with known ground truth, so the verdict does
not depend on the Alibaba archives. `N_REPLICATES` independent replicates are drawn; every
reported quantity is a mean over replicates with a bootstrap 95 % interval, because a single
realization of a 240-frame window has far too much variance to compare conditions (observed
while building this harness: two statistically identical single-seed windows gave sustained
deviation rates of 0.014 and 0.386).

Arms, all fitted on the identical pooled reference period of the same replicate:
    M0  unconditioned, K = 1          (frozen V5.2.1)
    M1  unconditioned, K = 'auto'     (frozen V5.2.1, BIC GMM)
    M2  context tag + K = 1 per tag   (external context layer)

Conditions, identical evaluation timeline, identical frame set, identical tags:
    C1 BASELINE    untouched normal stream, correct tags          (specificity)
    C2 HIJACK      BATCH waveform injected while the command says IDLE
    C3 SPLICE      independent IDLE waveform injected while the command says IDLE
                   -> same splice discontinuity as C2, no context mismatch (negative control)

C2 - C3 isolates the context effect from the splice effect. "Sustained" rates exclude the first
`BOUNDARY_FRAMES` frames of the injection, isolating it further.

Every rate denominator is OBSERVABLE FRAMES inside the stated index window -- never windows,
never events. Artificial-perturbation results are not real-fault or real-attack performance.
"""
from __future__ import annotations

import copy
import json
import pathlib
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np

from context_conditioned_nsad.engine import (
    ContextConditionedNSADEngine,
    build_frozen_unconditioned_engine,
    fit_context_conditioned_bundle,
)
from independent_verification.synthetic import (
    FEATURE_NAMES,
    build_stream,
    reference_stream,
    sample_context,
)

MIN_REF = 200
N_REPLICATES = 12
BOUNDARY_FRAMES = 20
# The injection window lies strictly inside the FINAL IDLE segment of the timeline below, so the
# true command context there is IDLE and no tag has to be forced. (Harness bug recorded in the
# pre-registration: an earlier revision placed the window inside the BATCH/ONLINE segments while
# forcing the tag to IDLE, which made the intended baseline condition itself a hijack.)
SEGMENTS = (("IDLE", 300), ("BATCH", 300), ("ONLINE", 300), ("IDLE", 500))
INJECT_START, INJECT_LEN = 1100, 240
CHUNK = 64
BASE_SEED = 20261208
REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "results" / "independent_verification" / "central_hypothesis_probe.json"

_FIELDS = (
    "observable_mask",
    "gate1_binary",
    "gate1_unknown_mask",
    "realtime_flagged",
    "normal_confirmed_mask",
)


def _stream(eng, X, tags, fids, ts) -> Dict[str, object]:
    """Stream `X` through a stateful engine; `tags=None` selects the unconditioned API."""
    acc: Dict[str, list] = {k: [] for k in _FIELDS}
    notif = 0
    for a in range(0, len(X), CHUNK):
        b = min(len(X), a + CHUNK)
        if tags is None:
            r = eng.process_chunk(X[a:b], frame_ids=fids[a:b], timestamps=ts[a:b])
        else:
            r = eng.process_chunk(
                X[a:b], list(tags[a:b]), frame_ids=fids[a:b], timestamps=ts[a:b]
            )
        for k in _FIELDS:
            acc[k].append(np.asarray(getattr(r, k)))
        notif += len(r.emitted_notifications)
    out: Dict[str, object] = {k: np.concatenate(v) for k, v in acc.items()}
    out["n_notifications"] = notif
    return out


def _window_rates(o: Dict[str, object], a: int, b: int) -> Dict[str, float]:
    obs = o["observable_mask"].astype(bool)[a:b]
    den = int(obs.sum())
    if den == 0:
        return {"den": 0}
    g1 = (o["gate1_binary"][a:b] > 0)[obs]
    unk = o["gate1_unknown_mask"].astype(bool)[a:b][obs]
    rt = o["realtime_flagged"].astype(bool)[a:b][obs]
    nc = o["normal_confirmed_mask"].astype(bool)[a:b][obs]
    return {
        "den": den,
        "gate1_binary_rate": float(g1.mean()),
        "unknown_rate": float(unk.mean()),
        "gate2_realtime_rate": float(rt.mean()),
        "any_deviation_rate": float((g1 | unk | rt).mean()),
        "normal_confirmed_rate": float(nc.mean()),
    }


def _summarize(vals: Sequence[float], rng: np.random.Generator) -> Dict[str, float]:
    a = np.asarray([v for v in vals if np.isfinite(v)], dtype=np.float64)
    if a.size == 0:
        return {"n": 0}
    boots = np.array([
        np.mean(rng.choice(a, size=a.size, replace=True)) for _ in range(4000)
    ])
    return {
        "n": int(a.size),
        "mean": round(float(a.mean()), 6),
        "sd": round(float(a.std(ddof=1)) if a.size > 1 else 0.0, 6),
        "ci95_low": round(float(np.percentile(boots, 2.5)), 6),
        "ci95_high": round(float(np.percentile(boots, 97.5)), 6),
        "min": round(float(a.min()), 6),
        "max": round(float(a.max()), 6),
    }


def main() -> None:
    t0 = time.perf_counter()
    boot_rng = np.random.default_rng(7)

    windows = {
        "injection_whole": (INJECT_START, INJECT_START + INJECT_LEN),
        "injection_boundary": (INJECT_START, INJECT_START + BOUNDARY_FRAMES),
        "injection_sustained": (INJECT_START + BOUNDARY_FRAMES, INJECT_START + INJECT_LEN),
        # Clean, correctly tagged IDLE frames inside the same segment, before the injection and
        # well clear of the ONLINE -> IDLE switch at frame 900.
        "pre_injection_baseline": (950, INJECT_START),
        # Clean, correctly tagged IDLE frames after the injection ends.
        "post_injection_recovery": (
            INJECT_START + INJECT_LEN, INJECT_START + INJECT_LEN + 100
        ),
    }
    conds = ("C1_baseline", "C2_hijack_batch_under_idle", "C3_splice_idle_under_idle")
    arms = ("M0_uncond_K1", "M1_uncond_Kauto", "M2_context_K1")

    collected: Dict[str, Dict[str, Dict[str, List[float]]]] = {
        c: {a: {f"{w}.{m}": [] for w in windows
                for m in ("gate1_binary_rate", "unknown_rate", "gate2_realtime_rate",
                          "any_deviation_rate", "normal_confirmed_rate")}
            for a in arms}
        for c in conds
    }
    notif_by: Dict[Tuple[str, str], List[int]] = {(c, a): [] for c in conds for a in arms}
    switch_near: List[float] = []
    switch_interior: List[float] = []
    m1_k: List[int] = []

    for rep in range(N_REPLICATES):
        seed = BASE_SEED + 1000 * rep
        ref = reference_stream(seed=seed)
        base = build_stream(list(SEGMENTS), seed=seed + 1)
        n = len(base.X)
        fids, ts = base.frame_ids, base.timestamps
        a0, b0 = INJECT_START, INJECT_START + INJECT_LEN

        # True command tags throughout: the injection window already sits inside an IDLE segment.
        tags = list(base.tags)
        assert all(t == "IDLE" for t in tags[a0:b0]), "injection window is not IDLE-tagged"

        X_c1 = base.X.copy()
        X_c2 = base.X.copy()
        X_c2[a0:b0] = sample_context("BATCH", INJECT_LEN, np.random.default_rng(seed + 11))
        X_c3 = base.X.copy()
        X_c3[a0:b0] = sample_context("IDLE", INJECT_LEN, np.random.default_rng(seed + 12))
        X_by_cond = {conds[0]: X_c1, conds[1]: X_c2, conds[2]: X_c3}

        proto_m0, _ = build_frozen_unconditioned_engine(
            ref.X, K=1, feature_names=FEATURE_NAMES, expected_sampling_interval=10.0,
            random_state=0,
        )
        proto_m1, meta1 = build_frozen_unconditioned_engine(
            ref.X, K="auto", feature_names=FEATURE_NAMES, expected_sampling_interval=10.0,
            random_state=0,
        )
        if isinstance(meta1, dict):
            for key in ("K_selected", "K", "n_regimes", "total_regimes"):
                if key in meta1:
                    try:
                        m1_k.append(int(meta1[key]))
                    except (TypeError, ValueError):
                        pass
                    break
        bundle_m2 = fit_context_conditioned_bundle(
            ref.X, ref.tags, arm_name="M2", K_per_context=1, feature_names=FEATURE_NAMES,
            min_context_ref_frames=MIN_REF, random_state=0,
        )

        for cname in conds:
            Xc = X_by_cond[cname]
            runs = {
                "M0_uncond_K1": _stream(copy.deepcopy(proto_m0), Xc, None, fids, ts),
                "M1_uncond_Kauto": _stream(copy.deepcopy(proto_m1), Xc, None, fids, ts),
                "M2_context_K1": _stream(
                    ContextConditionedNSADEngine(bundle_m2, expected_sampling_interval=10.0),
                    Xc, tags, fids, ts,
                ),
            }
            for arm, o in runs.items():
                notif_by[(cname, arm)].append(int(o["n_notifications"]))
                for wname, (wa, wb) in windows.items():
                    r = _window_rates(o, wa, wb)
                    for m in ("gate1_binary_rate", "unknown_rate", "gate2_realtime_rate",
                              "any_deviation_rate", "normal_confirmed_rate"):
                        if m in r:
                            collected[cname][arm][f"{wname}.{m}"].append(r[m])

        # Switch-boundary artifact probe: purely normal stream, correct tags, M2.
        o_sw = _stream(
            ContextConditionedNSADEngine(bundle_m2, expected_sampling_interval=10.0),
            base.X, base.tags, fids, ts,
        )
        obs = o_sw["observable_mask"].astype(bool)
        dev = (o_sw["gate1_binary"] > 0) | o_sw["gate1_unknown_mask"].astype(bool) | \
              o_sw["realtime_flagged"].astype(bool)
        near = np.zeros(n, dtype=bool)
        for sw in base.switch_indices:
            near[sw : min(n, sw + BOUNDARY_FRAMES)] = True
        mn, mi = obs & near, obs & ~near
        if mn.sum():
            switch_near.append(float(dev[mn].mean()))
        if mi.sum():
            switch_interior.append(float(dev[mi].mean()))
        print(f"[replicate {rep + 1}/{N_REPLICATES}] done ({time.perf_counter() - t0:.1f}s)",
              flush=True)

    out: Dict[str, object] = {"conditions": {}}
    for cname in conds:
        out["conditions"][cname] = {
            arm: {
                "summary": {k: _summarize(v, boot_rng) for k, v in collected[cname][arm].items()
                            if v},
                "emitted_notifications_whole_stream": _summarize(
                    [float(x) for x in notif_by[(cname, arm)]], boot_rng
                ),
            }
            for arm in arms
        }

    def _m(c: str, a: str, k: str) -> float:
        s = out["conditions"][c][a]["summary"].get(k, {})
        return float(s.get("mean", float("nan")))

    key = "injection_sustained.any_deviation_rate"
    out["switch_boundary_artifact_probe_M2_normal_stream"] = {
        "boundary_frames_per_switch": BOUNDARY_FRAMES,
        "any_deviation_rate_within_boundary_of_a_switch": _summarize(switch_near, boot_rng),
        "any_deviation_rate_interior_frames_only": _summarize(switch_interior, boot_rng),
        "elevation_ratio_mean": round(
            float(np.mean(switch_near) / max(1e-12, np.mean(switch_interior))), 4
        ),
    }
    out["verdict_inputs"] = {
        "M2_sustained_deviation_hijack_C2": round(_m(conds[1], "M2_context_K1", key), 6),
        "M2_sustained_deviation_splice_control_C3": round(_m(conds[2], "M2_context_K1", key), 6),
        "M2_sustained_deviation_baseline_C1": round(_m(conds[0], "M2_context_K1", key), 6),
        "M1_sustained_deviation_hijack_C2": round(_m(conds[1], "M1_uncond_Kauto", key), 6),
        "M0_sustained_deviation_hijack_C2": round(_m(conds[1], "M0_uncond_K1", key), 6),
        "M2_normal_confirmed_on_correct_baseline_C1": round(
            _m(conds[0], "M2_context_K1", "pre_injection_baseline.normal_confirmed_rate"), 6
        ),
        "context_effect_minus_splice_effect_M2": round(
            _m(conds[1], "M2_context_K1", key) - _m(conds[2], "M2_context_K1", key), 6
        ),
        "conditioning_gain_over_M1_under_hijack": round(
            _m(conds[1], "M2_context_K1", key) - _m(conds[1], "M1_uncond_Kauto", key), 6
        ),
    }
    out["metadata"] = {
        "governance_label": "INDEPENDENT_VERIFICATION_SYNTHETIC_GROUND_TRUTH",
        "replicates": N_REPLICATES,
        "bootstrap_resamples": 4000,
        "arms": list(arms),
        "m1_selected_K_observed": sorted(set(m1_k)) if m1_k else "not_reported_by_builder",
        "min_context_ref_frames": MIN_REF,
        "all_rate_denominators": "observable frames within the stated index window",
        "caveat": (
            "Artificial perturbation on a synthetic cluster. These numbers are NOT detection "
            "performance on real faults or real attacks, and do not transfer to real equipment."
        ),
        "wall_clock_seconds": round(time.perf_counter() - t0, 2),
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out["verdict_inputs"], indent=2))
    print(json.dumps(out["switch_boundary_artifact_probe_M2_normal_stream"], indent=2))


if __name__ == "__main__":
    main()
