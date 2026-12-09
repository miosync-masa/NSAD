"""Operational Lifecycle, V5.2.3 Numerical Identity, & PR #50 Integration Acceptance Suite for Phase 2 (`P1-A`).

Verifies `ContextConditionedNSADEngine` lifecycle contracts integrated with V5.2.3 & PR #50:
  1. 8-region `get_identity_fingerprint()` determinism across OS processes (`PYTHONHASHSEED`).
  2. Separate-process `save_checkpoint` / `load_checkpoint` bit-exact equivalence (`M2` & `M3`,
     `include_fitted_models=True` and `False`).
  3. Save/restore immediately before, on, and after command context tag switches.
  4. Save/restore during `OP_CONTEXT_UNSEEN_OR_THIN_HOLD` and `OP_REFERENCE_INSUFFICIENT_HOLD`.
  5. Save/restore across `notify_comm_loss` and post-outage `NaN` counter-rate recovery rows.
  6. Inheritance of unmatured 56-frame retrospective queue, open/pending episodes, partial
     scout blocks, and adaptive audit budget state.
  7. IEEE-754 bit-exact (`tobytes()`) continuity of `frozen_cumulative_ledger`.
  8. Phase 2 v2 format (`nsad_phase2_context_streaming_v2`), bidirectional rejection with
     core `NSADStreamingEngine` (`nsad_stateful_streaming_v3` / legacy v2 / Phase 2 draft v1),
     all 8 fingerprint mismatch rejections, and live-engine non-mutation on failed restore.
  9. V5.2.3 `execution_info` & `numerical_identity` contract and non-regression of E1, E3, E12:
       - Operational `environment` vs arithmetic `numerical_identity` separation.
       - E1 / E12: Lazy Numba OpenMP (`internal_api == 'openmp'`) pool startup after engine
         construction does not trigger false `CheckpointIdentityError` on save or cold-child restore.
       - E3: `Standard` path records BLAS `num_threads` operationally while allowing cross-thread
         save/restore with 0-ULP canonical single-row identity; `Optimized` path enforces single-thread
         BLAS (`num_threads == 1`) and rejects route/BLAS/CPU/library/backend drift before state mutation.
 10. PR #50 public API integration: `fit_context_reference`, `save_reference`, `load_reference`,
     and `CausalRateTransformer` (`get_state`/`set_state`, `notify_comm_loss`, counter reset,
     permuted columns, `NaN` recovery row) synchronized with `ContextConditionedNSADEngine`.
 11. 0-ULP bit-for-bit equivalence between `step_frame` and multi-row `process_chunk`.
 12. Mathematical non-regression against `origin/main` across `M2`, `M3`, and `|C|=1`.
 13. Wheel-only isolated `venv` (`python -I`, `NoQA`, `PublicOnly`) separate-process restoration.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import os
import pathlib
import pickle
import subprocess
import sys
import tempfile
import venv
from typing import Dict, List, Sequence, Tuple
from unittest.mock import patch

import numpy as np
import pytest
from threadpoolctl import threadpool_info, threadpool_limits

from context_conditioned_nsad.engine import (
    CONTEXT_CHECKPOINT_FORMAT_VERSION,
    CONTEXT_IDENTITY_SCHEMA_VERSION,
    OP_CONTEXT_UNSEEN_OR_THIN_HOLD,
    CheckpointIdentityError,
    ContextConditionedFitBundle,
    ContextConditionedNSADEngine,
    build_frozen_unconditioned_engine,
    fit_context_conditioned_bundle,
)
from lambda3_detector.gate2 import (
    NSADStreamingEngine,
    OP_COMM_LOSS_GAP,
    OP_OBSERVED_NORMAL,
    OP_REFERENCE_INSUFFICIENT_HOLD,
    OP_REJECTED_DUPLICATE,
    OP_REJECTED_OUT_OF_ORDER,
    OP_UNOBSERVABLE_MISSING,
    StreamingEngineChunkResult,
)
from lambda3_detector.gate2.execution_path import numerical_identity, runtime_environment
from lambda3_detector.model_builder import (
    ReferenceFitConfig,
    fit_context_reference,
    load_reference,
    save_reference,
)
from lambda3_detector.preprocessing import CausalRateTransformer

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]

CHUNK_ARRAY_FIELDS = (
    "frame_ids",
    "timestamps",
    "observable_mask",
    "hold_mask",
    "normal_confirmed_mask",
    "gate1_score",
    "gate1_binary",
    "gate1_unknown_mask",
    "gate1_regimes",
    "gate1_severity_margin",
    "gate1_state",
    "stage1_ratio",
    "realtime_stage2_ratio",
    "realtime_ratio",
    "realtime_flagged",
    "realtime_stage2_flagged",
    "realtime_audit_flagged",
    "frozen_cumulative_ledger",
    "stabilized_regimes",
    "dominant_sensor",
    "dominant_sign",
    "in_candidate_episode_mask",
    "in_notification_hold_mask",
)


def _make_phase2_dataset(
    seed: int = 20261209,
    d: int = 5,
    n_per_supported: int = 360,
    n_thin: int = 45,
) -> Tuple[np.ndarray, List[str], Tuple[str, ...]]:
    """Construct deterministic multi-context reference dataset (`IDLE`, `BATCH_LOW`, `BATCH_HIGH`, thin `MAINT_RARE`)."""
    rng = np.random.default_rng(seed)
    feature_names = tuple(f"rate_ch_{j}" for j in range(d))

    centers = {
        "IDLE": np.linspace(0.5, 1.5, d),
        "BATCH_LOW": np.linspace(3.0, 4.5, d),
        "BATCH_HIGH": np.linspace(7.5, 10.0, d),
        "MAINT_RARE": np.linspace(13.0, 15.0, d),
    }
    scales = {
        "IDLE": 0.12,
        "BATCH_LOW": 0.25,
        "BATCH_HIGH": 0.45,
        "MAINT_RARE": 0.30,
    }

    rows: List[np.ndarray] = []
    tags: List[str] = []
    schedule = [
        ("IDLE", n_per_supported // 2),
        ("BATCH_LOW", n_per_supported // 2),
        ("BATCH_HIGH", n_per_supported // 2),
        ("MAINT_RARE", n_thin),
        ("IDLE", n_per_supported // 2),
        ("BATCH_LOW", n_per_supported // 2),
        ("BATCH_HIGH", n_per_supported // 2),
    ]
    for idx_blk, (tg, count) in enumerate(schedule):
        sub_shift = 0.35 if (idx_blk >= 4 and tg == "BATCH_HIGH") else 0.0
        block = (
            rng.normal(loc=0.0, scale=scales[tg], size=(count, d))
            + centers[tg][None, :]
            + sub_shift
        )
        rows.append(block)
        tags.extend([tg] * count)

    X_ref = np.vstack(rows).astype(np.float64)
    return X_ref, tags, feature_names


def _make_rich_eval_stream(
    seed: int = 7777,
    d: int = 5,
) -> Tuple[np.ndarray, List[str], np.ndarray, np.ndarray]:
    """Build 260-frame stream exercising switches, anomalies, HOLD, comm-loss, NaN recovery, and retro lag."""
    rng = np.random.default_rng(seed)
    n = 260
    centers = {
        "IDLE": np.linspace(0.5, 1.5, d),
        "BATCH_LOW": np.linspace(3.0, 4.5, d),
        "BATCH_HIGH": np.linspace(7.5, 10.0, d),
    }
    scales = {"IDLE": 0.12, "BATCH_LOW": 0.25, "BATCH_HIGH": 0.45}

    tags: List[str] = []
    X = np.empty((n, d), dtype=np.float64)
    for i in range(n):
        if i < 45:
            tg = "IDLE"
        elif i < 95:
            tg = "BATCH_LOW"
        elif i < 145:
            tg = "BATCH_HIGH"
        elif i < 160:
            tg = "UNSEEN_EMERGENCY_MODE"
        elif i < 170:
            tg = "MAINT_RARE"
        elif i < 215:
            tg = "BATCH_LOW"
        else:
            tg = "IDLE"
        tags.append(tg)
        base_tg = tg if tg in centers else "BATCH_LOW"
        X[i] = rng.normal(0.0, scales[base_tg], size=d) + centers[base_tg]

    # Inject structured multi-sensor anomalies so Gate 1, Stage-1/2 CUSUM, Scout, and Episode Triage fire
    X[55:68, 0] += 3.8
    X[55:68, 1] -= 3.2
    X[105:128, 2] += 5.5
    X[105:128, 3] -= 4.4
    X[188:202, 0] += 4.2
    X[188:202, 4 % d] -= 3.9

    fids = np.arange(1000, 1000 + n, dtype=np.int64)
    ts = np.arange(n, dtype=np.float64) * 10.0
    # Communication outage gap between frame index 174 and 175 (+120s gap, +11 dropped IDs)
    fids[175:] += 11
    ts[175:] += 120.0
    # Frame 175 is a post-outage NaN counter-rate recovery row
    X[175, :] = np.nan

    return X, tags, fids, ts


def _ep_tuples(eps: Sequence[object]) -> List[Tuple[object, ...]]:
    return [
        (
            int(e.episode_id),
            int(e.start_frame),
            int(e.end_frame),
            str(e.primary_mechanism),
        )
        for e in eps
    ]


def _dec_tuples(decs: Sequence[object]) -> List[Tuple[object, ...]]:
    return [
        (
            int(d.episode_id),
            int(d.start_frame),
            int(d.end_frame),
            str(d.action),
            bool(d.emits_notification),
            None if d.notification_frame is None else int(d.notification_frame),
        )
        for d in decs
    ]


def _retro_upd_tuples(upds: Sequence[object]) -> List[Tuple[object, ...]]:
    return [
        (
            int(u.start_valid_index),
            int(u.end_valid_index),
            int(u.decision_valid_index),
            bool(u.is_extra_audit),
            tuple(
                round(float(v), 12)
                for v in np.asarray(u.stage2_ratio_slice, dtype=np.float64)
            ),
            tuple(bool(v) for v in np.asarray(u.subslack_flagged_slice, dtype=bool)),
        )
        for u in upds
    ]


def _merge_chunks(
    chunks: Sequence[StreamingEngineChunkResult],
    scorer_names: Sequence[str],
) -> Dict[str, object]:
    merged: Dict[str, object] = {
        "operational_status": [st for c in chunks for st in c.operational_status],
        "comm_loss_events": [ev for c in chunks for ev in c.comm_loss_events],
        "gate1_per_scorer": {
            sn: np.concatenate([c.gate1_per_scorer[sn] for c in chunks])
            for sn in scorer_names
        },
        "diagnosed_episodes": _ep_tuples([e for c in chunks for e in c.diagnosed_episodes]),
        "lifecycle_decisions": _dec_tuples([d for c in chunks for d in c.lifecycle_decisions]),
        "emitted_notifications": _dec_tuples(
            [d for c in chunks for d in c.emitted_notifications]
        ),
        "retrospective_updates": _retro_upd_tuples(
            [u for c in chunks for u in c.retrospective_updates]
        ),
        "retrospective_v51_episodes": _ep_tuples(
            [e for c in chunks for e in c.retrospective_v51_episodes]
        ),
        "retrospective_v51_decisions": _dec_tuples(
            [d for c in chunks for d in c.retrospective_v51_decisions]
        ),
    }
    for fld in CHUNK_ARRAY_FIELDS:
        merged[fld] = np.concatenate([getattr(c, fld) for c in chunks])
    return merged


def _serialize_merged_for_json(merged: Dict[str, object]) -> Dict[str, object]:
    out: Dict[str, object] = {}
    for k, v in merged.items():
        if isinstance(v, np.ndarray):
            if np.issubdtype(v.dtype, np.floating):
                out[k] = [None if np.isnan(x) else float(x) for x in v.tolist()]
                out[f"{k}__hex"] = v.astype(np.float64).tobytes().hex()
            else:
                out[k] = v.tolist()
        elif k == "gate1_per_scorer":
            out[k] = {
                sn: [None if np.isnan(x) else float(x) for x in arr.tolist()]
                for sn, arr in v.items()
            }
            out[f"{k}__hex"] = {
                sn: arr.astype(np.float64).tobytes().hex() for sn, arr in v.items()
            }
        else:
            out[k] = v
    return out


def _assert_float_bits_equal(g_arr: np.ndarray, w_arr: np.ndarray, label: str) -> None:
    g64 = np.asarray(g_arr, dtype=np.float64)
    w64 = np.asarray(w_arr, dtype=np.float64)
    np.testing.assert_array_equal(np.isnan(g64), np.isnan(w64), err_msg=f"NaN mask:{label}")
    fin = ~np.isnan(w64)
    assert g64[fin].tobytes() == w64[fin].tobytes(), f"Bit-exact IEEE-754 mismatch in {label}"


def _assert_exact_run_match(
    got: Dict[str, object],
    want: Dict[str, object],
    *,
    got_flush: Dict[str, object],
    want_flush: Dict[str, object],
    got_summary: Dict[str, object],
    want_summary: Dict[str, object],
    float_atol: float = 0.0,
) -> None:
    assert got["operational_status"] == want["operational_status"]
    assert got["comm_loss_events"] == want["comm_loss_events"]

    for fld in CHUNK_ARRAY_FIELDS:
        g_arr = np.asarray(got[fld])
        w_arr = np.asarray(want[fld])
        if np.issubdtype(w_arr.dtype, np.floating):
            np.testing.assert_allclose(
                g_arr, w_arr, rtol=0.0, atol=float_atol, equal_nan=True, err_msg=fld
            )
            if float_atol == 0.0:
                _assert_float_bits_equal(g_arr, w_arr, fld)
        else:
            np.testing.assert_array_equal(g_arr, w_arr, err_msg=fld)

    for sn in want["gate1_per_scorer"]:
        g_sc = np.asarray(got["gate1_per_scorer"][sn], dtype=np.float64)
        w_sc = np.asarray(want["gate1_per_scorer"][sn], dtype=np.float64)
        np.testing.assert_allclose(
            g_sc, w_sc, rtol=0.0, atol=float_atol, equal_nan=True, err_msg=f"scorer:{sn}"
        )
        if float_atol == 0.0:
            _assert_float_bits_equal(g_sc, w_sc, f"scorer:{sn}")

    for key in (
        "diagnosed_episodes",
        "lifecycle_decisions",
        "emitted_notifications",
        "retrospective_updates",
        "retrospective_v51_episodes",
        "retrospective_v51_decisions",
    ):
        assert got[key] == want[key], f"Mismatch in {key}"

    assert _ep_tuples(got_flush["realtime_episodes"]) == _ep_tuples(
        want_flush["realtime_episodes"]
    )
    assert _dec_tuples(got_flush["realtime_decisions"]) == _dec_tuples(
        want_flush["realtime_decisions"]
    )
    assert _dec_tuples(got_flush["realtime_emitted_notifications"]) == _dec_tuples(
        want_flush["realtime_emitted_notifications"]
    )
    assert _ep_tuples(got_flush["retrospective_v51_episodes"]) == _ep_tuples(
        want_flush["retrospective_v51_episodes"]
    )
    assert _dec_tuples(got_flush["retrospective_v51_decisions"]) == _dec_tuples(
        want_flush["retrospective_v51_decisions"]
    )

    for sk in (
        "reference_sufficient",
        "reference_hold_reason",
        "execution_path",
        "arm_name",
        "supported_context_tags",
        "min_context_ref_frames",
        "total_composite_regimes",
        "cumulative_valid_frames",
        "last_frame_id",
        "last_timestamp",
        "last_context_tag",
        "last_supported_context_tag",
        "last_composite_regime",
        "n_context_switches",
        "n_context_hold_frames",
        "unseen_tag_counts",
        "operational_status_counts",
        "n_comm_loss_events",
        "retrospective_queue_depth",
        "cumulative_stage2_active_fraction",
        "cumulative_equivalent_od2_fraction",
        "cumulative_extra_audit_fraction",
        "realtime_diagnosed_episodes",
        "realtime_emitted_notifications",
    ):
        assert got_summary[sk] == want_summary[sk], (
            f"operational_summary[{sk!r}] mismatch: {got_summary[sk]} != {want_summary[sk]}"
        )
    if float_atol == 0.0:
        assert np.float64(got_summary["frozen_cumulative_ledger"]).tobytes() == np.float64(
            want_summary["frozen_cumulative_ledger"]
        ).tobytes()


@pytest.fixture(scope="module")
def fitted_m2_fixture():
    X_ref, tags_ref, fnames = _make_phase2_dataset(seed=20261209, d=5)
    bundle = fit_context_conditioned_bundle(
        X_ref,
        tags_ref,
        arm_name="M2",
        K_per_context=1,
        feature_names=fnames,
        min_context_ref_frames=160,
        random_state=0,
    )
    eval_data = _make_rich_eval_stream(seed=7777, d=5)
    return bundle, fnames, eval_data


@pytest.fixture(scope="module")
def fitted_m3_fixture():
    X_ref, tags_ref, fnames = _make_phase2_dataset(seed=20261210, d=5)
    bundle = fit_context_conditioned_bundle(
        X_ref,
        tags_ref,
        arm_name="M3",
        K_per_context="auto",
        feature_names=fnames,
        min_context_ref_frames=160,
        random_state=0,
    )
    eval_data = _make_rich_eval_stream(seed=8888, d=5)
    return bundle, fnames, eval_data


# ---------------------------------------------------------------------------
# 1. Cross-process PYTHONHASHSEED fingerprint determinism & separate-process restore
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("fixture_name", ["fitted_m2_fixture", "fitted_m3_fixture"])
@pytest.mark.parametrize("include_models", [True, False])
def test_cross_process_save_restore_equivalence(
    request, fixture_name: str, include_models: bool
):
    """Continuous single-process run vs separate OS process checkpoint restore (`M2` and `M3`)."""
    bundle, fnames, (X, tags, fids, ts) = request.getfixturevalue(fixture_name)
    cut = 118  # Mid-anomaly, mid-retrospective-queue, partial scout block

    cont_eng = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
    c1 = cont_eng.process_chunk(X[:cut], tags[:cut], frame_ids=fids[:cut], timestamps=ts[:cut])
    cont_eng.notify_comm_loss(float(ts[cut - 1] + 45.0), reason="mid_stream_heartbeat_probe")
    c2 = cont_eng.process_chunk(X[cut:], tags[cut:], frame_ids=fids[cut:], timestamps=ts[cut:])
    cont_sum = cont_eng.operational_summary()
    cont_flush = cont_eng.flush()
    want_merged = _merge_chunks([c1, c2], cont_eng.scorer_names)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        ckpt_path = tmp / "phase2_ctx.ckpt"
        bundle_path = tmp / "bundle_snap.pkl"
        data_path = tmp / "tail_inputs.npz"
        out_json = tmp / "child_out.json"

        eng1 = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
        fp_parent = eng1.get_identity_fingerprint()
        assert fp_parent["schema_version"] == CONTEXT_IDENTITY_SCHEMA_VERSION
        for region_key in (
            "context_schema_sha256",
            "context_models_sha256",
            "gate1_model_sha256",
            "cusum_model_sha256",
            "spatial_model_sha256",
            "calibration_state_sha256",
            "observation_config_sha256",
            "feature_order_sha256",
            "composite_sha256",
        ):
            assert isinstance(fp_parent[region_key], str) and len(fp_parent[region_key]) == 64

        p1 = eng1.process_chunk(X[:cut], tags[:cut], frame_ids=fids[:cut], timestamps=ts[:cut])
        eng1.notify_comm_loss(float(ts[cut - 1] + 45.0), reason="mid_stream_heartbeat_probe")
        sha = eng1.save_checkpoint(ckpt_path, include_fitted_models=include_models)
        assert isinstance(sha, str) and len(sha) == 64

        if not include_models:
            from context_conditioned_nsad.engine import _make_picklable_bundle_snapshot

            bundle_path.write_bytes(
                pickle.dumps(
                    _make_picklable_bundle_snapshot(bundle),
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
            )

        np.savez(
            data_path,
            X_tail=X[cut:],
            tags_tail=np.asarray(tags[cut:], dtype=object),
            fids_tail=fids[cut:],
            ts_tail=ts[cut:],
        )

        child_code = f"""
import json, pathlib, pickle
import numpy as np
from context_conditioned_nsad.engine import ContextConditionedNSADEngine
from context_conditioned_nsad.tests.test_context_engine_lifecycle import (
    _merge_chunks, _serialize_merged_for_json, _ep_tuples, _dec_tuples
)

tmp = pathlib.Path({str(tmp)!r})
ckpt_path = tmp / "phase2_ctx.ckpt"
include_models = {include_models!r}
ext_bundle = None
if not include_models:
    ext_bundle = pickle.loads((tmp / "bundle_snap.pkl").read_bytes())

npz = np.load(tmp / "tail_inputs.npz", allow_pickle=True)
restored = ContextConditionedNSADEngine.load_checkpoint(
    ckpt_path,
    bundle=ext_bundle,
    expected_feature_names={list(fnames)!r},
    expected_supported_contexts=["BATCH_HIGH", "BATCH_LOW", "IDLE"],
    expected_config={{"expected_sampling_interval": 10.0, "wakeup_mode": "E_adaptive_allocator"}},
)
fp_child = restored.get_identity_fingerprint()
c_tail = restored.process_chunk(
    npz["X_tail"],
    [str(t) for t in npz["tags_tail"].tolist()],
    frame_ids=npz["fids_tail"],
    timestamps=npz["ts_tail"],
)
summary_before_flush = restored.operational_summary()
fl = restored.flush()
merged_tail = _merge_chunks([c_tail], restored.scorer_names)
payload = {{
    "fp_child": {{
        k: (list(v) if isinstance(v, tuple) else v) for k, v in fp_child.items()
    }},
    "tail": _serialize_merged_for_json(merged_tail),
    "flush": {{
        "realtime_episodes": _ep_tuples(fl["realtime_episodes"]),
        "realtime_decisions": _dec_tuples(fl["realtime_decisions"]),
        "realtime_emitted_notifications": _dec_tuples(fl["realtime_emitted_notifications"]),
        "retrospective_v51_episodes": _ep_tuples(fl["retrospective_v51_episodes"]),
        "retrospective_v51_decisions": _dec_tuples(fl["retrospective_v51_decisions"]),
    }},
    "summary": {{
        k: (list(v) if isinstance(v, tuple) else v)
        for k, v in summary_before_flush.items()
    }},
}}
(tmp / "child_out.json").write_text(json.dumps(payload), encoding="utf-8")
"""
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = "31415926"
        env["PYTHONPATH"] = str(REPO_ROOT) + (
            os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
        )
        subprocess.run(
            [sys.executable, "-c", child_code],
            cwd=REPO_ROOT,
            env=env,
            check=True,
        )

        child = json.loads(out_json.read_text(encoding="utf-8"))
        for k, v in fp_parent.items():
            exp_v = list(v) if isinstance(v, tuple) else v
            assert child["fp_child"][k] == exp_v, f"Cross-process fingerprint drift in {k}"

        p1_ser = _merge_chunks([p1], eng1.scorer_names)
        tail_ser = child["tail"]

        reconstructed: Dict[str, object] = {
            "operational_status": p1_ser["operational_status"] + tail_ser["operational_status"],
            "comm_loss_events": p1_ser["comm_loss_events"] + tail_ser["comm_loss_events"],
            "gate1_per_scorer": {},
            "diagnosed_episodes": p1_ser["diagnosed_episodes"]
            + [tuple(x) for x in tail_ser["diagnosed_episodes"]],
            "lifecycle_decisions": [],
            "emitted_notifications": [],
            "retrospective_updates": [],
            "retrospective_v51_episodes": p1_ser["retrospective_v51_episodes"]
            + [tuple(x) for x in tail_ser["retrospective_v51_episodes"]],
            "retrospective_v51_decisions": [],
        }

        def _norm_ep_list(lst):
            return [(int(x[0]), int(x[1]), int(x[2]), str(x[3])) for x in lst]

        def _norm_dec_list(lst):
            return [
                (
                    int(x[0]),
                    int(x[1]),
                    int(x[2]),
                    str(x[3]),
                    bool(x[4]),
                    None if x[5] is None else int(x[5]),
                )
                for x in lst
            ]

        def _norm_upd_list(lst):
            return [(x[0], x[1], x[2], x[3], tuple(x[4]), tuple(x[5])) for x in lst]

        reconstructed["diagnosed_episodes"] = p1_ser["diagnosed_episodes"] + _norm_ep_list(
            tail_ser["diagnosed_episodes"]
        )
        reconstructed["retrospective_v51_episodes"] = p1_ser[
            "retrospective_v51_episodes"
        ] + _norm_ep_list(tail_ser["retrospective_v51_episodes"])
        reconstructed["lifecycle_decisions"] = p1_ser["lifecycle_decisions"] + _norm_dec_list(
            tail_ser["lifecycle_decisions"]
        )
        reconstructed["emitted_notifications"] = p1_ser[
            "emitted_notifications"
        ] + _norm_dec_list(tail_ser["emitted_notifications"])
        reconstructed["retrospective_v51_decisions"] = p1_ser[
            "retrospective_v51_decisions"
        ] + _norm_dec_list(tail_ser["retrospective_v51_decisions"])
        reconstructed["retrospective_updates"] = p1_ser[
            "retrospective_updates"
        ] + _norm_upd_list(tail_ser["retrospective_updates"])

        for sn in eng1.scorer_names:
            tail_bytes = bytes.fromhex(tail_ser["gate1_per_scorer__hex"][sn])
            tail_arr = np.frombuffer(tail_bytes, dtype=np.float64)
            reconstructed["gate1_per_scorer"][sn] = np.concatenate(
                [p1_ser["gate1_per_scorer"][sn], tail_arr]
            )

        for fld in CHUNK_ARRAY_FIELDS:
            head_arr = np.asarray(p1_ser[fld])
            if f"{fld}__hex" in tail_ser:
                tail_arr = np.frombuffer(
                    bytes.fromhex(tail_ser[f"{fld}__hex"]), dtype=np.float64
                )
            else:
                tail_arr = np.asarray(tail_ser[fld], dtype=head_arr.dtype)
            reconstructed[fld] = np.concatenate([head_arr, tail_arr])

        assert reconstructed["operational_status"] == want_merged["operational_status"]
        assert reconstructed["comm_loss_events"] == want_merged["comm_loss_events"]
        for fld in CHUNK_ARRAY_FIELDS:
            g_arr = np.asarray(reconstructed[fld])
            w_arr = np.asarray(want_merged[fld])
            if np.issubdtype(w_arr.dtype, np.floating):
                _assert_float_bits_equal(g_arr, w_arr, fld)
            else:
                np.testing.assert_array_equal(g_arr, w_arr)

        for sn in eng1.scorer_names:
            _assert_float_bits_equal(
                reconstructed["gate1_per_scorer"][sn],
                want_merged["gate1_per_scorer"][sn],
                f"scorer:{sn}",
            )

        for key in (
            "diagnosed_episodes",
            "lifecycle_decisions",
            "emitted_notifications",
            "retrospective_updates",
            "retrospective_v51_episodes",
            "retrospective_v51_decisions",
        ):
            assert reconstructed[key] == want_merged[key], key

        assert _norm_ep_list(child["flush"]["realtime_episodes"]) == _ep_tuples(
            cont_flush["realtime_episodes"]
        )
        assert _norm_dec_list(child["flush"]["realtime_decisions"]) == _dec_tuples(
            cont_flush["realtime_decisions"]
        )
        assert _norm_ep_list(child["flush"]["retrospective_v51_episodes"]) == _ep_tuples(
            cont_flush["retrospective_v51_episodes"]
        )
        assert child["summary"]["n_context_switches"] == cont_sum["n_context_switches"]
        assert child["summary"]["n_comm_loss_events"] == cont_sum["n_comm_loss_events"]
        assert child["summary"]["execution_path"] == cont_sum["execution_path"]
        assert (
            np.float64(child["summary"]["frozen_cumulative_ledger"]).tobytes()
            == np.float64(cont_sum["frozen_cumulative_ledger"]).tobytes()
        )


# ---------------------------------------------------------------------------
# 2. Save/restore immediately BEFORE, ON, and AFTER command tag switches
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("cut", [44, 45, 46, 94, 95, 96])
def test_checkpoint_immediately_before_on_and_after_tag_switch(fitted_m2_fixture, cut: int):
    """Switch boundaries occur at frame 45 (`IDLE -> BATCH_LOW`) and frame 95 (`BATCH_LOW -> BATCH_HIGH`)."""
    bundle, _, (X, tags, fids, ts) = fitted_m2_fixture

    ref_eng = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
    ref_out = ref_eng.process_chunk(X, tags, frame_ids=fids, timestamps=ts)
    ref_sum = ref_eng.operational_summary()
    ref_fl = ref_eng.flush()
    ref_merged = _merge_chunks([ref_out], ref_eng.scorer_names)

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt = pathlib.Path(tmpdir) / f"switch_{cut}.pkl"
        e1 = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
        o1 = e1.process_chunk(X[:cut], tags[:cut], frame_ids=fids[:cut], timestamps=ts[:cut])
        e1.save_checkpoint(ckpt)

        e2 = ContextConditionedNSADEngine.load_checkpoint(ckpt)
        o2 = e2.process_chunk(X[cut:], tags[cut:], frame_ids=fids[cut:], timestamps=ts[cut:])
        s2 = e2.operational_summary()
        fl2 = e2.flush()

    _assert_exact_run_match(
        _merge_chunks([o1, o2], e2.scorer_names),
        ref_merged,
        got_flush=fl2,
        want_flush=ref_fl,
        got_summary=s2,
        want_summary=ref_sum,
    )


# ---------------------------------------------------------------------------
# 3. Save/restore during HOLD (`CONTEXT_UNSEEN_OR_THIN_HOLD` & `REFERENCE_INSUFFICIENT_HOLD`)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("hold_cut", [145, 152, 165, 170])
def test_checkpoint_during_context_unseen_or_thin_hold(fitted_m2_fixture, hold_cut: int):
    """Frames 145..159 are `UNSEEN_EMERGENCY_MODE` and 160..169 are under-sampled `MAINT_RARE`."""
    bundle, _, (X, tags, fids, ts) = fitted_m2_fixture

    ref_eng = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
    ref_out = ref_eng.process_chunk(X, tags, frame_ids=fids, timestamps=ts)
    ref_sum = ref_eng.operational_summary()
    ref_fl = ref_eng.flush()
    ref_merged = _merge_chunks([ref_out], ref_eng.scorer_names)

    assert all(
        st == OP_CONTEXT_UNSEEN_OR_THIN_HOLD for st in ref_out.operational_status[145:170]
    )
    assert np.all(ref_out.hold_mask[145:170])
    assert not np.any(ref_out.normal_confirmed_mask[145:170])

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt = pathlib.Path(tmpdir) / f"hold_{hold_cut}.pkl"
        e1 = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
        o1 = e1.process_chunk(
            X[:hold_cut], tags[:hold_cut], frame_ids=fids[:hold_cut], timestamps=ts[:hold_cut]
        )
        e1.save_checkpoint(ckpt)

        e2 = ContextConditionedNSADEngine.load_checkpoint(ckpt)
        o2 = e2.process_chunk(
            X[hold_cut:], tags[hold_cut:], frame_ids=fids[hold_cut:], timestamps=ts[hold_cut:]
        )
        s2 = e2.operational_summary()
        fl2 = e2.flush()

    _assert_exact_run_match(
        _merge_chunks([o1, o2], e2.scorer_names),
        ref_merged,
        got_flush=fl2,
        want_flush=ref_fl,
        got_summary=s2,
        want_summary=ref_sum,
    )


def test_checkpoint_during_reference_insufficient_hold(fitted_m2_fixture):
    """Engine in `OP_REFERENCE_INSUFFICIENT_HOLD` preserves watermarks, hold reason, and zero normal counts."""
    bundle, _, (X, tags, fids, ts) = fitted_m2_fixture
    insufficient_bundle = copy.copy(bundle)
    insufficient_sp = copy.copy(bundle.spatial_diag)
    insufficient_sp._n_ref = 2  # Below min_reference_windows=30
    insufficient_bundle.spatial_diag = insufficient_sp

    ref_eng = ContextConditionedNSADEngine(insufficient_bundle, expected_sampling_interval=10.0)
    assert not ref_eng.reference_sufficient
    assert "min_reference_windows" in ref_eng.operational_summary()["reference_hold_reason"]
    ref_out = ref_eng.process_chunk(X[:40], tags[:40], frame_ids=fids[:40], timestamps=ts[:40])
    ref_sum = ref_eng.operational_summary()
    ref_fl = ref_eng.flush()
    assert all(
        st == OP_REFERENCE_INSUFFICIENT_HOLD
        for i, st in enumerate(ref_out.operational_status)
        if np.all(np.isfinite(X[i]))
    )
    assert ref_sum["operational_status_counts"][OP_OBSERVED_NORMAL] == 0

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt = pathlib.Path(tmpdir) / "ref_insuff.pkl"
        e1 = ContextConditionedNSADEngine(insufficient_bundle, expected_sampling_interval=10.0)
        o1 = e1.process_chunk(X[:20], tags[:20], frame_ids=fids[:20], timestamps=ts[:20])
        e1.save_checkpoint(ckpt)

        e2 = ContextConditionedNSADEngine.load_checkpoint(ckpt)
        assert not e2.reference_sufficient
        o2 = e2.process_chunk(
            X[20:40], tags[20:40], frame_ids=fids[20:40], timestamps=ts[20:40]
        )
        s2 = e2.operational_summary()
        fl2 = e2.flush()

    _assert_exact_run_match(
        _merge_chunks([o1, o2], e2.scorer_names),
        _merge_chunks([ref_out], ref_eng.scorer_names),
        got_flush=fl2,
        want_flush=ref_fl,
        got_summary=s2,
        want_summary=ref_sum,
    )


# ---------------------------------------------------------------------------
# 4. Save/restore across communication outage (`notify_comm_loss`) & NaN recovery row
# ---------------------------------------------------------------------------
def test_checkpoint_across_comm_loss_and_nan_recovery_row(fitted_m2_fixture):
    """Verify outage accounting & recovery when checkpointing between `notify_comm_loss`, NaN row 175, and finite row 176."""
    bundle, _, (X, tags, fids, ts) = fitted_m2_fixture
    hb_ts = float(ts[174] + 60.0)

    ref_eng = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
    r1 = ref_eng.process_chunk(X[:175], tags[:175], frame_ids=fids[:175], timestamps=ts[:175])
    ev_ref = ref_eng.notify_comm_loss(hb_ts, reason="adapter_watchdog_timeout")
    assert ev_ref["operational_status"] == OP_COMM_LOSS_GAP
    assert ev_ref["is_observable"] is False
    assert ev_ref["normal_confirmed"] is False
    assert ev_ref["outage_duration"] == pytest.approx(60.0)
    r2 = ref_eng.process_chunk(X[175:], tags[175:], frame_ids=fids[175:], timestamps=ts[175:])
    ref_sum = ref_eng.operational_summary()
    ref_fl = ref_eng.flush()
    ref_merged = _merge_chunks([r1, r2], ref_eng.scorer_names)

    # Row 175 is NaN after a 130s gap: must emit COMM_LOSS_GAP AND mark row 175 UNOBSERVABLE_MISSING_VALUE
    assert r2.operational_status[0] == OP_UNOBSERVABLE_MISSING
    assert len(r2.comm_loss_events) == 1
    assert r2.comm_loss_events[0]["before_frame_id"] == int(fids[175])

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)

        # Cut A: save right AFTER `notify_comm_loss`, BEFORE NaN recovery row 175
        ckpt_a = tmp / "comm_cut_after_notify.pkl"
        ea1 = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
        ao1 = ea1.process_chunk(X[:175], tags[:175], frame_ids=fids[:175], timestamps=ts[:175])
        ea1.notify_comm_loss(hb_ts, reason="adapter_watchdog_timeout")
        ea1.save_checkpoint(ckpt_a)

        ea2 = ContextConditionedNSADEngine.load_checkpoint(ckpt_a)
        ao2 = ea2.process_chunk(X[175:], tags[175:], frame_ids=fids[175:], timestamps=ts[175:])
        ea2_sum = ea2.operational_summary()
        ea2_fl = ea2.flush()
        _assert_exact_run_match(
            _merge_chunks([ao1, ao2], ea2.scorer_names),
            ref_merged,
            got_flush=ea2_fl,
            want_flush=ref_fl,
            got_summary=ea2_sum,
            want_summary=ref_sum,
        )

        # Cut B: save right AFTER NaN recovery row 175, BEFORE finite row 176
        ckpt_b = tmp / "comm_cut_after_nan.pkl"
        eb1 = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
        bo1 = eb1.process_chunk(X[:175], tags[:175], frame_ids=fids[:175], timestamps=ts[:175])
        eb1.notify_comm_loss(hb_ts, reason="adapter_watchdog_timeout")
        bo_nan = eb1.process_chunk(
            X[175:176], tags[175:176], frame_ids=fids[175:176], timestamps=ts[175:176]
        )
        assert bo_nan.operational_status == [OP_UNOBSERVABLE_MISSING]
        assert len(bo_nan.comm_loss_events) == 1
        eb1.save_checkpoint(ckpt_b)

        eb2 = ContextConditionedNSADEngine.load_checkpoint(ckpt_b)
        bo2 = eb2.process_chunk(X[176:], tags[176:], frame_ids=fids[176:], timestamps=ts[176:])
        assert bo2.comm_loss_events == []
        eb2_sum = eb2.operational_summary()
        eb2_fl = eb2.flush()
        _assert_exact_run_match(
            _merge_chunks([bo1, bo_nan, bo2], eb2.scorer_names),
            ref_merged,
            got_flush=eb2_fl,
            want_flush=ref_fl,
            got_summary=eb2_sum,
            want_summary=ref_sum,
        )


# ---------------------------------------------------------------------------
# 5. Unmatured retrospective episodes, open/pending episodes, and audit state
# ---------------------------------------------------------------------------
def test_unmatured_retrospective_episode_and_active_audit_state_inheritance(fitted_m2_fixture):
    """Save/restore while an anomaly episode is open, scout block is partial, and 56 frames are maturing."""
    bundle, _, (X, tags, fids, ts) = fitted_m2_fixture

    ref_eng = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
    ref_out = ref_eng.process_chunk(X, tags, frame_ids=fids, timestamps=ts)
    ref_sum = ref_eng.operational_summary()
    ref_fl = ref_eng.flush()
    ref_merged = _merge_chunks([ref_out], ref_eng.scorer_names)

    for cut, expect_open in ((115, True), (130, False)):
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = pathlib.Path(tmpdir) / f"mid_ep_{cut}.pkl"
            e1 = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
            o1 = e1.process_chunk(X[:cut], tags[:cut], frame_ids=fids[:cut], timestamps=ts[:cut])

            assert len(e1._retro_maturation_queue) == e1.RETRO_MATURATION_LAG == 56
            assert 0 < e1.cusum._blk_count < 16
            if expect_open:
                assert e1.lifecycle_realtime._open_ep is not None

            e1.save_checkpoint(ckpt)
            e2 = ContextConditionedNSADEngine.load_checkpoint(ckpt)
            assert len(e2._retro_maturation_queue) == 56
            assert e2.cusum._blk_count == e1.cusum._blk_count

            o2 = e2.process_chunk(X[cut:], tags[cut:], frame_ids=fids[cut:], timestamps=ts[cut:])
            s2 = e2.operational_summary()
            fl2 = e2.flush()

            _assert_exact_run_match(
                _merge_chunks([o1, o2], e2.scorer_names),
                ref_merged,
                got_flush=fl2,
                want_flush=ref_fl,
                got_summary=s2,
                want_summary=ref_sum,
            )


# ---------------------------------------------------------------------------
# 6. IEEE-754 bit-exact cumulative ledger across chained sequential restarts
# ---------------------------------------------------------------------------
def test_cumulative_ledger_ieee754_bit_exact_across_multiple_sequential_restarts(
    fitted_m2_fixture,
):
    bundle, _, (X, tags, fids, ts) = fitted_m2_fixture

    ref_eng = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
    ref_out = ref_eng.process_chunk(X, tags, frame_ids=fids, timestamps=ts)

    cuts = [0, 47, 112, 156, 176, 211, len(X)]
    outs = []
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        cur_ckpt = None
        last_eng = None
        for idx in range(len(cuts) - 1):
            a, b = cuts[idx], cuts[idx + 1]
            if cur_ckpt is None:
                eng = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
            else:
                eng = ContextConditionedNSADEngine.load_checkpoint(
                    cur_ckpt, bundle=(bundle if idx % 2 == 1 else None)
                )
            outs.append(
                eng.process_chunk(X[a:b], tags[a:b], frame_ids=fids[a:b], timestamps=ts[a:b])
            )
            cur_ckpt = tmp / f"chain_{idx}.pkl"
            eng.save_checkpoint(cur_ckpt, include_fitted_models=(idx % 2 == 1))
            last_eng = eng

    assert last_eng is not None
    chained_ledger = np.concatenate([o.frozen_cumulative_ledger for o in outs])
    assert chained_ledger.tobytes() == ref_out.frozen_cumulative_ledger.tobytes()
    assert (
        np.float64(last_eng.operational_summary()["frozen_cumulative_ledger"]).tobytes()
        == np.float64(ref_eng.operational_summary()["frozen_cumulative_ledger"]).tobytes()
    )


# ---------------------------------------------------------------------------
# 7. Identity mismatch rejection matrix & core v3 / legacy format incompatibility
# ---------------------------------------------------------------------------
def test_identity_mismatch_rejection_matrix_and_core_format_incompatibility(fitted_m2_fixture):
    bundle, fnames, (X, tags, fids, ts) = fitted_m2_fixture
    X_ref, tags_ref, _ = _make_phase2_dataset(seed=20261209, d=5)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        p2_ckpt = tmp / "phase2_valid.pkl"
        p2_nomodel_ckpt = tmp / "phase2_nomodel.pkl"
        core_ckpt = tmp / "core_v3.pkl"
        p2_v1_ckpt = tmp / "phase2_legacy_v1.pkl"

        eng = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
        eng.process_chunk(X[:40], tags[:40], frame_ids=fids[:40], timestamps=ts[:40])
        assert eng.get_state_dict()["format_version"] == CONTEXT_CHECKPOINT_FORMAT_VERSION == (
            "nsad_phase2_context_streaming_v2"
        )
        eng.save_checkpoint(p2_ckpt, include_fitted_models=True)
        eng.save_checkpoint(p2_nomodel_ckpt, include_fitted_models=False)

        # (1) Bidirectional format incompatibility with frozen core NSADStreamingEngine (v3)
        core_eng, _ = build_frozen_unconditioned_engine(X_ref, K=1, feature_names=fnames)
        core_eng.process_chunk(X[:20], frame_ids=fids[:20], timestamps=ts[:20])
        core_eng.save_checkpoint(core_ckpt, include_fitted_models=True)

        with pytest.raises(ValueError, match="Phase 2 context checkpoint"):
            ContextConditionedNSADEngine.load_checkpoint(core_ckpt)
        with pytest.raises(ValueError):
            NSADStreamingEngine.load_checkpoint(p2_ckpt)

        # (1b) Legacy Phase 2 draft v1 format (`nsad_v5.2.1_phase2_context_streaming_v1`) rejected
        v1_env = pickle.loads(p2_ckpt.read_bytes())
        v1_env["format_version"] = "nsad_v5.2.1_phase2_context_streaming_v1"
        p2_v1_ckpt.write_bytes(pickle.dumps(v1_env, protocol=pickle.HIGHEST_PROTOCOL))
        with pytest.raises(ValueError, match="nsad_phase2_context_streaming_v2"):
            ContextConditionedNSADEngine.load_checkpoint(p2_v1_ckpt)

        # (2) Corrupted payload bytes (SHA-256 digest mismatch)
        corrupt_ckpt = tmp / "corrupt.pkl"
        env = pickle.loads(p2_ckpt.read_bytes())
        env["payload_bytes"] = env["payload_bytes"][:-4] + b"\x00\x01\x02\x03"
        corrupt_ckpt.write_bytes(pickle.dumps(env, protocol=pickle.HIGHEST_PROTOCOL))
        with pytest.raises(ValueError, match="SHA256 mismatch"):
            ContextConditionedNSADEngine.load_checkpoint(corrupt_ckpt)

        # (3) include_fitted_models=False without supplying bundle
        with pytest.raises(ValueError, match="include_fitted_models=False"):
            ContextConditionedNSADEngine.load_checkpoint(p2_nomodel_ckpt)

        # (4) Tag set mismatch (tag renamed in bundle and via expected_supported_contexts)
        tags_renamed = ["BATCH_XL" if t == "BATCH_HIGH" else t for t in tags_ref]
        bundle_renamed_tag = fit_context_conditioned_bundle(
            X_ref,
            tags_renamed,
            arm_name="M2",
            K_per_context=1,
            feature_names=fnames,
            min_context_ref_frames=160,
            random_state=0,
        )
        with pytest.raises(CheckpointIdentityError, match="context_schema"):
            ContextConditionedNSADEngine.load_checkpoint(
                p2_nomodel_ckpt, bundle=bundle_renamed_tag
            )
        with pytest.raises(CheckpointIdentityError, match="context_schema"):
            ContextConditionedNSADEngine.load_checkpoint(
                p2_ckpt, expected_supported_contexts=["IDLE", "BATCH_LOW", "WRONG_TAG"]
            )

        # (5) Support threshold (`min_context_ref_frames`) mismatch
        bundle_diff_support = fit_context_conditioned_bundle(
            X_ref,
            tags_ref,
            arm_name="M2",
            K_per_context=1,
            feature_names=fnames,
            min_context_ref_frames=200,
            random_state=0,
        )
        with pytest.raises(CheckpointIdentityError, match="context_schema"):
            ContextConditionedNSADEngine.load_checkpoint(
                p2_nomodel_ckpt, bundle=bundle_diff_support
            )

        # (6) Different host / calibrated normal reference with identical tags and feature names
        X_ref_other, tags_ref_other, _ = _make_phase2_dataset(seed=999999, d=5)
        bundle_other_host = fit_context_conditioned_bundle(
            X_ref_other,
            tags_ref_other,
            arm_name="M2",
            K_per_context=1,
            feature_names=fnames,
            min_context_ref_frames=160,
            random_state=0,
        )
        with pytest.raises(CheckpointIdentityError, match="context_models"):
            ContextConditionedNSADEngine.load_checkpoint(
                p2_nomodel_ckpt, bundle=bundle_other_host
            )

        # (7) Permuted feature order in bundle and via expected_feature_names
        permuted_fnames = (fnames[1], fnames[0], *fnames[2:])
        bundle_perm_names = copy.copy(bundle)
        bundle_perm_names.feature_names = permuted_fnames
        with pytest.raises(CheckpointIdentityError, match="feature_order"):
            ContextConditionedNSADEngine.load_checkpoint(
                p2_nomodel_ckpt, bundle=bundle_perm_names
            )
        with pytest.raises(CheckpointIdentityError, match="feature_order"):
            ContextConditionedNSADEngine.load_checkpoint(
                p2_ckpt, expected_feature_names=permuted_fnames
            )

        # (8) Feature count mismatch
        X_ref_4d, tags_ref_4d, fnames_4d = _make_phase2_dataset(seed=20261209, d=4)
        bundle_4d = fit_context_conditioned_bundle(
            X_ref_4d,
            tags_ref_4d,
            arm_name="M2",
            K_per_context=1,
            feature_names=fnames_4d,
            min_context_ref_frames=160,
            random_state=0,
        )
        with pytest.raises(CheckpointIdentityError, match="feature_count"):
            ContextConditionedNSADEngine.load_checkpoint(p2_nomodel_ckpt, bundle=bundle_4d)
        with pytest.raises(CheckpointIdentityError, match="feature_count"):
            ContextConditionedNSADEngine.load_checkpoint(
                p2_ckpt, expected_feature_names=fnames_4d
            )

        # (9) Calibration state mismatch (mutated threshold matrix)
        bundle_mut_cal = copy.copy(bundle)
        bundle_mut_cal.thr_matrix = bundle.thr_matrix.copy() * 1.05
        with pytest.raises(CheckpointIdentityError, match="calibration_state"):
            ContextConditionedNSADEngine.load_checkpoint(
                p2_nomodel_ckpt, bundle=bundle_mut_cal
            )

        # (10) CUSUM & Spatial model mismatches
        bundle_mut_cusum = copy.copy(bundle)
        mut_ts = copy.copy(bundle.cusum_model)
        mut_ts.slack_k = float(bundle.cusum_model.slack_k) + 0.1
        bundle_mut_cusum.cusum_model = mut_ts
        with pytest.raises(CheckpointIdentityError, match="cusum_model"):
            ContextConditionedNSADEngine.load_checkpoint(
                p2_nomodel_ckpt, bundle=bundle_mut_cusum
            )

        bundle_mut_sp = copy.copy(bundle)
        mut_sp = copy.copy(bundle.spatial_diag)
        mut_sp.z_threshold = float(bundle.spatial_diag.z_threshold) + 0.5
        bundle_mut_sp.spatial_diag = mut_sp
        with pytest.raises(CheckpointIdentityError, match="spatial_model"):
            ContextConditionedNSADEngine.load_checkpoint(p2_nomodel_ckpt, bundle=bundle_mut_sp)

        # (11) Observation config mismatch & unknown config key rejection
        with pytest.raises(CheckpointIdentityError, match="observation_config"):
            ContextConditionedNSADEngine.load_checkpoint(
                p2_ckpt, expected_config={"expected_sampling_interval": 30.0}
            )
        with pytest.raises(CheckpointIdentityError, match="Unknown expected_config keys"):
            ContextConditionedNSADEngine.load_checkpoint(
                p2_ckpt, expected_config={"nonexistent_option": 123}
            )

        # (12) Failed load_state_dict must NOT mutate an already-running engine's state
        live_eng = ContextConditionedNSADEngine(bundle_other_host, expected_sampling_interval=10.0)
        live_eng.process_chunk(X[:15], tags[:15], frame_ids=fids[:15], timestamps=ts[:15])
        before_sum = live_eng.operational_summary()
        bad_state = eng.get_state_dict()
        with pytest.raises(CheckpointIdentityError):
            live_eng.load_state_dict(bad_state)
        assert live_eng.operational_summary() == before_sum


# ---------------------------------------------------------------------------
# 8. V5.2.3 `execution_info`, `numerical_identity`, & E1 / E3 / E12 non-regression
# ---------------------------------------------------------------------------
def test_v523_execution_info_and_e3_standard_blas_thread_variation(fitted_m2_fixture):
    """E3 non-regression: Standard path records BLAS threads in `environment` while allowing cross-thread save/restore."""
    bundle, fnames, (X, tags, fids, ts) = fitted_m2_fixture
    cut = 96

    env_std = dict(os.environ, NSAD_GATE1_PATH="Standard")
    with patch.dict(os.environ, env_std, clear=False):
        with threadpool_limits(limits=1, user_api="blas"):
            ref = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
            assert ref.execution_info["path"] == "Standard"
            r1 = ref.process_chunk(
                X[:cut], tags[:cut], frame_ids=fids[:cut], timestamps=ts[:cut]
            )
            r2 = ref.process_chunk(
                X[cut:], tags[cut:], frame_ids=fids[cut:], timestamps=ts[cut:]
            )
            ref_sum = ref.operational_summary()
            ref_fl = ref.flush()
            ref_merged = _merge_chunks([r1, r2], ref.scorer_names)

            eng = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
            o1 = eng.process_chunk(
                X[:cut], tags[:cut], frame_ids=fids[:cut], timestamps=ts[:cut]
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            ckpt = tmp / "std_blas_threads.ckpt"
            out_json = tmp / "std_child.json"
            np.savez(
                tmp / "tail.npz",
                X_tail=X[cut:],
                tags_tail=np.asarray(tags[cut:], dtype=object),
                fids_tail=fids[cut:],
                ts_tail=ts[cut:],
            )

            # Vary BLAS pool to 2 threads AFTER engine construction; Standard must allow save
            # and record operational `num_threads` in `environment` while omitting it from `numerical_identity`!
            with threadpool_limits(limits=2, user_api="blas"):
                st = eng.get_state_dict()
                exec_saved = st["execution_info"]
                assert exec_saved["path"] == "Standard"
                blas_pools_env = [
                    p
                    for p in exec_saved["environment"]["pools"]
                    if p.get("internal_api") != "openmp"
                ]
                if blas_pools_env:
                    assert any("num_threads" in p for p in blas_pools_env)
                assert all(
                    "num_threads" not in p
                    for p in exec_saved["numerical_identity"]["pools"]
                )
                eng.save_checkpoint(ckpt)

            # Restore in separate OS process with OPENBLAS_NUM_THREADS=3 under Standard
            child_code = f"""
import json, pathlib
import numpy as np
from context_conditioned_nsad.engine import ContextConditionedNSADEngine
from context_conditioned_nsad.tests.test_context_engine_lifecycle import (
    _merge_chunks, _serialize_merged_for_json, _ep_tuples, _dec_tuples
)

tmp = pathlib.Path({str(tmp)!r})
npz = np.load(tmp / "tail.npz", allow_pickle=True)
restored = ContextConditionedNSADEngine.load_checkpoint(
    tmp / "std_blas_threads.ckpt",
    expected_feature_names={list(fnames)!r},
)
assert restored.execution_info["path"] == "Standard"
c_tail = restored.process_chunk(
    npz["X_tail"],
    [str(t) for t in npz["tags_tail"].tolist()],
    frame_ids=npz["fids_tail"],
    timestamps=npz["ts_tail"],
)
s = restored.operational_summary()
fl = restored.flush()
(tmp / "std_child.json").write_text(
    json.dumps({{
        "ledger_hex": c_tail.frozen_cumulative_ledger.astype(np.float64).tobytes().hex(),
        "g1_score_hex": c_tail.gate1_score.astype(np.float64).tobytes().hex(),
        "rt_ratio_hex": c_tail.realtime_ratio.astype(np.float64).tobytes().hex(),
        "status": c_tail.operational_status,
        "summary_ledger_hex": np.float64(s["frozen_cumulative_ledger"]).tobytes().hex(),
        "fl_rt": _ep_tuples(fl["realtime_episodes"]),
    }}),
    encoding="utf-8",
)
"""
            child_env = dict(
                os.environ,
                NSAD_GATE1_PATH="Standard",
                OPENBLAS_NUM_THREADS="3",
                MKL_NUM_THREADS="3",
                OMP_NUM_THREADS="1",
                PYTHONPATH=str(REPO_ROOT),
            )
            subprocess.run(
                [sys.executable, "-c", child_code],
                cwd=REPO_ROOT,
                env=child_env,
                check=True,
            )
            res = json.loads(out_json.read_text(encoding="utf-8"))
            assert res["status"] == r2.operational_status
            assert res["ledger_hex"] == r2.frozen_cumulative_ledger.astype(np.float64).tobytes().hex()
            assert res["g1_score_hex"] == r2.gate1_score.astype(np.float64).tobytes().hex()
            assert res["rt_ratio_hex"] == r2.realtime_ratio.astype(np.float64).tobytes().hex()
            assert (
                res["summary_ledger_hex"]
                == np.float64(ref_sum["frozen_cumulative_ledger"]).tobytes().hex()
            )
            assert len(res["fl_rt"]) == len(_ep_tuples(ref_fl["realtime_episodes"]))


def test_v523_e1_e12_openmp_lazy_startup_and_cold_child_restore(fitted_m2_fixture):
    """E1 & E12 non-regression: lazy Numba OpenMP pool startup must not break save or cold-child restore."""
    bundle, fnames, (X, tags, fids, ts) = fitted_m2_fixture
    cut = 112

    ref = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
    r_head = ref.process_chunk(X[:cut], tags[:cut], frame_ids=fids[:cut], timestamps=ts[:cut])
    r_tail = ref.process_chunk(X[cut:], tags[cut:], frame_ids=fids[cut:], timestamps=ts[cut:])
    ref_fl = ref.flush()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        ckpt = tmp / "post_openmp.ckpt"
        parent_report = tmp / "parent_openmp.json"
        child_report = tmp / "child_cold.json"
        bundle_file = tmp / "bundle.pkl"

        from context_conditioned_nsad.engine import _make_picklable_bundle_snapshot

        bundle_file.write_bytes(
            pickle.dumps(
                _make_picklable_bundle_snapshot(bundle), protocol=pickle.HIGHEST_PROTOCOL
            )
        )
        np.savez(
            tmp / "stream.npz",
            X=X,
            tags=np.asarray(tags, dtype=object),
            fids=fids,
            ts=ts,
        )

        # Parent starts COLD (before any Numba OpenMP call), builds engine, then triggers real
        # Numba parallel OpenMP startup (`compute_kernel_gram_matrix`), then saves checkpoint!
        parent_code = f"""
import json, pathlib, pickle
import numpy as np
from context_conditioned_nsad.engine import ContextConditionedNSADEngine
from lambda3_detector.core.kernels_jit import compute_kernel_gram_matrix
from lambda3_detector.gate2.execution_path import numerical_identity

tmp = pathlib.Path({str(tmp)!r})
bundle = pickle.loads((tmp / "bundle.pkl").read_bytes())
npz = np.load(tmp / "stream.npz", allow_pickle=True)
tags = [str(t) for t in npz["tags"].tolist()]

eng = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
before_info = eng.execution_info
eng.process_chunk(npz["X"][:{cut}], tags[:{cut}], frame_ids=npz["fids"][:{cut}], timestamps=npz["ts"][:{cut}])

# Trigger lazy Numba parallel runtime startup AFTER engine construction
compute_kernel_gram_matrix(np.eye(4, dtype=np.float64))

st = eng.get_state_dict()
after_info = st["execution_info"]
assert numerical_identity(before_info["path"], before_info["environment"]) == after_info["numerical_identity"]
eng.save_checkpoint(tmp / "post_openmp.ckpt")

openmp_before = [p["num_threads"] for p in before_info["environment"]["pools"] if p.get("internal_api") == "openmp"]
openmp_after = [p["num_threads"] for p in after_info["environment"]["pools"] if p.get("internal_api") == "openmp"]
(tmp / "parent_openmp.json").write_text(
    json.dumps({{"path": before_info["path"], "openmp_before": openmp_before, "openmp_after": openmp_after}}),
    encoding="utf-8",
)
"""
        base_env = dict(
            os.environ,
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            NUMBA_NUM_THREADS="4",
            PYTHONPATH=str(REPO_ROOT),
        )
        base_env.pop("OMP_NUM_THREADS", None)
        subprocess.run([sys.executable, "-c", parent_code], cwd=REPO_ROOT, env=base_env, check=True)
        p_rep = json.loads(parent_report.read_text(encoding="utf-8"))
        assert p_rep["path"] in ("Standard", "Optimized")

        # Cold child process does NOT import/call kernels_jit before load_checkpoint!
        child_code = f"""
import json, pathlib
import numpy as np
from context_conditioned_nsad.engine import ContextConditionedNSADEngine
from context_conditioned_nsad.tests.test_context_engine_lifecycle import _ep_tuples

tmp = pathlib.Path({str(tmp)!r})
npz = np.load(tmp / "stream.npz", allow_pickle=True)
tags = [str(t) for t in npz["tags"].tolist()]

restored = ContextConditionedNSADEngine.load_checkpoint(
    tmp / "post_openmp.ckpt",
    expected_feature_names={list(fnames)!r},
)
openmp_cold = [
    p["num_threads"]
    for p in restored.execution_info["environment"]["pools"]
    if p.get("internal_api") == "openmp"
]
c_tail = restored.process_chunk(
    npz["X"][{cut}:], tags[{cut}:], frame_ids=npz["fids"][{cut}:], timestamps=npz["ts"][{cut}:]
)
fl = restored.flush()
(tmp / "child_cold.json").write_text(
    json.dumps({{
        "openmp_cold": openmp_cold,
        "ledger_hex": c_tail.frozen_cumulative_ledger.astype(np.float64).tobytes().hex(),
        "g1_hex": c_tail.gate1_score.astype(np.float64).tobytes().hex(),
        "rt_hex": c_tail.realtime_ratio.astype(np.float64).tobytes().hex(),
        "fl_rt": _ep_tuples(fl["realtime_episodes"]),
    }}),
    encoding="utf-8",
)
"""
        cold_env = dict(
            os.environ,
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            PYTHONPATH=str(REPO_ROOT),
        )
        subprocess.run([sys.executable, "-c", child_code], cwd=REPO_ROOT, env=cold_env, check=True)
        c_rep = json.loads(child_report.read_text(encoding="utf-8"))
        assert len(r_head.operational_status) == cut
        assert c_rep["ledger_hex"] == r_tail.frozen_cumulative_ledger.astype(np.float64).tobytes().hex()
        assert c_rep["g1_hex"] == r_tail.gate1_score.astype(np.float64).tobytes().hex()
        assert c_rep["rt_hex"] == r_tail.realtime_ratio.astype(np.float64).tobytes().hex()
        assert len(c_rep["fl_rt"]) == len(_ep_tuples(ref_fl["realtime_episodes"]))


def test_v523_numerical_identity_rejections_and_optimized_pool_drift_guard(fitted_m2_fixture):
    """Reject path, CPU, library, BLAS, array_api_dispatch, or Optimized thread-pool drift BEFORE mutating state."""
    bundle, _, (X, tags, fids, ts) = fitted_m2_fixture

    eng = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
    eng.process_chunk(X[:32], tags[:32], frame_ids=fids[:32], timestamps=ts[:32])
    base_state = eng.get_state_dict()

    live = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
    live.process_chunk(X[:12], tags[:12], frame_ids=fids[:12], timestamps=ts[:12])
    snap_before = live.operational_summary()

    # (a) Missing execution_info
    st_missing = copy.deepcopy(base_state)
    st_missing.pop("execution_info")
    with pytest.raises(CheckpointIdentityError, match="numerical path mismatch or missing"):
        live.load_state_dict(st_missing)
    assert live.operational_summary() == snap_before

    # (b) Standard <-> Optimized path mismatch
    st_flip_path = copy.deepcopy(base_state)
    other_path = "Optimized" if base_state["execution_info"]["path"] == "Standard" else "Standard"
    st_flip_path["execution_info"]["path"] = other_path
    st_flip_path["execution_info"]["numerical_identity"] = numerical_identity(
        other_path, st_flip_path["execution_info"]["environment"]
    )
    with pytest.raises(CheckpointIdentityError, match="numerical path mismatch"):
        live.load_state_dict(st_flip_path)
    assert live.operational_summary() == snap_before

    # (c) CPU / library / array_api_dispatch drift in saved numerical environment
    for mut_fn in (
        lambda env: env.update(cpu="Synthetic Foreign CPU Model"),
        lambda env: env["libraries"].update(numpy="0.0.0-foreign"),
        lambda env: env.update(array_api_dispatch=not bool(env["array_api_dispatch"])),
    ):
        st_mut = copy.deepcopy(base_state)
        mut_fn(st_mut["execution_info"]["environment"])
        st_mut["execution_info"]["numerical_identity"] = numerical_identity(
            st_mut["execution_info"]["path"], st_mut["execution_info"]["environment"]
        )
        with pytest.raises(CheckpointIdentityError, match="numerical path/environment mismatch"):
            live.load_state_dict(st_mut)
        assert live.operational_summary() == snap_before

    # (d) Forged numerical_identity disagreeing with saved environment
    st_forged = copy.deepcopy(base_state)
    st_forged["execution_info"]["environment"]["cpu"] = "Tampered CPU Without Recomputing Identity"
    with pytest.raises(CheckpointIdentityError, match="numerical path/environment mismatch"):
        live.load_state_dict(st_forged)
    assert live.operational_summary() == snap_before

    # (e) Optimized-mode single-thread BLAS invariant: if an Optimized engine sees BLAS num_threads
    # drift from 1 -> 2 after construction, `_checkpoint_execution_info()` / `save_checkpoint()` MUST reject!
    env_1 = runtime_environment()
    blas_1 = [
        dict(p, num_threads=1)
        for p in env_1["pools"]
        if p.get("internal_api") != "openmp"
    ] or [
        {
            "user_api": "blas",
            "internal_api": "openblas",
            "version": "0.3.34",
            "architecture": "SkylakeX",
            "threading_layer": "pthreads",
            "num_threads": 1,
        }
    ]
    opt_construction_env = dict(env_1, pools=blas_1)
    opt_drifted_env = dict(
        env_1,
        pools=[dict(p, num_threads=2) for p in blas_1],
    )
    opt_openmp_only_env = dict(
        env_1,
        pools=blas_1
        + [
            {
                "user_api": "openmp",
                "internal_api": "openmp",
                "version": None,
                "architecture": None,
                "threading_layer": None,
                "num_threads": 16,
            }
        ],
    )
    with patch.object(
        eng.gate1_scorers,
        "_execution_info",
        {"path": "Optimized", "reason": "verified", "environment": opt_construction_env},
    ):
        # OpenMP pool addition in Optimized mode is operational only -> allowed (E1/E12)
        with patch(
            "lambda3_detector.gate2.execution_path.runtime_environment",
            return_value=opt_openmp_only_env,
        ):
            chk_ok = eng._checkpoint_execution_info()
            assert chk_ok["path"] == "Optimized"
            assert any(
                p.get("internal_api") == "openmp" for p in chk_ok["environment"]["pools"]
            )
            assert all(
                p.get("internal_api") != "openmp"
                for p in chk_ok["numerical_identity"]["pools"]
            )
        # BLAS num_threads drift (1 -> 2) in Optimized mode -> rejected with CheckpointIdentityError!
        with patch(
            "lambda3_detector.gate2.execution_path.runtime_environment",
            return_value=opt_drifted_env,
        ):
            with pytest.raises(
                CheckpointIdentityError, match="Numerical environment changed since engine construction"
            ):
                eng.get_state_dict()


# ---------------------------------------------------------------------------
# 9. PR #50 Integration: `fit_context_reference` + `save_reference`/`load_reference` + `CausalRateTransformer`
# ---------------------------------------------------------------------------
def test_pr50_public_model_builder_and_causal_rate_transformer_synchronized_restore():
    """End-to-end stateful sync of `CausalRateTransformer` + public `fit_context_reference` + `ContextConditionedNSADEngine`."""
    names = ("net_in_bytes", "cpu_util", "mem_util")
    kinds = {"net_in_bytes": "counter", "cpu_util": "instantaneous", "mem_util": "instantaneous"}
    rng = np.random.default_rng(5051)

    # Fit public reference in causal rate space via PR #50's `fit_context_reference`
    n_ref = 720
    X_rate_ref = np.empty((n_ref, 3), dtype=np.float64)
    tags_ref: List[str] = []
    for i in range(n_ref):
        if (i // 180) % 2 == 0:
            X_rate_ref[i] = [
                abs(rng.normal(150.0, 12.0)),
                rng.normal(0.15, 0.03),
                rng.normal(0.30, 0.02),
            ]
            tags_ref.append("IDLE")
        else:
            X_rate_ref[i] = [
                abs(rng.normal(950.0, 45.0)),
                rng.normal(0.75, 0.05),
                rng.normal(0.68, 0.03),
            ]
            tags_ref.append("ACTIVE")

    pub_bundle = fit_context_reference(
        X_rate_ref,
        tags_ref,
        feature_names=names,
        config=ReferenceFitConfig(K=1, random_state=0),
        min_context_ref_frames=200,
    )

    # Raw telemetry stream with cumulative counter, tag switches, UNSEEN hold, outage, counter reset, and anomaly
    n_live = 210
    cut = 105
    fids = np.arange(500, 500 + n_live, dtype=np.int64)
    ts = np.arange(n_live, dtype=np.float64) * 10.0
    # Outage at cut (between 104 and 105)
    fids[cut:] += 8
    ts[cut:] += 90.0

    raw = np.empty((n_live, 3), dtype=np.float64)
    live_tags: List[str] = []
    cum_bytes = 10_000.0
    for i in range(n_live):
        if i < 60:
            tg = "IDLE"
        elif i < 130:
            tg = "ACTIVE"
        elif i < 145:
            tg = "UNSEEN_DRAIN"
        else:
            tg = "IDLE"
        live_tags.append(tg)
        hot = tg == "ACTIVE"
        if i == cut + 6:
            cum_bytes = 25.0  # Counter reset!
        else:
            cum_bytes += abs(rng.normal(950.0 if hot else 150.0, 40.0 if hot else 10.0)) * 10.0
        raw[i, 0] = cum_bytes
        raw[i, 1] = rng.normal(0.75 if hot else 0.15, 0.05 if hot else 0.03)
        raw[i, 2] = rng.normal(0.68 if hot else 0.30, 0.03 if hot else 0.02)
    # Anomaly under ACTIVE tag (low-load observation under ACTIVE tag or sharp spike)
    raw[75:92, 1] += 0.55
    raw[75:92, 2] -= 0.35
    raw[165:180, 1] += 0.65

    perm = [2, 0, 1]  # Permuted telemetry column order after restart
    inv_perm = list(np.argsort(perm))

    def _new_tf() -> CausalRateTransformer:
        return CausalRateTransformer(
            feature_kinds=kinds,
            expected_sampling_interval=10.0,
            comm_loss_gap_multiplier=3.5,
        )

    # Uninterrupted baseline
    tf_full = _new_tf()
    eng_full = ContextConditionedNSADEngine(pub_bundle, expected_sampling_interval=10.0)
    rc_head_full = tf_full.process_chunk(
        raw[:cut], feature_names=names, timestamps=ts[:cut], frame_ids=fids[:cut]
    )
    out_head_full = eng_full.process_chunk(
        rc_head_full.values,
        live_tags[:cut],
        frame_ids=rc_head_full.frame_ids,
        timestamps=rc_head_full.timestamps,
    )
    hb_t = float(ts[cut - 1] + 50.0)
    ev_tf_full = tf_full.notify_comm_loss(hb_t)
    ev_eng_full = eng_full.notify_comm_loss(hb_t)

    rc_tail_full = tf_full.process_chunk(
        raw[cut:][:, perm],
        feature_names=tuple(names[j] for j in perm),
        timestamps=ts[cut:],
        frame_ids=fids[cut:],
    )
    out_tail_full = eng_full.process_chunk(
        rc_tail_full.values[:, inv_perm],
        live_tags[cut:],
        frame_ids=rc_tail_full.frame_ids,
        timestamps=rc_tail_full.timestamps,
    )
    sum_full = eng_full.operational_summary()
    fl_full = eng_full.flush()
    want_merged = _merge_chunks([out_head_full, out_tail_full], eng_full.scorer_names)

    # First post-outage row in rate space is NaN (counter delta across outage gap is undefined)
    # and MUST emit COMM_LOSS_GAP in BOTH preprocessor and engine!
    assert np.isnan(rc_tail_full.values[0, perm.index(0)])
    assert out_tail_full.operational_status[0] == OP_UNOBSERVABLE_MISSING
    assert len(rc_tail_full.comm_loss_events) == 1
    assert len(out_tail_full.comm_loss_events) == 1
    assert (
        rc_tail_full.comm_loss_events[0]["frame_id"]
        == out_tail_full.comm_loss_events[0]["before_frame_id"]
    )
    assert rc_tail_full.counter_reset_mask[6, perm.index(0)]
    assert np.all(out_tail_full.hold_mask[130 - cut : 145 - cut])

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        ref_path = tmp / "ctx_ref.pkl"
        ckpt_with_models = tmp / "ctx_with_models.ckpt"
        ckpt_no_models = tmp / "ctx_no_models.ckpt"
        tf_state_path = tmp / "rate_tf_state.pkl"

        save_reference(pub_bundle, ref_path)
        reloaded_bundle = load_reference(ref_path, expected_feature_names=names)

        tf_split = _new_tf()
        eng_split = ContextConditionedNSADEngine(reloaded_bundle, expected_sampling_interval=10.0)
        rc_head = tf_split.process_chunk(
            raw[:cut], feature_names=names, timestamps=ts[:cut], frame_ids=fids[:cut]
        )
        out_head = eng_split.process_chunk(
            rc_head.values,
            live_tags[:cut],
            frame_ids=rc_head.frame_ids,
            timestamps=rc_head.timestamps,
        )
        assert tf_split.notify_comm_loss(hb_t) == ev_tf_full
        assert eng_split.notify_comm_loss(hb_t) == ev_eng_full

        tf_state = tf_split.get_state()
        eng_state = eng_split.get_state_dict()
        assert tf_state["last_id"] == eng_state["last_frame_id"] == int(fids[cut - 1])
        assert tf_state["previous_time"] == eng_state["last_timestamp"] == float(ts[cut - 1])

        tf_state_path.write_bytes(pickle.dumps(tf_state, protocol=pickle.HIGHEST_PROTOCOL))
        eng_split.save_checkpoint(ckpt_with_models, include_fitted_models=True)
        eng_split.save_checkpoint(ckpt_no_models, include_fitted_models=False)

        for ckpt_p, b_kw in (
            (ckpt_with_models, {}),
            (
                ckpt_no_models,
                {"bundle": load_reference(ref_path, expected_feature_names=names)},
            ),
        ):
            tf_res = _new_tf()
            tf_res.set_state(pickle.loads(tf_state_path.read_bytes()))
            eng_res = ContextConditionedNSADEngine.load_checkpoint(
                ckpt_p,
                expected_feature_names=names,
                expected_supported_contexts=("ACTIVE", "IDLE"),
                **b_kw,
            )
            rc_tail = tf_res.process_chunk(
                raw[cut:][:, perm],
                feature_names=tuple(names[j] for j in perm),
                timestamps=ts[cut:],
                frame_ids=fids[cut:],
            )
            out_tail = eng_res.process_chunk(
                rc_tail.values[:, inv_perm],
                live_tags[cut:],
                frame_ids=rc_tail.frame_ids,
                timestamps=rc_tail.timestamps,
            )
            sum_res = eng_res.operational_summary()
            fl_res = eng_res.flush()
            _assert_exact_run_match(
                _merge_chunks([out_head, out_tail], eng_res.scorer_names),
                want_merged,
                got_flush=fl_res,
                want_flush=fl_full,
                got_summary=sum_res,
                want_summary=sum_full,
                float_atol=0.0,
            )


# ---------------------------------------------------------------------------
# 10. Single-frame `step_frame` vs multi-row `process_chunk` 0-ULP equivalence (V5.2.3)
# ---------------------------------------------------------------------------
def test_step_frame_and_process_chunk_bit_exact_equivalence(fitted_m2_fixture):
    """Under V5.2.3 canonical single-row evaluation, `step_frame` and multi-row `process_chunk` match at 0 ULP."""
    bundle, _, (X, tags, fids, ts) = fitted_m2_fixture

    X_m = X[:120].copy()
    tags_m = list(tags[:120])
    fids_m = fids[:120].copy()
    ts_m = ts[:120].copy()
    X_m[25, 0] = np.nan
    fids_m[40] = fids_m[39]
    ts_m[40] = ts_m[39]
    fids_m[55] = fids_m[54] - 3
    ts_m[55] = ts_m[54] - 30.0
    ts_m[85:] += 80.0

    e_step = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
    step_outs = [
        e_step.step_frame(X_m[i], tags_m[i], frame_id=int(fids_m[i]), timestamp=float(ts_m[i]))
        for i in range(len(X_m))
    ]
    sum_step = e_step.operational_summary()
    fl_step = e_step.flush()

    e_chunk = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
    chunk_outs = [
        e_chunk.process_chunk(
            X_m[i : i + 17],
            tags_m[i : i + 17],
            frame_ids=fids_m[i : i + 17],
            timestamps=ts_m[i : i + 17],
        )
        for i in range(0, len(X_m), 17)
    ]
    sum_chunk = e_chunk.operational_summary()
    fl_chunk = e_chunk.flush()

    assert sum_step["operational_status_counts"][OP_REJECTED_DUPLICATE] >= 1
    assert sum_step["operational_status_counts"][OP_REJECTED_OUT_OF_ORDER] >= 1
    # V5.2.3 canonical single-row arithmetic: 0-ULP (`float_atol=0.0`) bit-for-bit identity!
    _assert_exact_run_match(
        _merge_chunks(step_outs, e_step.scorer_names),
        _merge_chunks(chunk_outs, e_chunk.scorer_names),
        got_flush=fl_step,
        want_flush=fl_chunk,
        got_summary=sum_step,
        want_summary=sum_chunk,
        float_atol=0.0,
    )

    e_auto_step = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
    auto_s = [e_auto_step.step_frame(X[i], tags[i]) for i in range(30)]
    auto_s_sum = e_auto_step.operational_summary()
    auto_s_fl = e_auto_step.flush()

    e_auto_chunk = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
    auto_c = [e_auto_chunk.process_chunk(X[:30], tags[:30])]
    auto_c_sum = e_auto_chunk.operational_summary()
    auto_c_fl = e_auto_chunk.flush()
    _assert_exact_run_match(
        _merge_chunks(auto_s, e_auto_step.scorer_names),
        _merge_chunks(auto_c, e_auto_chunk.scorer_names),
        got_flush=auto_s_fl,
        want_flush=auto_c_fl,
        got_summary=auto_s_sum,
        want_summary=auto_c_sum,
        float_atol=0.0,
    )

    with pytest.raises(ValueError, match="single-frame vector"):
        e_auto_step.step_frame(X[:2], tags[0])


# ---------------------------------------------------------------------------
# 11. Mathematical non-regression against frozen V5.2.3 (`e00697c0`) across M2, M3, and |C|=1
# ---------------------------------------------------------------------------
V523_FROZEN_ORACLE_COMMIT = "e00697c0b26bf0e66d32d7fd9341b113a2f557b3"
V523_FROZEN_CONTEXT_ENGINE_DIGEST16 = "46049b6544f81b34"


@pytest.mark.parametrize(
    "arm_name,k_mode,single_ctx",
    [("M2", 1, False), ("M3", "auto", False), ("M2_single", 1, True)],
)
def test_mathematical_non_regression_against_v523_frozen_commit(
    arm_name: str, k_mode, single_ctx: bool
):
    import hashlib

    base_bytes = subprocess.run(
        ["git", "show", f"{V523_FROZEN_ORACLE_COMMIT}:context_conditioned_nsad/engine.py"],
        cwd=REPO_ROOT,
        capture_output=True,
        check=True,
    ).stdout
    assert (
        hashlib.sha256(base_bytes).hexdigest()[:16] == V523_FROZEN_CONTEXT_ENGINE_DIGEST16
    )
    base_code = base_bytes.decode("utf-8")

    with tempfile.TemporaryDirectory() as tmpdir:
        mod_path = pathlib.Path(tmpdir) / "_v523_frozen_context_engine.py"
        mod_path.write_text(base_code, encoding="utf-8")
        mod_name = "context_conditioned_nsad._v523_frozen_context_engine"
        spec = importlib.util.spec_from_file_location(mod_name, mod_path)
        assert spec is not None and spec.loader is not None
        base_mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = base_mod
        try:
            spec.loader.exec_module(base_mod)
        finally:
            sys.modules.pop(mod_name, None)

    X_ref, tags_ref, fnames = _make_phase2_dataset(seed=20261209, d=5)
    X_ev, tags_ev, fids_ev, ts_ev = _make_rich_eval_stream(seed=9090, d=5)
    if single_ctx:
        tags_ref = ["ALL"] * len(X_ref)
        tags_ev = ["ALL"] * len(X_ev)

    b_live = fit_context_conditioned_bundle(
        X_ref,
        tags_ref,
        arm_name=arm_name,
        K_per_context=k_mode,
        feature_names=fnames,
        min_context_ref_frames=160,
        random_state=0,
    )
    b_base = base_mod.fit_context_conditioned_bundle(
        X_ref,
        tags_ref,
        arm_name=arm_name,
        K_per_context=k_mode,
        feature_names=fnames,
        min_context_ref_frames=160,
        random_state=0,
    )

    e_live = ContextConditionedNSADEngine(b_live, expected_sampling_interval=10.0)
    e_base = base_mod.ContextConditionedNSADEngine(b_base, expected_sampling_interval=10.0)

    o_live = e_live.process_chunk(X_ev, tags_ev, frame_ids=fids_ev, timestamps=ts_ev)
    o_base = e_base.process_chunk(X_ev, tags_ev, frame_ids=fids_ev, timestamps=ts_ev)
    fl_live = e_live.flush()
    fl_base = e_base.flush()

    m_live = _merge_chunks([o_live], e_live.scorer_names)
    m_base = _merge_chunks([o_base], e_base.scorer_names)

    assert m_live["operational_status"] == m_base["operational_status"]
    assert m_live["comm_loss_events"] == m_base["comm_loss_events"]
    for fld in CHUNK_ARRAY_FIELDS:
        a = np.asarray(m_live[fld])
        b = np.asarray(m_base[fld])
        if np.issubdtype(b.dtype, np.floating):
            _assert_float_bits_equal(a, b, fld)
        else:
            np.testing.assert_array_equal(a, b)
    for sn in e_live.scorer_names:
        _assert_float_bits_equal(
            m_live["gate1_per_scorer"][sn],
            m_base["gate1_per_scorer"][sn],
            f"scorer:{sn}",
        )
    for key in (
        "diagnosed_episodes",
        "lifecycle_decisions",
        "emitted_notifications",
        "retrospective_updates",
        "retrospective_v51_episodes",
        "retrospective_v51_decisions",
    ):
        assert m_live[key] == m_base[key]
    assert _ep_tuples(fl_live["realtime_episodes"]) == _ep_tuples(fl_base["realtime_episodes"])
    assert _ep_tuples(fl_live["retrospective_v51_episodes"]) == _ep_tuples(
        fl_base["retrospective_v51_episodes"]
    )


# ---------------------------------------------------------------------------
# 12. Wheel-only isolated `venv` (`python -I`) separate-process restoration
# ---------------------------------------------------------------------------
def test_wheel_only_separate_process_context_engine_restore(tmp_path):
    """Build wheel, install into an isolated venv with zero repo PYTHONPATH, and verify cross-process restore."""
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    route = env.setdefault("NSAD_GATE1_PATH", "Standard")
    env.update(
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    dist = tmp_path / "dist"
    dist.mkdir()
    if importlib.util.find_spec("build") is not None:
        subprocess.run(
            [sys.executable, "-m", "build", "--wheel", "--outdir", str(dist)],
            cwd=REPO_ROOT,
            env=env,
            check=True,
        )
    else:
        import shutil

        had_build_dir = (REPO_ROOT / "build").exists()
        try:
            subprocess.run(
                [sys.executable, "-m", "pip", "wheel", ".", "--no-deps", "-w", str(dist)],
                cwd=REPO_ROOT,
                env=env,
                check=True,
            )
        finally:
            if not had_build_dir and (REPO_ROOT / "build").exists():
                shutil.rmtree(REPO_ROOT / "build", ignore_errors=True)
    wheel = next(dist.glob("*.whl"))

    isolated = tmp_path / "wheel_venv"
    venv.EnvBuilder(with_pip=True).create(isolated)
    vpy = isolated / "bin" / "python"
    constraints = (
        [
            "numpy==2.5.5",
            "scipy==1.18.1",
            "scikit-learn==1.9.1",
            "numba==0.68.1",
            "llvmlite==0.50.0",
        ]
        if route == "Optimized"
        else []
    )
    subprocess.run(
        [
            str(vpy),
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            str(wheel),
            *constraints,
        ],
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    worker = tmp_path / "wheel_phase2_worker.py"
    worker.write_text(
        """
import dataclasses
import importlib.abc
from pathlib import Path
import pickle
import sys
import numpy as np

def _is_qa(name: str) -> bool:
    return any(p in {"tests", "experiments", "independent_verification"} for p in name.split("."))

class NoQA(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if _is_qa(fullname):
            raise ImportError(f"Forbidden QA import: {fullname}")

class PublicOnly(pickle.Unpickler):
    def find_class(self, module, name):
        assert not _is_qa(module), f"Non-public class in pickle: {module}.{name}"
        return super().find_class(module, name)

sys.meta_path.insert(0, NoQA())

import context_conditioned_nsad
import lambda3_detector
from context_conditioned_nsad import (
    CONTEXT_CHECKPOINT_FORMAT_VERSION,
    CheckpointIdentityError,
    ContextConditionedNSADEngine,
)
from lambda3_detector.gate2 import NSADStreamingEngine
from lambda3_detector.model_builder import (
    ReferenceFitConfig,
    fit_context_reference,
    fit_frozen_reference,
    load_reference,
    save_reference,
)
from lambda3_detector.preprocessing import CausalRateTransformer

for mod in (lambda3_detector, context_conditioned_nsad):
    assert Path(mod.__file__).is_relative_to(Path(sys.prefix)), mod.__file__

NAMES = ("net_counter", "cpu_gauge", "mem_gauge")
SPLIT = 95

def enc(val):
    if isinstance(val, np.ndarray):
        if np.issubdtype(val.dtype, np.floating):
            return [val.dtype.str, list(val.shape), ["nan" if np.isnan(x) else float(x).hex() for x in val.ravel().tolist()]]
        return [val.dtype.str, list(val.shape), val.tobytes().hex()]
    if dataclasses.is_dataclass(val):
        return {f.name: enc(getattr(val, f.name)) for f in dataclasses.fields(val)}
    if isinstance(val, dict):
        return {str(k): enc(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [enc(v) for v in val]
    if isinstance(val, (float, np.floating)):
        return "nan" if np.isnan(val) else float(val).hex()
    if isinstance(val, np.generic):
        return val.item()
    return val

def clean_summary(s):
    return {k: v for k, v in s.items() if k not in {"model_footprint_bytes", "state_memory_bytes"}}

def make_data():
    rng = np.random.default_rng(4242)
    x_ref = rng.normal(size=(800, 3))
    x_ref[:, 0] = np.abs(x_ref[:, 0]) + 1.5
    x_ref[400:, 1:] += 4.5
    tags_ref = ["LOW"] * 400 + ["HIGH"] * 400

    n = 190
    fids = np.arange(n, dtype=np.int64)
    ts = np.arange(n, dtype=np.float64) * 1.0
    fids[SPLIT:] += 7
    ts[SPLIT:] += 12.0
    tags = ["LOW"] * 50 + ["HIGH"] * 60 + ["UNSEEN"] * 15 + ["LOW"] * 65
    raw = np.column_stack([
        np.cumsum(np.abs(rng.normal(2.0, 0.3, size=n))),
        rng.normal(0.0, 1.0, size=(n, 2)),
    ])
    raw[50:110, 1:] += 4.5
    raw[65:80, 1] += 4.0  # anomaly before split
    raw[SPLIT + 4 :, 0] -= raw[SPLIT + 4, 0]  # counter reset after split
    return x_ref, tags_ref, raw, tags, fids, ts

def make_tf():
    return CausalRateTransformer(
        feature_kinds={"net_counter": "counter", "cpu_gauge": "instantaneous", "mem_gauge": "instantaneous"},
        expected_sampling_interval=1.0,
    )

mode, root_str, route = sys.argv[1], sys.argv[2], sys.argv[3]
root = Path(root_str)
x_ref, tags_ref, raw, tags, fids, ts = make_data()

if mode == "save":
    ctx_bundle = fit_context_reference(
        x_ref, tags_ref, feature_names=NAMES, config=ReferenceFitConfig(K=1, random_state=0), min_context_ref_frames=200
    )
    core_bundle = fit_frozen_reference(x_ref, feature_names=NAMES, config=ReferenceFitConfig(K=1, random_state=0))
    save_reference(ctx_bundle, root / "ctx_ref.pkl")

    core_eng = core_bundle.create_engine()
    core_eng.save_checkpoint(root / "core_v3.ckpt")

    tf_full, tf_head = make_tf(), make_tf()
    eng_full = ContextConditionedNSADEngine(ctx_bundle, expected_sampling_interval=1.0)
    eng_head = ContextConditionedNSADEngine(ctx_bundle, expected_sampling_interval=1.0)
    assert eng_head.execution_info["path"] == route

    rc1_f = tf_full.process_chunk(raw[:SPLIT], feature_names=NAMES, timestamps=ts[:SPLIT], frame_ids=fids[:SPLIT])
    out1_f = eng_full.process_chunk(rc1_f.values, tags[:SPLIT], frame_ids=rc1_f.frame_ids, timestamps=rc1_f.timestamps)
    tf_full.notify_comm_loss(float(ts[SPLIT - 1] + 5.0))
    eng_full.notify_comm_loss(float(ts[SPLIT - 1] + 5.0))
    rc2_f = tf_full.process_chunk(raw[SPLIT:], feature_names=NAMES, timestamps=ts[SPLIT:], frame_ids=fids[SPLIT:])
    out2_f = eng_full.process_chunk(rc2_f.values, tags[SPLIT:], frame_ids=rc2_f.frame_ids, timestamps=rc2_f.timestamps)
    sum_f = clean_summary(eng_full.operational_summary())
    fl_f = eng_full.flush()

    rc1_h = tf_head.process_chunk(raw[:SPLIT], feature_names=NAMES, timestamps=ts[:SPLIT], frame_ids=fids[:SPLIT])
    out1_h = eng_head.process_chunk(rc1_h.values, tags[:SPLIT], frame_ids=rc1_h.frame_ids, timestamps=rc1_h.timestamps)
    assert enc(out1_h) == enc(out1_f)
    tf_head.notify_comm_loss(float(ts[SPLIT - 1] + 5.0))
    eng_head.notify_comm_loss(float(ts[SPLIT - 1] + 5.0))
    assert eng_head.get_state_dict()["format_version"] == CONTEXT_CHECKPOINT_FORMAT_VERSION == "nsad_phase2_context_streaming_v2"

    (root / "tf_state.pkl").write_bytes(pickle.dumps(tf_head.get_state(), protocol=pickle.HIGHEST_PROTOCOL))
    eng_head.save_checkpoint(root / "ctx_with_models.ckpt", include_fitted_models=True)
    eng_head.save_checkpoint(root / "ctx_no_models.ckpt", include_fitted_models=False)
    (root / "expected.pkl").write_bytes(pickle.dumps(enc([rc2_f, out2_f, sum_f, fl_f]), protocol=pickle.HIGHEST_PROTOCOL))
else:
    for fn in ("ctx_ref.pkl", "ctx_with_models.ckpt", "ctx_no_models.ckpt"):
        with (root / fn).open("rb") as fh:
            env_obj = PublicOnly(fh).load()
        if isinstance(env_obj, dict) and "payload_bytes" in env_obj:
            import io
            PublicOnly(io.BytesIO(env_obj["payload_bytes"])).load()

    with (root / "expected.pkl").open("rb") as fh:
        expected = PublicOnly(fh).load()
    tf_saved = pickle.loads((root / "tf_state.pkl").read_bytes())
    ctx_ref = load_reference(root / "ctx_ref.pkl", expected_feature_names=NAMES)

    # Bidirectional core <-> Phase 2 checkpoint rejection in wheel-only environment
    for bad_fn, loader in (
        ("core_v3.ckpt", ContextConditionedNSADEngine.load_checkpoint),
        ("ctx_with_models.ckpt", NSADStreamingEngine.load_checkpoint),
    ):
        try:
            loader(root / bad_fn)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{loader} accepted incompatible {bad_fn}")

    for ckpt_name, kw in (("ctx_with_models.ckpt", {}), ("ctx_no_models.ckpt", {"bundle": ctx_ref})):
        tf_r = make_tf()
        tf_r.set_state(tf_saved)
        eng_r = ContextConditionedNSADEngine.load_checkpoint(
            root / ckpt_name,
            expected_feature_names=NAMES,
            expected_supported_contexts=("HIGH", "LOW"),
            **kw,
        )
        assert eng_r.execution_info["path"] == route
        rc2 = tf_r.process_chunk(raw[SPLIT:], feature_names=NAMES, timestamps=ts[SPLIT:], frame_ids=fids[SPLIT:])
        out2 = eng_r.process_chunk(rc2.values, tags[SPLIT:], frame_ids=rc2.frame_ids, timestamps=rc2.timestamps)
        assert out2.hold_mask[110 - SPLIT : 125 - SPLIT].all()
        sum2 = clean_summary(eng_r.operational_summary())
        fl2 = eng_r.flush()
        assert enc([rc2, out2, sum2, fl2]) == expected
        try:
            ContextConditionedNSADEngine.load_checkpoint(root / ckpt_name, expected_feature_names=NAMES[::-1], **kw)
        except CheckpointIdentityError:
            pass
        else:
            raise AssertionError("Permuted feature order accepted in wheel restore")
""",
        encoding="utf-8",
    )

    for step in ("save", "restore"):
        child_env = dict(env, PYTHONHASHSEED=("101" if step == "save" else "999991"))
        subprocess.run(
            [str(vpy), "-I", str(worker), step, str(tmp_path), route],
            cwd=tmp_path,
            env=child_env,
            check=True,
        )
