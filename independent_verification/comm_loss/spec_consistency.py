"""Section 7: check the six operational provisions of the product specification against
the implementation, and separate what the engine provides from what the integrator owes.
"""

from __future__ import annotations

import inspect
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from independent_verification.comm_loss._common import (  # noqa: E402
    build_cc, build_core, concat_jsonable, make_reference, run_cc, run_core,
)
from independent_verification.comm_loss.streams import build_mixed  # noqa: E402
from lambda3_detector.gate2.streaming_engine import NSADStreamingEngine  # noqa: E402
from context_conditioned_nsad.engine import (  # noqa: E402
    ContextConditionedFitBundle, ContextConditionedNSADEngine,
)

ROOT = pathlib.Path(__file__).resolve().parents[2]
SPEC = ROOT / "doc/technical/product_specification_ja.md"
CHECKS = []


def chk(name, ok, detail=""):
    CHECKS.append({"section": "7", "check": name, "pass": bool(ok), "detail": str(detail)[:400]})
    return bool(ok)


def main() -> int:
    spec = SPEC.read_text(encoding="utf-8")
    X_ref, tags_ref = make_reference()
    X, tags, fids, ts = build_mixed()

    core, _ = build_core(X_ref)
    cc, bundle = build_cc(X_ref, tags_ref)

    prov = {}

    # ---------------- S1 NaN conversion of the recovery row + external audit log
    core_run = run_core(build_core(X_ref)[0], X, fids, ts)
    cc_run = run_cc(build_cc(X_ref, tags_ref)[0], X, tags, fids, ts)
    n_core = len(concat_jsonable(core_run)["comm_loss_events"])
    n_cc = len(concat_jsonable(cc_run)["comm_loss_events"])
    prov["S1_nan_recovery_row_and_external_audit_log"] = {
        "specification_text_present": "復帰行を `NaN` に変換して `process_chunk` へ渡す前に" in spec,
        "specification_anticipates_this_patch":
            "運用イベント順序の修正パッチ適用環境では同一行で `COMM_LOSS_GAP` と "
            "`UNOBSERVABLE_MISSING_VALUE` の双方が記録されうる" in spec,
        "engine_now_records_the_event_on_the_nan_recovery_row": n_core == 4 and n_cc == 4,
        "events_core": n_core, "events_phase2": n_cc,
        "adapter_side_persistence_still_required": True,
        "responsibility": "engine records the event; persisting it to an external audit log "
                          "and the adapter-side pre-detection remain the integrator's",
    }
    chk("S1: the specification's own text already covers the patched ordering",
        prov["S1_nan_recovery_row_and_external_audit_log"]["specification_anticipates_this_patch"])
    chk("S1: the engine records a COMM_LOSS_GAP on a non-finite recovery row in both engines",
        n_core == 4 and n_cc == 4, f"core={n_core} phase2={n_cc}")

    # ---------------- S2 duplicate-count prevention after the patch
    e, _ = build_core(X_ref)
    e.process_chunk(np.array([[10.0, 20.0, 5.0, 1.0]]), frame_ids=[0], timestamps=[0.0])
    e.notify_comm_loss(100.0)
    after_notify = int(e.n_comm_loss_events)
    row = np.array([[10.0, np.nan, 5.0, 1.0], [10.0, 20.0, 5.0, 1.0]])
    e.process_chunk(row, frame_ids=[1, 2], timestamps=[100.0, 110.0])
    total = int(e.n_comm_loss_events)
    prov["S2_duplicate_event_counting"] = {
        "specification_rule_present": "イベント数をそのまま事故件数としない" in spec,
        "one_physical_outage_counted_as": total,
        "from_notify_comm_loss": after_notify,
        "from_the_recovery_row": total - after_notify,
        "engine_provides_deduplication": False,
        "notify_comm_loss_advances_the_watermark": False,
        "responsibility": "integrator: the engine deliberately counts both and the "
                          "specification forbids reading the count as an incident count",
    }
    chk("S2: the specification forbids equating the event count with an incident count",
        prov["S2_duplicate_event_counting"]["specification_rule_present"])
    chk("S2: one physical outage with an explicit notification is counted twice, so "
        "de-duplication is unavoidably the integrator's", total == 2, f"total={total}")

    # ---------------- S3 full replay restores the same epoch
    a = concat_jsonable(run_cc(build_cc(X_ref, tags_ref)[0], X, tags, fids, ts))
    b = concat_jsonable(run_cc(build_cc(X_ref, tags_ref)[0], X, tags, fids, ts, chunks=[97] * 13))
    same = a == b
    prov["S3_full_replay_same_epoch"] = {
        "specification_method_A_present": "方式A：完全リプレイによる状態復元（同一エポック継続）" in spec,
        "full_replay_reproduces_everything_including_the_ledger": same,
        "ledger_final_value": a["frozen_cumulative_ledger"][-1],
        "responsibility": "engine: verified reproducible; retaining the input log is the integrator's",
    }
    chk("S3: full replay reproduces the whole stream, the cumulative ledger included", same)

    # ---------------- S4 partial replay starts a new epoch
    cut = 600
    part = concat_jsonable(run_cc(build_cc(X_ref, tags_ref)[0], X[cut:], tags[cut:],
                                  fids[cut:], ts[cut:]))
    fresh_cc, _ = build_cc(X_ref, tags_ref)
    fresh_core, _ = build_core(X_ref)
    led0 = float(fresh_core.cusum._frozen_cum_ledger) if hasattr(fresh_core.cusum, "_frozen_cum_ledger") else None
    nvt0 = int(fresh_core.cusum._next_valid_t) if hasattr(fresh_core.cusum, "_next_valid_t") else None
    prov["S4_partial_replay_new_epoch"] = {
        "specification_method_B_present": "方式B：部分リプレイによる新規エポック開始（明示的リセット境界）" in spec,
        "fresh_instance_ledger_starts_at_zero": led0 == 0.0,
        "fresh_instance_internal_valid_index_starts_at_zero": nvt0 == 0,
        "partial_replay_ledger_differs_from_full_run":
            part["frozen_cumulative_ledger"] != a["frozen_cumulative_ledger"][cut:],
        "partial_first_episode_start_frame":
            (part["diagnosed_episodes"][0]["start_frame"] if part["diagnosed_episodes"] else None),
        "responsibility": "integrator: epoch_id management and key separation are outside the engine",
    }
    chk("S4: a fresh engine starts the ledger and the internal valid index at zero",
        led0 == 0.0 and nvt0 == 0, f"ledger={led0} next_valid_t={nvt0}")
    chk("S4: partial replay does not continue the previous epoch's ledger",
        prov["S4_partial_replay_new_epoch"]["partial_replay_ledger_differs_from_full_run"])

    # ---------------- S5 external preservation of the previous ledger value
    setters = [n for n in dir(core.cusum) if n.lower().startswith("set_")
               and "ledger" in n.lower()]
    writable = [n for n in ("load_state_dict",) if hasattr(core, n)]
    prov["S5_previous_ledger_external_preservation"] = {
        "specification_rule_present": "旧エポック終了時点の最終台帳値は外部監査記録として確定・保全" in spec,
        "engine_exposes_no_ledger_setter": setters == [],
        "ledger_is_only_restorable_through": writable,
        "phase2_has_no_state_restore_api": not any(
            hasattr(cc, n) for n in ("load_state_dict", "load_checkpoint", "get_state_dict")),
        "responsibility": "integrator: the engine provides no ledger write-back, so the old "
                          "value must be preserved outside it, exactly as specified",
    }
    chk("S5: the engine exposes no ledger setter, so a write-back is impossible by design",
        setters == [], f"setters={setters}")
    chk("S5: Phase 2 exposes no state-restore API at all",
        prov["S5_previous_ledger_external_preservation"]["phase2_has_no_state_restore_api"])

    # ---------------- S6 notification suppression during warm-up replay
    warm = concat_jsonable(run_cc(build_cc(X_ref, tags_ref)[0], X[:cut], tags[:cut],
                                  fids[:cut], ts[:cut]))
    emitted_during_warmup = len(warm["emitted_notifications"])
    prov["S6_warmup_notification_suppression"] = {
        "specification_rule_present": "ウォームアップ再生中の通知配送・重複記録の抑止" in spec,
        "engine_emits_notifications_during_replay": emitted_during_warmup,
        "engine_has_no_suppression_or_delivery_control": not any(
            "suppress" in n.lower() or "deliver" in n.lower()
            for n in dir(cc) + dir(core)),
        "responsibility": "integrator: the engine emits notifications for replayed frames too, "
                          "so delivery suppression must sit outside it",
    }
    chk("S6: the engine emits notifications for replayed frames, so suppression is external",
        emitted_during_warmup > 0
        and prov["S6_warmup_notification_suppression"]["engine_has_no_suppression_or_delivery_control"],
        f"emitted_during_warmup={emitted_during_warmup}")

    # ---------------- API surface split, for the report's responsibility table
    api = {
        "core": sorted(n for n, _ in inspect.getmembers(NSADStreamingEngine)
                       if not n.startswith("_")),
        "phase2_engine": sorted(n for n, _ in inspect.getmembers(ContextConditionedNSADEngine)
                                if not n.startswith("_")),
        "phase2_bundle": sorted(n for n, _ in inspect.getmembers(ContextConditionedFitBundle)
                                if not n.startswith("_")),
    }
    prov["api_surface"] = api
    prov["specification_describes_phase2_persistence_as_unimplemented"] = (
        "現時点の `ContextConditionedNSADEngine` および `ContextConditionedFitBundle` には未実装" in spec)
    chk("7: the specification itself states Phase 2 persistence is unimplemented",
        prov["specification_describes_phase2_persistence_as_unimplemented"])

    failed = [c for c in CHECKS if not c["pass"]]
    payload = {
        "governance_label": "independent audit observation; no product code, default, guard test or frozen tag modified",
        "specification": str(SPEC.relative_to(ROOT)),
        "provisions": prov,
        "checks_total": len(CHECKS), "checks_failed": len(failed),
        "failed_checks": failed, "checks": CHECKS,
    }
    out = ROOT / "results/independent_verification/comm_loss_spec_consistency.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"checks={len(CHECKS)} failed={len(failed)}")
    for c in failed:
        print("FAIL", c["check"], "|", c["detail"][:250])
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
