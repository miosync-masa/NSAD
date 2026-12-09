"""G01-G12 independent counterexample tests for the COMM_LOSS_GAP ordering patch.

Expectations are derived from the engines' own documented operational contract
(`NSADStreamingEngine` class docstring: non-finite/dim-mismatch -> UNOBSERVABLE,
dt or frame-id gap -> COMM_LOSS_GAP, duplicate -> REJECTED_DUPLICATE_INPUT,
out-of-order -> REJECTED_OUT_OF_ORDER, thin reference -> REFERENCE_INSUFFICIENT_HOLD,
"never converts any unobservable or held state into a normal judgment"), not from
any committed test. Nothing here modifies product code.
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from independent_verification.comm_loss._common import (  # noqa: E402
    COMM_THRESHOLD, EXPECTED_DT, FEATURES, ID_GAP_THRESHOLD, TAG_A, TAG_B,
    build_cc, build_core, engine_counters, make_reference, result_to_jsonable,
)

OBS = ("OBSERVED_NORMAL", "OBSERVED_ALARM", "OBSERVED_UNKNOWN_REGIME")
MISSING = "UNOBSERVABLE_MISSING_VALUE"
DUP = "REJECTED_DUPLICATE_INPUT"
OOO = "REJECTED_OUT_OF_ORDER"
THIN = "REFERENCE_INSUFFICIENT_HOLD"

X_REF, TAGS_REF = make_reference()
NOMINAL = np.array([10.0, 20.0, 5.0, 1.0])


def _rows(spec):
    """spec: list of (fid, ts, kind). kind: 'ok' | 'nan' | 'inf' | 'nan_ts' | 'inf_ts'."""
    X, fids, ts = [], [], []
    for fid, t, kind in spec:
        row = NOMINAL.copy()
        tv = float(t)
        if kind == "nan":
            row[1] = np.nan
        elif kind == "inf":
            row[2] = np.inf
        elif kind == "nan_ts":
            tv = float("nan")
        elif kind == "inf_ts":
            tv = float("inf")
        X.append(row)
        fids.append(int(fid))
        ts.append(tv)
    return np.array(X, dtype=np.float64), fids, ts


def _exec(spec, *, tags=None, thin=False, K=1):
    """Run one spec through the core engine and the Phase 2 engine; return both records."""
    X, fids, ts = _rows(spec)
    rec = {}
    for name in ("core", "phase2"):
        if name == "core":
            eng, _ = build_core(X_REF if not thin else _thin_ref(), K=K)
        else:
            if thin:
                rec[name] = {"skipped": "Phase 2 thin-reference engine is built separately"}
                continue
            eng, _ = build_cc(X_REF, TAGS_REF, K=K)
        tg = tags or [TAG_A] * len(spec)
        if name == "core":
            r = eng.process_chunk(X, frame_ids=fids, timestamps=ts)
        else:
            r = eng.process_chunk(X, tg, frame_ids=fids, timestamps=ts)
        j = result_to_jsonable(r)
        rec[name] = {
            "operational_status": j["operational_status"],
            "observable_mask": j["observable_mask"],
            "normal_confirmed_mask": j["normal_confirmed_mask"],
            "hold_mask": j["hold_mask"],
            "comm_loss_events": j["comm_loss_events"],
            "n_comm_loss_events": int(eng.n_comm_loss_events),
            "op_counts": dict(eng.op_counts),
            "counters": engine_counters(eng),
        }
    return rec


def _thin_ref():
    """A reference whose channels are (near-)degenerate, driving reference_sufficient False."""
    n = 400
    X = np.zeros((n, len(FEATURES)), dtype=np.float64)
    X[:, 0] = 0.001
    X[:, 1] = 3.0
    X[:, 2] = 0.0
    X[:, 3] = 0.008
    return X


CHECKS = []


def chk(case, name, ok, detail=""):
    CHECKS.append({"case": case, "check": name, "pass": bool(ok), "detail": detail})
    return bool(ok)


def g01():
    """0s -> 100s (NaN) -> 110s (finite): the outage must be recorded, once."""
    spec = [(0, 0.0, "ok"), (1, 100.0, "nan"), (2, 110.0, "ok")]
    rec = _exec(spec)
    for eng, r in rec.items():
        ev = r["comm_loss_events"]
        chk("G01", f"{eng}: exactly one COMM_LOSS_GAP event", len(ev) == 1, json.dumps(ev))
        if ev:
            chk("G01", f"{eng}: gap_duration == 100.0", ev[0]["gap_duration"] == float(100.0).hex(),
                str(ev[0]["gap_duration"]))
            chk("G01", f"{eng}: event attributed to the NaN recovery row (before_frame_id == 1)",
                ev[0]["before_frame_id"] == 1, str(ev[0]["before_frame_id"]))
        chk("G01", f"{eng}: NaN row status is UNOBSERVABLE", r["operational_status"][1] == MISSING,
            r["operational_status"][1])
        chk("G01", f"{eng}: NaN row not observable and not normal-confirmed",
            r["observable_mask"][1] is False and r["normal_confirmed_mask"][1] is False)
        chk("G01", f"{eng}: post-recovery finite row is observable",
            r["observable_mask"][2] is True, r["operational_status"][2])
        chk("G01", f"{eng}: n_comm_loss_events == 1", r["n_comm_loss_events"] == 1,
            str(r["n_comm_loss_events"]))
    return rec


def g02():
    """Several consecutive NaN rows after the outage: one event, not one per NaN row."""
    spec = [(0, 0.0, "ok"), (1, 100.0, "nan"), (2, 110.0, "nan"), (3, 120.0, "inf"), (4, 130.0, "ok")]
    rec = _exec(spec)
    for eng, r in rec.items():
        ev = r["comm_loss_events"]
        chk("G02", f"{eng}: exactly one event for one outage", len(ev) == 1, json.dumps(ev))
        chk("G02", f"{eng}: all three non-finite rows are UNOBSERVABLE",
            r["operational_status"][1:4] == [MISSING] * 3, str(r["operational_status"]))
        chk("G02", f"{eng}: no non-finite row is normal-confirmed",
            not any(r["normal_confirmed_mask"][1:4]))
        chk("G02", f"{eng}: watermark advanced to the last accepted row (130.0)",
            r["counters"]["last_timestamp"] == float(130.0).hex(),
            str(r["counters"]["last_timestamp"]))
    return rec


def g03():
    """Time-difference alone crosses the threshold (frame ids contiguous)."""
    spec = [(0, 0.0, "ok"), (1, 100.0, "ok")]
    rec = _exec(spec)
    for eng, r in rec.items():
        chk("G03", f"{eng}: one event from dt alone", len(r["comm_loss_events"]) == 1,
            json.dumps(r["comm_loss_events"]))
        if r["comm_loss_events"]:
            chk("G03", f"{eng}: dropped_frames_estimate >= 1",
                r["comm_loss_events"][0]["dropped_frames_estimate"] >= 1)
    return rec


def g04():
    """Frame-id gap alone crosses the threshold (dt below it)."""
    spec = [(0, 0.0, "ok"), (ID_GAP_THRESHOLD + 1, EXPECTED_DT, "ok")]
    rec = _exec(spec)
    for eng, r in rec.items():
        ev = r["comm_loss_events"]
        chk("G04", f"{eng}: one event from the id gap alone (dt={EXPECTED_DT} <= {COMM_THRESHOLD})",
            len(ev) == 1, json.dumps(ev))
        if ev:
            chk("G04", f"{eng}: dropped_frames_estimate == id_gap-1 == {ID_GAP_THRESHOLD}",
                ev[0]["dropped_frames_estimate"] == ID_GAP_THRESHOLD,
                str(ev[0]["dropped_frames_estimate"]))
    return rec


def g05():
    """Both conditions true at once must still produce a single event."""
    spec = [(0, 0.0, "ok"), (50, 500.0, "nan"), (51, 510.0, "ok")]
    rec = _exec(spec)
    for eng, r in rec.items():
        chk("G05", f"{eng}: one event when dt and id gap both fire", len(r["comm_loss_events"]) == 1,
            json.dumps(r["comm_loss_events"]))
    return rec


def g06():
    """Non-finite timestamps: UNOBSERVABLE, no event, and no watermark advance."""
    spec = [(0, 0.0, "ok"), (1, 0.0, "nan_ts"), (2, 0.0, "inf_ts"), (3, 20.0, "ok")]
    rec = _exec(spec)
    for eng, r in rec.items():
        chk("G06", f"{eng}: both non-finite-timestamp rows are UNOBSERVABLE",
            r["operational_status"][1:3] == [MISSING, MISSING], str(r["operational_status"]))
        chk("G06", f"{eng}: a non-finite timestamp raises no COMM_LOSS_GAP",
            len(r["comm_loss_events"]) == 0, json.dumps(r["comm_loss_events"]))
        chk("G06", f"{eng}: watermark is 20.0, i.e. the NaN/Inf timestamps did not advance it",
            r["counters"]["last_timestamp"] == float(20.0).hex(),
            str(r["counters"]["last_timestamp"]))
        chk("G06", f"{eng}: last accepted frame id is 3", r["counters"]["last_frame_id"] == 3,
            str(r["counters"]["last_frame_id"]))
    return rec


def g07():
    """Duplicate id, duplicate timestamp and reversed input must not advance the watermark."""
    spec = [(0, 0.0, "ok"), (1, 10.0, "ok"), (1, 20.0, "ok"), (2, 10.0, "ok"),
            (0, 5.0, "ok"), (2, 20.0, "ok")]
    rec = _exec(spec)
    for eng, r in rec.items():
        st = r["operational_status"]
        chk("G07", f"{eng}: duplicate frame id rejected", st[2] == DUP, st[2])
        chk("G07", f"{eng}: duplicate timestamp rejected", st[3] == DUP, st[3])
        chk("G07", f"{eng}: reversed row rejected", st[4] == OOO, st[4])
        chk("G07", f"{eng}: rejected rows are neither observable nor normal-confirmed",
            not any(r["observable_mask"][2:5]) and not any(r["normal_confirmed_mask"][2:5]))
        chk("G07", f"{eng}: watermark after rejections is (id 2, ts 20.0)",
            r["counters"]["last_frame_id"] == 2
            and r["counters"]["last_timestamp"] == float(20.0).hex(),
            f'{r["counters"]["last_frame_id"]}, {r["counters"]["last_timestamp"]}')
        chk("G07", f"{eng}: no COMM_LOSS_GAP from rejected rows",
            len(r["comm_loss_events"]) == 0, json.dumps(r["comm_loss_events"]))
    return rec


def g08():
    """Threshold boundary: dt strictly greater than the threshold fires, equal does not."""
    out = {}
    for label, dt, expect in (("below", COMM_THRESHOLD - 0.1, 0),
                              ("equal", COMM_THRESHOLD, 0),
                              ("above", COMM_THRESHOLD + 0.1, 1)):
        spec = [(0, 0.0, "ok"), (1, dt, "nan"), (2, dt + EXPECTED_DT, "ok")]
        rec = _exec(spec)
        out[label] = rec
        for eng, r in rec.items():
            chk("G08", f"{eng}: dt={dt} ({label} threshold {COMM_THRESHOLD}) -> {expect} event(s)",
                len(r["comm_loss_events"]) == expect, json.dumps(r["comm_loss_events"]))
    return out


def g09():
    """Thin reference HOLD mixed with an outage (core engine; Phase 2 built separately)."""
    spec = [(0, 0.0, "ok"), (1, 100.0, "nan"), (2, 110.0, "ok"), (3, 120.0, "ok")]
    X, fids, ts = _rows(spec)
    eng, _ = build_core(_thin_ref(), K=1)
    r = eng.process_chunk(X, frame_ids=fids, timestamps=ts)
    j = result_to_jsonable(r)
    chk("G09", "core: reference_sufficient is False for the degenerate reference",
        eng.reference_sufficient is False, str(eng.reference_sufficient))
    chk("G09", "core: the outage is still recorded while the reference is thin",
        len(j["comm_loss_events"]) == 1, json.dumps(j["comm_loss_events"]))
    chk("G09", "core: finite rows under a thin reference are HELD, not normal",
        j["operational_status"][2] == THIN and j["operational_status"][3] == THIN,
        str(j["operational_status"]))
    chk("G09", "core: no row is normal-confirmed under a thin reference",
        not any(j["normal_confirmed_mask"]), str(j["normal_confirmed_mask"]))
    chk("G09", "core: HELD rows are not observable", not any(j["observable_mask"]))
    chk("G09", "core: the NaN row stays UNOBSERVABLE, not HELD",
        j["operational_status"][1] == MISSING, j["operational_status"][1])
    rec = {"core_thin": {"operational_status": j["operational_status"],
                         "comm_loss_events": j["comm_loss_events"],
                         "op_counts": dict(eng.op_counts),
                         "counters": engine_counters(eng)}}
    # Phase 2 under a thin reference: the bundle fit itself refuses a degenerate reference.
    try:
        build_cc(_thin_ref(), [TAG_A] * 400, K=1)
        rec["phase2_thin"] = {"bundle_fit": "accepted"}
    except Exception as exc:  # noqa: BLE001 - recording the refusal is the observation
        rec["phase2_thin"] = {"bundle_fit": f"{type(exc).__name__}: {exc}"}
    return rec


def g10():
    """A context-tag switch and an outage on the same row (Phase 2 only)."""
    spec = [(0, 0.0, "ok"), (1, 100.0, "nan"), (2, 110.0, "ok")]
    X, fids, ts = _rows(spec)
    eng, _ = build_cc(X_REF, TAGS_REF, K=1)
    r = eng.process_chunk(X, [TAG_A, TAG_B, TAG_B], frame_ids=fids, timestamps=ts)
    j = result_to_jsonable(r)
    chk("G10", "phase2: one event when the tag switches on the outage row",
        len(j["comm_loss_events"]) == 1, json.dumps(j["comm_loss_events"]))
    chk("G10", "phase2: the switching NaN row is UNOBSERVABLE",
        j["operational_status"][1] == MISSING, j["operational_status"][1])
    chk("G10", "phase2: no switch row is normal-confirmed while non-finite",
        j["normal_confirmed_mask"][1] is False)
    sw = int(eng.n_context_switches)
    chk("G10", "phase2: the switch is counted exactly once", sw == 1, str(sw))
    return {"phase2_switch": {"operational_status": j["operational_status"],
                              "comm_loss_events": j["comm_loss_events"],
                              "n_context_switches": sw,
                              "op_counts": dict(eng.op_counts),
                              "counters": engine_counters(eng)}}


def g11():
    """Three independent outages in one stream: three events, in order."""
    spec = [(0, 0.0, "ok"), (1, 100.0, "nan"), (2, 110.0, "ok"),
            (3, 400.0, "nan"), (4, 410.0, "ok"),
            (5, 900.0, "ok"), (6, 910.0, "ok")]
    rec = _exec(spec)
    for eng, r in rec.items():
        ev = r["comm_loss_events"]
        chk("G11", f"{eng}: three events for three outages", len(ev) == 3, json.dumps(ev))
        if len(ev) == 3:
            got = [e["before_frame_id"] for e in ev]
            chk("G11", f"{eng}: events attributed to rows 1, 3, 5 in order", got == [1, 3, 5], str(got))
            durs = [e["gap_duration"] for e in ev]
            chk("G11", f"{eng}: gap durations 100 / 290 / 490",
                durs == [float(100.0).hex(), float(290.0).hex(), float(490.0).hex()], str(durs))
        chk("G11", f"{eng}: n_comm_loss_events == 3", r["n_comm_loss_events"] == 3,
            str(r["n_comm_loss_events"]))
    return rec


def g12():
    """Explicit outage notification followed by recovery (core engine only: Phase 2 has no such API)."""
    out = {}
    for label, kind in (("finite_recovery", "ok"), ("nan_recovery", "nan")):
        eng, _ = build_core(X_REF, K=1)
        X0, f0, t0 = _rows([(0, 0.0, "ok")])
        eng.process_chunk(X0, frame_ids=f0, timestamps=t0)
        note = eng.notify_comm_loss(100.0, reason="heartbeat_timeout")
        after_note = int(eng.n_comm_loss_events)
        X1, f1, t1 = _rows([(1, 100.0, kind), (2, 110.0, "ok")])
        r = eng.process_chunk(X1, frame_ids=f1, timestamps=t1)
        j = result_to_jsonable(r)
        total = int(eng.n_comm_loss_events)
        out[label] = {
            "notify_comm_loss_return": {k: (v if not isinstance(v, float) else float(v))
                                        for k, v in note.items()},
            "n_comm_loss_events_after_notify": after_note,
            "n_comm_loss_events_total": total,
            "events_from_rows": j["comm_loss_events"],
            "operational_status": j["operational_status"],
            "op_counts": dict(eng.op_counts),
            "counters": engine_counters(eng),
        }
        chk("G12", f"core/{label}: notify_comm_loss records one event", after_note == 1, str(after_note))
        chk("G12", f"core/{label}: notify_comm_loss reports is_observable False and normal_confirmed False",
            note["is_observable"] is False and note["normal_confirmed"] is False)
        chk("G12", f"core/{label}: the same outage is counted {total} time(s) in total",
            True, f"notify + rows = {total}")
    chk("G12", "phase2: no explicit outage-notification API exists",
        not hasattr(build_cc(X_REF, TAGS_REF, K=1)[0], "notify_comm_loss"))
    return out


def main() -> int:
    results = {}
    for fn in (g01, g02, g03, g04, g05, g06, g07, g08, g09, g10, g11, g12):
        results[fn.__name__.upper()] = fn()
    failed = [c for c in CHECKS if not c["pass"]]
    payload = {
        "governance_label": "independent audit observation; no product code, default, guard test or frozen tag modified",
        "settings": {"expected_sampling_interval": EXPECTED_DT,
                     "comm_loss_gap_multiplier": 3.5,
                     "comm_loss_dt_threshold": COMM_THRESHOLD,
                     "id_gap_fires_above": ID_GAP_THRESHOLD,
                     "features": list(FEATURES)},
        "checks_total": len(CHECKS),
        "checks_failed": len(failed),
        "failed_checks": failed,
        "checks": CHECKS,
        "raw": results,
    }
    out = pathlib.Path(__file__).resolve().parents[2] / "results/independent_verification/comm_loss_g_tests.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"checks={len(CHECKS)} failed={len(failed)}")
    for c in failed:
        print("FAIL", c["case"], c["check"], "|", c["detail"][:200])
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
