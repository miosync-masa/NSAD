"""Section 5: compare the pre-patch and post-patch dumps, separating intended from
unintended differences.

Intended surface of the patch: `comm_loss_events`, `op_counts['COMM_LOSS_GAP']` and
`n_comm_loss_events`. Every other mathematical output is required to be bit-identical.
"""

from __future__ import annotations

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from independent_verification.comm_loss._common import compare_stream, first_diff  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
INTENDED = ("comm_loss_events",)
INTENDED_COUNTERS = ("n_comm_loss_events",)
CHECKS = []


def chk(section, name, ok, detail=""):
    CHECKS.append({"section": section, "check": name, "pass": bool(ok), "detail": str(detail)[:400]})
    return bool(ok)


def strip_intended(stream):
    return {k: v for k, v in stream.items() if k not in INTENDED}


def strip_counters(c):
    out = {k: v for k, v in c.items() if k not in INTENDED_COUNTERS}
    oc = dict(out.get("op_counts") or {})
    oc.pop("COMM_LOSS_GAP", None)
    out["op_counts"] = oc
    return out


def main() -> int:
    old = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
    new = json.loads(pathlib.Path(sys.argv[2]).read_text(encoding="utf-8"))
    report = {
        "governance_label": "independent audit observation; no product code, default, guard test or frozen tag modified",
        "pre_patch_tree": sys.argv[3],
        "post_patch_tree": sys.argv[4],
        "intended_difference_surface": {"stream_fields": list(INTENDED),
                                        "counters": list(INTENDED_COUNTERS) + ["op_counts.COMM_LOSS_GAP"]},
        "cases": {},
        "notify_comm_loss": {},
    }
    for case in sorted(set(old["cases"]) | set(new["cases"])):
        report["cases"][case] = {}
        for arm in sorted(set(old["cases"][case]) | set(new["cases"][case])):
            o, n = old["cases"][case][arm], new["cases"][case][arm]
            cmp = compare_stream(strip_intended(o["stream"]), strip_intended(n["stream"]))
            cdiff = first_diff(strip_counters(o["counters"]), strip_counters(n["counters"]))
            ev = first_diff(o["stream"].get("comm_loss_events"), n["stream"].get("comm_loss_events"))
            entry = {
                "unintended": {
                    "discrete_identical": cmp["discrete_identical"],
                    "discrete_first_diff": cmp["discrete_first_diff"],
                    "event_lists_identical": cmp["events_identical"],
                    "event_lists_first_diff": cmp["events_first_diff"],
                    "continuous_bit_exact_fraction": cmp["continuous_bit_exact_fraction"],
                    "continuous_worst": cmp["continuous_worst"],
                    "counters_identical_excluding_comm_loss": cdiff is None,
                    "counters_first_diff": cdiff,
                    "fully_bit_exact": cmp["fully_bit_exact"],
                },
                "intended": {
                    "comm_loss_events_identical": ev is None,
                    "comm_loss_events_first_diff": ev,
                    "n_events_pre": len(o["stream"].get("comm_loss_events") or []),
                    "n_events_post": len(n["stream"].get("comm_loss_events") or []),
                    "n_comm_loss_events_pre": o["counters"].get("n_comm_loss_events"),
                    "n_comm_loss_events_post": n["counters"].get("n_comm_loss_events"),
                    "op_counts_COMM_LOSS_GAP_pre": (o["counters"].get("op_counts") or {}).get("COMM_LOSS_GAP"),
                    "op_counts_COMM_LOSS_GAP_post": (n["counters"].get("op_counts") or {}).get("COMM_LOSS_GAP"),
                },
            }
            if "operational_summary" in o or "operational_summary" in n:
                sd = first_diff(o.get("operational_summary"), n.get("operational_summary"))
                entry["operational_summary_first_diff"] = sd
            if "n_context_switches" in o or "n_context_switches" in n:
                entry["n_context_switches"] = [o.get("n_context_switches"), n.get("n_context_switches")]
            report["cases"][case][arm] = entry

            tag = f"{case}/{arm}"
            chk("5", f"{tag}: discrete mathematical outputs bit-identical", cmp["discrete_identical"],
                cmp["discrete_first_diff"] or "identical")
            chk("5", f"{tag}: episode / notification / retrospective lists identical",
                cmp["events_identical"], cmp["events_first_diff"] or "identical")
            chk("5", f"{tag}: continuous mathematical outputs bit-identical",
                cmp["continuous_bit_exact_fraction"] == 1.0,
                f"worst={cmp['continuous_worst']}")
            chk("5", f"{tag}: operational counters identical apart from the comm-loss counters",
                cdiff is None, cdiff or "identical")
            if "operational_summary_first_diff" in entry:
                sd = entry["operational_summary_first_diff"]
                allowed = sd is None or "COMM_LOSS" in str(sd) or "comm_loss" in str(sd)
                chk("5", f"{tag}: operational_summary differs only in comm-loss fields", allowed, sd)
            if case == "finite_only":
                chk("5", f"{tag}: a stream with no outage and no NaN is completely unchanged",
                    ev is None and cmp["fully_bit_exact"] and cdiff is None,
                    f"events_diff={ev}")

    for label in sorted(set(old["notify_comm_loss"]) | set(new["notify_comm_loss"])):
        o, n = old["notify_comm_loss"][label], new["notify_comm_loss"][label]
        report["notify_comm_loss"][label] = {
            "n_comm_loss_events_total_pre": o["n_comm_loss_events_total"],
            "n_comm_loss_events_total_post": n["n_comm_loss_events_total"],
            "events_from_rows_pre": len(o["events_from_rows"]),
            "events_from_rows_post": len(n["events_from_rows"]),
            "operational_status_pre": o["operational_status"],
            "operational_status_post": n["operational_status"],
            "op_counts_pre": o["op_counts"], "op_counts_post": n["op_counts"],
            "statuses_identical": o["operational_status"] == n["operational_status"],
        }
        chk("5", f"notify_comm_loss/{label}: frame statuses unchanged by the patch",
            o["operational_status"] == n["operational_status"],
            f'{o["operational_status"]} -> {n["operational_status"]}')

    failed = [c for c in CHECKS if not c["pass"]]
    report.update({"checks_total": len(CHECKS), "checks_failed": len(failed),
                   "failed_checks": failed, "checks": CHECKS})
    out = ROOT / "results/independent_verification/comm_loss_nonregression.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"checks={len(CHECKS)} failed={len(failed)}")
    for c in failed:
        print("FAIL", c["check"], "|", c["detail"][:260])
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
