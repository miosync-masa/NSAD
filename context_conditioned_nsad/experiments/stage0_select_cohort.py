"""Stage 0 — Pre-registered, deterministic stratified machine cohort selection for Alibaba v2018.

Governance Rules:
  1. Uses ONLY Stage-0 table metadata (`meta_tables_audit.json` and `machine_usage_audit.json`):
     - `machine_meta.status == 'USING'` throughout the 8-day trace
     - `machine_usage` coverage spanning Day 1 through Day 8 (`min_ts <= 7200`, `max_ts >= 684000`)
       with sufficient observation density (`rows >= median_rows * 0.85`)
     - Stratified across 4 operational cells (`2 x 2`):
         * Container CPU commitment tier (`low_or_mid <= median` vs `high_overcommit > median`)
         * Dynamic container placement change (`static == 0` vs `dynamic > 0` post-t0 changes)
  2. Within each stratum, machines are ordered purely by deterministic cryptographic digest
     `SHA256("NSAD-V5.2.1-Stage0-Cohort:" + machine_id)`:
     - First `3` machines per stratum -> **Exploratory Cohort** (`12` machines total)
     - Next `9` machines per stratum  -> **Held-Out Independent Confirmation Cohort** (`36` machines total)
  3. ZERO anomaly scores, ZERO NSAD model fits, and ZERO evaluation telemetry statistics are
     inspected during cohort selection. The cohort manifest is written and SHA256-locked before
     any Stage-1/2/3 experiment begins.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import statistics


def _det_rank_key(mid: str) -> str:
    return hashlib.sha256(f"NSAD-V5.2.1-Stage0-Cohort:{mid}".encode("utf-8")).hexdigest()


def main() -> None:
    base = pathlib.Path("/home/antigravity/miosync-masa/NSAD/ALIBABA/v2018")
    with (base / "meta_tables_audit.json").open("r", encoding="utf-8") as f:
        meta_audit = json.load(f)
    with (base / "machine_usage_audit.json").open("r", encoding="utf-8") as f:
        mu_audit = json.load(f)

    non_using = {
        x["machine_id"] for x in meta_audit["machine_meta_summary"]["non_using_machines"]
    }
    cm_prof = meta_audit["per_machine_container_profile"]
    mu_per_m = mu_audit["per_machine"]

    all_rows = [v["rows"] for v in mu_per_m.values()]
    med_rows = statistics.median(all_rows)
    min_required_rows = int(0.85 * med_rows)

    eligible = []
    excluded_reasons = {
        "non_using_status": 0,
        "absent_from_machine_usage": 0,
        "incomplete_time_span": 0,
        "low_row_density": 0,
    }

    for i in range(1, 4035):
        mid = f"m_{i}"
        if mid in non_using:
            excluded_reasons["non_using_status"] += 1
            continue
        if mid not in mu_per_m:
            excluded_reasons["absent_from_machine_usage"] += 1
            continue
        info = mu_per_m[mid]
        if info["min_ts"] > 7200 or info["max_ts"] < 684000:
            excluded_reasons["incomplete_time_span"] += 1
            continue
        if info["rows"] < min_required_rows:
            excluded_reasons["low_row_density"] += 1
            continue
        eligible.append(mid)

    med_creq = statistics.median(
        [cm_prof[mid]["peak_cpu_request"] for mid in eligible]
    )

    strata: dict[str, list[str]] = {
        "S1_std_commit_static_containers": [],
        "S2_std_commit_dynamic_containers": [],
        "S3_overcommit_static_containers": [],
        "S4_overcommit_dynamic_containers": [],
    }
    for mid in eligible:
        cp = cm_prof[mid]
        over = cp["peak_cpu_request"] > med_creq
        dyn = cp["post_t0_placement_changes"] > 0
        if not over and not dyn:
            strata["S1_std_commit_static_containers"].append(mid)
        elif not over and dyn:
            strata["S2_std_commit_dynamic_containers"].append(mid)
        elif over and not dyn:
            strata["S3_overcommit_static_containers"].append(mid)
        else:
            strata["S4_overcommit_dynamic_containers"].append(mid)

    exploratory = []
    confirmation = []
    strata_breakdown = {}
    for sname, mids in strata.items():
        ranked = sorted(mids, key=_det_rank_key)
        exp_m = ranked[:3]
        conf_m = ranked[3:12]
        exploratory.extend(exp_m)
        confirmation.extend(conf_m)
        strata_breakdown[sname] = {
            "eligible_in_stratum": len(ranked),
            "exploratory_3": exp_m,
            "confirmation_9": conf_m,
        }

    manifest = {
        "selection_rule_seed": "NSAD-V5.2.1-Stage0-Cohort:<machine_id>",
        "total_cluster_machines": 4034,
        "eligible_machines": len(eligible),
        "excluded_reasons": excluded_reasons,
        "median_rows_threshold_85pct": min_required_rows,
        "median_peak_cpu_request_split": med_creq,
        "exploratory_count": len(exploratory),
        "confirmation_count": len(confirmation),
        "exploratory_machines": exploratory,
        "confirmation_machines": confirmation,
        "strata_breakdown": strata_breakdown,
    }

    out_json = base / "stage0_cohort_manifest.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    all_selected = exploratory + confirmation
    with (base / "stage0_cohort_ids.txt").open("w", encoding="utf-8") as f:
        for mid in all_selected:
            f.write(mid + "\n")

    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
