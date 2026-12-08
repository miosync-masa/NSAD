"""Stage 1 Exploratory Pilot — Causal Tag Schema Selection on the 12 Exploratory Machines ONLY.

Compares candidate strictly-causal command tag schemas on the 12 exploratory machines
(`stage0_cohort_manifest.json['exploratory_machines']`) WITHOUT touching any of the 36
held-out independent confirmation machines:
  - `C1_batch_presence`         : idle vs active batch
  - `C2_batch_plan_tier`        : 3-tier causal planned batch CPU (`tier0_idle`, `tier1_std`, `tier2_high`)
  - `C3_dag_stage_family`       : idle vs Map (`M*`) vs Reduce/Join (`R*/J*`) vs Independent (`task_*`)
  - `C4_container_x_batch_tier` : online container commitment band x 3-tier planned batch CPU
  - `C5_phase_x_batch_tier`     : causal lifecycle phase (`onset`/`steady`/`settling`/`idle`) x batch tier

Selection rule (pre-registered before viewing confirmation machines):
  Select the schema maximizing out-of-sample `M2` Variance Reduction Ratio (`VRR`) subject to
  high supported-context coverage (`supported_context_coverage >= 0.97`, i.e. `HOLD <= 3%`).
"""
from __future__ import annotations

import json
import pathlib
import time

from context_conditioned_nsad.experiments.run_comparative_evaluation import (
    aggregate_cohort_results,
    evaluate_cohort_parallel,
    load_v2018_cohort_streams,
)


CANDIDATE_SCHEMAS = (
    "C1_batch_presence",
    "C2_batch_plan_tier",
    "C3_dag_stage_family",
    "C4_container_x_batch_tier",
    "C5_phase_x_batch_tier",
)


def main() -> None:
    repo = pathlib.Path("/home/antigravity/miosync-masa/NSAD")
    b18 = repo / "ALIBABA" / "v2018"
    out_path = repo / "results" / "alibaba_context" / "v2018_exploratory_pilot.json"
    pm_dir = repo / "results" / "alibaba_context" / "per_machine"

    with (b18 / "stage0_cohort_manifest.json").open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    exp_mids = manifest["exploratory_machines"]
    assert len(exp_mids) == 12

    by_schema = {}
    for s_idx, schema in enumerate(CANDIDATE_SCHEMAS, 1):
        t0 = time.perf_counter()
        pm = evaluate_cohort_parallel(
            b18,
            exp_mids,
            cohort_label="exploratory",
            tag_schema=schema,
            min_context_ref_frames=200,
            ckpt_dir=pm_dir,
        )
        agg = aggregate_cohort_results(pm, "exploratory", schema)
        agg.pop("stage2_aggregate", None)
        by_schema[schema] = agg
        m2_cov = agg["arms_summary"]["M2_context_K1"]["eval_supported_context_coverage_mean"]
        m2_vrr = agg["dispersion_summary_vrr_and_sdr"]["M2_tags_evaluation"]["trace_vrr_mean"]
        m2_sdr = agg["dispersion_summary_vrr_and_sdr"]["M2_tags_evaluation"]["trace_sdr_mean"]
        m2_ntf = agg["arms_summary"]["M2_context_K1"]["total_emitted_notifications"]
        m1_ntf = agg["arms_summary"]["M1_uncond_Kauto"]["total_emitted_notifications"]
        print(
            f"[Exploratory {s_idx}/{len(CANDIDATE_SCHEMAS)}] {schema} ({time.perf_counter()-t0:.1f}s): "
            f"cov={m2_cov:.4f}, VRR={m2_vrr:.4f}, SDR={m2_sdr:.4f}, M1_notif={m1_ntf}, M2_notif={m2_ntf}",
            flush=True,
        )

    # Apply pre-registered selection rule: coverage >= 0.97, maximize M2 evaluation trace_vrr_mean
    qualified = [
        sc
        for sc in CANDIDATE_SCHEMAS
        if by_schema[sc]["arms_summary"]["M2_context_K1"]["eval_supported_context_coverage_mean"]
        >= 0.97
    ]
    if not qualified:
        qualified = list(CANDIDATE_SCHEMAS)
    locked_schema = max(
        qualified,
        key=lambda sc: by_schema[sc]["dispersion_summary_vrr_and_sdr"]["M2_tags_evaluation"][
            "trace_vrr_mean"
        ],
    )

    payload = {
        "exploratory_machines": exp_mids,
        "selection_criterion": "Maximize M2 out-of-sample trace VRR subject to supported_context_coverage >= 0.97 (HOLD <= 3%)",
        "locked_primary_schema_for_confirmation": locked_schema,
        "schemas": by_schema,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"LOCKED PRIMARY SCHEMA FOR CONFIRMATION: {locked_schema}")


if __name__ == "__main__":
    main()
