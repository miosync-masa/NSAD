# M100 ExaData Phase 1 — Shared relational normality on Rack 0: experiment plan

**Status: FROZEN at the commit that adds this file.** Later changes go only into §14 (Deviations, append-only).

## 0. Provenance and pre-freeze disclosure

| item | value |
|---|---|
| Phase 0 completed | `0a803e6` (start HEAD of Phase 1; working tree clean at start) |
| Phase 1 pre-implementation | `290595d`: `tests/m100/phase1/data_p1.py` (data builder, split, calibration and relational adapter functions), `.gitignore` entries |
| Phase 0B completed | `00dde43` (PM100 audit, node-ID compatibility racks 0/30, rack selection, high-resolution feasibility) |
| Unfinished first draft | `doc/explorations/archive/experiment_plan_m100_phase1_draft_unfinished.md`. Writing stopped mid-§6 before any freeze; it was never committed as a plan. This document rebuilds the plan in full, keeping the design of the draft and the original Phase 1 instruction; no hypothesis or criterion was changed in the light of results (none existed). |

**Executed before this freeze (all of it):**

- Built the per-node 15-min grid cache (`results/m100_phase1/cache/node*.parquet`, gitignored) with
  `data_p1.load_all()`: 20 core features, availability/label flags, period labels.
- Computed the per-feature sensor resolution (`data_p1.raw_resolution`, reference period only).
- Counted per node: normal-candidate frames per period, number of reference blocks, power-off-like rows,
  derived-feature member counts, and evaluation-period observation-state counts.
- Before `290595d`: computed the pooled normal-candidate time quantiles that set the split boundaries,
  normal-candidate segment-length statistics, and fan/PSU-voltage statistics of nodes 7 and 9 for the
  power-off-like definition.

**Data-audit results seen before this freeze:** all Phase 0 outputs (`results/m100_phase0/*`,
`doc/explorations/m100_phase0_dataset_audit.md`), all Phase 0B outputs, and the counts listed above.
Notable: nodes 3–6 have only 7,034 reference normal-candidate frames; node 19 has **no** evaluation-period
normal candidate (10,760 CRITICAL frames there); node 2 has 6,581 CRITICAL evaluation frames;
~53 power-off-like rows occur simultaneously on all nodes in the evaluation period.

**Not executed before this freeze:** no GMM, NSAD detector, scorer, relational regression or calibration
parameter was fitted on M100 data; no likelihood, score, threshold, unknown rate, or any metric against
Nagios labels was computed. Evidence: `results/m100_phase1/` contains only the 16 cache parquet files
at the freeze commit; `fit_relational`/`calibrate_node` exist in `290595d` but had not been called.

Constraints: existing results are not overwritten; SMD B1 stays interrupted; production defaults and NSAD
mathematics are unchanged; failed results are kept; raw data are gitignored; commits are local only, no push.
Not claimed: SOTA, physical fault diagnosis, causality, online normality acquisition, production readiness.

## 1. Question

Is normality shareable across same-specification nodes at the level of **physical relationships**, rather
than absolute s