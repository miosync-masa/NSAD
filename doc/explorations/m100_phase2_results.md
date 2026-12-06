# NSAD — M100 ExaData Phase 2 on Rack 30: results

Plan: `doc/explorations/experiment_plan_m100_phase2.md` (frozen; deviations are append-only there).
Preparation audit: `doc/explorations/m100_phase2_rack30_preparation.md`.

## 0. Scope and what is not claimed

The frozen six-scorer NSAD (`tests/smd/nsad_wrapper.FROZEN_CONFIG`) is run on Rack 30, calibrated
on Rack 30's own reference-period normal candidates under the rules of the plan. Nothing in the
engine is changed.

**Not claimed:** SOTA; physical fault diagnosis; causality; online acquisition of normality;
production readiness. No confirmed diagnosis of any fault is made.

**Not used:** no Rack 0 Phase 1 result selected, ranked or re-ranked anything here. No module in
`tests/m100/phase2/` reads `results/m100_phase1/`, and a test asserts it
(`test_no_phase2_module_reads_a_rack0_phase1_result`). Phase 1's *definitions* — the 20 features,
the four relations, the calibration and relational code, the block constants — are imported as the
same objects, which is the point: the two racks are described by the same arithmetic.

**Q4-C**, the unexecuted mechanism study of the response-characteristic proposal (§A4.1/§A4.3 of
`nsad_scorer_response_matrix_proposal.md`), is deliberately absent. It is not mixed with Rack 30
verification.

## 1. What was run

| stage | module | output |
|---|---|---|
| per-node 15-min grid, 20 features, labels, normal candidates, split | `tests/m100/phase2/data_p2.py` | `results/m100_phase2/cache/node*.parquet` (gitignored) |
| conditions, calibration, relational adapter, budgets | `tests/m100/phase2/conditions_p2.py` | — |
| frozen NSAD inference + the per-frame scorer record, one pass | `tests/m100/phase2/nsad_rack30.py` | `cache/nsad_eval_<cond>.parquet`, `cache/nsad_scorers_<cond>.parquet`, `nsad_profile_<cond>.csv`, `nsad_summary_<cond>.json` |
| the D12 gate on real scorer firing states | `tests/m100/phase2/retention_firing.py` | `firing_state_retention_<cond>.csv`, `firing_state_flux_bias_pairs_<cond>.csv`, `eval_grid_census_<cond>.csv` |
| integrity tests | `tests/m100/phase2/test_phase2.py` | 12 tests |

Run order: `PYTHONPATH=. python -m tests.m100.phase2.{nsad_rack30 P2-A, retention_firing P2-A}`.

## 2. Dataset and split

18 nodes (601–604, 606–619), 2020-03-09 11:45 … 2022-09-28 22:00 UTC, 89,610 windows per node on
the full grid. The 20 core features are present on every node — unlike Rack 0, **no node is missing
a core sensor family** (16 / 16 / 4 / 4 / 16 / 8 members for the CPU0 cores, CPU1 cores, GPU core
temperatures, GPU memory temperatures, DIMM temperatures and fans).

**Normal candidates.** Phase 0's rule (label exactly 0, present, feature-complete, ≥ 6 h from any
absent/anomalous/unlabelled/incomplete frame, runs of ≥ 24 h) re-applied to Rack 30's own data:
**1,151,318 frames** over the 18 nodes, 40,723 (node 615) to 69,299 (node 602).

**Split**, from the 60 % / 80 % quantiles of those frame times floored to 00:00 UTC, with the
7-day guard: **`B_CAL` = 2021-12-12**, **`B_EVAL` = 2022-05-02**. Rack 0's independently derived
boundaries are 2021-12-25 and 2022-05-11 — 13 and 9 days later. The two racks were split by the
same rule applied to disjoint data and landed within two weeks of each other; Rack 30's values were
not adjusted towards Rack 0's, and the freeze code reads no rack-0 value. A test re-derives both
constants from the rack-30 files and asserts them.

**Budgets.** Reference-period normal-candidate frames per node: 14,062 (node 615) to 42,276
(node 602), median 38,317. The `compact` quota is therefore **2,128 frames per node**, 41,176 in
total (P2-A); `all` totals **669,102** (P2-I).

## 3. The D12 gate on the real scorer firing states

*To be filled by the run.*

## 4. Open items

*To be filled.*
