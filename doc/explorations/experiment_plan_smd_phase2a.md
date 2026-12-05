# SMD Phase 2A — Normal Structure Coverage Experiment (plan, frozen before results)

**Status: exploratory, retrospective normal-reference coverage experiment.
NOT the official SMD Train/Test benchmark.** Official test labels are used
to select normal reference candidates (label-0 blocks) and to define the
evaluation region. This is disclosed here and in every Phase 2A output.

Start state: branch `claude/nifty-darwin-88b8ke`, HEAD
`7ff12ad3a82e5381aaa92afa09ed903532fff7a5`, clean working tree. Phase 1
plan, code, results and logs are not modified; Phase 2A lives in
`tests/smd/phase2a/`, `results/smd_phase2a/`, `doc/figures/smd_phase2a/`.
The freeze SHA is in the commit that adds this file; amendments go to §12.

Inputs from Phase 1 (fixed): unknown-flooded group (19) / non-flooded (9)
from `results/smd_phase1/regime_statistics.csv` (not redefined); A0
predictions = Phase 1 predictions.

> Central question: Does expanding the coverage of normal reference
> structures improve anomaly detection without modifying the detector
> itself?

## 1. Independent variable and frozen detector

Only the normal reference set changes. Detector = Phase 1 frozen
configuration (`tests/smd/nsad_wrapper.FROZEN_CONFIG`): K='auto', K_max=5,
BIC, six scorers, trimmed_percentile p99 / trim 0.01, calibrate_combined=True,
unknown_ll_percentile=0.5, random_state=0, z-normalization with reference
statistics (`sd + 1e-10`), equivalent blockwise kernel Gram mean, in-sample
floor, no guardrails. The realised native-binary design flag rate of
trimmed_percentile is **≈2%** (Phase 1 observation), and FAR is read against that.

Forbidden: scorer changes, threshold-method changes, label-based parameter
optimisation, K_max changes, re-selecting blocks after results, rolling
adaptation, S1 in the main experiment, production-default changes.

## 2. Normal blocks (`tests/smd/phase2a/blocks.py`)

Per machine, timeline = official train (all frames normal candidates) then
official test.
- **Excluded from any reference:** every label-1 frame; label-0 frames
  within `MARGIN = 50` (Phase 1 mask_margin) of a label event.
- **Test normal segments** = maximal runs of the remaining label-0 frames;
  split into chunks of `CHUNK = 1000` frames (≥ the largest scorer reach,
  ≈626 frames, so each chunk can host every scorer window); a remainder
  < 1000 joins the last chunk; a segment shorter than 1000 is one chunk
  (kept, however short). Official train is chunked the same way.
- **Evaluation chunks (common to all conditions):** test chunks in time
  order are grouped in strata of 5; one chunk per stratum is drawn with
  `numpy.random.default_rng(20261206 + machine_index)` (a final partial
  stratum of size s gets one with probability s/5). ≈20% of test normal
  chunks, spread over the whole test period.
- **Guard:** reference-candidate test frames within `GUARD = 50` frames of
  any evaluated frame become `guard` (neither trained on nor evaluated).
- **Frame roles:** `train_ref`, `test_ref` (reference pool),
  `eval_normal` (evaluation chunks + the 50-frame anomaly margins — margins
  are not trained on and are evaluated, preserving pre-onset / post-end
  observation), `anomaly` (all label-1 frames, all 327 events), `guard`.
- **Evaluation set** = `eval_normal ∪ anomaly`, identical for every
  condition. Reference pool = `train_ref ∪ test_ref` chunks.
- Selected chunks that are contiguous in their source are merged into one
  block; non-contiguous pieces are never joined in time.

Manifest: `normal_block_manifest.csv` (machine_id, source, original_start,
original_end, length, original_frame_indices as a range, exclusion_margin,
split_role, chunk_id), `split_audit.csv`, `reference_dataset_manifest.json`.

Known: official train end and test start are contiguous in time; no guard
is applied across that file boundary (identical in all conditions, A0
included).

## 3. Conditions

| id | reference set |
|---|---|
| **A0** | official train only (Phase 1 predictions reused, re-scored on the common evaluation set) |
| **A1** (main) | official train + all test reference chunks |
| **A2** | exactly n_train frames from the pool, taken in a fixed random chunk order (`default_rng(20261207 + machine_index).permutation`), the last chunk truncated at its tail |
| **A3 ladder** (secondary) | nested prefixes of the same chunk order reaching 10/25/50/75/100% of pool frames (L100 ≡ A1, not refitted) |

A2 is the prefix of the ladder order with |A2| = |A0|: it changes coverage
at equal size.

## 4. Block-aware fitting and inference (`tests/smd/phase2a/block_nsad.py`)

Order-independent steps on pooled frames (normalization, GMM+BIC, kernel
calibration, in-sample floor). Time-dependent calibration (jump, gradual,
drift, reconstruction, structural) and the per-frame clean scores that set
per-regime thresholds and the combined τ are computed **within each
block** using the scorers' own per-frame functions, then pooled with the
original percentile rules. No lookback crosses a block boundary. With one
block, it is bit-identical to Phase 1's fit (tested).

Inference: unchanged Phase 1 path on the original timeline (last 1000
official-train frames as lookback + full test), causal; parameters frozen;
only evaluation frames are scored. Lookback into frames that were excluded
from training is past observation, not parameter learning.

## 5. Hypotheses and fixed reading rules

Paired by machine; Δ = condition − A0; 95% CI = bootstrap over machines
(B = 2000, seed 20261208), within group (flooded 19 / non-flooded 9) and
overall (28).

- **H1 normal coverage:** A1 lowers the State-2 rate on eval-normal
  frames. Supported if the median Δ < 0 with the CI upper bound < 0 (all 28),
  and the effect is reported separately for the flooded group.
- **H2 detection preservation:** non-inferiority on the anomaly side.
  Supported if, for both channel A (combined score) and channel B
  (margin), the CI lower bound of the median ΔAUROC ≥ −0.02, **and** the
  number of events detected by C (State≠0) drops by ≤ 2% of 327 (≤ 6
  events). Absorption is audited regardless (§6).
- **H3 diversity over quantity:** A2 lowers the State-2 eval-normal rate
  vs A0 (CI upper < 0).
- **H4 coverage saturation:** descriptive curves of FAR, AUROC and event
  detection over L10…L100 (and A0 as the train-only point); no monotonicity assumed.
- **H5 failure recovery (machine-3-4):** descriptive. Report the State-2
  eval-normal rate under A1 and the detection of each event after the first
  incident (frame 2734), with the margin and log-likelihood before and
  after the first incident.
- Success is never FAR reduction alone; every FAR result is reported with
  the anomaly-side result.

## 6. Evaluation (`tests/smd/phase2a/evaluate_phase2a.py`)

Phase 1 metric primitives (`tests/smd/metrics.py`) applied to the
evaluation set; channels A/B/C/D as in Phase 1 (A = combined score, B =
severity margin; C, D binary-only).
- Point-wise on evaluation frames: P, R, F1, MCC, AUROC, AUPRC, FA per 10k
  eval-normal frames; State-2 occupancy on eval-normal; severity margin
  distribution (normal vs anomaly; overlap reported as AUROC and medians).
- Events: all 327 (fully inside the evaluation set): detection rate, delay,
  in-event detection occupancy (mean per-event recall).
- False-alarm episodes: alarm runs on the **full** test timeline that
  overlap no label event and contain ≥ 1 eval-normal frame (the evaluation
  mask never splits a run).
- Flooded-machine count under each condition (State-2 eval-normal rate ≥ 5%).
- Newly undetected events: detected under A0 but not under A1/A2 (per
  channel), listed.
- **Anomaly absorption audit** (`anomaly_absorption_audit.csv`): per event,
  in-event median margin and in-event detection occupancy under A0/A1/A2,
  Δ, and the event's distance to the nearest A1 reference frame.
- Equal-FAR diagnostic (uses evaluation labels, diagnostic only): event
  detection and frame recall of A and B at the score threshold giving 1%
  FA on eval-normal frames.
- Fitted structure: K, BIC per K, regime population; fit time, throughput,
  peak RSS.
- Aggregates: macro mean, median, IQR, per machine; micro pooled; by group.

## 7. Baselines (`tests/smd/phase2a/baselines_phase2a.py`)

Phase 1 baseline configurations unchanged (robust Z, Hotelling T² and
PCA-SPE via MSPCModel, Isolation Forest n=100 seed 0, GMM likelihood-only
= the condition's NSAD GMM −ll); each is fitted on the condition's pooled
reference frames (z-normalized with reference statistics), threshold = 99th
percentile of its in-sample reference score, evaluated on the same
evaluation set. A0 baselines = Phase 1 baseline scores. S1 is not run.

## 8. Integrity checks (`tests/smd/phase2a/test_phase2a_integrity.py`)

Zero reference ∩ evaluation; zero anomaly frames in any reference; margin
+ guard distance kept; evaluation set identical across conditions and
containing every anomaly frame; A2 size = n_train; ladder nesting with
L100 ≡ A1; pieces are contiguous measured blocks; a level step between
blocks does not change block-aware calibration (no artificial transition)
while naive concatenation would; single-block fit ≡ Phase 1 fit;
evaluation frames do not influence the fit; predict is read-only. Phase 1
tests (`tests/smd/test_smd_leakage.py`, `tests/core`) re-run.

## 9. Compute plan

Smoke: machine-3-4 A1. Then A1 + A2 for all 28 (priority machines
first: 3-4, 1-6, 3-9, 1-7, 1-2, 2-7), 4 worker processes × 1 BLAS thread.
Ladder L10/L25/L50/L75 afterwards, as resources allow; if not all
machines finish, the ladder is reported for the completed machines only,
in a fixed machine order (priority list, then natural order), and never
for a hand-picked subset. No data reduction in A0/A1/A2.

## 10. Outputs

`results/smd_phase2a/`: normal_block_manifest.csv, split_audit.csv,
reference_dataset_manifest.json, machine_metrics.csv,
phase1_phase2a_comparison.csv, coverage_ladder.csv,
anomaly_absorption_audit.csv, baseline_comparison.csv,
computational_profile.csv, run_manifest.json, per_machine/ (gitignored).
Figures 1–9 in `doc/figures/smd_phase2a/`. Report
`doc/explorations/smd_phase2a_results.md`.

## 11. Limitations declared up front

Retrospective label use (normal candidates and evaluation region from
official labels); label-0 is "no incident annotated", not verified normal;
train is unlabelled; reference and evaluation chunks come from the same
test period (temporal proximity mitigated only by the 50-frame guard);
4–6 evaluation chunks per machine; A1 roughly doubles the reference size,
so A2 is the control for quantity.

## 12. Amendments (append-only)

- **A1 (operational, no design change; written after A1/A2 results were
  seen).** The queued ladder launcher waited on `pgrep -f "run_phase2a
  --conditions A1 A2"`, which matched its own command line, so it never
  started. It was killed and the ladder (L10/L25/L50/L75, unchanged
  definition, all 28 machines, same fixed order) was launched by hand at
  2026-12-04 19:42 UTC. Nothing about blocks, conditions, detector or
  evaluation changed.
