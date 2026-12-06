# M100 ExaData Phase 1 — Shared relational normality on Rack 0: experiment plan

**Status: FROZEN at the commit that adds this file.** Later changes go only into the Deviations section (append-only).

## 0. Provenance and pre-freeze disclosure

| item | value |
|---|---|
| Phase 0 completed | `0a803e6` (start HEAD of Phase 1; working tree clean at start) |
| Phase 1 pre-implementation | `290595d`: `tests/m100/phase1/data_p1.py` (data builder, split, calibration and relational adapter functions), `.gitignore` entries |
| Phase 0B completed | `00dde43` (PM100 audit, node-ID compatibility racks 0/30, rack selection, high-resolution feasibility) |
| Rack 30 Phase 2 preparation + draft archive | `8eaea07` (archived both unfinished drafts; Rack 30 data preparation and descriptive audit, no model fit). Phase 2 is kept out of Phase 1 and Phase 1 results must not be used to re-select Rack 30 targets. |
| Unfinished drafts, both archived, neither ever frozen | `doc/explorations/archive/experiment_plan_m100_phase1_draft_unfinished.md` — writing stopped mid-§6. `doc/explorations/archive/experiment_plan_m100_phase1_rebuild_draft2_unfinished.md` — a second attempt that stopped mid-§1 and whose §0 is copied verbatim here. Both were interrupted mid-sentence by a safety classifier on the writing session's output, not by any experimental finding. This document rebuilds the plan in full, keeping the design of the drafts and the original Phase 1 instruction; no hypothesis or criterion was changed in the light of results (none existed). |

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
Nagios labels was computed. Evidence: at the freeze commit `results/m100_phase1/` contains only the 16
gitignored cache parquet files and the feature/resolution manifests of §4.1; `fit_relational` and
`calibrate_node` exist in `290595d` and are called only from `conditions.py`, which is added by the freeze
commit itself and had not been executed. `tests/m100/phase1/conditions.py` (the five M1 conditions and the
reference budgets of §6–§7) was written before the freeze and is part of it.

Constraints: existing results are not overwritten; SMD B1 stays interrupted; production defaults and NSAD
mathematics are unchanged; failed results are kept; raw data are gitignored; commits are local only, no push.
Not claimed: SOTA, physical fault diagnosis, causality, online normality acquisition, production readiness.

## 1. Question and scope

Can *normality* be shared across same-specification nodes at the level of **physical relationships**,
rather than absolute levels?

Rack 0 is idle for ~95% of normal-candidate time (Phase 0 §3.1). The only normality that can be tested
here is therefore **idle-state normality** of 16 nodes. Rack 0 is explicitly the **idle-state control**
for shared normal structure; it says nothing about normality under workload.

Four problems are kept separate throughout:

1. **Normality acquisition** — the reference model (GMM + frozen NSAD core).
2. **Per-unit calibration** — per-node offset and scale, an *input adapter* only.
3. **Structural deviation measurement** — likelihood, severity margin, subsystem scores, NSAD scorers.
4. **Operational anomaly judgement** — the Nagios `batchs::client::state` label.

Nagios labels are an external, secondary reference. They mark scheduler-client availability as judged by
operations tooling (Phase 0 §2.7) and are never treated as ground truth of physical abnormality.

## 2. Hypotheses

Decision rules are frozen here. "Non-inferior", the margin and the 5% ceiling are defined in §14;
T1 is defined in §9; budgets ("compact") in §7.

| id | hypothesis | decision rule (frozen) |
|---|---|---|
| H1 | Absolute-level heterogeneity degrades a shared model | M1-A compact is **not** non-inferior to M1-I, **or** its worst-node T1 unknown rate is > 5% while M1-I's is ≤ 5% |
| H2 | Light per-node calibration enables sharing | M1-B compact is non-inferior to M1-I **and** its worst node is ≤ 5% |
| H3 | Relational normality is more shareable than absolute levels | M1-C1 **or** M1-C2 is non-inferior to M1-I **and** NMI(regime, node id) of M1-C1 is lower than that of M1-A and of M1-B. If only the NMI part holds: "partial" |
| H4 | Unseen-node transfer works with few-shot calibration | Leave-one-node-out few-shot unknown rate on the held-out node is within +1 percentage point of in-sample M1-B, paired by node. The smallest sufficient budget is reported |
| H5 | Subsystem scores localise onset and progression | Descriptive only: onset, depth, growth, persistence, recovery, order, co-occurrence |
| H6 | Agreement/disagreement between Nagios and physical deviation | Descriptive contingency only. A disagreement is not an error of either side |

A hypothesis whose rule cannot be evaluated (for example because a condition was not run) is reported as
"not evaluated", with the reason.

## 3. Data

- Rack 0, 16 nodes: 2–11, 13, 14, 16–19 (`M100/anomaly_7541722/rack0/*.parquet`), md5-verified in Phase 0.
- Node 984 (`other.tar`) is not used.
- Each node is placed on its own 15-min grid, from its first to its last timestamp.
- A grid row absent from the parquet file is a **missing row** (`present=False`).
- Nothing is imputed, interpolated or forward-filled.
- No scorer lookback may cross a gap.

## 4. Features

Model inputs are the 20 core features below, exactly as in `tests/m100/phase1/data_p1.py` (`FEATS`):
14 documented metrics plus 6 derived per-family means.

| subsystem group | features | n |
|---|---|---|
| Node Power | `total_power` | 1 |
| CPU Power | `p0_power`, `p1_power`, `p0_io_power`, `p1_io_power` | 4 |
| Memory Power | `p0_mem_power`, `p1_mem_power` | 2 |
| PSU | `ps0_input_power`, `ps1_input_power` | 2 |
| Inlet Temperature | `ambient` | 1 |
| CPU Thermal | `cpu0_core_temp_mean`, `cpu1_core_temp_mean` (derived), `p0_vdd_temp`, `p1_vdd_temp` | 4 |
| GPU Thermal | `gpu_core_temp_mean`, `gpu_mem_temp_mean` (derived) | 2 |
| Memory Thermal | `dimm_temp_mean` (derived) | 1 |
| Cooling | `fan_rpm_mean` (derived), `fan_disk_power` | 2 |
| PCIe Thermal | `pcie` (kept separate; documented as "Temperature at the PCIExpress slots") | 1 |

Rules:

- **Window means (`_avg`) only.** The `_std`, `_min` and `_max` columns are secondary and are not model inputs.
- **Derived means** use the members present on the node, matched by name pattern (`p0_core*_temp`,
  `p1_core*_temp`, `gpu*_core_temp`, `gpu*_mem_temp`, `dimm*_temp`, `fan*_*`). A derived value is NaN if
  any member is NaN (`skipna=False`). The member count per node is recorded in `feature_manifest.csv`.
- **`gv100card*` is excluded:** it is constant 0 and its meaning is not documented.

### 4.1 Sensor resolution

The resolution of a feature is the scale floor used in §6. It is defined as the typical (median) step
between distinct raw 20 s sample values, read from the window `_min` columns, in the reference period only,
pooled over the 16 nodes (`data_p1.raw_resolution`).

- `total_power` is fixed at the observed 20 W quantisation (Phase 0 §2.3).
- Derived means inherit the resolution of their members; it is not divided by the member count. This is
  the conservative choice: averaging must not amplify sub-resolution change.

Measured values (computed before this freeze, §0):

| feature | resolution | unit |
|---|---|---|
| `total_power` | 20 (fixed) | W |
| `p0_power`, `p1_power` | 2 | W |
| `p0_io_power`, `p1_io_power` | 1 | W |
| `p0_mem_power`, `p1_mem_power` | 2 | W |
| `ps0_input_power`, `ps1_input_power` | 10 | W |
| `ambient` | 0.2 | °C |
| `p0_vdd_temp`, `p1_vdd_temp` | 1 | °C |
| `pcie` | 0.3 | °C |
| `fan_disk_power` | 2 | W |
| `cpu0_core_temp_mean`, `cpu1_core_temp_mean` | 1 | °C |
| `gpu_core_temp_mean`, `gpu_mem_temp_mean` | 1 | °C |
| `dimm_temp_mean` | 1 | °C |
| `fan_rpm_mean` | 100 | RPM |

## 5. Splits, guards, observation states, normal candidates

### 5.1 Common temporal split (all nodes)

The boundaries are the 60% and 80% quantiles of the pooled Phase 0 normal-candidate frame times
(859,372 frames; 2021-12-25 04:45 and 2022-05-11 12:00), rounded down to 00:00 UTC:
`B_CAL` = 2021-12-25, `B_EVAL` = 2022-05-11. They were fixed from the label distribution and data
availability only. There is no per-node random split.

| period | span (UTC) | use |
|---|---|---|
| ref | start … 2021-12-18 | every fit: GMM, scorer calibration, per-node calibration parameters, relational β/α/scale, sensor resolution, in-sample floor T0 |
| guard | 2021-12-18 … 2022-01-01 | in no fit, calibration or evaluation set; causal lookback only |
| cal | 2022-01-01 … 2022-05-04 | independent threshold calibration: T1, M3 score scaling and thresholds |
| guard | 2022-05-04 … 2022-05-18 | as above |
| eval | 2022-05-18 … 2022-09-28 (end) | evaluation only |

Guard = 7 days on each side of each boundary. This is ≥ the maximum NSAD scorer lookback
(500 + 125 + 1 frames ≈ 6.5 days). Guard frames are excluded from every fit, calibration and evaluation
set, but may serve as causal lookback.

### 5.2 Observation states

Each grid row has exactly one state. Priority runs from top to bottom, as implemented in `data_p1.obs_state`:

| priority | state | definition |
|---|---|---|
| 1 | `power_off_like` | row present and every fan's window `_min` < 100 RPM |
| 2 | `physical_data_unavailable` | row absent, or any core feature NaN |
| 3 | `nagios_label_unavailable` | label NA |
| 4 | `nagios_unknown` | label 3 |
| 5 | `nagios_warning` | label 1 (never observed in rack 0) |
| 6 | `nagios_critical` | label 2 |
| 7 | `nagios_ok` | label 0 |

- Rows present but with all features NaN are counted separately (`all_feature_nan`).
- Nagios UNKNOWN is a scheduler state. It is never equated with NSAD State 2 (structural unknown).
- A missing row or feature is an observation state, never a negative.

### 5.3 Normal candidates

The Phase 0 definition is reused unchanged: Nagios OK runs with ≥ 6 h buffer from any non-OK or NA
label, no missing row, no NaN in any of the 352 features, length ≥ 24 h. In addition, the 20 core features
must be finite (`nc`).

- These are **operationally normal candidates**, not verified healthy states.
- A candidate inside a guard window is unused.

### 5.4 Data-availability facts known before this freeze

These constrain the design. They are pre-freeze knowledge (§0), not results.

| fact | consequence |
|---|---|
| Nodes 3–6 have only 7,034 reference normal-candidate frames each (~73 days); the other nodes have 35k–41k | Budgets are defined per node (§7); nodes 3–6 are at risk for the largest few-shot budget (§10) |
| Node 19 has **no** evaluation-period normal candidate (10,760 CRITICAL frames there) | Node 19 contributes to label-based evaluation only. It is excluded from normal-candidate evaluation, and every table states this |
| Node 2 has 6,581 CRITICAL evaluation frames | Case study (§12); reported in the long-CRITICAL stratum (§14) |
| ~53 power-off-like rows occur simultaneously on all nodes in the evaluation period | Analysed as rack-wide events (§12), not as per-node deviations |

## 6. Model conditions (M1)

### 6.1 Frozen core

All conditions use the frozen NSAD/GMM core unchanged:

- z-normalisation by the pooled reference mean and std (`sd + 1e-10`);
- `_fit_gmm_adaptive`: full covariance, `random_state=0`, `reg_covar=1e-6`, `max_iter=200`;
- K selection: BIC minimum among the K whose smallest cluster has ≥ 50 frames; fallback K=1;
  `K='auto'`, `K_max=5`;
- block-aware calibration from `tests/smd/phase2a/block_nsad.py`, so that no lookback crosses a block;
- all other settings as in `FROZEN_CONFIG` (`tests/smd/nsad_wrapper.py`).

Everything per-node is an input adapter only. No adapter reads calibration- or evaluation-period data,
or any label of those periods, to estimate a parameter.

### 6.2 Conditions

| id | reference | input to the core | models |
|---|---|---|---|
| M1-I | individual: each node's own reference | the 20 raw features | 16 |
| M1-A | shared, absolute levels | the 20 raw features, pooled over nodes | 1 |
| M1-B | shared, calibrated | the 20 per-node calibrated features (§6.3) | 1 |
| M1-C1 | shared, relational residuals only | the 4 relational residuals (§6.4) | 1 |
| M1-C2 | shared, calibrated + relational | the 20 calibrated features and the 4 relational residuals | 1 |

### 6.3 Per-node calibration (M1-B, M1-C2)

For node *i* and feature *j*:

    z = (x − median_ij) / scale_ij,    scale_ij = max(IQR_ij, resolution_j)

- `median_ij` and `IQR_ij` are estimated on the node's reference-period normal data only.
- The zero/tiny-IQR rule is fixed a priori by the resolution floor (§4.1): sub-resolution change is never
  amplified. Whether the floor was applied is recorded per node and feature.
- Calibration parameters are frozen during inference.
- Absolute values are retained alongside the calibrated ones, to audit what calibration hides.

### 6.4 Relational adapter (M1-C1, M1-C2)

Relations, exactly as implemented (`data_p1.RELATIONS`):

| id | target | predictors |
|---|---|---|
| R1_cpu0 | `cpu0_core_temp_mean` | `p0_power`, `ambient` |
| R2_cpu1 | `cpu1_core_temp_mean` | `p1_power`, `ambient` |
| R3_psu | `ps1_input_power` | `ps0_input_power` |
| R4_gpu | `gpu_core_temp_mean` | `total_power`, `ambient` |

Estimation (`data_p1.fit_relational`), on reference-period normal frames of the training nodes only:

1. Shared slopes β: fixed-effects (within-node) OLS, i.e. target and predictors are centred per node, then pooled.
2. Per-node intercept: α_i = median(y − Xβ) over the node's frames.
3. Residual: r = (y − α_i − Xβ) / σ, where σ is a pooled robust scale, IQR/1.349 of the pooled
   residuals, floored at half the target's resolution.

The Phase 0 slopes (Phase 0 §3.5) are **not** reused.

Diagnostics recorded per relation and node (`relational_model_parameters.csv`, `relational_residual_metrics.csv`):

- collinearity between the predictors (within-node correlation);
- each predictor's 5–95% range, and that range divided by its resolution;
- within-node R² of the shared fit;
- per-node β next to the shared β;
- residual IQR;
- an identifiability flag, set when a predictor's within-node range is below about twice its resolution.

No cooling relation is forced: Phase 0 found no strong one (§3.5 there). A relation that is not
identifiable is reported as unidentifiable; it is not forced, replaced or re-specified.

## 7. Reference budget

**Blocks** (`data_p1.node_blocks`). Reference normal frames are cut into contiguous blocks of at most
384 frames (4 days) inside the reference period. A remainder shorter than 96 frames (24 h) is dropped.
A block never crosses a gap or a period boundary.

**Budgets:**

| budget | used by | frames |
|---|---|---|
| individual | M1-I | each node's own reference blocks |
| matched-per-node | shared conditions | the same number of frames per node as the individual control |
| compact | shared conditions | a total of about the median per-node count, with an equal quota per node |

The compact reference is drawn by time-stratified sampling of **whole blocks** (`data_p1.stratified_sample`):
10 equal-count time strata per node, fixed seed 20261206, blocks added until the node's quota is reached.
Because whole blocks are sampled and fitted block-aware (§6.1), no artificial transition is created between
blocks.

The compact budget is the one named in the decision rules (§2). The actual frame and block counts per
node and condition are written to `reference_block_manifest.csv`.

## 8. GMM diagnostics first

GMM-only diagnostics are run before any full NSAD validation. Saved for every condition and budget:

- BIC per K, and the selected K;
- cluster populations;
- regime × node composition;
- NMI between regime label and node id;
- the difference between the in-sample and the calibration-period mean log-likelihood.

`K_max` stays 5. `K_max` 10 or 20 is run only as a secondary experiment, and only if the cap is hit.
K is never chosen using labels.

## 9. Thresholds

| id | definition |
|---|---|
| T0 | in-sample unknown floor: the 0.5 percentile of the reference log-likelihood (the production default) |
| T1 | the same percentile, computed on the independent calibration period (normal candidates) with the same GMM |

- A per-node floor is a secondary condition only.
- No threshold is tuned on evaluation data or on labels.

## 10. M2 — leave-one-node-out

16 folds. In each fold the shared reference, the calibration population and the relational β are built
from the 15 training nodes; the 16th node is the target.

| id | target-node data used | how the target's parameters are set |
|---|---|---|
| M2-A zero-shot | none, anywhere | calibration parameters = population median over the training nodes; relational α = population median |
| M2-B few-shot commissioning | 24 h / 72 h / 7 d / 30 d of the target's earliest reference-period normal candidates | only offset and scale, and the relational α, are estimated from the budget. No GMM refit and no slope change |

- A fold with insufficient calibration data is recorded with the reason, not dropped silently.
  Nodes 3–6 are at risk for the 30 d budget.
- The calibration ladder (zero-shot → 24 h → 72 h → 7 d → 30 d → in-sample) is reported per node
  (`calibration_ladder.csv`, `leave_one_node_out.csv`).

## 11. M3 — subsystem scores

**Subsystems:**

| subsystem | inputs |
|---|---|
| Power | node, CPU and memory power (`total_power`, `p0/p1_power`, `p0/p1_io_power`, `p0/p1_mem_power`) |
| PSU | `ps0_input_power`, `ps1_input_power` |
| CPU Thermal | `cpu0/cpu1_core_temp_mean`, `p0/p1_vdd_temp` |
| GPU Thermal | `gpu_core_temp_mean`, `gpu_mem_temp_mean` |
| Memory Thermal | `dimm_temp_mean` |
| Cooling | `fan_rpm_mean`, `fan_disk_power` |
| Cross-system relational | residuals R1–R4 (§6.4) |
| PCIe Thermal | `pcie`; kept separate and documented |

Inlet temperature (`ambient`) is an environmental covariate rather than a node subsystem. It has no
subsystem score of its own and enters M3 through the relational residuals R1, R2 and R4.

**Scoring:**

- One GMM per subsystem, fitted with the frozen core settings (§6.1) on the calibrated shared reference data.
- Score = −log-likelihood, normalised by the calibration-period median and IQR, so that subsystem scales
  are comparable.
- Threshold = the 99.5 percentile of the calibration-period score.
- Persistence rule = 4 consecutive frames (1 h) above threshold.
- Threshold and persistence rule are both fixed from the calibration period before any evaluation.

**Observed per subsystem:** onset, depth, growth, persistence, recovery, order and co-occurrence.

- Two onsets within the same 15-min window count as simultaneous.
- Temporal precedence is not causation, and is not reported as such.

**Comparison:** per-node individual-history subsystem GMMs are fitted as well, and scored by the same rules.

### 11.1 Per-sensor retention for subsystem analysis

The 20-feature main experiment (M1, M2 and the subsystem scores above) is unchanged. Subsystem
*analysis* additionally retains individual sensors, so that a local departure cannot be averaged away
by a family mean.

**Cooling** — for node 7, and for every node's cooling analysis:

- the RPM of each of the 8 fans individually;
- differences between the two fans of the same module;
- the fan-group minimum, maximum and median;
- an imbalance measure across the group;
- the order and duration of low-RPM states;
- separation from the all-fan drop of a power-off (`power_off_like`, §5.2);
- propagation into the thermal subsystems.

**Other subsystems,** where needed: CPU (per-core temperatures), GPU (per-GPU core and memory
temperatures), PSU (each PSU separately).

These retained sensors are descriptive. They are not inputs to the M1/M2 models and set no threshold.
No confirmed fault diagnosis is made.

## 12. Case studies

All case studies are exploratory and descriptive.

| case | what is examined |
|---|---|
| Node 7, cooling | Identify the fan channel; the first occurrence and the persistent state; distinguish from power-off; look for a thermal response; compare individual vs group reference; compare including vs excluding node 7 from the shared reference. Whether this is a fault, a sensor issue or normal control **cannot be determined** from these data |
| Node 18, long CRITICAL | Nagios state vs physical state vs shared deviation vs individual deviation |
| Node 2, power-down and recovery | Power, cooling, thermal and missingness through the event; then the timing of structural recovery against the Nagios recovery |
| Rack-wide events | Simultaneous power-off-like rows and rack-wide label transitions, analysed as common events across nodes |

## 13. Full NSAD validation

- The six frozen scorers are run on the fixed conditions M1-I, M1-A compact, M1-B compact, M1-C1 compact
  and M1-C2 compact.
- Runs are timed first. They are carried out as far as compute allows; anything not run is marked as
  not run, with the reason.
- No kernel approximation beyond the already-frozen, mathematically equivalent chunked kernel
  (`ChunkedKernelScorer`).
- No scorer is removed. No threshold is optimised.

NSAD's value is judged by transient vs persistent behaviour, depth, subsystem dynamics, recovery, and
individual vs group differences — not by a single score.

## 14. Evaluation and pre-registered criteria

### 14.1 Primary — normal candidates only

Evaluation-period normal candidates, per node and pooled:

- unknown rate (the primary metric: share of frames with log-likelihood below T1; T0 reported alongside);
- false-alarm episode count and duration;
- likelihood and score distributions;
- the calibration gap (in-sample vs calibration period);
- the worst node;
- between-node consistency.

Node 19 has no evaluation-period normal candidate and is excluded here (§5.4); node-paired comparisons
on normal candidates therefore use 15 nodes.

### 14.2 Secondary — against Nagios labels

- AUROC, AUPRC, F1, event detection rate, occupancy and delay.
- Stratified by: isolated / rack-wide / power-off-associated / missingness-associated / long CRITICAL / other.
- Unscorable frames are never treated as negative. The evaluable rate is reported with every metric.

### 14.3 Shared vs individual cost

Training time, inference speed, RAM, model size, calibration-record size, and the cost of adding a node
(`computational_profile.csv`).

### 14.4 Statistics

- Node-paired comparisons.
- Block bootstrap that respects autocorrelation and common cross-node variation: seed 20261206,
  2000 resamples, blocks = the reference/evaluation blocks of §7.

### 14.5 Criteria frozen before results

| criterion | value |
|---|---|
| Non-inferiority margin, primary normal-candidate unknown rate | +1 percentage point, paired by node: the upper 95% bound of the paired difference (condition − M1-I) must lie below the margin |
| Tolerated normal-candidate alarm rate | 5% per node |
| Worst-node ceiling | 5% |

No claim of non-inferiority for physical-fault detection is made.

## 15. Integrity tests

To be implemented in `tests/m100/phase1/`:

1. No evaluation or calibration data is used in any fit.
2. No lookback crosses a gap, a block boundary or a period boundary.
3. Guard windows are excluded from every fit, calibration and evaluation set.
4. Calibration parameters are frozen between fit and inference.
5. LONO folds contain no target-node data (zero-shot) and only the declared budget (few-shot).
6. The resolution floor never amplifies sub-resolution change.
7. Missing frames are never counted as negatives.
8. `obs_state` is mutually exclusive and exhaustive.
9. Single-block block-fitting equals the plain frozen fit.
10. The existing SMD and NSAD tests still pass.

## 16. Deliverables

| kind | location |
|---|---|
| Documents | this plan; `doc/explorations/m100_phase1_results.md` |
| Code | `tests/m100/phase1/` |
| Results | `results/m100_phase1/` |
| Figures | `doc/figures/m100_phase1/` (14 figures) |

Named result files:

- `feature_manifest.csv`, `split_manifest.csv`, `reference_block_manifest.csv`
- `node_calibration_parameters.csv`
- `relational_model_parameters.csv`, `relational_residual_metrics.csv`
- `model_metrics.csv`, `node_metrics.csv`, `regime_node_composition.csv`
- `leave_one_node_out.csv`, `calibration_ladder.csv`
- `subsystem_deviation_scores.csv`, `event_onset_order.csv`, `structural_recovery.csv`
- `operational_label_disagreement.csv`
- `node7_cooling_case.csv`
- `computational_profile.csv`
- `run_manifest.json`

## 17. Execution order

1. Review (done).
2. Freeze this plan.
3. Unified 20-feature dataset (done in `290595d`).
4. M1 GMM diagnostics.
5. M2 leave-one-node-out.
6. M3 subsystem scores.
7. Case studies: node 7, node 18, node 2, rack-wide.
8. Full NSAD validation.
9. Results, figures, report.

Rack 30 Phase 2 preparation runs separately and is not mixed into Phase 1. Phase 1 results must not be
used to re-select Rack 30 targets.

## 18. Deviations (append-only)

The plan above is unchanged. Deviations, corrections and additions found during execution are recorded here.

Entries are appended as they occur. Nothing above this section is edited.

| # | item | what the plan said | what was done | effect on conclusions |
|---|---|---|---|---|
| D1 | §0 CRITICAL count | "node 2 has 6,581 CRITICAL evaluation frames" | Wrong attribution: node 2 has **6,583**, node 3 has **6,581**. The §0 figure was mine, carried from a Phase 0 note, and is not corrected in place because §0 is frozen | none; no criterion uses the count |
| D2 | §10 calibration ladder | offset and scale both estimated from the few-shot window | After the first run an **`offset_only`** secondary variant was added (offset from the window, scale from the training-node population median), because the first run showed the scale estimate is what breaks transfer. The pre-registered `offset_and_scale` variant is reported unchanged; `offset_only` is secondary and exploratory | H4 is decided on the pre-registered variant; `offset_only` is reported as an additional observation |
| D3 | §14.4 bootstrap block length | "blocks = the reference/evaluation blocks of §7", i.e. 384 frames = 4 days | The first run used `BLOCK_H = 96` frames = **1 day** (a wrong comment in `evaluate.py`), giving 134 blocks instead of 35. Corrected to `dp.BLOCK` (384) and re-run from the cached per-frame likelihoods; the 1-day output is kept at `logs/non_inferiority_blocklen_1day_bug.json` | none. 4-day blocks give slightly wider intervals (upper 95% bound −0.0035…−0.0016 vs −0.0045…−0.0024); every shared condition is still non-inferior at the +1 pp margin |
| D4 | §12 case-study reference budget | §7: an individual reference uses that node's own full reference blocks | The first run of `cases.py` gave the individual reference the **compact** quota (~2,500 frames) instead, making the shared/individual comparison unequal. Corrected to `budget(D, 'all')` and re-run; the unequal-budget log is kept at `logs/cases_equalbudget_bug.log` (it gave K=3 and 0.25% where the corrected run gives K=5 and 0.52%) | the §12 node 7 comparison is reported from the corrected run only |
| D5 | §8 `K_max` secondary | listed as a secondary diagnostic | It **was** run (`kmax_secondary.py`, K_max ∈ {5, 10, 20}). Any statement that it was not run is superseded by this entry | none; the unknown rate is unchanged by the extra regimes |
| D6 | §14.3 cost | produced with the §14 evaluation | Produced later, after the full-NSAD runs, since the profile includes their timings (`manifest_p1.py`) | none |
| D7 | §8/§9 reporting bug | — | The first `gmm_diag.py` run reported the compact runs' reference-frame count and NMI from the wrong selection (`sel` leaked from the fitting loop), printing 501,704 frames and NaN NMI. The **fits themselves were unaffected**; only the printed summary was wrong. Re-run after the fix; the buggy log is kept at `logs/gmm_diag_firstrun_reporting_bug.log` | none |
| D8 | §13 full NSAD validation | "state occupancy, transient vs persistent behaviour, depth, recovery, individual vs group differences per condition" | Extended, at the user's request after the freeze and after §13.1 showed the NSAD unknown channel to be identical to the GMM T0 channel by construction, with **§13.2 a GMM × NSAD quadrant** on the **native** scorer binary (the value before `state = where(unknown, 2, binary)` overwrites it) and **§13.3 scorer attribution**. New choices, none of them pre-registered: the 24 h lead window `LEAD_H`; the Q00 per-frame base-rate control for the "precedes an unknown state" rate; the 3σ split of the §11 subsystem scores; and a second `nsad_full --scorers` pass that records each scorer's ratio to its own regime threshold. The second pass is post-processing of what `FrozenNSAD._infer` already returns, writes to separate files, and is reported only for conditions where it reproduces pass 1 exactly on binary, unknown, state, regime, score, log-likelihood and severity margin (`nsad_pass2_identity_check.csv`) | The hypotheses H1–H6 and their decision rules are untouched: §13.2–13.3 answer no pre-registered hypothesis and are reported as exploratory observation, with the unit mismatch between episode-level rates and the frame-level control stated. No claim of fault detection, prediction or causality is made |
| D9 | §15 integrity tests | seven tests listed | Six more were appended to `test_m100_phase1.py` after the freeze, covering plan sections that had no test: §5.2 (`test_guard_exceeds_the_longest_scorer_lookback`), §5 (`test_no_evaluation_frame_is_ever_used_to_estimate_anything`), §9 (`test_t0_is_in_sample_and_t1_is_out_of_sample`, `test_thresholds_do_not_depend_on_evaluation_period_labels`) and §10 (`test_lono_fold_excludes_the_target_node_entirely`, `test_lono_few_shot_window_is_reference_period_only_and_in_time_order`). One of them, the threshold-label test, is weaker than its first draft claimed and says so in its own docstring: labels **do** enter legitimately through the §5.3 normal-candidate definition in the reference and calibration periods, so the testable claim is the narrower one that permuting every **evaluation-period** label leaves T0 and T1 bit-identical. It passes trivially today because no fitting code reads the evaluation period at all, and is kept as the regression guard that fails the day one does | none. All 14 tests pass; no test changed a result, and no result was obtained by changing a test |
| D10 | §13 full NSAD validation | — | A further post-freeze exploratory addition at the user's request, **§13.6 co-firing and transition structure** (`cofire.py`). It reads only the pass 2 `--scorers` caches of D8 and changes no frozen core, model or threshold. It reports, per condition and per unknown channel and separately for all frames, Q01 and Q11: scorer base rates, the conditional co-firing matrix, joint and lift and Jaccard matrices, the distribution of simultaneous firing counts and the occupancy of the 64 firing bit patterns; 64×64 transition counts and conditional probabilities at lags of 15 min, 30 min, 1, 3, 6 and 12 h, with and without self-transitions, plus dwell time, 24 h revisit rate, frequent 2- and 3-step paths, excursions from the no-firing state, and a 128-state view with unknown as bit 6; and the net transition flux J_ab = π_a T_ab − π_b T_ba against two surrogates of 20 draws each (a time permutation that preserves occupancy and base rates exactly, and a per-scorer circular shift that preserves each base rate and autocorrelation). Choices not pre-registered: the frozen bit order, the lag set, the 20-draw surrogate count, the `MIN_PATH = 20` floor for listing a path, and the 24 h revisit window | none. §13.6 answers no pre-registered hypothesis and enters no H1–H6 decision. It makes no claim of fault prediction; the write-up states that an asymmetric observed transition is a property of the measurement sequence under frozen thresholds and not physical causality or irreversibility, that dwell time is not response or recovery time, and that the one-sided *p* of 0.048 is the resolution limit of 20 draws rather than an estimate |
| D11 | §13 full NSAD validation | — | Two further post-freeze exploratory additions at the user's request, both on the same pass 2 caches with no frozen core, model or threshold changed. **§13.7** reads §13.6's dominant flux triangle at the level of individual runs (which of `recon`/`struct` sets first and which clears last, against a 20-draw per-scorer circular-shift control that preserves each base rate and autocorrelation exactly), and measures what the state sequence loses when either member of the redundant pair is removed from the alphabet. It also **corrects §13.6**: the statement that every excursion from the no-firing state returns was an artefact of recording an excursion only once it reached state 0, so excursions cut short by a gap or by a node's record end were dropped and the rate was 1.0 by construction; counted as censored the rate is 97.8–98.6 %. **`test_scorer_identities.py`** adds six implementation checks of identities that follow from the two delay-embedded scorers' own definitions (the window-sum expansion of the structural measurand and its one-in-one-out update, the projector form and sign-invariance of the reconstruction residual, the two-sidedness of the published structural score, and the exact last-affected frame T+W−1 / T+W of a released deformation), verified on real data to machine precision. Choices not pre-registered: the 20-draw control count, and treating a run bounded by a gap as contributing to neither end of the set/clear comparison | none. §13.7 answers no pre-registered hypothesis and enters no H1–H6 decision. The write-up states that the measurement cannot distinguish a property of the object from a property of the instrument, that the control cannot manufacture composite runs and so estimates its null on one to two orders of magnitude fewer runs, and that a projection of the state space lowers total flux by the triangle inequality whatever the axis removed, so the decrease alone is not evidence that the axis was needed. The identity tests are checks of code against derivation and produce no empirical claim |
| D12 | §13.6/§13.7 net transition flux | the flux is `J_ab = π_a T_ab − π_b T_ba`, with π the state occupancy | A reader of the published `cofire.py` reported that this estimator can return a direction opposite to the observed count asymmetry when frames are missing, with the minimal sequence `A _ B A B A` at a lag of one frame: A→B occurs once and B→A twice, yet `J_AB = +0.20`, while `(C − Cᵀ)/C.sum()` over the same effective pairs gives −1/3. **Confirmed** by running the published function on that sequence. The cause is that π is formed over every present frame while `T = C / C.sum(1)` is conditioned on having a valid successor at the lag, so `π_a T_ab = π_a C_ab / tot_a`, which equals `C_ab / C.sum()` only when `π_a = tot_a / Σtot`; an occurrence whose successor falls in a hole or past the end of a node's record is counted in the occupancy but in no row of the count matrix. Writing `r = (occ_a/tot_a)/(occ_b/tot_b)`, then whenever both directions are observed and `r` is defined the published direction is reversed exactly when `(C_ab − C_ba)(r·C_ab − C_ba) < 0`. This condition has **two branches** — `C_ab < C_ba` with `r > C_ba/C_ab > 1`, which is the branch the minimal example illustrates, and `C_ab > C_ba` with `r < C_ba/C_ab < 1` — and a separate tie case `C_ab = C_ba`, where the count asymmetry is zero but `J_pub` is not, so `flux_per_node`, whose only guard is `n_ab == 0 and n_ba == 0`, gives a tied node a direction and scores it as agreement or disagreement. Re-aggregated on the same pass 2 caches with the exit-eligible occupancy `π_a = tot_a/Σtot`, which makes the flux reduce identically to `(C − Cᵀ)/C.sum()` — the same quantity with both factors on one population, not a different quantity. `cofire.py` is **unchanged** and no published value is overwritten: `flux_estimator_check.py` writes seven new `flux_estimator_*.csv`, each row carrying the published figure beside the one it is compared against | The reported directionality stands. Across all 120 published flux views (5 conditions × 2 unknown channels × 2 state views × 6 lags, 22,987 state pairs) **14 pairs reverse, 0.061 %**, and none at the 15-min lag at which the §13.7 triangle is claimed. Every one of the 14 is within **7 counts** of equality, holds at most **0.28 %** of Σ|J| and ranks no higher than **62nd** by |J|; all 14 sit in the `C_ab > C_ba` branch, not the branch of the minimal example. The three triangle edges keep their sign and agree to four significant figures in all 30 condition × channel rows, the triangle states' survival ratio being 0.998–1.002. The ablation retains 35.6–57.0 % of the flux against the published 35.8–58.1 %, and the distinct-transition loss of 34.2–46.4 % does not depend on the estimator at all. Per-node reproducibility changes **shape, not value**: ties were previously given a direction, 142 node-ties over the 100 published rows, in both senses — M1-B `none → recon+struct` was published as 15/15 where the tally is 14 agree, 0 disagree, 1 tied, 1 absent — so each edge is now written out in full, e.g. M1-A `none → struct`, **16 nodes: 13 agree, 0 disagree, 3 tied, 0 absent**, against a published 13/16, and the agreement rate is reported only as agreement *among the nodes whose direction is determined*. That rate rises in 38 of the 100 rows and falls in 4; **this is a change in which nodes are counted, not additional evidence.** One published figure is **narrowly estimator-dependent**: M1-C2 `none ↔ struct` at the 3 h lag, 756 against 749, whose sign the choice of estimator decides. It is not called a statistical tie, because no uncertainty has been assessed for it. The exit-eligible form is **not** a censoring model, and nothing here shows that missingness is state-independent in general: it is state-independent *in this record*. `flux_estimator_state_retention.csv` is the diagnostic that says so — per state, the share of its frames that has a valid successor (rack 0 median 1.000, 5th percentile 0.944 at 15 min and 0.743 at 12 h, and 0 for states occupied once) — and Rack 30 is to be checked against it before its transition structure is read; a large state-dependent bias there calls for a censoring model rather than either form. The §13.7 conclusions, the pulse-test programme and the H1–H6 decisions are unaffected |
| D13 | §13.7 recovery asymmetry, and §A3 of the response-matrix addendum | §13.7 reported *which* of `recon`/`struct` cleared last under a one-step rule, and §A3.1 reported the first pulse run, concluding from a duration-matched comparison that a known released deformation reproduces the §13.7 ordering "at roughly twice the field magnitude" | Two further post-freeze exploratory additions at the user's request, on the same pass 2 caches, with `cofire.py`, the frozen core and every §13 value unchanged. **`dt_rec_field.py`** measures the signed gap Δt_rec = t_struct,off − t_recon,off over 1,271 composite runs (15 of 16 rack-0 nodes; node 19 contributes none) under the **pre-registered A3 termination rule**, so that the bench and the field are now read under one rule, and records the §13.7 legacy one-step rule per run beside it. **`pulse_test.py` gains two passes**: the observed co-firing run duration, on exactly the field's definition, and a threshold sensitivity pass that re-reads all 204 bench runs against each of the 20 production per-regime threshold pairs recovered from the caches as `raw/ratio` — exact, because `ratio = score/threshold` and nothing else in the rule touches the threshold, so a production threshold is applied by rescaling. **§A3.1's duration-matched table is withdrawn and superseded by §A3.2**, for two reasons that are themselves findings: it stratified on the input duration *L*, which is measured here to be almost uninformative about what the instrument shows (at L = 1 the observed co-firing run is already 19–20 frames, at L = 60 it is 17–38), and it compared a bench ratio under the pre-registered rule against a field ratio under the legacy rule. The superseded table is kept in place with the withdrawal stated beside it. Choices not pre-registered: the co-firing duration buckets {1, 2–5, 6–20, >20}, the use of the median per-(condition, regime) threshold, and the T+4W censoring horizon carried over from A3 | The §13.7 ordering stands, and is now also shown to be threshold-robust: structural clears last in a majority in **20 of the 21 threshold sets**, the single exception being M1-C1 regime 3 at the smallest threshold ratio. The legacy rule is reproduced on the runs enumerated here — struct-last/recon-last 97/18, 120/28, 107/40, 159/37, 124/32 against the published 97/18, 120/28, 107/40, 160/37, 125/32, so published ratios 5.39, 4.29, 2.67, 4.32, 3.91 against 5.39, 4.29, 2.68, 4.30, 3.88 — while the `together` count and the run total differ because the two rules define "together" differently (next-state-run against simultaneous clearing); no published §13.7 value changes. What is **new and negative**: the artificial deformation does **not** reproduce the field distribution. The field's modal gap is +1 frame and its median is +1 in all five conditions, but +1 is only **0.345** of runs, **0.447** sit at \|Δt\| ≥ 2, and the per-(condition, node) +1 rate spans 0.00–1.00 with 8 of the 48 cells of ≥ 10 runs inverting. The bench never produces a short co-firing run at all — 5th percentile 17 frames against a field median of 6, so **47 % of field runs have no bench counterpart** — and inside the overlap it produces a positive gap of ≥ 2 frames in 0.032 of runs against the field's 0.392, a factor of 12 (pooled, 0.021 against 0.347). So the bench explains the sign and the modal value and **under**-produces the asymmetry on the shared observable rather than overshooting it. The unexplained remainder is **not** attributed to object-side physical recovery dynamics, and this measurement cannot support that attribution: the bench tests a single clean release on one node, one condition and five shapes, while the field's own re-firing counts (up to 300 per condition) say the field is mostly not in that regime, and a regime change inside a run moves both thresholds with no bench analogue — the sensitivity pass shows the modal gap is threshold-dependent (0.083–0.735) even where the ordering is not. The field **signed** structural z is **not recoverable** from these caches, a cache-design limitation and not a result: `raw` stores \|z\| and the per-regime m, s are not cached, no Phase 1 model was saved. The one exact statement that survives is that a below-mean frame has \|z\| ≤ m/s, so where m/s is below the threshold no below-mean frame can fire — decisive on the bench, m/s = 2.15 against 4.47, undecided in the field until m/s is cached. The over-/under-displacement split is therefore reported as **unmeasured**, and the sign alone would not separate an object-side from an instrument-side cause in any case, since the flat interior of a bench rectangle is below-mean with nothing behind it. No H1–H6 decision, no §13 value, no production default and no frozen definition is touched; `L/W` and the observed co-firing duration are added to the response-characteristic specification as a design output |
| D14 | §16 open-items list of the results write-up | the results document carries its own list of what was not produced, "recorded here for transfer to the plan's append-only §18" | An audit of that list against the filesystem, at the user's request, found **five markers stale** and nothing missing in the other direction. `computational_profile.csv`, `run_manifest.json` and `fig14_computational_cost.png` all exist and were produced with the §13 runs, so §14.3's "Not produced yet" and item 7 were wrong; §14.3 now reports the profile (shared against individual is a **fitting** cost — M1-I fits 16 models in 3,379 s against 149–329 s for one shared model — and not an inference cost, since every condition scores the same 199,043 frames). The K_max 10/20 secondary run of §8 **was** carried out (`kmax_secondary.csv`, already recorded as D5) and is now reported: two conditions settle at K = 11 below a cap of 20, the unknown rate is insensitive to K across all twelve runs (mean 0.0038–0.0058), and NMI between regime and node identity rises monotonically with K (0.11–0.53 at K = 5 to 0.25–0.80 at K = 20). The §11 per-node individual-history subsystem GMMs **were** fitted for all 16 nodes × 10 subsystems (`subsystem_individual_vs_shared.csv`, 160 rows), not for node 7's cooling alone. The §12 node 2 marker was too strong: `power_off_recovery.csv` holds all 275 power-off episodes with power, cooling, thermal, missingness and structural-against-Nagios recovery per episode, 20 of them node 2's. The §15 test count was stale at 8 against an actual 14, plus 6 scorer-identity tests. Every stale marker is **corrected in place with its old wording quoted**, not deleted. One new cosmetic defect was found and is left unpatched: `plots_p1.fig14_cost` guards on a `model_bytes` column the profile does not have (it records `bytes_per_node`), so that figure's right-hand panel is blank; the figure is left exactly as it was produced | No value changes and no new interpretation. The two newly-reported files are **published, not read**: no individual-against-shared subsystem conclusion and no reading of the power-off episode table is drawn, and both are listed as outstanding work rather than as results. The §8/§9 published figures stand at K_max = 5. What this entry is really recording is that an open-items list went stale in the direction that flatters the work — it under-reported what had been produced — and that the list is not self-maintaining |
| D15 | §A4–§A6 of the response-matrix addendum | §A4 named four kinds of redundancy and a design rule; §A5 listed candidate quantities for mechanical work; §A6 listed six items of work | Three documentation-only additions at the user's request, after §A3.2 and **before** any new deformation is chosen. No code, no cache, no value and no frozen definition is touched. **§A4.1** fixes seven open research questions in writing: Q1 separates four quantities all called "memory" (the mathematical bound, which is an identity; the statistical calibration; the decisional memory of the termination rule; and the object's own history dependence, which is **not measured and not claimed**) and states explicitly that **the mathematical memory identity is maintained but is not an upper bound on Δt_rec** — the field reaches 48 frames against W = 20 and that is not a violation, because the identity says when a *score* stops changing and not when a *ratio* returns below 1 and stays there; Q2 separates sensitivity to a fixed threshold *level*, which §A3.2 measured, from a regime or threshold *switch inside a run*, which has no bench analogue; Q3 names staged release, repeated pulses and near-threshold deformations as the next calibration candidates; Q4 asks what input produces a short co-firing run, since the bench's 5th percentile is 17 frames and 47 % of field runs are shorter; Q5 requires re-firing, cycles and net flux to be compared, not only the recovery order, on the shared observable under one termination rule and with the exit-eligible estimator of D12 on both sides; Q6 fixes the next design **before** comparison, so that no shape or amplitude is chosen because it matches the field Δt histogram; Q7 asks future caches to carry the signed structural z or the per-regime m, s, in a new pass writing new files, with **the frozen engine unmodified and no existing cache overwritten**. **§A4.2** records as a methodological result that the comparison quantity and the termination rule are part of a reproduction claim, keeping the full correction history. **§A5.1** drafts the hardware calibration and validation plan: the ground-truth recovery must come from a channel NSAD does not read; the first experiment places one physical event at several L/W by changing the sampling rate alone, since the mechanism is then identical by construction; the four design steps are ordered instrument response, statistical calibration, decisional memory and only last the object's history dependence; and the useful claim is given a falsification condition written before the data exists | No empirical claim. §A3.1's duration-matched conclusion stays withdrawn (D13) and both the superseded table and the account of why it was wrong are kept in place rather than deleted — at the user's instruction, on the ground that the reversal of the interpretation by unifying the comparison quantity and the termination rule is itself the methodological finding. **No claim about any real machine is added and no mechanical data has been examined.** The constraint that the part of the field distribution the instrument does not reproduce is **not** attributed to object-side physical recovery dynamics is restated as outliving all seven questions. No H1–H6 decision, no §13 value, no production default and no frozen definition is affected |
| D16 | §A4.1 Q4 of the response-matrix addendum | Q4 asked what input produces a **short** co-firing run, the bench having produced none below 17 frames while 47 % of field runs are shorter; §A4.1 listed near-threshold amplitude, a mid-run threshold switch and a low-in-subspace direction as candidates to try | At the user's request, Q4 was approached **analytically instead of by widening the amplitude grid**: `tests/m100/phase1/firing_boundary.py`, a bench study that fits nothing, touches no frozen core, reads and writes no existing cache, and is not used to select anything on Rack 30. Holding the normalization, the basis, the calibration constants and the thresholds fixed, both delay-embedded measurands are **exactly quadratic in the deformation amplitude** — `D_S(t;a)² = A a² + 2Ba + C` with `A = Σ‖e_s‖²`, `B = Σ⟨d_s,e_s⟩`, `C = D_S(t;0)²`, and `D_R(t;a)² = P a² + 2Qa + R` with `P = ‖(I−P_r)η_t‖²`, `Q = ⟨(I−P_r)(z_t−μ), (I−P_r)η_t⟩`, `R = D_R(t;0)²` — so the firing boundaries are the roots of two quadratics per frame and the amplitude axis is **partitioned exactly rather than searched**. Both identities checked against the shipped implementation over 850 (shape, duration, direction, amplitude, frame) combinations: maximum relative error 6.1e−16 (structural) and 5.4e−16 (reconstruction), and both are now permanent tests. The two rules are different shapes, read off the code: reconstruction returns `D_R` uncentred and is **one-sided**; structural returns `|(D_S−m)/s|` and is **two-sided**, so it has an upper branch outside the roots of `C − U²` with `U = m + s·thr`, and a lower branch between the roots of `C − L²` with `L = m − s·thr`. **Squaring introduces no spurious roots precisely because `D_S ≥ 0` and `U > 0`, and for the lower branch only when `L ≥ 0`** — and on this calibration `L = −11.78 < 0`, so the module solves that quadratic not at all. Negative amplitudes are kept throughout: `−a·h` is the same shape in the opposite direction, and half the widest short-run intervals found sit at `a ≈ −340`. Choices not pre-registered: the amplitude span `|a| ≤ 512`, the 992 verification midpoints, the ±1 % / ±10 % perturbation used as the stability measure, and the short-run buckets 1–5 frames | **Q4-A.** 5,038 amplitude intervals over 34 (shape, duration, direction) cells, 3,310 of them with a co-firing run; the predicted bit sequence is identical to the measured one at **992 of 992** representative midpoints with **0** bit mismatches over the whole horizon, and the predicted co-firing duration matches at 992 of 992. Two results fall out that no sweep would have given. First, **the structural lower branch is empty at every amplitude, shape and direction** on this calibration, because `m/s = 2.1485 < thr_S = 4.4694`: §A3.1's "all 88 structural tails lay above the calibration mean" is therefore not an empirical regularity but a consequence, and it is a property of the **calibration** and not of the scorer — the test asserts the equivalence and skips, rather than passes, where the branch is reachable. Second, **the structural leading coefficient `A_t` cannot depend on the deformation direction** (measured: |in − out| ≤ 4e−16) while reconstruction's `P_t` does strongly (20.0 against 2.58 for a rectangle of L = W, a factor of 7.8), so direction and amplitude are genuinely separate knobs and only reconstruction's boundary moves when the direction turns. **Q4-B.** A co-firing run of 1–5 frames **is** constructible in a fixed regime with a single pulse — all five durations, both directions, 17 of 34 cells, 973 intervals — so §A3.2's failure to produce any run under 17 frames was a property of the amplitude grid tried and not of the instrument. But the amplitude set that does it is a knife edge: **12 of 973 intervals (1.2 %) survive a ±1 % amplitude perturbation and none of 973 survives ±10 %**, and a genuinely short *whole* response is never wider than 0.269 in amplitude (under 1 % relative) in any cell. The wide intervals all belong to a second, different mechanism — a short **first** episode of a fragmented response (`3\|56`), all in one configuration (`reversed`, L = 60 > W, \|a\| ≈ 320–365, `struct_refires = 1`, path `0→1→3→2`, Δt = +1) — where the structural bit drops out briefly and re-fires. **Constructibility is not frequency of occurrence**, no inference about the field's 594 short runs is drawn, and nothing was fitted to the field histogram (Q4.1's Q6). The one lead the geometry does supply for Q4-C, derived without any fitting, is that **re-firing** is the mechanism that produced short co-firing runs over amplitude intervals two orders of magnitude wider than anything else — and re-firing is what the field has most of. Q4-C is **not started**, and this fixed-threshold analysis is kept separate from any regime-switching analysis. No H1–H6 decision, no §13 value, no production default, no frozen definition, no existing cache and no Rack 30 selection is affected |
| D17 | §A4.3 and §A5.1 of the response-matrix addendum | §A4.3 reported the Q4-A/Q4-B analysis and concluded, from the direction-independence of the structural leading coefficient `A_t`, that turning the deformation direction "moves the reconstruction boundary and leaves the structural one where it was"; §A5.1 described the hardware sampling-rate experiment as two series, saying of series B that `L/W` moves while the physical memory does not | At the user's request, Q4-A and Q4-B are **closed** and the bench is **not widened further**; Q4-C (near-threshold deformations, a mid-run threshold switch, a direction change, then staged release and repeated pulses) is kept as an **unexecuted open research question**. Four results are preserved in a new **§A4.4**, none of which needed a new experiment, and **two of them correct statements the previous revision made**. (1) The amplitude symmetrization identities `[D_S(t;a,u)² + D_S(t;−a,u)²]/2 = A_t a² + C_t` and `D_S(t;a,u)² − D_S(t;−a,u)² = 4a B_t(u)` are recorded and verified against the implementation over three shapes, both directions, three amplitudes and every seventh frame: maximum relative error 4.9e−16 and 1.4e−11 (the second larger only because `4aB_t` passes through zero). The symmetrized part carries `A_t`, `C_t` and cannot see the direction; the antisymmetrized part is **all** of the direction dependence and all of the dependence on the sign of the amplitude. **Correction:** since the critical amplitudes are `(−B_t ± √(B_t² − A_t(C_t−U²)))/A_t` and `B_t` is direction-dependent, the structural firing boundary is **not** direction-free — measured, the smallest positive upper-branch critical amplitude shifts 0.33 % (rectangle, L = W) and 0.41 % (`reversed`, L = 60) between the two extreme directions, and the largest matched-root displacement is **4.14 amplitude units**, which is one to two orders of magnitude more than the Q4-B short-run interval widths (median 0.01–0.02, maximum 0.269). The knife-edge amplitudes are therefore not merely narrow, they are not in the same place for two directions, and a response-characteristic table must index the structural boundary by (shape, L/W, direction). (2) **κ = m/(s·thr_S)** is recorded as the dimensionless calibration quantity that decides which structural branches exist: κ < 1 ⟺ the lower branch is empty at every amplitude, shape and direction; κ = 1 is the zero-displacement boundary condition `D_S = 0`, a perfectly frozen window; κ > 1 makes an abnormally quiet window fire. On this reference series κ = 0.4807. κ is a property of the **calibration**, not of the scorer or the object, and is to be recorded per condition, per regime, per node and per derived hardware series; caching κ alone would settle which branches exist in the field, though not which branch a given frame is on. (3) **Correction:** in hardware series B, holding the physical window `W·Δt` fixed for one physical event also fixes `L/W = L_phys/W_phys`, up to the rounding of `L` to an integer number of samples — the previous revision said `L/W` moves in B, which is backwards. A varies the time ratio of the phenomenon to the memory; B varies the discretization resolution **at a fixed time ratio**, and is therefore the control for A. The residual discretization error is to be reported per derived series. (4) An **event-management design principle**: an independent short co-firing response and a short first episode of a long response fragmented by re-firing are mechanically different objects that the field's maximal-interval convention cannot distinguish, and in §A4.3 the amplitude intervals producing them differ by two orders of magnitude (0.269 against 17.43). Any event or excursion management on these scorers must record, per composite run, the number of co-firing episodes in the enclosing response, the total co-firing frames and each scorer's re-firing count. Three further permanent tests added (12 in `test_scorer_identities.py`) | Documentation and tests only; no code path, no cache, no value, no production default and no frozen definition changed. The two corrections are made **in place with the old wording quoted**, consistent with D13's treatment of §A3.1. Item 4 is a statement about **how to count**, not about which of the two objects the field contains. No H1–H6 decision is touched, Q4-C is not executed, and none of this is used to select anything on Rack 30 |
