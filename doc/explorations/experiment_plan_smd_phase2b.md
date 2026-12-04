# SMD Phase 2B — Group-Shared Normal Structure (plan, frozen before results)

**Status: exploratory, retrospective normal-reference coverage experiment;
NOT the official SMD benchmark.** Official test labels select the label-0
reference blocks (inherited unchanged from Phase 2A) and define the
evaluation region. Disclosed in every Phase 2B output.

Start state: branch `claude/nifty-darwin-88b8ke`, HEAD
`dfc44e15d7fd9faa12fd3903ba4175ec64c757a1`, clean working tree. Phase 1 and
Phase 2A code, plans, results and logs are not modified. Phase 2B lives in
`tests/smd/phase2b/`, `results/smd_phase2b/`, `doc/figures/smd_phase2b/`.
Amendments go to §13 (append-only).

**Phase 2A results are known** when this plan is written
([`smd_phase2a_results.md`](smd_phase2a_results.md)):
- Unknown FAR (State-2 rate on eval-normal frames), median over 28
  machines: 25.7% → 1.6% (A1).
- A2: 2.2%.
- Channel B AUROC: 0.884 (A1).
- C events: 312 → 318.
- H2 (Phase 2A) failed on channel A.
- Absorption was partial.
- GMM likelihood-only gains as much as NSAD.

Phase 2B results are not known.

> Question: Can multiple servers share a common normal-structure model
> without losing anomaly discrimination or practical alarm calibration?
> How much normality can be shared across machines, and what is the cost
> of sharing it?

## 1. Groups and channel compatibility (label-free audit, done before freezing)

Groups by official machine ID: G1 = machine-1-1…1-8 (8), G2 =
machine-2-1…2-9 (9), G3 = machine-3-1…3-11 (11). No assumption that a group
shares hardware, service or workload.

Public information (OmniAnomaly README @ 7fb0e0a): 28 machines, 3 entity
groups, 38 dims; **no channel names, units or scaling procedure are
published**. Channels are `ch00…ch37`; no meaning is inferred.

Audit (`tests/smd/phase2b/channel_audit.py`, values only):

**Publisher scaling is per machine and per channel.**
- Over train∪test, every non-constant channel of every machine has a
  minimum of exactly 0.
- On 29–36 of 38 channels per machine, the maximum is exactly 1.
- No test value exceeds 1.

This is consistent with min–max scaling per machine over train∪test, done
by the publisher. Two consequences:
- Values are machine-relative. Equal values on two machines do not mean
  equal physical load.
- The publisher's scaling used test-period extremes. This is a property of
  the dataset that affects every method alike.

**Channel layout looks comparable, but correlation structure is not
group-specific.**
- The pattern of train-constant channels overlaps more within a group
  (median Jaccard 0.75) than across groups (0.625).
- The correlation structure is barely more similar within groups than
  across them: median mean |Δcorr| is 0.236 within vs 0.246 across.

**Machine offsets dominate.** On most channels the spread of machine means
exceeds the median within-machine SD. The median between/within ratio is
1.22 (G1), 1.42 (G2) and 1.73 (G3).

Expectation stated before the run, not a hypothesis: a shared GMM may
represent machines as separate components inside one model.

## 2. Reference sets (`tests/smd/phase2b/groups.py`)

Phase 2A's per-machine reference pool is reused unchanged: train chunks
and test label-0 chunks, with the 50-frame anomaly margin and the 50-frame
guard. The common evaluation set is reused unchanged: 149,696 eval-normal
frames and 29,444 anomaly frames, covering 327 events. No evaluation frame
enters any reference. "Synthetic reference dataset" means only the union of
measured blocks: nothing is generated, interpolated or noised.

**B1 — group-pooled full reference.** Per group, the union of every member
machine's Phase 2A A1 pieces: G1 323,968 frames, G2 380,215, G3 501,348.

**B2 — group-pooled compact reference.**
- **Group budget** = median of the members' Phase 2A A2 sizes (= median
  official-train length): G1 23,700, G2 23,696, G3 28,695.
- **Quota** = budget split equally over machines (± 1 frame): 2,962–2,963
  for G1, 2,632–2,633 for G2, 2,608–2,609 for G3.
- **Per machine**, drawn from its own pool in time order (train chunks
  first, then test chunks), with chunk length 1,000 as in Phase 2A:
  - Use q = ceil(quota / 1000) strata, split by `np.array_split`, and draw
    one chunk per stratum with `default_rng(20261209 + machine_index)`.
  - Take the drawn chunks in time order and truncate the last one at its
    tail to meet the quota.
  - If the drawn chunks fall short of the quota, take further chunks from
    a permutation of the rest of the pool drawn with the same generator.
- The machines' shares of the group are therefore equal (`machine_reference_balance.csv`).

**Provenance.** `group_reference_manifest.csv` records group_id,
machine_id, source, original_start/end, length, original_frame_indices,
split_role and reference_condition for every piece.

**No artificial transitions.**
- Each piece is a separate block. Pieces of different machines are never
  joined, and pieces of the same machine are joined only if contiguous in
  their source.
- The Phase 2A block-aware fit is used: order-independent steps run on the
  pooled frames (normalization, GMM + BIC, kernel, floor), and time-dependent
  calibration runs inside each block. No lookback crosses a block or a
  machine boundary.

## 3. Conditions and frozen detector

- **B0 (individual control):** Phase 2A A1 (primary control) and A2
  (secondary) predictions reused, from 28 models.
- **B1:** one model per group (3 models) on the B1 reference.
- **B2:** one model per group (3 models) on the B2 reference.
- **B3 (secondary):** asset commissioning on top of B2 (and B1 if it
  completes), see §7.

**Shared within a group:** normalization statistics, GMM / regimes, scorer
calibration, per-regime thresholds, combined τ, unknown floor and
severity IQR. There is no per-machine refit, recalibration or threshold.

**Per machine at inference:** only the causal buffer. It holds the
machine's last 1,000 official-train frames, normalized with the shared
statistics, followed by its test frames. Every machine of a group loads
the same serialized artifact. Its canonical parameter fingerprint is
checked before and after prediction.

**Detector:** the Phase 1/2A frozen configuration, unchanged. K = auto,
K_max = 5, BIC, the six scorers, trimmed_percentile p99 with trim 0.01,
calibrate_combined, unknown_ll_percentile 0.5, random_state 0, z-normalization
with sd + 1e-10, no guardrails.

**Forbidden:** K_max changes, scorer changes, per-machine thresholds,
re-selecting blocks, label-based tuning, production-default changes,
rolling adaptation and new IF–THEN rules.

### 3.1 Computation for B1 (assessed before the run)

Measured single-thread throughput of the frozen polynomial kernel is
≈ 18.5 M kernel elements/s, dominated by `** 3`. The original per-frame
kernel distance costs 33 ms at n = 501k.

**Original path at G3 (n = 501k):**
- Reconstruction calibration builds Z of n × 760 (3.0 GB per copy, several
  copies, plus the SVD), an estimated 9–12 GB peak.
- The kernel takes ≈ 13 h single-thread.
- Three groups cannot run side by side on a 15 GB / 4-core host.

**B1 therefore uses two implementation-only, mathematically equivalent
reformulations** (`tests/smd/phase2b/group_nsad.py`):
1. **Batched kernel distances.** The element-wise kernel is identical; only
   the summation order changes. The Gram mean uses symmetric blocks. The
   reference-frame distances are reused as their clean scores, which are
   the same values the original computes twice.
2. **Blockwise reconstruction calibration.** The mean and the top-k
   subspace come from the accumulated 760 × 760 covariance via `eigh`, and
   residuals are computed in chunks. Delay windows stay inside blocks.

Both are tested against the unmodified Phase 2A path on a 4-block,
2-machine reference: max relative difference ≤ 1e-14 on thresholds/τ and
on inference scores, with identical states (`test_b1_reformulation_equivalent`).
B2 uses the unmodified Phase 2A path, so its compute is comparable with B0.

**Estimates for B1 with the reformulation:**

| group | kernel fit | other fit | inference total | serialized model | peak RAM |
|---|---|---|---|---|---|
| G1 | ≈ 2.4 h | ≈ 14 min | ≈ 1.0 h | ≈ 100 MB | ≈ 2–3 GB |
| G2 | ≈ 3.3 h | ≈ 17 min | ≈ 1.3 h | ≈ 116 MB | ≈ 2–3 GB |
| G3 | ≈ 5.6 h | ≈ 22 min | ≈ 2.2 h | ≈ 153 MB | ≈ 2–3 GB |

The serialized model size is dominated by the kernel's stored reference,
n × 38 × 8 bytes. If B1 does not finish, it is reported as not completed,
with its logs. The reference is never reduced and still called B1.

**Order:** smoke (B2 G3 → machine-3-4); B2 for all groups and machines;
B1 for all three groups side by side, each machine's inference starting
as soon as its group model is fitted. A B0 size probe on a spare core
refits Phase 2A A2 for the 28 machines (fit only). It measures serialized
model sizes and checks that the fitted summaries reproduce the saved Phase
2A A2 fits.

## 4. Evaluation (`tests/smd/phase2b/evaluate_phase2b.py`)

The Phase 2A evaluation functions (`tests/smd/phase2a/evaluate_phase2a.py:
metrics_for, channel_arrays`) are applied to the same evaluation set.

**Channels:** A binary, B unknown with severity margin, C State≠0, D State 1
exclusive.

**Metrics:**
- AUROC (A, B) and AUPRC.
- P, R, F1 and MCC (raw, point-wise on evaluation frames).
- Unknown FAR (State-2 eval-normal rate) and FA per 10k eval-normal frames.
- Event detection rate, delay and in-event occupancy.
- FA episodes and severity margin medians.
- Equal-FAR diagnostic.

Results are reported as 28-machine macro means, medians, IQR, worst case,
micro (pooled) values, and per group and per machine.

**Paired comparisons:**
- Δ = condition − control, by machine.
- 95% CI from a bootstrap over machines: B = 2000, seed 20261210.
- Reported over all 28 machines, per group (n = 8/9/11, CIs wide), and by
  Phase 1 flooded / non-flooded.
- Comparisons: B1−A1, B2−A1 (primary), B2−A2, B1−A2, and B2−B1.

Axes are never merged into a single score.

## 5. Hypotheses and fixed decision rules

**H1 — shared normality.** Judged separately for B1 and B2 against A1.
Supported only if all three hold:
- (i) Channel B AUROC: CI lower bound of the median Δ ≥ −0.02.
- (ii) C newly undetected events (detected under A1, not under B) ≤ 6.
- (iii) Unknown FAR, with the practical tolerance fixed here:
  - CI upper bound of the median Δ in State-2 eval-normal rate ≤ +0.010
    (1 percentage point), **and**
  - machines with State-2 eval-normal rate ≥ 5% ≤ A1's count + 2 (A1 has
    2, so ≤ 4).

Channel A is reported independently: median ΔAUROC with its CI, read
against the same −0.02 margin. It is not part of the decision. FA/10k for
A and C are reported with their CIs.

**H2 — compact shared model.** B2 vs B1, using the same three criteria with
B1 as the control. If B1 does not complete, H2 is "not decidable". B2 vs A1
(H1) and B2 vs A2 are still reported.

**H3 — individual differences.** Per machine and condition, the machine is
**harmed by sharing** if any of these holds:
- its State-2 eval-normal rate rises by ≥ 0.05 (absolute) vs A1;
- its channel B AUROC drops by ≥ 0.05;
- it has ≥ 1 C newly undetected event.

All harmed machines and the worst case are listed. "Observed" if ≥ 1
machine is harmed. Averages alone never establish that sharing works.

**H4 — normal-support absorption.** Each event is flagged vs A1 if any of
these holds:
- (a) newly undetected by C or B;
- (b) its median in-event margin goes from > 0 to ≤ 0;
- (c) most of its frames are State 2 under A1 and most are State 0 under B;
- (d) its C occupancy drops by ≥ 0.5.

For each flagged event (`cross_machine_absorption_audit.csv`):
- The event's majority regime under B, that regime's reference composition
  by machine, and the own-machine share of it.
- Mean regime responsibility and median ll.
- For every in-event frame, its nearest reference frame in the shared
  normalized space, giving the fraction whose nearest neighbour belongs to
  another machine.
- The ratio of nearest-distance to the own-machine reference vs
  nearest-distance to other machines.

A flagged event is a **cross-machine absorption candidate** if more than
half of its frames have another machine's frame as nearest reference
neighbour. Candidates are counted and listed. This is descriptive and is
never used to tune anything.

**Regime × machine** (`regime_machine_composition.csv`):
- A contingency table of reference frames by regime and machine per group
  model.
- H(machine), H(machine | regime) and normalized MI = 1 − H(machine |
  regime)/H(machine).
- Per regime: effective machines exp(H(machine | regime)) and the dominant
  machine share.

Each regime is labelled with a fixed rule:
- **shared:** effective ≥ 2 and dominant share < 0.5;
- **machine-specific:** dominant share ≥ 0.8;
- **mixed:** otherwise.

The same table is also produced for eval-normal test frames.

**H5 — deployment economy.** Descriptive (`computational_profile.csv`):
- Number of models, and total, per-model and per-machine-amortized fit
  wall/CPU time.
- Inference frames/s.
- Peak RAM for fit, for inference, and after loading the artifact only.
- Serialized size per model, and in total for two deployments: a shared
  model loaded once per group, or replicated to each machine.
- Per-machine runtime state (1,000 × 38 float64 = 304 kB buffer; the
  scorers keep no other state between frames).

B0 sizes come from the A2 size probe (measured). A1 sizes are derived from
a linear size-vs-frames fit over all measured artifacts and labelled as
derived.

## 6. Baselines (`tests/smd/phase2b/baselines_phase2b.py`)

These are the Phase 2A baseline configurations, each fitted once per group
on the group reference: robust Z, Hotelling T², PCA-SPE, Isolation Forest
(n = 100, seed 0) and GMM likelihood-only (the group NSAD GMM's −ll).
- Each is z-normalized with group statistics.
- The threshold is the 99th percentile of its in-sample group reference
  score.
- The same fitted object scores every machine of the group.

Controls are the Phase 2A A1/A2 baseline rows. GMM likelihood-only is the
mandatory comparison. NSAD superiority is not assumed; if a GMM alone
suffices, that is reported as a result.

## 7. B3 — commissioning (secondary)

This uses `lambda3_detector/regime/commissioning.commission_unit`
unchanged.
- **reference_ll:** the shared model's in-sample reference log-likelihoods.
- **commissioning_ll:** the machine's **official-train** frames scored by
  the shared GMM. Train is unlabelled, and SMD treats it as normal; no test
  frame is used.
- **Margin:** the healthy-admission margin
  `alarm_margin(test_ll, shared ll_floor)`, with admission failure when the
  margin is > 0.

What is evaluated:
- The eval-normal "not admitted" rate vs the uncommissioned shared State-2
  rate and vs A1. This is the role commissioning is validated for.
- The anomaly side is **descriptive only** (AUROC of the commissioned
  margin, events with margin > 0), labelled as *not a failure alarm*. This
  follows the role boundary in `commissioning.py` and README Pillar 3.

`severity_margin` is not modified, and B3 is never merged with B1/B2
numbers.

## 8. Cross-checks reported but not decision rules

- Shared vs individual severity scale: the ratio of ll_clean_iqr.
- Each machine's mean |z| under group normalization (machine offset).
- Group-level aggregates.

## 9. Integrity tests (`tests/smd/phase2b/test_phase2b_integrity.py`)

- The evaluation set is identical to Phase 2A (per machine and in total).
- Every reference piece lies inside its own machine's pool: test pieces
  have role `test_ref` only and no label-1 frame.
- No machine outside the group is in a group reference.
- B1 equals the union of A1 per machine. B2 meets the budget, with quotas
  within ± 1 frame.
- One block per piece, and delay windows stay inside blocks.
- The B1 reformulations are equivalent to the Phase 2A path.
- Shared inference is order-independent across machine streams, and the
  parameter fingerprint is unchanged by inference.
- Fit, inference and selection code do not access labels.
- After the run, every machine of a group used the identical artifact,
  unchanged.
- The Phase 1 and Phase 2A regression tests are re-run.

## 10. Outputs

In `results/smd_phase2b/`:
- Audits: channel_compatibility_audit.csv, machine_scaling_audit.csv,
  machine_pair_similarity.csv.
- Manifests: group_reference_manifest.csv, machine_reference_balance.csv,
  split_audit.csv, group_model_manifest.json, run_manifest.json.
- Metrics: machine_metrics.csv, group_metrics.csv, paired_comparison.csv.
- Audits of the results: regime_machine_composition.csv,
  cross_machine_absorption_audit.csv.
- Comparisons and profiles: baseline_comparison.csv,
  computational_profile.csv, commissioning_b3.csv.
- per_machine/ and models/ (gitignored).

Figures 1–9 go in `doc/figures/smd_phase2b/`. The report is
`doc/explorations/smd_phase2b_results.md`.

## 11. Not claimed

- Official-benchmark performance or SOTA.
- Unseen-machine generalization: each evaluated machine's own blocks are
  in the group reference, and leave-one-machine-out is a later phase.
- Online regime acquisition, failure prediction, root cause, physical
  severity, or production readiness.

## 12. Limitations declared up front

- Retrospective label use.
- Label-0 is "not annotated", not verified normal.
- Values are scaled per machine by the publisher (§1).
- Groups have only 8, 9 and 11 machines, so per-group CIs are wide.
- B1 uses equivalent reformulations, so B1 fit time is not directly
  comparable with the original-path B0/B2 fit times. Both are reported.

## 13. Amendments (append-only)

- **A1 (2026-12-04, after B2 results were seen; user instruction).** B1 was
  **interrupted for a research-priority change, not failed**. It had run
  for ≈ 14.5 min of the estimated 6–7 h. The three group fits were in
  progress, with no artifact and no error. No B1 inference had run.
  Details: `results/smd_phase2b/logs/B1_interruption.json`. B1 code, plan
  and logs are kept. Resuming B1 will be decided after the Phase 2B-K
  diagnostic (`experiment_plan_smd_phase2b_k.md`). Until then, H2 (B2 vs
  B1) is "not decidable", and B2 results are unchanged.
