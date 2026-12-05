# SMD Phase 2A — Normal Structure Coverage Experiment: results

Plan: [`experiment_plan_smd_phase2a.md`](experiment_plan_smd_phase2a.md)
(freeze `04a0dde`, evaluation-code freeze `091614d`, amendment A1 =
operational ladder relaunch, no design change). Machine-readable outputs:
`results/smd_phase2a/`. Figures: `doc/figures/smd_phase2a/`. Inputs from
Phase 1: [`smd_phase1_results.md`](smd_phase1_results.md),
[`smd_label_disagreement_audit.md`](smd_label_disagreement_audit.md).

> **Disclosure — this is not the official SMD benchmark.** It is a
> retrospective normal-reference coverage experiment. Official test labels
> were used to (i) select label-0 test blocks as normal reference
> candidates and (ii) define the evaluation region. No label was used to
> tune any detector setting; the detector is the Phase 1 frozen
> configuration throughout. Numbers here must not be compared with
> official-protocol SMD results, including Phase 1's own.

> Central question: Does expanding the coverage of normal reference
> structures improve anomaly detection without modifying the detector
> itself?

**Short answer.** Yes for false alarms on the flooded machines, mostly yes
for the anomaly side, and not in a way that is specific to NSAD.

- Adding test-period normal blocks (A1) collapses the unknown-State
  flooding. The median State-2 rate on eval-normal frames falls from 25.7%
  to 1.6%. In the Phase 1 flooded group it falls from 42.0% to 1.7%: all
  19 machines improve, and 17 of 19 are no longer flooded.
- The same-size, time-spread reference (A2) does almost as well (2.2%).
  Coverage of the test period, not quantity, does the work.
- The anomaly-side ranking from the severity margin (channel B) improves:
  ΔAUROC +0.023, CI [+0.006, +0.039]. The pre-registered non-inferiority
  test (H2) is nevertheless **not supported**. Channel A's (combined score)
  ΔAUROC CI lower bound is −0.047, which misses the −0.02 margin.
  Absorption is real but partial: in-event State≠0 occupancy on flooded
  machines falls from 0.87 to 0.75.
- The detection event count under C rises from 312 to 318 (8 gained,
  2 lost).
- The same coverage gain is obtained by the plain GMM likelihood
  baseline and by PCA-SPE. At A1, GMM-likelihood-only at its own 99th
  percentile (F1 0.62, FA 245/10k) is at least as good as any NSAD channel
  (best: B, F1 0.51, FA 161/10k). Phase 1's diagnosis is confirmed:
  flooding was a reference-coverage failure, not a detector defect. But
  NSAD's extra machinery does not add measurable value on top of covered
  normal structure in this experiment.
- On the 9 non-flooded machines, A1 does not help and channel A's FA
  rises: median 496 → 872/10k, Δ CI [+6, +487].

## 0. Execution record

- Branch `claude/nifty-darwin-88b8ke`. Start HEAD `7ff12ad`. Plan freeze
  `04a0dde`, evaluation-code freeze `091614d` (both before any A1/A2
  result beyond the machine-3-4 smoke fit, whose metrics were not
  computed).
- Integrity tests `tests/smd/phase2a/test_phase2a_integrity.py` 8/8 pass;
  Phase 1 regression (`tests/smd/test_smd_leakage.py`, `tests/core`) 48/48
  pass (`results/smd_phase2a/logs/phase1_regression_tests.log`).
- Evaluation set (`split_audit.csv`): 149,696 eval-normal frames
  (evaluation chunks + 50-frame anomaly margins) + 29,444 anomaly frames
  (all 327 events), identical for every condition. A1 reference total
  1,205,531 frames (official train 708,405 + test reference blocks).
  The distance from every event to the nearest A1 test-reference frame is
  ≥ 101 frames (margin 50 + guard 50), checked per event in
  `anomaly_absorption_audit.csv`.
- Runs: A1 and A2, 28 machines each, 55 + 1 (smoke) tasks, all status
  `ok`, no non-finite scores. Ladder L10/L25/L50/L75: 112 tasks, all `ok`
  (§6).
- One operational incident: the queued ladder launcher never fired
  (pgrep self-match) and was relaunched by hand (plan §12 A1).

## 1. H1 — normal coverage (A1 lowers State-2 on eval-normal): **supported**

Paired by machine, Δ = A1 − A0, bootstrap over machines (B = 2000, seed
20261208), `paired_comparison.csv`.

| group | n | A0 median | A1 median | Δ median | 95% CI | improved |
|---|---|---|---|---|---|---|
| all | 28 | 0.257 | 0.016 | −0.235 | [−0.459, −0.102] | 25 |
| flooded (Phase 1) | 19 | 0.420 | 0.017 | −0.413 | [−0.654, −0.242] | 19 |
| non-flooded | 9 | 0.016 | 0.011 | −0.003 | [−0.026, +0.0004] | 6 |

Flooded-machine count (State-2 eval-normal rate ≥ 5%):
- A0: 20/28, the 19 Phase 1 flooded machines plus machine-2-2 at 7.4% on
  this evaluation set.
- A1: 2/28, machine-1-4 at 12.9% and machine-1-5 at 6.0%.
- A2: 5/28.

machine-1-4 is the slowest to recover (0.890 → 0.129) and is the one
machine where BIC fell from K = 4 to K = 1 under A1.

The residual eval-normal State-2 rate of about 1.6% is still about 3× the
in-sample design rate of the floor (0.5%). Covered normal structure is
not the same as no unknown frames in held-out normal blocks.

## 2. H2 — detection preservation: **not supported** (as pre-registered)

| criterion | result | pass? |
|---|---|---|
| channel A ΔAUROC CI lower ≥ −0.02 | median −0.010, CI [−0.047, +0.025] | **no** |
| channel B ΔAUROC CI lower ≥ −0.02 | median +0.023, CI [+0.006, +0.039] | yes |
| C events lost ≤ 6 | 312 → 318; 2 lost, 8 gained | yes |

H2 fails on channel A alone. The combined score's ranking neither clearly
improves nor is shown non-inferior: 11 of 28 machines improve. Within
groups the CIs are wide: flooded [−0.053, +0.028], non-flooded
[−0.129, +0.067].

Events detected (of 327):

| channel | A0 | A1 | A2 | A1 lost / gained | A2 lost / gained |
|---|---|---|---|---|---|
| A binary | 269 | 296 | 292 | 8 / 35 | 8 / 31 |
| B unknown | 302 | 315 | 314 | 1 / 14 | 4 / 16 |
| C State≠0 | 312 | 318 | 316 | 2 / 8 | 3 / 7 |
| D State 1 only | 129 | 230 | 216 | 3 / 104 | 5 / 92 |

**Newly undetected under A1:**
- C: machine-3-3 events 17 (13 frames) and 20 (7 frames). Both were weak
  under A0 already (C occupancy 0.08 and 0.14, negative margins).
- B: machine-3-3 event 20.
- A, 8 events: 1-3 #7, 1-6 #14/#21/#25, 1-8 #19, 2-7 #1, 3-2 #5, 3-3 #17.
  All but one are 3–13 frames long. On the flooded machines the lost A
  detections were all above the floor under A0 (margins 3.7–19.7) and fell
  to around 0 (−4.1 to +3.0) under A1.

State-1 detection (D) gains 104 events. With the floor no longer
swallowing everything, more incidents are seen as within-regime deviations.

## 3. Absorption audit (`anomaly_absorption_audit.csv`)

Absorption is visible and should not be hidden behind the event counts.
- **In-event C occupancy**, mean per event:
  - Flooded group: 0.873 (A0) → 0.748 (A1) / 0.735 (A2).
  - Non-flooded group: 0.528 → 0.588 / 0.587.
  - Paired median Δ over all machines: −0.035, CI [−0.121, −0.012]; flooded
    −0.119, CI [−0.175, −0.040].
- **Median in-event margin:** 0.58 (A0) → −1.16 (A1). 75 events move from a
  positive to a negative median in-event margin.
- Part of the A0 "detection" on flooded machines was trivial: when 42% of
  normal frames are already State 2, an incident is State 2 too. The A0
  margin medians in the thousands on machine-3-4 (§5) are this effect, not
  severity.
- Under A1, incidents must separate from a correctly covered normal, and
  the fraction of event frames that do so is lower. Channel B's precision
  rises from 0.27 to 0.79 (micro) while its recall falls from 0.63 to
  0.44. This is the trade being made.
- No event is within 100 frames of a reference block, so absorption here
  means *the test-period normal envelope overlaps some incident frames*,
  not direct contamination.

## 4. H3 — diversity over quantity (A2 vs A0): **supported**

| group | A0 | A2 | Δ median | 95% CI | improved |
|---|---|---|---|---|---|
| all | 0.257 | 0.022 | −0.217 | [−0.428, −0.073] | 24 |
| flooded | 0.420 | 0.024 | −0.410 | [−0.638, −0.229] | 19 |

A2 has exactly the official-train size. It is drawn from the
train + test-reference pool in a fixed random chunk order, so test-period frames make up
a median 40% (range 30–58%) of it.

A2 reaches most of A1's effect at half A1's size:
- State-2 rate 0.022 vs 0.016.
- B AUROC 0.877 vs 0.884.
- C events 316 vs 318.

On this data, what matters is that the reference spans the operating
period of the evaluation frames, not how many frames it holds. A2's
channel A ΔAUROC (median −0.008, CI [−0.014, +0.020]) does meet the
−0.02 margin. H2's criterion was pre-registered for A1 only, so this is
reported, not substituted.

## 5. H5 — machine-3-4 (failure recovery): descriptive

Phase 1 found every machine-3-4 frame after the first incident (frame
2734, 786 frames) in State 2. Eval-normal frames before and after the
first incident:

| condition | pre-2734: State-2 / median ll / margin | post-3520: State-2 / median ll / margin |
|---|---|---|
| A0 | 0.005 / 70.7 / −3.35 | **1.000 / −47,530 / 4,458** |
| A1 | 0.002 / 72.5 / −3.50 | 0.017 / 72.5 / −3.51 |
| A2 | 0.004 / 72.3 / −3.47 | 0.025 / 71.5 / −3.40 |

Overall eval-normal State-2 rate: 0.726 (A0) → 0.013 (A1) / 0.019 (A2).
All 8 events stay detected by C under A1 and A2. Median in-event margins:

| event | start | length | A0 | A1 | A2 |
|---|---|---|---|---|---|
| 0 | 2734 | 786 | 4457 | 205.4 | 112.4 |
| 1 | 4474 | 76 | 4880 | −0.9 | −0.5 |
| 2 | 6013 | 3 | 4605 | 6.8 | 6.2 |
| 3 | 10963 | 6 | 4505 | 2.9 | 4.9 |
| 4 | 11565 | 4 | 4370 | 12.6 | 6.5 |
| 5 | 13699 | 10 | 4509 | −3.4 | −3.3 |
| 6 | 18589 | 51 | 4491 | 20.6 | 18.7 |
| 7 | 18784 | 41 | 4440 | −0.3 | −0.3 |

What this shows:
- After the first incident the machine operates in a state the official
  train half never saw.
- Once the reference contains label-0 blocks from that state, the
  post-incident normal is indistinguishable from the pre-incident normal
  (median ll 72.5 in both).
- The first incident itself stays far outside normal (margin 205).
- Events 1, 5 and 7 are detected by C but their median frame sits inside
  the envelope.

This recovery used labels to know which post-incident blocks are normal.
It is *not* a demonstration that NSAD can recover online. Rolling
adaptation was out of scope and forbidden here.

## 6. H4 — coverage ladder (descriptive)

All 112 ladder tasks (4 levels × 28 machines) completed with status `ok`,
so the ladder covers every machine. Medians are taken across machines
(`coverage_ladder.csv`, Fig 4). The fraction is of the full reference
pool; A0 is about 0.58 of the pool, and so is A2.

| level | pool fraction | State-2 eval-normal | AUROC A | AUROC B | F1 B | F1 C | FA/10k A | FA/10k C | C events |
|---|---|---|---|---|---|---|---|---|---|
| A0 (train only) | 0.58 | 0.257 | 0.761 | 0.848 | 0.28 | 0.30 | 1,648 | 3,125 | 312 |
| L10 | 0.10 | 0.239 | 0.813 | 0.859 | 0.40 | 0.38 | 2,022 | 4,216 | 321 |
| L25 | 0.25 | 0.060 | 0.798 | 0.879 | 0.47 | 0.43 | 1,377 | 1,773 | 321 |
| L50 | 0.50 | 0.029 | 0.769 | 0.876 | 0.47 | 0.46 | 1,150 | 1,325 | 321 |
| A2 | 0.58 | 0.022 | 0.834 | 0.877 | 0.56 | 0.49 | 810 | 965 | 316 |
| L75 | 0.75 | 0.019 | 0.770 | 0.874 | 0.52 | 0.50 | 823 | 963 | 316 |
| L100 = A1 | 1.00 | 0.016 | 0.782 | 0.884 | 0.51 | 0.51 | 825 | 904 | 318 |

**State-2 on eval-normal frames.**
- The rate collapses between L10 and L25 (0.239 → 0.060) and saturates
  from about L50 (0.029 → 0.016).
- Once the reference spans the test period, adding frames brings little.
- L25 (a quarter of the pool, smaller than A0) already beats A0 by 4×.

**Flooded vs non-flooded.**
- Flooded machines follow this curve. Their State-2 rate is
  0.386 → 0.068 → 0.030 → 0.025 → 0.017.
- Non-flooded machines get *worse* at small sizes. At L10 their State-2
  rate is 0.066 (vs 0.016 at A0) and FA on channel A is 2,066/10k. With a
  small reference, the in-sample floor and thresholds are tighter than the
  held-out spread.

**Anomaly side.**
- C event detection is flat: 316–321 at every level.
- AUROC B rises slowly: 0.859 → 0.884.
- AUROC A is not monotonic (0.81, 0.80, 0.77, 0.83, 0.77, 0.78) and does
  not follow coverage.

**Saturation (H4).** Saturation is reached for the false-alarm side at
roughly half the pool. Nothing indicates that the anomaly side benefits
from the second half.

## 7. Flooded vs non-flooded

Medians per group, `machine_metrics.csv`:

| group / channel | F1 A0→A1→A2 | FA/10k A0→A1→A2 | AUROC A0→A1→A2 |
|---|---|---|---|
| flooded, A | 0.31→0.49→0.50 | 2,707→825→899 | 0.863→0.821→0.867 |
| flooded, B | 0.28→0.65→0.63 | 4,202→172→237 | 0.851→0.925→0.899 |
| flooded, C | 0.28→0.59→0.60 | 5,165→878→1,104 | — |
| non-flooded, A | 0.25→0.26→0.23 | 496→872→705 | 0.624→0.558→0.641 |
| non-flooded, B | 0.22→0.27→0.31 | 159→105→137 | 0.845→0.863→0.859 |
| non-flooded, C | 0.34→0.37→0.38 | 690→929→958 | — |

The effect lives in the flooded group. On non-flooded machines, channel A
and C false alarms *increase* (A: Δ +108, CI [+6, +487], 1 of 9 improved).
A candidate explanation was not tested and is stated only as a hypothesis:
- The time-dependent scorers are calibrated inside many short blocks
  (≈1,000 frames each).
- Their early in-block windows are shorter than at inference.
- This could set lower per-regime thresholds.

A2 (with more, but still short, test blocks) shows the same direction at a
smaller size.

## 8. Baselines on the same reference sets (`baseline_comparison.csv`)

Each baseline is refitted on the condition's reference frames, with a
threshold at the 99th percentile of its in-sample reference score. A0 uses
the Phase 1 baseline scores.

| method | AUROC A0→A1 | F1 A0→A1 | FA/10k A0→A1 | events A0→A1 |
|---|---|---|---|---|
| GMM likelihood only | 0.848→0.884 | 0.29→**0.62** | 3,195→245 | 319→320 |
| Hotelling T² | 0.828→0.849 | 0.37→0.45 | 461→153 | 314→317 |
| PCA-SPE | 0.844→0.860 | 0.29→0.51 | 1,876→153 | 309→306 |
| Isolation Forest | 0.779→0.800 | 0.33→0.35 | 275→141 | 213→198 |
| robust Z | 0.762→0.780 | 0.30→0.28 | 196→138 | 264→273 |
| NSAD A (binary) | 0.761→0.782 | 0.30→0.41 | 1,648→825 | 269→296 |
| NSAD B (margin, State 2) | 0.848→0.884 | 0.28→0.51 | 2,569→161 | 302→315 |
| NSAD C (State≠0) | — | 0.30→0.51 | 3,125→904 | 312→318 |

- Every method that models the joint normal distribution gains from
  coverage. GMM likelihood, PCA-SPE and T² gain the most; robust Z and
  Isolation Forest gain least.
- NSAD channel B and GMM-likelihood-only share the ranking by
  construction (the margin is a monotone transform of the same GMM
  log-likelihood), so their AUROC is identical.
- The difference is the threshold. NSAD's floor sits at the 0.5th
  percentile of in-sample likelihood. The baseline's sits at the 99th
  percentile of its −ll. The baseline flags more frames and gets a better
  F1 at A1.
- Hotelling T² remains the strongest low-FA method on non-flooded
  machines (F1 0.44 at A0 and A1).
- Under covered normal structure, NSAD's added scorers and state machine
  were not shown to add detection value over its own GMM component in
  this setup.

## 9. Compute (`computational_profile.csv`)

| condition | reference frames (median) | fit s median / max | inference s median | peak RSS median / max | CPU-hours (fit+inference) |
|---|---|---|---|---|---|
| A0 (Phase 1) | 23,702 | 403 / 563 | 82 | 963 / 1,116 MB | 4.1 |
| A1 | 40,855 | 468 / 711 | 108 | 1,472 / 1,787 MB | 4.9 |
| A2 | 23,702 | 181 / 261 | 76 | 955 / 1,107 MB | 2.2 |

- A2 fits faster than A0 at the same size. A0 timings come from the Phase 1
  run on the unmodified single-block path; A2 uses block-aware
  calibration on blocks of about 1,000 frames. Why that is faster was not
  profiled.
- BIC chose K = 5 on 17/28 (A0), 16/28 (A1) and 14/28 (A2).

## 10. Answer to the central question

Expanding normal reference coverage, with the detector frozen, removes
most of the false alarms that made NSAD unusable on 19 of 28 SMD machines.
It improves the margin-based ranking and the event count, at the cost of
partial absorption of weaker incident frames. Whether this counts as
"improves anomaly detection" depends on the channel:
- Channel B and channel C: yes.
- Channel A: not shown, and the pre-registered H2 fails on channel A.

Two qualifications limit what this licenses:
1. **Not specific to NSAD.** A plain GMM likelihood threshold and PCA-SPE
   gain as much or more. The result supports "flooding was a reference
   coverage problem". It does not support "NSAD's structure handles
   coverage better".
2. **Retrospective label use.** The covering blocks were chosen with test
   labels and come from the same test period, 100 frames from the nearest
   evaluated event at the closest point. A deployable version needs a
   label-free way to admit new normal structure (for example, operator
   confirmation or a delayed, conservative admission rule). That is a
   separate study with its own failure modes: it may absorb slowly
   developing anomalies.

Out of scope and not claimed: SOTA, physical severity, root cause, failure
prediction, online adaptation, generalisation beyond SMD.

## 11. Limitations

- Retrospective label use.
- Label-0 means "no incident annotated", not verified normal.
- Reference and evaluation chunks share the test period; temporal
  proximity is mitigated only by the 50-frame guard.
- Each machine has only 4–6 evaluation chunks, so per-machine FA estimates
  are noisy.
- A1 roughly doubles reference size, which A2 controls for.
- A0 numbers are Phase 1 predictions re-scored on this evaluation set and
  differ from Phase 1's whole-test numbers.
- H2's −0.02 margin and the ≤ 6-event rule were fixed in advance and
  applied as written.
- The non-flooded FA increase (§7) is unexplained.
