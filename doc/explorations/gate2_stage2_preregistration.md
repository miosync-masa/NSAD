# Stage 2: the M0–M4 comparison, pre-registered

Status: **pre-registration. No arm in this document has been run at the time of
writing.** The audit phase (`gate2_stage1_audit.md` §1–22) is closed; its
results, including §18's negative result for Gate 2a strict, are frozen and are
not revised here.

The purpose of this stage, restated so that it cannot drift: **not to refute
Gate 1 with Gate 2.** It is to mobilise different mathematical observers
adaptively and widen what can be diagnosed.

## 1. The four datasets and their assigned purposes

Each dataset answers one question and is not asked the others.

| dataset | verification purpose | what it can establish | what it cannot |
|---|---|---|---|
| **controlled synthetic deformation** | **mathematical complementarity** | that Gate 1 and Gate 2a have provably different blind spots, with the deformation known exactly and the independent episode count set by design | nothing about real machines |
| **SMD** (Server Machine Dataset, 28 machines) | **detection performance** | arm-to-arm comparison at equal budget on labelled multivariate telemetry with a clean train split | no physics; the labels are annotator judgements |
| **Ferrara** (three-stage planetary gearbox, run-to-failure) | **diagnostic capability against physical degradation** | behaviour against a real mechanical fracture, with degradation that is not software-injected and no missing hours | not a detection benchmark; one unit, one failure |
| **Rack 30** (M100, 18 nodes) | **operational characteristics** | notification rates, reference-health behaviour, hold rates in a real operations stream | **not** physical anomaly-detection performance: §19.4 fixes that the Nagios labels are not ground truth for equipment faults |

## 2. The resolution gate, run before any arm

`check_resolution` (§20, derived floor of 6 discordant pairs at two-sided
α = 0.05) decides which arms run. Measured, label counts only, no model:

| dataset | independent episodes | verdict | action |
|---|---|---|---|
| synthetic | set by design (≥ 12 per deformation family) | GO by construction | **run** |
| SMD | 327 total; 28 machines; per-machine min 1 / median 10 / max 30; 23 machines ≥ 6 | **GO** (largest single source 30; sources not pooled) | **run** |
| Ferrara | not assessable — the dataset is not on disk in this container | — | **held**, data unavailable |
| Rack 30 | 5 in `rack30_P2-A` | **STOP_UNDERPOWERED** | **held**, under-resolved |

Two arms are held, for two different reasons, and neither hold is a result.
Rack 30 being under-resolved is exactly the defect §18 suffered without
noticing; the procedure now catches it before the run, which is what §20 was
for. Rack 30's *operational* characteristics — notification and hold rates —
are descriptive and need no discordant pairs, so they may still be reported as
description, never as a comparison.

## 3. The five arms

Defined once, in `lambda3_detector/gate2/arms.py`, so every dataset runs the
same five:

| arm | notifies | pays for Gate 2a | second observer |
|---|---|---|---|
| M0 | every Gate 1 alarm | no | no |
| M1 | Gate 1 alarms **except** non-severe + `CONSISTENT` | every alarm | no |
| M2 | every Gate 1 alarm | every alarm | no |
| M3 | every Gate 1 alarm | every alarm | on Q10 / Q01 |
| M4 | every Gate 1 alarm | every alarm **and** a normal-region audit | on Q10 / Q01 |

M1 is the only suppressing arm, and §18's negative result for it is kept in the
comparison, not dropped. M2–M4 have, by construction, M0's exact notification
set: they cannot lose an episode, and a test fixes that. What they spend is
counted in two other budgets.

**Three budgets, never summed** (`ArmResult.budgets`; `.cost` raises):
notifications (an operator budget), diagnostic invocations (an engineering
budget), axis evaluations (a compute budget).

## 4. Synthetic arm — the design, fixed before running

Two deformation families, each applied to disjoint segments of a label-free
base process, 12 episodes each:

- **D-dyn, a time-order deformation.** The rows of a window are permuted. §19.1
  and `test_gate2a_axis_blindspots.py` prove five of Gate 2a's seven axes are
  invariant to this to 1e-14; only `step_mean` / `step_max` can see it.
- **D-str, a structural deformation.** The correlation structure is rotated and
  its effective rank reduced, with the first-difference magnitude distribution
  held close to the base. Gate 2a's Gram axes see this; Gate 1's dynamic
  scorers need not.

**Pre-registered prediction:** D-dyn is captured by Gate 1 and missed by Gate
2a's invariant axes; D-str is captured by Gate 2a and may be missed by Gate 1.
If the prediction fails in either direction the result is kept and reported as
it comes out. Complementarity is the claim under test, not an assumption.

**Stopping condition:** if either family yields fewer than 6 independent
episodes after construction, that family is held and the other proceeds.

## 5. SMD arm — the design, fixed before running

- Gate 1 is the frozen engine (`tests/smd/nsad_wrapper.FROZEN_CONFIG`), fit on
  each machine's `train` split, predicting its `test` split. No reconfiguration.
- Gate 2a's reference windows come from the **train** split only — label-free by
  the dataset's own construction, so no supervised calibration enters the
  normal-reference path.
- Severe is the 0.90 quantile of the frozen engine's `severity_margin` **on the
  train replay**, fixed per machine before the test split is seen. §21.4
  recorded that Rack 30 could not do this; SMD can, because the train split is
  out of sample for the test split.
- Each machine is its own source. Sources are **not pooled**, per
  `check_resolution`'s default.
- Reported per arm: notifications, episodes captured, the two diagnostic
  budgets, and the quadrant tally. Capture is compared at equal notification
  count by truncating Gate 1 to the arm's own count by Gate 1's own score.

## 6. What this stage will not claim

No SOTA, no physical fault diagnosis, no causality, no online normality
acquisition, no production readiness. No fault is confirmed for any unit. A
held arm is reported as held, with its reason, and is not filled in by another
dataset's numbers.
