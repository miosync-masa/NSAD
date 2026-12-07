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

---

# 7. Synthetic arm — run, and the prediction failed

Ran 2026-12-07, `tests/gate2/experiments/synthetic_complementarity.py`,
`synthetic_complementarity.json`. 50.5 s. **The §4 prediction is wrong and is
kept as it came out.**

| family | episodes | captured by Gate 1 | captured by Gate 2a | Gate 1 frames | Gate 2a frames |
|---|---|---|---|---|---|
| D-dyn (time order) | 12 | **12** | **12** | 744 | 754 |
| D-str (structural) | 11 | **11** | **11** | 276 | 523 |

§4 predicted D-dyn would be missed by Gate 2a. It was not: **12 of 12.**

## 7.1 Why — and it should have been foreseen

The blind-spot proof (§19.1, `test_gate2a_axis_blindspots.py`) covers **five of
Gate 2a's seven axes**. `step_mean` and `step_max` read `np.diff` and see time
order perfectly well, and `min_axes_for_decision = 4` lets a decision stand on
a subset. So a time-order deformation is visible to the diagnosis as a whole,
even though most of its axes are blind to it. The prediction confused "most
axes are invariant" with "the diagnosis is invariant". That is my error, not the
instrument's, and it is the third time in this work that I have overstated what
an invariance implies.

## 7.2 What the arm did establish

- **Episode level: no complementarity on these two families.** Both observers
  capture both. The synthetic arm therefore did **not** establish mathematical
  complementarity, and no such claim is made.
- **Frame level: a sensitivity difference that is real but is not
  complementarity.** On D-str, Gate 2a fires on 523 frames against Gate 1's
  276 — 1.9× — while on D-dyn they are within 1.3 % of each other (754 vs 744).
  Gate 2a is the more sensitive instrument *on the structural family only*.
- **Q10 = 80 frames** where Gate 1 fired and Gate 2a did not reach `DEVIATION`;
  Q01 = 16 under M4's audit. Neither is treated as a false positive.
- 11 D-str episodes were placed, not the 12 asked for: the guard bands (2 W on
  each side, disjoint from the other family) exhausted the placement pool. 11
  clears the floor of 6, so the family proceeded; the shortfall is recorded
  rather than fixed by relaxing the guard.

## 7.3 The arms, on synthetic

| arm | notifications | diagnostic invocations | axis evaluations | suppressed | capture D-dyn / D-str |
|---|---|---|---|---|---|
| M0 | 1392 | 0 | 0 | 0 | 12 / 11 |
| M1 | 1342 | 1392 | 9744 | **50** | 12 / 11 |
| M2 | 1392 | 1392 | 9744 | 0 | 12 / 11 |
| M3 | 1392 | 1472 | 9744 | 0 | 12 / 11 |
| M4 | 1392 | 1632 | 10752 | 0 | 12 / 11 |

M1 suppressed 50 notifications **and lost no episode here** — unlike §18's Rack
30 result, where the same arm lost four of five. One favourable case does not
overturn that; it says the arm's cost depends on the data, which is why both
numbers stay in the comparison. M2–M4 match M0's capture exactly, as the
construction requires.

## 7.4 The next measurement, pre-registered before running

Descriptive, no comparison: for each family, **which of the seven axes exceeded
the z threshold**, counted per frame. If D-dyn's deviations are carried by
`step_mean` / `step_max` alone, §7.1's explanation is confirmed by measurement
rather than by argument. If they are carried by the five invariant axes too,
then either the permutation is leaking structure through the sliding window or
the invariance test is weaker than it claims — and that would be the more
interesting finding. No threshold, axis or family is changed on the basis of
what comes out.

## 7.5 The axis attribution, run — §7.1 confirmed by measurement

`synthetic_axis_attribution.py`, 1.1 s. Deviation frames, by which axis group
exceeded z = 4:

| family | deviation frames | dynamic axes only | invariant axes only | both |
|---|---|---|---|---|
| D-dyn (time order) | 754 | **754** | **0** | **0** |
| D-str (structural) | 523 | 397 | 17 | 109 |

**Not one of D-dyn's 754 deviation frames exceeded any of the five invariant
axes.** Per-axis counts: D-dyn fires `step_max` 754 and `step_mean` 701, and
`gram_fro`, `sv_top_share`, `eff_rank`, `cos_mean`, `cos_std` **zero times
each**. The invariance holds exactly as §19.1 proves it; §7.1's reading is
confirmed by measurement, not by argument.

So the complementarity is real, and it lives **at the axis level, where the
proof lives — not at the episode level**:

- a time-order deformation is invisible to five of seven axes, measured: 0 of
  754 frames;
- a structural deformation reaches those five axes in 126 of 523 frames
  (17 alone, 109 alongside the dynamic pair);
- and because `min_axes_for_decision = 4` admits a decision on the dynamic pair
  plus any two others, the **diagnosis** sees both families even though most of
  its **axes** see only one.

That last line is the finding worth keeping. It also tells the next design
something concrete: if an observer is wanted that is genuinely blind to time
order — a true complement to Gate 1's dynamic axes — it must be built from the
five invariant axes alone, and `min_axes_for_decision` must then be at most
five. That is a design option this measurement opens, not a change made here.

Base-frame deviations (591 frames with no deformation at all, `step_max` 540 of
them) are the drift already measured in §18's specificity run and are not
revisited.
