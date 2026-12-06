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
| integrity tests | `tests/m100/phase2/test_phase2.py` | 14 tests |

Run order, per condition: `PYTHONPATH=. python -m tests.m100.phase2.nsad_rack30 <cond>` then
`... retention_firing <cond>`, for `<cond>` in `P2-A`, `P2-I`.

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

**Budgets.** Two counts differ and are kept apart throughout, because conflating them was an error
in the first revision of this document:

- **Reference-period normal candidates** — the Phase 0 rule's output on the reference period:
  **14,187** (node 615) to 42,760 (node 602), 677,512 in total.
- **Frames the fit consumes** — those candidates after `blocks_per_node` drops any remainder shorter
  than `MIN_BLOCK` (96 frames, 24 h): **14,062** (node 615) to 42,276 (node 602), median 38,317,
  **669,102** in total. On node 615 the drop is 125 frames; on the others 334 – 623.

The `compact` quota is therefore **2,128 frames per node**, 41,176 in total (P2-A); `all` is the
second count above, **669,102** (P2-I).

## 3. Condition P2-A: what the frozen engine did

One shared model over the 18 nodes, 20 raw features, `K_eff = 5` regimes, fitted on 41,176
reference normal-candidate frames. **239,320 evaluation frames scored** out of 246,962 on the
evaluation grid (0.9691). Fit 380 s, inference 888 s, peak RSS 2,275 MB.

**The evaluation grid has no absent frames at all.** All 7,642 unscored frames are accounted for:
**7,624 feature-incomplete** and **18** in a contiguous run shorter than `MIN_RUN = 8`. Node 615's
379-day absence and the seven nodes' 90-day absence both fall before `B_EVAL`, so the evaluation
period is unusually clean — which matters for §4, because it means the retention question is about
feature completeness, not about rows.

**Rates.** Binary alarm 0.04496, unknown 0.019672.

### 3.1 Firing-pattern occupancy

Built from the scorer ratios in the frozen bit order (`jump, gradual, drift, recon, kernel,
struct`), bit *i* set iff scorer *i*'s ratio to its own regime threshold reached 1. **17 distinct
patterns**; 26 with the unknown bit.

| pattern | scorers | frames | share | bits |
|---|---|---|---|---|
| 0 | none | 228,560 | 0.95504 | 0 |
| 32 | struct | 7,767 | 0.03245 | 1 |
| 1 | jump | 2,179 | 0.00910 | 1 |
| 16 | kernel | 295 | 0.00123 | 1 |
| 2 | gradual | 273 | 0.00114 | 1 |
| 48 | kernel+struct | 67 | 0.00028 | 2 |
| 40 | recon+struct | 61 | 0.00025 | 2 |
| 8 | recon | 52 | 0.00022 | 1 |
| 17 | jump+kernel | 16 | 0.00007 | 2 |
| 24 | recon+kernel | 12 | 0.00005 | 2 |
| 18 | gradual+kernel | 12 | 0.00005 | 2 |
| 49 | jump+kernel+struct | 9 | 0.00004 | 3 |
| 33 | jump+struct | 8 | 0.00003 | 2 |
| 3 | jump+gradual | 6 | 0.00003 | 2 |
| 34 | gradual+struct | 1 | — | 2 |
| 9 | jump+recon | 1 | — | 2 |
| 56 | recon+kernel+struct | 1 | — | 3 |

**`drift` never fires on Rack 30 under P2-A** — bit 2 is zero in all 239,320 frames. Among the rest,
`struct` is up in 7,914 of the 10,760 firing frames (0.736) and `jump` in 2,219 (0.206); `kernel` 412, `gradual` 292, `recon` 127.

**Co-firing is rare: 194 frames, 0.081 % of the evaluation period**, present on all 18 nodes but at
1 (node 617) to 38 (node 614) frames each. The specific pair the Rack 0 recovery-order work used,
`recon ∧ struct`, occupies **62 frames in 16 grid-contiguous composite runs**, of durations 1, 1, 1,
1, 2, 2, 2, 2, 3, 3, 4, 5, 5, 6, 10, 14 frames.

### 3.2 An observation that is not a Q4 result

Rack 0's field composite runs were long: the modal observed co-firing run there is 19–20 frames even
for a one-frame input deformation, and Q4-B asked whether 1–5 frame runs were constructible at all.
On Rack 30, with the same frozen engine, **12 of the 16 field composite runs are 1–5 frames** and
the longest is 14.

This is recorded as a **Rack 30 field observation**, and it is deliberately not merged with Q4:

- it does **not** answer Q4-B, which was about what an artificial deformation can construct on the
  bench, under a declared amplitude span and with no fitting to any histogram;
- it does **not** explain the frequency of short runs in any field, which Q4 explicitly separated
  from constructibility;
- **Q4-C remains unexecuted**, and no amplitude, direction or threshold-switch mechanism is invoked
  here.

What it does say is that the duration distribution of field co-firing is **not a property of the
engine alone**: the same frozen scorers on a different rack, calibrated by the same rules, produce
composite runs an order of magnitude shorter. Any response-characteristic specification that quotes
a co-firing duration must therefore quote the rack and the calibration with it.

## 4. The D12 gate on the real scorer firing states

Re-run on the frames the frozen NSAD actually scored, in three views, with the operating-state
answer of the preparation write-up printed beside it and **not** substituted for it.
`tests/m100/phase2/retention_firing.py` → `firing_state_retention_P2-A.csv` (648 rows),
`firing_state_flux_bias_pairs_P2-A.csv` (36), `eval_grid_census_P2-A.csv` (18).

### 4.1 Successor retention, `firing_pattern`, pooled over the 18 nodes

| pattern | frames | 15 min | 30 min | 1 h | 3 h | 6 h | 12 h |
|---|---|---|---|---|---|---|---|
| 0 none | 228,560 | 0.9994 | 0.9989 | 0.9978 | 0.9946 | 0.9899 | 0.9835 |
| 32 struct | 7,767 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9999 | 0.9976 |
| 1 jump | 2,179 | 0.9940 | 0.9927 | 0.9913 | 0.9853 | 0.9812 | 0.9757 |
| 16 kernel | 295 | 0.9831 | 0.9831 | 0.9831 | 0.9797 | 0.9966 | 0.9966 |
| 2 gradual | 273 | 1.0000 | 1.0000 | 1.0000 | 0.9780 | 0.9670 | 0.9670 |
| 48 kernel+struct | 67 | 0.9851 | 0.9851 | 0.9851 | 0.9851 | 1.0000 | 1.0000 |
| 40 recon+struct | 61 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 8 recon | 52 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9231 | 0.8846 |

Retention is ≥ 0.9757 everywhere above 273 frames. `struct` is the *best*-retained state at every
lag, which is the opposite of what a correlation between firing and monitoring gaps would look like.

### 4.2 The bias factor `r`, by occupancy floor

The range of the pooled `r` over all ordered pairs, as the minimum state occupancy is raised:

| floor | patterns kept | 15 min | 1 h | 3 h | 12 h |
|---|---|---|---|---|---|
| 50 | 7 | 0.9831–1.0172 | 0.9831–1.0172 | 0.9797–1.0225 | **0.8995–1.1304** |
| 200 | 4 | 0.9831–1.0172 | 0.9831–1.0172 | 0.9833–1.0225 | 0.9833–1.0316 |
| 500 | 2 | 0.9946–1.0060 | 0.9935–1.0088 | 0.9907–1.0149 | 0.9921–1.0224 |

The 11.5 % window at 12 h is pattern **8** (`recon`, 52 frames) against pattern **40**
(`recon+struct`, 61 frames). It is the retention of a 52-frame state against a 61-frame state, and
it moves by exactly the handful of frames that happen to sit near a feature-incomplete stretch. At
floor 200 the whole range closes to 3.2 %, and at floor 500 — the three patterns that carry
99.7 % of all frames — to 2.2 %.

### 4.3 Verdict

Under the decision rule of the plan's §9 with the count qualifier of **D2**:

> **Rack 30's missingness is only weakly dependent on the scorer firing pattern, for every pattern
> that carries count mass. A censoring model is not required.** The exit-eligible form
> π_a = tot_a/Σtot — under which the flux reduces identically to (C − Cᵀ)/C.sum() — is the form to
> use. Any pair whose counts are within **2.2 %** of equality (patterns above 500 frames, all lags)
> is to be reported as **estimator-dependent** rather than given a direction, and for the rare
> patterns the correct statement is that the diagnostic is **count-limited, not bias-limited**: with
> 52–67 frames the retention itself is not estimated well enough to demand or exclude a censoring
> model.

**The scope of that verdict, stated as a limit and not as a clearance.** It holds for the state
views listed in §4.1 (`firing_pattern`, `firing_pattern_unknown`, `published_state`), at the six
lags 1, 2, 4, 12, 24 and 48 frames, for the estimator pair of D12 (published `π` over all present
frames versus exit-eligible `π_a = tot_a/Σtot`), on the Rack 30 evaluation grid of this split and on
the two conditions run here. It does **not** extend to other lags, to a state view built on another
encoding, to another estimator, or to another rack or split.

It also does not remove the uncertainty on the low-occupancy states: "count-limited, not
bias-limited" says the data cannot decide, **not** that the bias there is small. The patterns below
the 200-frame floor keep their uncertainty, and any later analysis that uses them must carry it
rather than inherit this verdict.

### 4.4 Why the re-run was necessary, and what it changed

The operating-state answer was **not** carried over, and the comparison shows it should not have
been. The two answers differ in both directions:

| lag | operating states (preparation §6) | firing patterns, floor 50 | firing patterns, floor 500 |
|---|---|---|---|
| 15 min | 0.9791–1.0175 | 0.9831–1.0172 | 0.9946–1.0060 |
| 1 h | 0.9448–1.0540 | 0.9831–1.0172 | 0.9935–1.0088 |
| 3 h | 0.9362–1.0643 | 0.9797–1.0225 | 0.9907–1.0149 |
| 12 h | 0.9636–1.0321 | **0.8995–1.1304** | 0.9921–1.0224 |

- On the states that carry mass the firing-state bias is **two to six times narrower** than the
  operating-state bias, so carrying the operating answer over would have been *conservative* in
  direction but wrong by a factor of several in magnitude — it would have declared pairs
  estimator-dependent that are not.
- At 12 h and floor 50 it is **wider** (11.5 % against 3.2 %), for a reason the operating-state
  diagnostic could not have exposed: operating states all have tens of thousands of frames, and
  firing patterns do not. The hazard on the firing states is *small counts*, not *state-dependent
  holes* — a different failure mode from the one D12 was written about, and one that only the
  re-run could find.
- The hole structure itself is different in kind. The operating-state diagnostic ran on the whole
  grid, where `power_off` retention falls to 0.9417 because a powered-off node stops reporting. The
  evaluation period has **zero absent rows**, so on the firing states every hole is a
  feature-incomplete frame instead. The two diagnostics are not measuring the same holes.

**The gate is therefore passed**, and the reason it had to be run rather than inherited is on the
record.

## 5. Condition P2-I: per-node models

18 individual models, budget `all` — every normal candidate of the node's own **reference period**
(`conditions_p2.ref_normal` draws `period == 'ref'`), 669,102 frames in total. 6,627 s total (fit 5,764 s, inference 857 s), peak RSS 2,429 MB, `K` 5 on every
node but 612 (`K=4`). **239,320 of 246,962 evaluation frames scored — the same frames as P2-A**, and
the same hole census: 0 absent, 7,624 feature-incomplete, 18 in a run shorter than 8 frames.

Per-node modelling fires **less**, as expected of a model fitted to the node it scores: binary
0.03244 against P2-A's 0.04496, unknown 0.012059 against 0.019672. 16 distinct firing patterns
against 17. `drift` still never fires, on either condition.

### 5.1 The co-firing count rises, and then does not

Open item 2 asked whether the co-firing count rises under per-node modelling. It does: **406 frames
against P2-A's 194**, and composite `recon ∧ struct` goes from 62 frames in 16 runs to 355 frames in
23 runs, with run lengths up to 85 frames — two of them inside the 15–25 frame band that was Rack 0's
mode. Taken at face value this would be the count the recovery-order question needs.

It is not, because of where the frames are:

| condition | co-firing frames | on the busiest node | nodes carrying `recon ∧ struct` |
|---|---|---|---|
| P2-A | 194 | 38 (node 614) | 8 of 18 |
| P2-I | 406 | **343 (node 615)** | **3 of 18** |

**343 of P2-I's 406 co-firing frames, and 327 of its 355 composite frames, are on node 615 alone.**
The comparison that follows from this must remove the same node from both arms, not from one:

| | all 18 nodes | node 615 excluded | node 615 alone |
|---|---|---|---|
| P2-A co-firing frames | 194 | **189** | 5 |
| P2-I co-firing frames | 406 | **63** | 343 |

On the 17 nodes common to both arms the count **falls**, 189 → 63, under per-node modelling. The
rack-wide rise from 194 to 406 is one node's, and the like-for-like comparison runs the other way.

### 5.2 Why node 615, and why that is a question about the diagnostic

Node 615 is the node whose own reference is a third the size of its peers:

| | node 615 | the other 17 |
|---|---|---|
| reference-period normal candidates | **14,187** | 35,253 – 42,760 |
| of those, frames the fit consumed | **14,062** | 34,767 – 42,276 |
| grid rows present | **49,291 of 89,610 (55.0 %)** | 77,581 – 86,651 (86.6 – 96.7 %) |
| frames with no label | **44,506** | 12,333 – 20,459 |
| normal candidates, full grid | **40,723** | 61,364 – 69,299 |
| normal candidates in the calibration window | 11,403 | 11,188 – 11,519 |

The deficit is **not** in the calibration window, where node 615 is ordinary. It is in the reference
period before `B_CAL`, where half the node's grid is simply absent. This is a data-availability fact
from Phase 0's census, true before any model was fitted, and it is why the fit took 60 s against a
320 s mean and the inference 30 s against 48 s.

Its composite runs sit in **2022-08-11 … 2022-09-20**, three to four months past `B_EVAL`
(2022-05-02), not at the boundary of the reference period.

**Two explanations are not separable from these two runs.** Either node 615's reference is too small
for its model to generalise across four months of drift, or node 615 deviates more than its peers in
August and September and the shared model of P2-A was masking it. P2-A, where node 615 has 5
co-firing frames, 0 composite frames and an unremarkable 0.0395 firing rate, is consistent with
both: a shared model dilutes a real single-node deviation exactly as it dilutes a reference-size
artefact.

The experiment that would narrow them is a control arm that subsamples the other 17 nodes' fit input
down to node 615's 14,062 frames and refits. It is not in the frozen plan, it is **not run here**,
and it is registered as open item 2 below.

**What that control could and could not settle.** It measures the effect of *reference volume* on
composite firing, and nothing else. If the other 17 nodes' composite counts rose toward node 615's
under a 14,062-frame reference, that would show the reference budget is sufficient to produce this
much composite firing; it would not show that node 615's own firing has no other cause, because the
two are not exclusive. If they did not rise, that would weaken the volume explanation without
establishing a deviation, because volume is one axis of reference adequacy and the control varies
only that axis — not the *temporal coverage*, the operating-regime coverage, or the age of the
reference, all of which differ on node 615 as well. **In neither direction does the control on its
own establish the presence or absence of an equipment deviation on node 615.**

Until it is run, **no statement about node 615's equipment is licensed by either condition**, and
the disagreement between P2-A and P2-I on that node is recorded as a property of the reference
budget, not of the rack. This is the same separation the two-stage gate exploration's §A4 requires of
Gate 2: the state of the thing being diagnosed and the state of the diagnostic are different
channels, and a reference too small to support a model must not be reported as a deviation of the
plant.

### 5.3 The D12 gate on P2-I

The gate was re-run on P2-I's own firing states. It passes, on the same reading as §4:

| view | frames | worst `r`, 15 min | worst `r`, 12 h |
|---|---|---|---|
| `firing_pattern` (≥ 50 frames) | 7 states | 0.9735 – 1.0272 | 0.9888 – 1.0282 |
| `published_state` (ternary) | 3 states | 0.9811 – 1.0003 | 0.9939 – 1.0081 |
| `firing_pattern_unknown` | 10 states | 0.8841 – 1.1311 | 0.9565 – 1.0455 |

Retention on the mass-carrying states is ≥ 0.9761 at every lag, and `struct` (state 32) is again the
best-retained axis — 0.9998 at 15 min, 0.9972 at 12 h. The widest interval, 0.8841 – 1.1311 in the
unknown-bit view, comes from state 80 (`struct` + unknown, 69 frames) against state 120 (52 frames):
count-limited, as on P2-A, not bias-limited. **No censoring model is required on either condition**,
and the exit-eligible estimator form is safe for both — within the scope §4.3 states, and with the
low-occupancy uncertainty intact.

The gate says nothing about node 615. It is a statement about the *estimator* on the states and lags
examined; node 615's 343 co-firing frames pass through it as counts like any others, and §5.2's two
explanations are untouched by it.

## 6. What this does not license

The gate clears the *estimator*. It does not supply the counts a transition analysis would need:

- **The recovery-order question cannot be asked of Rack 30 under either condition.** Rack 0's field
  gave **1,271** composite `recon ∧ struct` runs. Rack 30 gives **16** under P2-A and **23** under
  P2-I, and 17 of the 23 are on the one node whose reference is a third the size of its peers (§5.2).
  Pooling them would be averaging over a reference-budget difference. No Δt_rec distribution,
  re-firing rate, cycle count or net flux is reported here for Rack 30 on either condition.
  Reporting one from these counts would be the same category of error D12 was raised about.
- `drift` never fires on **either** condition, so that is no longer a single-condition observation.
  `struct` being up in 73.6 % of P2-A's firing frames, and best-retained on both, is reported as an
  observation of this rack and calibration, not a property of the engine.
- **Nothing is claimed about node 615.** §5.2 states the two explanations and the control that would
  separate them; neither condition licenses a choice between them.
- Nothing here is compared against Nagios labels as a detection metric, and no such metric is
  claimed.

## 7. Open items

1. ~~**P2-I**~~ — run; §5.
2. ~~Whether the co-firing count rises under P2-I~~ — answered in §5.1, and the answer replaces the
   question. It rises, 194 → 406, but 343 of the 406 are one node, and excluding it the count
   *falls* to 63. **The recovery-order question stays unanswerable on this rack at 15-min
   resolution.** What is now open is narrower and is a question about the diagnostic, not the rack:
   the reference-subsample control arm of §5.2 — refit the other 17 nodes on 14,062 frames of fit
   input each and see whether their composite counts move toward node 615's. It is not in the frozen
   plan and was not run. It would verify the effect of reference *volume* only, and on its own
   settles neither the presence nor the absence of an equipment deviation on node 615 (§5.2).
3. The 7,624 feature-incomplete evaluation frames are not characterised by cause here; the
   preparation write-up's `row_state` has the breakdown on the full grid.
4. **Q4-C** remains an unexecuted open research question. It is not to be merged with §3.2.
