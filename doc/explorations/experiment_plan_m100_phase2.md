# M100 ExaData Phase 2 — The frozen NSAD on Rack 30: experiment plan

**Status: FROZEN at the commit that adds this file.** Later changes go only into the Deviations
section (append-only), as in Phase 1.

## 0. Provenance and pre-freeze disclosure

| item | value |
|---|---|
| Rack 30 preparation completed | `8eaea07`, extended at `0ac9e88`-and-later by the retention diagnostic of its §6. Write-up: `doc/explorations/m100_phase2_rack30_preparation.md` |
| Rack 0 Phase 1 completed | `f9e4a50` (last Phase 1 commit before this plan). Phase 1 is **closed** for the purpose of Rack 30 |
| Phase 2 pre-implementation | `tests/m100/phase2/data_p2.py`, `conditions_p2.py`, `nsad_rack30.py`, `retention_firing.py`, all added by the freeze commit |
| Q4 of the response-characteristic study | Q4-A/B closed at `f9e4a50`; **Q4-C is an unexecuted open research question** and is deliberately not touched here. Q4-C work and Rack 30 verification are not to be mixed |

**Pre-freeze disclosure, stated exactly.**

- The **split boundaries** (§5) were computed by `python -m tests.m100.phase2.data_p2 --freeze` from
  rack-30 Nagios labels and row availability **only** — no feature value entered them, no model was
  fitted, and no Rack 0 Phase 1 output was read — and they are literals in the module from that
  moment on.
- The **feature set** (§4), the **normal-candidate rule** (§4.2), the **condition set** (§6), the
  **budget rule** (§7) and the **inference protocol** (§8) were fixed in code before the first fit.
- **The first P2-A run was launched before this document was written.** The order was: freeze the
  split → write the three modules → launch P2-A → write this plan. Nothing in §4–§9 was chosen in
  the light of a Rack 30 model output, and no number from that run appears in §4–§9; but this
  document is not evidence of a freeze that preceded the run, and it is not presented as one. What
  preceded the run is the code, which the freeze commit contains.
- **Not executed before this freeze:** no detection metric against Nagios labels, no transition
  structure, no flux, no recovery-order statistic, no threshold sweep, and no fit of any kind for
  the second condition (P2-I).

**Audit results seen before this freeze:** everything in
`doc/explorations/m100_phase2_rack30_preparation.md` (§1–§7) and `results/m100_phase2_prep/*`,
which is a descriptive audit with no model fit, plus the per-node normal-candidate counts of §5.1
below.

**Constraints carried from Phase 1, unchanged.** Production defaults are not changed; the
mathematical definition of the NSAD core is not changed; SMD B1 stays interrupted; existing results
are not overwritten; failed results are kept; raw data stays gitignored. **No Rack 0 Phase 1 result
is used to select, rank or re-rank any Rack 30 target**, and no module in `tests/m100/phase2/`
reads `results/m100_phase1/`.

**Not claimed by this phase.** SOTA; physical fault diagnosis; causality; online acquisition of
normality; production readiness. No confirmed diagnosis of any fault is made.

## 1. The question

Phase 1 established, on Rack 0, what the frozen six-scorer NSAD does to one rack of M100 at 15-min
resolution. Phase 2 asks the next question that the frozen engine can answer without being changed:

> **Does the same frozen engine, calibrated on Rack 30's own normal periods under the same declared
> rules, behave the same way on a rack with a different missingness structure, a different label
> population and a 2.5-year span?**

Rack 30 is not a replication of Rack 0 and is not treated as one. Three differences are known in
advance from the preparation audit and are the reason the question is worth asking:

| | Rack 0 (Phase 1) | Rack 30 (this phase) |
|---|---|---|
| span | 2020-03 … 2022-09, 16 nodes 2–19 | 2020-03 … 2022-09, 18 nodes 601–604, 606–619 |
| label population | **two** populations (node 19 has 10,760 CRITICAL evaluation frames; node 2 has 6,581) | **one**: the anomalous share is 0.9–2.3 % on every node |
| missingness | gaps, plus simultaneous power-off-like rows | node 615 absent for **379 days**; seven nodes absent 90 days from 2021-07-28 |

## 2. What is frozen

`tests/smd/nsad_wrapper.FROZEN_CONFIG`, reached through `tests/smd/phase2a/block_nsad.BlockNSAD`:
`percentile=99.0`, `threshold_method='trimmed_percentile'`, `unknown_ll_percentile=0.5`,
`calibrate_combined=True`; six scorers in the frozen bit order
`['jump','gradual','drift','recon','kernel','struct']` = bits 0–5, with bit 6 = unknown in the
128-state view. No scorer is removed, no threshold is optimised, no arithmetic is touched.

## 3. Obligations this phase must discharge before it reads anything else

1. **D12 (§9) — the successor-retention diagnostic on the real scorer firing states.** The
   preparation write-up answered D12 on Rack 30's *operating* states and stated, as its own limit 1,
   that the answer must be recomputed on the real scorer states once they exist. That is a **gate**:
   no transition structure, net flux or recovery order of Rack 30 is read until it has been run, and
   the operating-state answer is **not** carried over to the firing states.
2. **No Phase 1 result in target selection.** Rack 30's conditions, features, split and candidate
   periods come from the preparation write-up and from Rack 30's own data.
3. **Q4-C stays out.** The amplitude/threshold-switch mechanisms of Q4-C are an open question of the
   response-characteristic study, not of this phase.

## 4. Features and normal candidates

### 4.1 The 20 core features

The Phase 1 feature definition is **imported, not copied**:
`tests/m100/phase2/data_p2.py` imports `DIRECT`, `DERIVED`, `FEATS`, `GROUP`, `SUBSYSTEMS`,
`RELATIONS` and `RESOLUTION_OVERRIDE` from `tests.m100.phase1.data_p1`, so the two racks are
guaranteed to be described by the same 20 quantities with the same arithmetic. Verified on rack 30:
all 14 direct features are present on every node, and the six derived family means have 16 / 16 / 4
/ 4 / 16 / 8 members (CPU0 cores, CPU1 cores, GPU core temperatures, GPU memory temperatures, DIMM
temperatures, fans) — unlike rack 0, **no node is missing a core sensor family**.

The calibration dataclass (`NodeCalibration`, `calibrate_node`), the relational fit
(`fit_relational`, four relations R1–R4) and the block constants (`BLOCK=384`, `MIN_BLOCK=96`,
`N_STRATA=10`, `SEED_BLOCKS`) are the Phase 1 objects, imported.

### 4.2 Normal candidates — the Phase 0 rule on Rack 30's own data

A frame is a normal candidate iff it is present, its Nagios label is exactly 0, no core feature is
NaN, and it is at least **6 h** (`NORMAL_BUFFER`) away from every frame that is absent, anomalous,
unlabelled or feature-incomplete; only contiguous runs of at least **24 h** (`NORMAL_MIN_LEN`) are
kept. These are the constants of `tests/m100/phase0/audit_m100.py`, which produced rack 0's
`normal_candidate_segments.csv`. Phase 0 never audited rack 30, so the rule is re-applied here to
rack 30's own labels and availability; the rule is transferred, no rack-0 value is.

## 5. The temporal split

### 5.1 Rule and frozen values

The Phase 1 rule: the **60 % and 80 % quantiles of the pooled normal-candidate frame times**,
floored to 00:00 UTC, with a **7-day guard** on each side (≥ the longest scorer lookback,
500 + 125 + 1 frames = 6.5 d). Applied to Rack 30's 18 nodes:

| quantity | value |
|---|---|
| pooled normal-candidate frames | **1,151,318** over 18 nodes |
| span | 2020-05-11 23:45 … 2022-09-28 21:45 UTC |
| `B_CAL` (60 %) | **2021-12-12 00:00 UTC** |
| `B_EVAL` (80 %) | **2022-05-02 00:00 UTC** |
| `GUARD` | 7 days |

Per node, normal-candidate frames: 601 68,240 · 602 69,299 · 603 61,943 · 604 68,118 · 606 61,849 ·
607 67,811 · 608 68,740 · 609 68,121 · 610 61,785 · 611 68,197 · 612 61,364 · 613 61,752 · 614
68,807 · **615 40,723** · 616 61,811 · 617 68,738 · 618 62,490 · 619 61,530.

**An observation, recorded because it is a coincidence and not an input.** Rack 0's independently
derived boundaries are 2021-12-25 and 2022-05-11 — 13 and 9 days later than Rack 30's. The two
racks were split by the same rule applied to disjoint data and landed within two weeks of each
other, which says that the quantiles are driven by the system-wide availability history rather than
by anything rack-specific. **Rack 30's values were not adjusted towards Rack 0's**, and no rack-0
boundary was read by the freeze code.

### 5.2 Periods

`ref` < `B_CAL` ≤ `cal` < `B_EVAL` ≤ `eval`, with `guard` overwriting the 7 days on each side of
both boundaries. Nothing estimated anywhere in this phase reads a frame whose period is `eval`.

## 6. Conditions

Two conditions, which are the two **extremes** of the Phase 1 shared/individual axis:

| id | models | feature matrix | what it is |
|---|---|---|---|
| **P2-A** | 1, shared over the 18 nodes | the 20 raw features | rack-level shared normality |
| **P2-I** | 18, one per node | the 20 raw features | per-node individual normality |

They are declared because they bracket the axis, **not** because of how any Rack 0 condition scored.
The per-node calibration and the relational conditions of Phase 1 (M1-B, M1-C1, M1-C2) are **not**
run here: adding them would be a four-fold compute increase whose only justification would be a
Phase 1 result, and Phase 1 results are not allowed to select Rack 30 work. If they are added later
it goes in Deviations with that reasoning stated.

## 7. Reference budgets

Phase 1's two budgets, with the Phase 1 code:

- **`all`** (P2-I): every reference-period normal-candidate block of the node.
- **`compact`** (P2-A): an equal per-node quota of `median_i(N_i) / n_nodes`, drawn as whole blocks
  by the 10-stratum time-stratified sampler with the frozen seed.

Two counts differ and are kept apart (see **D4**). Reference-period **normal candidates** per node
run 14,187 (node 615) to 42,760 (node 602), 677,512 in total. The frames a fit **consumes** are
those candidates after the block builder drops any remainder shorter than `MIN_BLOCK`: 14,062 (node
615) to 42,276 (node 602), median 38,317, 669,102 in total. The compact quota is taken from the
second: **2,128 frames per node**, 41,176 in total; `all` is the second count itself, 669,102.

## 8. Inference protocol

`tests/m100/phase2/nsad_rack30.py`. Causal, and it never crosses a gap or a period boundary: each
maximal run of contiguous `core_ok` evaluation-period frames is scored as **its own series from a
cold start**, so no lookback is taken from another run, from the guard window or from the reference
period. Runs shorter than `MIN_RUN = 8` frames are not scored and are recorded as unscorable.

**One difference from Phase 1, declared here.** Phase 1 recorded the per-frame scorer values and
ratios in a *second* full inference pass, because `--scorers` was added after its freeze (Phase 1
plan, D8). Here the scorer record is pre-registered and is written by the **same** pass. It is pure
post-processing of what `FrozenNSAD._infer` already returns (`per_scorer`, `regimes`) together with
the fitted `thresholds_per_regime` and `combined_tau`, and it does not change the
binary/state/unknown output. The post-processing function itself is Phase 1's
(`tests.m100.phase1.nsad_full.scorer_ratios`, imported).

## 9. The D12 gate on real scorer firing states

`tests/m100/phase2/retention_firing.py`. For each state view, each node and each lag
L ∈ {1, 2, 4, 12, 24, 48} frames (15 min … 12 h):

- `occ` = frames in that state; `tot` = those of them with a frame present at `k + L` on the node's
  own grid; `retention = tot/occ`;
- pooled over nodes, `r = (occ_a/tot_a)/(occ_b/tot_b)` for every ordered pair, and the **reversal
  window** |r−1|/max(r,1): only pairs whose counts are within that fraction of equality can have
  their direction decided by the choice of estimator.

**What counts as present.** A frame has a scorer state iff the frozen NSAD scored it. Every other
evaluation-period frame is a hole, *including a present, feature-complete frame dropped only
because its run was shorter than `MIN_RUN`* — that frame genuinely has no scorer state. The census
of the three hole causes is written out, per node.

**Two views, both frozen quantities.** `state`, the published 128-state view (6 scorer bits + the
unknown bit); and `firing_pattern = state & 63`, the 6 scorer bits alone, which is the view a
co-firing transition analysis would use. States with fewer than 50 pooled frames are kept in the
retention table and excluded from the pair table.

**Decision rule, declared in advance.**

- If the pooled `r` stays inside a narrow band (reversal window a few per cent), the exit-eligible
  form π_a = tot_a/Σtot — under which the flux reduces identically to (C − Cᵀ)/C.sum() — is the
  form to use, and any pair within that band of equality is reported as **estimator-dependent**
  rather than given a direction.
- If `r` is large for pairs that carry real count asymmetry, the transition structure of Rack 30 is
  **not** read from either estimator form, and a censoring model is required first. In that case
  this phase reports the diagnostic and stops there.
- The operating-state answer of the preparation write-up is printed beside the firing-state answer
  for comparison and is **not** substituted for it, whichever way the numbers fall.

## 10. Integrity tests

`tests/m100/phase2/test_phase2.py`, to assert at least:

1. no evaluation-period frame enters any estimated quantity (split, calibration, relational fit,
   budgets);
2. the guard exceeds the longest scorer lookback;
3. `B_CAL`/`B_EVAL` are reproduced by the frozen rule from rack-30 labels and availability alone;
4. the normal-candidate rule's buffer and minimum length are the Phase 0 constants;
5. the 20 features and four relations are *identical objects* to Phase 1's (import, not copy);
6. no module in `tests/m100/phase2/` reads `results/m100_phase1/` or `tests/m100/phase1/data_p1`'s
   rack-0 split constants;
7. the retention diagnostic's `r` is reciprocal under swapping the pair, and its reversal window is
   the interval it claims to be;
8. a frame dropped for a short run is counted as a hole, not as absent.

## 11. Deviations (append-only)

**D1. §9's description of the state views was wrong, and so was the first implementation.**
§9 above reads, and is left reading:

> **Two views, both frozen quantities.** `state`, the published 128-state view (6 scorer bits + the
> unknown bit); and `firing_pattern = state & 63`, the 6 scorer bits alone […]

That is not what the frozen core emits. `FrozenNSAD._infer` returns
`state = np.where(unknown, 2, binary)` — a **ternary** label (0 normal, 1 alarm, 2 unknown), not a
bit mask. The 128-state view of Phase 1 §13 is built *from the scorer ratios*, in
`tests/m100/phase1/cofire.py`: bit *i* is set iff scorer *i*'s ratio to its own regime threshold
reached 1, in the order `jump, gradual, drift, recon, kernel, struct`, with bit 6 = unknown.

The first run of `retention_firing.py` inherited the error and therefore reported **three** states
and **no co-firing at all** on Rack 30. Rebuilt from the scorer ratios, the same frames carry **17
distinct firing patterns, 194 of them co-firing**. The module now reports three views —
`firing_pattern` (6 bits from the ratios), `firing_pattern_unknown` (+ bit 6) and
`published_state` (the ternary output, reported because it is what the engine emits) — and
`tests/m100/phase2/test_phase2.py` has two tests that pin the encoding so the misreading cannot
return. The error was in this plan's §9 and in that module only; no engine output was affected, and
the inference pass was not re-run.

**D2. The decision rule of §9 needs a count qualifier, which §9 does not state.** §9's two branches
are about the size of `r`, and they are silent on what to do when `r` is large only because a state
has very few frames. On Rack 30 the worst pooled `r` at 12 h is 1.1304, from pattern 8 (`recon`, 52
frames) against pattern 40 (`recon+struct`, 61 frames) — the retention of a 52-frame state is not
an estimate on which to demand a censoring model. The qualifier applied, and declared here rather
than in §9 because it was added after the run: the branches of §9 are read on the patterns that
carry count mass, with the occupancy floor stated with every `r`, and a large `r` confined to states
below the floor is reported as **count-limited, not bias-limited**. The pair table is written out at
floor 50 with `occ` on every row, so any other floor can be applied to it.

**D3. The per-node decomposition of P2-I's co-firing, and the availability census that explains it,
are post-hoc.** §6 pre-registers P2-A and P2-I and §9 pre-registers the gate; both were run as
written and both are reported. What the plan does *not* pre-register is the analysis in §5.1–§5.2 of
the results document: the per-node breakdown of where P2-I's 406 co-firing frames sit, the
reference-frame and grid-availability comparison that identifies node 615, and the run-length
decomposition of composite `recon ∧ struct` by node. Those were written **after** the P2-I run, in
response to what it showed — a co-firing count that rose rack-wide only because one node carried
343 of 406 frames. They are therefore descriptive and post-hoc, and the results document says so.

The consequence is stated rather than worked around: the reference-subsample control arm named in
§5.2 — refit the other 17 nodes on node 615's 14,062 frames of fit input and compare composite
counts — is the experiment that would **narrow** the two explanations, it is **not** in this plan,
and it was **not run**. It varies reference *volume* only, so on its own it establishes neither the
presence nor the absence of an equipment deviation on node 615; the results document states what it
could and could not settle. No statement about node 615 is made on the strength of a post-hoc
decomposition, and open item 2 of the results document records the control as unexecuted rather than
reporting a conclusion the two frozen conditions cannot support.

**D4. §7 called 14,062 the reference-period normal-candidate count. It is the count after block
construction.** The two numbers differ by the block builder: `blocks_per_node` drops any remainder
shorter than `MIN_BLOCK` (96 frames, 24 h), so on node 615 the Phase 0 rule yields **14,187**
candidate frames of which **14,062** reach the fit, and on the other 17 nodes 35,253 – 42,760 yield
34,767 – 42,276. The totals are 677,512 and 669,102. Only the second is a budget; the first is what
the normal-candidate rule found.

The old wording of §7, kept rather than deleted:

> Reference-period normal-candidate frames per node run 14,062 (node 615) to 42,276 (node 602),
> median 38,317, so the compact quota is **2,128 frames per node**, 41,176 in total; `all` totals
> 669,102.

The figure 669,102 was right throughout, and every fit consumed the frames it was supposed to, so no
run is affected and nothing is re-run. What was wrong was the label on the per-node range. The same
mislabelling reached §2 and §5.2 of the results document, both corrected there, and two artefacts
that cannot be rewritten: commit `973dd3a`'s body and the description of pull request #14 both name
"14,187 reference frames" as the control arm's target, where the target is the fit input, **14,062**.
Those texts stand as written; this entry is the correction of record, and a test
(`test_node_615_reference_deficit_is_a_data_fact_not_a_fit_outcome`) pins both counts so the
distinction cannot quietly collapse again.
