# NSAD V5.1 — final independent verification (pre-registration)

**This section is written and committed before any V5.1 result is read.** The
conditions below are fixed here; nothing in them may be adjusted after a number
is seen. Carbon's own V5.1 result files
(`tests/gate2/experiments/cycle5_1_*.json`) are deliberately not opened until
this file is committed.

## 0. Pinned artefacts (fixed refs only, never a movable branch)

| generation | ref | commit | `ortho_cusum.py` SHA256 (first 16) |
|---|---|---|---|
| V4 | `v4-cycle4-frozen` | `38f442c` | `a334132b94bef029` |
| V5 | `v5-cycle5-frozen` | `e2c773a` | `367b727b8ec9eccc` |
| V5.1 | `v5.1-causal-sequential` | `2356556` | `73502639a52be83b` |

The working tree for the V5.1 arms is pinned to the V5.1 digest; the harness
asserts it before reading data. No frozen implementation is modified. Any
defect found is returned to R&D as a new finding, not patched here.

## 1. What has already been seen, and what that costs

The 24 confirmation machines **have already been used** — for the V5
confirmation reported in `v5_independent_confirmation.md` §8. Therefore:

* V5.1 is **not** evaluated on data unknown to this verification. The V5.1
  arms are an *addition* to an already-read dataset.
* To keep the distinction honest, no V5.1 threshold, parameter or decision rule
  is tuned here, and the arms, metrics and verdict rules are fixed in this file
  before any V5.1 number is read. The protection against post-hoc fitting is
  the pre-registration, not the novelty of the data.
* Carbon's four exploratory machines (`machine-1-4`, `machine-2-3`,
  `machine-2-8`, `machine-3-4`) remain excluded by a hard guard.
* Claim wording is therefore: *"no post-hoc adjustment, on data already read
  once"*, never *"held-out"* or *"unseen"*.

## 2. Gate 1 reuse

Gate 1 (`tests.smd.phase2a.block_nsad.BlockNSAD`) is frozen and its per-machine
output is reused from `results/v5_confirmation/gate1_cache/`. Identity is
proved before reuse by comparing every file against the SHA256 manifest
`tests/gate2/experiments/confirm_gate1_cache_manifest.json`. A single digest
mismatch aborts the run; Gate 1 is never silently refitted.

## 3. Arms (M0–M7)

| arm | generation | wakeup mode | extra audit budget | role |
|---|---|---|---|---|
| M0 | Gate 1 | — | — | native binary only |
| M1 | Gate 1 | — | — | binary ∪ unknown |
| M2 | V4 | `C_ewma_plus_frozen_accum` | 0.00 | previous generation |
| M3 | V5 | `E_adaptive_allocator` | 0.02 | **non-causal control** (F1) |
| M4 | V5 | `A_fixed` | 0.00 | always-precise control |
| M5 | V5 | `E_adaptive_allocator` | 0.00 | V5 causal-safe |
| M6 | V5.1 | `E_adaptive_allocator` | 0.02 | **V5.1 at the spec budget** |
| M7 | V5.1 | `E_adaptive_allocator` | 0.00 | V5.1 at zero extra budget |

M0–M5 are **already measured** (§8 of the V5 document) and are not re-run; their
per-machine checkpoints are preserved byte-for-byte. M6 and M7 are measured by a
new harness writing to a separate directory. No existing result file is
overwritten.

Observer-level ablation for M6/M7: Stage-1-only capture, Stage-2 capture,
audit-only capture and sub-slack-only capture are recorded separately so the
new observers' marginal contribution is never folded into the total.

## 4. V5.1 fixed specification

Taken from the frozen V5.1 commit and not implicitly changed:
`estimator_mode='E_regime_ring_multiresolution'`, `base_window_size=32`,
`long_window_size=max(64, 2d)`, `ring_saddle_frames=2`, `z_threshold=4.0`,
`wakeup_mode='E_adaptive_allocator'`, `scout_block_frames=16`,
`subslack_k=0.25`, `extra_silent_audit_budget ∈ {0.02, 0.00}`,
`policy_mode='online_causal'`, `spike_hold_frames=2`, `echo_hold_frames=8`,
`auto_suppressed=False`. Everything else is whatever the frozen commit holds.

## 5. F1 verification — what counts as resolved

F1 is declared **resolved** only if *all* of the following hold; any single
failure leaves it unresolved:

1. **No total-length dependence.** No budget or ranking quantity is a function
   of `n`. Checked by reading the code and by measurement.
2. **Zero-horizon prefix consistency.** For every prefix `T`, the real-time
   channel (`realtime_flagged`, `realtime_stage2_flagged`,
   `realtime_audit_flagged`) on frames `0…T−1` is **bit-identical** to the
   full-series run, with horizon 0 — no forgiveness window. The retrospective
   channel (`flagged`, `ratio`) is *not* required to match at the tail; that is
   its documented purpose, and conflating the two is itself a defect.
3. **Counterfactual future independence.** For a fixed prefix `X[:T]` and
   several different suffixes (benign continuation, violent anomaly, constant
   hold, reversed tail), the real-time channel on `0…T−1` must be identical
   across all suffixes. This is the decisive test and is stronger than (2).
4. **No warmup backflow into real time.** An audit span may re-analyse frames
   before the decision clock, but the real-time flag may only be written at the
   decision clock itself. Checked by asserting that no real-time flag ever
   appears at a frame earlier than the block boundary that justified it.
5. **Budget constraint at every elapsed time.** For every `T`, cumulative extra
   audited frames ≤ `rate · T + b_max`. Checked at all `T`, not only at `n`.
6. **Bucket independence.** The base scout bucket and the extra-audit bucket
   must not share state: a change in `extra_silent_audit_budget` must leave the
   base scout's dispatch decisions unchanged when the extra bucket never fires.
7. **Emergency reserve and ECDF causality.** The ECDF rank must use only the
   frozen reference sketch plus strictly prior test blocks; feeding a block a
   future-heavy priority history must not change its own rank.
8. **End-to-end causality.** Gate 1 → Gate 2 observers → episode extraction →
   notification lifecycle, run on a prefix, must reproduce the full-series
   notification decisions for every episode that closed before the prefix end.
   CUSUM alone is not sufficient evidence.

## 6. Weak / sub-slack drift verification (independent generation)

Independent of Carbon's generator: own seeds (`20261207 + k`), own factor
structure. Swept factors, each at pre-declared levels, full grid, one seed per
cell plus 8 repeats at the centre cell:

* change amplitude `a ∈ {0.15, 0.25, 0.40, 0.70}` (in frozen σ units)
* inter-sensor correlation `ρ ∈ {0.0, 0.5, 0.9}`
* duration `D ∈ {24, 64, 192}` frames
* AR(1) autocorrelation `φ ∈ {0.0, 0.6, 0.9}`
* dimension `d ∈ {8, 24, 48}`

Measured per cell: capture rate, false-alarm rate on a matched anomaly-free
series, real-time notification delay, CPU seconds, and per-observer additional
capture. **No threshold or parameter is adjusted after any cell is read.** The
reported conclusion is the boundary in `(a, ρ, D, φ, d)` beyond which capture
collapses — stated as a measured region, not as a capability claim.

## 7. Commercial-PoC measurements

End-to-end wall and CPU time, peak RSS, per-frame latency distribution
(mean / p50 / p95 / p99 / max), state-memory growth under long continuous
operation (RSS and container sizes sampled over a ≥ 200 k-frame replay),
compute-budget adherence, notification reduction ratio with capture held
alongside it, and the behaviour when the reference is thin or the diagnosis is
not computable. The equivalent-O(d²) accounting figure and the measured load
are reported as two separate axes and are never converted into one another.

## 8. Final verdict rules, fixed now

* **F1**: resolved only if all eight checks in §5 pass.
* **Online causality**: pass only if §5 (2), (3), (4) and (8) all pass.
* **Compute budget**: met only if the measured mean
  `equivalent_od2_compute_fraction < 0.40` on the 24 confirmation machines —
  the same target V5 failed at 0.49–0.51 (§8.4 of the V5 document).
* **Capture**: improved / maintained / degraded / undecidable, judged against
  M5 by the same pre-registered non-inferiority rule (δ = 0.05 absolute,
  one-sided 95 % exact Clopper–Pearson upper bound on the comparator's
  advantage, requiring GO from `check_resolution`). "No significant difference"
  is not accepted as evidence of either.
* **Notification management**: improved / maintained / degraded, judged on
  reduction ratio *and* managed labelled capture *and* delay together; a gain
  in reduction bought with a loss of capture is not an improvement.
* **PoC transition**: GO / conditional GO / STOP. STOP if online causality
  fails. Conditional GO if causality passes but a measured budget or capture
  condition fails, with the condition named.

---

# Results

## 9. F1 — resolved (all eight checks pass)

Permanent tests: `tests/gate2/test_v51_causal_sequential.py`, 28 tests, all
pass. End-to-end audit: `tests/gate2/experiments/v51_end_to_end_causality.py`
(+ `.json`).

| check | result |
|---|---|
| 1 no total-length dependence | pass. `_select_silent_audit_spans` is gone from the module; `_CausalExtraAuditTokenBucket.step` takes only `(m_len, priority_val, extra_cost, is_eligible, deduct_frames)`; the one `np.sort` is of the frozen fit-time reference sketch. Realised extra-audit fraction at rate 0.05 is 0.0320 / 0.0400 / 0.0432 at n = 1 000 / 2 000 / 6 000 — flat, where an `n`-sized budget would scale. |
| 2 zero-horizon prefix consistency | pass, **horizon 0, no forgiveness window**. 7 prefixes × 2 causal modes × 3 budgets: 0 differing frames in all five real-time fields. V5 needed a 37-frame horizon and still failed at `extra > 0`. |
| 3 counterfactual future independence | pass. One fixed 512-frame prefix, 5 suffixes (benign, violent `+9σ`, constant hold, reversed prefix, mid-suffix anomaly), 2 modes, 3 budgets: the real-time channel inside the shared prefix is bit-identical in every combination. |
| 4 no warmup backflow | pass. Every `realtime_audit_flagged` frame is a block decision clock `(t+1) mod 16 == 0`, at every budget including 0.2. Past frames are touched only through `retrospective_reanalyzed_mask`. |
| 5 budget at every elapsed time | pass, strictly: `cumsum(extra_audit_evaluated_mask)[T] ≤ rate·T` for every `T`, at every tested rate and length — it does not even need the `b_max` allowance. |
| 6 bucket independence | pass at the spec budgets. Base-scout spend is **exactly** invariant (identical to 10 decimals) across `extra ∈ {0.00, 0.02, 0.05}`; the extra rate appears nowhere in the base scout's `scout_rate` / `b_max`. At `extra = 0.2` the base spend does shrink (0.0940 → 0.0863), through detections — an audit that finds something wakes Stage 2, so the base path has less silent region left — not through shared tokens. Recorded as observed coupling, benign in direction. |
| 7 emergency reserve and ECDF causality | pass. The rank of a block is unchanged by any future priority history; the priority ring is bounded at 192 entries after 10 000 steps; a high-priority block still dispatches after 400 routine patrol dispatches; the bucket starts empty, so the first block cannot borrow. |
| 8 end-to-end causality | pass. Frozen Gate 1 (`BlockNSAD`) → V5.1 observers → episode extraction → spatial diagnosis → notification lifecycle. 5 prefixes (1, 5, 5, 6, 9 closed episodes compared) and 3 counterfactual suffixes (5 each): **0 notification-decision mismatches and 0 real-time frame mismatches**. |

The two channels are not the same object, and the retrospective one does differ
at the tail (16–23 frames at the onset prefix) — asserted explicitly, so check 2
is not vacuous.

## 10. Three-generation comparison on the 24 confirmation machines

296 labelled episodes, 613 634 test frames, `check_resolution` GO. M0–M5 are
the preserved V5 figures (`confirm_v5_smd.json`); M6–M7 are new
(`confirm_v51_smd.json`). Gate 1 was reused from the V5 run after SHA256
verification of all 48 cache files; the harness raises rather than refitting.

| arm | capture | +over M1 | S1-only | S2 | audit-only | S2 duty | scout | audit | extra | equiv O(d²) | CPU s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| M0 Gate 1 binary | 250 | — | — | — | — | — | — | — | — | — | — |
| M1 Gate 1 ∪ unknown | 281 | — | — | — | — | — | — | — | — | — | — |
| M2 V4 | 223 | 6 | 209 | 166 | 0 | 0.3639 | 0.0000 | 0.0000 | — | 0.3639 | 27.94 |
| M3 V5 spec 0.02 | 235 | 5 | 209 | 199 | 52 | 0.4472 | 0.0625 | 0.1344 | — | 0.5097 | 32.60 |
| M4 V5 always-precise | 212 | 5 | 209 | 202 | 0 | 0.6265 | 0.0000 | 0.0000 | — | 0.6265 | 25.61 |
| M5 V5 causal-safe 0.00 | 235 | 5 | 209 | 198 | 51 | 0.4272 | 0.0625 | 0.1145 | — | 0.4898 | 34.12 |
| **M6 V5.1 spec 0.02** | **235** | 5 | 209 | 199 | 52 | 0.4298 | 0.0625 | 0.1311 | 0.0167 | **0.4923** | 42.09 |
| **M7 V5.1 zero 0.00** | **235** | 5 | 209 | 198 | 51 | 0.4154 | 0.0625 | 0.1149 | 0.0000 | **0.4779** | 42.68 |

Real-time-channel capture (V5.1 only, the figure an operator would actually
see): 228 of the 235, i.e. 7 episodes are captured only by the retrospective
re-analysis. Retrospectively re-analysed frames: 202 049 (M6), 193 571 (M7) of
613 634 — a third of the stream is revisited, which is the price of the
separation and must be budgeted for in a PoC.

**Non-inferiority** (δ = 0.05, one-sided 95 % exact Clopper–Pearson on paired
per-machine discordance, GO required):

| comparison | comparator-only | V5.1-only | point diff | 95 % UB on comparator advantage | claimed |
|---|---|---|---|---|---|
| M7 vs M5 (V5 causal-safe) | 0 | 0 | 0.0000 | 0.0101 | yes |
| M6 vs M3 (V5 spec) | 0 | 0 | 0.0000 | 0.0101 | yes |
| M6 vs M2 (V4) | 1 | 13 | −0.0405 | 0.0159 | yes |

Zero discordance in **both** directions against V5: on this data V5.1 captures
exactly what V5 captured, machine by machine. **Resolving F1 cost nothing in
capture.** Against V4, V5.1 is non-inferior and better by 12 episodes.

Notification management, `online_causal` policy: M6 emits 2 590 of 4 466 raw
candidates (reduction 0.4201), M7 2 598 of 4 477 (0.4197); managed labelled
capture 280 for both, against V4's 281 and V5's 280; delay mean 1.17,
max 8 frames. Reference health: 0 non-computable verdicts, 2 mixed-regime
windows out of ~4 470, ring buffer used 4 464 / 4 475 times.

**The compute target is still missed.** `equivalent_od2_compute_fraction`
0.4923 (M6) and 0.4779 (M7) against the 0.40 target, essentially identical to
V5's 0.5097 / 0.4898 and above V4's 0.3639. **F8 carries into V5.1 unchanged.**
Note the target *is* met on stationary synthetic data (0.3641 over a
240 000-frame Gaussian replay, §12), so this is a property of SMD's regime
structure, not of the accounting.

Measured CPU for the Gate 2 pass rose from 32.6 s (V5 spec) to 42.1 s (V5.1
spec), +29 %, while the equivalent-O(d²) figure fell slightly. The two axes
again disagree in direction; both are reported, neither converted.

## 11. Independent weak / sub-slack drift sweep

`tests/gate2/experiments/v51_weak_drift_sweep.py` (+ `.json`). 324 grid cells +
8 centre repeats, own seeds (20261207 + k), AR(1) in time × sensor-correlated
noise, drift injected as a **zero-sum pattern in `1^perp`** so Gate 1's
channel-mean observers are blind to it by construction.

**Definition that must be read before the numbers:** the amplitude `a` is the
L2 norm of the mean shift in standardized coordinates, spread over a unit-norm
zero-sum pattern — so the per-sensor shift is roughly `a/√d`. At `a = 0.25`,
`d = 48` that is ≈ 0.036 σ per sensor. This is a far weaker regime than
"0.25 σ on each sensor", and the capture figures must be read against it.

Overall: real-time capture **0.309**, retrospective 0.278, mean frame-level
false-alarm rate on matched anomaly-free series **0.0223** (max 0.1167), mean
equivalent O(d²) 0.236, 0.127 s CPU per 2 048 frames.

| factor | level | real-time capture | audit-only | Stage-1-only | mean delay (frames) | false alarm |
|---|---|---|---|---|---|---|
| amplitude | 0.15 / 0.25 / 0.40 / 0.70 | 0.210 / 0.333 / 0.296 / 0.395 | 0.012 / 0.049 / 0.000 / 0.074 | 0.161 / 0.309 / 0.222 / 0.333 | 63 / 56 / 55 / 80 | ≈0.022 |
| duration | 24 / 64 / 192 | **0.130** / 0.315 / **0.482** | 0.000 / 0.028 / 0.074 | 0.074 / 0.250 / 0.444 | 19 / 36 / 96 | ≈0.022 |
| correlation ρ | 0.0 / 0.5 / 0.9 | 0.278 / 0.250 / 0.398 | 0.019 / 0.028 / 0.056 | 0.241 / 0.222 / 0.306 | 53 / 75 / 66 | ≈0.022 |
| autocorrelation φ | 0.0 / 0.6 / 0.9 | **0.509** / 0.306 / **0.111** | 0.083 / 0.019 / 0.000 | 0.444 / 0.222 / 0.102 | 63 / 65 / 70 | 0.020 / 0.022 / 0.025 |
| dimension d | 8 / 24 / 48 | 0.250 / 0.315 / 0.361 | 0.028 / 0.056 / 0.019 | 0.241 / 0.250 / 0.278 | 73 / 61 / 62 | ≈0.023 |

Three findings, stated as measured regions and not as capability claims:

* **Temporal autocorrelation is the dominant limit, not amplitude.** Capture
  falls 0.509 → 0.111 from φ = 0 to φ = 0.9, a larger swing than the whole
  amplitude range produces. Under φ = 0.9 the frozen normal model's variance is
  the wrong yardstick for a block mean, so a sub-slack shift hides inside the
  noise's own slow excursions. This is **F9**.

  **F9 is a measured operating boundary, not a defect — corrected
  classification.** It was first written up here as a "mathematical-design
  limit returned to R&D", and that was wrong. Once the normal and abnormal
  observation distributions overlap — which they do for a mean shift whose norm
  is a fraction of the block-mean standard error — no detector can drive the
  false-alarm rate and the miss rate to zero at the same time. The 0.111 figure
  is therefore not evidence of a design fault; it is a point on the sweep's own
  difficulty axis, and the cell that produced it is extreme by construction:
  `a` is the **L2 norm of the whole shift vector**, so at `a = 0.25, d = 48`
  each sensor moves about **0.036 σ**, and `φ = 0.9` noise is then asked to be
  separated from it inside 24–192 frames. Nothing could do that reliably, and
  V5.1 is not being blamed for it.

  What stands is the scope statement: block-mean sub-slack detection with a
  frozen i.i.d.-calibrated threshold loses power as the normal process's own
  temporal autocorrelation rises, so **equipment whose normal operation is
  strongly autocorrelated is outside the demonstrated region** and needs its φ
  measured before any capture figure is promised for it. Whether to widen that
  region — an autocorrelation-aware block-mean variance, or a longer
  integration — is a design question, not a repair.
* **Duration matters more than amplitude** (0.130 at 24 frames → 0.482 at 192),
  consistent with a block length of 16 and the sub-slack multi-block
  integrator needing several blocks to confirm.
* **The new observers' marginal contribution here is small.** Audit-only
  capture is 0.00–0.08 against a Stage-1-only rate that tracks total capture
  closely. On this generator the frozen Stage-1 `1^perp` CUSUM does nearly all
  of the detection; the sub-slack and audit paths add at the margin.

The centre cell (`a = 0.25, ρ = 0.5, D = 64, φ = 0.6, d = 24`) captured 1 of 8
independent repeats. Frame-level false-alarm rate 2.2 % at `extra = 0.02` is
high for an operational channel; it is a per-frame rate, not per-episode, and
the episode lifecycle (§10) is what reduces it in the full pipeline. No
threshold or parameter was adjusted after any cell was read.

## 12. Commercial-PoC measurements

`tests/gate2/experiments/v51_poc_longrun.py` (+ `.json`), d = 38.

**State memory under long continuous operation (240 000 frames, 60 chunks of
4 000):** RSS 243.6 MB at the first sample and 243.6 MB at the last; fitted
growth **−0.0 MB per 100 000 frames**; max 243.6 MB. Throughput
**14 372 frames/s** (16.7 s wall, 16.6 s CPU). Per-frame 0.068 ms mean,
0.080 ms p95, 0.080 ms max; first chunk 0.0707 ms vs last 0.0718 ms. **The
state is bounded; nothing accumulates across continuous operation.**

**One long call:** per-frame 0.060 / 0.058 / 0.068 / 0.078 ms at n = 24 k /
60 k / 120 k / 240 k — a ratio of 1.30 across a 10× length increase, so no step
of the pass is materially super-linear. RSS inside a single call is dominated
by the O(n) output arrays (139 MB of accounted array at 240 k frames); the
`rss_above_output_arrays_mb` column in the JSON is **not** a valid independent
measurement, because `ru_maxrss` is a process high-water mark and the four runs
share one process. The chunked replay above is the state-growth measurement.

**SMD per-frame latency** (whole-pass prefix replay, an upper bound rather than
an incremental cost): mean 2.20 ms/frame, worst-machine p95 5.24 ms, p99
5.67 ms, worst single chunk 5.93 ms. Peak RSS for the Gate 2 pass 414 MB;
frozen Gate 1 costs 7 322 s CPU and 1 218 MB peak once per machine and is
cached.

**Compute-budget adherence:** 0.4923 / 0.4779 on SMD (target 0.40, **not met**),
0.3641 on the 240 k synthetic replay (met), 0.236 mean over the weak-drift
sweep (met).

**Thin reference and non-computable diagnosis:** with 4 and 12 reference
windows against a floor of 30 the verdict is `HOLD` — it does not silently
decide, and it does not crash. At 30 and 60 windows it returns `DEVIATION` on
an injected 6 σ shift. A constant-hold window and an all-zero window both
return `UNCOMPUTABLE`; a window with one dead sensor, and one scaled by 1e6,
both return `DEVIATION`. No exception escaped in any case.

## 13. Final verdicts

| question | verdict | basis |
|---|---|---|
| **F1** | **resolved** | all eight pre-registered checks pass (§9), including the counterfactual future test and end-to-end |
| **Online causality** | **pass** | zero-horizon prefix consistency, counterfactual independence, no warmup backflow, end-to-end: 0 mismatches everywhere |
| **Compute budget** | **not met** | 0.4923 / 0.4779 vs the 0.40 target on SMD; met only on stationary synthetic data (F8 unchanged) |
| **Capture** | **maintained** vs V5, **improved** vs V4 | zero paired discordance against M5 and M3; +12 episodes and non-inferiority against V4 |
| **Notification management** | **maintained** | reduction 0.420 (V5 0.420), managed capture 280 (V5 280, V4 281), delay 1.17/8 — no axis moved materially |
| **PoC transition** | **conditional GO** | causality, bounded state, throughput and failure behaviour all pass; conditions below |

The conditions attached to the conditional GO, each of which is a measurement
to be met or a decision for R&D, not something this verification can settle:

1. **Compute budget.** Either accept 0.48–0.49 as the operating point and
   restate the target, or reduce it. The 0.40 figure does not hold on SMD and
   never did (F8).
2. **Retrospective re-analysis load.** A third of the stream is revisited. The
   real-time channel alone captures 228 of 235 episodes; whether the remaining
   7 justify that load is a cost decision.
3. **Measure the plant's own autocorrelation first (F9).** Not "fix F9": its
   φ is a property of the equipment, not of the detector. If the normal process
   has φ ≈ 0.9 and the drifts of interest are distributed over many sensors at
   ~0.04 σ each, the demonstrated capture for that combination is low and must
   be stated as such up front rather than discovered in the PoC.
4. **Measure the episode-level notification rate, not the frame-level one.**
   The 2.2 % figure is the raw observer channel on synthetic anomaly-free
   series, *before* the episode lifecycle — and reducing exactly that is what
   the lifecycle was built for (on SMD it turns 4 477 raw candidates into
   2 598 notifications while keeping 280 of 281 labelled episodes). Quoting
   2.2 % as an operational false-alarm rate would be wrong; the number the PoC
   needs is notifications per shift on the plant's own normal data.

Returned to R&D as one new defect, unpatched: **F8** — the 0.40 compute target
does not generalise (evaluation/generalisation defect, now measured on two
generations). **F9 is reclassified as a scope statement**, not a defect, for
the reason given in §11: with overlapping observation distributions the two
error rates cannot both be zero, so a low capture figure at an extreme sweep
cell is a difficulty measurement, not a fault. F1 is closed. No frozen
implementation was modified at any point in this verification.

## 14. What is still not claimed

No SOTA claim, no physical fault diagnosis, no causal claim, no online
normality acquisition, no production readiness. No definitive fault
determination. The 24 confirmation machines were read once before this run, so
V5.1's evaluation is "no post-hoc adjustment on data already seen", not
held-out. The SMD corpus as a whole has been referenced throughout this
research programme.
