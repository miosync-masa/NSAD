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
