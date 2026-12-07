# V5 independent confirmation — pre-registration and findings

Verification of `v5-cycle5-candidate` (`e2c773a`) against `v4-cycle4-frozen`
(`38f442c`), by a party that did not design either. Nothing in
`lambda3_detector/` or in the frozen NSAD core is modified by this work: where a
defect is found it is recorded and returned to development, never patched here.

Pinned by SHA, not by branch. `v4 = 38f442c`, `v5 = e2c773a`.

## 1. What is being verified, and what is not

Three claims, held apart:

1. **complementary deviation capture** by different mathematical observers;
2. **adaptive compute allocation**;
3. **operational load reduction** by episode-level notification management.

No single anomaly-detection number stands for all three, and none of them is a
claim about physical faults. The SMD labels are annotator judgements.

## 2. Confirmation data, fixed before any run

The four machines Carbon used in Cycles 1–5 are **excluded**:
`machine-1-4`, `machine-2-3`, `machine-2-8`, `machine-3-4`.

The remaining **24** machines are the confirmation set. They were not used in
V5's design. They are *not* claimed to be unseen by the research programme as a
whole: earlier NSAD phases (`smd_phase1`, `smd_phase2a/b`) read them.

## 3. Arms

| arm | definition |
|---|---|
| M0 | frozen Gate 1, native `binary` only |
| M1 | frozen Gate 1, `binary \| unknown` (state ∈ {1,2}) |
| M2 | V4 frozen architecture (`D_multiresolution` + `C_ewma_plus_frozen_accum`) |
| M3 | V5 frozen architecture (the §6 spec below) |
| M4 | V5 with Stage 2 always on (`A_fixed` wakeup) — the always-precise control |
| M5 | V5 adaptive allocation (`E_adaptive_allocator`) |

M0 and M1 are separated deliberately: Gate 1's existing `unknown` path already
captures episodes, and credit for a capture must not be given to a new observer
when the old path had it. Every "additional capture" figure in this document is
measured **against M1**, not against M0.

## 4. V5 specification, taken from the frozen commit

`estimator_mode='E_regime_ring_multiresolution'`, `base_window_size=32`,
`long_window_size=max(64, 2d)`, `ring_saddle_frames=2`, `z_threshold=4.0`;
`wakeup_mode='E_adaptive_allocator'`, `scout_block_frames=16`,
`subslack_k=0.25`, `extra_silent_audit_budget=0.02`;
`policy_mode='online_causal'`, `spike_hold_frames=2`, `echo_hold_frames=8`,
`auto_suppressed=False`. Everything else is read from the frozen commit and is
not changed.

## 5. Metrics, as independent axes

Reported separately, never fused: labelled episode capture; additional capture
attributable to each new observer (against M1); notification count and
reduction ratio; notification delay distribution; Stage 2 duty cycle;
`equivalent_od2_compute_fraction`; measured CPU seconds and peak RSS; overlap
and complementarity between diagnosers; reference health and the
non-computable rate.

`equivalent_od2_compute_fraction` is an **arithmetic** compute equivalent and is
never reported as, or compared with, measured wall time. Both are given.

Carbon's threshold `equivalent_od2_compute_fraction < 0.40` is a declared
verification target.

## 6. Non-inferiority, defined before the run

Units are labelled episodes. For each episode, capture is binary under each arm.
For the pair (M2 = V4, M3 = V5) let `b` be the count captured by V4 only and `c`
by V5 only, out of `N` episodes.

- **Margin: δ = 0.05** of episodes, absolute, pre-registered here.
- **Estimator:** the paired difference `(b − c)/N`, with a one-sided 95 % upper
  bound from the exact Clopper–Pearson interval on the discordant proportion.
- **Non-inferiority is claimed only if that upper bound is below δ.**
  "No significant worsening" is explicitly **not** accepted as evidence; a wide
  interval that merely fails to exclude equality is reported as inconclusive.
- If `check_resolution` on the confirmation set returns STOP, the comparison is
  reported as under-resolved and **no** non-inferiority claim is made.

## 7. Defect classification, fixed before the run

Every finding is filed as exactly one of: a defect of the **mathematical
design**; a defect of the **implementation**; a defect of the **evaluation
harness**; or **insufficient data or reference**. Frozen results are kept. The
algorithm is not corrected during verification; a correction is a new
generation, verified on data this generation did not use.

---

# 8. Findings from reading and from counterexample search

## F1 — the extra silent-audit budget is not online-causal (design defect)

**Classification: defect of the mathematical design.** Not an implementation
slip: the pass is *specified* as a budget allocation over candidate blocks, and
a global allocation needs the whole series.

`TwoStageOrthoCUSUM.score_series`, modes D and E, after the token bucket has
run, spends any `extra_silent_audit_budget` through a second pass that

1. sizes the budget as `extra_frames = round(extra_budget * n)` with `n` the
   **total** series length, and
2. ranks every remaining candidate block by `sorted(rem_cands, key=-priority)`
   over the **whole series** before filling the budget.

So whether block `m` is audited depends on the priority of blocks that have not
happened yet. Measured by prefix equivalence
(`tests/gate2/experiments/v5_causality_audit.py`, forward horizon 37 frames):

| wakeup mode | extra budget | prefix-equivalent |
|---|---|---|
| `A_fixed` | 0.0 | **yes** |
| `B_ewma` | 0.0 | **yes** |
| `C_ewma_plus_frozen_accum` | 0.0 | **yes** |
| `D_budgeted_audit` | 0.0 | **yes** |
| `D_budgeted_audit` | 0.05 | **no** |
| `E_adaptive_allocator` | 0.0 | **yes** |
| `E_adaptive_allocator` | **0.02 (the v5 spec)** | **no** |
| `E_adaptive_allocator` | 0.05 | **no** |

The divergences are not rounding: for D at 0.05, 48 of 259 compared frames of
`stage2_evaluated_mask` differ at `T = 300`; for E at 0.02, 4–5 frames differ at
each of `T = 500, 650, 700`.

**What this does and does not impeach.** The v5 token-bucket allocator itself —
the part Carbon presents as the causal advance, with the sequential bucket whose
state depends only on past blocks — **is** prefix-equivalent, and so is the
whole of Mode E at `extra = 0.0`. The defect is confined to the optional extra
pass. But `extra_silent_audit_budget = 0.02` is in the v5 specification given to
this verification, so the specified configuration is not online-causal.

Carbon's own headline Mode E figures were produced with `extra = 0.0` (the
exploratory harness passes `0.05` only to `D_budgeted_audit`), so the reported
`equivalent_od2_compute_fraction = 0.3424` does not rest on the non-causal path.
The budget-curve rows at `0.02` and above do.

This verification does not fix it. The confirmation run therefore reports the
specified configuration (M3, `extra = 0.02`) **and** the causal-safe one
(M5, `extra = 0.0`) side by side, so that the cost of the defect is visible
rather than argued.

## F2 — the stream index really is the streaming ring buffer (claim upheld)

`CausalRegimeStreamIndex` claims to be an exact causal equivalent of
`CausalRegimeRingBuffer`. The obvious attack is the ring's FIFO eviction: the
index keeps all history, the ring keeps `_buf_limit = max(2 w_l + w_s, 128)`
frames per regime. **The attack fails, and for a reason worth recording:** a
query needs at most `w_l` background frames before `episode_start` plus at most
`w_l` active frames after it, and `2 w_l + w_s` is wide enough that a frame the
query could still ask for has not yet been evicted. The sizing is what makes
the equivalence true.

Confirmed empirically: 2 804 randomised queries over 40 worlds with random
`d`, `K`, dwell, capacities, saddle, clean-mask density and episode starts —
**0 divergences** in indices, windows, or active/background counts. A 12-world
version is frozen in `tests/gate2/test_v5_independent_confirmation.py`, which
also pins the sizing inequality that the argument depends on.

## F3 — no false time coupling across a splice (claim upheld, and load-bearing)

The lag-1 channel takes differences only where `k_seq` agrees **and**
`frame_indices` are adjacent. Measured on a window spliced from frames 0–15 and
900–915: `n_adjacent_lag1_pairs = 30 = W − 2`, exactly one pair fewer than a
contiguous window, and the one dropped is the splice. Passing no indices uses
the splice pair and changes `log_eta_b` — so the mask is not decoration.

Verified too that every `_raw_for_regime_seq` call inside `diagnose` passes
`frame_indices`, by parsing the function rather than reading it, and that the
ring path feeds its own `short_indices` / `long_indices`. A 5 000-frame gap
inside one regime raises neither temporal channel.

## F4 — the clean background ring is not self-poisoned (claim upheld)

A 30-frame burst at +25 σ marked `is_clean_background=False` does not appear in
the clean pool (max |x| < 10 there) while remaining in the settled pool
(max |x| > 20): the burst is observed at full power and simply not used as
background. A post-burst query at `eval_t = 380, episode_start = 370` draws no
background frame from the burst interval.

## F5 — regime correction does not absorb a true deviation (claim upheld)

The adversarial case is a chimera: regime 0's mean with regime 1's coupling,
normal under neither reference. With two normal regimes fitted, the diagnosis
returns `DEVIATION`, and the uncorrected GMM view is retained in the ledger
whatever the correction chose. The code reaches `chosen_ev = ev_cov` only on the
`location_hijack` branch, where the mean has moved and the covariance has not.

## F6 — whitening and orthogonal projection are consistent (claim upheld)

`helmert_basis(d)` is orthonormal to 1e-12 for `d ∈ {2, 3, 8, 37}`, sums to zero
by column, and its projector annihilates `1_d` exactly while fixing any
zero-sum vector. `project_then_whiten` and `whiten_then_project` are measurably
different operators — the mode distinction is not empty — and
`project_then_whiten` is exactly common-mode invariant (max |Δratio| < 1e-10
under a `+9.25 · 1_d` shift), a property that survives the v5 allocator.

## F7 — the compute accounting is arithmetically honest (claim upheld)

`equivalent_od2_compute_fraction == stage2_active_fraction +
coarse_scout_od2_fraction` to 1e-9 in every mode, and the scout term equals
`ceil(n / L) / n` exactly, which is the cost of one block-mean O(d²)
evaluation per block. The adaptive arm's Stage-2 duty cycle is strictly below
the always-on arm's, and a larger requested extra budget never reduces the
realised audit fraction. This is an identity check on the accounting, not
evidence about wall time; measured CPU seconds are reported separately.
