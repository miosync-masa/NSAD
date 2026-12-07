# NSAD V5.2 — final independent QA before the plant PoC (pre-registration)

**This file is written and committed before any V5.2 result of mine is read.**
The conditions below are fixed here. Carbon's own result files
(`tests/gate2/experiments/v52_*.json`) are deliberately not opened, and
Carbon's test suite is not run as evidence, until this is committed.

## 0. Pinned artefacts

| generation | ref | commit | module digests (SHA256, first 16) |
|---|---|---|---|
| V5.1 baseline | `v5.1-frozen` | `2356556` | `ortho_cusum.py` = `73502639a52be83b` |
| V5.2 under test | `v5.2-stateful-streaming` | `44ad3bf` | `ortho_cusum.py` = `73502639a52be83b` (**unchanged**), `streaming_engine.py` = `8e0d1b51f7434a15` |

V5.2 is **purely additive**: the only non-test source change from V5.1 is the
new `lambda3_detector/gate2/streaming_engine.py` plus 27 lines of
`__init__.py` exports. `ortho_cusum.py`, `spatial_moment.py`,
`episode_triage.py` and `direct_structural.py` are byte-identical to the V5.1
frozen tag — verified by digest, and re-verified by each harness before it
reads data. That makes the V5.1 batch path a valid reference oracle rather
than a moving target.

Every harness asserts both digests and aborts on a mismatch. No frozen
implementation is modified. A defect found is classified and returned, never
patched here.

## 1. Scope, fixed now

This is an **implementation-equivalence and operational-robustness** QA, not a
detection-performance study. Specifically out of scope, and **not** to be
re-filed as new defects:

* **F8** — the `equivalent_od2_compute_fraction < 0.40` design target is
  already recorded as not met (0.478–0.492 on SMD). Re-measured here only as a
  regression check against V5.1's own number, never as a new finding.
* **F9** — weak-drift detection degrades under temporal autocorrelation. Already
  recorded as an applicability boundary, not a defect.
* The internal observers' **frame-level** flag rate and the final
  **notification** false-report rate are different quantities and are never
  compared with each other or substituted for each other.

New findings are classified as exactly one of: **implementation defect** /
**specification inconsistency** / **design-target shortfall** /
**applicability boundary** / **further research question**.

## 2. Equivalence — what counts as pass

The oracle is the V5.1 batch pipeline on the same frozen models: Gate 1
`RegimeAwareDetector.predict`, `TwoStageOrthoCUSUM.score_series`,
`diagnose_episodes`, `simulate_episode_management(policy_mode='online_causal')`.

Chunking, seeds and anomaly placement are **chosen independently here**, not
taken from Carbon's tests:

* chunk schedules: 1 frame; fixed 7, 13, 16, 64, 333 (deliberately including
  lengths coprime to the 16-frame scout block and to the 32-frame window);
  random chunk lengths drawn uniformly from 1–97 with my own seeds
  (`52_000 + k`); one adversarial schedule that places a boundary inside every
  injected anomaly.
* seeds: `20261207 + k`, independent of Carbon's.
* anomaly placement: onsets chosen to land on a scout-block boundary, one frame
  before it, one frame after it, inside the Stage-2 warmup, and straddling a
  chunk boundary.

Fields required to agree, and the tolerance:

| group | fields | tolerance |
|---|---|---|
| Gate 1 | `score`, `binary`, `unknown_mask`, `regimes`, `severity_margin`, every `per_scorer` array (jump, gradual, structural, structural_drift, **kernel**, reconstruction) | floats `atol=1e-9, rtol=1e-9`; ints/bools exact |
| Gate 2 | `stage1_ratio`, `realtime_stage2_ratio`, `realtime_ratio`, `realtime_flagged`, `realtime_stage2_flagged`, `realtime_audit_flagged`, `frozen_cumulative_ledger`, `dominant_sensor`, `dominant_sign` | floats `atol=1e-9`; bools/ints exact |
| episodes | the set of `(start_frame, end_frame, primary_mechanism)` | exact |
| notifications | the set of `(start_frame, action, emits_notification, notification_frame)` | exact |

The **degree-3 polynomial kernel** moment-tensor contraction gets its own
check, because an incremental contraction is where an algebraic rewrite is most
likely to be only approximately equal: agreement is asserted against the batch
scorer at `atol=1e-9` **and** the relative error is reported at `d ∈ {8, 38}`
and over 10⁵ frames to show it does not drift with frame count.

Pass requires **zero** disagreeing fields across every chunk schedule. A
difference confined to floating-point associativity is still reported, with its
magnitude, and is a pass only if it is below the stated tolerance.

## 3. Notification time — recorded vs delivered

`EpisodeLifecycleDecision.notification_frame` is the **recorded** causal frame.
The **delivered** time is the chunk in which the decision appears in
`emitted_notifications`. These are measured separately:

* **Causality requirement (pass/fail):** for every emitted notification,
  `delivery_last_valid_index >= notification_frame`. A delivery that precedes
  its own recorded frame would mean the engine used a frame it had not yet been
  given.
* **Operational latency (measured, not pass/fail):** the distribution of
  `delivery_last_valid_index - notification_frame`, per chunk schedule. Under
  1-frame chunking this must be 0; under a 333-frame chunk it is bounded by the
  chunk length, and that is the real figure a plant integrator needs.

## 4. Zero-horizon causality of the streaming engine

The V5.1 counterfactual test, re-run through V5.2: one fixed prefix, five
different futures (benign, violent, constant hold, reversed prefix, mid-suffix
anomaly), with the real-time arrays and the emitted notifications inside the
shared prefix required to be bit-identical. Also prefix truncation at
horizon 0. Retrospective `RetrospectiveSpanUpdate` output is checked separately
and is *allowed* to differ beyond the prefix — conflating the two would make
the test vacuous.

## 5. Long-run operation and state memory

Independently generated 1 050 000-frame replay (my seeds, my regime schedule),
observer-only and end-to-end measured **separately**, and **dynamic state
memory** (`state_memory_bytes()` and the engine's own containers) reported
separately from **process RSS**.

Pass conditions:

1. **True state inheritance, no full-history recompute.** Per-chunk wall time
   must not grow with the number of frames already processed: the fitted slope
   of chunk time against cumulative frames must be statistically flat, and the
   ratio of the last decile's mean chunk time to the first decile's must be
   < 1.5. A full-history recompute would show a linear ramp.
2. **Bounded state.** `state_memory_bytes()` must have a fitted growth below
   1 KB per 100 000 frames and an absolute ceiling; RSS is reported alongside
   but is not the criterion, since Python's allocator and the O(n) output
   arrays of a long chunk both inflate it.
3. **Stress cases**, each measured for state growth, chunk time and
   notification count: (a) a single anomaly held continuously for 200 000
   frames; (b) a regime transition every 40 frames for 200 000 frames;
   (c) a notification storm — alarms dense enough to keep the hold/ticket
   machinery saturated.
4. **Cumulative extra-audit budget adherence at every elapsed time**, as in
   V5.1: `cumulative extra-audit frames <= rate · T` for every `T`, measured
   from the streaming counters rather than from a whole-series mask.

Also measured: CPU time, frames/s, and the per-frame latency distribution
(mean, p50, p95, p99, max) for 1-frame chunking, which is the genuine online
cost rather than a prefix-replay upper bound.

## 6. Operational robustness — independent counter-example search

1. **Process restart** by `subprocess`, at three points chosen to be hostile:
   mid-anomaly, mid-scout-block (a partial block of 1…L−1 frames outstanding),
   and mid-notification-hold. Restarted output must be bit-identical to the
   uninterrupted run, and **no notification may be duplicated or lost** across
   the restart — checked as a set comparison on
   `(episode start_frame, action, notification_frame)`, not as a count.
2. **Checkpoint save/restore equivalence** including `include_fitted_models`
   both ways.
3. **Corruption**: a flipped byte in the payload, a truncated file (simulating
   a kill during write), an empty file, and a checkpoint from a different
   format version. Each must raise, not silently continue.
4. **Mismatch**: a checkpoint restored against a different fitted Gate 1 model,
   different `extra_silent_audit_budget`, and a different feature count.
   Required: it fails loudly or is demonstrably consistent — silently
   continuing with the wrong model is an implementation defect.
5. **Corruption detection vs authenticity.** The checkpoint stores a SHA256 of
   its own payload inside the same envelope and loads with `pickle`. This
   detects accidental corruption. It provides **no** authenticity guarantee
   against a deliberately altered file, because the digest can be recomputed by
   whoever altered it, and `pickle.loads` of an attacker-controlled file is
   arbitrary code execution. This is to be verified by demonstration and
   recorded as a specification boundary for the PoC, with the mitigation named
   (a keyed MAC or a signature over the payload, and treating checkpoint files
   as trusted-path only). It is **not** patched here.
6. **Input pathologies**: `NaN`/`Inf` rows, whole missing chunks, a
   communication gap longer than `comm_loss_gap_multiplier · dt`, duplicate
   frame ids, out-of-order frame ids and timestamps, and recovery afterwards.
   Required: `normal_confirmed_mask` is **never** True on an unobservable or
   held frame — "cannot observe" must never be reported as "normal" — and no
   internal CUSUM, EWMA, token-bucket or ring state is advanced by a rejected
   frame (checked by comparing state bytes and subsequent output against a run
   in which the bad rows were simply absent).

## 7. Real-data equivalence, 24 SMD confirmation machines

Not a detection-performance evaluation: an implementation-equivalence check
under the already-fixed V5.1 evaluation conditions. The frozen Gate 1 model is
needed in-process for streaming, so it is refitted per machine; before use, its
predictions are compared against the preserved
`results/v5_confirmation/gate1_cache/` entries (SHA256-verified against
`confirm_gate1_cache_manifest.json`). **If the refit does not reproduce the
cached predictions exactly, Gate 1's fit is not deterministic and that is
itself a finding** — it would mean every earlier result is conditioned on an
unrecorded random state. No existing result file is overwritten; V5.2 output
goes to its own directory and its own JSON.

Per machine, the comparison is the §2 field set under one fixed 97-frame chunk
schedule plus one random schedule, reported as number of machines with zero
disagreement and, for any disagreement, the field and magnitude.

## 8. Deliverables and verdict rules, fixed now

Each of the following is reported as **pass / fail / undecidable**, with
undecidable used when the measurement could not be made rather than as a hedge:

mathematical equivalence · online causality · state-memory boundedness ·
long-run continuous operation · restart continuity · operational robustness ·
real-data equivalence · plant-PoC transition.

PoC transition is **fail** if equivalence or causality fails. It is
**conditional** if a robustness or specification boundary remains open, with
each condition named. For the Japanese technical specification that follows,
this file also records: the confirmed interface, the fixed parameter values, the
measured performance figures with their measurement conditions, and the
applicability boundaries — so the spec can be written from the record without
re-deriving anything.
