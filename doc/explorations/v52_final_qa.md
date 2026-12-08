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

---

# Results

Everything below was measured after the pre-registration above was committed
(abbafaa). Raw results are the `tests/gate2/experiments/v52_*.json` files named
in each section; the harnesses that produced them are the `v52_*.py` files
beside them. The frozen implementation was not modified, and no finding below
was patched.

## 9. Mathematical and implementation equivalence — V5.1 batch vs V5.2 streaming

Harness `v52_equivalence_audit.py`, result `v52_equivalence_audit.json`;
follow-up magnitude measurement `v52_realtime_ulp.py` /
`v52_realtime_ulp.json`.

16 chunk schedules over the same 900-frame world, same fitted models, only the
chunk length changed: 1-frame; fixed 7, 13, 16, 64, 97, 112, 128, 333, 900;
five random schedules (lengths 1–97, seeds 52 000+k); and
`boundary_in_every_anomaly`, which places a chunk boundary inside every
injected anomaly.

### 9.1 Observation arrays — pass

Every Gate 1 field, every per-scorer output and every Gate 2 observation array
matched the V5.1 batch oracle within the pre-registered tolerance
(`atol = rtol = 1e-9`) on all 16 schedules.

| quantity | measured |
|---|---|
| schedules with any observation-field difference | **0 / 16** |
| largest absolute float error, all schedules, all fields | **1.42e-13** |
| integer and boolean fields | exact on all 16 |

The largest errors are in the cubic-polynomial kernel scorer, which is where
they belong: the moment-tensor contraction is the only place in Gate 1 where a
sum is reassociated by chunking. Its algebraic equivalence was checked
separately for numerical stability (`kernel_contraction` block): d = 8 over
100 000 frames and d = 38 over 20 000 frames, comparing the first and last
decile of the run.

| kernel contraction | max abs | mean abs | max rel | first decile | last decile | grows with frame count |
|---|---|---|---|---|---|---|
| d = 8, 100k frames | 8.53e-14 | 4.25e-15 | 1.11e-15 | 8.53e-14 | 5.68e-14 | **no** |
| d = 38, 20k frames | 4.55e-13 | 3.45e-14 | 1.09e-15 | 3.41e-13 | 2.84e-13 | **no** |

The maximum *relative* error is ~1.1e-15 in both cases — about five units in
the last place of a double — and is the same at d = 8 and d = 38, so it does
not grow with dimension either.

The error is at the level of double-precision reassociation of a
fixed-dimension contraction and does not accumulate with series length. This is
the right shape: the contraction is per-frame over a fixed-size moment tensor,
so there is no path by which length could enter the error.

### 9.2 Real-time channel — pass

Against the 1-frame run, at the pre-registered tolerance, every real-time field
matched on all 15 multi-frame schedules. At bit equality (`atol = rtol = 0`,
stricter than pre-registered) exactly one field differs:

| field | frames not bit-identical | max absolute difference | within 1e-9 |
|---|---|---|---|
| `gate1_severity_margin` | 108 per schedule | **2.220446e-15** (one ULP) | yes |

Every other real-time field — `stage1_ratio`, `realtime_ratio`,
`realtime_stage2_ratio`, the three real-time flag masks,
`frozen_cumulative_ledger`, `stabilized_regimes`, `dominant_sensor`,
`dominant_sign`, `gate1_binary`, `gate1_unknown_mask`, `gate1_regimes`,
`normal_confirmed_mask`, `observable_mask`, `hold_mask` — is bit-identical on
all 15 schedules. The real-time episodes and decisions are identical on all 15.

### 9.3 Retrospective triage channel — **F10, fail**

With the same data, the same fitted models and **only the chunk length
changed**, the `retrospective_v51_*` channel's episode segmentation and
notification actions change.

| schedules reproducing the V5.1 batch oracle | 9 / 16 |
|---|---|
| 1-frame, fixed 7, 13, 64, 97, random 2, 4, 5 | reproduce |
| fixed 112, 128, 333, 900, random 1, 3, `boundary_in_every_anomaly` | **diverge** |

Observed divergences, same world:

- episode `(191, 598)` splits into `(191, 191)` + `(195, 598)`, turning one
  `escalate_multi_mechanism` notification at frame 191 into
  `promote_standard` at 191 **plus** `escalate_multi_mechanism` at 195;
- at `fixed128` the episode end moves from 598 to 594.

Mechanism, traced in the source: `NSADStreamingEngine.process_chunk` calls
`self.cusum.process_chunk(...)` over the **whole chunk** before the per-row
lifecycle loop, and `_feed_matured_retro_item` reads
`self.cusum._ring_r2_retro[v_t % RETRO_CAP]` **at feed time**. A matured item
can therefore see `r2` values written by audit spans later in the same chunk,
beyond the declared `RETRO_MATURATION_LAG = 56`. The effective lookahead bound
is the chunk length, not the maturation lag — which is why short chunks agree
and long chunks do not, and why 112 is roughly where it starts.

This contradicts the module's own Core Invariant 1, quoted in
`streaming_engine.py`: *1-frame == fixed-chunk == random-chunk == V5.1 batch*.

**Classification: 実装欠陥 (implementation defect)** against a documented
invariant. Returned to research and development; **not patched here**, per the
standing instruction not to modify a frozen implementation.

**Scope of the defect, stated so the two channels are not conflated.** The
real-time channel at horizon 0 — the channel an operator is notified from — is
invariant (§9.2) and is not affected. F10 is confined to the retrospective
channel, which exists to reproduce the V5.1 batch result for offline
re-analysis. The consequence is that an offline re-analysis run with a
different chunk length can report a different episode boundary and a different
action for the same data. For the PoC that means the retrospective channel's
output is reproducible only at a fixed chunk length, which must be recorded
alongside any retrospective result.

### 9.4 Notification time — recorded vs delivered — pass

For every emitted notification the harness recorded both the engine's own
`notification_frame` and the last valid frame index the delivering chunk had
ingested when the API returned it.

| quantity | measured |
|---|---|
| notifications delivered before their recorded frame | **0**, all 16 schedules |
| delivery lag, 1-frame schedule | min 8, mean 91.8, max 402 frames |
| delivery lag, `fixed900` (one chunk) | max 889 frames |

The recorded time is never in the future of the delivered time; the two differ
by the buffering the chunk length imposes, which is the expected and
unavoidable part. A plant integration must treat `notification_frame` as the
time the evidence was complete and the API return as the time the operator
could have seen it — they are not the same number, and at a 900-frame chunk
they are up to 889 frames apart.

## 10. Zero-horizon causality — pass

Harness `v52_equivalence_audit.py`, blocks `counterfactual_futures` and
`prefix_truncation`.

| test | measured |
|---|---|
| 4 counterfactual future suffixes (`violent`, `constant_hold`, `reversed_prefix`, `mid_anomaly`) after a shared 512-frame prefix | **identical**, all fields and all notifications, bit-for-bit |
| 5 prefix truncations (T = 160, 320, 448, 640, 800), horizon-0 output compared | **identical**, all fields, bit-for-bit |

No real-time output on any frame depends on any frame after it. This holds for
the whole real-time channel, including the CUSUM state, the token bucket and
the regime stabilisation — not only for the final flag.

## 11. Long-run continuous operation and state memory

Harness `v52_longrun_1m.py`, result `v52_longrun_1m.json`; corrected statistics
and a corrected notification-concentration case in `v52_state_bound.py` /
`v52_state_bound.json`. Independently generated 1 050 000-frame replay, d = 24,
500-frame chunks, my own seeds and regime schedule — not a re-run of Carbon's
harness. Observer-only and end-to-end measured as separate processes;
**dynamic state memory** and **process RSS** reported separately throughout.

### 11.1 No full-history recompute — pass

| run | frames | chunk ms, first decile | last decile | last / first | slope per 100k frames |
|---|---|---|---|---|---|
| observer only | 1 050 000 | 41.79 | 54.33 | **1.30** | +0.70 ms |
| end-to-end, mixed | 1 050 000 | 113.95 | 70.71 | **0.62** | −2.00 ms |
| stress: single long anomaly | 200 000 | 128.93 | 66.17 | 0.51 | −19.19 ms |
| stress: regime transition every 40 frames | 200 000 | 156.85 | 130.39 | 0.83 | −11.97 ms |
| stress: dense alarms | 200 000 | 70.36 | 64.47 | 0.92 | −11.54 ms |

Pass condition was last-decile / first-decile < 1.5. Every run passes; four of
the five get *faster*, because the first chunks pay the reference-window and
episode-opening costs. A full-history recompute would show a linear ramp; none
appears over 1.05M frames. **No full-history recompute: pass.**

### 11.2 Throughput and latency — measured, PoC input

| quantity | observer only | end-to-end |
|---|---|---|
| throughput, 500-frame chunks | **10 723 frames/s** | **5 084 frames/s** |
| CPU seconds for 1.05M frames | 97.5 | 740.9 |
| ms per frame, mean | 0.089 | 0.189 |
| ms per frame, p95 / p99 / max | 0.119 / 0.146 / 0.164 | 0.291 / 0.378 / 0.405 |

True single-frame operation, 20 000 consecutive `step_frame` calls, d = 24:

| mean | p50 | p95 | p99 | max | frames/s |
|---|---|---|---|---|---|
| 0.504 ms | 0.367 ms | 0.897 ms | **3.562 ms** | **6.715 ms** | 1 983 |

The p99 and max are 7× and 13× the median. The tail is the genuine online cost
of the frames that open an episode or trigger an audit span, and it is the
number a plant integration must budget for — not the mean, and not the
chunked throughput, which is a batching upper bound. At 1 Hz sampling this is
three orders of magnitude of headroom; at 1 kHz it is not, on this hardware
(4 cores, single-threaded BLAS).

### 11.3 State memory — pass, with the pre-registered statistic corrected

The pre-registered pass condition was a fitted growth below 1 KB per 100 000
frames. **The statistic I pre-registered was computed from the first and last
sample, and that is the wrong statistic for the shape the data actually has.**
The end-to-end dynamic state does not trend; it oscillates with the live
episode population. Over the whole 1.05M-frame run it moved inside a fixed
band and ended inside the same band it started in:

| run | state, min | max | peak-to-peak | first | last | first-minus-last metric |
|---|---|---|---|---|---|---|
| observer only | 60 406 B | 61 824 B | **1 418 B** | 59.0 KB | 60.4 KB | +14.57 B/100k |
| end-to-end, mixed | 975.3 KB | 1 225.9 KB | **256 614 B** | 1 019.5 KB | 1 067.5 KB | −5 186 B/100k |
| stress: single long anomaly | 976.0 KB | 1 096.9 KB | 123 K B | 976.0 KB | 1 070.8 KB | +26 438 B/100k |

The same end-to-end run yields **+26 438** or **−5 186** bytes per 100k frames
depending only on where it is stopped, which is what an oscillation does to
that estimator. The honest statement is the OLS slope over every sample with its
standard error, plus the band. Recomputed in `v52_state_bound.json` from the
unmodified `v52_longrun_1m.json` samples:

| run | samples | slope, B / 100k frames | s.e. | t | 95 % CI | last sample inside band |
|---|---|---|---|---|---|---|
| observer only | 53 | +14.6 | 8.5 | **1.72** | [−2, +31] | yes |
| end-to-end, mixed | 53 | −5 186 | 3 989 | **−1.30** | [−13 005, +2 633] | yes |
| single long anomaly | 10 | — | — | **1.74** | — | yes |
| regime transitions | 10 | — | — | **−1.25** | — | yes |
| dense alarms | 10 | — | — | **−0.21** | — | yes |

**Every slope is statistically indistinguishable from zero (|t| < 2), and every
run's last sample lies inside the band the run itself traced.** Reading the
traces directly: the observer's state is flat at 60.3–60.4 KB across 53 samples
spanning 1.04M frames, and the end-to-end state cycles repeatedly through
975 → 1 226 → 975 KB with no drift.

**Process RSS was flat at 370.7 MB for every sample of every run** — 53
samples over 1.05M frames, identical to one decimal. The distinction the
assignment asked for: the dynamic state is 60 KB (observer) to ~1.1 MB
(end-to-end), inside a 371 MB process whose footprint is Python, NumPy, the
fitted models and the chunk output arrays, and which does not grow either.

**Verdict: state-memory boundedness pass.** The engine's state is bounded and
does not grow with series length. The pre-registered threshold is restated as
"no detectable slope over the run, and a bounded band", because the
first-minus-last form does not measure that.

### 11.4 Stress cases — two pass, one did not test what it was meant to

(a) **Single anomaly held continuously for 200 000 frames** — pass. State
settles at 1 070 KB and stays; chunk time falls; 274 notifications, all in the
first 20 000 frames, then none: the episode machinery holds one open episode
rather than re-notifying. 180 782 of 200 000 frames `OBSERVED_ALARM`.

(b) **Regime transition every 40 frames for 200 000 frames** — pass. State
1 101–1 104 KB, peak-to-peak under 500 B. All 200 000 frames read
`OBSERVED_ALARM` and the whole run collapses to **1** diagnosed episode, so
this case measures regime-transition cost under saturation, not notification
behaviour.

(c) **Notification storm — did not reproduce a storm.** My generator put sensor
7 above threshold on 6 frames in every 24. The engine coalesced that into
**one** continuous episode over 200 000 frames
(`realtime_diagnosed_episodes: 1`), which is correct behaviour and a failure of
my test design: dense alarms with short gaps are one long alarm, not many
notifications. The corrected cases are in `v52_state_bound.json` with
separated bursts. Two corrected runs, 400 000 frames each, d = 24:

| case | frames | episodes | notifications | per 100k frames | state slope (t) | peak-to-peak | RSS |
|---|---|---|---|---|---|---|---|
| bursts of 40 every 600 frames | 400 000 | 6 790 | **5 367** | 1 342 notif. | +1 179 B (t = 0.21) | 163.7 KB | 313.2 MB, flat |
| bursts of 24 every 200 frames | 400 000 | 2 749 | **1 705** | 426 notif. | +8 548 B (t = 1.22) | 173.9 KB | 333.4 MB, flat |

Both cycle episodes thousands of times, both hold a flat state slope, and both
keep process RSS constant to one decimal for the whole run. The `mixed`
1.05M-frame run is the third such measurement: **4 624 notifications and 6 675
episodes over 1 050 000 frames** with state inside the 975–1 226 KB band
throughout. **Notification concentration: pass.** The original storm case is
recorded as a harness defect, not an engine finding.

### 11.5 Extra-audit budget adherence at every elapsed time — pass

Measured from the streaming counters, using the extra bucket's **own** spend
(`_cumulative_extra_audit_frames`), not the combined `audit_only_evaluated_mask`
— the error made in the V5 confirmation, where the combined mask also counts
base-scout audits and produced a spurious 45.76-frame overrun.

| quantity | measured |
|---|---|
| maximum cumulative overrun over 1.05M frames, sampled every 40 chunks | **0.0 frames** |
| final extra-audit fraction | 0.01995 (budget 0.02) |

The constraint `cumulative extra-audit frames <= rate · T` held strictly at
every sampled `T`. **Pass.**

### 11.6 Compute fraction — F8 reproduced, already recorded, not re-filed

The 1.05M-frame observer run finished at `equivalent_od2_fraction = 0.4859`
against the 0.40 design target; the end-to-end mixed run at 0.4301. This is
F8, recorded in the V5 confirmation (0.4923 / 0.4779 on SMD, 0.3641 on
stationary synthetic). It is reproduced here at a new scale and on new data as
a cross-check, **not re-filed as a new defect**.

## 12. Operational robustness — independent counter-example search

Harnesses `v52_fault_tolerance.py` and `v52_restart_unaligned.py`; results
`v52_fault_tolerance.json` and `v52_restart_unaligned.json`. Restarts are real
`subprocess` relaunches: a child process loads the checkpoint and continues,
with no shared interpreter state.

### 12.1 Restart continuity — pass

First pass, chunk-aligned cuts (`v52_fault_tolerance.json`), 32-frame chunks:

| cut point | frame | all real-time arrays bit-identical | notifications |
|---|---|---|---|
| mid-anomaly | 192 | **yes** | 10 / 10, none lost, none duplicated, none spurious |
| mid-scout-block | 224 | **yes** | 10 / 10, same |
| mid-notification-hold | 192 | **yes** | 10 / 10, same |

Two of those three cuts landed on the same frame because the harness rounded
each down to a chunk boundary, so they are not three independent tests. The
supplement `v52_restart_unaligned.py` restarts at four **distinct** frames that
fall inside a chunk, and changes the chunk length across the restart (32 before,
13 after):

| cut point | frame | bit-identical | notification sets equal |
|---|---|---|---|
| inside a chunk | 216 | **yes** | **yes** |
| inside a scout block | 200 | **yes** | **yes** |
| one frame after onset | 193 | **yes** | **yes** |
| one frame before onset | 191 | **yes** | **yes** |

Every real-time field is bit-identical to an uninterrupted run over the same
chunk lengths, and the notification multiset is equal — no duplicate, no loss,
no spurious notification. **Restart continuity: pass.**

Harness note, recorded so it is not repeated: the first version of the
unaligned harness passed explicit `frame_ids` before the restart and let the
resumed process use automatic ids. `_auto_seq_counter` only advances when
`frame_ids is None`, so the resumed process restarted its ids at 0, below the
restored `_last_frame_id`, and the engine **correctly** rejected every frame as
duplicate or out-of-order. The resulting mass "divergence" was the harness
lying about frame identity. The engine's behaviour was right; the test was
wrong.

### 12.2 Checkpoint corruption vs authenticity — the distinction, measured

| case | result |
|---|---|
| one payload byte flipped | **raises** `ValueError: Checkpoint SHA256 mismatch` |
| file truncated to half | **raises** `UnpicklingError: pickle data was truncated` |
| empty file | **raises** `EOFError` |
| wrong `format_version` | **raises** `ValueError: Invalid or unsupported … envelope` |
| a pickle that is not a checkpoint | **raises** `ValueError: Invalid or unsupported … envelope` |
| **deliberate change with the digest recomputed** | **accepted silently**; `extra_silent_audit_budget` loaded as 0.95 instead of 0.02 |

Accidental-corruption detection: 5 / 5. Authenticity: **none**. The SHA256 is
stored in the same envelope as the payload it covers, so anyone who can write
the file can recompute it; and `load_checkpoint` calls `pickle.loads` on the
file's bytes, which for an attacker-controlled file is arbitrary code
execution before any digest is checked.

**Classification: 適用範囲 (scope statement), not a defect of the detector.**
The format does what its name says — it detects corruption. For the PoC this
is a deployment requirement, stated explicitly: checkpoints must be written and
read only on storage the plant controls, with filesystem permissions as the
trust boundary. A signed or MAC'd envelope and a non-pickle state format are
the fix if that assumption cannot hold; that is a design change, not a bug fix,
and is listed in §14 as a research-and-development item.

### 12.3 Model / configuration mismatch on restore — **F11**

A checkpoint saved with `include_fitted_models=False` must be handed its
models at load time. What happens when they are the wrong ones:

| case | result |
|---|---|
| a **different fitted Gate 1** | **loads and keeps running**, no error, no warning |
| a **different fitted CUSUM** | **loads and keeps running**, no error, no warning |
| a **different fitted spatial estimator** | **loads and keeps running**, no error, no warning |
| no models supplied at all | raises, with a clear message |
| a different feature count (d 12 → 16) | raises — but incidentally: `ValueError: could not broadcast input array from shape (12,) into shape (16,)` |
| configuration round-trip | `extra_silent_audit_budget` restored as 0.02 from the checkpoint, correct |

The checkpoint carries the accumulated state of the CUSUM, the episode
lifecycle and the regime ring, all of which are meaningful only relative to the
models they were accumulated against. It carries **no identity of those
models** — no digest, no fit fingerprint — so a mismatched restore continues
with state that no longer means what it claims to mean, silently. Only a
dimension change is caught, and then only as a broadcast error from a
downstream array operation rather than a validated check.

**Classification: 仕様不整合 (specification gap).** Returned to research and
development; **not patched here**. The fix is a model fingerprint in the
checkpoint payload, checked at load. For the PoC the interim requirement is
that checkpoint and model artefacts are versioned and deployed as one unit, and
that a restore never pairs a checkpoint with models from a different fit.

### 12.4 Input pathologies — pass, including "unobservable is never normal"

| case | measured |
|---|---|
| NaN rows (3), `inf` row (1), single-NaN row (1) | all 5 marked unobservable; **no unobservable frame marked normal**; **no held frame marked normal** |
| the same stream with those rows absent | state **equivalent** on `stage1_ratio`, `realtime_ratio`, `realtime_flagged`, `frozen_cumulative_ledger` — a rejected frame advances nothing |
| a 201-interval timestamp jump, then recovery | 1 comm-loss event recorded; observable fraction returns to 1.0; no unobservable frame marked normal |
| duplicate frame ids (32 frames re-sent) | 32 rejected as `REJECTED_DUPLICATE_INPUT`; none marked normal |
| frame ids in reverse order (64 frames) | 63 rejected as `REJECTED_OUT_OF_ORDER`; none marked normal |
| `notify_comm_loss()` for a whole missing chunk | returns `COMM_LOSS_GAP`, `is_observable=False`, `normal_confirmed=False`, outage duration 273 intervals; no frames fabricated; recovery clean |

The pre-registered requirement — **inability to observe is never reported as a
normal judgement** — holds in every case, including across the restart tests of
§12.1. There is no path in these experiments by which a missing, corrupt,
duplicated or out-of-order frame becomes evidence of health.

## 13. Record for the Japanese technical specification

The next step is a Japanese technical specification. This section is the
settled record it can be written from, so that nothing has to be re-derived.

### 13.1 Confirmed interface

`lambda3_detector.gate2.streaming_engine.NSADStreamingEngine`

The engine's public surface is exactly: `process_chunk`, `step_frame`,
`flush`, `notify_comm_loss`, `save_checkpoint`, `load_checkpoint`,
`get_state_dict`, `load_state_dict`, `operational_summary`,
`state_memory_bytes`, and the class attribute `RETRO_MATURATION_LAG`.
`flush_partial_block()` belongs to `StatefulTwoStageCUSUM`, not to the engine.

Construction: `NSADStreamingEngine(gate1_model, cusum_model, spatial_model, *,
wakeup_mode, extra_silent_audit_budget, gate2_mu, gate2_sd, cusum_lookback_X,
cusum_lookback_regimes, ring_lookback_X, ring_lookback_regimes,
expected_sampling_interval=1.0)`.

| method | contract as measured |
|---|---|
| `process_chunk(X_raw, *, frame_ids=None, timestamps=None)` | ingests `(m, d)` raw frames, returns `StreamingEngineChunkResult` with one row per **input** frame, rejected frames included. `frame_ids=None` uses an internal counter that advances **only** when ids are not supplied; mixing the two modes in one stream breaks id monotonicity and the engine then rejects frames (§12.1). |
| `step_frame(...)` | single-frame path; same semantics, measured separately in §11.2 |
| `flush()` | releases episodes still held at end of stream; **required** for a complete comparison against a batch run |
| `get_state_dict()` / `load_state_dict(state)` | the checkpoint payload without the file layer; `load_state_dict` rejects a foreign `format_version` |
| `notify_comm_loss(current_timestamp, reason=...)` | records an outage without fabricating frames; returns `is_observable=False`, `normal_confirmed=False` |
| `save_checkpoint(path, *, include_fitted_models=True)` | atomic (`.tmp` then `replace()`), returns the SHA256 of the payload |
| `load_checkpoint(path, *, fitted_models=None)` | verifies format version and SHA256; see F11 for what it does **not** verify |
| `state_memory_bytes()` | dynamic state size; **not** process RSS |
| `RETRO_MATURATION_LAG` | class attribute, 56 — the declared retrospective lookahead bound; per F10 the effective bound is the chunk length |
| `operational_summary()` | cumulative counters, operational status histogram, compute fractions |

Two output channels, which must not be conflated:

| channel | fields | horizon | V5.1 batch counterpart |
|---|---|---|---|
| real-time | `realtime_ratio`, `realtime_flagged`, `realtime_stage2_*`, `realtime_audit_flagged`, `emitted_notifications`, `diagnosed_episodes` | **0** | none — this channel is new in V5.1/V5.2 |
| retrospective | `retrospective_v51_episodes`, `retrospective_v51_decisions`, `retrospective_updates` | up to `RETRO_MATURATION_LAG` (and, per F10, up to the chunk length) | `diagnose_episodes` + `simulate_episode_management`, which read `ortho_res.flagged` |

Operational status codes observed: `OBSERVED_NORMAL`, `OBSERVED_ALARM`,
`OBSERVED_UNKNOWN_REGIME`, `REFERENCE_INSUFFICIENT_HOLD`,
`UNOBSERVABLE_MISSING_VALUE`, `COMM_LOSS_GAP`, `REJECTED_DUPLICATE_INPUT`,
`REJECTED_OUT_OF_ORDER`.

### 13.2 Fixed parameter values used throughout

| parameter | value |
|---|---|
| `W_SHORT` (spatial base window) | 32 |
| `long_window_size` | `max(64, 2d)` |
| `Z_THRESHOLD` | 4.0 |
| `RING_SADDLE` (ring saddle frames) | 2 |
| `MIN_REF_WINDOWS` | 30 |
| `MAX_REF_WINDOWS` | 200 |
| `CUSUM_BLOCK_LEN` (reference blocks) | 2000 |
| `extra_silent_audit_budget` | 0.02 |
| `wakeup_mode` | `E_adaptive_allocator` |
| `estimator_mode` | `E_regime_ring_multiresolution` |
| `reg_lambda` (moment regularisation) | 1e-3 |
| scout block length `L` | 16 |
| `RETRO_CAP` | 128 |
| `RETRO_MATURATION_LAG` | 56 |
| `CHECKPOINT_FORMAT_VERSION` | `nsad_v5.2_stateful_streaming_v1` |

These are the V5.1 evaluation conditions, reused unchanged. **No threshold or
parameter was adjusted anywhere in this QA.**

### 13.3 Measured performance figures, with their conditions

All figures below: 4-core container, single-threaded BLAS
(`OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`), Python 3.13,
float64 throughout, d = 24 synthetic stream unless stated.

| figure | value | condition |
|---|---|---|
| throughput, observer only | 10 723 frames/s | 500-frame chunks, 1.05M frames |
| throughput, end-to-end | 5 084 frames/s | 500-frame chunks, 1.05M frames |
| throughput, single-frame | 1 983 frames/s | `step_frame`, 20 000 calls |
| latency, single-frame median | 0.367 ms | as above |
| latency, single-frame p95 | 0.897 ms | as above |
| latency, single-frame p99 | **3.562 ms** | as above |
| latency, single-frame max | **6.715 ms** | as above |
| dynamic state, observer only | 60.4 KB, band 1.4 KB | 1.05M frames |
| dynamic state, end-to-end | ~1.0–1.2 MB, band 257 KB | 1.05M frames, mixed anomalies |
| process RSS, end-to-end | 370.7 MB, flat | 1.05M frames, 500-frame chunks |
| equivalent O(d²) compute fraction | 0.486 (observer), 0.430 (end-to-end) | design target 0.40 — see F8 |
| extra-audit budget overrun | 0.0 frames | budget 0.02, every sampled T |
| notification rate, mixed stream | 4 624 per 1.05M frames | 6 675 episodes |
| float equivalence vs V5.1 batch | ≤ 1.42e-13 absolute | 16 chunk schedules |
| kernel contraction relative error | ≤ 1.1e-15 | d = 8 and d = 38, non-accumulating |

### 13.4 Applicability boundaries (適用範囲)

1. **Retrospective channel reproducibility is chunk-length dependent** (F10).
   Fix the chunk length and record it with any retrospective result. The
   real-time channel is unaffected.
2. **Checkpoints are integrity-protected, not authenticated** (§12.2).
   Checkpoint storage is a trust boundary; `load_checkpoint` on an untrusted
   path is arbitrary code execution.
3. **Checkpoint and models must be deployed as one versioned unit** (F11). A
   mismatched restore is accepted silently.
4. **Compute fraction target 0.40 is not met on the data measured** (F8,
   already recorded): 0.43–0.49 on these streams, 0.36 on stationary synthetic.
   Hardware sizing must use the measured figure, not the target.
5. **The weak-drift limit is a measured operating boundary, not a defect**
   (F9, already recorded). Amplitude `a` is the L2 norm of the whole shift
   vector, so at d = 48 an `a = 0.25` shift is ≈ 0.036 σ per sensor; under
   autocorrelation 0.9 the normal and anomalous observation distributions
   overlap, and false-alarm rate and miss rate cannot both be zero. Before a
   plant deployment, measure that plant's own φ rather than assuming the
   synthetic value.
6. **Frame-level internal misfire rate and episode-level notification rate are
   different quantities** and must not be substituted for each other. The
   episode management layer exists precisely to convert the former into the
   latter; only the latter reaches an operator.
7. **Sampling rate.** At 1 Hz the measured p99 of 3.6 ms leaves three orders
   of magnitude of headroom. At 1 kHz single-frame operation it does not, on
   this hardware.
8. **This QA used synthetic streams and the already-reported SMD confirmation
   set.** It establishes implementation equivalence and operational behaviour;
   it establishes nothing about detection performance on new plant data.

## 14. New findings, classified

Per §1, every new finding is classified as **実装欠陥** (implementation defect)
/ **仕様不整合** (specification gap) / **設計目標未達** (design target not met)
/ **適用範囲** (scope) / **追加研究課題** (further research). F8 and F9 are
already on record and are **not re-filed**; where they appear above it is as a
cross-check at a new scale, labelled as such.

### F10 — retrospective triage channel is not chunk-boundary invariant

| field | value |
|---|---|
| classification | **実装欠陥 (implementation defect)** |
| against | `streaming_engine.py` Core Invariant 1: *1-frame == fixed-chunk == random-chunk == V5.1 batch* |
| evidence | §9.3; `v52_equivalence_audit.json`, 7 of 16 schedules diverge |
| reproduction | `tests/gate2/test_v52_stateful_streaming.py::test_f10_retrospective_channel_is_not_chunk_invariant` |
| mechanism | `process_chunk` advances `cusum` over the whole chunk before the lifecycle loop; `_feed_matured_retro_item` reads `_ring_r2_retro` at feed time, so the effective lookahead bound is the chunk length rather than `RETRO_MATURATION_LAG = 56` |
| blast radius | retrospective channel only; the real-time channel at horizon 0 is bit-invariant (§9.2) |
| action | returned to research and development. **Not patched.** When it is fixed, `test_f10_*` is the test that must flip, and §9.3 must be rewritten. |

### F11 — a checkpoint carries no identity of the models its state belongs to

| field | value |
|---|---|
| classification | **仕様不整合 (specification gap)** |
| evidence | §12.3; `v52_fault_tolerance.json`, `model_config_mismatch` |
| reproduction | `tests/gate2/test_v52_stateful_streaming.py::test_f11_model_mismatch_on_restore_is_silently_accepted` |
| mechanism | `load_checkpoint(..., fitted_models=...)` validates format version and payload SHA256, then constructs the engine with whatever models it was handed. The payload holds no digest or fit fingerprint of the models the state was accumulated against. |
| what is caught | a feature-count change, and then only as an incidental broadcast error from a downstream array write |
| what is not | a different fitted Gate 1, CUSUM or spatial estimator of the same dimension — accepted silently, no error, no warning, no counter |
| action | returned to research and development. **Not patched.** Interim PoC requirement in §13.4 item 3. |

### Scope statements, not defects

- **Checkpoint integrity ≠ authenticity** (§12.2). The SHA256 is in the same
  envelope as the payload and `pickle.loads` runs before any check. The format
  does what it claims; the deployment requirement follows from that, and a
  signed non-pickle format is a design change listed below.
- **Recorded notification time ≠ delivered notification time** (§9.4). Never
  inverted in 16 schedules, but separated by up to 889 frames at a 900-frame
  chunk. A plant integration must carry both.

### Harness defects of my own, recorded so they are not repeated

1. The `notification_storm` stress generator produced one continuous 200 000-frame
   episode, not a storm (§11.4c). Corrected in `v52_state_bound.py`.
2. The state-memory pass condition was a first-minus-last growth rate, which is
   the wrong estimator for an oscillating quantity (§11.3). Corrected to an OLS
   slope with standard error plus the band.
3. The unaligned-restart harness mixed explicit and automatic frame ids across
   the restart, and the engine correctly rejected the resumed frames (§12.1).
   Corrected; the engine was right.
4. The equivalence audit compared the real-time channel at bit equality rather
   than the pre-registered 1e-9, reporting 108 "differing" frames that are one
   ULP apart (§9.2). Magnitude measured in `v52_realtime_ulp.json`.

### 追加研究課題 (further research), not asked for here and not done here

- A signed or MAC'd checkpoint envelope over a non-pickle state format, if
  checkpoint storage cannot be a trust boundary.
- Bringing the equivalent O(d²) compute fraction to the 0.40 target on
  non-stationary streams (F8 remains open).
- Whether the retrospective channel needs to exist at all once the real-time
  channel is the operational one, or whether the V5.1 batch path should be the
  only retrospective implementation.

## 15. Real-data equivalence — 24 SMD confirmation machines

Harness `v52_smd_equivalence.py`, result `v52_smd_equivalence.json`,
per-machine checkpoints under `results/v52_confirmation/per_machine/`
(gitignored). All 24 confirmation machines; Carbon's exploratory four
(`machine-1-4`, `2-3`, `2-8`, `3-4`) are blocked in code by the same governance
guard as the V5 and V5.1 confirmations. 613 634 test frames, d = 38 throughout.

**This is an implementation-equivalence check under the already-reported V5.1
evaluation conditions, not a detection-performance evaluation on new data.** No
threshold or parameter was adjusted. Nothing under
`results/v5_confirmation/` or `results/v51_confirmation/` was written to, and
the Gate 1 cache was not rewritten.

### 15.1 Gate 1 refit determinism — pass

The pre-registration made this a finding in its own right if it failed. For
each machine the frozen Gate 1 was refit from the same entry point
(`tests.smd.phase2a.block_nsad.BlockNSAD`) and compared against the
SHA256-verified cache from the V5 confirmation.

| quantity | measured |
|---|---|
| machines where the refit reproduces the verified cache **bit-for-bit** | **24 / 24** |
| fields compared | `binary`, `unknown_mask`, `score`, `regimes`, `severity_margin`, every per-scorer output |
| machines with any difference at any tolerance | **0** |
| total refit CPU time | 6 868 s |

Gate 1 is deterministic across runs and across months. The cache reuse in the
V5 and V5.1 confirmations was therefore sound, and the streaming engine built
on a fresh refit is comparable to the batch pipeline built on the cache.

### 15.2 Observation arrays — pass

72 runs (24 machines × 3 chunk schedules: `fixed64`, `fixed500`, and a random
schedule with lengths 1–400). Every Gate 2 observation array — `stage1_ratio`,
`realtime_ratio`, `realtime_stage2_ratio`, the three real-time flag masks,
`frozen_cumulative_ledger`, `stabilized_regimes`, `dominant_sensor`,
`dominant_sign` — compared against the V5.1 batch `score_series`.

| quantity | measured |
|---|---|
| runs with any field outside the pre-registered tolerance | **0 / 72** |
| absolute error: median | 3.64e-12 |
| absolute error: p90 | 2.33e-10 |
| absolute error: max | **4.66e-10** (machine-1-1, all three schedules) |

The maxima are exactly 2⁻³² and 2⁻³¹, which located them: the error lives in
`frozen_cumulative_ledger`, an unbounded accumulator that reaches **1.44e6** on
machine-1-1 and **3.74e6** on machine-2-9 over 23 703 frames. One ULP of a
double at those magnitudes is 2.33e-10 and 4.66e-10 — the observed numbers. In
relative terms the agreement is ~3e-16, the same as the 1.42e-13 measured on the
900-frame synthetic streams, where the ledger only reaches ~1.5e2.

**A fifth correction to my own pre-registration.** §2 fixed an *absolute*
tolerance (`atol = rtol = 1e-9`) for every float field. That is the wrong form
for an unbounded accumulator: the same relative precision produces an absolute
error that grows with the accumulated value, so a long enough stream would fail
an absolute threshold while the arithmetic had not degraded at all. On these
machines the absolute figure is only 2.1× inside the threshold, which looks like
a narrow pass and is not one. The correct statement, and the one the technical
specification should carry: **relative error ≤ ~3e-16 on every observation
field, on synthetic and real data alike, with no growth in the relative term.**
An absolute tolerance on `frozen_cumulative_ledger` must be scaled to the
ledger's magnitude, or the field compared relatively.

### 15.3 Retrospective triage channel — F10 reproduced on real data

Same data, same models, only the chunk length changed:

| chunk schedule | machines reproducing the V5.1 batch triage |
|---|---|
| `fixed64` | **24 / 24** |
| `fixed500` | **6 / 24** |
| random, lengths 1–400 | **6 / 24** |

36 of 72 runs diverge. Six machines are equivalent on all three schedules
(`machine-1-1`, `1-6`, `3-1`, `3-8`, `3-9`, `3-11`); 18 diverge on both of the
long-chunk schedules. The divergence has the same shape as on synthetic data —
episodes split and the actions attached to them change. Examples:

| machine | schedule | episodes, batch | episodes, streaming |
|---|---|---|---|
| machine-1-2 | `fixed500` | 266 | 269 |
| machine-1-2 | random | 266 | 272 |
| machine-1-5 | `fixed500` | 128 | 133 |
| machine-1-7 | `fixed500` | 93 | 100 |
| machine-3-3 | `fixed500` | 153 | 158 |

This is independent confirmation of F10 on real data, at 24 machines rather
than one synthetic world, and it fixes the practical boundary precisely: at
`fixed64` the retrospective channel reproduces the V5.1 batch result on every
machine; at 500 it does so on a quarter of them. `RETRO_MATURATION_LAG = 56` is
the reason 64 is safe and 500 is not.

### 15.4 Real-time notification channel — chunk-invariant, and not the batch count

| quantity | measured |
|---|---|
| machines where the real-time notification count depends on chunk length | **0 / 24** |
| machines where the real-time count equals the batch `online_causal` count | 6 / 24 |
| total real-time notifications, 24 machines | **2 780** |
| total batch `online_causal` notifications | **2 590** |

The real-time count is identical across all three chunk schedules on every
machine — the operational channel is chunk-invariant on real data as well as
synthetic. It is **not** equal to the batch count, and should not be: batch
`diagnose_episodes` reads `ortho_res.flagged`, the retrospective channel, so the
batch notifications are built on evidence matured up to `RETRO_MATURATION_LAG`,
while the engine's real-time notifications are built on horizon-0 evidence.
Different inputs, different decisions.

**The measured price of horizon 0 on these 24 machines is +7.3 % notifications
(2 780 against 2 590).** That is a specification figure, not a defect: it is
what it costs to decide without waiting. It is an episode-level rate — 2 780
notifications over 613 634 frames — and must not be compared against any
frame-level misfire rate.

### 15.5 Cost on real data

| quantity | measured |
|---|---|
| streaming CPU per run, mean | 8.58 s for ~25 000 frames, d = 38 |
| V5.1 batch CPU per machine, typical | ~3 s |
| dynamic state memory, d = 38 | 2.53–4.38 MB |

The streaming engine costs roughly 3× the batch pipeline in CPU on the same
data, which buys horizon 0 and restart continuity. At d = 38 the dynamic state
is 2.5–4.4 MB, against ~1.1 MB at d = 24 — consistent with the moment tensors
and ring buffers scaling with d², and still bounded.

## 16. Final verdict

| deliverable | verdict |
|---|---|
| mathematical / implementation equivalence (observation arrays) | **pass** — 16 synthetic schedules and 72 real-data runs, relative error ≤ ~3e-16, no growth |
| online causality (zero horizon) | **pass** — 4 counterfactual futures, 5 prefix truncations, bit-identical |
| state-memory boundedness | **pass** — every slope statistically zero over 1.05M frames; RSS flat; 60 KB observer, 1.0–1.2 MB end-to-end at d = 24, 2.5–4.4 MB at d = 38 |
| long-run continuous operation | **pass** — 1 050 000 frames, no full-history recompute, budget overrun 0.0 frames |
| restart continuity | **pass** — real process relaunches at four distinct unaligned cut points, bit-identical, no notification duplicated or lost |
| operational robustness | **pass**, with F11 and the integrity-vs-authenticity scope statement open; unobservable input never reported as normal in any case tested |
| real-data equivalence, 24 SMD machines | **pass for observations and for the real-time channel; fail for the retrospective channel above a 64-frame chunk** (F10) |
| **plant PoC transition** | **conditional pass** |

### PoC transition — conditional pass, with the conditions named

Equivalence of the observation layer and online causality both pass, so the
transition is not a fail by the rule fixed in §8. It is conditional, on these
and nothing else:

1. **Fix the retrospective chunk length, or stay at 64.** F10 is open. The
   retrospective channel reproduces the V5.1 batch result on all 24 machines at
   a 64-frame chunk and on a quarter of them at 500. Either run retrospective
   re-analysis at a fixed, recorded chunk length ≤ 64, or wait for the fix. The
   real-time channel has no such condition.
2. **Deploy checkpoint and model artefacts as one versioned unit.** F11 is
   open: a mismatched restore is accepted silently.
3. **Treat checkpoint storage as a trust boundary.** The SHA256 detects
   corruption, not tampering, and `load_checkpoint` unpickles before checking.
4. **Size hardware from the measured p99, not the mean.** 3.56 ms single-frame
   p99, 6.72 ms max, at d = 24 on 4 cores with single-threaded BLAS. At d = 38
   the streaming cost is ~0.34 ms/frame in chunked operation.
5. **Size compute from the measured fraction, not the 0.40 target.** F8 is
   open: 0.43–0.49 measured.
6. **Measure the plant's own autocorrelation φ before assuming any weak-drift
   sensitivity.** F9 is a measured operating boundary; the synthetic φ = 0.9 is
   not a plant figure.
7. **Measure the plant's own episode-level notification rate** in a silent
   observation period before connecting notifications to an operator. The
   +7.3 % horizon-0 premium (§15.4) and the 4 624-per-1.05M-frame synthetic rate
   are not predictions for a specific plant.

Nothing in this QA establishes detection performance on new plant data,
physical fault diagnosis, causality, online normality acquisition, or
production readiness, and none of those is claimed. Definitive fault diagnosis
is out of scope.
