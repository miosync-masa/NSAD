# NSAD V5.2.1 — final independent QA and release decision (pre-registration)

**This section was written and committed before any V5.2.1 result was read.**
The results follow it in the same file. The implementation under test is not
modified by this QA.

## 0. Pinned artefacts

| role | tag / commit | verified |
|---|---|---|
| mathematical core baseline | `v5.1-frozen` / `2356556` | `ortho_cusum.py` SHA256-16 **`73502639a52be83b`** |
| pre-fix baseline | `v5.2-frozen`, `v5.2-stateful-streaming` / `44ad3bf` | `streaming_engine.py` **`8e0d1b51f7434a15`** |
| **under test** | `v5.2.1-preprod` / `5870e9f` | `streaming_engine.py` **`bb128468f909ccb8`** |
| independent QA baseline | PR #33, merged as `00ee203` | `doc/explorations/v52_final_qa.md` |

Module digests at `5870e9f`, all re-verified in the working tree:

| module | SHA256-16 | vs V5.1-frozen |
|---|---|---|
| `ortho_cusum.py` | `73502639a52be83b` | **identical** |
| `spatial_moment.py` | `b64de7e6e1837b4b` | **identical** |
| `episode_triage.py` | `30dfb58c25acedd6` | identical |
| `direct_structural.py` | `142df04c078189f0` | identical |
| `streaming_engine.py` | `bb128468f909ccb8` | changed (the fix) |
| `__init__.py` | `241de86eb7be9e01` | changed (export) |

`lambda3_detector/` at `HEAD` is byte-identical to `5870e9f`. The only
non-test source change from V5.2 is `streaming_engine.py` (+710 lines) and one
export in `__init__.py`. **Because `ortho_cusum.py` is still the V5.1-frozen
bytes, the V5.1 batch pipeline remains a valid independent oracle.**

### What Carbon changed in my own test files, recorded before I run anything

`tests/gate2/test_v52_stateful_streaming.py` (mine, from PR #33) was edited:
`test_f10_retrospective_channel_is_not_chunk_invariant` →
`..._is_chunk_invariant`, and
`test_f11_model_mismatch_on_restore_is_silently_accepted` →
`..._is_rejected`. My own docstrings in PR #33 said those two tests are the
ones that must flip when the findings are fixed, so this is the expected
direction. No test was deleted or weakened; the `assert_pinned` digest was
repointed to `bb128468f909ccb8`. `_v52_fixture.py` had its `PINNED` dict and
`V52_TAG` updated. **I do not treat Carbon's tests passing as evidence.** Every
claim below is measured by harnesses I write, with my own schedules, seeds and
mutations.

## 1. Scope, fixed now

This is final quality assurance of a release candidate, not resumed research.

- **F8** (equivalent O(d²) compute fraction 0.43–0.49 against the 0.40 target)
  and **F9** (the weak-drift operating boundary) are settled as a design target
  not met and an applicability statement respectively. No additional detection
  performance is required or measured, and neither is re-filed.
- Cryptographic authenticity of checkpoints is **out of scope**; checkpoint
  storage is a trust boundary. SHA256 corruption detection and authenticity
  guarantees are reported as distinct properties and must not be conflated.
- New findings are classified as 実装欠陥 / 仕様不整合 / 設計目標未達 /
  適用範囲 / 追加研究課題, as in PR #33.
- Termination condition: F10 and F11 resolved, no regression in existing
  behaviour, and no new defect that blocks the PoC.

## 2. F10 — chunk independence of retrospective re-analysis

### 2.1 Every PR #33 counter-example, re-run

The 16 schedules of `v52_equivalence_audit.py` exactly as pre-registered
there: 1-frame; fixed 7, 13, 16, 64, 97, 112, 128, 333, 900; five random
schedules (lengths 1–97, seeds 52 000+k); and `boundary_in_every_anomaly`.
PR #33 measured 7 of these 16 as divergent: `fixed112`, `fixed128`,
`fixed333`, `fixed900`, `random1`, `random3`,
`boundary_in_every_anomaly`.

**Pass condition: all 16 reproduce the V5.1 batch oracle exactly** — identical
episode set (`start_frame`, `end_frame`, `primary_mechanism`) and identical
decision set (`start_frame`, `action`, `emits_notification`,
`notification_frame`), with `flush()` included.

### 2.2 Chunk lengths either side of the two thresholds

`RETRO_MATURATION_LAG = 56` and `RETRO_CAP = 128`. Fixed chunks of
**55, 56, 57, 112, 127, 128, 129** and, separately, large chunks of
**256, 500, 1000, 2048** and a whole-series single chunk. Random schedules with
lengths drawn from 1–400 and from 1–2048, seeds `521_000+k`, k = 0…5.

Pass condition as in 2.1, for every schedule.

### 2.3 The maturation lag is honoured exactly, measured directly

Equivalence to the batch oracle is necessary but not sufficient: it would also
hold if the lag were, say, 60 and the batch result happened to agree. So the
commit clock is measured directly. For every retrospective episode and
decision, the harness records the chunk it was first released in and that
chunk's last ingested valid frame index.

Pass conditions, for every schedule in 2.1 and 2.2:

1. **Not early**: no retrospective item covering frame `t` is released by a
   chunk whose last valid frame index is `< t + RETRO_MATURATION_LAG`.
2. **Not late**: every such item is released by the first chunk whose last
   valid frame index is `>= t + RETRO_MATURATION_LAG`, or by `flush()` if the
   stream ends before that frame exists.
3. **Chunk-independent release frame**: the valid-clock frame at which an item
   matures is the same number under every schedule.

### 2.4 No lost observation and no implicit zero substitution

V5.2 read `self.cusum._ring_r2_retro[sl] if in_ring else 0.0` — a silent zero
when the ring had already evicted the frame. V5.2.1 removes the fallback and
raises instead. Two things must therefore be shown, and the second is the one
that matters for a release:

1. The silent zero path is gone: no retrospective decision is computed from a
   substituted zero.
2. **The replacement raise never fires in legitimate operation.** A crash in
   place of a wrong answer is still a release blocker. Exercised across every
   schedule in 2.1–2.2 including chunks far larger than `RETRO_CAP = 128`
   (500, 1000, 2048, whole series), under all four stress shapes of PR #33 §5,
   and with missing input and restarts (2.5). Any occurrence is a new defect.

### 2.5 Missing input, communication loss, and restart across the boundary

The retrospective commit clock runs on the *valid* frame clock, so frames the
engine rejects must not advance it. Measured:

- NaN / `inf` / partially-missing rows placed **inside** the 56-frame
  maturation window of a pending item, and spanning it.
- An explicit `notify_comm_loss()` and a timestamp gap inside that window.
- Duplicate and out-of-order frame ids inside that window.
- A checkpoint save/restore, in a **separate OS process**, at cut points chosen
  to fall inside the maturation window of a pending retrospective item:
  `t + 1`, `t + 28`, `t + 55` for a pending item at `t`, plus a cut inside a
  scout block and one inside a notification hold.

Pass condition: the retrospective episode and decision sets over the whole
stream are identical to an uninterrupted run, the maturation lag conditions of
2.3 still hold measured on the valid clock, and no retrospective item is lost
or duplicated across the restart.

### 2.6 The 24 SMD confirmation machines, previously divergent conditions

PR #33 §15.3 measured, on real data: `fixed64` equivalent on 24/24 machines,
`fixed500` on 6/24, random (1–400) on 6/24; 36 of 72 runs divergent, 18
machines divergent. Carbon's exploratory four (`machine-1-4`, `2-3`, `2-8`,
`3-4`) stay blocked in code by the same governance guard.

Re-run, same machines, same fixed V5.1 evaluation conditions, same
SHA256-verified Gate 1 cache, reusing the cached Gate 1 output after verifying
its digest. **Pass condition: 72/72 runs equivalent, and in particular all 36
previously divergent runs now equivalent.** Reported per machine and per
schedule so the three comparisons stay distinct:

| comparison | what it means |
|---|---|
| fixed chunk vs V5.1 batch | implementation equivalence at a fixed chunk size |
| random chunk vs V5.1 batch | equivalence under adversarial boundary placement |
| fixed chunk vs random chunk | chunk invariance proper, independent of the oracle |

These are not collapsed into one verdict: a fix could make all schedules agree
with each other while all drifting from the oracle, and that is a different
outcome from agreeing with the oracle.

## 3. F11 — checkpoint identity

Six declared fingerprint regions. Each is tested by an **independent mutation**
that changes that region and nothing else, for both
`include_fitted_models=True` and `False`:

| region | mutation |
|---|---|
| Gate 1 model | a different fitted Gate 1 of the **same dimension** |
| CUSUM model | a different fitted `TwoStageOrthoCUSUM`, same dimension |
| spatial diagnosis model | a different fitted `SpatialMomentDiagnosis`, same dimension |
| calibration state | **one ULP** change to a single calibration scalar |
| observation config | `extra_silent_audit_budget`, `wakeup_mode`, `gate2_mu`, `gate2_sd`, `RETRO_MATURATION_LAG` |
| feature order | a permutation of feature coordinates at the same count, and a feature-count change |

Pass conditions:

1. Every mutation raises, and the error names the region that mismatched.
2. A one-ULP calibration change is rejected — the regions are not rounded.
3. **On rejection, nothing is mutated**: the checkpoint file on disk is
   byte-identical afterwards, the live engine that was asked to load is
   unchanged (its own fingerprint, counters and state bytes identical), and a
   subsequent correct load still succeeds.
4. Correct restore succeeds in a **separate OS process** and continues
   bit-identically (this is also 2.5 and §4).
5. **Fingerprint determinism**: the same models yield the same six digests
   within a process, across repeated calls, and across a separate OS process.
6. **Old checkpoint format**: a V5.2 checkpoint, which has no
   `identity_fingerprint`, is rejected with a clear error rather than loaded.
   Measured by constructing a payload without the field and by a schema-version
   mismatch.
7. **Scope, stated explicitly and tested**: when `feature_names` is not
   supplied, the fingerprint covers the feature *count* and the numeric order of
   the fitted statistics, not the physical identity of the wiring. Two
   genuinely different sensor-to-column assignments that happen to produce the
   same fitted statistics are indistinguishable. I will construct such a case
   and record it, so the specification cannot be read as promising protection
   against a swapped cable or a reordered input column.

## 4. Non-regression

| property | how it is measured |
|---|---|
| V5.1 mathematical core unchanged | SHA256 of `ortho_cusum.py`, `spatial_moment.py`, `episode_triage.py`, `direct_structural.py` against `v5.1-frozen` |
| V5.2 real-time observation and notification results preserved | the **V5.2 engine at `44ad3bf` loaded side by side from git into a separate module**, both engines run on identical data and identically fitted models; every real-time field compared bit-for-bit, and the real-time episode and decision sets compared as sets |
| zero-horizon causality | PR #33's counterfactual-future and prefix-truncation tests, re-run |
| extra-audit budget | cumulative extra-audit frames ≤ rate · T at every sampled T, using `cumulative_extra_audit_fraction` (the extra bucket's own spend), never the combined audit mask |
| dynamic state memory bounded | OLS slope over every sample with its standard error, plus the peak-to-peak band, reported separately from process RSS — the corrected statistic of PR #33 §11.3, not first-minus-last |
| throughput and single-frame latency | independently re-measured on the changed path and compared against PR #33's figures, same container, same single-threaded BLAS |

The 1.05M-frame results of PR #33 are reused as the baseline for comparison and
are **not overwritten**. The changed path — retrospective commit now driven by
a per-frame callback inside the CUSUM loop — is independently measured for its
own cost and state effect, since a per-frame Python callback is exactly the
kind of change that can cost throughput.

Real-time outputs must be **bit-identical**, not within a tolerance: the fix is
declared to touch only the retrospective commit clock, so any real-time
difference at all is a finding.

## 5. Deliverables and decision rule, fixed now

- **F10: CLOSED / OPEN.** CLOSED requires every pass condition of §2,
  including the 72/72 real-data runs and the direct lag measurement.
- **F11: CLOSED / OPEN.** CLOSED requires every pass condition of §3.
- Non-regression result for each row of §4.
- Measured performance with its conditions.
- Remaining operational constraints.
- **Final PoC GO / NO-GO.**

NO-GO if F10 or F11 is OPEN, if any real-time output changed, if the V5.1 core
changed, or if a new defect blocks the PoC. GO is conditional only on
constraints that are operational rather than defects, each named. F8 and F9
remain named constraints and do not by themselves prevent GO, since they were
already settled before this release candidate.

Confirmed specification, parameter values, performance figures and
applicability boundaries are recorded for the Japanese technical specification,
updating PR #33 §13 where V5.2.1 changes it.
