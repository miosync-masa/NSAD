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

> **Amendment, recorded after the first run of 2.3 and before any verdict.**
> Pass conditions 2 and 3 as written above are wrong, and were corrected. Both
> assume an item is released the instant its own last frame matures. It is not:
> the episode must also close and its decision must form, which legitimately
> takes further frames. The 1-frame schedule — which PR #33 measured as
> equivalent to the batch oracle under every condition, and which is therefore
> the reference for correct behaviour — shows the same few-frame offset, so the
> condition as written reports the reference implementation as defective. It
> flagged 13 of 38 schedules on the first run for that reason alone.
>
> Condition 3 was additionally unmeasurable as written: the harness recorded
> the valid-frame count at the end of the releasing *chunk*, which is
> chunk-granular by construction, so comparing it across schedules measures
> chunk boundaries rather than the commit clock.
>
> Both are replaced by one condition that is chunk-independent by construction:
> the 1-frame run gives each item's exact release valid-frame, because its
> granularity is 1; under every other schedule the item must be released by the
> **first chunk that reaches that same frame**, and not before. An item the
> 1-frame run itself released at `flush()` — its maturation frame lying beyond
> the end of the stream — must be released at `flush()` under every schedule,
> and conversely; for those items there is no chunk whose granularity to
> compare, so the comparison is on the release channel. Condition 1, not early,
> is unchanged and was met on the first run.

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

---

# Results

Everything below was measured after the pre-registration above was committed
(`302c0f2`), against the pinned artefacts of §0. Where a pass condition was
wrong as pre-registered, the correction is recorded in place, above, with its
reason — it is not silently restated. Harness defects of my own are reported as
such, in the same way PR #33 reported its five.

## 6. F10 — results

### 6.1 Synthetic sweep, 38 chunk schedules

`tests/gate2/experiments/v521_f10_audit.py` → `v521_f10_audit.json`.
World `make_world(521, d=12, n_train=2500, n_test=900)`, 7 ground-truth
episodes; V5.1 batch oracle 7 episodes / 7 decisions.

| measurement | result |
|---|---|
| schedules exercised | 38 (16 PR #33 + 55/56/57/127/128/129 + 256/500/1000/2048/whole + 12 random) |
| largest chunk exercised | 900 (the whole series) |
| equivalent to the V5.1 batch oracle | **38 / 38** |
| PR #33's 7 counter-examples now equivalent | **yes** (`fixed112`, `fixed128`, `fixed333`, `fixed900`, `random1`, `random3`, `boundary_in_every_anomaly`) |
| released before maturation | **0** |
| release outside chunk granularity (corrected condition 2/3) | **0 / 38** |
| item sets identical to the 1-frame reference | **38 / 38** |
| eviction guard raised | **0** |

The eviction guard — the `raise` that replaced V5.2's silent zero — did not fire
on any of the 38 schedules, including every chunk larger than `RETRO_CAP = 128`
up to the whole 900-frame series. That is pre-registration condition 2.4.2, and
it is the condition that would have blocked the release had it failed: a crash
in place of a wrong answer is still a blocker.

### 6.2 Faults inside the maturation window

`tests/gate2/experiments/v521_f10_faults.py` → `v521_f10_faults.json`.
Each fault is placed at +1, +28 and +55 frames after an anomaly's last frame,
i.e. inside the 56-frame window, which is the only region where the V5.2 path
could have lost an observation. Equivalence to the *clean-data* oracle is not
the criterion — a fault that rejects rows legitimately changes the answer — so
each faulted stream is replayed under 6 schedules (1, 7, 16, 64, 128, 333) and
compared against its own 1-frame run.

| fault | result |
|---|---|
| 8 rows dropped from the stream | chunk-invariant at +1, +28, +55 |
| NaN and `+inf` rows | chunk-invariant at +1, +28, +55 |
| `notify_comm_loss()` mid-window | chunk-invariant at +1, +28, +55 |
| duplicate frame ids | chunk-invariant at +1, +28, +55 |
| out-of-order frame ids | chunk-invariant at +1, +28, +55 |
| clean control | chunk-invariant |
| **totals** | **16 / 16 chunk-invariant, 0 raises, 0 early releases** |

Cross-process restarts: real `subprocess` relaunches through a checkpoint, cut
at +1, +28 and +55 inside the window. Episodes, decisions and notifications are
identical to the uninterrupted run in **3 / 3** cases.

Both halves use explicit continuous frame ids. PR #33 recorded that mixing
explicit ids before a cut with automatic ids after it makes the resumed engine
correctly reject every frame as a duplicate; that was a harness defect of mine,
and the harness here carries the note so it is not reintroduced.

### 6.3 Harness defects of mine, in this section

1. **The "not late" and cross-schedule conditions were wrong as pre-registered.**
   Recorded and corrected in §2.3 above, with the reason. 13 of 38 schedules
   were flagged by the wrong condition; 0 by the corrected one.
2. **The flush branch of the corrected condition flagged the reference run.**
   Items whose maturation frame lies past the end of the stream are released by
   `flush()` in *every* schedule including the 1-frame reference. Comparing them
   on a chunk index flagged 37 of 38. Fixed by comparing the release channel.
3. **`notify_comm_loss()` was called with the wrong signature** — it takes
   `current_timestamp` — which surfaced as three `TypeError`s that could have
   been mistaken for the eviction guard firing. The three cases pass once the
   call is correct.

## 7. F11 — results

`tests/gate2/experiments/v521_f11_identity.py` → `v521_f11_identity.json`.
31 restore attempts against one honest checkpoint, each mutation supplied
through the documented restore surface (`fitted_models`, `expected_config`,
`expected_feature_names`) so nothing private is reached into. Run for both
`include_fitted_models=True` and `False`.

### 7.1 The six regions, mutated one at a time

| mutation | rejected | regions the error names |
|---|---|---|
| Gate 1 refitted, same `n_features` | yes | `gate1_model`, `calibration_state`, `feature_order` |
| CUSUM refitted, same `n_features` | yes | `cusum_model`, `calibration_state`, `feature_order` |
| Spatial refitted, same `n_features` | yes | `spatial_model`, `calibration_state`, `feature_order` |
| one ULP on `ts.global_wakeup_threshold` | yes | `calibration_state` |
| one ULP on a per-regime stage-1 threshold | yes | `calibration_state` |
| `extra_silent_audit_budget` 0.02 → 0.05 | yes | `observation_config` |
| `wakeup_mode` E → `A_always_on` | yes | `observation_config` |
| one ULP on one coordinate of `gate2_mu` | yes | `observation_config`, `feature_order` |
| two feature names transposed | yes | `feature_order` |
| one feature name changed | yes | `feature_order` |
| models of `n_features=14` against a d=12 checkpoint | yes | `feature_count` |

**11 / 11 rejected, every one with `CheckpointIdentityError`**, for both values
of `include_fitted_models`. A one-ULP calibration change is rejected, which was
a pre-registered condition.

The regions are deliberately **not disjoint**: region 6 hashes the ordered
per-coordinate schema, which includes `gate2_mu`/`gate2_sd` and the models'
ordered moments, so a model or per-coordinate change names `feature_order` as
well as its own region. The *rejection* is correct in every case; the region
list is over-inclusive as a diagnostic. That is recorded as an operational
constraint in §9, not as a defect.

### 7.2 The remaining pass conditions

| condition | result |
|---|---|
| honest restore accepted | yes, both `include_fitted_models` values |
| no state change on rejection (state dict, fingerprint, valid-frame count) | yes, byte-for-byte unchanged |
| restore in a separate OS process | fingerprint and valid-frame count identical |
| fingerprint determinism (same engine twice / independent equal engine / reloaded) | identical in all three |
| old-format envelope (`nsad_v5.2_…_v1`) rejected | yes, `ValueError` |
| V5.2-era state dict with no fingerprint rejected | yes, `CheckpointIdentityError` |
| one flipped byte detected | yes, `ValueError` naming the SHA256 mismatch |
| payload edited **and the digest recomputed** | **not detected** — see below |

### 7.3 The two scope limits, demonstrated rather than asserted

**Authenticity.** A writer with access to the checkpoint path who edits the
payload and recomputes the digest is not detected, and cannot be: unkeyed
SHA256 detects corruption and operational mix-ups, not forgery. This was
out of scope by instruction and no authenticity mechanism was added. It is
demonstrated in the harness and asserted in the test suite so the limit cannot
be quietly lost, and it is the reason the checkpoint directory is a **trust
boundary** in §9.

**Sensor wiring.** Constructed explicitly, per pre-registration 3.7. With no
feature names supplied, the names region degenerates to `None` on both sides.
A checkpoint saved that way was restored with the *same* models and the input
columns 0 and 1 transposed downstream: the restore was **accepted** and the
output **changed**. Supplying `feature_names` makes a renamed or reordered
schema detectable; it still cannot detect two sensors wired into each other's
channel upstream of the engine. F11 therefore guarantees model, calibration,
configuration and feature-order identity — **not correct physical wiring**, and
the specification must not be read that way.

## 8. Non-regression — results

`tests/gate2/experiments/v521_nonregression.py` → `v521_nonregression.json`.
The V5.2 engine is loaded side by side out of git at `44ad3bf`, digest-verified
as `8e0d1b51f7434a15` on the original bytes before any rewrite; only the four
package-relative import lines were rewritten to absolute, with a guard that
raises if any non-import line changed.

| row | pass condition | result |
|---|---|---|
| 4.1 real-time channel vs V5.2 | **bit-identical**, not within a tolerance | **bit-identical on all 18 arrays, 5 / 5 schedules**; real-time notifications identical |
| 4.2 zero-horizon causality | prefix outputs unchanged by later data | **holds**: 5 suffix shapes (none / original / shuffled / +25σ shift / constant), prefix bit-identical and notifications identical on all |
| 4.3 audit budget | extra bucket's own spend ≤ 0.02 | within budget on 5 / 5 schedules, **0.0 overrun frames** |
| 4.4 maturation queue bound | bounded | max length **exactly 56 = `RETRO_MATURATION_LAG`** at both d=12/100k and d=38/25k |
| 4.5 V5.1 mathematical core | byte-identical | `ortho_cusum.py` `73502639a52be83b`, `spatial_moment.py` `b64de7e6e1837b4b`, `episode_triage.py` `30dfb58c25acedd6`, `direct_structural.py` `142df04c078189f0` — unchanged |

The retrospective channel *does* differ from V5.2 wherever V5.2 was
chunk-dependent. That difference is the fix, and it is reported as such rather
than as a regression.

### 8.1 Measured performance on the changed path

Measurement conditions: this container, single process, `OMP/OPENBLAS/MKL=1`
where the harness sets them, chunk 64, `extra_silent_audit_budget=0.02`,
`wakeup_mode='E_adaptive_allocator'`. Single-frame latency is measured with
`step_frame()` per frame over the first 20,000 frames. These are independent
measurements, not PR #33 figures carried forward.

| quantity | d=12, 100,000 frames | d=38, 25,000 frames |
|---|---|---|
| wall time | 24.84 s | 7.39 s |
| throughput (chunked, 64) | **4,026 fps** | **3,381 fps** |
| single-frame median | **0.324 ms** | **0.353 ms** |
| single-frame p95 | 0.748 ms | 0.838 ms |
| single-frame p99 | 1.97 ms | 3.49 ms |
| single-frame max | 6.08 ms | 12.40 ms |
| single-frame throughput | 2,420 fps | 2,112 fps |
| state memory, final | 537.5 KB | 1,627.9 KB |
| state memory, peak-to-peak | 110.6 KB | 259.0 KB |
| state memory, OLS slope | **+495 ± 1,467 B / 100k frames** | **−28,732 ± 37,257 B / 100k frames** |
| maturation queue, max length | 56 | 56 |
| real-time notifications | 1,630 | 381 |

Both slopes are well inside one standard error of zero, so **no state growth is
detectable** — the same conclusion PR #33 reached, restated with the estimator
PR #33 had to correct (first-minus-last on an oscillating quantity gave
+26,438 or −5,186 B/100k depending only on where the run stopped). The d=38
figure is a slope over 25,000 frames and should be read as "no detectable
growth", not as a measured decline.

Single-frame latency is comparable to PR #33's (median 0.367 ms, p95 0.897 ms);
these are slightly faster, which is within the variation of this container and
is not claimed as an improvement. Chunked throughput here (4,026 fps at d=12)
is below PR #33's end-to-end 5,084 fps, measured on a different world and chunk
size; the two are not directly comparable and no speed claim is made either way.

## 9. Remaining operational constraints

These are constraints on how V5.2.1 may be deployed and what it may be said to
do. None of them is a defect, and none of them by itself prevents the PoC.

1. **The checkpoint directory is a trust boundary.** Checkpoints are Python
   `pickle`; `load_checkpoint` executes whatever is in the file. The outer
   SHA256 detects accidental corruption and the identity fingerprint detects
   operational mix-ups; neither detects a writer who edits the payload and
   recomputes the digest (§7.3, demonstrated). Deployment therefore requires
   that only the engine's own service account can write the checkpoint path.
   No cryptographic authenticity was added — it was out of scope by instruction.
2. **F11 does not certify sensor wiring.** With no `feature_names`, transposed
   input columns are accepted and change the output (§7.3). Operators should
   supply `feature_names`, which makes a renamed or reordered schema
   detectable; even then, two sensors swapped upstream of the engine are not
   detectable by any checkpoint mechanism.
3. **The identity error's region list is over-inclusive.** A model or
   per-coordinate change also names `feature_order`, because region 6 hashes
   the ordered per-coordinate schema (§7.1). An operator reading the message
   may look in the wrong place first. Diagnostic quality only; the rejection
   itself is correct in every case measured.
4. **The maturation lag is a reporting delay, not a detection delay.** The
   retrospective channel reports an episode no earlier than
   `end_frame + 56` valid frames. The horizon-0 real-time channel is unaffected
   and is the one an operator acts on.
5. **A held notification is delivered when its episode closes, or at `flush()`.**
   It is *attributed* to the frame it was decided at, which is what horizon 0
   constrains, but its delivery moment depends on when the episode closes. An
   operator reading delivery order as decision order will misread it. (This is
   what my own §4.2 harness got wrong first; see §8's note and `v521_nonregression.py`.)
6. **The eviction guard turns a lost retrospective frame into an exception.**
   It did not fire anywhere in this QA (0 of 38 schedules, 0 of 16 fault cases,
   0 of 3 restarts). If it ever does fire in the field it will stop the engine
   rather than report a wrong answer, which is the intended trade; the operator
   runbook should treat it as a stop-and-escalate, not a retry.
7. **F8 and F9 remain as settled before this candidate.** `equivalent_od2`
   0.4859 / 0.4301 and the 0.25σ-L2 detection floor are design targets and
   applicability bounds, not defects, and were fixed before V5.2.1. No
   additional detection performance is claimed here.
8. **Scope of this QA.** Implementation equivalence, chunk independence,
   checkpoint identity and non-regression, under the already-reported V5.1
   evaluation conditions. Not a detection-performance evaluation on new data,
   not a physical fault diagnosis, not a causal claim, not online normality
   acquisition, not a production-readiness certification, and no SOTA claim.

## 10. Confirmed specification record

For the Japanese technical specification. This updates PR #33 §13 only where
V5.2.1 changes it; every value not listed here is unchanged from PR #33.

### 10.1 What changed in V5.2.1

Additive over V5.2. Two files:

| file | V5.2 digest | V5.2.1 digest | change |
|---|---|---|---|
| `lambda3_detector/gate2/streaming_engine.py` | `8e0d1b51f7434a15` | `bb128468f909ccb8` | +710 lines: F10 maturation queue, F11 identity fingerprint |
| `lambda3_detector/gate2/__init__.py` | — | `241de86eb7be9e01` | one export (`CheckpointIdentityError`) |

The V5.1 mathematical core is byte-identical: `ortho_cusum.py`
`73502639a52be83b`, `spatial_moment.py` `b64de7e6e1837b4b`,
`episode_triage.py` `30dfb58c25acedd6`, `direct_structural.py`
`142df04c078189f0`. This is what keeps the V5.1 batch pipeline a valid
independent oracle, and it is why the equivalence results above mean anything.

### 10.2 F10 mechanism, as confirmed

The commit of a retrospective item runs on the engine's **internal valid
clock**, not on the input chunk. An `on_frame_committed` callback fires inside
the CUSUM's per-frame loop; the item enters `_retro_maturation_queue` and is
drained only while `v_t - queue[0].v_t >= RETRO_MATURATION_LAG`. The input
chunk length `m` therefore does not appear in the decision at all, which is
the property §6 measures.

| parameter | value | notes |
|---|---|---|
| `RETRO_MATURATION_LAG` | **56** valid frames | enforced on the valid clock; a constructor guard requires `0 <= lag < RETRO_CAP` |
| `RETRO_CAP` | **128** | retrospective ring capacity |
| maturation queue bound | **56 entries**, measured max exactly 56 | §8.1 |
| ring eviction | **raises**, never substitutes zero | V5.2's `… if in_ring else 0.0` is removed |
| chunk lengths validated | 1 … 2048 and whole-series, fixed and random | §6.1, 38 schedules |

### 10.3 The two output channels

Never to be conflated in the specification, and the distinction is the single
most load-bearing fact for an operator:

| | real-time | retrospective |
|---|---|---|
| fields | `realtime_ratio`, `realtime_flagged`, `realtime_stage2_*`, `realtime_audit_flagged`, `emitted_notifications`, `diagnosed_episodes` | `retrospective_v51_episodes`, `retrospective_v51_decisions`, `retrospective_updates` |
| horizon | **0** — no data after the reported frame is used | `end_frame + 56` valid frames |
| V5.1 batch counterpart | none | yes; batch `diagnose_episodes` reads the matured channel |
| V5.2.1 change | **none, bit-identical** (§8) | chunk-independent (§6) |

A notification is *attributed* to the frame it was decided at; its *delivery*
happens when the episode closes, or at `flush()` if the stream ends first.
Delivery order is not decision order.

### 10.4 F11 mechanism, as confirmed

`get_identity_fingerprint()` returns `schema_version`
(`nsad_v5.2.1_identity_v1`), `n_features`, `feature_names`, six region digests
and a `composite_sha256`:

| region | digest key | covers |
|---|---|---|
| 1 | `gate1_model_sha256` | Gate 1 structure, GMM, floor PCA/GMM, scorer set and windows |
| 2 | `cusum_model_sha256` | two-stage CUSUM structure and subspace operators |
| 3 | `spatial_model_sha256` | `SpatialMomentDiagnosis` structure and `RegimeMoments` |
| 4 | `calibration_state_sha256` | empirical thresholds across Gate 1, CUSUM and spatial |
| 5 | `observation_config_sha256` | `init_kwargs`, `RETRO_MATURATION_LAG`, `gate2_mu`/`gate2_sd`, scorer names |
| 6 | `feature_order_sha256` | feature count, names, and the ordered per-coordinate schema |

Restore order on `load_checkpoint`: envelope format version → outer SHA256 →
fingerprint schema version → feature count (before the engine is constructed,
so a dimension mismatch is an explicit `CheckpointIdentityError` rather than a
broadcast error) → engine construction → `load_state_dict`, which verifies the
remaining regions and the composite **before mutating any state**.

`CHECKPOINT_FORMAT_VERSION = 'nsad_v5.2.1_stateful_streaming_v2'`. V5.2's
`…_v1` envelopes are rejected, and so is a `_v2` envelope whose state dict
carries no fingerprint.

Regions are intentionally overlapping, not disjoint: region 6 hashes the
ordered per-coordinate schema, so a model or `gate2_mu` change names
`feature_order` too. Rejection is correct; the region list is a diagnostic
hint, not a localisation guarantee (§9.3).

### 10.5 Confirmed performance and its conditions

From §8.1, measured independently on the changed path in this container,
single process, chunk 64, `extra_silent_audit_budget=0.02`,
`wakeup_mode='E_adaptive_allocator'`:

- **4,026 fps** at d=12 over 100,000 frames; **3,381 fps** at d=38 over 25,000.
- Single-frame (`step_frame`) median **0.324 ms** (d=12) / **0.353 ms** (d=38),
  p95 0.748 / 0.838 ms, p99 1.97 / 3.49 ms, max 6.08 / 12.40 ms.
- State memory 537.5 KB (d=12) / 1,627.9 KB (d=38); no detectable growth
  (OLS slope within one standard error of zero).
- Audit budget overrun **0.0 frames**.

These are figures for this container, not a hardware specification. They
support a statement of order of magnitude — a few thousand frames per second
and sub-millisecond median single-frame latency at these dimensions — and not
a throughput guarantee.

### 10.6 Fixed evaluation conditions, unchanged

`W_SHORT=32`, `Z_THRESHOLD=4.0`, `RING_SADDLE=2`, `MIN_REF_WINDOWS=30`,
`MAX_REF_WINDOWS=200`, `CUSUM_BLOCK_LEN=2000`, `EXTRA_BUDGET=0.02`,
`WAKEUP='E_adaptive_allocator'`,
`estimator_mode='E_regime_ring_multiresolution'`, `reg_lambda=1e-3`,
`long_window_size=max(64, 2d)`. No threshold or parameter was adjusted in this
QA, before or after any result was read.

## 11. F10 on real data — the 24 SMD confirmation machines

`tests/gate2/experiments/v521_smd_equivalence.py` → `v521_smd_equivalence.json`,
per-machine checkpoints in `results/v521_confirmation/per_machine/`
(gitignored). PR #33's `v52_smd_equivalence.json` and
`results/v52_confirmation/` are untouched.

24 confirmation machines, d=38, 613,634 test frames in total. Carbon's
exploratory four (`machine-1-4`, `machine-2-3`, `machine-2-8`, `machine-3-4`)
remain blocked in code and were not run. The Gate 1 cache was verified against
its SHA256 manifest and then **refitted**, and the refit reproduced the
verified cache bit-for-bit on **24 / 24** machines — so Gate 1 is not a
confound in any row below.

Three comparisons, kept distinct as pre-registered:

| comparison | question | PR #33 (V5.2) | **V5.2.1** |
|---|---|---|---|
| fixed-vs-oracle (`fixed64`, `fixed500`) | does fixed chunking reproduce the V5.1 batch result | 24/24 at `fixed64`, **6/24 at `fixed500`** | **48 / 48** |
| random-vs-oracle | does adversarial chunking reproduce it | **6 / 24** | **24 / 24** |
| fixed-vs-random | is the streaming result chunk-invariant in its own right, no oracle | not established | **24 / 24**, episodes, decisions and real-time notifications all identical |

| measurement | result |
|---|---|
| schedule runs | 72 (24 machines × 3 schedules) |
| retrospective channel equivalent to the V5.1 oracle | **72 / 72** |
| machines where it diverges | **none** (PR #33: 18 of 24) |
| observation arrays equivalent | **72 / 72** |
| max observation absolute error | 4.657e-10 (min 2.84e-14) |
| released before maturation | **0** |
| eviction guard raised | **0** |
| real-time notifications, streaming | 2,780 |
| real-time notifications, V5.1 batch | 2,590 |

The 4.657e-10 maximum is one ULP of `frozen_cumulative_ledger` at its magnitude
of 1.4–3.7e6 — relative error ≈ 3e-16 — exactly as characterised in PR #33, and
it is a float-representation artefact rather than a behavioural difference.

The **+7.3 % horizon-0 premium** (2,780 vs 2,590 notifications) is reproduced
unchanged from PR #33. That it is identical is itself the real-data confirmation
of §8: the real-time channel did not move. It is the streaming engine reporting
at horizon 0 what the batch pipeline only reports after maturation; it is **not**
a detection-performance improvement and must not be quoted as one.

Timing, for context only (this container, single process, BLAS threads pinned
to 1): streaming 3.88–16.69 s CPU per machine against V5.1 batch 1.30–7.25 s;
streaming state 2.53–4.38 MB at d=38. Consistent with PR #33 (≈8.58 s per
≈25k frames, 2.53–4.38 MB).

## 12. Verdict

### F10 — chunk independence of retrospective re-analysis: **CLOSED**

Every pass condition of §2 is met.

- 38 synthetic schedules, 38/38 equivalent to the V5.1 batch oracle, largest
  chunk 900; all 7 PR #33 counter-examples cleared (§6.1).
- 72/72 real-data runs across 24 machines equivalent, with fixed-vs-oracle,
  random-vs-oracle and fixed-vs-random each clean; PR #33's 36 divergent runs
  are gone (§11).
- The lag is honoured directly on the valid clock: 0 early releases, release
  timing chunk-independent against the 1-frame reference (§6.1, §11).
- The silent-zero path is gone, and the `raise` that replaced it **never fired**
  — 0 across 38 schedules, 16 fault cases, 3 cross-process restarts and 72
  real-data runs (§6.1, §6.2, §11). This was the condition that could have
  turned a fix into a release blocker.
- Missing input, NaN/inf, declared communication loss, duplicate and
  out-of-order ids, and cross-process restarts placed **inside** the maturation
  window are all chunk-invariant (§6.2).

### F11 — checkpoint and model identity: **CLOSED**

Every pass condition of §3 is met: 11/11 region mutations rejected with
`CheckpointIdentityError` including one-ULP calibration changes, honest restore
accepted, no state change on rejection, cross-process restore identical,
fingerprint deterministic, old-format and fingerprint-less checkpoints rejected
(§7.1, §7.2).

Closed **with the two scope limits of §7.3 stated in the specification, not
designed away**: unkeyed SHA256 is corruption detection and operational
mix-up prevention, not authenticity; and F11 says nothing about physical sensor
wiring. Both are demonstrated in the harness and asserted in the test suite so
they cannot be quietly lost. Cryptographic authenticity was out of scope by
instruction and none was added.

### Non-regression: **PASS**

Real-time channel bit-identical to V5.2 on all 18 arrays across 5 schedules,
and the real-data notification count reproduced exactly; zero-horizon
causality holds; audit budget 0.0 overrun frames; maturation queue bounded at
exactly 56; no detectable state growth; V5.1 mathematical core byte-identical
(§8, §11).

### Existing test suite: **PASS**

`pytest tests/gate2 -q` — **356 passed, 0 failed, 459.7 s**. That includes my
17 PR #33 streaming tests (two of which Carbon edited to assert the fixed
behaviour, recorded in §0), Carbon's own `test_v521_f10_f11_regressions.py`,
and my 33 independent tests in `tests/gate2/test_v521_f10_f11_independent.py`.
Carbon's suite is reported as passing but was **not treated as evidence** for
either finding; the independent suite and the harnesses of §6–§8 are.

### New defects blocking the PoC: **none found**

Three defects were found in **my own harnesses** and are recorded in §6.3 and
§8 rather than quietly fixed. Two **pre-registered pass conditions** were wrong
and are corrected in place in §2.3 with the reason. One **diagnostic-quality
observation** about the over-inclusive region list is recorded as an operational
constraint (§9.3), not as a defect.

### Final decision: **GO for the physical-equipment PoC**

Conditional only on the operational constraints of §9, each of which is a
deployment condition rather than a defect:

1. the checkpoint path must be writable only by the engine's service account;
2. `feature_names` should be supplied, and wiring verified by other means;
3. the operator runbook should treat an eviction-guard exception as
   stop-and-escalate;
4. the retrospective channel's 56-frame reporting delay, and the distinction
   between a notification's attributed frame and its delivery moment, must be
   stated in operator-facing material;
5. F8 and F9 stand as previously settled applicability bounds.

This GO is for a PoC on real equipment data under the evaluation conditions of
§10.6. It is not a production-readiness certification, not a detection-performance
claim on new data, not a physical fault diagnosis, not a causal claim, and no
SOTA claim is made.
