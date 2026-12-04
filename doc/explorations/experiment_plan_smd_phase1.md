# SMD Phase 1 — exploratory domain-transfer plan (frozen before results)

**Status: exploratory domain-transfer experiment, NOT a confirmatory
pre-registration.** Written, together with the complete harness code, before
any detector output on SMD existed and before any test label was joined to a
prediction. The freeze commit SHA is recorded in §12 and in
`results/smd_phase1/run_manifest.json`. Amendments after the freeze are
appended in §13 with reason and timestamp; nothing above §13 is edited after
the freeze.

Repository state at plan time: branch `claude/nifty-darwin-88b8ke`, HEAD
`2de26499b53097f115d6891f7212692f025e60c9`, working tree clean (only new
files added by this plan).

## 1. Research questions

Final question:

> Can a frozen normal-structure anomaly detector developed for physical
> systems characterize operational anomalies and pre-onset structural
> changes in server systems without learning anomaly signatures?

- **RQ1 (E1)** — How does the frozen `RegimeAwareDetector` perform on all 28
  SMD machines under a strict official Train→Test protocol, measured with
  raw (non-adjusted) point-wise, ranking, and event-level metrics?
- **RQ2 (E2)** — Do the in-regime deviation channel (calibrated OR voting)
  and the outside-known-structure channel (State 2) carry different
  information about server anomalies?
- **RQ3 (E3)** — Is there measurable structural change in the label-normal
  frames immediately before a labelled anomaly onset, relative to matched
  normal control windows?
- **RQ4 (E4)** — How do the learned normal structures differ across
  machines (K, occupancy, durations, transitions, train→test shift)?
- **RQ5** — What does the frozen configuration cost (time, memory) at SMD
  scale on commodity hardware?

## 2. Hypotheses (exploratory; reported descriptively with CIs)

- **H1** Before onset, distance from normal structure (severity margin,
  combined score) is higher than in matched controls.
- **H2** Before onset, regime-membership uncertainty increases
  (`regime_confidence` lower).
- **H3** Before onset, regime transition rate / occupancy entropy differ
  from controls.
- **H4** For some events State 2 fires earlier than the native binary alarm.
- **H5** A combination of window observables separates pre-onset from
  control windows better than the single severity margin.
- **H0-port (structural prediction from the audit, registered now)**: on the
  12 machines whose train half has a constant channel that varies in test
  (machine-1-1, 1-6, 2-3, 2-5, 2-7, 2-8, 3-1, 3-5, 3-6, 3-8, 3-9, 3-11),
  the current normalization (`sd + 1e-10`) maps any test departure of such a
  channel to |z| ≈ 1e8–1e10. We predict those frames to be State 2 and to
  dominate the unknown rate on normal-labelled frames there. This is current
  specified behaviour and is NOT patched in Phase 1.

## 3. Data

Official OmniAnomaly `ServerMachineDataset/` at commit
`7fb0e0acf89ea49908896bcc9f9e80fcfff6baf4` (file SHA-256s in
`results/smd_phase1/smd_file_sha256.txt`; placed in gitignored `SMD/`).
Audit (`python -m tests.smd.audit`): 28 machines, 38 dims, train 708,405 /
test 708,420 frames, anomaly ratio 4.156%, 327 label events; no NaN/Inf; no
duplicate frames; values pre-scaled to [0,1] by the publisher (procedure
undocumented); 2–10 constant train channels per machine. Channel meanings
and units are unpublished: channels are named `ch00…ch37` only. The README
does not state a sampling interval, so **all times are reported in frames**
(no conversion). Each machine is trained and evaluated independently; group
membership is not assumed to imply equal role or specification.

## 4. Frozen configuration

Primary detector `RegimeAwareDetector`, README recommended configuration
(`tests/smd/nsad_wrapper.py: FROZEN_CONFIG`, complete argument list):

| arg | value | note |
|---|---|---|
| K / K_max | 'auto' / 5 | BIC, min_frames_per_regime=50 |
| threshold_method | trimmed_percentile | percentile 99.0, trim_fraction 0.01 |
| mask_margin | 50 | irrelevant: train mask is all-False |
| calibrate_combined | **True** | README recommendation; constructor default is False |
| unknown_ll_percentile | 0.5 | in-sample floor on train ll |
| normalize | True | z with train mean/std, `sd + 1e-10` |
| random_state | 0 | GMM |
| floor_holdout_fraction / floor_reduce_dims | None / None | opt-in guardrails OFF (production default) |
| margin_adaptive | False | others at constructor defaults (iqr_k 3, mad_k 2.5, cap_* unused) |
| scorers | existing six, canonical order | jump(5,20,50,200), gradual(50,200,500), drift(200), recon(k=5,W=20), kernel(poly deg 3, c=1), struct(W=20) |

Input: the 38 raw published channels, no feature engineering, no channel
removal.

Severity margin: repository definition `(ll_floor − ll)/IQR(ll_train)`.

Implementation-only deviations (mathematically identical, tested in
`tests/smd/test_smd_leakage.py`):
1. `ChunkedKernelScorer`: the kernel scorer's calibration Gram mean is
   accumulated in 2048×2048 blocks. Reason: n_train = 23,687–28,743 makes
   the n×n Gram 4.5–6.6 GB per array with several temporaries — infeasible
   in 15 GB RAM. Equivalence: rel. diff ≤ 1e-9 on mean term, threshold and
   scores (test passes).
2. Test inference re-applies `fit_predict` steps 6–7 verbatim to frozen
   fitted objects; jump/gradual/drift receive the precomputed channel-mean
   signal (they compute exactly that internally). Bit-identical to
   `fit_predict` on train (test passes).

## 5. Train/Test separation and leakage prevention

- Everything fitted (normalization, GMM+BIC, regime assignment, scorer
  calibration, per-regime thresholds, combined τ, ll floor, margin IQR,
  baseline models and thresholds) comes from the official train half via
  the unmodified `fit_predict(train, zeros)`.
- Test is predicted with the frozen objects; **test labels are never
  passed, loaded or imported** by `tests/smd/run_benchmark.py` (AST check in
  the leakage tests). Labels are read only by the evaluation modules, after
  all predictions are saved.
- Forbidden and not done: concatenating train+test with test labels as an
  exclusion mask; test-based normalization; per-machine threshold tuning;
  test-F1 model selection; excluding failing machines; adding/removing
  scorers; changing production defaults; point-adjust as primary metric.
- Causal lookback at the boundary: test is the temporal continuation of
  train, so test frame t is scored with the last 1000 normalized train
  frames as history (max scorer reach ≈ 626 frames; equality with the full
  train prefix is tested).
- Leakage tests (all must pass before the full run): future-test
  modification leaves past predictions unchanged; tail append/truncate
  leaves existing predictions unchanged; fitted state identical whatever
  the test content and not mutated by predict; prediction path has no
  label input; chunked kernel equivalence; inference-path ≡ fit_predict.
- The train half has no labels; it is treated as a *candidate* normal
  reference, not as verified clean.

## 6. Evaluation protocol

### 6.1 E1 — fixed-configuration benchmark
Positive = label 1 frame. Per machine: raw point-wise P/R/F1, MCC,
AUROC/AUPRC, FA per 10k label-normal frames, event detection rate (event
= maximal label-1 run; detected if ≥1 alarm frame inside), detection delay
(first alarm inside event − event start, frames; undetected events listed
separately), false-alarm episodes (maximal alarm runs with no overlap with
any event; count and per 10k normal frames). Point-adjusted F1 computed as
a clearly separated reference column only. Aggregates: macro mean, median,
IQR, min/max (worst case) over 28 machines, and micro (pooled confusion).
Saved per-machine: K, BIC per K, regime occupancy/transitions/confidence,
combined score, per-scorer raw scores, ll, floor, margin, state, binary,
runtime, peak RSS.

### 6.2 E2 — three-state complementarity
Channels: **A** native binary (calibrated OR), **B** unknown (State 2 flag),
**C** State≠0 (= A ∪ B), **D** State 1 exclusive (= A ∧ ¬B). Continuous
scores for AUROC/AUPRC: A = calibrated combined score; B = severity margin
(monotone in −ll); C, D are binary-only (no post-hoc score fusion; AUROC
reported N/A). Events and anomaly frames classified as A-only / B-only /
both / neither (also normal frames for false alarms).

### 6.3 E3 — pre-label-onset structural change (main exploration)
- Onset t0 = first frame of each label event in test. Pre-window
  [t0−W, t0), W ∈ {5, 15, 30, 60, 120} frames.
- Exclusion (reason recorded): t0−W < 0 (insufficient observation range in
  test); any label-1 frame inside the window (overlap with another event).
- Controls: same machine, same W; candidate control ends c with
  [c−W−120, c+120) entirely label-0 (guard G=120 frames keeps controls off
  pre-onset and post-event recovery). For each (event, W) draw 5 controls
  without replacement from candidates with |c − t0| ≤ 1440 frames; if fewer
  than 5 exist, fill with the nearest remaining candidates by |c − t0|.
  RNG: `numpy.random.default_rng(20261204 + 1000*machine_index + event_index)`
  then per-W draws in order. Regime composition is NOT used for matching
  (it is itself an outcome for H2/H3); pre vs control regime composition is
  reported as a diagnostic.
- Window observables: mean and OLS slope of severity margin, combined score,
  drift raw, gradual raw, reconstruction raw, regime confidence; mean ll;
  min confidence; 90th-percentile margin; regime transition rate
  (changes/W); regime-occupancy entropy; dominant-regime share; State-1 and
  State-2 occupancy; any-alarm (State≠0) flag.
- Unit = event. Paired difference d_e = pre_e − mean(controls_e).
  Report median d with hierarchical bootstrap CI (resample machines, then
  events within machine; B=2000; seed 20261204; 95% percentile), and
  AUROC(pre vs control) with the same bootstrap. Frames are never
  treated as independent samples.
- H1 supported at W if margin-mean (or combined-mean) d CI > 0 and AUROC
  CI lower bound > 0.5. H2: confidence-mean d CI < 0. H3: transition rate
  or entropy d CI ≠ 0. H4: among events with both a State-2 and a
  binary alarm frame in [t0−120, event end), fraction where State 2 comes
  first (Wilson 95% CI), plus counts of B-only/A-only detections. H5:
  leave-one-machine-out logistic regression (C=1, standardized, fixed
  feature set = all window observables above) AUROC vs the a-priori single
  feature margin-mean AUROC, both with bootstrap CIs.
- Also: event-aligned trajectories [t0−120, t0+60) of margin, combined
  score, confidence, State-2 indicator (median/IQR across events; controls
  aligned at c); false pre-onset warning rate = fraction of control
  windows with any alarm vs fraction of pre windows with any alarm; warning
  lead = length of the State≠0 run ending at t0−1 (0 if none), with the
  same statistic at control ends as its null.
- Wording discipline: this is **pre-label-onset structural change**, not
  failure prediction; label onsets are not fault-occurrence times;
  post-hoc label alignment is exploratory and distinct from online
  prediction performance.

### 6.4 E4 — regime diagnostics
Per machine: BIC-selected K and BIC curve; occupancy (train, test-normal);
regime run-length distribution; transition matrix (test); normal ll /
margin distributions; train→test shift = unknown rate and binary FAR on
label-normal test frames vs train in-sample, KS(ll_train, ll_test-normal),
fraction of test frames outside the train range. Descriptive categories
(fixed now): single-regime (K=1); multi-regime (K>1); *unknown-flooded*
(State-2 rate on normal test frames ≥ 5%, i.e. ≥10× design 0.5%);
*shift-confounded* (unknown-flooded AND either a train-constant/test-varying
channel or ≥50% test frames outside train range). Regime indices are not
comparable across machines; no fleet→asset calibration is done.

### 6.5 Baselines (same Train/Test protocol; frozen now)
Normalization z = (x − μ_train)/(σ_train + 1e-10). Threshold for every
baseline = 99th percentile of its in-sample train score; alarm = score >
threshold.
- Robust univariate Z: per channel median and 1.4826·MAD from train
  (fallback σ, then 1e-10 if zero); score = max over channels |x−med|/scale.
- Hotelling T² and PCA-SPE: existing `tests/baselines/mspc_baselines.MSPCModel`
  (90% variance, ≤20 components) on z-train.
- Isolation Forest: sklearn, n_estimators=100, max_samples='auto',
  random_state=0, on z-train; score = −score_samples.
- GMM likelihood-only: the NSAD regime GMM's −ll (identical density to
  channel B) at the train-p99 threshold (differs from B only in the 1% vs
  0.5% percentile).
- Secondary, registered now (not primary): **S1 guardrail unknown channel**
  — the repository's existing opt-in high-d support path (architecture
  §13.9, used by the hydraulic/TEP runs): PCA 90% on the first 60% of train,
  BIC GMM, floor = 0.5th percentile of ll on the last 40% of train.
Point-adjusted F1 of prior papers is NOT compared with raw F1 here.

### 6.6 Computational profiling
Per machine: fit / inference wall and CPU seconds, test frames/s, CPU
utilization, peak RSS (fresh process per machine), d=38, K. Environment
(hardware, OS, Python, NumPy/SciPy/sklearn, BLAS, threads) in the manifest.
Each worker runs single-threaded BLAS; 4 workers in parallel. A smoke run
on one machine precedes the full run; smoke results may not change any
setting.

## 7. Failure criteria (pre-declared observations, not tuned against)

- **F1 alarm FAR not transferable**: median machine binary FA rate on
  label-normal test frames > 500/10k (5× the ~1% design).
- **F2 support not transferable**: State-2 rate on label-normal test frames
  ≥ 5% on ≥ 14/28 machines.
- **F3 no ranking information**: median per-machine AUROC ≤ 0.6 for channel
  A or channel B.
- **F4 below simple baselines**: NSAD channel C event detection lower than
  every baseline at equal-or-lower FAR.
- **F5 computational**: any machine cannot complete under the frozen
  configuration.
- **E3 null**: no observable at any W has a d CI excluding 0 → H1–H3 not
  supported.
Each is reported as met / not met; none triggers a change to the detector.

## 8. Output schema (`results/smd_phase1/`)

`dataset_audit.csv`, `channel_audit.csv`, `machine_metrics.csv` (machine ×
channel A–D metrics), `regime_statistics.csv`, `channel_complementarity.csv`,
`event_metrics.csv` (one row per event: detected per channel, delays,
first-alarm frames), `pre_onset_analysis.csv` (summary per W × observable),
`pre_onset_windows.csv` (per event/control window values),
`baseline_comparison.csv`, `computational_profile.csv`, `run_manifest.json`,
`per_machine/*.npz|json` (gitignored), `logs/`. Figures in
`doc/figures/smd/`. Report: `doc/explorations/smd_phase1_results.md`.

## 9. Known limitations (declared up front)

- Labels mark annotated anomaly intervals, not fault occurrence times.
- The train half is unlabelled; contamination is possible.
- Data are pre-scaled by the publisher with an undocumented procedure;
  channel semantics unknown.
- Production unknown floor is in-sample on a 38-d full-covariance GMM
  (known in-sample percentile bias, architecture §13.9); guardrails are
  opt-in and evaluated only as secondary S1.
- jump/gradual/drift collapse the 38 channels to their mean (documented
  multivariate caveat, architecture §2).
- No sampling interval published → no wall-clock conversion.
- Single seed (random_state=0) GMM.

## 10. Research boundary

Not claimed: SOTA superiority, physical damage severity, root-cause
identification, failure prediction, intrusion detection, universal domain
generalization. On SMD `severity_margin` is depth of departure from the
learned normal structure, not damage depth or incident severity.

## 11. Execution order

audit → plan + harness freeze (this commit) → leakage + regression tests →
smoke (1 machine) → all 28 predictions saved → evaluation code freeze
(commit) → label evaluation (E1/E2/E4) → E3 → baselines → profiling
aggregate → report.

## 12. Freeze record

Filled in by the freeze commit message / manifest: plan + harness freeze
SHA, evaluation-code freeze SHA.

## 13. Amendments (append-only)

**A1 (2026-12-04, after smoke run, before any label evaluation).** The smoke
run (machine-1-1; fit 515 s, inference 111 s, peak RSS 1.1 GB, all scores
and log-likelihoods finite) showed that the *storage* cast of per-scorer raw
scores to float32 in `run_benchmark._pack` overflowed (kernel raw >
3.4e38 on frames with train-constant channels departing — the H0-port
mechanism). Storage changed to float64. No detector, configuration or
evaluation change; smoke output is overwritten by the full run.

**A2 (same time, record).** The unmodified `StreamingKernelScorer.calibrate`
on machine-1-1 (n=28,479) raises `MemoryError` under a 12 GB address-space
limit (one Gram = 6.04 GiB; ≥ 18 GiB peak with temporaries; host 15 GiB):
the frozen configuration is not executable here without the
mathematically equivalent chunking of §4. Log:
`results/smd_phase1/logs/original_kernel_memory_check.log`.
