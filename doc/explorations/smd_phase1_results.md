# SMD Phase 1 — results (exploratory domain transfer)

Plan: [`experiment_plan_smd_phase1.md`](experiment_plan_smd_phase1.md)
(freeze `d3b153a`, amendments A1/A2 `1167880`, evaluation-code freeze
`5a928f6`). Additional request-driven analysis:
[`smd_label_disagreement_audit.md`](smd_label_disagreement_audit.md)
(protocol freeze `611a52c`). Data: OmniAnomaly `ServerMachineDataset` @
`7fb0e0a`. Machine-readable outputs: `results/smd_phase1/`. Figures:
`doc/figures/smd/`. Every number below is from the frozen configuration; no
setting was changed after any result was seen. Disclosure: interim E1
numbers on 16 machines were shown in conversation before all 28 finished;
evaluation code was already frozen and nothing was changed.

> Question: Can a frozen normal-structure anomaly detector developed for
> physical systems characterize operational anomalies and pre-onset
> structural changes in server systems without learning anomaly signatures?

**Short answer.** Partly. The *ruler* transfers: the distance from learned
normal structure ranks anomalous frames well (State-2 margin median AUROC
0.85, channel A 0.79) and catches almost every incident interval. The
*normal reference* does not: under the official train→test split, the
train-half normal structure fails to cover the test-half normal operation
on 19/28 machines, so alarms flood (median FA 987/10k for the native
binary, 3,388/10k for State≠0). No pre-onset structural change beyond the
last ~5 frames could be shown. Two pre-registered failure observations
(F1, F2) are met, three are not (F3, F4, and F5 as modified by the
equivalent chunking).

## 0. Execution record

- Branch `claude/nifty-darwin-88b8ke`, base HEAD `2de2649` (clean tree).
- Data audit (`dataset_audit.csv`, `channel_audit.csv`): 28 machines × 38
  dims; train 708,405 / test 708,420 frames; anomaly ratio 4.156%; 327
  label events (length 1–3,161 frames); matches the official totals. No
  NaN/Inf, no duplicate frames, publisher-scaled to [0,1], 2–10
  train-constant channels per machine, 12 machines with a train-constant
  channel that varies in test. No sampling interval is published →
  everything is in frames.
- Leakage tests 9/9 pass (`tests/smd/test_smd_leakage.py`); existing
  regression suite `tests/core` + `tests/probes` 54/54 pass.
- Smoke run → one storage bug fixed (A1: float32 overflow of saved kernel
  raw scores; no detector change). A2: the unmodified kernel scorer cannot
  calibrate at SMD scale on 15 GB (MemoryError, 6.04 GiB per Gram, ≥18 GiB
  peak); the run used the mathematically equivalent blockwise Gram mean
  (rel. diff ≤ 1e-9, tested).
- All 28 machines completed (`computational_profile.csv`).

## 1. E1 — fixed-configuration benchmark (raw, no point adjustment)

Per-machine distribution over 28 machines (median [IQR], min–max; worst
machine). Channel scores: A = calibrated combined score, B = severity margin.

| metric | A native binary | B unknown (State 2) | C State≠0 | D State 1 only |
|---|---|---|---|---|
| AUROC | **0.786** [0.646–0.899], 0.406–0.987 (2-3) | **0.847** [0.720–0.892], 0.442–0.987 (1-8) | n/a | n/a |
| AUPRC | 0.284 [0.161–0.432] | 0.385 [0.192–0.499] | n/a | n/a |
| raw F1 | 0.158 [0.062–0.290] | 0.118 [0.053–0.225] | 0.153 [0.054–0.236] | 0.025 [0.000–0.087] |
| MCC | 0.154 | 0.150 | 0.142 | 0.005 |
| FA / 10k normal frames | 987 [366–3,582], max 8,822 (3-4) | 2,675 [383–6,077] | 3,388 [804–6,484] | 172 [52–543] |
| event detection rate | 0.975 [0.80–1.0], min 0.167 (1-4) | 1.00 [0.94–1.0] | 1.00 [0.96–1.0] | 0.36 [0.0–0.62] |
| median detection delay (frames) | 0.75 | 0 | 0 | 6.5 |
| *PA-F1 (reference only)* | *0.306* | *0.252* | *0.216* | *0.196* |

Micro (all frames pooled): A P 0.098 / R 0.574 / F1 0.168 / MCC 0.161 /
AUROC 0.692; B F1 0.131 / AUROC 0.694; C F1 0.130; events detected A
269/327, B 302, C 312, D 129. Pooled AUROC is lower than the per-machine
median because score levels are not comparable across machines with
different degrees of train→test shift.

The in-sample flag rate of the native binary on train is **2.0% on every
machine**: `trimmed_percentile` takes the 99th percentile *after* dropping
the top 1%, so the realised design rate is ≈2%, not the ≈1% assumed in the
plan's F1 wording. F1 is evaluated as registered (500/10k); against the
realised design (200/10k) the median test FA is ≈5×.

Undetected by every channel: 15 events (median length 5 frames; e.g.
machine-3-10's three events at 2,155–3,600, machine-2-7 ×4, machine-3-3
×2).

![Fig 1](../figures/smd/fig1_performance_distribution.png)
![Fig 7](../figures/smd/fig7_detection_delay.png)

Near-zero delays are partly an artifact of alarm flooding: on a machine
whose test half is mostly State 2, any event is "detected at onset".

## 2. E2 — three-state complementarity

Events (327): **both 259, unknown-only 43, binary-only 10, neither 15.**
Frames: anomaly frames — both 15,054, binary-only 1,839, unknown-only
3,435, neither 9,116; normal frames — both 124,978, binary-only 29,934,
unknown-only 109,206.

- The two channels carry different information on a per-machine basis:
  machine-2-3 A AUROC 0.41 vs B 0.88; machine-1-8 A 0.63 vs B 0.44;
  machine-2-7 B F1 0.66 vs A 0.36.
- Unknown-only detections (43) outnumber binary-only (10): departure from
  known structure catches events that in-regime deviation misses (median
  length 11 frames).
- **State 1 exclusive is largely erased** on flooded machines because
  State 2 overrides State 1: D detects 129/327 events with median FA 172.
  The three-state semantics stays well defined, but "deviation within a
  known regime" has little room left when the test half lies outside the
  known support.

![Fig 2](../figures/smd/fig2_state_complementarity.png)

## 3. E3 — pre-label-onset structural change (exploratory)

327 events; eligible pre-windows: 326 (W=5/15/30), 322 (W=60), 313
(W=120); exclusions are all overlaps with another event
(`pre_onset_exclusions.csv`); 5 matched controls per event; unit = event;
hierarchical (machine → event) bootstrap.

| hypothesis | registered criterion | result |
|---|---|---|
| H1 distance rises before onset | margin- or score-mean paired diff CI > 0 **and** AUROC CI > 0.5 | **not supported** at any W (margin_mean diff CIs straddle 0; AUROC 0.516–0.546) |
| H2 regime uncertainty rises | confidence-mean diff CI < 0 | **not supported** — confidence is saturated near 1.0 (median 0.99999) in pre and control windows alike; diff CI is ≥ 0 |
| H3 transition / occupancy change | transition rate or entropy diff CI ≠ 0 | **not supported** (all CIs include 0) |
| H4 State 2 earlier than binary for some events | descriptive | **supported in the weak sense**: State 2 first in 110/273 events with both (40.3%, Wilson 34.6–46.2%), binary first 52, same frame 111; 35 events only State 2 |
| H5 combination beats single margin | LOMO multivariate AUROC vs margin-mean | **supported only at W=5** (0.633 vs 0.546, diff CI 0.038–0.141); marginal at W=60 (diff CI 0.0005–0.075); not at 15/30/120 |

What does separate pre-windows from controls are **slopes in the very
last frames**: margin slope (W=5 AUROC 0.646, CI 0.577–0.726; W=30 0.573,
CI 0.511–0.634) and reconstruction slope (W=5 0.650; W=15 0.595; W=30
0.578). The event-aligned medians (Fig 5) are flat until frame −1 to 0 and
then jump. Given the audit's finding that alarms on non-flooded machines
start 1–2 frames before annotated onsets (boundary jitter), the W=5 slope
signal is most plausibly the annotation boundary, not anticipation. The
"E3 null" failure observation is formally not met (some slope CIs exclude
0), but the pre-registered hypotheses H1–H3 are not supported.

False pre-onset warnings: the fraction of windows with any State≠0 frame
is 53% (pre) vs 43% (control) at W=5, 76% vs 72% at W=120 — control
windows already alarm about half the time, which removes practical value
from any pre-onset warning at this operating point.

![Fig 5](../figures/smd/fig5_preonset_trajectories.png)

## 4. E4 — regime diagnostics

- **K:** BIC picked K=5 (= K_max) on 17 machines, 4 on 9, 3 on 2; never
  K=1. Hitting the cap on 17/28 suggests the normal structure would take
  more components than allowed — the cap, not the data, sets K there.
- **Train→test support shift:** the State-2 rate on label-normal test
  frames is ≥5% (≥10× the 0.5% design) on **19/28 machines**
  (unknown-flooded), up to 88% (3-4), 84% (1-6), 81% (3-1, 3-9). KS(ll
  train vs test-normal) ≥ 0.56 on all flooded machines except 1-5/3-7.
  10 of them are shift-confounded by the fixed rule.
- **H0-port (pre-registered structural prediction) is not supported as
  the main mechanism.** Train-constant channels departing in test occur
  in only 0–6.5% of State-2 frames on the 12 machines that have them;
  flooding also occurs on machines without such channels (1-3, 1-4, 1-5,
  1-8, 2-4, 2-6, 2-9, 3-4, 3-7, 3-10). The flooding is a broad distribution shift.
- Example (Fig 4, machine-3-4): the series shifts permanently at the first
  annotated incident (frame ≈2,730) and never returns to the train-half
  structure; the margin stays ≈10^3.6 for the remaining ~21k frames.
  Alarms after that point are not errors of the scorer. They show that
  the normal reference is stale.
- Non-flooded machines (1-2, 1-7, 2-1, 2-2, 2-3, 2-5, 2-7, 3-2, 3-3)
  behave as designed: State-2 rate 0.3–4.7%, binary FA 0.6–10%.

![Fig 3](../figures/smd/fig3_regime_composition.png)
![Fig 6](../figures/smd/fig6_margin_distributions.png)

Representative cases: best channel-A AUROC (machine-2-8, single 161-frame
event) and worst (machine-2-3, A 0.41 while B 0.88) —
`fig4_timeseries_machine-2-8.png`, `fig4_timeseries_machine-2-3.png`.

## 5. Baselines (same protocol, train-p99 thresholds)

| method | AUROC med | AUPRC med | F1 med | FA/10k med | events detected (micro) | delay med |
|---|---|---|---|---|---|---|
| NSAD A binary | 0.786 | 0.284 | 0.158 | 987 | 269/327 (82%) | 0.75 |
| NSAD B unknown | 0.847 | 0.385 | 0.118 | 2,675 | 302 (92%) | 0 |
| NSAD C State≠0 | – | – | 0.153 | 3,388 | 312 (95%) | 0 |
| robust univariate Z | 0.771 | 0.248 | 0.201 | **143** | 264 (81%) | 1.5 |
| Hotelling T² (PCA 90%) | 0.833 | 0.361 | 0.166 | 352 | **314 (96%)** | 0 |
| PCA-SPE | 0.848 | 0.388 | 0.130 | 1,629 | 309 (94%) | 0 |
| Isolation Forest | 0.772 | 0.239 | 0.196 | 206 | 213 (65%) | 3 |
| GMM likelihood-only (p99) | 0.847 | 0.385 | 0.117 | 3,177 | 319 (98%) | 0 |
| S1 guardrail unknown (registered secondary) | 0.845 | 0.374 | 0.150 | 581 | 272 (83%) | 0.75 |

- NSAD does **not** beat simple baselines. Hotelling T² detects as many
  events as State≠0 at ~1/10 of the median FA. Robust Z has the best
  F1/MCC and the lowest FA. AUROC ranking information is similar across
  B, PCA-SPE, T² and GMM (0.83–0.85).
- F4 ("below every baseline at equal or lower FA") is formally not met:
  robust Z, IF, PCA-SPE and S1 detect fewer events. Hotelling T² does
  dominate channel C.
- The registered secondary **S1** (the repository's existing opt-in
  guardrail path: PCA 90% + held-out floor) keeps B's ranking (0.845) and
  cuts the State-2 median FA from 2,675 to 581. This shows that the
  in-sample full-covariance floor is part of the flooding problem. It is
  not a Phase 1 result for the frozen detector.

`baseline_comparison.csv`, `baseline_summary.csv`, `baseline_meta.json`.

## 6. Computational profile

1 BLAS thread per machine, 4 machines in parallel, Intel Xeon @ 2.1 GHz,
15.7 GiB; Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, scikit-learn 1.9.1,
OpenBLAS 0.3.31/0.3.34.

| | median | range |
|---|---|---|
| fit (train, incl. in-sample prediction) | 403 s | 376–563 s |
| inference (test) | 82 s | 71–121 s |
| test throughput | 300 frames/s | 235–334 |
| peak RSS | 0.96 GB | 0.96–1.12 GB |
| CPU utilization | ≈1.0 core | — |

Total 4.1 CPU-hours for 28 machines. Fit time is dominated by the
pure-Python per-frame scorer loops (gradual scorer) run three times over
train (calibration, clean scores, in-sample prediction). Without chunking,
the kernel scorer's O(n²) Gram is infeasible at n ≈ 24–29k on 15 GB
(A2). For deployment, the kernel scorer's per-frame cost O(n_train·d) is
the main scaling term.

![Fig 8](../figures/smd/fig8_runtime_memory.png)

## 7. Pre-declared failure observations

| | criterion | outcome |
|---|---|---|
| F1 alarm FAR not transferable | median binary FA > 500/10k | **met** (987) |
| F2 support not transferable | State-2 ≥5% on normal frames, ≥14 machines | **met** (19/28) |
| F3 no ranking information | median AUROC ≤ 0.6 (A or B) | not met (0.786 / 0.847) |
| F4 below all simple baselines | — | not met formally; Hotelling T² dominates C |
| F5 computational | any machine cannot complete | met for the unmodified kernel (A2); all 28 completed with the equivalent chunking |
| E3 null | no CI excludes 0 | not met (late-window slopes), but H1–H3 not supported |

## 8. Answer and next research questions

**Answer (within the research boundary).** Without learning anomaly
signatures, the frozen detector *characterizes* SMD operational anomalies
as departures from learned normal structure: the severity margin ranks
anomalous frames, deepens inside incidents, and the two alarm channels are
complementary. It does **not** provide deployable alarms under the
official protocol, because the train-half normal reference does not
represent the test-half normal operation on most machines. It does **not**
show pre-label-onset structural change beyond the annotation boundary. On
SMD the severity margin measures distance from a stale reference as much
as incident depth, so it must not be read as incident severity.

This repeats, on server data, the repository's central principle from the
other side: *share the ruler; personalize the baseline and the history.*
The ruler (margin) transferred. A static one-shot reference did not, as
the IMS longitudinal result had predicted.

Next research questions (extracted, not done):
1. **Asset-history reference:** does a rolling or longitudinal per-machine
   normal reference (the IMS "in-service asset posterior" leg) remove the
   flooded-machine FA mass while keeping B's ranking? This is the central
   Phase 2 question. It needs a registered rule for when the reference
   may absorb new data, so that incidents are not absorbed.
2. Promote or reject the opt-in floor guardrails (S1 effect: FA 2,675 →
   581 at equal AUROC) through a registered experiment, not through this
   result.
3. Realised design rate of `trimmed_percentile` is ≈2%: document it or
   decide on it explicitly.
4. K_max=5 binds on 17/28 machines: run BIC diagnostics beyond the cap.
5. jump/gradual/drift collapse 38 channels to their mean (multivariate
   caveat). A channel-aware fast/slow vocabulary is an adapter question.
6. Post-end alarm persistence (audit §2.2) suggests that annotated ends
   precede structural recovery. Test this with a registered post-end null.

Not claimed: SOTA, physical/incident severity, root cause, failure
prediction, intrusion detection, universal domain generalization.

## 9. Reproduction

```bash
python -m tests.smd.audit
python -m pytest tests/smd/test_smd_leakage.py -q
python -m tests.smd.run_benchmark --workers 4
python -m tests.smd.evaluate
python -m tests.smd.pre_onset
python -m tests.smd.baselines
python -m tests.smd.label_disagreement
python -m tests.smd.plots
python -m tests.smd.manifest
```

See [`tests/smd/README.md`](../../tests/smd/README.md).
