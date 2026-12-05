# SMD Phase 2B-K — GMM capacity diagnostic: results

Status: **exploratory diagnostic, retrospective label use.**

- Plan: `experiment_plan_smd_phase2b_k.md`. The plan, the fit/evaluation code and the integrity tests were frozen at `b4e1b40`, before any K≠5 fit. `plots_k.py` and `manifest_k.py` were added after the freeze; they only draw and hash.
- Outputs: `results/smd_phase2b_k/`
- Figures: `doc/figures/smd_phase2b_k/`

## 0. Answer

**Capacity hypothesis: not supported** (the pre-registered reading, §5 of the plan).

- **KM5 ≡ B2.** K_max=5 reproduces B2 channel B exactly on all 28 machines: identical unknown masks, ll difference 0. Its GMM-1% rule also equals B2's GMM-only baseline exactly.
- **No condition passes the criteria vs A1.** None of KM10, KM20, KM40 or KM60 meets the H1 criteria vs A1.
- **The extra capacity does not significantly help ranking.** The AUROC Δ vs KM5 is about +0.011 to +0.012, and its CI includes 0.
- **It worsens false alarms.** Unknown FAR rises: median 0.031 → 0.060 (KM10) → 0.077 (KM20). Flooded machines rise from 10 to 15 and then 18.
- **The effective ceiling is K = 12–13, not K_max.** The detector's own eligibility rule (smallest cluster ≥ 50 reference frames) disqualifies every K > 12 (G1, G2) or K > 13 (G3). KM20, KM40 and KM60 are therefore the same model.
- **The worst cases do not recover at any K from 1 to 60.**
  - machine-1-8: best AUROC 0.645 (K=16) vs 0.80 in A1.
  - machine-3-5: AUROC stays near 0.84 and the unknown rate stays ≥ 0.12 for K ≥ 3, vs 0.043 in A1.

So the B2 deficit is **not** mainly a K_max=5 capacity limit. It moves only partially and unevenly with K. The two machines that drive it do not respond to K at all.

## 1. Integrity (all passed)

`tests/smd/phase2b_k/test_phase2b_k_integrity.py`: 11 tests passed.

- **Reference identical to B2.** Same pieces and frame counts (23,700 / 23,696 / 28,695), and B2's stored μ/σ.
- **GMM settings identical to the detector source.** Checked against `lambda3_detector/regime/regime_detector.py::_fit_gmm_adaptive`.
- **The fit code reads no labels and no test data.** Checked by AST.
- **K=5 refit = B2.** Reference ll and BIC match.
- **Exactly 180 fits**, one per (g, K); the saved pickles reproduce the logged BIC.
- **KM5 = B2 on every machine.**
  - `integrity_k5_vs_b2.csv`: unknown masks identical on 28/28 machines, max |Δll| = 0.
  - Paired KM5 vs B2: every Δ = 0.

## 2. BIC and selected K

All 180 fits converged.

| K_max | G1 | G2 | G3 |
|---|---|---|---|
| 5 | 5 | 5 | 5 |
| 10 | 10 | 8 | 10 |
| 20 / 40 / 60 | 12 | 12 | 13 |

- **BIC keeps decreasing up to K=60 in every group** (fig1).
- **Eligibility, not BIC, caps K.** For K ≥ 13 (G1, G2) or K ≥ 14 (G3), at least one component is tiny: 1 frame at large K. Such a model is ineligible under the detector's rule.
- **Consequence: K_max 20, 40 and 60 select the same model.** The paired CIs for these three conditions differ only in the 4th decimal, through the bootstrap stream.

## 3. Main comparison (channel-B rule, `unknown05`; 28 machines)

| condition | K (G1/G2/G3) | median AUROC | median AUPRC | median F1 | median unknown rate | flooded (≥5%) | events detected (/327) | lost vs A1 | gained vs A1 |
|---|---|---|---|---|---|---|---|---|---|
| A1 (per-machine) | 5 each | 0.884 | 0.705 | 0.514 | 0.016 | 2 | 315 | – | – |
| A2 (per-machine, compact) | 5 each | 0.877 | 0.681 | 0.561 | 0.022 | 5 | 314 | – | – |
| B2 = KM5 | 5/5/5 | 0.853 | 0.574 | 0.373 | 0.031 | 10 | 314 | 8 | 7 |
| KM10 | 10/8/10 | 0.868 | 0.591 | 0.404 | 0.060 | 15 | 319 | 2 | 6 |
| KM20 = KM40 = KM60 | 12/12/13 | 0.873 | 0.656 | 0.434 | 0.077 | 18 | 309 | 11 | 5 |

### Paired Δ (median over machines, 95% bootstrap CI)

| pair | ΔAUROC | Δunknown rate |
|---|---|---|
| KM5 vs A1 | −0.029 [−0.059, −0.010] | +0.012 [·, +0.038] |
| KM10 vs A1 | −0.012 [−0.046, +0.004] | +0.038 [·, +0.075] |
| KM20 vs A1 | −0.011 [−0.034, +0.005] | +0.059 [·, +0.086] |
| KM10 vs KM5 | +0.011 [−0.004, +0.034] | +0.014 [+0.002, +0.037] |
| KM20 vs KM5 | +0.012 [−0.002, +0.031] | +0.024 [+0.011, +0.060] |

### Pre-registered criteria vs A1

| condition | (i) AUROC CI lo ≥ −0.02 | (ii) lost ≤ 6 | (iii) FAR |
|---|---|---|---|
| KM5 | ✗ | ✗ | ✗ |
| KM10 | ✗ (−0.046) | ✓ (2) | ✗ |
| KM20–60 | ✗ (−0.034) | ✗ (11) | ✗ |

The "partial" rule would need one of the following vs KM5. None is met:
- an AUROC CI entirely above 0;
- an unknown-rate CI entirely below 0;
- fewer flooded machines.

The unknown-rate CI vs KM5 is entirely **above** 0 (worse).

### GMM 1% baseline rule (`gmm1pct`)

Ranking is the same as above because the score is the same ll; only the threshold differs.

FA per 10k normal (median):

| condition | FA / 10k | Δ vs B2 |
|---|---|---|
| A1 | 245 | – |
| B2 / KM5 | 506 | – |
| KM10 | 932 | +152 [+59, +627] |
| KM20 | 1,183 | +457 [+203, +829] |

## 4. K curves (descriptive; K is not chosen from these)

### All 28 machines, `unknown05`, K fixed for all groups (fig3)

| K | 1 | 3 | 5 | 8 | 10 | 13 | 20 | 25 | 30 | 40 | 60 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| median AUROC | 0.810 | 0.844 | 0.853 | 0.868 | 0.866 | 0.882 | 0.877 | 0.883 | 0.873 | 0.862 | 0.870 |
| median unknown rate | 0.008 | 0.022 | 0.031 | 0.049 | 0.062 | 0.077 | 0.106 | 0.105 | 0.106 | 0.167 | 0.316 |
| flooded | 1 | 7 | 10 | 13 | 16 | 18 | 19 | 20 | 22 | 24 | 28 |

- **Ranking rises steeply from K=1 to about K=8, then plateaus** at roughly 0.87–0.89.
  - The best fixed K on the evaluation set is K=21, with a median AUROC of 0.888, about equal to A1's 0.884.
  - That K is ineligible under the detector rule. It is chosen with labels and is shown only descriptively; it is not a condition.
  - At K=21 the median unknown rate is 0.081 (vs A1 0.016), so even the label-picked capacity does not give an A1-like operating point.
- **The unknown rate rises monotonically with K.** The floor is the in-sample 0.5th percentile of the reference ll.
  - As K grows, the GMM fits the 24–29k reference frames more tightly.
  - Eval-normal frames, taken later in time, fall below that floor more often.
  - This in-sample-floor generalization gap grows with capacity, and it dominates the FAR side.

### BIC vs performance

- BIC improves monotonically up to K=60.
- AUROC does not: G1 collapses around K 25–30, and every group's AUROC is flat or lower beyond about K 13 (fig2, fig9).
- Unknown FAR worsens throughout.
- **So BIC-optimal K is not performance-optimal here.** Lower BIC tracks a tighter in-sample fit, which hurts the in-sample floor.
- The detector's ≥50-frame eligibility rule acts as the only brake. It happens to stop selection at K 12–13.
- Taking BIC's unconstrained preference, about K=60, would give a 0.32 median unknown rate with all 28 machines flooded.

## 5. Group 3 and the focus machines

### Group 3

| condition | median AUROC | flooded |
|---|---|---|
| A1 | 0.933 | 0 |
| A2 | 0.899 | 2 |
| B2 / KM5 | 0.852 | 5 |
| KM10 | 0.863 | 5 |
| KM20 | 0.882 | 6 |

- Partial ranking recovery: about 38% of the B2 → A1 gap is closed. Paired ΔAUROC KM20 vs KM5 in G3 is +0.015 [−0.012, +0.075].
- Flooding gets worse, not better.
- Paired vs A1, G3's unknown rate is +0.037 [+0.010, +0.216] at KM20.

### machine-1-8 (G1), `unknown05`

| | A1 | A2 | KM5 = B2 | KM10 | KM20 | best over K 1–60 |
|---|---|---|---|---|---|---|
| AUROC | 0.803 | 0.830 | 0.502 | 0.618 | 0.629 | 0.645 (K=16) |
| unknown rate | 0.026 | 0.027 | 0.018 | 0.195 | 0.265 | – |

- K 30–60 gives AUROC 0.45–0.49 with unknown rate 0.66–0.79.
- Ranking stays near chance at every capacity.
- Capacity buys detections only by flooding: 20/20 events at a 27% FAR.
- **Not recovered.**

### machine-3-5 (G3), `unknown05`

| | A1 | KM5 = B2 | K 1–60 range |
|---|---|---|---|
| AUROC | 0.873 | 0.848 | 0.82–0.85 |
| unknown rate | 0.043 | 0.284 | 0.15 (K=1), 0.12 (K=3), 0.28–0.37 (K ≥ 5) |

- The flooding exists at every capacity and is largest at high K.
- **Not recovered.** This points to coverage of that machine's test-time operating region by the compact group reference, not to the number of components.

### Per machine (ΔAUROC vs A1 < −0.02)

| | B2 | KM20 |
|---|---|---|
| machines harmed | 17 | 12 |

- 8 machines recover: 1-2, 1-7, 2-2, 2-3, 2-6, 3-4, 3-7, 3-8.
- 3 machines become newly harmed: 1-1, 1-4, 2-9.
- Persistent large losses at KM20: 3-2 (−0.200), 1-8 (−0.174), 3-11 (−0.141), 2-4 (−0.118). See fig6.

## 6. Regime × machine composition

Normalized mutual information between machine ID and regime, on the reference frames (`regime_machine_composition.csv`, fig7):

| group | K=5 | KM10 | KM20 | regime classes at K=5 (shared/mixed/specific) | regime classes at KM20 |
|---|---|---|---|---|---|
| G1 | 0.612 | 0.861 | 0.903 | 1/1/3 | 0/4/8 |
| G2 | 0.658 | 0.834 (K=8) | 0.914 | 2/2/1 | 0/4/8 |
| G3 | 0.620 | 0.884 | 0.938 | 4/1/0 | 0/1/12 |

- **With more components, the shared GMM re-discovers machine identity.**
  - In G3 at K=13, 12 of 13 regimes are machine-specific (≥ 80% one machine).
  - The NMI on eval-normal frames follows the same pattern (0.55 → 0.88 in G3).
- **Representational separation does not translate into detection.**
  - G3 at K=13 is close to "per-machine models inside one GMM".
  - Yet its AUROC (0.882) stays well below A1 (0.933), and its FAR is worse.
  - What is missing is not mixture components.
- **Plausible remaining factors (not tested here; hypotheses only):**
  - the budget per machine in the compact reference, about 2.2–3k frames;
  - group-level normalization instead of per-machine normalization;
  - the in-sample floor calibration.

### Absorption audit vs A1 (Phase 2B definitions, channel B only)

| K | flagged events | events with flag a (lost) | cross-machine candidates |
|---|---|---|---|
| 5 | 32 | 8 | 7 |
| 10 | 19 | 2 | 4 |
| 12–13 | 22 | 11 | 5 |

- The candidates sit in shared or mixed regimes at K=5 (5 shared, 2 mixed), and only in mixed regimes at higher K.
- None sits in a machine-specific regime.
- Cross-machine absorption exists but is small. It does not grow with capacity, and it does not explain the losses.

## 7. Compute and model size

`bic_vs_K.csv`, fig8. Fits run single-thread, one BLAS thread each.

| K | fit time | model size |
|---|---|---|
| 5 | 0.6–1.3 s | 176 KB |
| 12–13 | 2.4–4.0 s | 421–456 KB |
| 60 | 21–41 s | 2.1 MB |

- Model size grows linearly with K, at about 35 KB per component (d=38, full covariance).
- **Whole BIC search** (sum of fits K ≤ K_max, per group):

| K_max | search time per group |
|---|---|
| 5 | 1.7–4.2 s |
| 10 | 15–16 s |
| 20 | 59–70 s |
| 40 | 244–319 s |
| 60 | 637–847 s |

- All 180 fits took 0.64 CPU-hours.
- Peak worker RSS: 278 / 293 / 336 MB (G1 / G2 / G3). It is dominated by loading the reference; K has no visible effect.
- The GMM is negligible next to the full NSAD artifact: B2 models are 7.4–8.9 MB, dominated by the kernel/recon scorers.

## 8. Implications for B1

- **The diagnostic does not support "B2 failed because K_max=5 is too small".**
- **Raising K_max cannot by itself be expected to fix B1.**
  - B1 uses the full pooled reference: 324k–501k frames instead of 24k–29k.
  - Even so, the eligibility cap and the in-sample floor still apply.
  - B1's larger reference would also make the 50-frame eligibility rule much looser, allowing much higher K. Given §4, that is a FAR risk, not a likely benefit.
- **What B1 still tests, which 2B-K cannot:**
  - whether **reference coverage** (more frames per machine, full operating range) recovers machine-3-5-type flooding and machine-1-8-type ranking loss;
  - that is a different mechanism from capacity.
- The resumption decision stays with ご主人さま, as specified.

## 9. Limitations

- **Only the GMM likelihood channel was evaluated.**
  - NSAD channel A, the combined score and States C/D were not recomputed for K≠5.
  - Conclusions apply to channel B, the unknown floor, and the GMM baseline.
- **Eligibility.** The selection rule ("≥50 frames in the smallest predicted cluster") is the detector's own. Under it, K_max ≥ 20 is not distinguishable. A different rule would select differently; that is out of scope.
- **One seed** (random_state=0) and n_init=1, as in the detector. Variance across GMM initializations was not measured.
- **Scope of the evidence.**
  - Retrospective labels are used for evaluation only. 28 machines, a single dataset.
  - No claim about SOTA, unseen machines, online acquisition, failure prediction, root cause, physical severity or production readiness.
  - No production default was changed. Nothing was pushed.

## 10. Files

- Code: `tests/smd/phase2b_k/{fit_k,evaluate_k,plots_k,manifest_k,test_phase2b_k_integrity}.py`
- Results: `bic_vs_K.csv`, `selected_K.csv`, `k_curve_metrics.csv`, `machine_metrics.csv`, `group_metrics.csv`, `paired_comparison.csv`, `event_table.csv`, `regime_machine_composition.csv`, `integrity_k5_vs_b2.csv`, `aggregate_summary.json`, `run_manifest.json`, and `logs/`
- GMM pickles: `results/smd_phase2b_k/gmm/`. There are 180, 184 MB, gitignored; their sha256 are in `run_manifest.json`.
- Figures:
  - fig1 BIC vs K
  - fig2 per-group AUROC / unknown rate vs K
  - fig3 all-28 curves
  - fig4 focus machines
  - fig5 paired forest
  - fig6 per-machine ΔAUROC
  - fig7 NMI
  - fig8 compute
  - fig9 BIC vs AUROC
