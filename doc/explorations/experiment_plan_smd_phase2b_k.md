# SMD Phase 2B-K — GMM capacity diagnostic (experiment plan, frozen before any fit)

Status: **exploratory diagnostic, retrospective label use.** Frozen before any
K≠5 fit has been run and before any result of this phase has been seen.
The parent phase is `experiment_plan_smd_phase2b.md`. B1 is paused under that plan's
amendment A1. Whether to resume it is decided after this diagnostic.

## 1. Question

Phase 2B condition B2 (one group-shared compact reference, K='auto', K_max=5) lost
ranking performance and gained unknown false alarms relative to A1 (per machine).
The worst cases are Group 3 (AUROC B 0.933 → 0.852), machine-1-8 (ΔAUROC B −0.300)
and machine-3-5 (ΔState-2 +0.241).
All three B2 group models selected K=5, the cap.

**Diagnostic question.** Is the B2 deficit explained by insufficient representational
capacity of the normal-structure model? Specifically: does K_max=5 force several
machines' operating regions into the same Gaussian?

This is a diagnostic of the regime model's capacity only. It is not a new detector
condition and not a proposal for a production default.

## 2. Fixed elements (identical to B2)

| element | source |
|---|---|
| reference frames | `results/smd_phase2b/per_group/g{g}_B2.json` → `pieces` (same machines, sources, ranges, order) |
| normalization | `clean_mu`, `clean_sd` stored in `g{g}_B2_ref.npz` (not recomputed) |
| evaluation set | Phase 2A splits (`tests/smd/phase2a/blocks.py`): 149,696 eval-normal frames, 29,444 anomaly frames, 327 events |
| test normalization | the same stored group μ/σ |
| GMM | `GaussianMixture(covariance_type='full', random_state=0, reg_covar=1e-6, max_iter=200)`, default n_init/tol/init: the detector's `_fit_gmm_adaptive` settings |
| eligibility rule | the detector's own: among K ≤ K_max, keep K whose smallest predicted cluster has ≥ 50 reference frames (`min_frames_per_regime`); take the BIC minimum; fall back to K=1 |
| unknown floor | 0.5th percentile of the in-sample reference log-likelihood (the NSAD channel-B rule) |
| GMM baseline threshold | 99th percentile of the in-sample reference −ll (the Phase 2A/2B GMM-only baseline, a 1% floor) |

No kernel, jump, gradual, drift, recon or struct scorer is computed. Only the GMM
log-likelihood is used.

## 3. Fits

- One fit for each group g ∈ {1, 2, 3} and each K ∈ {1, …, 60}: 180 fits in total.
- Each fit is saved as `results/smd_phase2b_k/gmm/g{g}_K{K}.pkl`. This directory is gitignored because of its size.
- Each fit is logged to `logs/fit_k.jsonl` with: BIC, AIC, mean ll, min cluster size, eligibility, convergence, n_iter, fit seconds, pickled bytes, n_params and peak RSS.
- The K_max conditions **select** among the saved fits and never refit: `KM5`, `KM10`, `KM20`, `KM40`, `KM60`.
- Selection reads only the BIC table, never an evaluation result.
- The fit code reads no labels and no test data. An AST test checks this.

## 4. Evaluation

The evaluation code is `tests/smd/phase2b_k/evaluate_k.py`.

**For every K (1–60), as a descriptive curve.** Two alarm rules are evaluated per machine on the same ll:
- `unknown05`: ll < floor at the 0.5 percentile.
- `gmm1pct`: −ll > the 99th percentile.

Metrics:
- unknown/false-alarm rate on eval-normal frames;
- AUROC and AUPRC of −ll;
- precision, recall, F1 and MCC (raw, frame level);
- events detected, in-event occupancy, delay;
- FA per 10k.

**For the selected K values (all of KM5–KM60):**
- regime × machine composition on reference frames and on eval-normal frames;
- normalized MI between machine ID and regime: 1 − H(machine | regime) / H(machine);
- regime classes as in Phase 2B (shared / mixed / machine-specific);
- the cross-machine absorption audit, run with the Phase 2B definitions against A1.
  - Flags a–d mark events lost relative to A1.
  - A flagged event is a cross-machine candidate when more than 50% of its frames have their nearest reference neighbour on another machine.

**Compute:** fit time per K, cumulative BIC search time per K_max, model bytes, n_params and peak RSS.

**Aggregation:** per machine, per group (G1/G2/G3), all 28 machines, and flooded vs non-flooded (Phase 1 status).

**Comparators** are the existing results, read only: Phase 2A A1 and A2, and Phase 2B B2.
- For `unknown05` they are the NSAD channel-B rows.
- For `gmm1pct` they are the `gmm_likelihood_only` baseline rows.

**Paired bootstrap:** median of per-machine Δ, 95% CI, seed 20261211, B=2000.
- Pairs: KMx vs A1, A2 and B2 (all x), and KMx vs KM5 (x > 5).

**Focus cases**, reported individually: Group 3, machine-1-8 and machine-3-5.

## 5. Pre-registered reading

**Criteria vs A1.** These are the Phase 2B H1 criteria applied to channel B / `unknown05`. A condition passes when all three hold:
1. AUROC: the 95% CI lower bound of Δ median ≥ −0.02.
2. Events lost vs A1 (flag a) ≤ 6.
3. False alarms: the unknown-rate Δ CI upper bound ≤ +0.010, **and** the flooded count (unknown rate ≥ 5%) ≤ A1's count + 2.

**Capacity hypothesis:**
- **Supported:** KM5 fails, and some KMx with x ≥ 10 whose BIC-selected K > 5 in at least one group passes.
- **Partially supported:** not supported, but some such KMx improves on KM5 in at least one of these ways:
  - the AUROC Δ CI vs KM5 is entirely above 0;
  - the unknown-rate Δ CI vs KM5 is entirely below 0;
  - fewer flooded machines.
- **Not supported:** otherwise.
- **Invalid:** KM5 does not reproduce B2 channel B exactly, for any machine.

**BIC–performance relationship.** It is reported descriptively, as the K curves (AUROC, unknown rate, flooded count vs K, with the BIC-selected K marked). It is never used to choose K.
- If performance peaks at a K that BIC does not select, that is reported as a finding about the selection criterion. It does not create a new condition.

## 6. Outputs

All outputs go to `results/smd_phase2b_k/`:
- `bic_vs_K.csv`, `selected_K.csv`
- `k_curve_metrics.csv`, `machine_metrics.csv`, `group_metrics.csv`
- `paired_comparison.csv`, `event_table.csv`
- `regime_machine_composition.csv`, `integrity_k5_vs_b2.csv`
- `aggregate_summary.json`, `run_manifest.json`

Figures go to `doc/figures/smd_phase2b_k/`. The report is `doc/explorations/smd_phase2b_k_results.md`.

## 7. Compute

- 3 worker processes, one BLAS thread each.
- The fourth core stays with the running Phase 2B size probe.
- Large K values are scheduled first.
- The fit log allows resuming.

## 8. Integrity tests

`tests/smd/phase2b_k/test_phase2b_k_integrity.py`

**Before the run:**
- The reference pieces and frame count are identical to B2.
- The GMM settings are identical to the detector source.
- The fit code is label-free and test-free.
- A K=5 refit reproduces B2's reference ll to < 1e-6 and its BIC.

**After the run:**
- There is exactly one fit for each (g, K).
- The saved fits match the logged BIC.
- KM5 selects K=5, and its unknown mask is identical to B2's `test_unknown_mask` on all 28 machines.

## 9. Boundaries

- Existing Phase 1/2A/2B results are not modified.
- No production default is changed.
- Nothing is pushed or published.
- No claim is made about SOTA, unseen machines, online regime acquisition, failure prediction, root cause, physical severity or production readiness.
- Failed or negative outcomes are kept and reported.
