# M100 ExaData Phase 1 — Shared relational normality on Rack 0: results

Status: **pre-registered study, GMM-level results complete; full NSAD validation (§13) in progress at the time of writing.**

- Plan: [`experiment_plan_m100_phase1.md`](experiment_plan_m100_phase1.md), frozen at `f3db6ee`. Numbered sections below follow the plan's section numbers (§); the unnumbered sections at the end are additions.
- Data: M100 ExaData time-aggregated anomaly-detection dataset (Zenodo 7541722, CC-BY-4.0), rack 0, 16 compute nodes (2–11, 13, 14, 16–19), 15-minute IPMI aggregates, 2020-03 to 2022-09. Data facts: [`m100_phase0_dataset_audit.md`](m100_phase0_dataset_audit.md).
- Code: `tests/m100/phase1/`. Results: `results/m100_phase1/`. Figures: `doc/figures/m100_phase1/`.

**Provenance**

| item | commit |
|---|---|
| Phase 0 (acquisition, audit) | `0a803e6` |
| Phase 1 pre-implementation (data builder, adapters) | `290595d` |
| Phase 0B (PM100 audit, rack selection) | `00dde43` |
| Rack 30 preparation + archive of two unfinished plan drafts | `8eaea07` |
| **Frozen plan, M1 conditions/budgets, manifests** | **`f3db6ee`** |
| M1 GMM diagnostics, M2 ladder, M3 scores, case studies, evaluation and figure code | `a68cab3` |
| LONO offset-only secondary variant, relational residual metrics, case-study reference fix, figures | `a4a62e2` |

**Re-runs kept on purpose** (the superseded logs are retained, not deleted):

| superseded log | what was wrong | corrected log |
|---|---|---|
| `logs/gmm_diag_firstrun_reporting_bug.log` | In the printed SUMMARY only, the reference-frame count of the compact runs showed 501,704 instead of 41,888 and NMI(regime, node) was NaN for the compact runs (mis-indexed node ids). The fits were the same: every other summary column is identical between the two logs. | `logs/gmm_diag.log` |
| `logs/cases_equalbudget_bug.log` | The individual reference of node 7 used the compact per-node quota (about 2,500 frames) instead of the node's own full reference blocks, which is not the plan's individual budget (§7). That run gave K=3 and an evaluation unknown rate of 0.25 %; the corrected run gives K=5 and 0.52 %. | `logs/cases.log` |
| `logs/lono_primary_only.log` | Not an error: the first LONO run, before the offset-only secondary variant was added. The M1-B primary rows are identical in both logs; the M1-C2 rows differ slightly between the two runs (e.g. 30 d mean 0.2045 → 0.1968). | `logs/lono.log` |

Not claimed anywhere in this report: state of the art, physical fault diagnosis, causality, online normality acquisition, production readiness.

## 0. Summary

Three findings matter.

**(a) On this idle rack a shared reference is not worse than an individual reference, and is markedly better behaved.**
All four shared conditions are non-inferior to the individual control M1-I on the pre-registered primary metric (unknown rate on evaluation-period normal candidates at threshold T1). The upper 95 % bound of the node-paired difference is −0.16 to −0.35 percentage points against a margin of +1 pp (pre-registered block bootstrap, 35 four-day blocks). No node exceeds the tolerated 5 % under any shared condition (worst node 2.0–3.4 %); two of 15 nodes exceed it under M1-I (node 13 at 34.5 %, node 18 at 74.9 %). The instability of M1-I comes from its per-node unknown floor, not from its GMM (§8).

**(b) Relational residuals make the learned regimes much less node-specific.**
NMI(regime, node id) is 0.109 for the relational model M1-C1, against 0.532 for the absolute-level model M1-A and 0.199 for the calibrated model M1-B (compact budget; 0.079 / 0.522 / 0.106 on the matched budget).

**(c) What breaks transfer to an unseen node is the *scale* estimate from a short commissioning window, not the offset.**
With offset and scale both estimated from a 24 h window, 0 of 15 held-out nodes stay under 5 %. With the offset from the same 24 h window and the scale from the training population, 13 of 15 do, and more commissioning data adds nothing. Node 7 fails at every few-shot budget (unknown rate 1.000) because its earliest reference data are not representative of its later state; it is the only node that does *better* without any of its own data (zero-shot 1.3 %). H4 is nevertheless **not supported as pre-registered** (§10).

Against the Nagios label the likelihood ranks poorly (median AUROC 0.54–0.63). As Phase 0 already concluded, that label is a scheduler-client health signal, so this is neither evidence that the physical measurement is wrong nor evidence that it detects physical faults (§14.2).

## 2. Hypothesis verdicts

"Non-inferior", the margin and the 5 % ceiling are those of §14.5; T1 is defined in §9; "compact" in §7. Node-paired comparisons use **15 nodes**: node 19 has no evaluation-period normal candidate (§5.4).

| id | frozen decision rule (quoted from the plan) | evidence | verdict |
|---|---|---|---|
| H1 | "M1-A compact is **not** non-inferior to M1-I, **or** its worst-node T1 unknown rate is > 5% while M1-I's is ≤ 5%" | M1-A compact is non-inferior (paired mean difference −7.92 pp, 95 % CI [−19.32, −0.21] pp). Its worst node is 2.46 % (node 4). It is M1-I that exceeds the ceiling (74.9 %, node 18). | **Not supported.** On idle rack 0, absolute-level heterogeneity did not degrade the shared model. |
| H2 | "M1-B compact is non-inferior to M1-I **and** its worst node is ≤ 5%" | Non-inferior (mean −8.03 pp, CI [−19.68, −0.45] pp). Worst node 2.16 % (node 4). | **Supported.** |
| H3 | "M1-C1 **or** M1-C2 is non-inferior to M1-I **and** NMI(regime, node id) of M1-C1 is lower than that of M1-A and of M1-B. If only the NMI part holds: 'partial'" | M1-C1 compact non-inferior (mean −7.94 pp, CI [−19.58, −0.32] pp); M1-C2 compact also (CI upper −0.45 pp). NMI: C1 0.109 < B 0.199 < A 0.532 (compact); 0.079 / 0.106 / 0.522 (matched). | **Supported.** |
| H4 | "Leave-one-node-out few-shot unknown rate on the held-out node is within +1 percentage point of in-sample M1-B, paired by node. The smallest sufficient budget is reported" | Primary variant (offset and scale from the window): mean difference +93.9 pp (24 h), +22.3 pp (72 h), +9.3 pp (7 d), +8.0 pp (30 d). Best case is the secondary offset-only variant: +0.40 to +0.49 pp excluding node 7, but the upper 95 % bound is 1.08–1.18 pp; including node 7 the mean is +7.0 pp. No budget is sufficient. | **Not supported as pre-registered.** |
| H5 | "Descriptive only: onset, depth, growth, persistence, recovery, order, co-occurrence" | §11. | **Descriptive, reported.** |
| H6 | "Descriptive contingency only. A disagreement is not an error of either side" | §12. | **Descriptive, reported.** |

Reading note for H1–H3: the paired *mean* difference (about −8 pp) is driven by the two nodes on which M1-I fails (13 and 18). The paired *median* difference is −0.26 to −0.45 pp. The shared conditions have the lower unknown rate on 10–11 of the 15 nodes and the higher one on 3–5; the largest per-node disadvantage is +2.1 to +2.9 pp at node 4, where the M1-I threshold is vacuous (§8).

## 5. Data actually used

Normal-candidate frames per period (`split_manifest.csv`, `fig1_split_normal_candidates.png`):

| period | grid rows (16 nodes) | normal candidates | power-off-like rows |
|---|---|---|---|
| ref | 996,096 | 507,329 | 1,818 |
| guard | 43,008 | 33,136 (unused) | 0 |
| cal | 188,928 | 154,303 | 24 |
| eval | 205,699 | 164,604 | 764 |

- Reference blocks (§7, `reference_block_manifest.csv`): 1,548 blocks and 501,704 frames in the individual / matched budget; 134 blocks and 41,888 frames in the compact budget (2,484–2,828 frames per node).
- **Nodes 3–6** have 7,034 reference normal candidates each (7,022 after block cutting, 24 blocks); the other nodes have 34,953–40,989.
- **Node 19** has 9,875 calibration-period and **0** evaluation-period normal candidates.
- Node 3 has only 1,651 calibration-period normal candidates, node 2 has 4,597; the others have 8,725–11,175.
- Per-node calibration (§6.3, `node_calibration_parameters.csv`, `fig2_calibration_parameters.png`): the resolution floor was applied to 147 of 320 node × feature scales (46 %). It applies on all 16 nodes for `p0_mem_power`, `p1_mem_power`, `fan_disk_power` and `ps0_input_power`, on 15 for `total_power` and `fan_rpm_mean`, and on none for the temperature features. On an idle rack the power and fan channels move by less than one quantisation step.

## 6.4 Relational adapter quality

Sources: `relational_model_parameters.csv`, `relational_model_fit.json`, `relational_residual_metrics.csv`; `fig3_relational_slopes.png`, `fig4_relational_residual_quality.png`.

| relation | target | shared slopes β | mean within-node R² (range over nodes) | nodes identifiable | limiting predictor: mean 5–95 % range ÷ resolution (range over nodes) | pooled σ |
|---|---|---|---|---|---|---|
| R1_cpu0 | `cpu0_core_temp_mean` | 0.198 °C/W on `p0_power`; 0.876 on `ambient` | 0.939 (0.715–0.981) | 13/16 (81 %) | `p0_power` 7.7 (1.3–16.0) | 0.5 °C (floor) |
| R2_cpu1 | `cpu1_core_temp_mean` | 0.220 °C/W on `p1_power`; 0.690 on `ambient` | 0.855 (0.607–0.966) | 11/16 (69 %) | `p1_power` 6.9 (0.8–13.6) | 0.548 °C |
| R3_psu | `ps1_input_power` | 0.709 W/W on `ps0_input_power` | 0.564 (0.262–0.827) | 6/16 (37.5 %) | `ps0_input_power` 2.93 (0.71–8.98) | 5 W (floor) |
| R4_gpu | `gpu_core_temp_mean` | 0.0198 °C/W on `total_power`; 0.750 on `ambient` | 0.884 (0.162–0.959) | 9/16 (56 %) | `total_power` 2.7 (0.16–6.0) | 0.5 °C (floor) |

- `ambient` is identifiable on every node (range 22–62 × resolution). The within-node correlation between the two predictors is 0.15–0.19, so collinearity is not a concern.
- **R3 is weakly identifiable.** The PSU input-power range is only 2.93 × the 10 W resolution on average (median 1.24 ×), and 10 of 16 nodes fall below the 2 × criterion. The per-node slope ranges from 0.45 to 1.32 against the shared 0.709. As the plan requires, R3 was **not forced, replaced or re-specified**; it is kept and reported as weakly identifiable.
- R4 is identifiable on 9 nodes only, limited by the 20 W quantisation of `total_power`.

**Period drift (a limitation, not a result about nodes).** The per-node intercept α is the reference-period median, so the reference-period median residual is zero by construction. It does not stay there. Median over nodes of the per-node residual statistics, in units of the pooled robust scale σ:

| relation | mean residual: ref / cal / eval | residual IQR: ref / cal / eval |
|---|---|---|
| R1_cpu0 | −0.10 / −0.07 / −0.05 | 1.31 / 0.52 / 0.56 |
| R2_cpu1 | 0.03 / −1.04 / −0.64 | 1.43 / 0.73 / 0.74 |
| R3_psu | −0.14 / −0.23 / −0.21 | 1.40 / 0.55 / 0.61 |
| R4_gpu | 0.01 / −0.35 / −0.21 | 0.77 / 0.48 / 0.43 |

The R2 shift is the largest (per-node median residual between −4.67 and −0.27 σ in the calibration period). The residual spread roughly halves after the reference period. The relational intercept is therefore not stationary over a year. Whether this is seasonal, a facility change or sensor drift cannot be told from these data.

## 8. M1 — GMM diagnostics

Run before any NSAD validation, as planned. Sources: `gmm_diagnostics_summary.csv`, `gmm_diagnostics_node.csv`, `regime_node_composition.csv`, `logs/gmm_diag.log`; `fig5_gmm_diagnostics.png`, `fig6_regime_node_composition.png`.

Unknown rates are on normal candidates. "Mean" is the unweighted mean over the 15 nodes with evaluation-period normal candidates (the CSV column is named `…_pooled`; the frame-weighted pooled values are 0.44–0.59 % for the shared conditions and 8.9 % for M1-I). The calibration gap is the calibration-period mean log-likelihood minus the in-sample one.

| condition | budget | K | ref frames | NMI(regime, node) | eval unknown @T1, mean | eval unknown @T1, worst (node) | eval unknown @T0, mean | cal unknown @T0, mean | calibration gap, mean | T0 | T1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| M1-I | individual | 2–5 per node (median 5) | 501,704 | 0.193 ¹ | 8.48 % | 74.9 % (18) | 36.1 % | 20.9 % | −64.4 | per node | per node |
| M1-A | compact | 5 | 41,888 | 0.532 | 0.56 % | 2.46 % (4) | 8.92 % | 6.79 % | −10.8 | −24.9 | −105.7 |
| M1-B | compact | 5 | 41,888 | 0.199 | 0.45 % | 2.16 % (4) | 6.72 % | 3.01 % | −10.0 | −26.6 | −127.3 |
| M1-C1 | compact | 5 | 41,888 | 0.109 | 0.55 % | 2.90 % (4) | 1.53 % | 1.09 % | −1.27 | −12.5 | −25.2 |
| M1-C2 | compact | 5 | 41,888 | 0.255 | 0.46 % | 2.10 % (4) | 13.07 % | 8.90 % | −16.4 | −32.9 | −273.5 |
| M1-A | matched | 5 | 501,704 | 0.522 | 0.58 % | 3.44 % (4) | 3.18 % | 1.21 % | −5.96 | −35.6 | −70.6 |
| M1-B | matched | 5 | 501,704 | 0.105 | 0.51 % | 2.35 % (4) | 2.02 % | 1.15 % | −6.21 | −32.2 | −62.5 |
| M1-C1 | matched | 4 | 501,704 | 0.079 | 0.51 % | 2.03 % (4) | 1.42 % | 1.12 % | −1.21 | −12.6 | −20.7 |
| M1-C2 | matched | 5 | 501,704 | 0.154 | 0.55 % | 2.61 % (4) | 3.68 % | 2.04 % | −7.55 | −36.4 | −73.7 |

¹ For M1-I the regime labels come from 16 separate models, so this NMI is not comparable with the shared conditions and plays no part in H3.

**K.** Every shared condition selected K=5, the cap, except M1-C1/matched (K=4). In M1-C1/compact the BIC is still decreasing at K=5. The individual models selected K=5 on ten nodes, K=4 on five (4, 5, 6, 14, 19) and K=2 on node 2. The cap was therefore hit; the secondary K_max 10/20 experiment that §8 allows in that case was **not run** in Phase 1.

**Shared conditions.** At T1 the mean unknown rate on evaluation normal candidates is 0.45–0.58 % and the worst node is 2.0–3.4 % (always node 4), for both budgets.

**Individual control.** M1-I gives 8.5 % on average (node median 0.68 %; §14.0) and 74.9 % on its worst node. The mechanism is visible per node:

| node | K | ref frames | T0 | T1 | calibration gap | cal unknown @T0 | eval unknown @T0 | eval unknown @T1 |
|---|---|---|---|---|---|---|---|---|
| 2 | 2 | 38,980 | −32.4 | −53.9 | −3.3 | 0.8 % | 6.3 % | 4.5 % |
| 3 | 5 | 7,022 | −13.1 | −1,130.5 | −66.8 | 95.8 % | 77.8 % | 0.3 % |
| 4 | 4 | 7,022 | −15.7 | −9,579.6 | −461.3 | 100.0 % | 98.3 % | 0.0 % |
| 5 | 4 | 7,022 | −11.9 | −1,854.1 | −71.2 | 82.0 % | 96.8 % | 4.5 % |
| 6 | 4 | 7,022 | −25.9 | −7,284.3 | −355.3 | 28.3 % | 41.2 % | 0.1 % |
| 7 | 5 | 40,200 | −22.0 | −55.4 | −12.2 | 1.9 % | 2.1 % | 0.6 % |
| 8 | 5 | 40,330 | −18.5 | −77.3 | −6.0 | 1.1 % | 1.1 % | 0.3 % |
| 9 | 5 | 40,989 | −20.0 | −112.8 | −11.4 | 1.4 % | 40.3 % | 0.9 % |
| 10 | 5 | 40,859 | −17.9 | −70.3 | −6.2 | 1.2 % | 11.6 % | 0.7 % |
| 11 | 5 | 40,978 | −21.3 | −35.9 | −10.4 | 2.5 % | 15.5 % | 1.5 % |
| 13 | 5 | 40,984 | −20.9 | −27.3 | −7.6 | 5.7 % | 52.5 % | 34.5 % |
| 14 | 4 | 40,329 | −23.6 | −28.4 | −3.3 | 0.8 % | 14.5 % | 3.9 % |
| 16 | 5 | 39,141 | −20.4 | −85.2 | −8.8 | 11.9 % | 51.1 % | 0.2 % |
| 17 | 5 | 40,475 | −24.7 | −37.6 | −2.6 | 1.1 % | 0.6 % | 0.3 % |
| 18 | 5 | 35,398 | −30.7 | −13.8 | −3.5 | 0.4 % | 31.3 % | 74.9 % |
| 19 | 4 | 34,953 | −27.0 | −13.2 | +0.3 | 0.1 % | – | – |

- M1-I's mean calibration gap is **−64.4** log-likelihood units, against **−1.2** for M1-C1 (−6 to −16 for the other shared conditions).
- **Nodes 3–6** have only 7,022 reference frames each. Their models do not cover the calibration period: the calibration-period T1 collapses to −1,130 … −9,580. T1 then becomes vacuous (0.0–4.5 % unknown), while T0 flags 41–98 % of the evaluation frames.
- **Node 18** goes the other way: its T1 (−13.8) is *stricter* than its T0 (−30.7), and it flags 74.9 % of the evaluation normal candidates. Node 13 behaves similarly to a lesser degree (T1 −27.3, 34.5 %).

**Conclusion.** A per-node floor taken from an independent period is unstable when the per-node reference is short or when the node's likelihood level moves between periods. The unknown floor is the fragile part, not the GMM.

**Two qualifications on the shared result.**

1. *The favourable shared numbers are T1 numbers.* For the shared models T1 is far below T0 (e.g. −105.7 against −24.9 for M1-A compact), i.e. the calibration period already lies lower in likelihood than the reference. Under the production-default in-sample floor T0, the compact shared conditions give a mean unknown rate of 6.7–13.1 % (M1-C1: 1.5 %), with 4 of 15 nodes above 5 % (M1-C1: 1). Node 4 alone reaches 94.9 % under M1-A compact at T0. The matched budget lowers this to 1.4–3.7 %.
2. *Every shared model spends one regime on node 7.* In each shared fit one regime consists entirely (compact: 384 frames, exactly one reference block; matched: 5,262 frames, 9,605 at 98 % for M1-C1) of node-7 frames. This includes M1-C1, which has no cooling input. See §10 and §12 for what is known about node 7's early reference data.

## 9 / 14. Thresholds and evaluation

T0 and T1 as defined in §9. For the shared conditions T1 is one pooled value; for M1-I it is necessarily per node (16 models). No threshold was tuned on evaluation data or on labels. Sources: `model_metrics.csv`, `node_metrics.csv`, `node_metrics_labels.csv`, `non_inferiority.json`, `logs/evaluate.log`; `fig7_node_unknown_rate.png`.

### 14.0 Which unknown rate is which

Three different numbers in this report are all called an "unknown rate". They differ in **population**,
**threshold** and **aggregation**, and are not comparable across those axes. Source:
`unknown_rate_population_threshold.csv`.

| population | definition | frames | nodes |
|---|---|---|---|
| normal candidates (**primary**, §5.3) | Nagios OK **and** all 20 core features finite **and** not power-off-like | 164,604 | 15 |
| all OK-labelled scorable frames (§12) | Nagios OK **and** scorable; power-off-like frames included | 173,592 | 15 |
| all scorable frames | every evaluation frame with finite features, any label | 199,061 | 16 |

Unknown rate on the evaluation period, in %:

| condition | population | @T0 node median | @T0 node mean | @T1 node median | @T1 node mean |
|---|---|---|---|---|---|
| M1-I (individual) | normal candidates | 31.31 | 36.06 | **0.68** | **8.48** |
| M1-I (individual) | all OK-labelled | **31.86** | 36.31 | 0.89 | 8.68 |
| M1-I (individual) | all scorable | 24.97 | 34.11 | 1.49 | 11.45 |
| M1-B compact (shared) | normal candidates | 3.00 | 6.72 | 0.25 | 0.45 |
| M1-B compact (shared) | all OK-labelled | 3.41 | 7.04 | 0.27 | 0.48 |
| M1-B compact (shared) | all scorable | 2.83 | 6.71 | 0.25 | 0.66 |

So the two figures quoted elsewhere in this report are reconciled as follows. The **31.9 %** of §12 is
M1-I-style individual references, **all OK-labelled frames**, at **T0**, as a **node median**. The
**8.5 %** of §14.1 is M1-I, **normal candidates**, at **T1**, as a **node mean**. Changing the
population moves the figure by at most 0.6 pp; the gap is **the threshold** (T0 → T1: 31.3 % → 0.68 %
median) and, secondarily, **the aggregation** (median 0.68 % vs mean 8.48 %, because nodes 13 and 18
carry the mean). Only the normal-candidate / T1 / per-node figure enters a decision rule (§14.5);
the others are descriptive.

### 14.1 Primary — normal candidates only (15 nodes; node 19 excluded, it has none)

| condition | budget | unknown @T1: mean | median | worst (node) | nodes > 5 % | false-alarm episodes | longest episode | paired mean diff vs M1-I | 95 % CI | non-inferior (upper < +1 pp) |
|---|---|---|---|---|---|---|---|---|---|---|
| M1-I | individual | 8.48 % | 0.68 % | 74.91 % (18) | **2 / 15** | 1,925 | 479 h | – | – | – |
| M1-A | compact | 0.56 % | 0.27 % | 2.46 % (4) | 0 / 15 | 181 | 16.25 h | −7.92 pp | [−19.32, −0.21] | yes |
| M1-B | compact | 0.45 % | 0.25 % | 2.16 % (4) | 0 / 15 | 182 | 16.25 h | −8.03 pp | [−19.45, −0.35] | yes |
| M1-C1 | compact | 0.55 % | 0.36 % | 2.90 % (4) | 0 / 15 | 266 | 16.25 h | −7.94 pp | [−19.33, −0.29] | yes |
| M1-C2 | compact | 0.46 % | 0.19 % | 2.10 % (4) | 0 / 15 | 145 | 16.25 h | −8.03 pp | [−19.43, −0.34] | yes |
| M1-A | matched | 0.58 % | – | 3.44 % (4) | 0 / 15 | 258 | – | −7.90 pp | [−19.25, −0.16] | yes |
| M1-B | matched | 0.51 % | – | 2.35 % (4) | 0 / 15 | 206 | – | −7.97 pp | [−19.37, −0.30] | yes |
| M1-C1 | matched | 0.51 % | – | 2.03 % (4) | 0 / 15 | 236 | – | −7.97 pp | [−19.36, −0.32] | yes |
| M1-C2 | matched | 0.55 % | – | 2.61 % (4) | 0 / 15 | 226 | – | −7.93 pp | [−19.31, −0.25] | yes |

- The compact budget is the one named in the decision rules; the matched rows are reported for completeness.
- The CI column is the **pre-registered** block bootstrap (plan §14.4): 2,000 resamples, seed 20261206, **35 blocks of 384 frames (4 days)** over the 133-day evaluation period, resampled jointly across nodes, then nodes with replacement. A first run used 1-day blocks by mistake (134 blocks, deviation D3); it gave upper bounds of −0.31 to −0.47 pp, i.e. the same verdict with slightly narrower intervals. The secondary node-only bootstrap (nodes resampled, time pooled) gives upper bounds of −0.24 to −0.45 pp.
- Between-node consistency: the standard deviation of the per-node unknown rate is 0.6–0.8 pp for the shared compact conditions and 20.3 pp for M1-I.
- **Evaluable rate: 96.8 % for every condition** (mean over the 16 nodes; 199,061 of 205,699 evaluation grid rows are scorable; node 19 is 83.8 %). It is the same for all conditions because scorability depends only on the 20 core features being finite.

Per-node unknown rate at T1, in %, compact budget (15 nodes):

| node | M1-I | M1-A | M1-B | M1-C1 | M1-C2 |
|---|---|---|---|---|---|
| 2 | 4.48 | 0.17 | 0.28 | 0.35 | 0.90 |
| 3 | 0.26 | 0.20 | 0.26 | 0.37 | 0.26 |
| 4 | 0.00 | 2.46 | 2.16 | 2.90 | 2.10 |
| 5 | 4.48 | 1.55 | 1.59 | 1.40 | 1.56 |
| 6 | 0.14 | 0.64 | 0.59 | 0.54 | 0.55 |
| 7 | 0.64 | 0.70 | 0.66 | 0.27 | 0.79 |
| 8 | 0.26 | 0.27 | 0.19 | 0.47 | 0.19 |
| 9 | 0.94 | 0.32 | 0.17 | 0.53 | 0.13 |
| 10 | 0.68 | 1.70 | 0.37 | 0.31 | 0.23 |
| 11 | 1.53 | 0.41 | 0.25 | 0.53 | 0.12 |
| 13 | 34.51 | 0.01 | 0.10 | 0.36 | 0.01 |
| 14 | 3.91 | 0.01 | 0.15 | 0.14 | 0.00 |
| 16 | 0.22 | 0.00 | 0.02 | 0.02 | 0.00 |
| 17 | 0.26 | 0.00 | 0.00 | 0.00 | 0.00 |
| 18 | 74.91 | 0.00 | 0.02 | 0.01 | 0.01 |

### 14.2 Secondary — against the Nagios label

Positive class = CRITICAL frames; scorable, labelled evaluation frames only; unscorable frames are not counted as negatives. All 16 nodes are evaluable here (node 19 included). There are 25,153 CRITICAL frames in 57 label episodes; nodes 2, 3 and 19 hold 23,926 of them (95 %).

| condition | budget | median AUROC | median AUPRC | median F1 | label episodes detected (/57) | median occupancy |
|---|---|---|---|---|---|---|
| M1-I | individual | 0.589 | 0.020 | 0.007 | 18 | 1.46 % |
| M1-A | compact | 0.559 | 0.015 | 0.039 | 18 | 0.22 % |
| M1-B | compact | 0.542 | 0.019 | 0.033 | 16 | 0.23 % |
| M1-C1 | compact | 0.588 | 0.006 | 0.000 | 3 | 0.38 % |
| M1-C2 | compact | 0.570 | 0.014 | 0.042 | 13 | 0.18 % |
| M1-A | matched | 0.543 | 0.015 | 0.001 | 12 | 0.27 % |
| M1-B | matched | 0.567 | 0.017 | 0.024 | 15 | 0.29 % |
| M1-C1 | matched | 0.635 | 0.007 | 0.000 | 3 | 0.43 % |
| M1-C2 | matched | 0.580 | 0.018 | 0.023 | 14 | 0.35 % |

- Median AUROC 0.54–0.63, median AUPRC 0.006–0.020, 3–18 of 57 label episodes detected, occupancy 0.2–1.5 %.
- Per-node AUROC spans 0.42–0.91 for M1-B compact and 0.04–0.95 for M1-I. Node 10 (805 CRITICAL frames) is the one node where the label and the likelihood move together under every condition (AUROC 0.88–0.95).
- The median detection delay is 0 min for most conditions, but it is computed over very few detected episodes and is not interpreted.

**Interpretation, as in Phase 0.** The Nagios label is scheduler-client health as judged by operations tooling (Phase 0 §2.7). In rack 0, 67 % of raw label events are rack-wide transitions and about half are a single 15-minute row. A low AUROC against this label is therefore not evidence that the physical measurement is wrong. Equally, nothing here shows that the measurement detects physical faults: **no claim of physical-fault detection is made either way.**

## 10. M2 — leave-one-node-out and the calibration ladder

16 folds; the shared GMM, calibration population and relational β come from the 15 training nodes; T1 comes from the training nodes' calibration period. All folds selected K=5. Node 19 is recorded as `no_eval_normal_candidate` in every row, so each ladder step has **15 folds**. No fold was short of calibration data (nodes 3–6 have 7,034 ≥ 2,880 frames). Sources: `leave_one_node_out.csv`, `calibration_ladder.csv`, `lono_vs_insample.json`, `logs/lono.log`; `fig8_calibration_ladder.png`.

Two few-shot variants are reported:

- **offset and scale** (primary, the plan's M2-B): median and max(IQR, resolution) both from the commissioning window;
- **offset only** (secondary, added after the first run, see §18): median from the window, scale from the training-population median.

Unknown rate at T1 on the held-out node, M1-B. In-sample M1-B compact is 0.45 % (mean of the same 15 nodes).

| variant | budget | mean | median | nodes ≤ 5 % | mean excl. node 7 | paired diff vs in-sample: mean (upper 95 %) | same, excl. node 7 | within +1 pp |
|---|---|---|---|---|---|---|---|---|
| zero-shot | – | 54.5 % | 93.9 % | 5 / 15 | 58.3 % | +54.1 pp (78.9) | +57.9 pp (79.4) | no |
| offset and scale | 24 h | 94.3 % | 98.1 % | 0 / 15 | 94.0 % | +93.9 pp (97.5) | +93.5 pp (97.4) | no |
| offset and scale | 72 h | 22.7 % | 6.2 % | 7 / 15 | 17.2 % | +22.3 pp (38.2) | +16.8 pp (30.7) | no |
| offset and scale | 7 d | 9.7 % | 2.5 % | 12 / 15 | 3.3 % | +9.3 pp (22.8) | +2.8 pp (4.9) | no |
| offset and scale | 30 d | 8.4 % | 1.4 % | 13 / 15 | 1.9 % | +8.0 pp (21.3) | +1.5 pp (2.3) | no |
| offset only | 24 h | 7.5 % | 0.26 % | 13 / 15 | 0.87 % | +7.0 pp (20.4) | +0.43 pp (1.12) | no |
| offset only | 72 h | 7.4 % | 0.24 % | 13 / 15 | 0.84 % | +7.0 pp (20.4) | +0.40 pp (1.08) | no |
| offset only | 7 d | 7.5 % | 0.29 % | 13 / 15 | 0.93 % | +7.1 pp (20.5) | +0.49 pp (1.18) | no |
| offset only | 30 d | 7.5 % | 0.26 % | 13 / 15 | 0.88 % | +7.0 pp (20.5) | +0.44 pp (1.17) | no |

Per held-out node, M1-B, unknown rate at T1 in %:

| node | zero-shot | o+s 24 h | o+s 72 h | o+s 7 d | o+s 30 d | offset-only 24 h | offset-only 30 d |
|---|---|---|---|---|---|---|---|
| 2 | 0.7 | 100.0 | 44.6 | 0.9 | 4.7 | 1.1 | 0.6 |
| 3 | 93.9 | 73.4 | 50.0 | 0.8 | 1.3 | 0.3 | 0.3 |
| 4 | 100.0 | 95.5 | 83.2 | 6.6 | 7.3 | 6.4 | 6.6 |
| 5 | 100.0 | 88.0 | 24.7 | 4.0 | 3.3 | 1.7 | 1.6 |
| 6 | 100.0 | 77.4 | 8.1 | 2.0 | 2.3 | 1.8 | 2.1 |
| 7 | 1.3 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| 8 | 100.0 | 91.2 | 4.1 | 3.8 | 1.4 | 0.5 | 0.6 |
| 9 | 1.4 | 99.6 | 6.2 | 3.4 | 1.6 | 0.3 | 0.2 |
| 10 | 100.0 | 99.0 | 1.9 | 1.4 | 2.0 | 0.2 | 0.3 |
| 11 | 0.1 | 99.2 | 0.9 | 1.0 | 0.9 | 0.0 | 0.0 |
| 13 | 100.0 | 99.9 | 0.9 | 2.5 | 0.7 | 0.0 | 0.0 |
| 14 | 100.0 | 99.5 | 2.5 | 3.4 | 0.6 | 0.0 | 0.0 |
| 16 | 0.0 | 96.9 | 0.3 | 0.7 | 0.3 | 0.0 | 0.0 |
| 17 | 9.1 | 97.6 | 0.9 | 0.3 | 0.1 | 0.0 | 0.0 |
| 18 | 11.4 | 98.1 | 12.8 | 15.1 | 0.4 | 0.0 | 0.0 |

**H4: not supported as pre-registered.** The margin was +1 pp against in-sample M1-B (0.45 %), paired by node. No variant and no budget meets it. The best case is the offset-only variant excluding node 7: the point estimate is +0.4 pp, but the upper 95 % bound is 1.08–1.18 pp and misses the margin. Including node 7 the mean difference is +7.0 pp. No "smallest sufficient budget" exists.

**Substantive finding.**

- *Offset and scale from the window.* 24 h gives 0/15 nodes under 5 %; 72 h gives 7/15; 7 d gives 12/15; 30 d gives 13/15 (the two failures are node 7 at 100 % and node 4 at 7.3 %).
- *Offset from the window, scale from the training population.* 24 h already gives 13/15, and more data adds nothing: the mean is 7.4–7.5 % at every budget, all of it node 7 (100 %) and node 4 (6.4–6.6 %).
- *Zero-shot* (population-median calibration) splits the nodes: 5/15 are under 5 % (nodes 2, 7, 9, 11, 16), two are at 9–11 % (nodes 17, 18) and eight are at 94–100 %.

So the offset is what commissioning must measure. Estimating the robust scale from a short window is what destroys transfer: over one idle day the IQR of a feature is near zero, the scale falls to the resolution floor, and ordinary later variation then becomes a large z-score. The ladder is not monotone for the same reason (node 18: 12.8 % at 72 h, 15.1 % at 7 d, 0.4 % at 30 d).

**Node 7.** Node 7 fails at every few-shot budget in both variants (unknown rate 1.000), yet passes zero-shot (1.3 %) and in-sample (0.66 %). Its *offset* from the commissioning window is therefore what is wrong. A post hoc read-only look at the cached features (not a pre-registered output; no fit) is consistent with this: over node 7's earliest 24 h and 30 d of reference normal candidates (from 2020-05-11), the median `fan_rpm_mean` is about 7,875 RPM and `fan_disk_power` about 158–160 W, against 4,516 RPM and 32.7 W over its whole reference period and 4,496–4,545 RPM on the other 15 nodes in the same early window. Node 7 has 5,723 reference normal-candidate frames above 6,000 RPM; no other node has more than 191. The same look gives first-24 h IQRs of 0–2.9 W for `total_power` (resolution 20 W) and 0.1–0.9 °C for `cpu0_core_temp_mean` (resolution 1 °C, full-reference IQR about 2.9 °C), which is the scale collapse described above. How this early high-fan state relates to the low readings of fan `fan1_1` (§12) was not examined.

**M1-C2** (calibrated + relational; secondary). It transfers worse than M1-B in every cell: offset and scale 95.2 % / 25.2 % / 35.3 % / 19.7 % mean at 24 h / 72 h / 7 d / 30 d (0, 3, 5 and 12 of 15 nodes under 5 %); offset only 7.8–8.2 % mean, +0.8 to +1.2 pp excluding node 7 with an upper bound of 2.2–3.4 pp. Node 4 is at 8–18 % in the offset-only variant.

## 11. M3 — subsystem scores

One GMM per subsystem on the calibrated shared reference (compact budget). Score = −log-likelihood standardised by the calibration-period median and IQR; threshold = calibration-period 99.5 percentile; persistence = 4 consecutive frames. Every scorable evaluation frame is scored, not only normal candidates. Sources: `subsystem_models.csv`, `subsystem_deviation_scores.csv`, `subsystem_cooccurrence.csv`, `event_onset_order.csv`, `structural_recovery.csv`, `logs/subsystems.log`; `fig9_subsystem_episodes.png`, `fig10_onset_order.png`, `fig11_structural_recovery.png`.

### Episodes (evaluation period, 16 nodes, 1,530 episodes)

| subsystem | K | dim | threshold | episodes | nodes affected | median depth (max score) | total hours | median persistence | median recovery | max recovery |
|---|---|---|---|---|---|---|---|---|---|---|
| Node Power | 5 | 1 | 3.39 | 146 | 14 | 3.62 | 380.50 | 1.25 h | 0.25 h | 19.25 h |
| CPU Power | 5 | 4 | 5.00 | 161 | 13 | 6.64 | 631.75 | 1.50 h | 0.25 h | 100.00 h |
| Memory Power | 4 | 2 | 0.81 | 144 | 15 | 1.60 | 279.50 | 1.25 h | 0.50 h | 35.50 h |
| PSU | 5 | 2 | 6.45 | 134 | 15 | 9.24 | 438.50 | 1.50 h | 0.25 h | 12.75 h |
| CPU Thermal | 5 | 4 | 2.62 | 152 | 14 | 4.03 | 665.00 | 1.75 h | 0.25 h | 16.00 h |
| GPU Thermal | 5 | 2 | 5.11 | 152 | 13 | 16.87 | 457.00 | 1.50 h | 0.25 h | 124.50 h |
| Memory Thermal | 5 | 1 | 1.86 | 244 | 16 | 2.35 | 1,541.25 | 2.50 h | 1.13 h | 98.25 h |
| Cooling | 5 | 2 | 3.28 | 79 | 7 | 6.07 | 217.00 | 1.00 h | 1.00 h | 14.00 h |
| PCIe Thermal | 5 | 1 | 3.28 | 234 | 15 | 14.69 | 918.00 | 1.75 h | 0.25 h | 18.00 h |
| Relational | 5 | 4 | 8.31 | 84 | 10 | 20.16 | 273.50 | 1.25 h | 0.25 h | 6.50 h |

- Depth is in units of the calibration-period IQR of each subsystem's score, so it is comparable across rows only in that standardised sense.
- Recovery is the time from the last above-threshold frame to the start of the first 1 h run below threshold. A median of 0.25 h means that most episodes end cleanly at the next frame. Two Memory Thermal episodes had not recovered by the end of the data.
- Episodes are unevenly spread over nodes: node 4 has 348 (1,320.75 h), node 19 has 4 (9 h).
- Only 79 of the 1,530 episodes (5 %) overlap any CRITICAL frame.

### Onset order and co-occurrence

Episodes of one node whose onsets are linked by gaps of at most 24 h form one node-event. There are **227 node-events**; **125** involve two or more subsystems (45 with two, up to 3 with nine); the median event span is 9.5 h.

| subsystem | node-events it appears in | first in (share of 227) | median lag after first onset | share simultaneous with first |
|---|---|---|---|---|
| Memory Thermal | 80 | 61 (26.9 %) | 0 min | 0.86 |
| CPU Thermal | 86 | 41 (18.1 %) | 0 min | 0.73 |
| CPU Power | 61 | 39 (17.2 %) | 0 min | 0.92 |
| Cooling | 32 | 22 (9.7 %) | 0 min | 0.88 |
| Memory Power | 69 | 20 (8.8 %) | 0 min | 0.59 |
| PCIe Thermal | 94 | 15 (6.6 %) | 15 min | 0.64 |
| PSU | 58 | 14 (6.2 %) | 15 min | 0.62 |
| GPU Thermal | 44 | 8 (3.5 %) | 0 min | 0.73 |
| Node Power | 53 | 5 (2.2 %) | 15 min | 0.57 |
| Relational | 32 | 2 (0.9 %) | 22.5 min | 0.50 |

- Memory Thermal is first most often (26.9 %), then CPU Thermal (18.1 %) and CPU Power (17.2 %). Node Power (2.2 %) and the relational residual (0.9 %) are almost never first.
- Most onsets inside an event are simultaneous with the first one (50–92 % by subsystem). The relational residual is the latest: median lag 22.5 min, simultaneous share 0.50.
- "Simultaneous" is coded as a lag of at most 15 min, i.e. the same or the adjacent grid step. The table includes single-subsystem events, whose only member is trivially first and simultaneous; restricted to the 125 multi-subsystem events the simultaneous shares are 0.50–0.86.

**Temporal precedence here is not causation.** A 15-minute grid cannot resolve the order of onsets inside a window, the "first" subsystem depends on each subsystem's own threshold, and Memory Thermal is also simply the subsystem with the most episodes.

**Not produced:** the per-node individual-history subsystem GMMs that §11 lists as a comparison were fitted only for node 7's cooling subsystem (§12), not for every node and subsystem.

## 12. Case studies

All exploratory and descriptive. Sources: `node7_cooling_case.csv`, `node7_reference_sensitivity.csv`, `operational_label_disagreement.csv`, `rack_wide_events.csv`, `logs/cases.log`; `fig12_node7_cooling.png`, `fig13_label_vs_physical.png`. The likelihood columns in this section use the in-sample floor **T0**, not T1.

### Node 7 — cooling

A window is "low" for a fan when that fan's window minimum is below 100 RPM and the row is not an all-fan power-off (§5.2), so single-fan lows are separated from power-off.

| fan (node 7) | low windows | separate runs | first low | longest run | median RPM, all | median RPM while low | Δ CPU0 core temp in longest run |
|---|---|---|---|---|---|---|---|
| fan0_0 | 0 | 0 | – | – | 4,311 | – | – |
| fan0_1 | 2,407 | 1,429 | 2020-03-09 14:00 | 14.00 h | 4,693 | 4,667 | +0.26 °C |
| fan1_0 | 2 | 2 | 2021-05-14 23:30 | 0.25 h | 4,411 | 4,313 | −0.43 °C |
| **fan1_1** | **9,219** | 1,434 | 2020-03-09 14:00 | **825.25 h** | 4,700 | **0** | **+0.68 °C** |
| fan2_0 | 0 | 0 | – | – | 4,300 | – | – |
| fan2_1 | 2,404 | 1,426 | 2020-03-09 14:00 | 13.25 h | 4,700 | 4,660 | +0.26 °C |
| fan3_0 | 0 | 0 | – | – | 4,307 | – | – |
| fan3_1 | 2,400 | 1,429 | 2020-03-09 14:00 | 13.25 h | 4,700 | 4,643 | +0.26 °C |

- **The channel is `fan1_1`.** It has 9,219 windows with a window minimum below 100 RPM, in 1,434 separate runs, the longest lasting 825.25 h (3,301 frames). The first occurrence is 2020-03-09 14:00, the first afternoon of the record. Its median window-mean RPM while low is 0.
- `fan0_1`, `fan2_1` and `fan3_1` each show about 2,400 such windows, but with a median of 4,643–4,667 RPM while low: a dip inside the window, not a stop. `fan0_0`, `fan2_0` and `fan3_0` never dip; `fan1_0` does twice.
- Within-window dips on the `_1` fans are not specific to node 7: other nodes show up to 1,283 such windows per fan (node 13), with the same first date. What is specific to node 7 is the count and the zero median on `fan1_1`. No fan on another node has a low run longer than 5.75 h or a median below 4,211 RPM while low.
- Node 7's total is 16,432 low-RPM fan-windows, against 1,262–5,119 for the other 15 nodes.
- **Thermal response.** During the longest `fan1_1` run, the median CPU0 core temperature is +0.68 °C against the preceding 7 days (CPU1 −0.09 °C, GPU core +0.57 °C, DIMM +0.60 °C, `p0_vdd_temp` +1.29 °C). The rack is idle, so one fan reading zero has almost no thermal consequence here.

**Reference sensitivity** (cooling subsystem of node 7, normal candidates, threshold T0):

| reference | nodes | K | unknown rate, cal (11,087 frames) | unknown rate, eval (11,911 frames) |
|---|---|---|---|---|
| group, all 16 nodes (compact) | 16 | 5 | 1.22 % | 1.19 % |
| group, node 7 excluded (compact) | 15 | 3 | 1.21 % | 1.18 % |
| node 7's own history (40,200 frames) | 1 | 5 | 0.60 % | 0.52 % |

- Removing node 7 from the group reference barely moves node 7's rate (1.19 % → 1.18 %), although the group model changes from K=5 to K=3.
- Under its own history the rate halves (0.52 %): the node's own reference absorbs its persistent state.
- Note that the cooling inputs here are the 8-fan mean `fan_rpm_mean` and `fan_disk_power`, calibrated per node. A single fan at zero is largely averaged away and then centred out, which is why §11.1 retains the individual fans.

M3 independently flags node 7 in the Cooling subsystem: 22 episodes over 33 h in the evaluation period. It does not single node 7 out: node 9 has 30 episodes (31 h), node 18 has 23 (47 h) and node 10 one long episode (99.75 h).

**No diagnosis is made.** A fan fault, a sensor or reporting fault, and normal control cannot be distinguished from these data.

### Node 18 and node 2 — Nagios state against physical deviation

Shared = M1-B compact; individual = that node's own full reference; scorable evaluation frames; unknown = log-likelihood below the model's T0.

| node | state | frames | shared unknown rate | individual unknown rate | shared median log-likelihood |
|---|---|---|---|---|---|
| 2 | OK | 5,830 | 3.4 % | 6.7 % | 5.17 |
| 2 | CRITICAL | 6,583 | 0.03 % | 0.14 % | 6.77 |
| 18 | OK | 12,381 | 8.2 % | 31.9 % | 3.92 |
| 18 | CRITICAL | 32 | 9.4 % | 71.9 % | −0.25 |

- **Node 2** has 6,583 CRITICAL evaluation frames with a shared unknown rate of 0.0 % (2 frames). Their median log-likelihood (6.77) is *higher* than that of the node's own OK frames (5.17). The long Nagios CRITICAL state is not accompanied by a physical departure. Node 3 shows the same pattern (6,581 CRITICAL frames, 0.18 %), as does node 19 (10,762 frames, 0.04 %).
- **Node 18** has only 32 CRITICAL evaluation frames, at 9.4 %, close to its OK rate (8.2 %). The long CRITICAL stretch of node 18 described in Phase 0 does not fall in the evaluation period.
- **Across nodes** there is almost no separation. The median over nodes of the shared unknown rate is 3.4 % on OK frames and 4.7 % on CRITICAL frames. Frame-pooled it is 7.4 % on OK (173,592 frames, 15 nodes) and 2.3 % on CRITICAL (25,153 frames, 16 nodes); the pooled CRITICAL figure is dominated by nodes 2, 3 and 19. Node 10 is the exception: 62.4 % of its 805 CRITICAL frames are unknown, against 3.5 % of its OK frames.
- **The individual-reference column is high on most nodes**, for the T0 reason of §8: median 31.9 % on OK frames (this is a **T0** rate over **all OK-labelled** frames, not the primary normal-candidate T1 rate of §14.1 — see §14.0) (range 0.9–98.3 %; above 30 % on 8 of 15 nodes, above 75 % on nodes 3, 4 and 5) and 57.8 % on CRITICAL frames. It is low on nodes 17 (0.9 %), 8 (1.4 %), 7 (2.4 %) and 2 (6.7 %). For node 7 this is consistent with its own history containing its departure.
- These shared rates use T0 and all scorable frames, so they are higher than the T1 normal-candidate rates of §14.1 (node 4: 44.8 % of OK frames).

**Not produced:** the event-level timeline for node 2 that §12 describes (power, cooling, thermal and missingness through the power-down, and structural recovery against Nagios recovery). Only the state contingency above exists.

### Power-off

Power-off is the one state where physics and the method agree completely. All **43** scorable power-off-like evaluation frames (2–5 per node, all 16 nodes) are unknown under both the shared and the individual reference. The per-node median shared log-likelihood of these frames is between −155 (node 4) and −20,727 (node 8). Most power-off-like rows have incomplete features and are not scorable; they are counted as an observation state, never as a negative.

### Rack-wide events

An episode is a run of frames in which at least 8 of the 16 nodes are simultaneously CRITICAL, power-off-like, or without complete features (`rack_wide_events.csv`).

| period | ≥ 8 nodes CRITICAL | ≥ 8 nodes missing | ≥ 8 nodes power-off-like |
|---|---|---|---|
| ref | 112 episodes, 508 frames | 202 episodes, 12,304 frames (longest 2,727) | 12 episodes, 28 frames |
| cal | 8 episodes, 143 frames | 1 episode, 2 frames | – |
| eval | **3 episodes, 82 frames** | **7 episodes, 423 frames** | **1 episode, 53 frames** |

- In the evaluation period the single power-off episode involves all 16 nodes (2022-07-04 17:45 to 2022-07-05 06:45, 53 frames). It coincides with a 51-frame missingness episode and overlaps the 80-frame CRITICAL episode (2022-07-04 18:15 to 2022-07-05 14:00) on all 16 nodes.
- Rack-wide simultaneity is the norm, not the exception. These are common events and are not per-node deviations.

## 13. Full NSAD validation — IN PROGRESS at the time of writing

The six-scorer validation (frozen configuration, chunked kernel, block-aware calibration, no scorer removed, no threshold optimised) on M1-I and on M1-A / M1-B / M1-C1 / M1-C2 (compact) was launched after the GMM diagnostics, as §17 orders.

State at the time of writing (2026-12-05 13:34 UTC, `logs/nsad_M1-B.log`):

- **M1-B compact:** shared fit completed in **298 s**, K=5. Inference was still running; nodes 2–6 were done (41–47 s per node, 12,430–12,691 evaluation frames each).
- A timing-only probe (`logs/nsad_timing.log`) logged a 4 s M1-B fit; its arguments are not recorded in the log, so it is not comparable with the 298 s fit.
- No log or output existed yet for M1-I, M1-A, M1-C1 or M1-C2.

This section will be completed, or marked as not run with the reason, when the runs end.

### 13.1 NSAD results — PLACEHOLDER (no numbers yet)

> **To be filled in.** State occupancy, transient vs persistent behaviour, depth, recovery, and individual vs group differences per condition; fit and inference time, peak RSS (`nsad_summary_<condition>.json`, `nsad_profile_<condition>.csv`).
> No NSAD number is reported in this document at present. Every result above is from the GMM likelihood channel only.

## 14.3 Shared vs individual cost

**Not produced yet.** `computational_profile.csv` does not exist, so `fig14_computational_cost.png` was not drawn; it depends on the §13 runs. What the logs show for the GMM-only stage: all 9 GMM diagnostic runs took 340 s in total; the 16-fold LONO took 171 s; the 10 subsystem models took 37 s.

## 15. Integrity tests

`tests/m100/phase1/test_m100_phase1.py` holds 8 tests, reported as all passing (the test run was not repeated for this report). They are skipped when the gitignored feature cache is absent.

| test | what it asserts | plan item (§15) |
|---|---|---|
| `test_periods_are_a_partition_with_guards` | every row is ref / guard / cal / eval; all rows within 7 days of either boundary are `guard`; the guard is at least the maximum scorer lookback (626 frames) | 3 |
| `test_observation_state_is_mutually_exclusive_and_total` | `obs_state` gives exactly one of the seven states per row (nodes 2, 7, 18, 19); a missing row is always `physical_data_unavailable`, never a Nagios state | 7, 8 |
| `test_normal_candidates_are_ok_labelled_and_complete` | every normal candidate is labelled OK, present and finite in all 20 features | 7 |
| `test_reference_blocks_never_cross_a_gap_or_period_boundary` | each block has 96–384 frames, lies wholly in the reference period, consists of normal candidates and is contiguous on the 15-min grid | 2 |
| `test_compact_budget_is_seeded_and_uses_no_evaluation_frame` | the compact sample is reproducible and every sampled block is in the reference period | 1 |
| `test_calibration_scale_never_amplifies_subresolution_change` | scale ≥ resolution and scale ≥ IQR for every node and feature | 6 |
| `test_adapters_are_estimated_on_reference_normal_data_only` | the relational fit uses reference-period normal data only (same relations on half the data); applying a frozen calibration to evaluation frames leaves its parameters unchanged | 1, 4 |
| `test_condition_matrices_have_the_declared_columns` | each of the five conditions yields a finite matrix with the declared number of columns | – |

Plan items without a dedicated test: 5 (LONO folds contain no target-node data beyond the declared budget; this holds by construction in `lono.py` but is not asserted), 9 (single-block block-fitting equals the plain frozen fit) and 10 (the existing SMD and NSAD tests still pass). The existing SMD and Phase 0 tests were not modified.

## 16. Deliverables status

| deliverable | status |
|---|---|
| Result files named in §16 | present, except `computational_profile.csv` and `run_manifest.json` |
| Additional files | `gmm_diagnostics_summary.csv`, `gmm_diagnostics_node.csv`, `node_metrics_labels.csv`, `non_inferiority.json`, `lono_vs_insample.json`, `subsystem_models.csv`, `subsystem_cooccurrence.csv`, `node7_reference_sensitivity.csv`, `rack_wide_events.csv`, `relational_model_fit.json`, `logs/` |
| Figures | 13 of 14 present (fig1–fig13); `fig14_computational_cost.png` pending §13 |

## 18. Deviations from the plan

Recorded here for transfer to the plan's append-only §18.

1. **§10, offset-only variant.** A secondary few-shot variant (offset from the window, scale from the training population) was added after the first LONO run had been seen. It is post hoc and does not change the H4 verdict.
2. **§14.4, bootstrap.** The plan specifies a block bootstrap over reference/evaluation blocks. `evaluate.paired_bootstrap` resamples the 15 node-level differences only (seed 20261206, 2,000 resamples); time blocks are not resampled. The intervals therefore reflect between-node variation only.
3. **§14.2, stratification.** The label metrics were not stratified (isolated / rack-wide / power-off-associated / missingness-associated / long CRITICAL / other).
4. **§8, K_max.** The cap K=5 was hit in every shared condition but one; the optional K_max 10/20 secondary run was not carried out.
5. **§11, individual-history subsystem GMMs.** Fitted for node 7's cooling subsystem only.
6. **§12, node 2 timeline.** Not produced; contingency only.
7. **§14.3 / §16.** `computational_profile.csv`, `run_manifest.json` and fig14 are outstanding.
8. **§15.** 8 tests implemented against 10 listed items (see §15 above).
9. **Provenance of `lono_vs_insample.json`.** No script in `tests/m100/phase1/` writes this file; the comparison against in-sample M1-B should be added to the code so that it can be regenerated.
10. **Case-study thresholds.** `cases.py` uses T0 for both references; the plan does not fix the threshold for the case studies.
11. **Pre-freeze counts.** The plan's §0 quotes 6,581 CRITICAL evaluation frames for node 2 and 10,760 for node 19; the scorable-frame counts in `operational_label_disagreement.csv` are 6,583 (node 2; 6,581 is node 3's count) and 10,762 (node 19).

## Limitations

- **Idle-only normality.** Rack 0 is idle for about 95 % of normal-candidate time. Everything here concerns idle-state normality of 16 nodes and says nothing about normality under workload.
- **Normal candidates are not verified-healthy states.** They are operationally normal: Nagios OK with buffers and complete data.
- **Node 19 contributes no normal-candidate evaluation.** Every primary and paired figure is over 15 nodes.
- **Nodes 3–6 have a short reference** (7,022 frames, about 73 days). Their individual models are not comparable in quality with the others, and this is a large part of what M1-I's instability measures.
- **The shared result depends on T1.** Under the in-sample floor T0 the compact shared models flag 7–13 % of evaluation normal candidates on average (M1-C1: 1.5 %).
- **The Nagios label is an operational signal, not physical ground truth.** Agreement or disagreement with it is not an error of either side.
- **The relational intercept drifts across periods**, and R3 is weakly identifiable. The relations were fitted on idle data with narrow predictor ranges.
- **The 15-minute grid** limits onset ordering and recovery measurement; nothing inside a window is resolved.
- **Statistics.** One seed, one GMM initialisation per fit, 15 paired nodes, and a node-level rather than block-level bootstrap. Nodes of one rack share common events, so they are not independent.
- **GMM likelihood channel only** so far; the six NSAD scorers are pending (§13).
- **No causal or diagnostic claim.** In particular none about node 7's fan.
- **No production-readiness claim.** No production default was changed.
- **Out of scope for Phase 1:** Rack 30 and any workload-conditioned normality.

## What Phase 2 should test

Phase 1 shows that sharing works for *idle* normality and that transfer hinges on how the per-node scale is obtained; neither statement is known to hold under load. The natural next test is the same question on a loaded rack, with normality conditioned on operating state. That preparation exists in [`m100_phase2_rack30_preparation.md`](m100_phase2_rack30_preparation.md): Rack 30 was prepared independently of Phase 1 (commit `8eaea07`, before the Phase 1 freeze and before any Phase 1 fit), as data preparation and descriptive audit only. **Phase 1 results must not be used to re-select Rack 30 targets.** Candidate questions that follow from Phase 1 without touching that selection are whether a population scale with a per-node offset still transfers when the features actually move, and whether the relational slopes are better identified once the predictors span more than a few resolution steps.

## Files

- Code: `tests/m100/phase1/{data_p1,conditions,gmm_diag,lono,subsystems,order_p1,cases,evaluate,rel_metrics,plots_p1,nsad_full,test_m100_phase1}.py`
- Results: `results/m100_phase1/*.csv`, `*.json`, `logs/*.log`; the per-node feature cache and per-frame parquet files in `results/m100_phase1/cache/` are gitignored.
- Figures (`doc/figures/m100_phase1/`):

| figure | supports |
|---|---|
| `fig1_split_normal_candidates.png` | §5 split and normal-candidate counts |
| `fig2_calibration_parameters.png` | §5 / §6.3 per-node calibration parameters |
| `fig3_relational_slopes.png` | §6.4 shared and per-node slopes |
| `fig4_relational_residual_quality.png` | §6.4 residual quality and period drift |
| `fig5_gmm_diagnostics.png` | §8 summary |
| `fig6_regime_node_composition.png` | §8 regime × node composition, H3 |
| `fig7_node_unknown_rate.png` | §14.1 per-node unknown rate |
| `fig8_calibration_ladder.png` | §10 calibration ladder, H4 |
| `fig9_subsystem_episodes.png` | §11 episodes and depth |
| `fig10_onset_order.png` | §11 onset order |
| `fig11_structural_recovery.png` | §11 recovery |
| `fig12_node7_cooling.png` | §12 node 7 |
| `fig13_label_vs_physical.png` | §12 label vs physical deviation |
