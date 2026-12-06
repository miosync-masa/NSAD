# M100 ExaData Phase 1 — Shared relational normality on Rack 0: results

Status: **pre-registered study. GMM-level results complete; full NSAD validation (§13) complete for all five conditions.**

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

The study separates into three tiers: what the likelihood model alone is enough for, what the
scorer channel adds on top of it, and what neither answers. Keeping them apart is the point — the
GMM and the six scorers measure different mathematical objects, and the study was not designed to
make one beat the other.

### Tier 1 — what the GMM alone is enough for

Everything in §8–§12 and §14, and findings (a)–(c) below. On this rack a shared relational GMM
represents normality at least as well as a per-node one, its regimes are far less node-specific,
and the thing that breaks transfer to an unseen node is identifiable. For any use that needs a
yes/no "is this frame inside the learned normal region", **the GMM is sufficient and the five
windowed scorers add nothing**: §13.1 shows the NSAD unknown channel is the GMM T0 channel frame
for frame, Jaccard 1.0000 on all four shared conditions, by construction. A deployment whose
requirement stops at that question should not pay for full NSAD.

### Tier 2 — what the scorer channel adds

A region the likelihood channel cannot reach at any threshold, and a structure inside it.

* **Q01, the scorer-only quadrant**, is 2.36–3.82 % of scored frames and, under T1, 8.9–59× the
  size of the unknown-only quadrant (§13.2). These are frames the GMM places inside its learned
  normal region while a scorer is over its own calibrated threshold.
* **What lives there is time structure, not multivariate structure** (§13.3). The five windowed
  scorers carry 99.09–99.91 % of Q01; the one static, instantaneous scorer carries 0.09–0.97 % —
  while carrying 32.5–39.5 % of Q11. §13.6 restates this in the co-firing frame: `kernel` is present
  in 40–53 % of Q11 frames and 0.09–0.97 % of Q01 frames, in every input representation. The
  *input* axis does not separate the quadrants (42.3 % vs 57.7 % in Q01); time structure does.
* **The deviations have an alphabet and it is sparse** (§13.6). Exactly one scorer pair is
  strongly redundant (`recon~struct`, Jaccard 0.50–0.60); 95.85–96.36 % of frames fire nothing;
  only 28–40 % of firing frames have two or more scorers over threshold; 29–46 of 64 patterns are
  ever occupied; excursions from quiescence are short, almost always single-state, and always
  return. The sequence is directional above both surrogates (2.1–3.3× a time permutation,
  7.7–12× a per-scorer circular shift), with the same `none → recon+struct → struct → none`
  triangle in all four representations.
* **Normality acquisition and monitoring separate cleanly** (§13.5). One shared fit of 149–329 s
  serves all 16 nodes; adding a node costs an adapter, not a model. The relational condition is
  the cheapest in every column.

### Tier 3 — what neither answers

* **Whether any of this is a fault.** No physical fault diagnosis, no causality, no claim against
  the Nagios label, which Phase 0 established is a scheduler-client health signal (§14.2).
* **Whether the scorer channel predicts.** §13.4's matched, censored, control-paired lead analysis
  gives 1.09–1.42× at 24 h across the four conditions and both channels, concentrated at 1–6 h and
  gone at 48 h (0.93–1.02×). An earlier 3.1× figure of mine was
  wrong — it came from row-counted windows and an unmatched frame-level control — and is withdrawn,
  as is the "low-amplitude episodes lead further" claim. §13.6's directional flux is a property of
  the measurement sequence under frozen thresholds and is **not** evidence of physical causality or
  irreversibility.
* **What each scorer can and cannot measure.** Every scorer has a mathematical measurand by
  definition, and NSAD already calibrates each per-regime threshold against reference-normal data.
  What does not exist is the second calibration stage: measured sensitivity, detection limit,
  selectivity, invariance, response and recovery time, and bounded blind spots under controlled
  mathematical transformations. Until it does, "the scorer channel measures a different object" is
  supported by the static/dynamic separation and by nothing else. The design is in
  [`nsad_scorer_response_matrix_proposal.md`](nsad_scorer_response_matrix_proposal.md); it needs no
  new data and is independent of Phase 2.
* **Whether any of it generalises off rack 0.** Rack 30 is an independent Phase 2 target and no
  Phase 1 result was used to select its targets.

### The three GMM-level findings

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

**K.** Every shared condition selected K=5, the cap, except M1-C1/matched (K=4). In M1-C1/compact the BIC is still decreasing at K=5. The individual models selected K=5 on ten nodes, K=4 on five (4, 5, 6, 14, 19) and K=2 on node 2. The cap was therefore hit.

*Stale-marker correction.* This sentence read "the secondary K_max 10/20 experiment that §8 allows
in that case was **not run** in Phase 1" until this revision. It **was** run — `kmax_secondary.py`,
D5 of the plan, `kmax_secondary.csv`, the four shared conditions at K_max ∈ {5, 10, 20}:

| condition | K at 5 | K at 10 | K at 20 | NMI(regime, node) 5 → 10 → 20 |
|---|---|---|---|---|
| M1-A | 5 ⌐ | 10 ⌐ | 20 ⌐ | 0.53 → 0.70 → 0.80 |
| M1-B | 5 ⌐ | 10 ⌐ | **11** | 0.20 → 0.33 → 0.40 |
| M1-C1 | 5 ⌐ | **9** | 20 ⌐ | 0.11 → 0.15 → 0.25 |
| M1-C2 | 5 ⌐ | 10 ⌐ | **11** | 0.25 → 0.41 → 0.47 |

(⌐ = the cap was hit, so BIC was still improving at it.) Two conditions settle below 20 at K = 11;
M1-C1 settles at 9 under a cap of 10 but then runs to the cap again at 20, which is BIC on a flat
surface rather than a stable selection. The conclusion §8 cares about does not move: **the unknown
rate is insensitive to K** — mean 0.0038–0.0058 and worst-node 0.013–0.029 across all twelve runs,
against 0.0045–0.0056 at the published K_max = 5. What does move monotonically is the mutual
information between the regime label and node identity (0.11–0.53 at K = 5 up to 0.25–0.80 at
K = 20): more regimes buy a partition that increasingly just names the node. That is a reason to
keep the cap low, and it is not a result about any H1–H6 hypothesis. The published §8/§9 figures
stand at K_max = 5.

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

*Stale-marker correction.* This read "**Not produced:** the per-node individual-history subsystem
GMMs that §11 lists as a comparison were fitted only for node 7's cooling subsystem (§12), not for
every node and subsystem" until this revision. They **were** fitted for every node and every
subsystem: `subsys_individual.py` writes `subsystem_individual_vs_shared.csv`, **160 rows = 16 nodes
× 10 subsystems**, each node's reference being its own full reference blocks instead of the shared
compact budget, with the same subsystems, threshold percentile and persistence rule as
`subsystems.py`. The shared-reference comparison columns are populated on 132 of the 160 rows; the
remaining 28 are node × subsystem pairs with no shared-reference episode to compare against. The
file is published as it stands and **is not interpreted here**: this section's conclusions were
written on the shared-reference analysis and are left exactly as they are, and reading the
individual-against-shared contrast is work that has not been done.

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

**Partly produced; the marker was too strong.** This read "**Not produced:** the event-level
timeline for node 2 ... Only the state contingency above exists." What exists is
`power_off_recovery.csv`: **275 power-off episodes over all 16 nodes, 20 of them node 2's**, each
row carrying exactly the quantities §12 names — total and PSU input power, fan RPM and fan/disk
power, ambient, CPU, GPU and DIMM temperatures, each as pre / during / post, plus
`missing_frac_during`, `missing_frac_post12h`, the Nagios label before and during, `label_ok_after_h`
and `structural_recovery_h`. So the comparison of structural recovery against Nagios recovery is
available per episode for node 2. What is still **not** produced is the thing §12 asked for in that
form: a single plotted event timeline for one node 2 power-down. The episode table is not read in
this section and nothing here is concluded from it.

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

## 13. Full NSAD validation

The frozen six-scorer NSAD, unchanged (`tests/smd/nsad_wrapper.FROZEN_CONFIG`, the chunked kernel,
block-aware calibration from `BlockNSAD`), on the fixed M1 conditions. No scorer removed, no
threshold optimised. Inference is causal and never crosses a gap or a period boundary: each maximal
run of contiguous scorable evaluation frames is scored as its own series from a cold start.

**State of the runs.** All five conditions completed, 199,043 frames each: M1-A, M1-B, M1-C1 and
M1-C2 with one shared model and K = 5, M1-I with 16 per-node models and K ∈ {2, 4, 5}. The second
pass with `--scorers` (§13.3) completed for all five and reproduced the first pass exactly in every
case — 199,043 frames, zero mismatches on binary, unknown, state, regime, score, log-likelihood and
severity margin (`nsad_pass2_identity_check.csv`) — so §13.3, §13.6 and §13.7 describe the same
models as §13.1 and §13.2.

Sources: `nsad_summary_<cond>.json`, `nsad_profile_<cond>.csv`, `nsad_state_summary.csv`,
`nsad_episodes.csv`, `nsad_vs_gmm.csv`, `nsad_cost.csv`, `nsad_quadrant_counts.csv`,
`nsad_q01_episodes.csv`, `nsad_attribution_rules.csv`, `nsad_scorer_frames.csv`,
`nsad_scorer_episodes.csv`, `nsad_lead_matched_summary.csv`,
`nsad_lead_matched_amplitude_split.csv`, `nsad_lead_matched_scorer_split.csv`.

§13.2 onwards is **post-freeze and exploratory** (deviation D8). It answers no pre-registered
hypothesis; H1–H6 are decided in §14 and are untouched by it.

### 13.1 What full NSAD does not add: the unknown channel is the GMM T0 channel

On evaluation-period normal candidates, the NSAD unknown mask and the GMM T0 unknown flag agree on
every single frame, under every condition, the individual control included:

| condition | NSAD unknown rate | GMM rate @T0 | NSAD only | GMM only | Jaccard |
|---|---|---|---|---|---|
| M1-A | 1.84 % | 1.84 % | 0 | 0 | **1.0000** |
| M1-B | 3.00 % | 3.00 % | 0 | 0 | **1.0000** |
| M1-C1 | 1.08 % | 1.08 % | 0 | 0 | **1.0000** |
| M1-C2 | 2.51 % | 2.51 % | 0 | 0 | **1.0000** |
| M1-I | 31.31 % | 31.31 % | 0 | 0 | **1.0000** |

This is expected by construction, not a finding about the data: the same calibration blocks, the
same 0.5 in-sample percentile of the reference log-likelihood, the same seed. It is reported because
it settles two things.

1. The light GMM diagnostic of §8–§9, on which H1–H3 are decided, is a **faithful proxy** for the
   NSAD unknown channel, not an approximation of it. The plan's §17 order — GMM first, full NSAD
   afterwards on fixed conditions — is validated rather than assumed.
2. Whatever full NSAD contributes over the GMM likelihood, it is **not** in the unknown channel.
   Against T1, the primary threshold of §14, the two channels do diverge (Jaccard 0.024–0.308), but
   only because T1 is a different threshold on the same quantity (0.024–0.308 shared, 0.099 for
   M1-I); the NSAD unknown mask is a T0 object.

So the question "does NSAD detect better than the GMM?" has no content for this channel, and the
rest of §13 does not ask it.

### 13.2 What full NSAD does add: the scorer-only quadrant

The scorer channel is read from the **native** binary, the value before
`state = where(unknown, 2, binary)` overwrites it. Cross-tabulated against the unknown channel, in
% of scored evaluation frames:

| condition | channel | Q00 known-normal | **Q01 scorer only** | Q10 unknown only | Q11 both |
|---|---|---|---|---|---|
| M1-A | native T0 | 88.40 | **2.86** | 7.82 | 0.92 |
| M1-B | native T0 | 90.31 | **2.96** | 6.06 | 0.67 |
| M1-C1 | native T0 | 94.60 | **3.66** | 1.27 | 0.48 |
| M1-C2 | native T0 | 85.07 | **2.36** | 10.78 | 1.79 |
| M1-A | T1 | 96.00 | **3.23** | 0.22 | 0.55 |
| M1-B | T1 | 96.14 | **3.20** | 0.23 | 0.43 |
| M1-C1 | T1 | 95.43 | **3.82** | 0.43 | 0.31 |
| M1-C2 | T1 | 95.79 | **3.57** | 0.06 | 0.58 |
| M1-I | native T0 | 63.10 | **2.60** | 29.54 | 4.76 |
| M1-I | T1 | 82.38 | **6.59** | 10.26 | 0.77 |

Q01 is the only quadrant the likelihood channel cannot reach at any threshold: by definition the
frame is inside the known normal region. Across the four shared conditions its size is 2.36–3.82 %
of scored frames, per-node median 2.24–2.75 % with a worst node of 5.04–13.01 %. Under T1 it is
**8.9 to 58.6 times** the size of the unknown-only quadrant, i.e. in the threshold regime §14
actually decides on, almost everything the instrument says that the likelihood channel does not say
lives here.

**M1-I is the exception, and for a reason §8 already identified.** Its Q01 is a comparable 2.60 %
(per-node median 2.40 %), but its Q10 is 29.54 % at T0 and 10.26 % at T1, so the T1 ratio is
**0.6×** rather than 8.9–58.6×. That is not the scorer channel behaving differently under an
individual reference; it is the individual unknown floor being vacuous on four of 16 nodes
(node 4 at 98.3 % unknown, node 5 at 96.8 %). The quadrant comparison is informative only where
the likelihood channel is itself calibrated, which under M1-I it is not.

Episodes (maximal runs of Q01 frames, native channel, 16 nodes): 785–972 per shared condition, of
which 230–323 persist beyond 1 h, median 0.25–0.50 h, longest 15.75–25.50 h; M1-I gives 1,247
episodes, 292 beyond 1 h, median 0.50 h, longest 14.50 h.

**Depth is not severity margin.** `severity_margin` is a distance from the GMM likelihood floor, so
across Q01 it is negative by construction (largest value −0.001) and carries no information about
how far the scorer deviation went. Scorer-side depth is the ratio to each scorer's own per-regime
threshold (§13.3); the mean number of scorers at or over that threshold in a Q01 frame is
1.35–1.57 across the four shared conditions.

### 13.3 What kind of information: time structure, not multivariate structure

From the `--scorers` pass, which scorer carried the combined score, as a share of each quadrant:

| scorer | reads | M1-B Q01 | M1-B Q11 | M1-C1 Q01 | M1-C1 Q11 |
|---|---|---|---|---|---|
| `StreamingStructuralScorer` | delay window 20, multivariate | 50.5 % | 6.9 % | 35.4 % | 15.8 % |
| `StreamingGradualScorer` | causal Gaussian windows 50/200/500, scalar mean | 31.4 % | 16.1 % | 44.8 % | 25.2 % |
| `StreamingJumpScorer` | windows 5/20/50/200, scalar mean | 6.9 % | 15.0 % | 4.9 % | 16.9 % |
| `StreamingReconstructionScorer` | delay window 20, top-5 SVD subspace, multivariate | 6.7 % | 5.5 % | 10.2 % | 9.0 % |
| `StreamingStructuralDriftScorer` | local window 200, scalar mean | 4.0 % | 19.7 % | 3.7 % | 0.6 % |
| **`StreamingKernelScorer`** | **current frame alone** | **0.51 %** | **36.9 %** | **0.91 %** | **32.5 %** |

Grouped by whether the scorer holds a time window at all, now for all four shared conditions:

| | M1-A | M1-B | M1-C1 | M1-C2 | M1-I |
|---|---|---|---|---|---|
| dynamic, **Q01** | **99.91 %** | **99.49 %** | **99.09 %** | **99.34 %** | **99.28 %** |
| static, **Q01** | **0.09 %** | **0.51 %** | **0.91 %** | **0.66 %** | **0.72 %** |
| dynamic, Q11 | 64.42 % | 63.13 % | 67.51 % | 60.46 % | 87.16 % |
| static, Q11 | 35.58 % | 36.87 % | 32.49 % | 39.54 % | 12.84 % |

The Q01 row is the stable one: 0.09–0.91 % static across the four shared conditions and 0.72 % for
the individual control, which reproduces the separation on a model family fitted per node. The Q11
row is **not** comparable for M1-I: its Q11 is inflated by the vacuous unknown floors of §13.2, so
the quadrant holds frames the likelihood channel mislabels rather than frames both channels agree
on, and the static share falls to 12.84 % because the denominator is different in kind.

§13.6 reaches the same separation by a different route, without attribution: counting the frames in
which `kernel` is over its own threshold at all, rather than which scorer carried the score, it is
present in 40.2–53.1 % of Q11 frames and 0.09–0.97 % of Q01 frames in the shared conditions
(16.3 % against 0.74 % for M1-I, under the same caveat).

The one scorer that reads `X[t]` alone lives almost entirely where the likelihood channel also
fires, and is practically absent from the quadrant where the likelihood channel is silent. That is
what one would expect of two instruments with the same argument: the GMM log-likelihood is also a
function of the current frame alone. The scorer-only quadrant is dynamic-scorer territory.

The split is robust to how attribution is defined (`nsad_attribution_rules.csv`). Under the
argmax-ratio rule, under counting every scorer at or over its own regime threshold once each, and
under the share of frames with at least one such scorer, the static share of Q01 is 0.33–0.97 %.
The three rules differ only in Q11, where both classes often fire together.

The **input axis does not separate**: splitting the same frames by whether the carrying scorer reads
the scalar feature mean or the full feature buffer gives 42.3 % against 57.7 % in Q01 and 50.7 %
against 49.3 % in Q11 for M1-B — no contrast. What distinguishes Q01 is time structure
specifically, not multivariate-ness.

Which dynamic scorer dominates does move with the input representation: from M1-B to M1-C1, gradual
rises from 31 % to 45 % of Q01 while structural falls from 50 % to 35 %. The static/dynamic ratio
does not move. Changing the input adapter changes which axis responds, which is what the relational
adapter is for; it does not change that the responding axes are the time-structured ones.

### 13.4 Temporal precedence: weak, and not a validity test

Whether a Q01 episode is followed by an unknown state was measured with a matched, censored design
(§13.4 of the plan's D8 entry). Every Q01 onset is paired with a Q00 anchor on the same node, in the
same GMM regime, with the same normal-candidate status, within ±7 days, quiescent for the hour
before it, and at least 48 h away so the two follow-up windows cannot overlap. Windows are taken in
wall-clock time on the 15-min grid; an anchor whose window runs past the node's record or has under
50 % scorable coverage is censored. Matching succeeds for 660–1,007 of 785–1,112 anchors; censoring
removes 1–19 on the case side and 3–4 on the control side.

Enrichment, case rate over matched-control rate:

| channel | condition | 1 h | 3 h | 6 h | 12 h | 24 h | 48 h |
|---|---|---|---|---|---|---|---|
| native T0 | M1-A | 1.49 | 1.61 | 1.45 | 1.38 | 1.20 | 0.98 |
| native T0 | M1-B | 1.65 | 1.69 | 1.44 | 1.34 | 1.17 | 1.01 |
| native T0 | M1-C1 | 2.33 | 2.33 | 1.91 | 1.77 | 1.25 | 0.98 |
| native T0 | M1-C2 | 2.29 | 2.10 | 1.90 | 1.74 | 1.36 | 1.02 |
| T1 | M1-A | 2.43 | 2.37 | 1.40 | 1.34 | 1.09 | 0.93 |
| T1 | M1-B | 10.53 | 3.85 | 2.10 | 1.90 | 1.42 | 0.99 |
| T1 | M1-C1 | 2.61 | 2.30 | 1.95 | 1.76 | 1.18 | 1.01 |
| T1 | M1-C2 | 6.77 | 4.42 | 2.20 | 1.65 | 1.29 | 1.02 |

The effect is real but small and concentrated at 1–6 h; it decays monotonically and is gone at 48 h.
The McNemar discordant ratios track it (1.98, 2.23, 1.85, 1.66, 1.46, 0.92 for M1-B native).

Three things must be said against it. **It is design-dependent**: the over-matched variant, which
takes the nearest eligible control and so lets the two windows overlap, gives enrichment below 1 at
every horizon — the sign reverses. **Volume and precedence come from different scorers**: under T1,
`StreamingStructuralScorer` produces 389 of 1,103 Q01 episodes with no precedence at all (1.00 at
6 h, 0.94 at 24 h), while gradual, reconstruction and drift produce 25–186 each with 4–12×.
**The amplitude split gives no consistent answer**: splitting by whether any §11 subsystem exceeded
3σ, the relational conditions put nearly all the enrichment in the above-3σ episodes (M1-C1 T1:
2.95× with, 0.72× without, at 1 h) while M1-A and M1-B at 1–3 h show it in both. An earlier reading
of this report — that low-amplitude episodes lead by about 9 h — came from row-counted windows that
do not measure wall-clock time across a gap, and is **withdrawn** (D8).

Two earlier figures in this document's history are also withdrawn: an enrichment of 3.1× at 24 h,
which compared an episode-level rate against a frame-level base rate, and a 1-day bootstrap block
length (D3).

**And the framing was wrong.** Asking whether the scorer channel anticipates the likelihood channel
is asking one instrument to predict another. A scorer that responds to a structural change which
never becomes a low-likelihood state has not failed; it has measured something the likelihood
channel does not represent. §13.4 is therefore reported as one descriptive property of Q01 — it has
weak short-horizon temporal structure relative to matched quiescent anchors — and **not** as the
justification for the scorer channel. The justification would be a specification, which §13.5 says
does not yet exist.

### 13.5 Cost, and what is missing

| condition | models | fit s | inference s | ms/frame | peak RSS MB | K |
|---|---|---|---|---|---|---|
| M1-A | 1 shared | 328.6 | 667.1 | 3.35 | 2,131.9 | 5 |
| M1-B | 1 shared | 298.3 | 683.9 | 3.44 | 2,129.6 | 5 |
| M1-C1 | 1 shared | **148.8** | **441.6** | **2.22** | **1,568.2** | 5 |
| M1-C2 | 1 shared | 303.8 | 726.6 | 3.65 | 2,295.6 | 5 |
| M1-I | 16 per node | 3,379.0 | 518.3 | 2.60 | 2,226.7 | 2, 4, 5 |

M1-C1 is the cheapest shared condition in every column — fit, inference, memory — because the
relational condition feeds the model 4 residual columns instead of 20 calibrated features.
Normality acquisition and monitoring are separable here: one shared fit of 149–329 s serves all 16
nodes, and adding a node costs an adapter, not a model. The individual control costs **3,379 s of
fitting, 10.3–22.7× the shared conditions**, for 16 models that between them select K ∈ {2, 4, 5}
rather than the shared K = 5 — and two of those models produce the vacuous floors that make M1-I
fail the §14 ceiling. Its inference is the fastest per frame (2.60 ms) only because several of its
models are smaller.

Deployment reading, stated plainly because it is the one engineering claim §13.5 supports: the
cost of acquiring normality scales with the number of **references**, not the number of nodes, and
the shared relational reference is the cheapest of the five to acquire and the only one of the two
reference strategies that stays calibrated on every node.

What §13 does **not** establish is what each scorer can and cannot observe. Every scorer has a
mathematical measurand by definition, and NSAD already calibrates each scorer's per-regime threshold
statistically against reference-normal data. What is missing is the second calibration stage: the
response of each scorer to controlled mathematical transformations of the input, and hence its
sensitivity, detection limit, selectivity, invariance, response and recovery time, bounded blind
spots and redundancy. Until that exists, "the scorer channel measures a different object" is an
assertion supported by §13.3's static/dynamic separation and by nothing else, and §13.4's weak
precedence is what a stage-1-only instrument looks like. A design for that stage is recorded in
`doc/explorations/nsad_scorer_response_matrix_proposal.md`; it needs no new data and is independent
of Phase 2.

### 13.6 Co-firing and transition structure

Exploratory, post-freeze, recorded as deviation **D10**, and used in no H1–H6 decision. It reads
only the pass 2 `--scorers` caches, which §13.3 verified are bit-identical to pass 1 on all seven
channels for all four shared conditions; the frozen NSAD core, the fitted models and every
threshold are untouched. The question is not whether the scorers predict faults. It is what the
six mathematical deviations NSAD observes overlap in, what they compose into, and how those
compositions move in time — a specification of the instrument's output alphabet.

A frame's **state** is the 6-bit word of which scorers are at or above their own per-regime
threshold, in the frozen canonical order `jump, gradual, drift, recon, kernel, struct` (bits 0–5);
an auxiliary 128-state view adds unknown as bit 6. Three rules hold throughout.

* **Real time, never row order.** Each node is put back on its own 15-min grid. A lag-*L*
  transition is counted only where both ends are present and exactly *L* grid steps apart, so no
  transition is manufactured across a missing frame, a period boundary or a node boundary. This is
  the rule §13.4's withdrawn row-counted lead windows broke.
* **Denominators travel with every number.** Every row of every matrix carries the counts behind
  it; a conditional probability out of a never-observed state is `NaN` and is not imputed.
* **Q01 and Q11 are selected on firing.** Their denominators are kept separate and never pooled,
  and a lift computed inside them is not a statement about independence over all frames. It cannot
  be: conditioning on "at least one scorer fired" makes the scorers *competitors*, which is why the
  Q01 off-diagonal lifts below are mostly **below** 1 while the all-frames ones are 10–350.

#### Base rates (all frames, 199,043 scored frames per condition)

| scorer | M1-A | M1-B | M1-C1 | M1-C2 |
|---|---|---|---|---|
| jump | 0.36% | 0.31% | 0.28% | 0.31% |
| gradual | 1.47% | 1.28% | 1.99% | 1.45% |
| drift | 0.30% | 0.41% | 0.40% | 0.34% |
| recon | 1.03% | 1.35% | 1.48% | 1.32% |
| kernel | 0.49% | 0.28% | 0.23% | 0.80% |
| struct | 1.66% | 1.76% | 1.75% | 1.93% |

#### A. Co-firing: one redundant pair, and otherwise a sparse alphabet

Of the 15 scorer pairs, exactly one is strongly redundant, in every input representation:

| condition | n(recon) | n(struct) | n(both) | Jaccard | lift | P(struct\|recon) | P(recon\|struct) |
|---|---|---|---|---|---|---|---|
| M1-A | 2,054 | 3,302 | 1,901 | 0.550 | 56 | 0.926 | 0.576 |
| M1-B | 2,696 | 3,502 | 2,315 | 0.596 | 49 | 0.859 | 0.661 |
| M1-C1 | 2,936 | 3,484 | 2,294 | 0.556 | 45 | 0.781 | 0.658 |
| M1-C2 | 2,633 | 3,841 | 2,151 | 0.498 | 42 | 0.817 | 0.560 |
| M1-I | 3,106 | 3,441 | 2,365 | 0.566 | 44 | 0.761 | 0.687 |

`recon` fires almost never without `struct` (P = 0.78–0.93); the converse is much weaker
(P = 0.56–0.66), so `struct` is the broader of the two and `recon` is close to a subset of it. Both
read the full buffer through a delay embedding, so this is the expected direction: a reconstruction
residual in a top-5 SVD subspace and an embedded-trajectory structural change are not independent
measurands. **Per node this is the most reproducible number in §13.6** — median Jaccard 0.479–0.585
with an interquartile range of roughly 0.37–0.70 over 15–16 nodes. No other pair exceeds a median
Jaccard of 0.12 anywhere. No pair never co-fires in any condition, so the instrument has no pair of
mutually exclusive axes.

The next tier is `gradual~recon` and `gradual~struct` (Jaccard 0.076–0.115, lift 9.1–15.0) and
`drift~recon`/`drift~struct` (Jaccard 0.031–0.092). `jump~kernel` is the one pair that holds
together across all four representations outside the dynamic cluster — lift 9.5–16.5, Jaccard
0.015–0.029, on 15–63 co-firing frames — and it pairs the two scorers that are not in the windowed
cluster at all.

`jump` is otherwise close to independent of the four windowed scorers in M1-A, M1-B and M1-C2
(lift 0.37–2.78, i.e. at or below independence against gradual and struct), but **not** in M1-C1,
where it rises to 2.33–9.73 against gradual, recon, struct and drift. The relational
representation is the one where an abrupt change in a residual coincides with the windowed
scorers; the counts there are small (22–33 co-firing frames), so this is a difference worth noting
and not a measured property. One other pair swings by more than an order of magnitude with the
input representation: `drift~kernel` is Jaccard 0.260 / lift 111 in M1-A and Jaccard 0.001 / lift
0.4 in M1-B, with M1-C1 and M1-C2 between them. Which pairs associate is a property of the
representation, not of the scorers alone; `recon~struct` is the one association that is not.

Firing is sparse and mostly single-axis. 95.85–96.36% of frames fire nothing (92.64% for M1-I,
which fires more because its per-node thresholds are looser); of the frames that
do, only 28.0–40.3% have two or more scorers over threshold, and five or six simultaneously is
essentially never observed (≤ 0.01%). Across the 64 possible patterns, only 29–46 are ever occupied
and the top pattern holds 25.5–35.5% of all firing frames.

| condition | Q01 frames | Q01 with ≥2 | Q11 frames | Q11 with ≥2 | firing patterns seen |
|---|---|---|---|---|---|
| M1-A | 5,687 | 34.2% | 1,841 | 29.6% | 32 / 63 |
| M1-B | 5,899 | 40.3% | 1,337 | 28.0% | 29 / 63 |
| M1-C1 | 7,288 | 34.7% | 948 | 37.9% | 46 / 63 |
| M1-C2 | 4,706 | 39.1% | 3,553 | 37.2% | 35 / 63 |

**The sharpest result of §13.6 restates §13.3 in the co-firing frame.** The one static,
instantaneous scorer sorts itself almost completely into the quadrant where the likelihood channel
has already fired:

| kernel base rate | all frames | Q01 (scorer-only) | Q11 (both) |
|---|---|---|---|
| M1-A | 0.49% | **0.09%** | **53.12%** |
| M1-B | 0.28% | **0.51%** | **40.16%** |
| M1-C1 | 0.23% | **0.97%** | **41.14%** |
| M1-C2 | 0.80% | **0.66%** | **43.68%** |

In Q11, `kernel` is present in 40–53% of frames; in Q01 it is present in 0.09–0.97%. It is a
different instrument from the other five in exactly the way its definition says it should be: like
the GMM log-likelihood, it is a function of the current frame alone. Where Q01 exists — the region
the likelihood channel cannot reach at any threshold — it is almost entirely the five windowed
scorers that are speaking. This is a derivation-matching observation, not a measured invariance;
what would establish it as a specification is the response-matrix experiment, not this table.

#### B. Transitions: a short, repeating excursion from quiescence

| condition | excursions from `none` | median steps | median hours | p90 hours | single-state share |
|---|---|---|---|---|---|
| M1-A | 1,029 | 1 | 0.50 | 4.75 | 83.8% |
| M1-B | 1,152 | 1 | 0.25 | 4.75 | 84.4% |
| M1-C1 | 980 | 1 | 0.25 | 5.00 | 82.8% |
| M1-C2 | 1,050 | 1 | 0.50 | 5.00 | 81.9% |

97.8–98.6 % of excursions return to `none` and the remainder are censored by a gap or by the end
of the record (§13.7 corrects a first draft of this line, which counted only excursions that
returned and so reported 100 % by construction); 82–84 % pass through a single state and never
compose. The dominant 3-step path is `none > jump > none` (379–455 occurrences) followed by
`jump > none > jump` (181–276), which is the signature of a scorer that fires on a single frame and
clears. Dwell time separates the six axes cleanly and reproducibly:

| state | M1-A | M1-B | M1-C1 | M1-C2 |
|---|---|---|---|---|
| | *n* / median h / 24 h revisit | | | |
| `jump` | 519 / 0.25 / 0.29 | 478 / 0.25 / 0.28 | 457 / 0.25 / 0.29 | 452 / 0.25 / 0.29 |
| `struct` | 199 / 0.75 / 0.41 | 284 / 0.50 / 0.51 | 231 / 0.50 / 0.49 | 381 / 0.50 / 0.65 |
| `kernel` | 126 / 0.50 / 0.55 | 104 / 0.25 / 0.53 | 87 / 0.25 / 0.54 | 148 / 0.50 / 0.57 |
| `recon+struct` | 136 / 2.50 / 0.45 | 254 / 1.00 / 0.55 | 172 / 1.50 / 0.51 | 225 / 1.00 / 0.57 |
| `gradual` | 211 / 1.75 / 0.54 | 197 / 1.75 / 0.59 | 224 / 2.00 / 0.60 | 253 / 1.00 / 0.67 |
| `gradual+recon+struct` | 46 / 2.12 / 0.37 | 52 / 1.50 / 0.46 | 56 / 2.00 / 0.39 | 60 / 0.75 / 0.55 |

`jump` sits at the grid floor of 15 min in every condition; `gradual` and the composite states hold
for 1–2.5 h. These are *dwell* times under the frozen thresholds, not response or recovery times:
they say how long a crossing persists, not how quickly a scorer reacts to a given input change.
Only the response-matrix experiment can give the latter, and the two should be compared once it
exists.

**Unknown inflow and outflow** (128-state view, 15-min lag):

| condition | into unknown | out of unknown | entering with no scorer firing | entering from `recon+struct` | leaving into `recon+struct` |
|---|---|---|---|---|---|
| M1-A | 990 | 986 | 82.8% | 26 | 89 |
| M1-B | 2,483 | 2,477 | 90.8% | 56 | 134 |
| M1-C1 | 553 | 548 | 62.6% | 19 | 66 |
| M1-C2 | 3,066 | 3,065 | 88.6% | 58 | 110 |

The likelihood channel overwhelmingly enters unknown with **no scorer firing in the same frame**
(63–91%); where a scorer does accompany entry it is `jump` (4–24%). And `recon+struct` is 2.0–3.5×
more frequent on the way *out* of unknown than on the way *in*, in all four conditions. That is
consistent with §13.4's finding that precedence is weak: at 15-min resolution the scorer cluster
sits predominantly *after* the likelihood collapse, not before it.

#### C. Time directionality, against two surrogates

Net flux is J_ab = π_a T_ab − π_b T_ba with occupancy π, at the 15-min lag. Two surrogates, 20
draws each, seeded with `SEED_BLOCKS`:

| surrogate | preserves exactly | destroys |
|---|---|---|
| `time_permuted` — permute each node's state sequence in time | state occupancy (verified TV = 0.00000), every scorer base rate (verified max\|Δ\| = 0), and so the whole co-firing composition | all temporal order: dwell, transitions, flux |
| `scorer_shifted` — circularly shift each scorer's own series by its own offset within the node | each scorer's base rate (verified max\|Δ\| = 0) and its own autocorrelation, and so its dwell statistics | the alignment between scorers, and so every composite state (occupancy TV 0.025–0.030) |

| condition | observed Σ\|J\| | `time_permuted` null mean ± sd | ratio | `scorer_shifted` null mean ± sd | ratio |
|---|---|---|---|---|---|
| M1-A | 2.50e−03 | 7.69e−04 ± 9.5e−05 | 3.25× | 2.08e−04 ± 3.9e−05 | 12.0× |
| M1-B | 2.71e−03 | 9.31e−04 ± 1.3e−04 | 2.90× | 2.92e−04 ± 1.1e−04 | 9.3× |
| M1-C1 | 2.57e−03 | 1.25e−03 ± 1.1e−04 | 2.06× | 3.35e−04 ± 1.4e−04 | 7.7× |
| M1-C2 | 2.72e−03 | 1.21e−03 ± 1.3e−04 | 2.25× | 3.16e−04 ± 7.2e−05 | 8.6× |
| M1-I | 3.83e−03 | 2.03e−03 ± 1.1e−04 | 1.89× | 4.68e−04 ± 8.4e−05 | 8.2× |

No draw of either surrogate, in any condition, reached the observed total. With 20 draws the
smallest attainable one-sided empirical *p* is 1/21 = 0.048, so **0.048 here is the resolution
limit of the surrogate count, not an estimate**; what the numbers support is that the observed
asymmetry is 2.1–3.3× the time-permutation null and 7.7–12× the scorer-shift null, 11.7–18.2 null
standard deviations above the time-permutation mean and 15.9–58.1 above the scorer-shift mean. The gap between the two surrogates is itself informative: a
time-permuted record keeps far more residual flux than a scorer-shifted one, because preserving
occupancy alone already fixes much of the asymmetry that rare states impose.

The largest individual flux is the same triangle in every condition:

> `none → recon+struct` positive, `struct → recon+struct` negative, `none → struct` negative

i.e. the composite enters as `recon+struct` and leaves through `struct` before returning to
quiescence, rather than building up in the other order. Per node, this triangle's three directions
hold in 15/15, 15/15 and 15/15 determined nodes for M1-B, 12/12–14/15 (81–100%) for M1-A, 13/16–15/15
(81–100%) for M1-C1, and 11/15–13/15 (73–87%) for M1-C2, which is the weakest of the four. Across
the ten largest pairs of all four conditions, 32 of 40 reach ≥ 75% node agreement with ≥ 8
determined nodes. `jump → kernel` is strictly one-directional (18 vs 0, 13 vs 0 and so on) but
rests on 4–6 determined nodes and should not be read further.

**What this does not say.** An asymmetric observed transition is a property of the measurement
sequence under frozen thresholds. It is not physical causality, not irreversibility, and not
evidence that one deviation produces another. The surrogates rule out base rate, occupancy and
single-scorer autocorrelation as explanations; they do not rule out window length, dwell asymmetry
or operating regime, and the scorers' own window lengths (5–500 frames) are a sufficient
alternative explanation for a cluster that enters together and decays apart. Settling that needs
the measured response and recovery times of the response-matrix experiment, which do not exist yet.

#### Outputs

`cofire_base_rates.csv`, `cofire_pair_matrix.csv`, `cofire_simultaneous_counts.csv`,
`cofire_state_occupancy.csv`, `state_transition_matrix.csv`, `state_dwell_times.csv`,
`state_event_transitions.csv`, `state_paths_2step.csv`, `state_paths_3step.csv`,
`state_excursions_from_none.csv`, `state_net_flux.csv`, `state_net_flux_null.csv`,
`state_net_flux_per_node.csv`, and the `*_controls.csv` counterparts;
figures `fig15`–`fig20`. All five conditions, M1-I included.

### 13.7 Onset and recovery are not symmetric, and the redundant pair is not redundant

Three further measurements, same frozen caches, same exploratory status (D10). Each of them exists
because reading §13.6 raised a question §13.6 could not answer.

#### Correction first: "always returns" was circular

§13.6's first draft reported that every excursion from the no-firing state returns to it. That was
an artefact of the code, which only recorded an excursion once it reached state 0, so excursions
cut short by a gap or by the end of the node's record were silently dropped and the return rate was
1.0 by construction. Counting them as **censored** instead:

| condition | excursions | returned | censored | return rate | median h | max h |
|---|---|---|---|---|---|---|
| M1-A | 1,047 | 1,029 | 18 | 0.9828 | 0.50 | 121.25 |
| M1-B | 1,169 | 1,152 | 17 | 0.9855 | 0.25 | 80.00 |
| M1-C1 | 1,000 | 980 | 20 | 0.9800 | 0.25 | 46.50 |
| M1-C2 | 1,074 | 1,050 | 24 | 0.9777 | 0.50 | 115.50 |
| M1-I | 1,523 | 1,497 | 26 | 0.9829 | 0.50 | 64.25 |

The conclusion survives — 97.8–98.6 % of excursions return — but the statement is now about a
measured rate with a censored remainder, not about a property of the instrument.

#### The clear order is asymmetric; the set order is not

§13.6's dominant flux triangle says the composite enters as `recon+struct` and leaves through
`struct`. Read at the level of individual runs: in every maximal run where both bits are up, which
bit was already up in the time-adjacent run **before** it (set first), and which is still up in the
time-adjacent run **after** it (cleared last)? A run bounded by a gap or by the record's end
contributes nothing to that end.

There is an obvious alternative explanation — `struct` simply fires more often (1.66–1.93 % against
`recon`'s 1.03–1.48 %), so it is likelier to be the one still up. The control that separates the
two is the per-scorer circular shift, which preserves each scorer's base rate **and its own
autocorrelation** exactly and destroys only the alignment between them, 20 draws.

**Cleared last** — which bit outlasts the other:

| condition | runs | together | struct last | recon last | ratio | control ratio, 20 draws | draws ≥ observed |
|---|---|---|---|---|---|---|---|
| M1-A | 204 | 89 | 97 | 18 | **5.39** | 1.21 ± 0.72 (max 2.50) | 0/20 |
| M1-B | 359 | 211 | 120 | 28 | **4.29** | 0.74 ± 0.55 (max 1.60) | 0/20 |
| M1-C1 | 303 | 155 | 107 | 40 | **2.67** | 1.55 ± 2.12 (max 10.00) | 2/20 |
| M1-C2 | 344 | 147 | 160 | 37 | **4.32** | 1.74 ± 1.74 (max 7.00) | 2/20 |
| M1-I | 469 | 304 | 125 | 32 | **3.91** | 2.02 ± 1.54 (max 7.00) | 2/20 |

**Set first** — which bit precedes the other:

| condition | together | recon first | struct first | ratio | control ratio | draws ≥ observed |
|---|---|---|---|---|---|---|
| M1-A | 182 | 6 | 16 | 0.38 | 1.41 ± 1.39 | 17/20 |
| M1-B | 310 | 35 | 14 | 2.50 | 2.24 ± 1.26 | 10/20 |
| M1-C1 | 234 | 30 | 39 | 0.77 | 1.69 ± 1.16 | 16/20 |
| M1-C2 | 188 | 24 | 132 | 0.18 | 1.47 ± 1.40 | 20/20 |
| M1-I | 409 | 24 | 36 | 0.67 | 1.72 ± 1.23 | 17/20 |

A double dissociation. **Recovery order is consistent and survives the control**: `recon` falls
silent before `struct` in all four representations, at 2.67–5.39:1, reached by 0–2 of 20 surrogate
draws. **Onset order does not**: its direction reverses with the representation (2.50:1 toward
`recon` in M1-B, 0.18:1 toward `struct` in M1-C2) and the surrogate reaches or exceeds it in 10–20
of 20 draws every time. Onset is mostly simultaneous (`together` in 55–89 % of runs) and what
departs from simultaneity carries no stable information. Recovery is where the asymmetry lives.

**Limit of the control.** The shifted surrogate cannot manufacture composite runs — it produces
6.8–16.1 of them per draw against 204–359 observed, because destroying the alignment is precisely
what destroys the composite state. The null ratio is therefore estimated on one to two orders of
magnitude fewer runs than the observed one, and its spread (sd up to 2.12) reflects that. What the
comparison supports is the direction and the rough magnitude, not a calibrated p-value.

**What it cannot distinguish.** `recon` measures the residual from a fitted normal subspace;
`struct` measures the step norm of the embedded trajectory. That these recover in a fixed order is
consistent with two mechanisms that this measurement cannot tell apart:

* **the object** — returning to the normal *subspace* and returning to normal *trajectory motion*
  are different things, and the former completes first;
* **the instrument** — both scorers hold a delay window of 20 frames, but a residual norm and a
  step norm need not relax at the same rate after the same input change.

Both produce the same ordering. The experiment that separates them is a pulse: apply a known
mathematical deformation, hold it, release it completely, and measure each scorer's response and
recovery time directly. If a single artificial deformation reproduces the ordering, it is an
instrument characteristic; if it does not, what remains in the real record is a candidate property
of the machine. That experiment is the response matrix
(`nsad_scorer_response_matrix_proposal.md`), and this is now a concrete prediction it can test
rather than an open-ended calibration exercise.

#### Static redundancy is not dynamic redundancy

`recon~struct` is the one strongly redundant pair (§13.6), and a cost argument would drop one of
them. What does the sequence lose? Removing one bit from the alphabet — exactly what dropping the
scorer would do — and recomputing:

| condition | dropped | firing states | distinct transitions | Σ\|J\| | states kept | transitions kept | **flux kept** |
|---|---|---|---|---|---|---|---|
| M1-A | recon | 32 → 22 | 114 → 75 | 2.50e−03 → 1.22e−03 | 0.70 | 0.66 | **0.49** |
| M1-A | struct | 32 → 20 | 114 → 67 | 2.50e−03 → 1.12e−03 | 0.64 | 0.59 | **0.45** |
| M1-B | recon | 29 → 18 | 113 → 72 | 2.71e−03 → 1.13e−03 | 0.63 | 0.64 | **0.42** |
| M1-B | struct | 29 → 20 | 113 → 72 | 2.71e−03 → 1.18e−03 | 0.70 | 0.64 | **0.44** |
| M1-C1 | recon | 46 → 27 | 182 → 113 | 2.57e−03 → 1.33e−03 | 0.60 | 0.62 | **0.52** |
| M1-C1 | struct | 46 → 27 | 182 → 117 | 2.57e−03 → 1.20e−03 | 0.60 | 0.64 | **0.47** |
| M1-C2 | recon | 35 → 20 | 166 → 100 | 2.72e−03 → 1.75e−03 | 0.58 | 0.60 | **0.64** |
| M1-C2 | struct | 35 → 21 | 166 → 89 | 2.72e−03 → 1.60e−03 | 0.61 | 0.54 | **0.59** |
| M1-I | recon | 49 → 28 | 273 → 166 | 3.83e−03 → 2.20e−03 | 0.58 | 0.61 | **0.58** |
| M1-I | struct | 49 → 28 | 273 → 171 | 3.83e−03 → 2.33e−03 | 0.58 | 0.63 | **0.61** |

Dropping either member of the redundant pair costs 34–46 % of the distinct observed transitions
and **36–58 % of the net directional flux**, in every condition and in both directions. The two
scorers agree on *when* far more than they agree on *how it ends*, and it is the ending that the
flux is made of: with one bit gone, the `none → recon+struct → struct → none` path collapses to
`none → X → none` and the recovery asymmetry above becomes unobservable by construction.

So the redundancy measured per frame does not transfer to the description of the sequence. A
co-firing matrix is the wrong instrument for deciding what to prune from an observation system
whose output is a trajectory through states; it answers "do these two fire together", not "does
removing one cost me a distinction I was using". This is stated as a property of **this** record
under **these** frozen thresholds, not as a general law, and it says nothing about whether either
scorer is worth its cost for any particular purpose — only that the co-firing matrix alone cannot
decide that.

**Outputs.** `state_excursions_from_none.csv` (with the `returned` flag now meaningful),
`state_recon_struct_order.csv`, `state_alphabet_collapse.csv`.

**How much of this the instrument produces by itself (D13).** The clear-order asymmetry above has
since been read against a bench test in which a known deformation is applied to a real undeformed
rack-0 series and released exactly, with no object dynamics at all, and against the signed gap
Δt_rec = t_struct,off − t_recon,off measured from the same pass 2 caches under one common
termination rule. Every number in this section is left exactly as it is. In short: the ordering
**stands** and is threshold-robust — structural clears last in a majority in 20 of 21 production
per-regime threshold sets, and the one-step rule used here is reproduced on the recomputed runs to
within one run per condition — but a released deformation with nothing behind it produces the same
asymmetry in the same direction, so this measurement cannot by itself be evidence about the object.
It does **not** reproduce the field's distribution: it never produces a short co-firing run, so
about half the field's runs have no bench counterpart, and within the overlap it produces a positive
gap of two frames or more in 3 % of runs against the field's 39 %. That remainder is **not**
attributed to object-side recovery dynamics. §A3.2 of
`nsad_scorer_response_matrix_proposal.md` has the measurement and D13 of the plan the deviations;
`dt_rec_field_*.csv` and `pulse_*.csv` hold the numbers.

**Estimator check (D12).** The net flux of §13.6 and of the ablation above is formed as
`J_ab = π_a T_ab − π_b T_ba` with π taken over every present frame while `T` is conditioned on
having a valid successor at the lag. Those two populations differ wherever frames are missing, and
the direction can reverse; the published numbers in §13.6 and §13.7 are left exactly as they are and
the re-aggregation under the exit-eligible occupancy is reported separately in
`flux_estimator_*.csv`, with D12 of the plan carrying the derivation, the two reversal branches, the
tie case that affected the per-node tallies, the one 3 h figure whose sign the estimator decides,
and the per-state retention diagnostic that Rack 30 is to be checked against. Nothing in the
directionality above changes: of 22,987 state pairs over the 120 published views, 14 reverse, none
of them at this section's 15-min lag and none of them a triangle edge.

## 14.3 Shared vs individual cost

*Stale-marker correction.* This section read "**Not produced yet.** `computational_profile.csv`
does not exist, so `fig14_computational_cost.png` was not drawn" until this revision. All three
artifacts — `computational_profile.csv`, `run_manifest.json` and `fig14_computational_cost.png` —
**do** exist and were produced with the §13 runs; the marker was simply never cleared. The marker
is recorded here rather than deleted, because a report that says its own outputs are missing when
they are not is the kind of error that an open-items list is supposed to catch and did not.

From `computational_profile.csv`, wall-clock seconds on the run machine. These are the costs of
*this* study's scripts and not a benchmark: no run was timed in isolation, nothing was repeated, and
the pass 2 `--scorers` runs are a second full inference pass added after the freeze (D8).

| condition | models | fit s | inference s | peak RSS MB |
|---|---|---|---|---|
| M1-A | 1 | 329 | 667 | 2,132 |
| M1-B | 1 | 298 | 684 | 2,130 |
| M1-C1 | 1 | 149 | 442 | 1,568 |
| M1-C2 | 1 | 304 | 727 | 2,296 |
| M1-I | 16 | 3,379 | 518 | 2,227 |

Each condition scores the same 199,043 evaluation frames. **Shared against individual** is the one
comparison §14.3 asks for, and it is visible in one row: M1-I fits 16 individual models and costs
**3,379 s of fitting** against 149–329 s for a single shared model, a factor of 10 to 23, while its
*inference* cost is no higher than the shared conditions' (518 s, the lowest but M1-C1) because the
frame count is the same and each frame is scored once. Individual modelling is a fitting cost, not
an inference cost, at this rack size. Pass 1 totals 4,458 s of fitting and 3,038 s of inference;
pass 2 adds 4,180 s and 3,021 s. Supporting stages: all 9 GMM diagnostic fits 336 s, the 16-fold
LONO 171 s for 32 models, and a per-node calibration record is 640 bytes, so the whole rack's
calibration state is about 10 kB.

`fig14_computational_cost.png` draws the per-condition stacked fit/inference cost. Its right-hand
panel is **empty**: the code guards on a `model_bytes` column that the profile does not have (it
records `bytes_per_node`), so the model-size panel never draws. The figure is left exactly as it
was produced; the blank panel is a plotting-code mismatch and is listed below rather than patched
here.

## 15. Integrity tests

`tests/m100/phase1/test_m100_phase1.py` holds **14** tests, all passing (last run for this
revision, together with the 6 scorer-identity tests of `test_scorer_identities.py`: 20 passed).
They are skipped when the gitignored feature cache is absent. This section read "holds 8 tests,
reported as all passing (the test run was not repeated for this report)" until this revision; the
8 in the table below are the ones listed against the §15 plan items, and the six appended after the
freeze are recorded in **D9** of the plan — `test_guard_exceeds_the_longest_scorer_lookback`,
`test_no_evaluation_frame_is_ever_used_to_estimate_anything`,
`test_t0_is_in_sample_and_t1_is_out_of_sample`,
`test_thresholds_do_not_depend_on_evaluation_period_labels`,
`test_lono_fold_excludes_the_target_node_entirely` and
`test_lono_few_shot_window_is_reference_period_only_and_in_time_order`.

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
| Result files named in §16 | present, `computational_profile.csv` and `run_manifest.json` included (122 result files, 23 code files in the manifest) |
| Additional files | `gmm_diagnostics_summary.csv`, `gmm_diagnostics_node.csv`, `node_metrics_labels.csv`, `non_inferiority.json`, `lono_vs_insample.json`, `subsystem_models.csv`, `subsystem_cooccurrence.csv`, `node7_reference_sensitivity.csv`, `rack_wide_events.csv`, `relational_model_fit.json`, `logs/` |
| Figures | all 14 present (fig1–fig14), plus `fig15`–`fig20` for §13.6 |

## 18. Deviations from the plan

Recorded here for transfer to the plan's append-only §18.

1. **§10, offset-only variant.** A secondary few-shot variant (offset from the window, scale from the training population) was added after the first LONO run had been seen. It is post hoc and does not change the H4 verdict.
2. **§14.4, bootstrap.** The plan specifies a block bootstrap over reference/evaluation blocks. `evaluate.paired_bootstrap` resamples the 15 node-level differences only (seed 20261206, 2,000 resamples); time blocks are not resampled. The intervals therefore reflect between-node variation only.
3. **§14.2, stratification.** The label metrics were not stratified (isolated / rack-wide / power-off-associated / missingness-associated / long CRITICAL / other).
4. **§8, K_max.** *Was stale:* the optional K_max 10/20 secondary run **was** carried out
   (`kmax_secondary.csv`, D5); results in §8 above. The cap K=5 was hit in every shared condition
   but one, and the unknown rate is insensitive to K.
5. **§11, individual-history subsystem GMMs.** *Was stale:* fitted for **all 16 nodes × 10
   subsystems** (`subsystem_individual_vs_shared.csv`, 160 rows). What is genuinely outstanding is
   the *reading* of it — no individual-against-shared conclusion has been drawn.
6. **§12, node 2 timeline.** *Was too strong:* `power_off_recovery.csv` holds all 275 power-off
   episodes, 20 of them node 2's, with power, cooling, thermal, missingness and structural against
   Nagios recovery per episode. Still outstanding: the plotted single-event timeline, and any
   reading of the table in §12.
7. **§14.3 / §16.** *Resolved, and the marker was stale:* `computational_profile.csv`,
   `run_manifest.json` and `fig14_computational_cost.png` all exist and are reported in §14.3
   above. What remains is cosmetic: `plots_p1.fig14_cost` guards on a `model_bytes` column the
   profile does not have, so the figure's right-hand panel is blank.
8. **§15.** *Count was stale:* 14 tests implemented against 10 listed items (see §15 above),
   plus 6 scorer-identity tests in `test_scorer_identities.py` (D11). 20 pass.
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
- **The six scorers are characterised only as they behave on this record.** §13.3, §13.6 and
  §13.7 describe what they overlap in, compose into and move through on rack 0 under the frozen
  thresholds. There is still no measured response specification — sensitivity, detection limit,
  selectivity, response and recovery time, bounded blind spots — so no statement here says what a
  scorer would do to a change it did not happen to see.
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
