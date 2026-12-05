# NSAD — M100 ExaData Phase 1: experiment plan (frozen before any model fit)

Status: **FROZEN** at the commit that adds this file. Everything below was fixed from the Phase 0
audit (label distribution, data availability, sensor resolution) and the frozen NSAD
configuration only. No GMM, NSAD or scorer had been fitted on M100 data when it was written.
Any later deviation is recorded in §13 "Deviations", never edited in place.

- Start state: NSAD HEAD `0a803e614207844a990dac703234a644a56a79b1` (M100 Phase 0), clean working tree.
- Preserved: existing results (SMD Phase 1/2A/2B/2B-K, M100 Phase 0) are not modified; SMD B1 remains
  interrupted; production defaults and NSAD mathematics are unchanged; nothing is pushed or published.
- Not claimed in this phase: SOTA, physical fault diagnosis, causality, online normality acquisition,
  production readiness.

## 1. Question and scope

Can *normality* be shared across same-specification nodes at the level of **physical relationships**,
rather than absolute levels? Rack 0 is idle for ~95 % of normal-candidate time (Phase 0 §4), so the
only normality that can be tested is **idle-state normality** of 16 nodes. Four problems are kept
separate:

1. normality acquisition (reference model: GMM + frozen NSAD core),
2. individual calibration (per-node offset/scale — an *input adapter*, architecture §13.1),
3. structural deviation measurement (likelihood, severity margin, subsystem scores, NSAD scorers),
4. operational anomaly judgement (Nagios `batchs::client::state`) — used only as an external,
   secondary reference, never as ground truth of physical abnormality.

## 2. Hypotheses

| id | hypothesis | decision rule (frozen, §10) |
|---|---|---|
| H1 | absolute-level heterogeneity degrades a shared absolute model | M1-A compact is **not** non-inferior to M1-I, **or** its worst-node T1 unknown rate > 5 % while M1-I's ≤ 5 % |
| H2 | light per-node calibration makes sharing possible | M1-B compact non-inferior to M1-I **and** worst node ≤ 5 % |
| H3 | relational normality is more shareable than absolute levels | M1-C1 (or C2) non-inferior to M1-I **and** NMI(regime, node) of C1 < NMI of M1-A and of M1-B. Only the NMI part → "partial" |
| H4 | unseen-node transfer works with few-shot calibration | LONO few-shot pooled unknown rate on the held-out node within +1 pp of in-sample M1-B (paired by node); smallest such budget reported |
| H5 | subsystem scores localise onset and progression | descriptive only (onset/depth/growth/persistence/recovery/order tables) |
| H6 | Nagios vs physical deviation agreement/disagreement | descriptive contingency only; a disagreement is not an error of either side |

## 3. Data

- Rack 0, 16 nodes: 2–11, 13, 14, 16–19 (`M100/anomaly_7541722/rack0/*.parquet`, md5-verified in Phase 0).
  Node 984 (other.tar) is not used.
- 15-min grid per node from first to last timestamp; rows absent from the parquet are **missing rows**
  (`present=False`). Nothing is imputed, interpolated or forward-filled.

## 4. Features (20 core) and groups

Window means (`_avg`) only; `_std/_min/_max` are secondary and not model inputs. The per-family
derived means use exactly the members present on the node (all 16 nodes have 16 core temps per
socket, 4 GPUs, 16 DIMMs, 8 fans); a derived value is NaN if any member is NaN (`skipna=False`).
`gv100card*` (constant 0, undocumented meaning) is excluded.

| subsystem | features |
|---|---|
| Node Power | total_power |
| CPU Power | p0_power, p1_power, p0_io_power, p1_io_power |
| Memory Power | p0_mem_power, p1_mem_power |
| PSU | ps0_input_power, ps1_input_power |
| Inlet Temperature | ambient |
| CPU Thermal | cpu0_core_temp_mean, cpu1_core_temp_mean, p0_vdd_temp, p1_vdd_temp |
| GPU Thermal | gpu_core_temp_mean, gpu_mem_temp_mean |
| Memory Thermal | dimm_temp_mean |
| Cooling | fan_rpm_mean, fan_disk_power |
| PCIe Thermal | pcie (kept separate; documented as "temperature at the PCIe slots") |

Sensor resolution (scale floor, §6): typical step between distinct raw 20 s sample values
(`_min` columns), pooled over nodes, reference period only; `total_power` is fixed at the observed
20 W quantisation (Phase 0 §2.3). Derived means inherit the member resolution (not divided by the
member count — a conservative choice so averaging cannot amplify sub-resolution changes).

## 5. Splits, guards and observation states

### 5.1 Common temporal split (all nodes)

Boundaries are the 60 % / 80 % quantiles of the pooled Phase 0 normal-candidate frame times
(859,372 frames; 2021-12-25 04:45 and 2022-05-11 12:00), rounded down to 00:00 UTC:

| period | span | use |
|---|---|---|
| ref | start … 2021-12-18 | reference fit (GMM, scorer calibration, calibration parameters, relational β/α, in-sample floor T0) |
| guard | 2021-12-18 … 2022-01-01 | excluded from every fit/calibration/evaluation set; usable only as causal lookback |
| cal | 2022-01-01 … 2022-05-04 | independent threshold calibration (T1, M3 thresholds, score scaling) |
| guard | 2022-05-04 … 2022-05-18 | as above |
| eval | 2022-05-18 … end (2022-09-28) | evaluation only |

Guard = 7 days on each side of each boundary (≥ the maximum NSAD scorer lookback of
500+125+1 frames ≈ 6.5 days). No per-node random split.

### 5.2 Observation states (mutually exclusive per grid row; priority top → bottom)

`power_off_like` (every fan's window `_min` < 100 RPM) > `physical_data_unavailable` (row absent or any
core feature NaN) > `nagios_label_unavailable` (label NA) > `nagios_unknown` (3) > `nagios_warning` (1, never
observed) > `nagios_critical` (2) > `nagios_ok` (0). Nagios UNKNOWN is a scheduler state and is never
equated with NSAD State 2 (structural unknown). All-feature-NaN rows are counted separately. A
missing row/feature is an observation state, never a negative.

### 5.3 Normal candidates

Phase 0 definition reused unchanged: Nagios OK (0) runs with ≥ 6 h buffer from any non-OK/NA label,
no missing row, no NaN in any of the 352 features, length ≥ 24 h. These are **operationally normal
candidates**, not verified healthy states. `nc` additionally requires the 20 core features to be
finite. A normal candidate inside a guard window is unused.

## 6. Model conditions (M1)

All models use the frozen NSAD/GMM core unchanged: z-normalisation by the pooled reference mean/std
(`sd + 1e-10`), `_fit_gmm_adaptive` (full covariance, `random_state=0`, `reg_covar=1e-6`,
`max_iter=200`