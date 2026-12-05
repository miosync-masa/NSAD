# NSAD — M100 ExaData Phase 0: dataset acquisition and structural audit

## 0. Scope and status

**Status.** Phase 0 is data acquisition, a descriptive audit and a feasibility check. It fits no model, and no NSAD code was run on these data.

**What did not change:**
- the NSAD mathematical definition;
- production defaults;
- SMD artefacts (B1 stays interrupted and is not resumed).

Nothing was pushed or published.

**What this audit covers:**
- One rack tarball (`0.tar`, rack 0) of the time-aggregated anomaly-detection dataset (Zenodo 7541722).
- The 80 KB `other.tar`.

**Interpretation limits.**
- Statements about the data come from the files, the official companion repository (gitlab `ecs-lab/exadata`) and the Sci. Data paper (DOI 10.1038/s41597-023-02174-3).
- Where none of these states something, this report says "not stated" and does not guess.

**Files:**
- code: `tests/m100/phase0/` (`m100_data.py`, `audit_m100.py`, `shared_normality_m100.py`, `plots_m100.py`, `manifest_m100.py`, `test_m100_phase0.py`, 4 tests passing)
- results: `results/m100_phase0/`
- figures: `doc/figures/m100_phase0/`
- data: `M100/`, gitignored, not committed

## 1. Acquisition

| item | value |
|---|---|
| Record | "M100 dataset: time-aggregated data for anomaly detection", v1.0.0, 2023-01-31, DOI 10.5281/zenodo.7541722 |
| License | CC-BY-4.0 (Zenodo record). Paper: CC BY 4.0. Companion repo `LICENCE`: CC BY-SA 2.0 Generic |
| Record content | 50 tarballs (`0.tar` … `48.tar`, `other.tar`), 24.78 GB in total |
| Acquired | `0.tar`: 269,844,480 B, md5 `ae8a04b8…6777d` = Zenodo md5 ✓, sha256 `d46ec4db…3840`<br>`other.tar`: 81,920 B, md5 ✓ |
| Not acquired | the 48 other rack tarballs; raw M100 (7588815, 44.7 GB for 2020 alone); PM100 job table (10127767, 287 MB) |
| Companion repo | gitlab.com/ecs-lab/exadata @ `db994a39`. Documentation and aggregation code were read; nothing was executed |
| Retrieved | 2026-12-05 (UTC). Per-file sha256 is in `dataset_manifest.json` |

For network access, a personal cloud environment, "nsad (M100 data access)", was created. It allows only `zenodo.org`, `gitlab.com`, `doi.org`, `www.nature.com` and `idp.nature.com`.

## 2. Dataset audit (rack 0)

### 2.1 Nodes, IDs and hardware

**Nodes and IDs**
- `0.tar` holds **16 node files: 2–11, 13, 14 and 16–19**.
  - The official rack table (`racks_spatial_distribution.md`) lists nodes 0–19 for rack 0 (room position X=21, Y=2).
  - **Nodes 0, 1, 12 and 15 are absent** from the tarball. The reason is not stated.
- Within a rack, a smaller ID means a lower physical position (doc).
- `other.tar` contains a single node, **984**: 89 rows on 2020-03-09/10, 24 metrics, no labels.
  - The rack table only goes up to 979, so its position is not stated.
  - It is excluded from all analyses.
- Node IDs are **anonymized random integers**. The paper: "the identifiers of the compute nodes … rendered anonymous by transforming the values to corresponding random integers".
  - Whether the same mapping is used in the job table / PM100 is not stated. It must be verified before any join (§2.9).

**Hardware**
- The model numbers (CPU, GPU, memory) are **not stated** in the paper or in the companion documentation.
  - The paper only links the CINECA hardware page; it was not accessed.
- What the sensor set itself shows per node:
  - 2 CPU sockets (`p0`, `p1`);
  - core-temperature sensors for a node-dependent subset of 16 cores per socket, 32 per node;
  - 4 GPU temperature sensor pairs, with ids 0, 1, 3, 4;
  - 16 DIMMs;
  - 2 power supplies;
  - 8 fans (4 modules × 2);
  - 1 disk fan.
- These counts describe what is monitored, not a hardware specification.

### 2.2 Period and sampling

| | value |
|---|---|
| Observation span | 2020-03-09 12:00 to 2022-09-28 22:00 UTC (≈ 933 days) |
| Rows per node | 72,944–83,925 |
| Coverage of the 15-min grid | 0.81–0.94 |
| Raw IPMI sampling | 20 s per node (ipmi.md) |
| Aggregation | 15-min windows. `resample('15T', origin='start_day')`, then `avg` = sum/len, `std` = population std (`np.std`), `min`, `max` (step1.py) |
| Why 15 min | The paper: Nagios alarms "are gathered … with a 15-minutes frequency, thus the aggregation period" |
| Joining metrics | All metrics are **inner-joined** on timestamp (step2.py). A 15-min row exists only if every metric produced a window. Empty windows appear as NaN |
| Timestamps | All on the 15-min grid; monotonic; no duplicates (tested) |

### 2.3 Variables, units and aggregation

Rack-0 files have **352 feature columns**: 88 IPMI metrics × {avg, std, min, max}, plus `timestamp` and `value`.

- Every metric matches a documented IPMI metric. The units come from the documentation (`feature_dictionary.csv`).
- Aggregate statistics are kept distinct from the physical quantity. Each column records:
  - `aggregation` (avg/std/min/max) and its definition;
  - `physical_quantity`;
  - `unit`;
  - the raw `raw_value_type` and `raw_sampling_period`.
- The `std` columns are dispersions **within a 15-min window** of the 20 s samples. They are not physical quantities.
- **CPU core-temperature sensor sets differ between nodes.** All nodes have 32 sensors, but different core indices. Only 226 of 418 distinct columns are present on every node.
  - Any cross-node model therefore needs either common core indices or per-socket aggregates. The audit uses explicitly marked derived means.
- **Documentation inconsistency:**
  - `gv100cardX` is documented as "X=0..3", unit "unspecified". The files contain `gv100card0/1/3/4`.
  - It is **identically 0 on every node for the whole period** (constant).
- **Power-supply readings and node power use different definitions.**
  - PSU inputs: `ps0_input_power` + `ps1_input_power` ≈ 540 W at idle.
  - Node: `total_power` ≈ 400–440 W at idle.
  - The relation between these definitions is not stated; it is recorded and not interpreted.
- **`total_power` is quantized** in steps of about 20 W in the raw 20 s data: the min/max/quartiles of the 15-min windows fall on 380/400/420/440. The window `avg` is therefore a mean of coarse steps.

### 2.4 Physical feature taxonomy

The taxonomy (`feature_group_mapping.csv`) is based only on the documented description. Every metric has a primary physical group and a subsystem.

| group | metrics | columns | subsystems (documented) |
|---|---|---|---|
| Power | 16 | 64 | Node (`total_power`); CPU (`pX_power`); CPU I/O (`pX_io_power`); Memory (`pX_mem_power`); Power supply (`psX_input_power`, `psX_input_voltag`, `psX_output_curre`, `psX_output_volta`); Cooling (`fan_disk_power`) |
| Thermal | 76 | 304 | Node inlet (`ambient`); CPU (`pX_coreY_temp`); CPU VRM (`pX_vdd_temp`); Memory (`dimmX_temp`); GPU (`gpuX_core_temp`, `gpuX_mem_temp`); PCIe (`pcie`) |
| Cooling | 8 | 32 | Node fans (`fanX_Y`, RPM) |
| Other | 4 | 16 | `gv100cardX`: documented as "unspecified"; constant 0 |
| CPU / GPU / Memory | – | – | Carried as subsystem tags across Power and Thermal (CPU power/temp, GPU temp, memory power/temp). There is **no CPU load, GPU utilization or memory-bandwidth metric in this dataset** |
| Network | 0 | 0 | No network metric in the 15-min dataset |
| Workload context | 0 | 0 | No job or load information in the 15-min dataset |

### 2.5 Missingness and constant channels

`missingness_summary.csv` and `gap_summary.csv` hold the details.

**Absent rows**
- There are 5–9 gaps longer than 15 min per node, totalling 1,421–4,166 h.
- Four gaps are **common to all rack-0 nodes**:

| start | duration |
|---|---|
| 2020-03-31 | 9 h |
| 2020-04-04 to 2020-05-02 | 673 h |
| 2021-03-30 | 57 h |
| 2021-10-26 | 9.5 h |

**Rows present but all features NaN**
- About 4,100–7,100 rows per node.
- 87% of these rows also have no Nagios label. They coincide with monitoring-wide outages (e.g. 2021-03).

**Feature NaN rate per metric (`avg`)**
- 8–10%, dominated by the all-NaN rows above.
- The NaN rate is **higher inside anomaly-labelled rows** (median 9.0%) than inside OK rows (1.3%).
- So data loss and labels are not independent (§2.8).

**Constant and stuck channels**
- Constant on every node: `gv100card0/1/3/4`.
- Long identical-value runs (≥ 24 h) are common in integer-valued sensors (DIMM and GPU temperatures, 330–470 rows). This reflects integer resolution on idle nodes, not necessarily a stuck sensor.

### 2.6 Sensor plausibility

The thresholds below are heuristics, declared in `audit_m100.py`; results are in `sensor_plausibility.csv`.

- **Near-zero readings appear on about 0.1% of rows** of every node: fans at 0 RPM, PSU output voltage near 0 V, VRM temperature near 2 °C.
  - They co-occur within the same 15-min windows. They look like node power-off/BMC-restart windows, not single-sensor faults.
  - 144 of the 750 merged label episodes (§2.7) start within ±2 h of such a zero-fan window.
- **Node 7 has 9,353 rows in which at least one fan reads below 100 RPM**, against 400–1,700 on the other nodes. This is a candidate single-fan sensor or fan issue. It is not interpreted further.
- No temperature is above 110 °C. No power value is negative.

### 2.7 Nagios labels: meaning, events and durations

**What the label is**
- `value` is the Nagios `state` of the description **`batchs::client::state`** (step2.py).
- Its documented meaning: "the compute node batch client is in a good shape able to schedule jobs (in the view of the batch scheduler server)".
- Encoding: 0 OK, 1 WARNING, 2 CRITICAL, 3 UNKNOWN. It is left-joined on timestamp, so NA means no Nagios record.
- The paper: nodes flagged anomalous "are put in an 'offline' state until fixed or examined, and cannot be allocated to users' jobs".
- So **the label marks scheduler availability or health as judged by operations tooling.** It is not a direct physical fault annotation.

**Observed values in rack 0**

| state | rows |
|---|---|
| OK (0) | 17k–74k per node |
| CRITICAL (2) | 665–26,660 per node |
| UNKNOWN (3) | 5 on most nodes; 4,889–7,806 on nodes 3–6 |
| WARNING (1) | never occurs |
| NA | 6.8k–27k per node, including common NA periods at the start (2020-03-09 to 03-31) and 2021-03-03 to 03-30 |

**Two node populations**

| nodes | share of labelled rows that are anomalous | episodes (merged ≤ 1 h) | median episode span | max episode span |
|---|---|---|---|---|
| 2–6, 18, 19 | 10–65% | 21–61 | 2.4–143 h | 740–1,683 h (weeks) |
| 7–11, 13, 14, 16, 17 | 1–2% | 50–57 | about 2 h | 26–168 h |

Totals (`event_summary.csv`, `episode_summary.csv`):

| | count | median | 90th percentile | max |
|---|---|---|---|---|
| raw events (maximal runs of label > 0) | 1,916 | 0.5 h | 14 h | 1,319 h |
| episodes (events merged across ≤ 1 h) | 750 | 2.25 h | 26 h | 1,683 h |

Notes:
- 50% of raw events are **a single 15-min row** (26% on nodes 2–6, 55% on nodes 7–19).
- 67% of raw events occur while ≥ 12 of the 15 other rack-0 nodes carry an anomaly label at the same time: **rack- or system-wide label transitions.**
- Only 2% of raw events are isolated to one node.
- Rack-wide labelled periods of ≥ 6 h: 2020-07-16 (12 h), 2022-03-30 (6 h), 2022-07-04/05 (20 h).

**Physical signature of the episodes**
- The median `total_power` during an event equals the median of the preceding 24 h (ratio 1.00, in both populations).
- Fig3 shows a 740 h CRITICAL episode of node 18 with no visible change in power, temperature or fans.
- Fig4 shows a node-2 episode that begins with a power-down signature (fans and PSU at 0, missing rows). It is followed by 7 days of CRITICAL with the node idle at a slightly shifted thermal level.
- **Many labelled anomalies therefore have no physical signature in the IPMI channels at 15-min resolution.**

### 2.8 Labels, missing data and offline state

- **Events are adjacent to data loss more often than chance:**
  - nodes 2–6: 2.1% of events have an absent row immediately before them, and 2.1% immediately after;
  - nodes 2–6: in 54% of events the row immediately before (and in 54% the row immediately after) is present but has no label. On nodes 7–19 the share is 15% before and 14% after.
- **Feature NaN rate:** 9.0% inside labelled rows vs 1.3% inside OK rows.
- **After a zero-fan (power-off) window,** the anomaly-label rate in the next 2 h rises from 1–2% to 4–33% on the low-anomaly nodes 8–17. On node 7, which has the suspected fan issue, it stays at 2%.
- **Interpretation, consistent with the paper's "offline until fixed" statement:** labels cluster around reboots, drains and monitoring outages. They are not a clean marker of in-service physical deviations.
- Whether a labelled node was drained or idle cannot be decided from IPMI alone. The rack-0 nodes are almost always idle anyway (§3.1).

### 2.9 Joining with job information

- The 15-min dataset contains **no job information**.
- Job data exist in two places:
  - the raw M100 `job_table` plugin (per month, Zenodo 7588815 …): `nodes`, `start_time`, `end_time`, `run_time`, `num_nodes`, and similar fields;
  - PM100 (Zenodo 10127767): 231,116 jobs, May–Oct 2020, exclusive-node jobs only, with node-, CPU- and memory-level power.
- **A join by node ID and time window is structurally possible, but not verified:**
  - IDs are anonymized, and mapping consistency across plugins and PM100 is not stated;
  - `nodes` is a string field whose format has not been inspected;
  - PM100 covers 2020-05 to 2020-10 only.
- **Verification requires downloading PM100 (287 MB).** That was deferred under the Phase 0 acquisition limit.

### 2.10 Time synchronization across nodes

- All files share the same 15-min grid, because of the resample origin. Raw clock synchronization between BMCs is not stated.
- **Cross-correlation of the inlet temperature (`ambient`) between nodes peaks at lag 0** for 13 of 15 nodes, and at −1 step (15 min) for nodes 18 and 19.
- So the nodes are aligned at the 15-min grid within ±1 step. Finer synchronization cannot be assessed with these data.

### 2.11 Normal-candidate intervals

A rule-based definition, not a ground truth:
- label OK;
- no feature NaN;
- ≥ 6 h away from any label > 0, NA label or missing row;
- contiguous ≥ 24 h.

| | value |
|---|---|
| Segments | 25–79 per node (`normal_candidate_segments.csv`) |
| Total | 214,843 node-hours |
| Nodes 7–17 | 15.3k–16.8k h each |
| Node 3 | 3.8k h |
| Nodes 4–6 | about 7k h |

## 3. Shared-normality audit (16 rack-0 nodes, normal candidates only)

**Inputs**
- 20 core features: 14 documented `_avg` metrics present on every node, plus 6 **derived** per-family means. The derived means are CPU core temperature per socket, DIMM, GPU core, GPU memory and fan RPM.
- Spearman correlations are used throughout.

**Outputs**
- `shared_normality_summary.json`
- `shared_normality_distribution.csv`
- `shared_normality_node_distance.csv`
- `shared_normality_correlation_pairs.csv`
- `shared_normality_same_time.csv`
- `shared_normality_relations.csv`
- `shared_normality_states.csv`
- figures fig5–fig7

### 3.1 Operating state: rack 0 is idle

- `total_power` bins are a declared heuristic: idle-like < 440 W, intermediate 440–1000 W, high ≥ 1000 W.
- **95% of normal-candidate rows are idle-like.**
  - Node 6 is mostly 440–1000 W: its idle baseline sits at about 440 W.
  - Rows ≥ 1000 W: **< 0.01%**.
- Over the whole period, **0.7–0.8% of rows are ≥ 1000 W, and almost all of them fall in 2020-03-09 to 03-31.** That is the first weeks of the record, before Nagios labels exist (fig9).
- After that, the rack-0 nodes run at an idle baseline for about 2.5 years. Their usage or role is not stated.
- **Consequence: the labelled period of rack 0 contains practically no workload variation.**

### 3.2 Distribution differences between nodes

Level offsets between nodes are large relative to within-node variability:
- The median pairwise KS statistic across features is 0.62.
- For **every** core feature, the spread of node medians exceeds 1 pooled IQR.
  - Examples: `total_power` node medians range from 361 to 441 W, with a within-node IQR of about 2 W; CPU temperature node medians range from 35.0 to 44.8 °C.
- The idle baseline is node-specific. A shared model on raw levels would encode node identity.

### 3.3 Correlation structure

- **The between-node difference in correlation structure is about the same size as the within-node difference between the first and second half of the same node's normal data:**

| comparison | mean \|Δρ\| (median) | range |
|---|---|---|
| between nodes | 0.18 | max 0.30 |
| within node, first vs second half | 0.175 | up to 0.27 |

- At idle, the correlation structure is about as shareable across nodes as it is stable over time within one node (fig6).
- The between-node correlation distance is 0.20 in the idle-like state and 0.26 in the intermediate state. There are too few rows to compare the high state.

### 3.4 Same-time comparison

- Common normal timestamps across all 16 nodes: 5,441.
- **CPU socket power is strongly synchronized across nodes:** median pairwise Pearson 0.94 (`p1_power`) and 0.86 (`p0_power`).
- Thermal channels: 0.55–0.77. Inlet `ambient`: 0.59.
- `total_power`: 0.47. Fan RPM: −0.04. Memory power: 0.24.
- At idle, something common moves CPU power on all nodes together. What it is, is not stated: firmware, idle-state policy or room conditions are all possible, and none can be distinguished here.

### 3.5 Physical relations (per node, normal candidates)

| relation | median slope | range over nodes | median r | min r |
|---|---|---|---|---|
| CPU power (p0+p1) → CPU core temp | 0.143 °C/W | 0.116–0.166 | 0.68 | 0.55 |
| inlet → CPU core temp | 1.13 °C/°C | 0.60–1.32 | 0.85 | 0.57 |
| total power → GPU core temp | 0.039 °C/W | −0.004–0.052 | 0.66 | −0.07 |
| PSU0 ↔ PSU1 input power | 0.86 W/W | 0.41–1.32 | 0.89 | 0.36 |
| memory power → DIMM temp | 0.55 °C/W | 0.02–1.01 | 0.13 | 0.00 |
| total power → fan RPM | 0.13 RPM/W | −0.06–15.7 | 0.10 | −0.06 |
| CPU temp ↔ fan RPM | 0.010 | −0.001–0.043 | 0.29 | −0.31 |

- **The power→temperature and inlet→temperature relations are consistent across nodes,** with a slope CV of 0.11 and 0.15. The levels, by contrast, are not (§3.2).
- Fan speed is almost decoupled from load and temperature at idle. The fans run at about 4,500 RPM; the fan-control policy is not stated.
- Memory power is nearly constant at about 18 W, so the memory power→temperature relation cannot be identified.

### 3.6 Same-job node sets

**Not extractable from the 15-min dataset alone.** It needs the job table or PM100 plus verified ID consistency (§2.9). In addition, rack-0 nodes run almost no load in the labelled period.

## 4. Research feasibility

| | experiment | with 15-min data (this dataset) | what is needed beyond rack-0 15-min data |
|---|---|---|---|
| A | Common normal model for nodes of the same spec and load | **Partially feasible.** Correlation and relational structure (power→temp, inlet→temp) are shared across nodes at about the within-node drift level. Levels are node-specific (needs per-node normalization or offsets). Rack 0 offers essentially one load condition (idle) | Racks with real workload. Ideally PM100 / the job table to define "equivalent load" |
| B | Transfer of the normal model to unseen nodes | **Feasible as a leave-node-out test at idle** (16 nodes, 25–79 normal segments each). Level offsets make it a test of relational, not absolute, normality | More racks for heterogeneity. Spatial position from the rack table, which is available |
| C | Selecting the normal regime by job condition | **Not feasible** with rack 0 15-min data: no job/load variables, and almost no load after 2020-03 | Job table/PM100 (start, end, nodes, power), and racks under production load |
| D | Structural deviation by physical system | **Feasible descriptively** (Power / Thermal / Cooling / PSU groups are documented). Evaluating against labels is weak, because many labels have no physical signature (§2.7) | Better-aligned ground truth (e.g. hardware events); not available in the 15-min set |
| E | Order and depth of deviation before anomaly onset | **Weakly feasible.** 15-min windows with avg/std/min/max allow ordering at a ≥ 15 min scale. Many onsets are rack-wide label transitions or follow power-off and missing data. Usable onsets must be filtered (isolated, data present, not after a reboot) | Raw 20 s IPMI (M100 raw dataset) to resolve precedence within 15 min |
| F | Structural recovery after anomaly end | **Weakly feasible** at 15-min resolution. Episode ends are often adjacent to NA-label rows (nodes 2–6: 54% of events) | Raw 20 s data for recovery dynamics; documentation of maintenance actions (not available) |
| G | Dual reference: individual history and group-common normality | **Feasible in structure.** Each node has 12k–16.8k h of normal candidates over 2.5 years, besides the group reference. It is limited by the idle-only regime and the label semantics | Loaded racks; job context for comparable conditions |

**Possible with the 15-min data:**
- node-level structure and level audits;
- cross-node relational normality at idle;
- leave-node-out transfer of normal structure;
- coarse (≥ 15 min) onset and recovery descriptions;
- label-concurrency analysis.

**Need raw high-resolution data (20 s IPMI) or job data:**
- ordering of deviations within 15 min;
- progression depth and recovery dynamics;
- job-conditioned regimes;
- same-job node comparisons;
- any analysis requiring workload variables (CPU load, GPU utilization). These come from other plugins (Ganglia, the job table) and are not in the 15-min set.

## 5. Main caveats for the next phase

1. **Rack 0 is unrepresentative for workload.** It is idle for about 2.5 years. The next acquisition should pick racks under real load. The choice needs a cheap usage proxy: the PM100 job table (287 MB) or per-rack `total_power` statistics.
2. **The labels measure scheduler-client health, not physical faults.**
   - They are dominated by rack-wide transitions and by labels adjacent to outages or reboots.
   - Some nodes (2–6, 19) have multi-week CRITICAL/UNKNOWN episodes without a physical signature.
   - Using these labels as anomaly ground truth would mostly measure operations states.
3. **Missingness is informative and correlated with labels.**
   - Normal-candidate selection must exclude missing data and buffer around it, as done here.
   - Evaluation must not treat absent or NaN windows as normal.
4. **The CPU core-temperature sensor sets differ by node.** Cross-node models need common sensors or explicit per-socket aggregates.

## 6. Figures (`doc/figures/m100_phase0/`)

| figure | content |
|---|---|
| fig1 | Daily label/availability state per node (missing / no label / OK / CRITICAL / UNKNOWN) |
| fig2 | Representative normal-candidate segment (node 9, 7 days): Power, CPU/memory power, Thermal, Cooling |
| fig3 | Long CRITICAL episode (node 18, 740 h) ±3 days: no physical signature |
| fig4 | CRITICAL episode with a power-down onset (node 2, 168 h) ±3 days |
| fig5 | Pooled Spearman correlation of the core features grouped by physical system |
| fig6 | Node distance matrices (level profile, correlation structure) and between- vs within-node distances |
| fig7 | Power→CPU temperature, inlet→CPU temperature and CPU temperature↔fan, per node |
| fig8 | Episode durations and label concurrency (nodes 2–6 vs 7–19) |
| fig9 | Daily median node power over the whole period: load only in 2020-03 |
