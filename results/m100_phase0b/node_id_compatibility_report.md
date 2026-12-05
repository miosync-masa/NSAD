# PM100 ↔ M100 anomaly dataset: node-ID compatibility (Phase 0B)

**Verdict: CONFIRMED** for the 34 node files tested (rack 0: nodes 2–11, 13, 14, 16–19; rack 30: nodes 601–604, 606–619).
PM100 node IDs and the node IDs of the anomaly dataset (Zenodo 7541722) are the same anonymized identifiers.

- For other racks the mapping was not tested node by node.
- It is expected to hold there too, because:
  - the documentation describes one anonymization of compute-node identifiers across plugins;
  - all 980 PM100 IDs (0–979) fall inside the rack table;
  - but per-rack confirmation for other racks is **not verified**.

Code: `tests/m100/phase0b/node_id_compat.py`. Outputs:
- `node_id_compat_per_node.csv`
- `node_id_compat_summary.json`
- `node_id_compat_lags.csv`
- `node_id_compat_power_defs.csv`

## 1. Documentation evidence (necessary, not sufficient)

| source | statement |
|---|---|
| PM100 Zenodo 10127767 description | PM100 is "a collection of jobs extracted from the job_table data of M100 (10.5281/zenodo.7588815) … filtered … considering only the jobs running exclusively on the resources" |
| Sci. Data paper (Borghesi et al. 2023, §Data processing) | "the identifiers of the compute nodes (found in many plugins) … rendered anonymous by transforming the values to corresponding random integers" |
| Same paper | it also provides the rack-position table so that the anonymization has "no relevant negative impact" |
| Implication | The rack table would be useless unless one mapping is shared across plugins. **The paper does not state explicitly** that the job table and IPMI use the same mapping |
| Anomaly dataset construction (`step1.py`, `step2.py`) | Built from the same raw parquet `node` column (IPMI) of the M100 dataset, and joined with Nagios on `node` |

## 2. Structural evidence

- **PM100 `nodes` = raw M100 `job_table.nodes`.**
  - The raw July-2020 `job_table` member (8.6 MB) was range-read from `20-07.tar` (Zenodo 7588815).
  - Its `nodes` is a string such as `"[764, 773, 774]"`, with the same anonymized integers.
  - 42,153 PM100 jobs match a raw `job_id`. For **100%** of them, the `nodes` lists, `start_time`, `end_time`, `run_time` and `num_nodes` are identical.
  - 99.8% of PM100 jobs starting in July 2020 are present in the raw table. PM100 holds 30% of the raw July jobs: the exclusive-node subset.
  - So PM100 IDs are the raw M100 job-table IDs.
- **ID ranges.**
  - PM100: IDs 0–979, 980 distinct values.
  - Rack table: 0–979, with rack = id // 20, checked for all 49 racks.
  - Anomaly dataset: rack 0 has files 2–19; rack 30 has 601–619 (600 and 605 absent); `other.tar` has 984, which is outside both.
- **Time ranges.**
  - PM100 jobs run 2020-05-05 to 2020-10-13 (UTC).
  - The anomaly dataset runs 2020-03-09 to 2022-09-28, so the overlap is the full PM100 span.

## 3. Empirical power correspondence (the decisive test)

### Construction

All on the 15-min grid, with window [t, t+15 min) labelled t, as in step1.py.

| symbol | definition |
|---|---|
| C[m, w] | Fraction of window w covered by PM100 jobs on PM100 ID m |
| E[m, w] | PM100 per-node power: the job series divided by `num_nodes_alloc`. The i-th of L samples is placed at start + (i+½)·run_time/L, because sample timestamps are not stored |
| P[n, w] | Anomaly-dataset `total_power_avg` of node n. Also ps0+ps1 `input_power`, p0+p1 `power` and p0+p1 `mem_power` |

### Statistics, computed for every pair (anomaly node n, PM100 ID m = 0…979)

| statistic | definition |
|---|---|
| `corr` | Pearson(P[n], C[m]) |
| `mae_psu` | median \|PSU_in[n] − E[m]\| over windows fully covered by m |
| `mae_cpu` | the same, for p0+p1 power vs PM100 `cpu_power_consumption` |
| `mae_mem` | the same, for p0+p1 mem power vs PM100 `mem_power_consumption` |
| `hit` | share of power-spike windows of n (> node median + 150 W) that fall in a PM100 job of m |

### Nulls

1. **Rank** of the true ID among all 980 IDs.
2. **1000 within-rack permutations** of IDs.
3. **1000 random global ID assignments.**

Fixed seed 20260.

### Results

| | rack 30 (18 nodes, ~2,200–2,500 PM100 node-h each) | rack 0 (16 nodes, 0.2–398 PM100 node-h each) |
|---|---|---|
| `corr`, identity rank 1 of 980 | **18/18** | 4/16. Rank ≤ 3 for the 8 nodes with ≥ 18 PM100 node-h; nodes with < 4 h have no signal |
| mean `corr`, identity vs within-rack perm vs global random | 0.444 vs 0.240 vs 0.091 (p = 0.001 for both nulls) | 0.252 vs 0.045 vs 0.007 (p = 0.001 for both) |
| `mae_psu`, identity rank 1 | 17/18 (the other is rank 2); 17–45 W vs a median of 159–212 W over other IDs | 2/9 (rank ≤ 2: 7/9) |
| `mae_cpu`, identity rank 1 | **18/18**; 3–18 W vs 54–64 W | 8/9 nodes with stat |
| `mae_mem`, identity rank 1 | 10/18, the rest rank 2–4; 0.3–1.4 W vs 2.5–3.3 W | 4/9 |
| `hit` identity (rack 30) | 0.83 mean vs 0.75 within-rack and 0.47 global (p = 0.001) | 0.31 vs 0.07 within-rack (p = 0.001); not separable from global (p = 0.23), because few spikes |
| lag of max median `corr` | **0** (0.456 at lag 0; 0.43 at ±1 window) | not peaked (sparse) |

Notes on the table:
- When the identity is not rank 1 on rack 30, the best other ID is almost always **another rack-30 node**. These are co-allocated multi-node jobs, which share the same per-node mean power.
- On rack 30, all three nulls are rejected for every statistic.

### Single-node jobs on rack 0 show near-exact agreement (`node_id_compat_power_defs.csv`)

| node | covered windows | PSU-in vs PM100 node power | CPU (p0+p1) vs PM100 cpu | memory vs PM100 mem |
|---|---|---|---|---|
| 2 | 1,466 | median \|diff\| 2.7 W | 0.04 W | 0.00 W |
| 5 | 136 | 1.6 W | 0.1 W | 0.0 W |

Two mismatches:
- Nodes 3 and 4 differ by 80–108 W. They share one multi-node job: E is a job mean over its nodes, not node-specific.
- A per-node value is therefore only exact for single-node jobs.

### What PM100 power measures (inferred from this match, not documented here)

- `node_power_consumption` ≈ **ps0 + ps1 `input_power`**, i.e. PSU input. It is **not** IPMI `total_power`, which reads about 130–190 W lower.
- `cpu_power_consumption` ≈ p0_power + p1_power.
- `mem_power_consumption` ≈ p0_mem_power + p1_mem_power.
- All are summed over the job's nodes at about 20 s.

## 4. Rack-level consistency

- In PM100, rack-0 IDs carry the least work of all 49 racks: 781 node-h, against 9,977–47,393 for the others.
- All of that work is in one anonymized partition, "2", which is used nowhere else.
- In the anomaly dataset, rack 0 is idle after March 2020 (Phase 0 §3.1). Rack 30 is loaded. Over 2020-05 to 2022-09, 53–89% of rows each month are at 440–1000 W, and 4–42% are above 1000 W (`rack_availability_by_month.csv`).
- This agrees with the ID mapping, but it is supporting evidence only.

## 5. Limits

- **Rack 0 in the PM100 period has few jobs.**
  - 8 of its 16 nodes have < 1 PM100 node-hour and contribute no signal.
  - Its evidence alone would be "consistent but not confirmed". The verdict rests on rack 30.
- **Placement of PM100 samples inside a job is assumed** to be uniform over [start, end].
- **PM100 per-node power is the job mean per node.**
- **Non-exclusive jobs (70% of raw jobs) are absent from PM100.**
  - Coverage C under-counts load, so the `hit` rates are below 1 even with the correct mapping.
  - For load context, the raw `job_table` (about 9 MB/month) is more complete than PM100.
- **Not verified:** that the mapping holds for racks other than 0 and 30. The mapping is the same across plugins according to the paper, but that statement is implicit.

**Downstream joins of PM100 (or the raw job table) to anomaly-dataset nodes are therefore allowed by node ID.** Spot-check any new rack with this module first; it runs in about 3 minutes.
