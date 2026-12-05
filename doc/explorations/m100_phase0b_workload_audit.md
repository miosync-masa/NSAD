# NSAD — M100 Phase 0B: workload (PM100) audit, node-ID compatibility, loaded-rack selection and high-resolution feasibility

## 0. Scope and status

**Status.** Phase 0B is acquisition and a descriptive audit only:
- No model was fitted. No NSAD code ran on these data.
- No anomaly-detection performance was used for any choice. Rack selection uses PM100 usage and availability only.
- Nothing was committed or pushed.

**Files:**
- code: `tests/m100/phase0b/`. Each module runs as `python -m tests.m100.phase0b.<module>` with `PYTHONPATH=.`.
  - `pm100_audit.py`
  - `rack_ranking.py`
  - `node_id_compat.py`
  - `rack_availability.py`
  - `tar_range_index.py`
  - `raw_parquet_probe.py`
- results: `results/m100_phase0b/` (about 0.2 MB in total)
- data: `M100/` (gitignored)

**Interpretation limits.**
- Sources are the files themselves, the Zenodo record metadata, the companion repo `gitlab.com/ecs-lab/exadata` @ `db994a39`, and the Sci. Data paper (Borghesi et al. 2023).
- The PM100 GitHub repository (`francescoantici/PM100-data`), which documents the PM100 structure, is **not reachable** from this environment (github.com is blocked).
- Everything about PM100 that is not in the Zenodo description is therefore an empirical inference, labelled as such.

## 1. Acquisition

| item | record / DOI | license | bytes | md5 (= Zenodo) | sha256 | retrieved (UTC) |
|---|---|---|---|---|---|---|
| PM100 `job_table.parquet` | 10127767 / 10.5281/zenodo.10127767, published 2023-11-24 | CC-BY-4.0 | 287,154,521 | `cf85f171a5ed5ff1d951d93f9bcbc6ef` ✓ | `6be95409…3a7eb` | 2026-12-05 11:43:56 → 11:45:16 |
| Anomaly dataset `30.tar` (rack 30) | 7541722 / 10.5281/zenodo.7541722 | CC-BY-4.0 | 535,429,120 | `d9796a0e9d07d6a8374625e686b3075d` ✓ | `05389b34…0b3d` | 2026-12-05 ~11:49 → 11:50 |
| Raw M100 `20-07.tar` → member `job_table/…/a_0.parquet` (Range read, not the whole tar) | 7588815 / 10.5281/zenodo.7588815 | CC-BY-4.0 | 8,595,562 | (member; no checksum published) | – | 2026-12-05 ~11:55 |
| Tar-header indices and parquet footers of raw months (Range reads; only headers and footers, not data) | 7588815 (20-07, 20-10), 7590565 (22-07) | – | ≈ 113 MB transferred (21 + 21 + 70 MB index windows, < 1 MB footers) | – | – | 2026-12-05 11:51–12:11 |

- Total new download: 287 MB + 535 MB + 8.6 MB + ≈ 113 MB of Range-read index windows, ≈ 0.94 GB in total. This is within the ~1 GB budget.
- Metadata saved:
  - `M100/pm100_10127767/zenodo_record_10127767.json`
  - `M100/zenodo_search_M100_dataset.json` (Zenodo search, 14 hits)
- Extraction: `30.tar` was checked for absolute or `..` paths and links (none). It was extracted with `tarfile` `filter='data'` to `M100/anomaly_7541722/rack30/`.

## 2. PM100 job-table audit

Outputs: `results/m100_phase0b/pm100_job_audit.csv` (one row per column) and `pm100_summary.json`.

### 2.1 Shape and coverage

| | value |
|---|---|
| Rows | **231,238**. The Zenodo description states 231,116; the difference of 122 is unexplained |
| Columns | 35 |
| `job_id` | unique |
| `start_time` | 2020-05-05 15:56 to 2020-10-13 04:47 UTC |
| `end_time` | 2020-05-06 08:52 to 2020-10-13 05:22 UTC |
| `submit_time` | 2020-05-05 to 2020-10-13 |
| `eligible_time` | contains a 1970-01-01 sentinel |
| `run_time` | equals end − start for 100% of rows. Median 203 s, 99th percentile 23.8 h, max 34.8 h. 66 jobs have run_time 0 |
| Node-hours | 1.53 M in total |

### 2.2 Node IDs

- `nodes` is `list<int64>` of anonymized IDs. It is **not** a Slurm hostlist string.
  - The raw M100 `job_table.nodes` is a string such as `"[764, 773, 774]"` holding the same integers (§3).
- IDs run 0–979, with **980 distinct**.
- `len(nodes) == num_nodes_alloc` for all rows.

### 2.3 Multi-node jobs

64,513 jobs (28%) use more than one node; the maximum is 256 nodes.

| nodes | 1 | 2 | 3–4 | 5–8 | 9–16 | 17–32 | 33–64 | 65–128 | > 128 |
|---|---|---|---|---|---|---|---|---|---|
| jobs | 166,725 | 20,358 | 13,389 | 8,015 | 15,953 | 3,424 | 1,749 | 1,212 | 413 |

### 2.4 Exclusivity

- 2,764 of 974,220 (job, node) pairs start before the previous job on the same node has ended. Only 15 overlap by more than 60 s.
- This is consistent with the "exclusive" filter stated by PM100.
- `shared` is not the filter: values are OK 84%, "0" 16%, USER 6 jobs.

### 2.5 CPU, GPU and memory fields

- PM100 renames or derives fields that are absent from the M100 doc: `num_cores_req/alloc`, `num_gpus_req/alloc`, `mem_req/alloc`, `cores_per_task`, `cores_alloc_layout` (string `{node: [core indices]}`), `cores_allocated` (string `{node: n}`).
- Observed per-node allocation:
  - cores: 128 (62%), 64, 32, …;
  - GPUs: 4 (84%), 0 (9%), 1, 2, 3.
- Memory units are not documented here. `mem_alloc/node` ≤ 240, so the unit is presumably GB; **not verified**.

### 2.6 Power

`node_power_consumption`, `cpu_power_consumption` and `mem_power_consumption` are `list<int32>` **job-level time series**.

| property | finding | basis |
|---|---|---|
| Sampling | `run_time / len(list)` has median 20.0 s (IQR 19.98–20.13) for jobs > 10 min, so about 20 s | inference; matches the documented 20 s IPMI period |
| Aggregation | The median of the job-mean node power scales with node count: 690 W (1 node), 1.4 kW (2), 10.9 kW (16), 154 kW (256). The series is the **sum over the job's nodes** | inference |
| Per-node series | **Not available.** Only the job sum exists, so a per-node value (sum / num_nodes) is exact only for single-node jobs | |
| Definition | Matched against the anomaly dataset (§3): node ≈ ps0+ps1 `input_power` (PSU input), **not** IPMI `total_power`. CPU ≈ p0+p1 `power`; memory ≈ p0+p1 `mem_power`. Unit W | inference |
| Values | All multiples of 10. List lengths differ between the three power columns for 12% of jobs | |
| Sample timestamps | Not stored | |

### 2.7 Categorization metadata (all anonymized)

| field | values |
|---|---|
| `partition` | 3 values: "1" 98.7%, "0", "2" |
| `qos` | 8 values |
| `user_id` | 477 users |
| `group_id` | 5 groups |
| `job_state` | COMPLETED 78%, FAILED 13%, CANCELLED, TIMEOUT, OUT_OF_MEMORY, NODE_FAIL |
| `state_reason`, `derived_ec` | present |

- **There is no job name, account, wckey or application field.** Task categories can only be built from resource shape (nodes, GPUs, cores, memory, time limit), outcome, partition/qos and the power profile.
- **Partitions map to racks** (`pm100_rack_workload_all.csv`, `dominant_partition_nh_share` = 1.0 for every rack):
  - partition "2" → rack 0 only;
  - partition "0" → racks 23–26;
  - partition "1" → all other racks.

### 2.8 Differences from the M100 `job_table.md`

- PM100 drops 71 documented columns, including:
  - `tres_*`, `exc_nodes`, `req_nodes` → kept as a string;
  - `features`, `wckey`, `array_*`, `dependency`, `time_min`;
  - `num_cpus` and `num_nodes` → replaced by `_req` / `_alloc` variants.
- It adds the 14 columns listed in `pm100_summary.json` (`pm100_columns_not_in_m100_doc`).
- Doc types: the M100 doc gives `nodes` as `string`; PM100 stores `list<int64>`.

## 3. Node-ID compatibility — verdict **CONFIRMED** (racks 0 and 30)

Full evidence: `results/m100_phase0b/node_id_compatibility_report.md`.

**Documentation.**
- PM100 is extracted from the M100 `job_table`.
- The paper anonymizes "the identifiers of the compute nodes (found in many plugins)" with random integers.
- The paper publishes one rack table. That implies one shared mapping, but **the paper does not state it explicitly**.

**Structural.**
- In the raw July-2020 `job_table` (range-read, 8.6 MB), 42,153 PM100 jobs have identical `nodes`, times and node counts (100%).
- PM100 is 30% of the raw July jobs.

**Empirical.** On the 15-min grid, PM100 job coverage and power for ID m were compared with anomaly-dataset node n for all 980 m.

| | rack 30 (18 nodes, about 2.3k PM100 node-h each) | rack 0 |
|---|---|---|
| Identity ranks first of 980 for busy↔power correlation | 18/18 | idle; weaker but consistent |
| Identity ranks first for CPU-power agreement | 18/18 | – |
| Identity ranks first for PSU-power agreement | 17/18 | – |
| Correlation peak | at lag 0 | – |
| Within-rack permutation and global random-ID nulls | rejected (p = 0.001, 1000 draws, seed 20260) | rejected for the busy↔power correlation (p = 0.001) |
| Single-node jobs | – | nodes 2 and 5 agree to 1.6–2.7 W (PSU) and ≤ 0.1 W (CPU, memory) |

**Consequence.** Joining PM100 (and the raw job table) to anomaly-dataset nodes by ID is justified.
- Not verified for racks other than 0 and 30.
- `node_id_compat` should be run on any new rack before use (about 3 min).
- **Rack 0 caveat:** it has only 781 PM100 node-hours, half its nodes have less than 1 h, and its partition ("2") is used by no other rack. **It is unsuitable for workload-conditioned work.**

## 4. Workload-rich racks

**Ranking basis.**
- Ranking uses PM100 only, with rack = id // 20. This was checked against the rack table for all 49 racks.
- Score = mean rank of five measures:
  - node-hours;
  - number of jobs;
  - multi-node jobs sharing ≥ 2 nodes of the rack;
  - power-level entropy (100 W bins of the per-node job mean, duration-weighted);
  - share of node-hours at ≥ 1000 W.
- The score is a declared heuristic. Tarball size comes from the Zenodo 7541722 record.
- Files:
  - `candidate_loaded_racks.csv` (top 10)
  - `pm100_rack_workload_all.csv` (all 49 racks)

**Top 5:**

| rank | rack | jobs | node-h | busy fraction | multi-node sharing | per-node power p10/p50/p90 (W) | node-h ≥ 1 kW | users | tarball |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **30** | 17,176 | 47,393 | 0.61 | 1,940 | 603 / 798 / 1107 | 20% | 325 | 535 MB |
| 2 | 18 | 15,534 | 41,778 | 0.54 | 2,382 | 598 / 794 / 1095 | 19% | 308 | 563 MB |
| 3 | 14 | 20,376 | 42,518 | 0.55 | 1,513 | 603 / 801 / 1105 | 20% | 358 | 594 MB |
| 4 | **22** | 15,637 | 45,109 | 0.59 | 1,820 | 596 / 803 / 1107 | 21% | 324 | 448 MB |
| 5 | 32 | 15,983 | 45,977 | 0.60 | 1,845 | 612 / 793 / 1082 | 19% | 333 | 590 MB |

- At the bottom: racks 23–26 (partition "0": 8–17 users, 10–18k node-h) and **rack 0** (781 node-h).
- Racks in partition "1" differ little from each other: the top-10 scores are close.

**Candidates (at most 2):**
1. **Rack 30.** Downloaded and extracted.
   - 18 node files (601–604, 606–619); **nodes 600 and 605 are absent**, reason not stated.
   - 77,945–86,651 rows per node; node 615 has 49,291.
2. **Rack 22.** Not downloaded. It is the smallest tarball among the top 5 (448 MB, md5 `be05e8e0…`). Downloading it would exceed this phase's ~1 GB budget.

**Rack 30 availability** (`rack_availability_by_month.csv`, `rack_availability_nodes.csv`):

| | value |
|---|---|
| Months loaded (all) | 2020-05 to 2022-09 |
| Rows at 440–1000 W per month | 53–89% (rack 0: 3–26%) |
| Rows > 1000 W per month | 4–42% (rack 0: ≤ 0.12% after 2020-04) |
| Labelled anomalous (WARNING/CRITICAL/UNKNOWN) per month | 0–7% (rack 0: up to 66%) |
| Label NA | high in 2020-03/04 (no labels), 2020-05 and 2021-03 (outage: 44k all-NaN rows) |
| All-NaN rows per node | 2.5–8.4% |

- Rack 30 therefore offers what rack 0 lacks: sustained, varied load over the whole labelled period.
- PM100 covers only 2020-05 to 2020-10. For later months, job context must come from the raw `job_table` (§5).

## 5. High-resolution feasibility (desk study)

### 5.1 How the raw M100 data are packaged

**Records.**
- 12 Zenodo records (7588815, 7589131, 7589320, 7589630, 7589942, 7590061, 7590308, 7590547, 7590555, 7590565, 7590574, 7590583).
- One `YY-MM.tar` per month, 2020-03 to 2022-09 (31 months), CC-BY-4.0.
- Total 44.6 / 45.3 / 41.7 / 44.9 / 24.0 / 31.5 / 33.4 / 33.2 / 27.7 / 31.4 / 37.9 / 34.1 GB.

**Monthly sizes.**

| month | 20-03 | 20-04 | 20-05 | 20-06 | 20-07 | 20-08 | 20-09 | 20-10 | 20-11 | 20-12 |
|---|---|---|---|---|---|---|---|---|---|---|
| size (GB) | 3.06 | 0.21 | 6.60 | 5.22 | 4.58 | 3.83 | 4.20 | 5.39 | 7.57 | 4.00 |

- 2021 months: 0.6–16.1 GB.
- 2022 months: 8.2–37.9 GB.

**Inside a tar.**
- Hive partitions `year_month=YY-MM/plugin=<p>/metric=<m>/a_0.parquet`.
- **One parquet file per metric-month for the whole system.** There is no per-node or per-rack partition.

**Zenodo serves HTTP Range** (`206 Partial Content`; the anonymous rate limit is about 133 requests/min). So:
- `tar_range_index.py` lists every member (path, size, offset) by reading only tar headers. For 20-07 that took 160 requests, about 21 MB.
- `raw_parquet_probe.py` then reads parquet footers or whole members from inside the tar.

**Index of 20-07** (`raw_tar_metric_sizes_7588815_20-07.csv`; 4.578 GB, 159 files):

| plugin | metrics | GB |
|---|---|---|
| ipmi_pub | 104 | 4.123 |
| ganglia_pub | 33 | 0.424 |
| slurm_pub | 20 | 0.021 |
| job_table | 1 | 0.0086 |
| nagios_pub | 1 | 0.0010 |

- Ganglia in 2020-07 has **no GPU metrics** (no `Gpu*`): only cpu, load, memory, network, disk, process and system metrics.
- §5.5 gives the 22-07 and 20-10 comparison.

**Parquet layout** (footer of IPMI `total_power`, 20-07):

| | value |
|---|---|
| Rows | 126.8 M |
| Row groups | 584, of about 205k rows (2.4 MB) each |
| Row-group content | One UTC day each, with **day boundaries at 22:00 UTC**. This suggests extraction by local (CEST) day; **inference** |
| Schema | `timestamp` `timestamp[ms, UTC]`, `value` int32, `node` **string** (anonymized ID) |

- Row-group `node` statistics are lexicographic string ranges. For rack 30 (IDs 600–619), **555 of 584 row groups (95%) would have to be read**. Node-level pruning is ineffective.
- **Time-level pruning by day works.** One metric-day costs about 1/30 of the metric-month.

### 5.2 Metrics by plugin

From `documentation/plugins/*.md`; sampling periods as documented.

| need | plugin: metric (unit) | sampling |
|---|---|---|
| Power | IPMI `total_power`, `pX_power`, `pX_mem_power`, `pX_io_power`, `psX_input_power`, `fan_disk_power` (W, int) | 20 s per node |
| Power | Ganglia `GpuX_power_usage` (W), `GpuX_total_energy_consumption` (mJ) | ~20 s; **absent in 2020-07 and 2020-10, present in 2022-07** |
| Temperature | IPMI `ambient`, `pcie`, `pX_coreY_temp`, `pX_vdd_temp`, `dimmX_temp`, `gpuX_core/mem_temp` (°C) | 20 s |
| Temperature | Ganglia `GpuX_gpu_temp`, `GpuX_memory_temp` | ~20 s, when present |
| CPU utilization | Ganglia `cpu_user/system/idle/wio/nice/steal/aidle` (%), `load_one/five/fifteen` | 1 m 30 s |
| CPU utilization | Ganglia `cpu_speed` (MHz) | 1 m |
| CPU utilization | Slurm `cluster_cpu_util` (cluster-level only) | 5 s |
| GPU utilization | Ganglia `GpuX_gpu_utilization` (%), `GpuX_mem_copy_utilization` (%), `GpuX_fb_used` (MB), `GpuX_sm_clock`, throttle/violation counters | ~20 s; not in 2020-07 or 2020-10 |
| Memory utilization | Ganglia `mem_free/cached/buffers/shared`, `swap_free` (kB) | 40 s |
| Memory utilization | Ganglia `mem_total` | 1 m |
| Network | Ganglia `bytes_in/out` (bytes/s), `pkts_in/out` (packets/s) | "5 m or 40 s" |
| Network | Ganglia `GpuX_nvlink_bandwidth_total` | when present |
| Network | InfiniBand counters | not documented |
| Job context | `job_table` (one row per job: `nodes` string, submit/start/end, `run_time`, `num_nodes`, `num_cpus`, `tres_alloc_str`, partition/qos/user anonymized, …) | per job; 9–15 MB/month |
| Job context | Slurm `job_id` / `num_nodes` metrics; `s21.*` and `total_*` cluster aggregates | 5–10 s |
| Health | Nagios `state` per node and `description` (incl. `batchs::client::state`, `nagiosdrained` flag) | 15 min |

**Caveats.**
- Ganglia doc: "the sampling period of the metrics has high variability … **the reported values are an approximation**".
- Slurm doc: "work in progress and may have some inconsistencies".
- Raw Ganglia timestamps are irregular, e.g. 22:00:07. IPMI timestamps fall on 20 s marks, e.g. 21:59:40.
- The paper: all timestamps are truncated to the second.
- **BMC and Ganglia clock synchronization is not stated.** Phase 0 found nodes aligned to within ±1 15-min step on `ambient`.

**Node naming.**
- IPMI, Ganglia and Nagios: `node` column, string of the anonymized integer. Ganglia footers show IDs up to 987, and Nagios up to 999, i.e. IDs above 979. What they are is not stated.
- `job_table.nodes`: string list of the same integers.
- **Joining:** cast `node` to int, then join on (node, timestamp → 15-min window).

### 5.3 Proposed causal aggregation (20 s → 15-min grid)

**Grid convention (verified in `step1.py`).**
- `resample('15T', origin='start_day')` with pandas defaults (`closed='left'`, `label='left'`), applied per metric, node and month.
- A row labelled t aggregates raw samples in **[t, t+15 min)**, with UTC midnight-aligned origin; 15 min divides the day.
- So **row t is only known at t+15 min.** Treating it as available at t leaks 15 min of future data.

**Scheme.**
1. Decision times are τ_k = t_k + 15 min, the end of window k.
2. At τ_k, use the 15-min rows with labels ≤ t_k, together with raw samples with timestamp < τ_k.
3. Within window k, reproduce the published statistics exactly. Recompute avg = sum/len, population std, min and max on the same [t_k, t_k+15 min) bins (`origin='start_day'`, `closed='left'`), and check them against the 15-min file as a consistency test.
4. Add **sub-window, past-only** descriptors computed from the raw samples in the same window:
   - last-5-min mean minus first-5-min mean;
   - OLS slope;
   - max absolute 20 s step;
   - fraction of samples above the node's idle baseline;
   - sample count, as a data-quality flag.
5. Add multi-window context: trailing windows [τ_k − W, τ_k) for W ∈ {1 h, 6 h}, as exponentially or uniformly weighted means.
6. Job context at τ_k: only job-table fields knowable at τ_k.
   - Use the allocation and start time of the job running on the node.
   - Use elapsed run time, not total run time.
   - Do not use `end_time`, `run_time`, `job_state`, `derived_ec` or PM100 full-job power until the job has ended.
7. Irregular plugins (Ganglia):
   - Take the last value observed before τ_k (as-of join).
   - Add an age-of-last-sample feature.
   - Never interpolate across τ_k.
   - Counters (e.g. `GpuX_total_energy_consumption`) are differenced within the window.

### 5.4 Volume estimates

**Unit of acquisition.** The smallest unit is one metric-month for the whole system. With Range reads:
- one metric-month, or
- one metric-day (one row group).

**A per-rack download is not possible.** Node pruning needs 95% of the row groups (§5.1). "One rack-month of raw IPMI+Ganglia" therefore costs the same as one system-month of the chosen metrics.

**Example: 2020-07** (`raw_tar_metric_sizes_7588815_20-07.csv`):

| selection | volume |
|---|---|
| All IPMI (104 metrics) | 4.12 GB |
| All Ganglia (33 metrics) | 0.42 GB |
| `job_table` | 0.009 GB |
| A focused subset: 21 IPMI power/temperature metrics (node/PSU/CPU/memory/IO power, ambient, pcie, VRM, GPU core/memory temperatures) + 12 Ganglia metrics (cpu_*, load_one, mem_free/cached, bytes/pkts in/out, proc_run) | **1.21 GB/month** (1.02 + 0.19) |
| The same subset restricted to 7 days | about 0.28 GB |

**Later months are much larger**, mostly because of Ganglia GPU metrics (§5.5). 2022 monthly tars are 8–38 GB, versus 3.8–6.6 GB in the PM100 period.

### 5.5 2020-10 and 2022-07 indices

Index files: `raw_tar_index_*.csv/json`, `raw_tar_metric_sizes_*.csv`.

| month (record) | tar size | files | IPMI | Ganglia | job_table | slurm | other plugins |
|---|---|---|---|---|---|---|---|
| 20-07 (7588815) | 4.58 GB | 159 | 104 metrics, 4.12 GB | 33 metrics, 0.42 GB | 8.6 MB | 20 metrics, 21 MB | nagios 1 MB |
| 20-10 (7588815) | 5.39 GB | 160 | 104 metrics, 3.57 GB | 33 metrics (same set as 20-07), 1.79 GB | 14.9 MB | 20 metrics, 10 MB | nagios 1 MB, logics 1 metric |
| 22-07 (7590565) | 31.40 GB | 553 | 104 metrics, 4.25 GB | **177 metrics, 26.9 GB** (144 `Gpu0..3_*` metrics = 24.0 GB) | 12.7 MB | 34 metrics, 72 MB | logics 37, schneider 164, vertiv 25, weather 10 (≈ 0.15 GB together) |

**Findings.**
- **Ganglia GPU metrics are absent in 2020-07 and 2020-10** but present in 2022-07, under the names `Gpu0`–`Gpu3`.
  - So GPU utilization and GPU power **cannot be had for the PM100 period** (2020-05 to 2020-10). This rests on the 2 months indexed; the other 2020 months were not indexed.
  - Their first month is **not determined**. It would cost one header index (about 20–70 MB of Range reads) per month to check.
- **The growth of the 2022 tars is almost entirely Ganglia GPU data.** IPMI stays at about 3.6–4.3 GB/month.
- **Focused subset of §5.4 (21 IPMI + 12 Ganglia metrics):**

| month | IPMI | Ganglia | total |
|---|---|---|---|
| 20-07 | 1.02 GB | 0.19 GB | 1.21 GB |
| 20-10 | 0.92 GB | 0.81 GB | 1.73 GB |
| 22-07 | 1.22 GB | 1.35 GB | 2.57 GB |

  - Adding 12 GPU metrics in 22-07 (`gpu_utilization`, `power_usage`, `mem_copy_utilization` × 4 GPUs) costs +2.88 GB.
- **Per-month estimate for "one rack-month, IPMI + Ganglia, focused subset": ≈ 1.2–1.7 GB (2020) and ≈ 2.6 GB, or ≈ 5.5 GB with GPU metrics (2022).**
  - This is the same as one system-month, because node pruning is ineffective.
  - A rack-specific saving would require downloading and re-filtering. The whole-system file has to be fetched anyway.

## 6. What remains unverified

- The PM100 power definition: the PSU-input sum, ~20 s sampling and the sum over nodes are **inferred**, not documented here. The PM100 GitHub repo is unreachable.
- Why there are 122 more PM100 rows than the Zenodo description states.
- The ID mapping for racks other than 0 and 30. It should hold by construction, but it was not tested.
- Why some nodes are absent from the anomaly tarballs: rack 0: 0, 1, 12, 15; rack 30: 600, 605. Those nodes do run jobs in PM100.
- The memory units (`mem_req`/`mem_alloc`).
- What the anonymized partition and qos values mean.
- BMC and Ganglia clock synchronization. The 22:00 UTC row-group day boundary is only consistent with local-day extraction.
- Ganglia IDs above 979, and Nagios IDs up to 999.

## 7. Recommended next acquisitions

Ordered by value per byte.

1. **Raw `job_table` members for all 31 months.** Range-read only these members from each monthly tar, about 9 MB each in 2020, so roughly 0.3–0.5 GB in total.
   - This gives full job context (including the 70% of non-exclusive jobs that PM100 lacks) for the whole labelled period 2020-05 to 2022-09.
   - It must be checked against the anomaly IDs with `node_id_compat` (coverage part).
2. **Rack 22 tarball** (448 MB), as the second loaded rack, if a second rack is needed for cross-rack transfer.
3. **One pilot raw month for high-resolution work.** Choose 2020-07 (within PM100; rack 30 loaded) and fetch the focused subset of §5.4 (≈ 1.2 GB) by Range.
   - Alternatively, a 7-day subset (≈ 0.3 GB) first, to validate the causal aggregation against the published 15-min rows.
4. **Ganglia GPU metrics:** absent in 2020-07 and 2020-10 (and presumably in the whole PM100 period). Find their first month by indexing 2021 tar headers (≈ 20–70 MB each). They then cost ≈ 0.2–0.45 GB per GPU metric per month (22-07).
