# NSAD — M100 Phase 2 preparation: Rack 30 job-conditioned data, operating states, same-job cohorts and high-resolution candidates

## 0. Scope and status

**Status.** This phase is data preparation and a descriptive audit only.
- No GMM, NSAD detector, anomaly model or classifier was fitted.
- No detection metric was computed.
- Nothing was ranked by detection performance. Candidate periods (§5) are chosen by declared physical or metadata criteria only.
- Nothing was downloaded. Only local files from Phase 0 / 0B were used.
- §6 is a go/no-go check on an estimator (D12 of the Rack 0 plan), not an analysis of Rack 30's
  transitions, and it selects nothing.
- **No Rack 0 Phase 1 result was used to select or re-rank anything here.**

**What did not change:**
- Rack 0 Phase 1 files (`tests/m100/phase1`, `results/m100_phase1`, `doc/explorations/experiment_plan_m100_phase1.md`);
- `lambda3_detector/`, SMD files, production defaults;
- existing results.

**Files**

| kind | path |
|---|---|
| code | `tests/m100/phase2_prep/`: `common.py`, `build_observations.py`, `states.py`, `cohorts.py`, `candidates.py`, `retention_diag.py`, `test_phase2_prep.py` (9 tests pass) |
| run order | `PYTHONPATH=. python -m tests.m100.phase2_prep.{build_observations,states,cohorts,candidates,retention_diag}` (about 2 min in total) |
| results (small, committable, ≈ 0.8 MB) | `results/m100_phase2_prep/*.csv`, `*.json` |
| large derived tables | `results/m100_phase2_prep/cache/`, gitignored (`.gitignore` entry added), ≈ 150 MB |
| raw data | `M100/`, gitignored, unchanged |

**Inputs**
- `M100/anomaly_7541722/rack30/*.parquet`: 18 node files, 601–604 and 606–619.
- `M100/pm100_10127767/job_table.parquet` (PM100).
- `M100/raw_7588815_probe/20-07/job_table__job_info_marconi100.parquet`: the raw July-2020 job table from Phase 0B, used only as a cross-check.
- `results/m100_phase0b/raw_tar_metric_sizes_*.csv` and the parquet probe JSONs, used for the byte estimates.

**Conventions inherited from Phase 0 / 0B**
- **Time windows.** Window `[t, t+15 min)` is labelled `t`. A row is known only at τ = t + 15 min, and every "online-safe" column is defined at τ.
- **Nagios `value`.** 0 OK, 2 CRITICAL, 3 UNKNOWN, NA = no record. WARNING never occurs on rack 30.
- **Node IDs.** PM100 node IDs equal the anomaly-dataset IDs for rack 30 (Phase 0B, confirmed).

## 1. Basic Rack 30 data audit (analogous to Phase 0)

Outputs: `rack30_node_audit.csv` (per node) and `rack30_monthly_audit.csv`.

**Grid**
- 2020-03-09 11:45 to 2022-09-28 22:00 UTC, 89,610 windows per node, 18 nodes, 1,612,980 node-windows.
- Rows present: 1,452,323. Absent: 160,657.

**Long absences**
- Common to all nodes: 2020-04-04 to 05-02 (28 d) and 2021-03-30 (2.4–2.9 d).
- Nodes 603, 606, 610, 612, 613, 616, 618 and 619: absent from 2021-07-28 for 90 d. Node 615 has the same 11.6k-row deficit as these nodes.
- Node 615: absent 2020-09-30 (12.9 d), then **2020-10-13 to 2021-10-26 (379 d)**. It has only 49,291 rows.

**All-features-NaN rows**
- 110,847 in total (1,235–7,247 per node).
- Mostly in the 2021-03 monitoring outage: 44,115 rows that month. Also 2020-10 (12k) and 2020-12 (13k).

**Labels** (present rows)

| state | rows |
|---|---|
| OK | 1,276,749 |
| CRITICAL | 19,305 |
| UNKNOWN | 402 |
| NA | 155,867 |
| WARNING | 0 |

- 2020-03 and 2020-04 have no labels at all.
- The anomalous share of labelled rows is 0.9–2.3% per node. This is a single population, unlike rack 0's two populations.

**Power-state occupancy** (`total_power_avg`, Phase 0 bins)

| bin | share of windows per node |
|---|---|
| idle < 440 W | 8–16% |
| 440–1000 W | 73–80% |
| > 1000 W | 6–15% (node 618: 6.4%) |

**Power-off-like windows** (all 8 fans' window min < 100 RPM)
- 3,536 windows in total, 131–401 per node.
- They cluster in 2021-07 (902 windows), 2022-06 (451) and 2022-07 (1,379).

**Single fans**
- Windows in which *any* fan's window min is < 100 RPM are common: 145,647 in total, 1,835–17,305 per node (node 619: 17,305; node 614: 14,974).
- These are single-fan dips, not power-off. Their cause is not interpreted.

**CPU core sensors**
- Every node has 16 core-temperature sensors per socket, but **no core index is present on all 18 nodes**.
- Cross-node CPU temperature therefore uses per-socket means and min/max over cores (§2).

**Inlet temperature**
- The per-node idle inlet temperature rises with node ID: 12.8 °C (601) to 18.4 °C (619), Spearman 0.92 with ID.
- In the rack table a smaller ID is lower in the rack, so this is consistent with a vertical inlet gradient. That interpretation is not verified.

## 2. Job-conditioned observation dataset (task §4.1)

### 2.1 Tables

| table (cache/) | rows | key | content |
|---|---|---|---|
| `rack30_obs.parquet` | 1,612,980 | (node_id, window_start) on the **full grid** (absent rows kept) | IPMI observables, missingness, Nagios state, PM100 per-window summary, dominant-job attributes, online job context, July raw-job cross-check, physical power level |
| `rack30_job_window_long.parquet` | 191,634 | (node_id, window_start, job_id) | every PM100 job overlapping a node-window: overlap seconds and fraction, elapsed time at window end, start/end-in-window flags, job metadata as published |
| `rack30_jobs.parquet` | 21,894 | (job_id, node_id) | 15,572 PM100 jobs touching rack-30 node files; 42,454 PM100 node-hours |

`column_dictionary.csv` lists every column of the three tables with:
- dtype;
- availability class;
- `allowed_for_online_regime_selection`;
- role;
- description.

### 2.2 Availability classes

**(a) `a_online_safe`.** Known at τ = window end. This covers:
- all IPMI aggregates of the window;
- missingness;
- `job_overlap_fraction`;
- `job_elapsed_at_window_end_s`;
- start-in-window and end-in-window flags, since an end inside the window is in the past at τ;
- `job_end_if_known_at_window_end`, which is NaT while the job is still running;
- `time_since_last_job_end_s` and `time_since_last_job_start_s`;
- allocation metadata known at job start: `num_nodes_alloc`, the allocated-node list hash, `cores_alloc_on_node` (parsed from the published `cores_allocated`), `num_cores_*`, `num_gpus_*`, `mem_req` and `mem_alloc`, `time_limit`, `submit_time`, `qos` and `partition`.

**(b) `b_post_job_only_FORBIDDEN_online`.** Known only after the job ends. Forbidden for online regime selection. This covers:
- `job_end` and `dom_job_end`;
- `job_run_time_s`, `run_time` and the PM100 power-list lengths, which encode the duration;
- `job_final_state` / `job_state`;
- the full-job average PM100 power per node (node, CPU, memory).

**Labels.** `nagios_value` and `label_state` are flagged `LABEL (evaluation target; never a regime-selection input)`, with `allowed_for_online_regime_selection = False`.

**`job_info_coverage`** is a dataset-level flag derived from the PM100 extent, which is itself known only post hoc. It is metadata for analysis, not a quantity a live system would have.

### 2.3 Observables kept

| group | columns |
|---|---|
| Node power | `total_power_{avg,min,max}`; `psu_input_power_avg` = ps0 + ps1 input (the PM100 node-power definition, Phase 0B); ps0 and ps1 separately |
| CPU power | `cpu_power_avg` = p0 + p1 (also each socket, and `cpu_power_max` as an upper bound) |
| Memory and I/O power | `mem_power_avg` = p0 + p1 mem; `io_power_avg` |
| CPU temperature | per socket: mean over available cores of the window avg; min and max over cores of the window avg; min of window min; max of window max; number of sensors; `cpu_coretemp_mean_avg`; VRM (`pX_vdd_temp_avg`) |
| GPU temperature | GPUs 0, 1, 3 and 4 individually (core avg, core max, memory avg); `gpu_core_temp_mean_avg`; `gpu_core_temp_max_max`; `gpu_mem_temp_mean_avg` |
| Memory temperature | `dimm_temp_mean_avg`, `dimm_temp_max_max` |
| Inlet | `ambient_{avg,min,max}`; `pcie_avg` |
| Fans | all 8 fans' avg and min individually; mean, min and max across fans of avg; min and max across fans of min; `n_fans_min_below_100` |

**Not present and not fabricated.** None of the following is in the public data, so none appears:
- CPU or GPU utilization;
- per-node GPU allocation (PM100 gives only the job total `num_gpus_alloc`);
- per-node memory allocation.

**Memory fields.** `mem_req` and `mem_alloc` are kept as published, with no unit conversion. Their units are unverified.
- Example: one 8-node job has `mem_req` 475 and `mem_alloc` 3,800.
- This suggests that `mem_alloc` is a job total, but that is **not verified**.

### 2.4 Missingness and coverage states

**`row_state`**

| value | node-windows |
|---|---|
| `complete` | 1,337,324 |
| `row_absent` | 160,657 |
| `all_features_nan` | 110,847 |
| `key_feature_nan` | 4,152 |

`key_feature_nan` means that any of total, PSU, CPU or memory power, CPU, GPU or DIMM temperature, inlet, or fan mean is NaN.

**`label_state`**: OK / CRITICAL / UNKNOWN / NA / `row_absent`.

**`job_info_coverage`**

| value | node-windows | meaning |
|---|---|---|
| `job_info_unavailable` | 1,335,564 | Outside PM100: before 2020-05-05 16:00 and after 2020-10-13 04:45. **Not idle** |
| `pm100_left_censored` | 2,520 | First start + longest run time (34.8 h), up to 2020-05-07 02:44. Jobs that started before PM100 are missing |
| `pm100_start_gap` | 23,814 | Inside one of 9 system-wide gaps of ≥ 6 h with no PM100 job start (`obs_summary.json`). The longest are 2020-05-14 → 05-18 (110 h), 2020-08-01 → 08-04 (69 h) and 2020-08-08 → 08-11 (72 h). They coincide with monitoring outages: 10,871 of these windows are `monitoring_unavailable` |
| `pm100_covered` | 251,082 | covered |

**Multiple jobs per window.** Inside coverage, 169,297 node-windows have exactly 1 overlapping PM100 job and 8,729 have ≥ 2.
- The per-window summary keeps `n_jobs_listed`, `n_jobs_overlapping`, `max_job_overlap_fraction` and `sum_job_overlap_fraction`, plus the attributes of the dominant (largest-overlap) job.
- The long table keeps all jobs.
- 18 long rows are zero-length jobs (overlap 0).

### 2.5 "No PM100 job" does not mean idle (July 2020 cross-check)

PM100 contains only exclusive-node jobs. The raw July-2020 job table, which includes non-exclusive jobs, was joined for 2020-07-01 to 07-30.

| | complete node-windows |
|---|---|
| July windows | 50,564 |
| … with no PM100 job | 10,474 |
| … of which a raw (non-PM100) job overlaps | 3,128 (30%): 2,799 at 440–1000 W, 143 > 1 kW, 186 < 440 W |
| … with no job at all in the raw table | 7,346: **96% < 440 W** (7,080), 176 at 440–1000 W, 90 > 1 kW |

- With the full raw job table, "no job" is almost always physically idle.
- With PM100 alone it is not: inside the whole PM100 coverage, 72,390 complete windows have no PM100 job. Of these, 39,839 are < 440 W, 27,953 are at 440–1000 W and 4,598 are > 1 kW.

## 3. Operating-state taxonomy (task §4.2, descriptive feasibility)

Code: `states.py`. Outputs:
- `state_rules.csv`, `state_counts.csv`, `state_episode_durations.csv`, `state_by_coverage.csv`, `state_label_crosstab.csv`;
- `idle_reference_by_node.csv`;
- `job_start_response_profile.csv` and `job_end_recovery_profile.csv`;
- `cpu_gpu_identifiability*.csv`, `states_summary.json`;
- cache: `rack30_states.parquet`.

**Idle reference (descriptive, not causal)**
- Definition: the per-node median over complete windows inside PM100 coverage, with no PM100 job, < 440 W, and ≥ 6 h since the last PM100 job end.
- 726–1,283 windows per node.
- It uses the whole PM100 period. It is used only to *describe* excesses. It is not an online quantity.

### 3.1 Response profiles at job boundaries

Profiles are the median excess over the idle reference, computed from:
- 552 "clean" starts: job ≥ 1 h, no PM100 job in the 4 h before;
- 667 "clean" ends: no PM100 job in the 4 h after.

| offset k (windows) | start: ΔtotP / ΔCPU-T / ΔGPU-T / ΔDIMM-T | end: ΔtotP / ΔCPU-T / ΔGPU-T / ΔDIMM-T |
|---|---|---|
| −1 | 0 W / 0.4 / 0.5 / 0.3 °C | 256 W / 7.9 / 7.7 / 1.6 °C |
| 0 (boundary window) | 87 / 2.6 / 3.4 / 0.4 | 96 / 4.4 / 4.2 / 1.3 |
| +1 | 258 / 6.6 / 7.8 / 1.2 | **2 / 1.1 / 1.3 / 0.8** |
| +2 … +12 | 220–263 / 5.9–6.6 / 7.1–8.4 / 1.4–1.5 | 1.6–2.3 / 1.0–1.3 / 1.2–1.4 / 0.6–0.8 |
| +20 … +24 | – | 3.4–4.2 / 1.9 / 1.8–1.9 / 1.0 |

**Findings**
- At 15-min resolution, CPU and GPU temperatures follow power within one window, in both directions.
- After a job end, 86% of the CPU-temperature excess has gone by k = +1.
- A small residual excess of ≈ 1.2 °C (CPU and GPU) and 0.8 °C (DIMM) remains for ≥ 6 h.
  - It is not separable from the choice of idle reference.
  - It also rises after about 5 h, presumably because of other (non-PM100) work. That is not verified.
- DIMM temperature responds more slowly at start (it plateaus by k = +2).
- **Fans hardly respond to load.** The median fan excess is ≤ 1 RPM on a ≈ 4,530 RPM plateau (see the cooling candidates, §5.2).

### 3.2 Rules (priority order, `state_rules.csv`)

| # | state | rule (inputs) |
|---|---|---|
| 1 | monitoring_unavailable | `row_state` ∈ {row_absent, all_features_nan} |
| 2 | power_off | all 8 fans' window min < 100 RPM |
| 3 | job_info_unavailable | outside PM100 coverage (**not idle**) |
| 4 | job_start | a PM100 job on this node starts in the window (also covers short jobs that end in the same window) |
| 5 | job_completion | a PM100 job ends in the window and none starts |
| 6 | sustained_workload | one PM100 job covers ≥ 99% of the window |
| 7 | partial_job_overlap | 0 < overlap < 99% with no boundary. Diagnostic; it never occurs |
| 8 | post_job_thermal_recovery | no PM100 job, and the last PM100 end ≤ k_rec = 1 window before the window start. The fast-recovery horizon is the first k at which the median CPU and GPU excess ≤ 25% of the last in-job excess. It is derived from the whole period, so it is descriptive |
| 9 | idle | no PM100 job, beyond the horizon, `total_power_avg` < 440 W |
| 10 | unattributed_load_no_pm100_job | no PM100 job, beyond the horizon, ≥ 440 W |

### 3.3 Counts and durations

Episodes are maximal runs of one state on consecutive windows.

| state | node-h | share of PM100 coverage | episodes | median / p90 / max duration (h) | median totP (W) | median CPU-T / GPU-T excess (°C) |
|---|---|---|---|---|---|---|
| sustained_workload | 38,973 | 56.2% | 7,577 | 1.25 / 19.75 / 25.5 | 693 | 12.9 / 9.5 |
| idle | 10,876 | 15.7% | 3,933 | 1.0 / 8.0 / 45.5 | 400 | 0.1 / 0.1 |
| unattributed_load_no_pm100_job | 9,645 | 13.9% | 2,065 | 1.5 / 14.2 / 57 | 620 | 8.1 / 8.6 |
| job_start | 3,653 | 5.3% | 9,245 | 0.25 / 0.75 / 9.5 | 524 | 5.3 / 4.8 |
| monitoring_unavailable | 67,876 (16,465 inside coverage) | 5.6% | 3,649 | 0.25 / 9.25 / 9,089 | – | – |
| job_completion | 1,187 | 1.7% | 4,747 | 0.25 | 519 | 5.9 / 5.0 |
| post_job_thermal_recovery | 1,091 | 1.6% | 4,361 | 0.25 | 407 | 1.3 / 1.4 |
| power_off | 884 (64 inside coverage) | 0.1% | 382 | 0.5 / 6.5 / 26.5 | 419* | 2.5 / 2.5 |
| job_info_unavailable | 269,061 | – | 2,165 | – | 681 | 10.4 / 12.0 |

\* Power-off windows can contain the pre-off and post-on parts of the window; `total_power_avg` is the mean of the samples that exist.

**Cross-check with the July raw job table.** A non-PM100 job overlaps:
- 92% of `unattributed_load` windows;
- 2.7% of `idle` windows;
- 0% of `sustained_workload` windows.

So the `unattributed_load` state is mostly non-exclusive jobs, which PM100 omits.

**Identifiability of the boundary states from observables at 15 min**
- **Job start:** total power rises by > 100 W from k−1 to k+1 in only 34% of `job_start` windows (median +30 W).
  - Back-to-back jobs and low-power jobs dominate.
  - On clean starts the step is ≈ +260 W.
- **Job completion:** total power falls by more than 100 W in 59% of windows (median −138 W).
- So boundaries can be identified from **job metadata**. From the physical observables alone at 15-min resolution, they are only partly identifiable.
- **Post-job thermal recovery** lasts less than one window at this resolution. Its dynamics need the 20 s data (§5).

**State × Nagios label** (`state_label_crosstab.csv`; descriptive cross-tab only, not used for any choice):
- `power_off` windows: 3,015 of 3,536 are CRITICAL;
- `monitoring_unavailable`: mostly NA or row_absent;
- `sustained_workload`: 425 CRITICAL out of 155,893.

### 3.4 CPU-dominant / GPU-dominant / mixed

**Metadata**
- `num_gpus_alloc` (job total) is published. `num_gpus_alloc = 0` identifies jobs with no GPU, on all nodes.
- Per-node GPU counts and GPU utilization or power are **not available** for 2020. Ganglia GPU metrics are absent in 2020-07 and 2020-10 (Phase 0B).

**Observation.** Sustained-workload windows were tabulated by GPU temperature excess ≥ 5 °C and CPU power excess ≥ 60 W (declared thresholds):

| metadata | windows | GPU-T excess p10 / p50 / p90 (°C) | CPU-power excess p50 (W) | cpu+gpu active | gpu-only | cpu-only | neither |
|---|---|---|---|---|---|---|---|
| GPUs allocated | 136,476 | 3.1 / 10.8 / 24.0 | 71 | 63,194 | 48,268 | 8,682 | 16,332 |
| no GPUs allocated | 19,417 | 2.2 / 5.0 / 7.8 | 238 | 9,747 | 15 | 8,989 | 666 |

**Verdict: partly identifiable.**
- *CPU-only* is identifiable from metadata (`num_gpus_alloc = 0`).
- *GPU-dominant* (GPU allocated, GPU-T excess high, CPU power near idle) is distinguishable observationally in many windows.
- However, GPU temperature rises by about 5 °C even on nodes without GPU jobs, from CPU heat (p90 7.8 °C). So a temperature-only GPU-activity flag confounds CPU heating.
- A GPU allocated with no observable GPU heating (16,332 "neither" windows, plus 8,682 "cpu-only") cannot be separated from a GPU that is idle in the job.
- A robust CPU/GPU/mixed split needs GPU power or utilization, i.e. Ganglia `GpuX_*` from 2021–22, or IPMI 20 s data. **No such class is asserted here.**

## 4. Same-job node cohorts (task §4.3)

Code: `cohorts.py`. Outputs: `cohorts_rack30.csv` (one row per cohort), `cohorts_summary.json`, and cache `cohort_node_rack30.parquet`.

- **Cohorts.** 1,818 PM100 jobs ran on ≥ 2 rack-30 node files. 684 used 2 nodes, 378 used 3, 261 used 4, and 24 used all 18.
- **Co-running time.** PM100 jobs are exclusive, so all cohort nodes run the job over the same [start, end). The co-running time is the run time. Median 0.10 h; p90 3.0 h.
- **Common observation windows.** Windows fully covered by the job (≥ 99%) in which every cohort node has a `complete` row.
  - 471 cohorts have ≥ 1 fully covered window.
  - **257 have ≥ 4 common windows** (12,748 common node-hours).

Statistics below are for those 257 cohorts. Values are medians over windows of the between-node range or CV, summarised across cohorts as p10 / median / p90.

**Load balance (reported separately).** Same job ≠ equal work per node.

| indicator | p10 / median / p90 |
|---|---|
| CPU-power CV across nodes | 0.018 / 0.073 / 0.138 |
| PSU-power CV across nodes | 0.008 / 0.022 / 0.037 |
| Range of CPU power | 5.6 / 30 / 48 W |
| Range of PSU power | 14 / 46 / 86 W |
| Range of total power | 14 / 61 / 105 W |

32% of cohorts have a CPU-power CV > 0.1. CPU-only cohorts are less balanced than GPU cohorts (median CV 0.079 vs 0.044).

**Between-node physical differences**

| quantity | p10 / median / p90 |
|---|---|
| CPU temperature range | 1.1 / 4.0 / 8.2 °C |
| GPU temperature range | 0.5 / 2.0 / 5.4 °C |
| DIMM temperature range | 0.3 / 1.4 / 4.0 °C |
| Inlet range | 0.3 / 1.4 / 4.7 °C |
| Fan mean range | 13 / 65 / 375 RPM |

**Descriptive relational residual**
- Fit: per cohort, OLS `cpuT ~ 1 + cpuP + inletT`, pooled over common windows. Fitted for 205 cohorts with ≥ 24 rows. One fixed form; no selection; nothing scored.
- CPU-power slope: 0.02 / 0.11 / 0.18 °C/W.
- The between-node range of node-mean residuals is **0.08 / 1.07 / 2.84 °C**, against a raw node-mean CPU-T range of 1.1 / 4.4 / 8.4 °C.
- So power and inlet account for most of the raw spread. A residual node offset of about 1 °C remains typical.

**Response after start / recovery after end** (between-node range of the per-node step; offsets relative to the boundary window)

| step | ΔtotP | ΔCPU-T | ΔGPU-T | ΔDIMM-T | cohorts |
|---|---|---|---|---|---|
| start, k+1 vs k−1 | 9 / 28 / 85 W | 0.7 / 1.9 / 4.7 °C | 0.2 / 1.1 / 4.1 °C | 0.1 / 0.4 / 1.5 °C | 110 |
| end, k+1 vs k−1 | 7 / 33 / 74 W | 0.5 / 1.8 / 4.6 °C | 0.3 / 0.9 / 2.5 °C | 0.1 / 0.3 / 1.2 °C | 138 |
| end, k+4 vs k−1 | 9 / 37 / 106 W | 0.5 / 1.8 / 4.5 °C | 0.3 / 1.1 / 3.6 °C | 0.1 / 0.4 / 1.3 °C | 106 |

Caveats:
- At 15-min resolution these steps mix the response dynamics with differences in load level.
- Between-node response *dynamics* are not resolvable here. They are a high-resolution target (§5).

## 5. High-resolution candidate periods (task §6; desk study; nothing downloaded)

Code: `candidates.py`. Outputs:
- `high_res_candidates.csv`: 28 candidates, each with UTC range, nodes, evidence, IPMI and Ganglia metric lists, row-group local days, months, estimated MB and size basis;
- `high_res_candidates_summary.json`.

### 5.1 Byte model

**Sources:** `raw_tar_metric_sizes_{20-07,20-10,22-07}.csv` and the parquet probes.

**Unit of acquisition**
- One member per metric-month for the whole system. **Node pruning is ineffective** (95% of row groups for IDs 600–619), so a "rack-30 day" costs the same as a system day.

**IPMI**
- Row groups are per "local day" [D−1 22:00, D 22:00) UTC (observed for 20-07).
- Metric-day bytes are estimated as month bytes / (26/31 × days in month).
- 26 is the number of distinct row-group days measured for `total_power` 20-07; it is the only measured case.

**Ganglia**
- The first five row groups of `cpu_user` 20-07 each span many days, so **day pruning is not established**. A whole metric-month is counted.
- Ganglia therefore dominates the cost of short candidates.

**Month sizes**
- Taken from the nearest indexed month: 20-07 for 2020-03..08, 20-10 for 2020-09..2021-12, 22-07 for 2022.
- Every other month is an **estimate** and first needs a tar-header index. The estimated index cost for the months touched is ≈ 286 MB. The 2021 per-tar index cost of 40 MB is an assumption.

**CPU core temperatures**
- No core index is common to all nodes. A greedy subset gives every rack-30 node ≥ 2 sensors per socket: `p0_core{4,5,12,13}_temp` and `p1_core{0,1,6,7}_temp` (8 metrics).

### 5.2 Candidates (selection rules declared; never by detection results)

| id | UTC range | nodes | category and evidence | months | est. MB (IPMI + Ganglia) |
|---|---|---|---|---|---|
| same_00…05 | 2020-05-19 … 2020-09-21 (6 jobs, ±2 h) | 15–18 | **Same-job start/end.** PM100 jobs with ≥ 4 rack-30 nodes, ≥ 1 h, ≥ 4 common windows, start and end steps on ≥ 75% of nodes; sorted by node count. E.g. job 3925651: 18 nodes, 14.6 h, 160 GPUs, end-step CPU-T range 12.6 °C. Job 2617673: 15 nodes, 24 h, CPU-only | 20-05, 20-06, 20-09 | 145–550 each |
| sust_06…10 | 2020-05-29 … 06-01; 2020-06-29 … 07-01; 2020-11-07 … 11-09; 2021-08-05 … 08-09 | 9–17 | **Sustained high load.** `total_power_avg` > 1 kW for ≥ 6 h (rack-level union; top by node-hours: 3 in PM100, 2 outside). 410 such episodes, 66 in the PM100 period | 20-05..07, 20-11, 21-08 | 175–380 each |
| cool_11…15 | 2020-10-01 … 10-05; 2020-08-12 … 08-18; 2021-05-28 … 06-25 | 7–17 | **Cooling-state change.** `fan_mean_avg` ≥ 4,800 RPM for ≥ 1 h against a ≈ 4,530 RPM plateau. 1,093 rack episodes, 288 in PM100. The 2021-06 episodes have median inlet 25.6–26 °C (inlet-driven); the 2020-08 episodes are at ≈ 18 °C inlet | 20-08, 20-10, 21-05, 21-06 | 170–995 each |
| betw_16…20 | 2020-06-02 … 06-05; 2020-08-06 … 08-07; 2020-09-07 | 6–14 | **Between-node response differences.** Cohorts with ≥ 8 common windows and balanced CPU power (CV ≤ 0.05); sorted by node-mean residual range (3.8–5.4 °C). Inlet ranges of 2.9–7.5 °C are listed with each | 20-06, 20-08, 20-09 | 155–525 each |
| powe_21…26 | 2020-06-11 (11 nodes, rack-wide, within a PM100 start gap); 2020-03-11 (16 nodes); node-local 2020-09-30 (608, 609), 2020-06-15 (615, 619), 2021-07-12 (609, 24.5 h), 2021-07-19 (602, 26.5 h) | 1–16 | **Power-off and recovery.** All fans' min < 100 RPM. 382 node episodes, grouped into 62 (15 rack-wide with ≥ 10 nodes, 37 node-local). Window: −2 h to +4 h after power-on. Metrics include fans, PSU in/out, VRM, and Ganglia `boottime` | 20-03, 20-06, 20-09, 21-07 | 83–278 each |
| cloc_27 | 2020-07-06 22:00 → 07-13 22:00 (7 local days), all 18 nodes | 18 | **Clock-sync pilot** (§5.3). IPMI power (5 metrics) + Ganglia `cpu_user`, `cpu_idle`, `load_one`. Sizes are measured (20-07 index) | 20-07 | 140 |

**Combined, deduplicated** (all 28 candidates):
- IPMI ≈ 3.4 GB;
- Ganglia ≈ 2.0 GB;
- tar-header indexes for 10 un-indexed months ≈ 0.29 GB.

Deduplicated costs of possible first steps (computed with the same byte model):

| subset | IPMI | Ganglia | total |
|---|---|---|---|
| all six same-job candidates | 0.36 GB | 0.70 GB | ≈ 1.06 GB |
| the five same-job candidates in 20-05 / 20-06 (without same_03, 20-09) | 0.29 GB | 0.22 GB | ≈ 0.51 GB |
| clock-sync pilot | 0.09 GB | 0.05 GB | 0.14 GB |

- The five 20-05 / 20-06 same-job candidates plus the clock-sync pilot cost ≈ 0.65 GB, plus the 20-05 and 20-06 tar indexes (≈ 42 MB).
- Ganglia whole-month members dominate. If day pruning of Ganglia turned out to work, that cost would drop substantially. This is unverified.

Per-metric needs, by category:

| category | IPMI | Ganglia |
|---|---|---|
| same-job / between-node | `total_power`, `ps0/1_input_power`, `p0/1_power`, `p0/1_mem_power`, `gpu{0,1,3,4}_core_temp`, 8 core temps, `ambient` (+`pcie`, fans for between-node) | `cpu_user`, `cpu_idle`, `load_one`, `mem_free`, `bytes_in/out` |
| sustained load | power, GPU and core temps, 8 fans, `ambient` | `cpu_user`, `load_one` |
| cooling | 8 fans, `ambient`, `pcie`, power, GPU and core temps | `cpu_user`, `load_one` |
| power-off | 8 fans, `total_power`, `ps0/1_input_power`, `ps0/1_output_volta`, `ambient`, `p0/1_vdd_temp`, `p0/1_power`, GPU temps | `boottime`, `load_one`, `cpu_idle` |

### 5.3 Plan (not executed): BMC (IPMI) vs Ganglia clock synchronisation

**Goal.** Estimate the offset and jitter between IPMI (BMC, 20 s) timestamps and Ganglia (host, irregular, ~90 s for `cpu_*`) timestamps, using PM100/Slurm job starts as a third reference.

1. **Data.** Candidate `cloc_27`: 7 local days of 2020-07, an indexed month with measured sizes, ≈ 140 MB.
   - IPMI: `total_power`, `p0/p1_power`, `ps0/ps1_input_power`.
   - Ganglia: `cpu_user`, `cpu_idle`, `load_one`.
   - The members are system-wide, so events from all racks can be used for statistics. Rack 30 is reported separately.
2. **Events.** PM100 job starts (and ends) on nodes that were quiet before the event: no PM100 or raw job in the previous 30 min, IPMI power < 440 W, Ganglia `cpu_idle` > 95%. Keep events with an IPMI step of ≥ +150 W.
   - The step thresholds are declared in advance.
   - The raw July job table gives non-exclusive jobs too, which helps confirm quiet periods.
3. **Step times.**
   - IPMI: least-squares change point of a two-level step on ±10 min around the Slurm start, at 20 s resolution.
   - Ganglia: `cpu_user` crossing 50% of its step. Because sampling is irregular, record an interval [last sample below, first sample above] (interval-censored).
   - Slurm: `start_time`, truncated to the second.
4. **Lags.** Compute three lags: Δ_GI = t_G − t_I, Δ_IS = t_I − t_Slurm and Δ_GS = t_G − t_Slurm.
   - Summarise per node and pooled (median, IQR, interval-censored bounds).
   - Check for drift with a lag-vs-day regression.
   - Complement with a cross-correlation of 20 s-resampled IPMI power against Ganglia `cpu_user`, using an as-of join with no interpolation across samples. Use lags −10..+10 min per node-day and take the argmax distribution.
5. **Time-zone check.** Clusters near ±3,600 s or ±7,200 s would point to a CET/CEST mis-assignment. The 22:00 UTC row-group boundary suggests local-day extraction.
   - Repeat on a winter week, e.g. 20-11 or 20-12, with the UTC+1 hypothesis.
   - That needs those months' indexes, about 21 MB each.
6. **Consistency with the 15-min set.** Recompute the 15-min aggregates of `total_power` from the raw IPMI with `origin='start_day'` and `closed='left'`. Compare them with the published rack-30 rows. This validates the bin alignment of the anomaly dataset itself.
7. **Decision rule** (declared in advance, not tuned on labels):
   - if |median Δ_GI| < 30 s and IQR < 90 s, treat the sources as synchronous at Ganglia resolution;
   - otherwise apply a per-node constant offset estimated on this pilot week, and re-check it on a second, disjoint week.
   - No anomaly label or detector output is involved.

## 6. The successor-retention diagnostic D12 requires before any transition structure is read

Added after Rack 0 Phase 1 found the estimator defect recorded as **D12** of the Phase 1 plan. The
net transition flux published in §13.6/§13.7 of the Rack 0 results is
\(J_{ab} = \pi_a T_{ab} - \pi_b T_{ba}\) with \(\pi\) formed over every present frame while
\(T = C/C.\mathrm{sum}(1)\) is conditioned on having a valid successor at the lag. Those are two
different populations wherever frames are missing, and with

$$r = \frac{occ_a/tot_a}{occ_b/tot_b}$$

(\(occ\) = frames of the state, \(tot\) = those with a valid successor) the published direction is
reversed exactly when \((C_{ab}-C_{ba})(r\,C_{ab}-C_{ba}) < 0$. D12 required that **Rack 30 be
checked against this diagnostic before its transition structure is read**, and that a large
state-dependent bias be answered with a censoring model rather than with either estimator form.

`tests/m100/phase2_prep/retention_diag.py` answers it from the tables this phase already has. It
fits nothing, selects nothing and reads no Rack 0 Phase 1 result, so no Phase 1 finding can
influence what Rack 30 looks at. A frame is **scorable** if it is on its node's 15-min grid,
present in `rack30_states.parquet`, and not `monitoring_unavailable` — that state has no thermal or
power features at all, so no pass could score it and no transition out of it could be counted.
`job_info_unavailable` *is* scorable: the job table is silent, the monitoring is not.
Of 1,612,980 window-rows, **1,341,476 (83.17 %) are scorable** over all 18 nodes.

**Per-state successor retention, pooled over the 18 nodes.**

| state | 15 min | 30 min | 1 h | 3 h | 6 h | 12 h |
|---|---|---|---|---|---|---|
| `job_info_unavailable` | 0.9982 | 0.9976 | 0.9968 | 0.9945 | 0.9915 | 0.9861 |
| `job_start` | 0.9965 | 0.9953 | 0.9964 | 0.9897 | 0.9862 | 0.9780 |
| `post_job_thermal_recovery` | 0.9959 | 0.9936 | 0.9908 | 0.9888 | 0.9817 | 0.9631 |
| `sustained_workload` | 0.9945 | 0.9937 | 0.9926 | 0.9908 | 0.9878 | 0.9807 |
| `job_completion` | 0.9928 | 0.9935 | 0.9890 | 0.9876 | 0.9834 | 0.9629 |
| `idle` | 0.9924 | 0.9914 | 0.9885 | 0.9799 | 0.9668 | 0.9601 |
| `unattributed_load_no_pm100_job` | 0.9908 | 0.9889 | 0.9875 | 0.9805 | 0.9716 | 0.9577 |
| **`power_off`** | **0.9774** | **0.9562** | **0.9417** | **0.9310** | 0.9516 | 0.9502 |

Across nodes at 15 min the spread is narrow for every state (`job_info_unavailable` 0.9981–0.9995,
`sustained_workload` 0.9932–0.9963, `idle` 0.9863–0.9960) and widest for `power_off`
(0.9640–0.9903). `power_off` being the worst retention is the one result here that needs no
explanation: a node that is powered off stops reporting, so its successor frame is the one most
likely to be a hole.

**The implied bias.** Pooled over nodes, the factor \(r\) between any two states stays inside

| lag | 15 min | 30 min | 1 h | 3 h | 6 h | 12 h |
|---|---|---|---|---|---|---|
| \(r\) range | 0.979–1.018 | 0.959–1.039 | 0.945–1.054 | 0.936–1.064 | 0.960–1.038 | 0.964–1.032 |

so **the largest distortion anywhere is 6.4 %**, at the 3 h lag, and the worst pair at almost every
lag is `job_info_unavailable` against `power_off` — the most-retained state against the least. Since
a reversal requires \(C_{ba}\) to lie strictly between \(C_{ab}\) and \(r\,C_{ab}\), only pairs
**within about 6 % of equality** can have their direction decided by the choice of estimator. That
is the same situation Rack 0 was in, and the conclusion is the same:

> **Rack 30's missingness is only weakly state-dependent. A censoring model is not required.** The
> exit-eligible form \(\pi_a = tot_a/\Sigma tot\), under which the flux reduces identically to
> \((C - C^{\!\top})/C.\mathrm{sum}()\), is the form to use, and any state pair whose counts are
> within ~6 % of equality is to be reported as estimator-dependent rather than given a direction.

**Three limits on that answer, all of which matter.**

1. **These are operating states, not scorer firing patterns.** The diagnostic transfers because the
   estimator's bias depends only on which frames have a successor, which is a property of the grid.
   But the actual NSAD state retention could differ from this if firing were to correlate with
   monitoring gaps, and **this diagnostic must be re-run on the real scorer states once they
   exist**. What it establishes now is that the *grid* carries no large state-dependent hole
   structure — which is the part that could have ruled the transition analysis out in advance.
2. **It is not a claim that missingness is state-independent in general**, only that it is weakly
   so *in this record*. The 16.83 % of rows that are `monitoring_unavailable` are not random: §1
   leaves unexplained why node 615 is absent for 379 days and why 8 nodes are absent for 90 days
   from 2021-07-28. A hole structure that correlates with something physical would still satisfy
   this diagnostic as long as it does not concentrate in one state.
3. **It selects nothing.** No candidate period, node or cohort is chosen or re-ranked by it, and no
   Phase 1 result entered it. It is a go/no-go check on an estimator, run before the analysis it
   guards, and the answer is go.

**Outputs.** `rack30_state_retention.csv` (864 rows: 18 nodes × 8 states × 6 lags),
`rack30_state_retention_pooled.csv` (48), `rack30_flux_bias_pairs.csv` (168 ordered-pair rows).
Two tests added (`test_phase2_prep.py`, now 9): the reciprocal-\(r\) and reversal-window algebra as
pure logic, and the shape invariants of the output.

## 7. What remains unverified

- **PM100 power definition.** PSU-input sum, ~20 s, summed over nodes: inferred in Phase 0B.
  - Full-job per-node averages here are the job mean / `num_nodes_alloc`. They are exact only for single-node jobs (`job_power_exact_per_node`).
- **Memory units** of `mem_req` and `mem_alloc`, and whether `mem_alloc` is a job total.
- **Per-node GPU allocation.** Not published; only job totals are used.
- **Why** nodes 600 and 605 are absent from the rack-30 tarball, why node 615 is absent for 379 days, and why 8 nodes are absent for 90 days from 2021-07-28.
- **PM100 start gaps** of ≥ 6 h (9 gaps): system outage or PM100 extraction gap? They coincide with monitoring outages, but this is not verified.
- **Non-exclusive jobs** are covered only for July 2020 (the raw job table). Elsewhere, `unattributed_load_no_pm100_job` is an inference supported by the July cross-check (92%), not a verified attribution.
- **The idle reference and the recovery horizon** use the whole PM100 period. They are descriptive, not causal or online quantities. The residual ≈ 1.2 °C post-job plateau is not separable from the reference choice.
- **The physical cause** of the per-node inlet gradient (vertical position?), of single-fan dips below 100 RPM (up to 17k windows on node 619), and of fan ramps (inlet- or load-driven).
- **High-resolution byte estimates** for months other than 20-07, 20-10 and 22-07. Also unverified: IPMI per-day row groups outside 20-07 `total_power`; whether Ganglia could be day-pruned in other months; the 2021 tar-index cost.
- **BMC/Ganglia clock synchronisation** (plan only, §5.3).
- **Hardware model numbers**, and the meaning of the anonymized partition and qos values.
