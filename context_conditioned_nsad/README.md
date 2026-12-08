# `context_conditioned_nsad` — Command-Conditioned Normal Structure Layer for NSAD V5.2.1

Isolated experimental layer (`exp/carbon-context-conditioned-nsad`) integrating the known-operating-condition conditioning principles of [`phase2_embedded/`](../phase2_embedded/README.md) as an **external reference management & causal command-context orchestrator** atop the officially frozen **NSAD V5.2.1** ([`lambda3_detector/`](../lambda3_detector/README.md) @ tag `v5.2.1` / `24d47b3`).

- **Zero Core Modification**: Every mathematical operator, threshold formula, and operational contract inside [`lambda3_detector/`](../lambda3_detector/) and [`phase2_embedded/`](../phase2_embedded/) remains 100% byte-identical to `origin/main` (enforced by [`test_frozen_v521_core_is_completely_untouched`](tests/test_stage0_causal_schema.py)).
- **Server Production Validation**: Evaluated on **Alibaba Cluster Trace v2018** (`4,034` colocated production servers over 8 days; `246.9M` telemetry rows, `14.3M` batch tasks, `>1.3B` batch instances) and auxiliary **Alibaba Cluster Trace v2017** (`1,313` servers with `server_event.csv` hardware/software `softerror` fault records).

---

## 1. Phase 2 (`phase2_embedded`) to Context-Conditioned NSAD V5.2.1 Design Correspondence

| Phase 2 Principle (`phase2_embedded/`) | Embedded Realization (NIST UR5 / Ferrara Gearbox) | Server Cluster Realization (`context_conditioned_nsad` × NSAD V5.2.1) |
|---|---|---|
| **Known commands are discrete identifiers, not features to re-cluster** (`phase2/tags.py`) | `Tag(waypoint, speed, payload)` selects baseline key directly without feeding 30 command channels into GMM | Causal scheduling/placement tag `c_t` (`container_cpu_request_band × batch_plan_cpu_tier` / `DAG_stage`) selects `PerContextNormalModel` without mixing commands into sensor vector `x_t` |
| **Simultaneous multi-factor operating condition** (`phase2/tags.py`) | `WP × speed × payload` needed jointly (`current` driven by payload, `position_gap` driven by speed) | Joint colocation context `c_t = (Sigma online container reservation) × (Fuxi active batch planned load)` |
| **Relative channel scale floor against constant-channel blowup** (`phase2/baseline.py` `SCALE_FLOOR_RATIO = 0.05`) | `floor = max(0.05 * global_scale, 1e-6 * level, 1e-9)` prevents zero-MAD temperature channel from exploding `z` to `2.5e11` | Context residual scaling `sd_c = max(std(Z_ref[I_c]), 0.05)` relative to global standardized channel scale prevents quiet-context channels from diverging |
| **Unseen / thin operating point refusal (`HOLD`, never normal)** (`phase2/baseline.py` `min_samples`, `deviation() -> None`) | Uncalibrated tag returns `None` (`skipped=True`, `fired=False`), never asserting health | Tags with `N_ref(c) < min_context_ref_frames` (`200`) emit `CONTEXT_UNSEEN_OR_THIN_HOLD` (`hold_mask=True`, `normal_confirmed_mask=False`) |
| **Command-response structure without naive servo subtraction** (`phase2/series.py`) | Servo actuators allow `v_act - v_cmd`, whereas current/temperature evaluate `p_N(x | tag)` | Server `plan_cpu` / `cpu_request` are scheduler capacity envelopes, not servo setpoints; evaluates `p_N(x_t | c_t)`, step/settling envelopes `(event, dt, c_t)`, and intra-context coupling `R_c` |
| **Non-integrated per-observer attribution** (`phase2/series.py`) | Keeps `current`, `control_current`, `velocity_gap`, `position_gap` separate to identify fault mechanism | Preserves all 6 Gate-1 observers (`jump`, `gradual`, `drift`, `recon`, `kernel`, `struct`), `unknown_mask`, Gate-2 `SpatialMomentDiagnosis` (`location`, `variance`, `coupling`, `temporal`), `TwoStageOrthoCUSUM` (`1^perp`), and `frozen_cumulative_ledger` |
| **Persistence / transient echo governance** (`phase2/detect.py` `apply_persistence`) | `k`-consecutive persistence suppresses single-point boundary noise without crossing session boundaries | V5.2.1 `StatefulEpisodeLifecycleManager` causal hold (`spike_hold_frames=2`, `echo_hold_frames=8`) + `CausalRegimeRingBuffer` (`ring_saddle_frames=2`) + ticket coalescing |
| **Dispersion reduction reporting (`VRR` vs `SDR`)** (`experiments/run_planetary.py`) | `run_planetary.py` L128 computed `1 - sd_cond/sd_uncond = 0.7875` (`SDR`) while labeling it variance reduction (`VRR = 0.9548`) | [`metrics.py`](metrics.py) computes and reports **both** `VRR = 1 - Var_w / Var_t` and `SDR = 1 - SD_w / SD_t` side-by-side everywhere |

---

## 2. Controlled Experimental Arms & State-Inheritance Rules

### 2.1 Four Controlled Arms (`M0`, `M1`, `M2`, `M3`)
- **`M0` (`M0_uncond_K1`)**: Unconditioned single-regime (`K = 1`) frozen `NSADStreamingEngine`.
- **`M1` (`M1_uncond_Kauto`)**: Unconditioned unsupervised BIC-selected GMM (`K = 'auto'`) frozen `NSADStreamingEngine`.
- **`M2` (`M2_context_K1`)**: Known causal command tag `c_t` conditioning + single normal reference (`K = 1`) per supported tag.
- **`M3` (`M3_context_Kauto`)**: Known causal command tag `c_t` conditioning + unsupervised BIC-selected GMM (`K = 'auto'`) within each supported tag.

**Exact Single-Context Reduction Theorem**: When `c_t == 'ALL'` is constant across the stream, `M2` reduces identically to `M0` and `M3` reduces identically to `M1` to IEEE-754 precision (`1e-12`, verified in [`test_context_engine_invariants.py`](tests/test_context_engine_invariants.py)).

### 2.2 State-Inheritance & Non-Erasure Across Context Switches (`c_{t-1} -> c_t`)
1. **Gate 1 1024-Frame Ring & `Gradual` Trend Deques**: Inherited continuously in floor-protected context-residual coordinates $\boldsymbol{\varepsilon}_t = (\mathbf{z}_t - \boldsymbol{\mu}_{c_t}) / \tilde{\boldsymbol{\sigma}}_{c_t}$.
2. **`StatefulTwoStageCUSUM` & `frozen_cumulative_ledger`**: Inherited continuously in shared standardized sensor coordinates $\mathbf{z}_t$ so $\mathbf{P}_{\mathbf{1}^\perp}$ retains exact common-mode invariance and `frozen_cumulative_ledger` remains strictly monotonic across switches and `HOLD` spans (zero reset, zero history erasure).
3. **`CausalRegimeRingBuffer` (`SpatialMomentDiagnosis`)**: Indexed by composite regime $r_t = \mathrm{offset}(c_t) + k_t$, preserving pure per-`(context, subregime)` background pools and checking exact global frame adjacency (`t_idx[m+1] - t_idx[m] == 1`) for lag-1 dynamics.
4. **Episode & Notification Lifecycle**: Open episodes, causal hold windows, and coalescing tickets span context switches without fragmentation.

---

## 3. Package Layout & Reproduction Commands

```text
context_conditioned_nsad/
├── causal_schema.py          # Stage 0 causal column registry & -1/101 sentinel -> NaN sanitizer
├── alibaba_adapter.py        # Strictly causal LOCF container + active-batch interval stream builder
├── engine.py                 # External ContextConditionedNSADEngine wrapping frozen NSAD V5.2.1
├── metrics.py                # Explicit VRR vs. SDR dispersion reduction metrics
├── response_analysis.py      # Stage 2 command step/settling envelopes, coupling R_c & observer attribution
├── experiments/
│   ├── stage0_*.py / *.c     # Stage 0 full-table streaming auditors, cohort lock & manifest builder
│   ├── run_comparative_evaluation.py  # Stage 1-3 M0..M3 runner (--cohort exploratory | confirmation)
│   ├── run_v2017_fault_evaluation.py  # Auxiliary v2017 server_event.csv real-fault & peer FAR runner
│   └── generate_figures.py   # Stage 0-3 figure generator -> doc/figures/alibaba_context/
└── tests/
    ├── test_stage0_causal_schema.py
    ├── test_alibaba_adapter_causality.py
    └── test_context_engine_invariants.py
```

### Running Regression & Invariant Tests
```bash
PYTHONPATH=. pytest context_conditioned_nsad/tests/ -v
```

### Reproducing Stages 0–3 End-to-End (with `ALIBABA/` data staged)
```bash
# 1. Stage 0 audits & manifest consolidation
python3 context_conditioned_nsad/experiments/stage0_audit_meta_tables.py
tar -I igzip -xO -f ALIBABA/v2018/batch_task.tar.gz | python3 context_conditioned_nsad/experiments/stage0_audit_batch_task.py
python3 context_conditioned_nsad/experiments/stage0_select_cohort.py
python3 context_conditioned_nsad/experiments/stage0_cohort_join_and_context_audit.py
python3 context_conditioned_nsad/experiments/stage0_build_dataset_manifest.py

# 2. Exploratory Pilot (12 exploratory machines ONLY — locks C5_phase_x_batch_tier before confirmation)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  python3 context_conditioned_nsad/experiments/run_exploratory_schema_selection.py

# 3. Independent Confirmation (36 held-out v2018 machines + Stage 2 probes + v2017 real-fault benchmark)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  python3 context_conditioned_nsad/experiments/run_comparative_evaluation.py \
  --cohort confirmation --tag-schema C5_phase_x_batch_tier \
  --out-json results/alibaba_context/v2018_confirmation_summary.json
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  python3 context_conditioned_nsad/experiments/run_stage2_response_sensitivity.py \
  --tag-schema C5_phase_x_batch_tier
PYTHONPATH=. python3 context_conditioned_nsad/experiments/run_v2017_fault_evaluation.py
PYTHONPATH=. python3 context_conditioned_nsad/experiments/generate_figures.py
```
