# NSAD additional research task — Adaptive Two-Stage Gate Architecture: asset inventory, mathematical classification, architecture candidates and minimal verification plan

## 0. Status and scope

**This is a registered future exploration task, not work in progress.** Rack 30 Phase 2 has
priority and is unaffected by this document. Nothing here changes the current experiment plans, the
frozen engine (`tests/smd/nsad_wrapper.FROZEN_CONFIG`) or any production default. **No two-stage
gate is implemented**, no detector is fitted, and no detection metric is computed.

What this document does, and all it does, is the §7 deliverable of the task: an inventory of what
already exists in the repository, a mathematical classification of what those assets measure, the
architecture candidates, a feasibility statement, and a minimal verification plan.

**Not mixed with Rack 30 Phase 2 verification.** No Rack 30 result is used here, and nothing here
feeds Rack 30 target selection.

**Two claims are verified numerically in §3.2 and §3.3** against the shipped implementations, at
machine precision, and pinned by `tests/core/test_gate2_candidate_identities.py` (9 tests, 4 of them for this section). Those
tests characterise existing modules; they implement no gate. Everything else in §3 is a reading of
the code and is marked as such.

**Not claimed:** that two-stage gating improves FP or FN. §6 treats that as the hypothesis under
test, not as a premise.

## 1. The idea, and what distinguishes it from what is already here

- **Gate 1** is not a decision device. It is a high-sensitivity always-on observer whose job is to
  *request* precise diagnosis.
- **Gate 2** analyses a deviation candidate by a **different mathematical observation principle**,
  not by a second threshold on the same score.

The aims to be met together: higher primary sensitivity; fewer operational false positives; fewer
misses; a detailed description of *what* deviated; adaptive allocation of compute; and an
explainable diagnostic basis.

**Three constructions already in the repository that this is *not*.** Naming them matters, because
each is a plausible misreading of the task:

| existing | what it is | why it is not this task |
|---|---|---|
| `RegimeAwareDetector` + `combined_tau` (`lambda3_detector/regime/regime_detector.py`, used by the frozen engine) | six scorers, per-regime thresholds, combined score `max_s(raw_s/thr_s[k])/tau[k]` | one stage. A scorer reaching ratio 1 *is* the alarm; there is no second principle and no second budget |
| `Lambda3DualDetector` (`lambda3_detector/detector_dual.py`, 149 lines) | **parallel** acute/chronic two-track: sparse-path jump+hybrid vs full-path structural+kernel+drift, fused by `max(z_acute, z_chronic)` | both tracks run on **every** frame and are fused into one score. It is a *second principle*, which is the valuable half — but it is not *staged*, so it buys no compute adaptivity and emits no diagnosis |
| `ScoreIntegrator` (`lambda3_detector/scorers/score_integrator.py`) | weighted combination of component scores | combination, not escalation. And its weight optimiser is supervised (§2.3) |
| `Lambda3ZeroShotDetector` (`lambda3_detector/detector.py`, 630 lines) | the full batch pipeline: inverse problem → scorers → event-space projection → `explain_anomaly` (§2.1b) | it is **batch**, not triggered, and it is the *whole* analysis rather than a stage. It is the richest Gate 2 candidate body, and the closest thing here to the explainability requirement |

`Lambda3DualDetector` is therefore the closest existing asset and the natural **starting point for
Gate 2's principle**, provided it is moved from parallel to staged.

## 2. Inventory of existing assets

Surveyed: `lambda3_detector/` (54 Python files), `phase2_embedded/` (13), `tests/` (175).

### 2.1 `features/` exists and is not unused — a correction to this document's first revision

The task asks that an unused `Future` directory be included in the inventory. There is no directory
whose name is `Future`: `find` over the whole tree matches nothing case-insensitively, no branch has
one (`main`, `claude/nifty-darwin-88b8ke` and their remotes), and `git log --all --name-only` has
never recorded a path containing `future`.

**But `lambda3_detector/features/` does exist, and the first revision of this document was wrong
about what that means.** It read:

> **No such directory exists** in this repository […] If the intended assets exist, they are outside
> this repository.

That sentence is kept here rather than deleted, because it under-reported the inventory in exactly
the direction that matters: it implied the assets were absent when they are present, wired in and
tested. The facts:

| | |
|---|---|
| contents | `extractor.py` (393 lines, `Lambda3FeatureExtractor`, `extract_cycle_phase_features`), `optimizer.py` (145 lines, `Lambda3FeatureOptimizer`), `__init__.py` |
| exported | **yes** — `lambda3_detector/__init__.py` re-exports both classes as part of the package's public surface, and `adapters/__init__.py` re-exports `extract_cycle_phase_features` |
| used | **yes** — `detector.py` instantiates both in `Lambda3ZeroShotDetector.__init__` and calls `project_to_event_space` at line 492 |
| tested | **yes** — `tests/core/test_cycle_phase.py` (4 tests), `tests/core/test_gate2_candidate_identities.py` (4), `tests/hydraulic/hydraulic_datasets.py` |

So `features/` is not unused. What is true of it is only what §2.2 marks: it is **outside the frozen
always-on path**, because `nsad_wrapper` imports `lambda3_detector.regime` and
`lambda3_detector.streaming` and nothing else. That is the property that makes it Gate 2 material,
and it is a different claim from "unused".

### 2.1b `Lambda3ZeroShotDetector` is already a complete Gate-2-shaped pipeline

The first revision also missed the single largest asset. `lambda3_detector/detector.py` (630 lines)
holds `Lambda3ZeroShotDetector`, which is not a scorer but a whole **batch** pipeline:

| step | method | what it does |
|---|---|---|
| solve | `analyze(events, n_paths)` | dispatches to the GPU sparse solver, the CPU sparse solver or the dense solver, and returns `Lambda3Result` with `paths` and `jump_structures` |
| score | `detect_anomalies(result, events)` | component scorers, jump-based rescoring, adaptive standardization, integration |
| propagation | `_compute_sync_anomaly_scores(jump_structures)` | a **wired-in** cross-feature synchronization score: per feature, the mean of its `sync_matrix` row; where that exceeds 0.7 the feature's jumps are added, weighted by the synchronization |
| normal reference | `_select_clear_samples(...)` | selects the clear (normal-candidate) samples |
| event space | `_compute_with_optimized_features(...)` | `project_to_event_space` of the latent features |
| **explanation** | `explain_anomaly(event_idx, result, events)` | returns a dict with `jump_based` (including the list of **synchronized features** and cluster membership), `topological`, `energetic`, `entropic`, `kernel_space` and a `recommendation` |

Nothing in `lambda3_detector/` imports `Lambda3ZeroShotDetector` except the package facade, but
**eleven** test and benchmark files do (`tests/nab/benchmark_nab.py`, `tests/core/test_scorer_statelessness.py`,
and nine under `tests/legacy/`). It is exercised code, not dead code.

**This changes the feasibility statement, not the architecture.** The task's requirement of
"診断根拠の説明可能性" — an explainable diagnostic basis — is not a thing to be designed from
nothing: `explain_anomaly` already returns per-event topological, energetic, entropic and kernel
accounts plus the synchronized-feature list. What it does **not** do is compare any of those
accounts against a normal reference (§3.1), and it is batch, not escalation-triggered. So the gap is
the same as everywhere else in this inventory: the quantities exist, the reference comparison and
the guarantees do not.

### 2.2 The assets, by the task's own list

`online` = reachable from the frozen engine's import graph (`nsad_wrapper` →
`lambda3_detector.regime`, `lambda3_detector.streaming`). Everything marked `offline` is **not** in
the always-on path today, which is precisely why it is available as Gate 2 material.
`imp` = modules in `lambda3_detector`/`phase2_embedded` that import it; `tst` = test files that
reference it. Cost columns are **read off the code, not benchmarked**.

| asset (task §2) | where | path | I/O | cost order | imp / tst |
|---|---|---|---|---|---|
| CPU sparse inverse solver | offline | `analysis/structure_tensor_sparse.py` `solve_inverse_problem_sparse`, kernels in `core/inverse_problem_sparse_jit.py` | events (n,d), jump structures → `{i: Λ[i]}` paths + pair stats | data-fit restricted to \|Ω\| significant pairs; regularizers dense `O(n_paths·n)`; one `O(n³)` jump-aware init | 5 / 3 |
| CPU dense inverse solver | offline | `analysis/structure_tensor.py` `solve_inverse_problem`, `inverse_problem_jump_constrained`; kernels `core/inverse_problem_jit.py` | same | data-fit `O(n_paths·n²)` per iteration | 4 / 2 |
| GPU sparse inverse solver | offline | `gpu/inverse_sparse_gpu.py` (433 lines, CuPy, custom elementwise kernel), `gpu/backend.py` | same, on device | same with the pair loop on device | 1 / 1 |
| Gram-structure reconstruction | **both** | `core/kernels_jit.py`, `gpu/scorers_gpu.py` `compute_kernel_gram_matrix_gpu`; online via `streaming/kernel_streaming.py` (`ChunkedKernelScorer` in the wrapper) and `streaming/reconstruction_streaming.py` | window → Gram / residual | `O(W²)` in the window | 3 / 1 |
| TV, L1, jump, jump-consistency regularization | offline | `core/inverse_problem_jit.py` (`alpha`→TV, `beta`→L1, `jump_weight`), `core/jumps_jit.py` `compute_jump_consistency_term`, GPU twins in `gpu/inverse_sparse_gpu.py` (`_tv_obj_grad`, `_l1_obj_grad`, `_jump_reg_obj_grad`, `_jump_consistency_obj_grad`) | Λ → scalar penalty + gradient | `O(n_paths·n)` | 4 / 0 |
| Topo regularization | offline | `inverse_problem_topo_objective_jit` / `..._sparse_jit`, `_topo_reg_obj_grad` (GPU), weight `topo_weight` (default 0.1) | Λ → scalar + gradient | `O(n_paths·n)` | — / 0 |
| Topological charge **and segment stability** | offline | `core/topology_jit.py` `compute_topological_charge_jit(path, n_segments=10)` returns **both** (`Q_Λ`, stability); wrapped by `analysis/physical_quantities.py` `compute_topology`, `compute_jump_aware_topology` | one path → 2 scalars | `O(n)` | 2 / 0 |
| Shannon / Rényi / Tsallis entropy | offline | `core/entropy_jit.py` (4 functions incl. `compute_all_entropies_jit`, 6 indices); wrapped by `physical_quantities.compute_entropies`, `compute_jump_conditional_entropies` | one path → scalars | `O(n)` | 2 / 0 |
| Pulsation energy and asymmetry | offline | `core/pulsation_jit.py` `compute_pulsation_energy_from_jumps`, `..._from_path`, `find_jump_indices`; wrapper `physical_quantities.compute_pulsation_energies` | path → (energy, asymmetry, …) | `O(n)` | 6 / 0 |
| Latent-path / event-space FFT | **both** | `streaming/periodic_streaming.py` `_estimate_period_fft` (online-shaped but **not** in the frozen six), `gpu/scorers_gpu.py` `_estimate_periods_gpu`, `features/extractor.py` frequency features | series → period / spectrum | `O(n log n)` | 1 / 0 |
| Intra-period phase profile | offline | `features/extractor.py` `extract_cycle_phase_features` (12 bins; `phase_mean`, `phase_slope`, `peak_pos`, `trough_pos`) | one cycle, or a batch → profile | `O(n)` | 3 / 2 |
| `rise_time` / `settle_time` | offline | same function | cycle → 2 scalars in [0,1) | `O(n)` | 3 / 2 |
| Projection of latent features into event space | offline | `features/extractor.py` `Lambda3FeatureExtractor.project_to_event_space` | path features → per-event vector | `O(n)` | 3 / 2 |
| Causal inference / interaction / propagation | **partially — see §2.3** | `core/jumps_jit.py` `sync_rate_at_lag`, `calculate_sync_profile_jit` | two series + lag range → sync profile | `O(n·L)` | 4 / 0 |
| Multiscale jumps, cross-feature integration, jump clusters | offline | `analysis/multiscale_jumps.py` | events → jump structures | `O(n·scales)` | 4 / 2 |
| CUSUM drift detection (static and rolling) | **both** | `analysis/drift_detection.py`; online twin `streaming/drift_streaming.py` | series → drift scores | `O(n)` | 3 / 0 |
| Adaptive window / parameter selection | offline | `core/adaptive_params.py` (FFT-based window sizing, `compute_lambda3_adaptive_parameters`) | events → window, α, β, … | `O(n log n)` | 5 / 2 |
| Regime detection, commissioning | online | `regime/regime_detector.py` (810 lines), `regime/commissioning.py` | — | — | 1 / 7 |
| Polarity, hybrid scorer | offline | `scorers/polarity.py`, `scorers/hybrid_scorer.py` (Tikhonov-residual hybrid, uses `topological_charge`) | — | — | 2 / 0 |

### 2.3 Three findings in the inventory that change the design

1. **"Causal inference" does not exist here; synchronization and propagation do, and they are
   already wired into a score.** `sync_rate_at_lag(a, b, lag)` and `calculate_sync_profile_jit`
   measure co-occurrence of jump structure at a lag; `multiscale_jumps.integrate_cross_feature_jumps`
   builds the `sync_matrix` and the jump clusters; and `Lambda3ZeroShotDetector._compute_sync_anomaly_scores`
   turns them into a per-event score, while `explain_anomaly` reports which features synchronized.
   These are *interaction* and *propagation* observables and legitimate Gate 2 material. They are
   **not** causal inference: no intervention, no conditioning on confounders, no identification
   argument. The task's §3 rule that "code existing and being an effective diagnostic are different
   things" applies here in its strongest form, and the project's standing constraint that causality
   is not claimed applies directly. *(The first revision of this document called these a bare
   "primitive" and did not know the score and the explanation existed.)*

2. **Two supervised optimisers exist and must be excluded from Gate 2 calibration.**
   `scorers/score_integrator.py::optimize_component_weights_aggressive` and
   `features/optimizer.py::Lambda3FeatureOptimizer.optimize_features` both take `labels` and maximise
   `roc_auc_score` (and in the latter case fit a model and rank features by correlation with the
   label). They are label-fitting tools. Using either to set Gate 2's weights or feature set would
   put the evaluation label inside the detector — exactly the leakage §6 of the task forbids, and
   exactly what the frozen engine never does. **Recorded as forbidden for Gate 2 calibration**, for
   any variant of this architecture, unless a strictly separated labelled calibration split is
   declared in advance and a Phase 1-style test asserts the separation.

3. **The Gate 2 principle already exists, in parallel form.** `Lambda3DualDetector` is the
   acute/chronic split and it already fuses two genuinely different solvers (sparse jump-localized
   paths vs full jump-constrained paths). Making it *staged* costs no new mathematics; it costs a
   trigger, a budget and an interface. That is the cheapest credible route to a first Gate 2.

### 2.4 Test coverage is the binding constraint, not code existence

Of the Gate 2 candidates, those with **zero** test references are: every inverse-problem JIT
objective, `topology_jit`, `entropy_jit`, `pulsation_jit`, `jumps_jit` (including the sync
profile), `kernels_jit`, `drift_detection`, `periodic_streaming`, `features/optimizer`,
`score_integrator`, `polarity`, `hybrid_scorer`, `visualization`. Those with tests are
`structure_tensor`(2), `structure_tensor_sparse`(3), `physical_quantities`(2),
`multiscale_jumps`(2), `features/extractor`(3, counting §3's new file), `adaptive_params`(2),
`commissioning`(7), `inverse_sparse_gpu`(1), `scorers_gpu`(1).

The two top-level pipelines are a separate case, and the first revision mis-filed them.
`Lambda3ZeroShotDetector` is referenced by **eleven** test and benchmark files and
`Lambda3DualDetector` by one (`tests/legacy/benchmark_dual_per_scenario.py`). Those are
*benchmarks*, not identity or invariance tests: they exercise the pipeline end to end on datasets,
which is evidence that it runs, not a characterization of what it measures.

So the honest feasibility statement is: **the mathematics is implemented; the guarantees are not.**
Before any of the untested modules can serve as a diagnostic, it needs the treatment Phase 1 gave
the six online scorers — an identity test against a closed form where one exists, and a declared
sensitivity/invariance statement where it does not.

## 3. Mathematical classification of the candidates

Phase 1's instrument-characterization method is applied to Gate 2 candidates: measurand,
sensitivity and invariance, observable domain and blind spots, redundancy (static, dynamic,
geometric), dependence on a normal reference, window and response characteristic, inverse-problem
identifiability, numerical stability and cost.

**The rule the task sets, restated: do not feed every existing feature in unconditionally.** The
two worked examples the task gives are both exactly right, and both are made exact below.

### 3.1 Dependence on a normal reference — the first partition

| candidate | needs a normal reference? |
|---|---|
| topological charge, segment stability, entropies, pulsation energy and asymmetry, phase profile, `rise_time`/`settle_time`, period estimate | **no** — each is a functional of the window alone. They describe; they do not detect |
| Gram reconstruction residual, structural displacement, CUSUM drift, kernel score | **yes** — a calibration distribution sets the threshold (the frozen engine's `thresholds_per_regime`) |
| inverse-problem path Λ | **ambiguous, and this is the trap** — see §3.4 |

A Gate 2 built only from the first row returns a *description*, never a verdict. That is not a
defect: the task asks Gate 2 to say *what* deviated, and a reference-free descriptor is what makes
the answer explainable. But each such descriptor needs its own normal-reference comparison before
it can support "deviation", and that comparison is a design item, not an inherited one.

### 3.2 Verified: Rényi(α=2) and Tsallis(q=2) are the same instrument, and both are the squared coefficient of variation

Against the shipped `core/entropy_jit.py`, which normalizes `p_i = (|x_i| + ε)/Σ_j(|x_j| + ε)`:

- **R₂ = −log(1 − T₂)** — a strictly monotone transform with **no additional information**, not even
  the series length. Max relative error over 400 random series of length 8–400: **2.436 × 10⁻¹⁵**.
- **R₂ = log n − log(1 + CV²)**, where `CV² = Var(|x|+ε)/mean(|x|+ε)²` is the squared coefficient of
  variation of the amplitude. Max relative error over the same 400: **6.490 × 10⁻¹⁶**.

So the task's example is exact, and stronger than stated: *given n*, Rényi(2) and the normalized
amplitude variance are mutually convertible — and Tsallis(2) needs not even n. **Feeding R₂, T₂ and
an amplitude-variance feature into the same Gate 2 is feeding one number three times.**

**Shannon is not redundant with them.** Two series of the same length n = 64 whose CV² agree to
1.4 × 10⁻⁴ have Rényi(2) differing by 6.9 × 10⁻⁵ — the identity holding — while their Shannon
entropies differ by **0.031**, some 450 times more. Shannon is therefore *not* a function of
(n, CV²), and carries information the α = 2 family does not. The α-family's redundancy is a property
of α = 2, not of entropy.

*Implication for the inventory.* `compute_all_entropies_jit` returns six indices. Before any of them
enters Gate 2, the α and q grid must be audited for exactly this collapse; the α = 2 / q = 2 pair is
already known to be one instrument.

### 3.3 Verified: the amplitude spectrum is blind to a cyclic shift, and the phase profile is not

`features/extractor.py::extract_cycle_phase_features`' own docstring states this, and
`tests/core/test_cycle_phase.py` (4 tests, passing) tests the mechanism. Re-verified here
independently on a 240-sample two-harmonic cycle, over **all 239 non-trivial cyclic shifts**:

- `max |‖FFT(x)‖ − ‖FFT(roll(x, k))‖| = 2.84 × 10⁻¹⁴` — the amplitude spectrum carries **no** lag;
- `peak_pos` moves on **239 of 239** shifts, by up to **0.629** of a period.

So the two are exactly complementary: a fault whose signature is *when inside the cycle* something
happens — a switching delay, `fault duration ≪ aggregation interval` — is **invisible in principle**
to any amplitude-spectrum path, and visible to the phase profile. Conversely the phase profile is
not a spectrum and does not resolve harmonic content.

This is the template for the whole §3 exercise: **Gate 1 and Gate 2 must be shown to have different
blind spots, not merely different code.** A Gate 2 whose blind spots are a superset of Gate 1's buys
compute cost and nothing else.

### 3.4 The inverse problem: reconstruction quality is not evidence of normality

The task's warning is correct and is the single most important constraint on using the solvers.
`solve_inverse_problem_sparse` minimises
`Σ_{(i,j)∈Ω}(G[i,j] − (ΛᵀΛ)[i,j])² + α·TV + β·L1 + jump_reg + topo_weight·topo_reg`.
With `n_paths = 7` (the config default) and the regularizers at their defaults, **an anomalous
window is also reconstructible**: a good fit says the model class is expressive enough, not that the
window is normal. Three consequences:

1. The usable quantity is **not** the residual by itself but the comparison of the *solution* Λ
   against a normal-reference distribution of solutions — and that reference has to be built, per
   regime, from reference-period normal candidates only.
2. **Identifiability must be stated before the solution is interpreted.** The objective is invariant
   under any orthogonal `Λ → QΛ` acting on the path index for the data-fit term alone; the TV, L1,
   jump and topo terms are what break that invariance, and they break it *by amount*, not
   absolutely. Which functionals of Λ are identified — and which are gauge — is an open question,
   and it is the question that decides whether "which path deviated" is a meaningful diagnosis or an
   artefact of the initialization (`_initialize_with_jump_structure`).
3. `use_jump_init=True` makes the solution depend on the jump structure Gate 1 found. That is a
   feature for a staged design (the escalation carries its own initialization) and a hazard for
   evaluation (Gate 2's answer is then not independent of Gate 1's).

### 3.5 Window and response characteristic

The response-characteristic work of `nsad_scorer_response_matrix_proposal.md` applies unchanged to
Gate 2 candidates, and its results constrain them:

- the two measurands with closed forms (`D_R`, `D_S`) are quadratic in a deformation amplitude, and
  the structural firing boundary is **direction-dependent** (§A4.4 there);
- **κ = m/(s·thr_S)** governs which structural branches exist at all;
- the ratio **L/W** of deformation duration to window length is a specification quantity, and the
  hardware series A/B separate "change the time ratio" from "change the discretization at a fixed
  ratio".

Any Gate 2 candidate with a window needs the same four entries — measurand, amplitude dependence,
boundary direction-dependence, and `L/W` — before it is quoted as a diagnostic. None of the offline
candidates has them today.

## 4. Architecture candidates

What exists to build each, from §2:

| | candidate | trigger | what exists | what is missing |
|---|---|---|---|---|
| **A** | plain serial | Gate 1 fired | the frozen engine emits everything A needs | nothing mathematical; A's weakness is structural — **a serial gate cannot recover a Gate 1 false negative**, so A alone cannot meet the "fewer misses" aim |
| **B** | history-driven | co-firing, re-firing, persistence, recovery path, accumulated weak deviations | the Phase 1/2 scorer cache already carries per-frame ratios, `n_scorers_over_1`, regimes and the unknown mask; the pre-registered A3 termination rule, re-firing counts and composite-run machinery exist in `tests/m100/phase1/{cofire,dt_rec_field}.py` | a trigger that is a *function of history* rather than of the frame, and its own calibration. Rack 30 Phase 2 shows why this matters: co-firing there is 194 frames in 239,320 (0.081 %), so a co-firing trigger is cheap, and a "weak accumulated deviation" trigger is where the volume would come from |
| **C** | adaptive diagnostic | which Gate 1 axis fired → which Gate 2 diagnostic runs | the axis is already recorded (the 6-bit firing pattern); the diagnostics exist as §2.2 lists them | the **map** from axis to diagnostic, which is exactly the §3 complementarity analysis and does not exist yet. Without it C is a dispatch table with arbitrary entries |
| **D** | audit path | periodic or random escalation from Gate 1's *normal* region | nothing — this is new | the sampling design, and the accounting that makes a recovered miss attributable. **D is the only candidate that can estimate Gate 1's false-negative rate**, so it is not optional if "fewer misses" is a stated aim |

**Gate 2's output is not binary.** The candidate set is: *consistent with normal* / *supports
deviation* / *verdict withheld*. The third is what makes the "do not confuse mathematical deviation
with an operational fault decision" constraint expressible in the output type instead of only in
prose.

**Notification latency.** A path must exist on which a severe primary alarm is **not** delayed until
Gate 2 finishes. Gate 2 then annotates after the fact. Otherwise the architecture trades a miss for
a delay and the trade is invisible in FP/FN.

## 5. Gate 1 → Gate 2 interface

Minimum payload. Marked ✓ where the Phase 1/Phase 2 caches already carry it per frame, so a first
Gate 2 experiment needs no new instrumentation of Gate 1.

| field | status |
|---|---|
| node / subsystem | ✓ (`node`; the 10-subsystem map is `data_p1.GROUP`/`SUBSYSTEMS`) |
| candidate interval, **with the series before and after it** | ✓ interval; the series is in the node cache |
| which scorers fired | ✓ the 6-bit pattern from `ratio_* ≥ 1` |
| raw scores and threshold ratios | ✓ `raw_*`, `ratio_*`, `top_scorer`, `top_ratio` |
| regime and unknown state | ✓ `regime`, `unknown` |
| firing history, re-firing | ✓ derivable; the pre-registered rule and re-firing counts exist |
| operating condition, command, environment | **partially** — Rack 30's operating states, job metadata and `allowed_for_online_regime_selection` flags exist (`m100_phase2_rack30_preparation.md` §2); Rack 0 has no job table |
| missingness and observation quality | ✓ `present`, `core_ok`, `row_state`, `power_off_like`, plus the hole census of Phase 2 §4 |

Gate 2 returns **which mathematical property departed from the normal reference**, not only a final
score. The split of CPU always-on observation from central GPU precise diagnosis is supported today
in principle: `gpu/backend.py` chooses the device and `gpu/inverse_sparse_gpu.py` is a complete
device-side solver, so Gate 2 can be placed off-node. It has one test file.

## 6. Minimal verification plan (exploratory, on existing datasets)

Arms:

1. current NSAD alone;
2. NSAD alone with Gate 1's sensitivity raised;
3. Gate 2 alone;
4. two-stage gate;
5. two-stage gate with the audit path.

Measures: FP / FN; retention by Gate 2 of true anomalies Gate 1 caught; Gate 2's exclusion rate of
Gate 1's FP candidates; the audit path's recovery rate of Gate 1 misses; event-level detection;
notification latency; escalation frequency; CPU/GPU time and memory; throughput under simultaneous
events; and the complementarity of the diagnostic information.

**Comparison conditions, which are the whole point.** Arms are compared at *matched* inspection
budget, matched final notification rate, or matched anomaly-capture rate — otherwise the result is
indistinguishable from moving a threshold. This is not a hypothetical concern: Phase 1's §A3.1
conclusion **reversed** when the comparison quantity and the termination rule were unified
(recorded as D13/§A4.2 of the response-matrix proposal). The same discipline applies here, and the
termination rule and the comparison quantity are to be fixed *before* the arms are run.

**Separations required.** Do not evaluate overall performance on Gate-1-selected candidates only
(that is conditioning on the thing under test). Keep the normal reference, Gate 2's calibration and
the evaluation interval disjoint, with a guard at least as long as the longest lookback, and assert
it with tests, as Phase 1 §15 and Phase 2 §10 do.

**Ground truth.** On datasets without physical fault truth, a mathematical deviation is not an
operational fault decision. Both arms are reported, and no confirmed diagnosis is asserted.

**The hypothesis is a hypothesis.** That two-stage gating improves FP/FN is to be tested, and a
negative result is to be reported as such.

## 7. Work scope, and what this document deliberately does not do

Delivered here: the inventory (§2), the mathematical classification with two machine-precision
verifications (§3), the architecture candidates against what exists (§4), the interface (§5) and the
minimal verification plan (§6).

Not done, and not to be started while Rack 30 Phase 2 is open: any implementation; any fit; any
metric; any change to the frozen engine or to a production default; any mixing with Rack 30
verification.

**Feasibility, stated plainly.** Every mathematical component the architecture needs is already
implemented in this repository, on CPU and partly on GPU, and the Gate 1 side already emits the
whole minimum payload of §5. More than the mathematics exists: a whole batch
pipeline with an `explain_anomaly` entry point and a wired-in cross-feature synchronization score is
already there (§2.1b). The gaps are not mathematical. They are: (a) no identity or invariance
characterization for most Gate 2 candidates — the eleven benchmarks that exercise
`Lambda3ZeroShotDetector` show that it runs, not what it measures (§2.4); (b) no complementarity map
from a Gate 1 axis to a Gate 2 diagnostic, which is what candidate C *is* (§4); (c) the inverse
problem's identifiability and its normal-reference comparison are unresolved, and `explain_anomaly`
compares none of its accounts against a normal reference (§3.1, §3.4); (d) the audit path of
candidate D does not exist in any form, and it is the only one of the four that can measure Gate 1's
misses; and (e) everything in §2.1b is **batch**, so the escalation trigger and the budget are the
engineering that is genuinely missing.

The guiding principle stands as stated: **always-on observation light, precise diagnosis deep;
allocate compute to the observation that needs it.**

---

# Addendum A — Re-integration of the existing assets: four-layer responsibility split, and the audits that must precede any dispatch map

Registered after the §2.1/§2.1b correction showed that `Lambda3ZeroShotDetector`,
`Lambda3DualDetector` and `Lambda3FeatureExtractor` exist and are exercised. **The development
direction is updated: do not develop a new precise diagnostic from scratch. Connect the existing
Lambda³ diagnostic system selectively to the current NSAD always-on path.**

Rack 30 Phase 2 keeps priority; this addendum interrupts no fit. Still no implementation, no fit,
no metric, no change to the frozen engine or to a production default, and no mixing with Rack 30
verification.

**Four claims are verified numerically below** (§A3.1, §A3.3, §A6.1, §A6.2) against the shipped
code, and pinned by `tests/core/test_gate2_candidate_identities.py` (9 tests in all). One of them —
§A3.1 — changes what a large part of the inventory can be used for.

## A1. The four-layer responsibility split

| layer | responsibility | what provides it | status |
|---|---|---|---|
| **1 — always-on observation** | normal regimes, the six scorers, unknown, firing strength and history, co-firing, re-firing, recovery path. **Observes mathematical deviation; confirms no physical fault** | the frozen engine, unchanged; the per-frame scorer record of Phase 1/2 | **exists** |
| **2 — diagnostic orchestrator** | escalation condition; selection of the interval; selection of the diagnostic; CPU/GPU budget; priority and simultaneous-event handling; the audit path out of the normal region; validity of a diagnosis and when to re-diagnose | — | **the principal new design object. Nothing here provides it** |
| **3 — precise structural diagnosis** | `Lambda3ZeroShotDetector`, `Lambda3DualDetector`, CPU/GPU inverse solvers, `Lambda3FeatureExtractor`, phase / entropy / pulsation / frequency analysis, intra-cycle phase with `rise_time`/`settle_time`, the lagged synchronization profile, event-space projection, `explain_anomaly` | §2.2, §2.1b | **implemented, and in large part not characterised (§A3, §A6)** |
| **4 — diagnostic judgement and notification** | holds the diagnosis against a normal reference and distinguishes *consistent with normal* / *supports structural deviation* / *verdict withheld* / **the diagnostic computation itself did not succeed** | — | **new. The fourth value is the one nothing in the repository can express today (§A4)** |

**Gate 1's threshold becomes a request for computation, not only a verdict.** The frozen engine
already emits what that needs: `ratio_s = raw_s/thr_s[k]/tau[k]`, so "a scorer that could have
raised the alarm on its own" is `ratio ≥ 1` and the continuum below 1 is available as an escalation
variable without touching a threshold.

**The independent notification path is a hard requirement.** A severe primary alarm must not be
delayed or suppressed by Gate 2. Otherwise the architecture converts a miss into a latency, and the
conversion is invisible in FP/FN — which is why notification latency is a first-class measure in §6
and in §A7.

## A2. Keep the acute and chronic information, not only its maximum

`Lambda3DualDetector` fuses by `max(z_acute, z_chronic)`. That discards everything the two-track
structure knows. Candidates to retain as **independent** diagnostic information:

| quantity | why it is not recoverable from the max |
|---|---|
| acute-track response | the max keeps only the larger |
| chronic-track response | likewise |
| simultaneous response of both | the max cannot distinguish "both at z = 3" from "one at z = 3" |
| **time difference between the two responses** | a sequence; the max is a per-frame scalar |
| difference from the normal reference, per track | the tracks have no per-track reference today |
| recovery process and re-firing | Phase 1's pre-registered A3 termination rule and re-firing counts apply unchanged |

**The physical reading stays open.** Until the two tracks' mathematical complementarity is shown
(§A6), "acute" and "chronic" are names of two solver settings — `solve_inverse_problem_sparse` with
jump-localized pairs against `inverse_problem_jump_constrained` on the full problem — and not a
physical classification. **The current `max` composition is preserved as the comparison arm**, as
Phase 1 preserved the legacy §13.7 rule beside the pre-registered one.

## A3. Audit of the inverse solvers

### A3.1 Identifiability — verified, and it disqualifies the per-path diagnostics as they stand

The data-fit term `Σ_{(i,j)∈Ω}(G[i,j] − (ΛᵀΛ)[i,j])²` is invariant under `Λ → UΛ` for any
orthogonal `U` acting on the path index. Classified as the task asks, over 100 random
(Λ, U) pairs with k = 7 paths and n = 96 frames:

**Invariant under the orthogonal gauge** (max deviation over the 100 pairs):

| quantity | max deviation |
|---|---|
| the Gram `ΛᵀΛ` | 1.79 × 10⁻¹⁵ |
| the singular values of Λ | 8.88 × 10⁻¹⁵ |
| pairwise distances between latent column vectors | 6.22 × 10⁻¹⁵ |
| step norms of the trajectory `‖Λ[:,i+1] − Λ[:,i]‖` | 4.44 × 10⁻¹⁵ |

**Gauge-dependent** (max change over the same pairs):

| quantity | max change |
|---|---|
| per-path Shannon entropy (`entropy_jit` on `paths[i]`) | 0.158 |
| per-path topological charge (`topology_jit` on `paths[i]`) | **10.46** |
| TV of Λ | 23.84 |
| L1 of Λ | 15.39 |

**The consequence, stated plainly.** `paths` is `{i: Λ[i, :]}` — a **row** of Λ, and rows mix under
`U`. So *every* per-path functional in the inventory is computed on a gauge-dependent object:
`topology_jit` (charge and segment stability), `entropy_jit` (all six indices),
`pulsation_jit` (energy and asymmetry), everything `physical_quantities.compute_*` wraps, and
therefore the `topological`, `energetic` and `entropic` accounts of `explain_anomaly`.

The regularizers are what break the gauge — and they are themselves gauge-dependent (TV 23.8,
L1 15.4 above), so **the solver does not return a gauge-free solution; it returns the gauge its
regularizer prefers.** Whether that gauge is *identified by the data and the penalty* or is an
artefact of `_initialize_with_jump_structure` is an empirical question, and it is the same question
as the initialization- and sparse-pair-stability items of §A3.2.

The three-way classification the task asks for therefore reads:

1. **invariant under the orthogonal gauge** — the four quantities in the first table. These are
   safe diagnostic material *subject to* §A3.3;
2. **comparable once the coordinate system is fixed** — the per-path functionals, *provided* the
   gauge is shown to be stable across initializations, pair selections and neighbouring windows.
   Until then "which path deviated" is not a diagnosis;
3. **identifiability unknown** — whether the invariants of (1) are themselves uniquely determined
   from the **sparse** pair set Ω is open. `compute_significant_pairs` forces the diagonal `(i,i)`
   to anchor each column's norm, which is an argument that norms are pinned, not a proof that the
   off-diagonal structure is. This is the item to settle first, because (1) rests on it.

### A3.2 Numerical audit items, registered (no code is modified)

| # | item | what is known now |
|---|---|---|
| 1 | objective ↔ gradient consistency of the GPU path | `gpu/inverse_sparse_gpu.py` returns `(obj, grad)` from six separate `_*_obj_grad` helpers plus `_full_objective_grad`. No finite-difference check exists in any test |
| 2 | smoothed gradients of TV and L1 against a non-smooth objective | `_smooth_sign(x, eps=1e-8)`. The reported objective uses `|·|`; the gradient uses a smoothed sign, so the pair is not an exact (f, ∇f) at small \|x\| |
| 3 | behaviour at the jump-mask switching boundary | the mask enters `_jump_reg_obj_grad` and `_jump_consistency_obj_grad`; crossing it changes the objective's active set discontinuously |
| 4 | `atan2` near the origin and the phase-wrap boundary | `gpu/inverse_sparse_gpu.py:241` — `phase[i] = atan2(path[i+1], path[i])`, `raw_q[m] = phase[m+1] − phase[m]`. Ill-conditioned as `(path[i], path[i+1]) → 0`, and the raw difference wraps at ±π unless unwrapped. `grep` finds **no** `unwrap` anywhere in `lambda3_detector/` |
| 5 | CPU ↔ GPU numerical agreement | the CPU twins are `core/inverse_problem_sparse_jit.py`; no cross-check test exists |
| 6 | initialization dependence | `use_jump_init=True` by default, and §A3.1 makes this a gauge question, not only a convergence question |
| 7 | sparse-pair-selection dependence | `compute_significant_pairs(expand_window=5, n_static_samples=50, seed=0)` — a **seeded random** static sample. The solution's dependence on that seed is unmeasured |
| 8 | float32 error on the GPU path | — |
| 9 | convergence criteria | — |

### A3.3 The abs-MAX composition is not objective-preserving — verified

`solve_inverse_problem_sparse` solves the objective twice, without and with the topo term, and
composes `L_max = np.maximum(np.abs(L_no), np.abs(L_to))` (line 171). Two properties:

- **it discards the sign**, so the composite is not in the span of either solution;
- **it is not a minimiser of either objective.** Over 200 random Λ pairs (k = 7, n = 48) against the
  shipped `inverse_problem_objective_jit`, the composite's objective is worse than **both** parents
  in **200 of 200** trials, by 7.2 % to 15.7 % (median 11.1 %).

**The limitation of that measurement, stated.** Random Λ are not two near-minimisers of neighbouring
objectives, which is what the solver actually composes; on real solution pairs the degradation could
be much smaller. What the test establishes is the **mechanism** — elementwise abs-max is not an
objective-preserving operation and cannot be assumed to inherit the Gram constraint — not the
magnitude in use. Measuring that magnitude on real pairs is registered as audit item 10, and
**keeping `L_no`, `L_to` and `L_max` separately** is the candidate the task asks for, so that any
diagnosis can state which of the three it was computed on.

## A4. The diagnostic's own health — a separate output channel

Gate 2 must report the quality of the *computation*, independently of the state of the equipment:
solver convergence status; objective value and residual; stability against the initialization;
stability against the sparse-pair selection; applicability of the normal reference; number of valid
observations and the missing-data fraction; budget overrun; and the reason diagnosis was impossible.

**A failure of the inverse problem to converge must never be reported as an equipment anomaly.**
Nothing in the repository can currently express this: `Lambda3Result` carries the solution, and
`explain_anomaly` returns an `anomaly_score` with no field in which "the solver did not converge"
differs from "nothing was wrong". That is why *"the diagnostic computation itself did not succeed"*
is a required fourth value of Layer 4 and not a nicety.

The Phase 2 hole census is the precedent to follow: Rack 30's evaluation grid was reported as
239,320 scored, 7,624 feature-incomplete and 18 dropped for a short run — three *named* causes
rather than one "unscorable" bucket. Layer 4's output needs the same discipline.

## A5. Making `explain_anomaly` reference-based

`explain_anomaly` is the starting point and it is already structured by physical account
(`jump_based`, `topological`, `energetic`, `entropic`, `kernel_space`, `recommendation`). What it
does **not** do is compare any account against a normal reference: it reports absolute feature
values. Candidate record per diagnosis:

measurand · observed value · **normal reference** (matched operating condition, normal regime and
observation window) · deviation direction and strength from that reference · the position and
interval of the deviation · **the instrument's blind spot** · the validity of the diagnosis
(§A4) · related observation channels.

Two constraints:

- the **synchronization profile is an observation of synchrony, association and candidate
  propagation** — `_compute_sync_anomaly_scores` and the `synchronized_features` list of
  `explain_anomaly` — and is distinguished from any determination of causality;
- if an LLM is added for the write-up, **the generation of the mathematical diagnosis and its
  verbalization for humans stay separate stages**, so that the record above is the artefact and the
  prose is a rendering of it.

Note that §A3.1 bears directly here: three of `explain_anomaly`'s five accounts are per-path and
therefore gauge-dependent as things stand.

## A6. Gate-to-Gate complementarity

Per diagnostic, classify: exact invariances; constructible blind spots; sensitivity to a
deformation; **exact** mathematical redundancy; redundancy **under specific conditions**; and the
additional observation capability relative to Gate 1.

### A6.1 The shipped entropy vector contains one exact redundancy — and it is not the one named

`compute_all_entropies_jit` returns six numbers: `[0]` Shannon, `[1]` Rényi(α = 2), `[2]` **Tsallis
(q = 1.5)**, `[3]` max p, `[4]` min p, `[5]` population variance of p.

- The task is right that Rényi and Tsallis are exactly convertible **at the same order** and that
  the shipped pair must be distinguished: the implementation's Tsallis is **q = 1.5**, not q = 2, and
  it is **not** convertible with Rényi(2). Verified counterexample: two series of length 64 whose
  Rényi(2) agree to 6.8 × 10⁻⁵ have Tsallis(1.5) differing by **0.021**, some 300 times more.
- **But indices `[1]` and `[5]` of the shipped vector are exactly the same number.** Since
  `Σp² = n·Var(p) + 1/n` identically,

  `entropies[1] = −log(n · entropies[5] + 1/n)`

  verified at max relative error **4.99 × 10⁻¹⁶** over 300 random series of length 8–400. **Rényi(2)
  and the variance index are one measurement appearing twice in the returned feature vector.** The
  α/q grid audit the task asks for therefore has a concrete first result, and it is inside the
  existing output rather than between two candidate features.
- Shannon remains non-redundant with both (§3.2).

### A6.2 The FFT/phase complementarity holds only when the cycle origin is exogenous — verified

§3.3 showed the amplitude spectrum is invariant to all 239 cyclic shifts of a 240-sample cycle
(2.8 × 10⁻¹⁴) while `peak_pos` moves on 239 of 239, by up to 0.629 of a period. The task asks that
the condition under which the cycle's reference position is defined be made explicit. It is:

| cycle origin | result over the same 239 shifts |
|---|---|
| **exogenous** — an external trigger, a command edge, absolute time; the segment start is independent of the waveform | `peak_pos` moves on **239 of 239**, max 0.629. The complement is present |
| **endogenous** — the segment is re-aligned to a feature of the waveform itself (here, its maximum) | `peak_pos` ≡ **0.000** on every shift. **The complement vanishes identically** |

So the phase features complement the spectrum **only** if the cycle boundary comes from outside the
signal. This is not hypothetical for this project: `_estimate_period_fft` and `_estimate_periods_gpu`
estimate the **period** from the amplitude spectrum, which is itself shift-invariant and supplies no
origin. Any pipeline that segments cycles from a spectral period estimate alone inherits an
undefined origin, and the phase channel then carries no information the spectrum lacks. **A phase
diagnostic must declare its origin source.**

### A6.3 The dispatch map is designed after this, not before

The map from a Gate 1 firing axis to a Gate 2 diagnostic is **not** fixed now. §A3.1, §A6.1 and
§A6.2 are three cases where a plausible dispatch entry would have been wrong: a per-path functional
is gauge-dependent; two entries of one feature vector are the same number; a phase channel is empty
unless its origin is exogenous. Fixing an arbitrary table first would have embedded all three.

## A7. Staged minimal verification

| stage | content | gate on the next stage |
|---|---|---|
| **0** | mathematical and numerical audit of the existing assets: §A3.1's identifiability question (3), §A3.2's ten items, §A3.3's magnitude on real solution pairs, §A6's redundancy and blind-spot classification | a candidate with no exact invariance statement and no blind-spot statement does not enter Stage 1 |
| **1** | Gate 1 vs Gate 2 **response characteristic** under the *same* normal reference and the *same* input deformations — the method of `nsad_scorer_response_matrix_proposal.md`, including the amplitude quadratics, the direction dependence of the firing boundary, κ, and `L/W` | no complementarity shown ⇒ no dispatch entry |
| **2** | offline replay: precise diagnosis driven by the **stored** Gate 1 output of existing data (the Phase 1/2 scorer caches), no new inference pass | — |
| **3** | whole-system evaluation **including the audit path** out of the normal region | — |
| **4** | comparison at matched inspection budget, matched notification rate and matched capture rate | — |
| **5** | implementation of the event-driven orchestrator (Layer 2) | — |
| **6** | correspondence between diagnostic results and physical state on real equipment | — |

Two exclusions carried from the task:

- **The supervised optimisers are excluded from this normal-reference calibration path**
  (`score_integrator.optimize_component_weights_aggressive`,
  `features/optimizer.Lambda3FeatureOptimizer.optimize_features`; §2.3).
- On data with no physical fault truth, **the audit path's rate of additional deviation discovery is
  distinguished from a true false-negative recovery rate.** The first is measurable without truth;
  the second is not, and must not be reported as if it were.

## A8. Summary of the four categories the task asks to be made explicit

**Reusable as implemented** — the frozen engine and its per-frame scorer record (Layer 1 complete);
the CPU dense, CPU sparse and GPU sparse solvers; `Lambda3ZeroShotDetector` as the Layer 3 body,
including `_compute_sync_anomaly_scores`, `_select_clear_samples`, `project_to_event_space` and
`explain_anomaly`'s structure; `Lambda3DualDetector`'s two solver settings; `Lambda3FeatureExtractor`
including `extract_cycle_phase_features`; the gauge-**invariant** quantities of §A3.1.

**Needs new design** — Layer 2 in its entirety (escalation condition, interval and diagnostic
selection, budget, priority, audit path, re-diagnosis); Layer 4's four-valued output, above all *"the
diagnostic computation did not succeed"*; the per-track retention of §A2; the reference comparison of
§A5; the dispatch map, after §A7 Stage 1.

**Missing mathematical guarantees** — the identifiability of the gauge-invariant quantities from the
**sparse** pair set (§A3.1 class 3); gauge stability for every per-path functional, which is
currently the basis of three of `explain_anomaly`'s five accounts; what the abs-MAX composite
inherits of the Gram constraint (§A3.3); the α/q grid beyond the one redundancy now proved (§A6.1);
and a declared origin source for every phase diagnostic (§A6.2).

**Missing numerical guarantees** — all ten items of §A3.2, none of which has a test today; and more
broadly the 13 modules of §2.4 with zero test references.

**Minimal verification order** — §A7, Stages 0 → 6, with Stage 0 as a hard gate.

**Independence from the current NSAD** — Layer 1 is the frozen engine *unchanged*; every asset in
Layers 2–4 is outside the frozen import graph (`nsad_wrapper` → `regime`, `streaming`); no
production default is involved; and the Gate 1 → Gate 2 interface of §5 is satisfied by the existing
scorer record, so no new instrumentation of the always-on path is required.

**The design principle, as given.** Not to increase observation capability unconditionally, but:
*decide what needs to be observed next from what has been observed — and report the limits of one's
own diagnostic capability.* §A4 is the second half of that sentence, and it is the half the
repository cannot express yet.
