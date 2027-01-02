# Lambda³ NSAD package reference

Lambda³ NSAD provides deterministic, non-neural normal-structure observation for multivariate equipment telemetry. It fits normal reference models, reports departures and limits of observability, and attributes persistent departures to diagnostic evidence. A separate lifecycle groups the evidence into episodes and decides when to return notifications.

| Identifier | Value |
|---|---|
| Official frozen tag | `v5.2.3` |
| Tagged commit | `e00697c0b26bf0e66d32d7fd9341b113a2f557b3` |
| Annotated tag object | `128758fcd738018c5a89aa7782f26a946f0109ac` |
| P1 integrated and independently approved source | `cc892877e63a3080b7bddf575c0b965f155cbbb3` |
| Current wheel metadata | `lambda3-detector 0.1.2` |

The P1 approval covers its recorded 0.1.1 build. For this tree, install `lambda3_detector-0.1.2-py3-none-any.whl` and record its own digest.

Record the source commit and wheel SHA-256 in the deployment manifest. The frozen tag identifies the canonical numerical baseline. The P1 source adds public reference building, causal rates and Phase 2 operations. The independently approved software is suitable for a controlled equipment PoC. Equipment-specific alarm rates, lead time, diagnostic interpretation and service budgets require field measurement. [Release provenance](../verification/pr65_v523_release_pins_independent_qa.md) · [P1 approval](../verification/pr70_p1_integrated_independent_qa.md)

## How the observations fit together

| Layer | What it measures |
|---|---|
| Input adapter | Aligns ordered features with source frame IDs and timestamps. Phase 2 adds an externally available command tag. `CausalRateTransformer` turns explicitly named counters into rates from past and current samples. |
| Gate 1 | A fitted Gaussian mixture identifies normal operating regimes. Jump, Gradual and Drift observe the channel mean at different time scales. Reconstruction (delay embedding and SVD), Kernel (RKHS distance to the normal centroid) and Structural (delay-trajectory step length) retain multichannel information. Per-regime calibration governs the binary score and the fitted likelihood floor governs unknown regimes. |
| Gate 2 | Stage 1 projects onto the orthogonal complement of the common mode and runs a lower-cost standardized two-sided CUSUM. Wakeup, a 16-frame whitened scout and a causal audit budget allocate exact covariance-whitened Stage 2 work. Regime-specific rings and lag-one adjacency support spatial diagnosis along location, variance, coupling and time. |
| Phase 2 | A supported command tag selects a tag-local reference and component offset. Gate 1 scorers consume the context residual, and Gate 2 uses shared standardized coordinates and composite-regime moments. Supported tag switches carry forward the observer, audit budget and cumulative ledger. Unsupported tags produce HOLD and advance the input position without advancing the valid-observation clock. |
| Lifecycle | The engine returns episode diagnoses, lifecycle decisions, notification candidates and retrospective records. Retrospective evidence matures on a 56-valid-frame clock. Physical sampling time, valid observation index and external notification delivery are separate clocks. |

For projector `P = I − 11ᵀ/d`, the Stage 2 whitening operator acts in a Helmert basis of the range of `P`. Directions that cancel in the channel mean can still affect individual Gate 1 scorers, regime likelihood and the complement. Path A spatial diagnosis whitens by the full covariance. Path B uses sensor axis scales so that changes in variance and sensor-pair coupling remain attributable. CUSUM decays historical contributions. The frozen cumulative ledger adds only nonnegative excess above the fixed-reference Stage 1 deadband. See the full equations and the distinction between mathematical invariants and empirical results. [Mathematical architecture](mathematical_architecture_ja.md)

### Observation and implementation correspondence

| Operator | Engineering consequence |
|---|---|
| A regime-specific maximum of per-scorer ratios, with an optional joint calibration factor | A short excursion can appear on one scorer even while the other five remain inside their ranges. A likelihood decision measures support separately from within-regime severity. |
| Degree-three kernel moment contraction | Expanding `(vᵀy + c)³` against the first, second and third reference moments removes the per-calibration-point scan from live scoring. The runtime arithmetic follows the frozen one-row evaluation order. |
| Complement projection and leaky two-sided CUSUM | With normalized signed deviation `e`, the recurrence is `g± = max(0, decay × previous_g± ± e − slack)`. Stage 2 pays for dense subspace whitening only in selected spans. |
| Regime-aligned windows with explicit lag adjacency | A reused sensor regime does not make two window slices adjacent in time. Correlation and lag-one evidence remain attributable to different types of departure. |
| Fixed-reference ledger and bounded causal audit budget | The ledger records accumulated excess even across tag switches. The audit budget uses a reference sketch and recent priorities to decide where to spend additional work. |

## Quick start

Use a continuous interval of healthy operation that reflects the intended workload. `reference_sufficient=True` indicates that the minimum computational requirements for the reference have been met. It does not guarantee that the reference covers all normal operating conditions or that future false-alarm rates will remain low.

Install the wheel built from the approved source and its declared dependencies in a fresh environment. Both `lambda3_detector` and `context_conditioned_nsad` are included. The following runnable example uses a four-feature synthetic reference already in the units supplied to the engine. It writes a model-inclusive core checkpoint in a temporary trusted directory.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from lambda3_detector.gate2 import NSADStreamingEngine
from lambda3_detector.model_builder import fit_frozen_reference

names = ("flow", "pressure", "temperature", "volume_rate")
rng = np.random.default_rng(21)
reference = rng.normal(size=(1200, len(names)))
bundle = fit_frozen_reference(reference, feature_names=names)
engine = bundle.create_engine(expected_sampling_interval=1.0)
assert engine.operational_summary()["reference_sufficient"]

live = rng.normal(size=(64, len(names)))
engine.process_chunk(live[:32], frame_ids=np.arange(32), timestamps=np.arange(32.0))
with TemporaryDirectory() as directory:
    checkpoint = Path(directory) / "core.ckpt"
    engine.save_checkpoint(checkpoint)
    resumed = NSADStreamingEngine.load_checkpoint(
        checkpoint, expected_feature_names=names,
        expected_config={"expected_sampling_interval": 1.0},
    )
    tail = resumed.process_chunk(
        live[32:], frame_ids=np.arange(32, 64), timestamps=np.arange(32.0, 64.0)
    )
    assert tail.frame_ids[0] == 32
    print(resumed.execution_info["path"], len(tail.operational_status))
    final = resumed.flush()
```

For Phase 2, use `fit_context_reference(reference, reference_tags, feature_names=names)`, then pass its bundle to `ContextConditionedNSADEngine`. Supply aligned tags to `process_chunk`. The public API reference includes a complete wheel-only example that builds both references from rate-transformed telemetry and restores both engines and preprocessing in a separate process. [Public API reference and examples](public_model_builder.md)

## Execution routes

Set `NSAD_GATE1_PATH` before initializing an engine. The default `Standard` uses the canonical one-row arithmetic through public numerical APIs. `Optimized` retains canonical values, reuses per-row GMM likelihoods in the eligible fallback and preallocates kernel work arrays. The resolver selects Standard when an Optimized request is ineligible. Inspect `engine.execution_info` for the actual path, reason and environment.

| Optimized eligibility check | Required configuration |
|---|---|
| Host and interpreter | Linux x86_64, CPU model `AMD EPYC 9V74 80-Core Processor`, Python 3.12.14 or 3.13.18 |
| Numerical dependencies | NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.9.1, Numba 0.68.1, llvmlite 0.50.0. NumPy array path with array API dispatch off |
| BLAS pools | OpenBLAS version set `0.3.34.237.2` and `0.3.31.dev`, with SkylakeX, pthreads and one thread per pool |
| Fitted model and helper | Exact full-covariance `GaussianMixture` models for regime and floor with float64 NumPy parameters, optional exact `PCA`, and successful import of the optimized helper |

OpenMP pools are retained in environment telemetry and excluded from route and checkpoint identity checks. Standard also excludes the BLAS thread count from numerical identity. Optimized requires each eligible BLAS pool to remain at one thread. There is no automatic mid-stream route switching. Within a matching environment, reference, configuration and input order, the numerical acceptance suite compares output bytes to the canonical row oracle across routes and chunk sizes. The API delivery boundary can vary with chunking. [Execution and numerical contract](product_specification_ja.md#11-v523-の演算経路と保存契約)

## Checkpoints, outages and output

- **Checkpoint formats.** Core `nsad_stateful_streaming_v3` checks six identity regions. Phase 2 `nsad_phase2_context_streaming_v2` checks eight, including context schema and per-tag models. Each checks the actual route and numerical environment. Use the matching engine and supply expected feature order and configuration from the deployment manifest. Phase 2 can also validate the supported tag set. Use trusted storage for pickle artifacts.
- **Input and event records.** Keep source IDs, timestamps, tags, schema and units aligned. An outage is a separate event, while a missing row or an unsupported tag carries its own observation status. Persist preprocessor events, including the immediate return from `notify_comm_loss`. A preprocessor event can carry `timestamp: null` when time is unknown. Serialize these records with `json.dumps(events, allow_nan=False)`. Correlate raw events before counting physical outage incidents. [Incident accounting](../operations/comm_loss_incident_accounting_contract_ja.md)
- **Continuity and notifications.** Save the engine and the transformer state against the same external input position, along with the external event log position. Retain the three clocks when presenting real-time alarms, `frozen_cumulative_ledger`, retrospective evidence and notifications. Call `flush()` to finalize a finite stream. The integrator owns notification persistence, delivery and deduplication.

## Module layout

| Module | Role |
|---|---|
| [`model_builder.py`](../../lambda3_detector/model_builder.py), [`preprocessing.py`](../../lambda3_detector/preprocessing.py) | Public reference fitting and static persistence, causal rates and state transfer |
| [`gate2/streaming_engine.py`](../../lambda3_detector/gate2/streaming_engine.py), [`gate2/execution_path.py`](../../lambda3_detector/gate2/execution_path.py) | Core streaming, checkpoints and eligibility |
| [`gate2/ortho_cusum.py`](../../lambda3_detector/gate2/ortho_cusum.py), [`gate2/spatial_moment.py`](../../lambda3_detector/gate2/spatial_moment.py), [`gate2/episode_triage.py`](../../lambda3_detector/gate2/episode_triage.py) | Complement, structural evidence and episode diagnosis |
| [`regime/`](../../lambda3_detector/regime), [`streaming/`](../../lambda3_detector/streaming) | Regime assignment, calibration, commissioning and causal scorers |
| [`context_conditioned_nsad`](../../context_conditioned_nsad) | Command-conditioned reference and stateful Phase 2 engine |
| [`adapters/`](../../lambda3_detector/adapters) | Structural features for vibration, envelopes and cyclic signals |
| [`core/`](../../lambda3_detector/core), [`analysis/`](../../lambda3_detector/analysis), [`scorers/`](../../lambda3_detector/scorers), [`gpu/`](../../lambda3_detector/gpu) | Research and historical batch machinery |

## Independent QA and measured performance

The P1 final audit verified 46 public API tests and 30 integration checks per route, including wheel-only continuation, with 21 CI checks and 20 mutation cases passing. Its Phase 2 synthetic 240-row stream, built from a 2,600-row two-context reference, passed all 239 save/restore cut points for the recorded outputs and diagnosis chain. In an earlier independent P1-A single-process run, a four-dimensional synthetic stream of 1,050,000 frames in 500-frame chunks ran at 1,443.5 frames/s and passed 100 save/restore comparisons. These are different experiments. [P1 final audit](../verification/pr70_p1_integrated_independent_qa.md) · [P1-A endurance audit](../verification/pr51_p1a_phase2_lifecycle_independent_qa.md)

For the core, the PR #57 repeated benchmark used EPYC 9V74, Python 3.13.18, single-threaded BLAS and K=2. With one engine and 64-row chunks, median throughput was 1,319→1,574 rows/s at 12 dimensions and 1,573→2,265 rows/s at 38 dimensions (Standard→Optimized). The solver budget issue remains recorded. Independently measure rates, latencies and RSS on the target hardware, tag coverage, field diagnosis, sampling and outage policy, and delivery latency before drawing PoC conclusions. [Benchmark record](../../validation/optimized_gate1/reqa/README.md) · [Product specification and PoC conditions](product_specification_ja.md)

## Research assets and provenance

- The structural adapters expose `vibration_features`, `vibration_bands`, `envelope_bands`, `spectral_entropy` and `extract_cycle_phase_features`. Their role is to construct causal input vocabularies from sensor signals. [Adapter implementation](../../lambda3_detector/adapters/vibration.py)
- `regime.commission_unit` maps a healthy commissioning window to a fleet likelihood scale with median and IQR. In the preregistered commissioning study, the measured healthy admission alarm rate on unseen bearings was 0.10% against a 0.50% target, using roughly 64 seconds of healthy operation. Sustained fault detection on run-to-failure assets was delayed by 11–14% of asset life or missed in that trial. Wider baseline IQR can divide down true damage displacement and delay sustained detection. [Commissioning study](../preregistrations/experiment_plan_paderborn3.md)
- Standalone Tier 2 uses `RegimeAwareDetector`, including opt-in likelihood floor holdout and PCA guards. Tier 0 uses `Lambda3StreamingDetector` to isolate the contribution of the regime layer with a head-calibrated causal scorer bank. `Lambda3ZeroShotDetector` with `L3Config` preserves the pre-NSAD structure tensor, jump-penalized inverse problem and topological charge research lineage from the former `lambda3_detector_v2.py`. [Architecture and promotion log](../architecture.md) · [Historical equivalence tests](../../tests/legacy/test_split_equivalence.py)
- The P1b historical tag-swap experiment measured sensitivity to command inconsistency on matched waveforms. It is a test of conditioned normality on its study cohort. [P1b protocol](../explorations/p1b_preregistered_protocol.md) · [P1b report](../explorations/alibaba_stage2_p1b_tag_swap_results.md)
- The V5.2.1 release was tagged at `24d47b3` and used the engine implementation at `5870e9f` (`v5.2.1-preprod`). The V5.1 frozen orthogonal CUSUM lineage is available under `v5.1-frozen`. Historical verification and release records remain available. [V5 causal ring](../explorations/v5_independent_confirmation.md) · [V5.1 sequential confirmation](../explorations/v51_final_confirmation.md) · [V5.2 streaming QA](../explorations/v52_final_qa.md) · [V5.2.1 QA](../explorations/v521_release_qa.md) · [V5.2.1 release](../releases/v5.2.1_release_record.md) · [Preregistrations](../preregistrations)
