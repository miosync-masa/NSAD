# Λ³-NSAD · Normal-Structure Anomaly Detection

Λ³-NSAD is a non-neural, stateful Python engine that observes the mathematical structure of normal multivariate telemetry. It fits a reference from representative healthy operation and tracks departures as new samples arrive. It requires healthy reference data. It does not require fault examples or training on fault patterns.

The engine reports frame-level deviation, whether a frame can be evaluated against the reference, and diagnostic evidence for sustained departures. It keeps a cumulative deviation ledger and produces episode records and notification candidates. Deploy it alongside existing equipment monitoring. The integrator owns data acquisition, notification delivery and equipment control.
For opt-in SQLite recovery, see the [single-writer session guide](docs/sqlite-session.md). Native checkpoints remain the default.


## Architecture

```mermaid
flowchart TD
    H["Healthy reference data"] --> F["Public reference builder and calibration"]
    X["Telemetry, frame IDs and timestamps"] --> P["Causal rate conversion for named counters"]
    P --> R["Select normal reference"]
    F --> R
    T["External command tag for Phase 2"] --> R
    subgraph E["Stateful observation engine"]
        G1["Gate 1 · six structural observers and likelihood floor"]
        G2["Gate 2 · orthogonal CUSUM and spatial moment diagnosis"]
        S["Observation status · including missing data and HOLD"]
        L["Episodes, lifecycle decisions and notification candidates"]
        D["Cumulative deviation ledger"]
        G1 --> G2
        G1 --> L
        G2 --> L
        G2 --> D
    end
    R --> G1
    R --> G2
    R --> S
    P --> O["Communication-loss event log"]
    Q["Input position, preprocessing state and engine checkpoint"] <--> P
    Q <--> E
```

- **Gate 1** uses a Gaussian mixture model to identify normal regimes. Jump, Gradual and Drift observe different time scales. Reconstruction, Kernel and Structural measure subspace departure, distance from the normal kernel centroid and delay-trajectory movement. The calibrated scores flag deviations within a regime. A separate likelihood floor identifies observations outside known normal support.
- **Gate 2** tracks departures in the complement of the common-mode direction. A two-stage CUSUM allocates more expensive whitening work to selected intervals. Spatial moment diagnosis examines location, variance, sensor coupling and temporal structure.
- **Phase 2** uses an externally supplied command tag available at observation time to select a tag-specific normal reference. It evaluates Gate 1 on context residuals and Gate 2 in shared standardized coordinates. Supported tag changes preserve observer state and the ledger. Unknown or thin-reference tags yield `HOLD`, advancing the input position without advancing the valid-observation clock.
- **Causal input and recovery** use `CausalRateTransformer` to convert named cumulative counters using elapsed time and prior samples. The adapter carries state across chunks and records gaps; counter resets and unusable samples invalidate the affected rates. A preprocessing event whose timestamp is unknown uses JSON `null`. Persist the raw events and save preprocessing state and the engine checkpoint at the same input position. Core checkpoint v3 and Phase 2 checkpoint v2 verify their numerical and model identities on restore.

[Mathematical architecture](doc/technical/mathematical_architecture_ja.md) · [Product specification](doc/technical/product_specification_ja.md)

## Frozen baseline and product acceptance

| Identifier | What it identifies |
|---|---|
| Official freeze [`v5.2.3`](https://github.com/miosync-masa/NSAD/tree/v5.2.3) | Canonical one-row arithmetic at commit `e00697c0b26bf0e66d32d7fd9341b113a2f557b3` |
| P1 integrated approval [`cc892877`](https://github.com/miosync-masa/NSAD/commit/cc892877e63a3080b7bddf575c0b965f155cbbb3) | Accepted public reference builders, causal preprocessing and Phase 2 lifecycle |
| `lambda3-detector 0.1.2` | Python distribution for this source tree |

**Standard** is the default and uses the canonical one-row arithmetic. Request **Optimized** with `NSAD_GATE1_PATH=Optimized` before engine creation. It shares single-row GMM likelihood computations and reuses kernel work arrays under qualified conditions. Eligibility checks the CPU, Python and numerical library versions, BLAS configuration and fitted model types. An ineligible request selects Standard at initialization. Check the actual route in `engine.execution_info["path"]`. The route stays fixed during operation. The bitwise contract covers chunking in a matching numerical environment; cross-CPU bitwise identity is outside its scope. [Execution routes and eligibility](doc/technical/package_reference.md#execution-routes)

| Independent QA | What was verified |
|---|---|
| P1 integrated acceptance | Standard and actual Optimized each passed **46/46 public API tests** and **30/30 integration checks**, with matching acceptance digests. The freeze and test guards detected **20/20 mutations**, including M1–M8 and P1–P7. [Report](doc/verification/pr70_p1_integrated_independent_qa.md) · [JSON](results/independent_verification/pr70_p1_integrated_qa.json) |
| Phase 2 endurance | A single process handled **1,050,000 synthetic four-feature frames** in 500-row chunks. Across **100 save/restore operations**, the Gate 1 scores, state labels, cumulative ledger and outage events matched the continuous run bit for bit. [Report](doc/verification/pr51_p1a_phase2_lifecycle_independent_qa.md) · [JSON](results/independent_verification/pr51_p1a_independent_qa.json) |
| Phase 2 integration cuts | A 2,600-row DAY/NIGHT reference and a 240-row synthetic stream exercised gaps, a nonfinite recovery timestamp, counter resets and HOLD. **239/239** save/restore cut points matched the recorded scores, state labels and ledger. The audit also checked event conservation and diagnosis, decision, notification and retrospective counts through the final `flush()`. [Report](doc/verification/pr70_p1_integrated_independent_qa.md) · [JSON](results/independent_verification/pr70_p1_integrated_qa.json) |

P1 passed independent product acceptance and is ready for a controlled, observation-only equipment PoC. Measure alarm and miss rates, lead time, command-tag coverage, diagnostic usefulness, sampling and outage behavior, and end-to-end notification latency and resource use on the target equipment. The published performance figures apply to their measured setups. The CPU/BLAS-sensitive solver iteration-budget issue remains open. [PoC conditions, performance and known constraints](doc/technical/product_specification_ja.md)

This README supplies the wheel's long description. A README-only source change can therefore change the wheel bytes. Record the full source commit, actual route and runtime environment in the deployment manifest, and compute **SHA-256 on the final wheel to be deployed** once it is built and accepted. The frozen source identity and the Python package version do not identify that artifact by themselves.

## Quick Start

Build from the approved source. From its checkout, use the `build` frontend to create an sdist and build the wheel from it. Copy the wheel to an empty deployment directory and run the second block there.

```bash
python -m pip install build
python -m build
```

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install ./lambda3_detector-0.1.2-py3-none-any.whl
```

Use a continuous, representative interval of healthy operation for fitting. Check timestamps and sampling gaps before fitting. `reference_sufficient=True` indicates that the minimum computational requirements for the reference have been met. It does not guarantee that the reference covers all normal operating conditions or that future false-alarm rates will remain low.

Reserve the legacy practice of joining rows after filtering non-finite values for reproducing historical comparisons. Adjacent retained rows can span a gap. Validate coverage and detection performance separately on the target equipment.

With only the wheel and its declared dependencies installed, save the example as `quickstart.py` and run `python quickstart.py`. It fits the core reference to synthetic healthy data, processes the first chunk, restores a model-inclusive checkpoint and continues at the next frame. In equipment telemetry, use the same feature order, units and preprocessing for fitting and inference. Use trusted storage for checkpoint pickle files.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from lambda3_detector.gate2 import NSADStreamingEngine
from lambda3_detector.model_builder import fit_frozen_reference

names = ("flow", "pressure", "temperature", "volume_rate")
settings = {"expected_sampling_interval": 1.0}
rng = np.random.default_rng(21)
reference = rng.normal(size=(1200, len(names)))
live = rng.normal(size=(64, len(names)))

bundle = fit_frozen_reference(reference, feature_names=names)
engine = bundle.create_engine(**settings)
assert engine.operational_summary()["reference_sufficient"]
engine.process_chunk(live[:32], frame_ids=np.arange(32), timestamps=np.arange(32.0))

with TemporaryDirectory() as directory:
    checkpoint = Path(directory) / "core.ckpt"
    engine.save_checkpoint(checkpoint)
    resumed = NSADStreamingEngine.load_checkpoint(
        checkpoint, expected_feature_names=names, expected_config=settings
    )
    tail = resumed.process_chunk(
        live[32:], frame_ids=np.arange(32, 64), timestamps=np.arange(32.0, 64.0)
    )
    assert tail.frame_ids[0] == 32
    print(resumed.execution_info["path"], len(tail.operational_status))
    resumed.flush()  # Finalize pending records at the end of the stream.
```

The wheel includes both `lambda3_detector` and `context_conditioned_nsad`. The public API reference shows how to fit with `fit_context_reference`, pass tags to `ContextConditionedNSADEngine`, persist a static reference bundle, and restore the engine and causal preprocessor together in a separate process. These operations use no QA or experiment modules. [Public API reference and wheel-only workflow](doc/technical/public_model_builder.md)

## Scientific evidence

### Five foundational pre-registered experiments

The physical-bearing studies separated variation among healthy units of the same specification from change caused by damage. Flat pooled support gave a **42% mean false-alarm rate** on unseen healthy Paderborn bearings. Widening support raised extent-1 damage absorption from **11.9% to up to 41.1%**, reduced detection and harmed severity ordering. The studies asked how to preserve damage severity and longitudinal progression while allowing healthy units to differ. The plans fixed hypotheses and kill conditions before execution. The evidence map records the frozen implementations and result commits. [Claim–evidence map and freeze history](doc/paper/claim_evidence_map.md)

1. **Paderborn · severity across bearings.** Real accelerated-lifetime damage preserved group-level severity ordering on a shared margin. The inner- and outer-ring ladders passed **8/8** and **4/4** condition-pair tests, with zero reversals. Spearman ρ for extent vs median margin was **+0.845 / +0.866**. Individual bearings still varied within each extent. [Plan and results](doc/preregistrations/experiment_plan_paderborn.md)
2. **Paderborn · pooled support widening.** Global, component-conditional, condition-conditional and hierarchical envelope widening all met their registered kill criteria. False alarms barely improved while the healthy buffer absorbed shallow damage and detection fell. [Plan and results](doc/preregistrations/experiment_plan_paderborn2.md)
3. **Paderborn · healthy commissioning.** Standardizing each unit's clean likelihood by its own median and IQR, estimated from about **64 seconds** of healthy operation, produced **0.10%** FAR on unseen healthy bearings against a designed **0.5%** rate. The severity audit remained bit-identical, including H1 **12/12**, rank correlations, detection and extent-1 absorption. The registered ladder ruled out sample size as the binding constraint of the one-scalar model. The two-scalar calibration was validated for healthy admission only. [Plan and results](doc/preregistrations/experiment_plan_paderborn3.md)
4. **NASA IMS · longitudinal degradation.** With a reference from each unit's own early life, alarm occupancy was progressive on all three primary failing bearings (Spearman **+0.90 / +1.00 / +0.95**), with **74–148 h** lead time, **93.5–99.6%** persistence and end-of-life margins up to **+463 IQR**. Using the fleet commissioning calibration as the failure alarm failed **3/3** cases (sustained onset **11–14% of life late** in two and silence in one). One self-reference healthy-phase FAR was **6.92%** against **0.5%**. Same-shaft controls also showed late-life onsets, limiting source attribution. [Plan and results](doc/preregistrations/experiment_plan_ims.md)
5. **Hydraulic rig · graded severity beyond bearings.** A registered confirmation following disclosed exploration used a fixed feature vocabulary and five splits. Cooler stages had **100%** detection on every split, with confidence intervals for margin differences excluding zero. Valve margins ordered all three stages (ρ **+0.89 to +0.93**, **5/5** splits), including where mild-stage detection was absent. Severe-leak detection fell below 50% on **3/5** splits, triggering the registered kill criterion after a more favorable single-split exploration. Accumulator changes remained unobservable at that granularity. [Plan and results](doc/preregistrations/experiment_plan_hydraulic.md)

The resulting deployment principle assigns separate roles to a shared ordinal severity margin, bounded healthy commissioning for new units, and each asset's own history for longitudinal alarms. The experiments concern machine-system departures. They establish neither fault localization nor remaining useful life. A subsequent density-invariance study reproduced the support-widening failure and commissioning result across four model families, while the tested severity ladder depended on the likelihood-deficit formulation. [Deployment synthesis](doc/preregistrations/nsad_deployment_principles.md) · [Density-invariance follow-up](doc/preregistrations/experiment_plan_density_invariance.md)

### Phase 2 · command-conditioned normality

In a paired Alibaba v2018 trace experiment, the researchers held the waveform, timestamps and warmed-up observer state fixed while changing only the command tag. On held-out continuous windows, the unconditional controls were invariant. On rate-transformed data the single-component-per-tag model (M2) showed sustained combined-channel firing with the mismatched tag only in **39/99** High → Low windows, **30/99** High → Idle windows and **14/97** Low → High windows. With raw cumulative counters, the combined channel saturated and the selective response disappeared. [Tag-swap study](doc/explorations/alibaba_stage2_p1b_tag_swap_results.md) · [Machine-readable results](results/alibaba_context/stage2_p1b_tag_swap.json)

The earlier independent audit found no general detection or false-alarm advantage from conditioning. On the v2017 auxiliary fault evaluation, negative-control triggers limited the interpretation of hits, and false alarms rose with model complexity. The tag-swap experiment demonstrates what the engine can observe about command consistency under its protocol. Detection and false-alarm rates on actual equipment require their own evaluation. [Independent Phase 2 verification](doc/verification/nsad_v521_phase2_independent_verification_report.md) · [Alibaba evaluation](doc/explorations/alibaba_context_conditioned_nsad_results.md)

### Historical breadth checks

The NAB, SKAB and TEP results qualify the historical detector under the protocols in the benchmark record. They are experiment results with fixed operating points and documented baselines. Current product throughput and on-site acceptance are measured separately.

| Corpus | Historical result |
|---|---|
| NAB (52 labeled files) | Unknown channel alone **85.0% catch at 0.56% FP**; combined three-state **96.3% catch at 303 FP/10k frames** |
| SKAB (8 sensors) | **34/34 detected at 382 FP/10k frames** |
| TEP (52 variables) | At K=1 the unknown channel reduces to Hotelling T²; the reconstruction score is equivalent to PCA-SPE under the stated conditions |

[Benchmark protocols, self-run baselines and protocol-inflation audit](doc/paper/scoreboard.md)

## Technical documents and audit records

| Current official document | Use |
|---|---|
| [Mathematical architecture](doc/technical/mathematical_architecture_ja.md) | Mathematical definitions, canonical numerical evaluation and implementation references |
| [Product specification](doc/technical/product_specification_ja.md) | Input and deployment contracts, numerical identity, checkpoints, performance and PoC |
| [Public API and model builder](doc/technical/public_model_builder.md) | Fit, preprocess, run and recover using the wheel |
| [Package reference](doc/technical/package_reference.md) | Module map, Quick Start, execution routes and operational outputs |

Independent records cover [V5.2.3 freeze approval (#64)](doc/verification/v523_freeze_preparation_independent_approval.md), [formal tag provenance (#65 audit)](doc/verification/pr65_v523_release_pins_independent_qa.md), [P1-B public API (#66)](doc/verification/pr50_p1b_public_api_independent_qa.md), [P1-A lifecycle (#69)](doc/verification/pr51_p1a_phase2_lifecycle_independent_qa.md), [P1 integration (#71)](doc/verification/pr70_p1_integrated_independent_qa.md) and [formal documentation (#73)](doc/verification/pr72_formal_documentation_independent_audit.md).

The [frozen V5.2.1 package README](lambda3_detector/README.md) and [research architecture](doc/architecture.md) document historical implementations and the original Λ³ theory. The batch research uses structure tensors, progression vectors, tension, topological charge and jump-conditioned entropies. Its inverse problem balances kernel reconstruction with total variation, sparsity and jump consistency. The streaming line inherits delay-embedded SVD, multiscale jump observation and kernel-space deviation. [Batch theory and implementation history](doc/architecture.md#11-connection-to-lambda³-theory-background)

## Repository and reproducibility

| Path | Contents |
|---|---|
| [`lambda3_detector/`](lambda3_detector/) | Public fitting and preprocessing, Gate 1 and Gate 2, and historical batch modules |
| [`context_conditioned_nsad/`](context_conditioned_nsad/) | Phase 2 reference and streaming lifecycle |
| [`tests/`](tests/) and [`validation/`](validation/) | Regression and freeze guards, reproducible experiments, numerical qualification |
| [`doc/`](doc/) and [`results/`](results/) | Formal documents, registered protocols, audit reports and machine-readable results |
| [`paper_results/`](paper_results/) | Reproducible manuscript results snapshot |

The manuscript evidence remains available through the [claim–evidence map and failure registry](doc/paper/claim_evidence_map.md), [deployment synthesis](doc/preregistrations/nsad_deployment_principles.md), and [benchmark appendix](doc/paper/scoreboard.md).

For research reproduction, check out the runner revision recorded by the relevant plan. Install from the checkout with `python -m pip install -e '.[dev]'`. Arrange Paderborn KAt Bearing DataCenter data (CC BY-NC 4.0), NASA IMS and Milling datasets (4 and 3), and UCI Hydraulic Systems dataset 447 (CC BY 4.0) in the corresponding gitignored data directories. See the dataset layout and provenance before running the original commands. [Research reproduction guide](tests/README.md)

```bash
python -m tests.paderborn.exp_paderborn_full    # 1: severity ordering
python -m tests.paderborn.exp_paderborn2        # 2: support widening
python -m tests.paderborn.exp_paderborn3        # 3: two-scalar commissioning
python -m tests.ims.exp_ims                    # 4: IMS and Milling
python -m tests.hydraulic.exp_hydraulic_prereg # 5: hydraulic severity
python -m tests.paderborn.exp_density_invariance # Follow-up: density invariance
```

The historical breadth-check runners use one fixed configuration and deterministic GMM initialization (`random_state=0`). Use their documented data and protocols. [Benchmark reproducibility](doc/paper/scoreboard.md#9-reproducibility)

```bash
python -m tests.nab.benchmark_nab_selfcal
python -m tests.nab.benchmark_nab_corpus --compute --methods all
python -m tests.nab.benchmark_nab_corpus --aggregate
python -m tests.nab.benchmark_nab_baselines --category all
python -m tests.multivariate.benchmark_skab
python -m tests.multivariate.benchmark_tep
```

## NSAD-Control

[NSAD-Control](https://github.com/miosync-masa/NSAD-Control) is a separate repository under development. The accepted NSAD package provides observation and notification candidates. Equipment control is outside the accepted NSAD scope.

## License and citation

The source code is released under the [MIT License](LICENSE). Research datasets retain the terms of their providers.

```bibtex
@software{lambda3_nnnu_2026,
  title  = {Normal-Structure Anomaly Detection (Lambda³ NSAD): detecting deviation from mathematically structured normality without neural networks},
  author = {Iizumi, Masamichi},
  year   = {2026},
  url    = {https://github.com/miosync-masa/NSAD},
  note   = {Based on Mr. Iizumi's Lambda³ Theory}
}
```
