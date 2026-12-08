# `lambda3_detector` — NSAD V5.2.1 Package Reference

**Normal-Structure Anomaly Detection (NSAD)** — Deterministic, non-neural, stateful streaming observation, structural diagnosis, and causal notification management for multivariate industrial and cyber-physical equipment telemetry.

| Release Attribute | Value |
|---|---|
| **Official Frozen Tag** | `v5.2.1` |
| **Official Release Commit** | `24d47b3` (`24d47b395d2add8e4791f4c248a885f44d0684e7`) |
| **V5.2.1 Implementation Commit** | `5870e9f` (`5870e9f6f4031df3565b5abad7d7fa749802dbda`, tag `v5.2.1-preprod`) |
| **Frozen Mathematical Core Baseline** | `v5.1-frozen` (`2356556`, `ortho_cusum.py` SHA256-16 `73502639a52be83b`) |
| **Independent QA & Release Record** | PR #35 (`b9a866b`, [doc/explorations/v521_release_qa.md](../doc/explorations/v521_release_qa.md)) · [doc/releases/v5.2.1_release_record.md](../doc/releases/v5.2.1_release_record.md) |

> **Scope & Deployment Positioning**
> NSAD `v5.2.1` is the **frozen baseline for physical-equipment Proof-of-Concept (PoC) integration**, independently verified for streaming-to-batch equivalence, chunk-boundary independence, checkpoint identity enforcement, and non-regression under pre-registered evaluation conditions (`356 / 356` Gate 2 tests passing; **F10 CLOSED**, **F11 CLOSED**, **PoC GO**).
> It is **not** a guarantee of detection performance on untested equipment, **not** a production-readiness certification, **not** an automated physical root-cause classifier or causal inference engine, and **not** an online normality-learning system.

---

## Table of Contents

1. [Design Philosophy](#1-design-philosophy)
2. [Current V5.2.1 Architecture](#2-current-v521-architecture)
3. [Mathematical Foundations & Engineering Correspondence](#3-mathematical-foundations--engineering-correspondence)
4. [V5.2.1 Stateful Streaming Guide & API Reference](#4-v521-stateful-streaming-guide--api-reference)
5. [Independent Verification, Performance & PoC Conditions](#5-independent-verification-performance--poc-conditions)
6. [Package Module Layout](#6-package-module-layout)
7. [Existing Research Assets, Tier Baselines & Provenance](#7-existing-research-assets-tier-baselines--provenance)

---

## 1. Design Philosophy

### 1.1 Normal-Structure Anomaly Detection (NSAD)
Conventional fault-classification pipelines attempt to enumerate and learn abnormal signatures. On real industrial assets, faults are rare, non-repeating, and structurally open-ended, whereas **normal operation** is richly observed and governed by physical operating regimes, conservation laws, sensor couplings, and temporal smoothness.

NSAD inverts the problem: it explicitly models **normal operating structure**—operating regimes, per-regime multi-axis deviation thresholds, spatial/temporal second-moment geometry, and the log-likelihood support boundary of observed normality—and reports **quantified, attributed departure from normal structure**.

### 1.2 No Fault Patterns Learned Anywhere
- **Zero anomaly-shape supervision**: Neither Gate 1 nor Gate 2 ever fits a model to fault waveforms, anomaly templates, or labeled failure classes.
- **Data hygiene only**: When historical incident masks (`anomaly_mask`) are provided during offline reference construction, they are used strictly to *exclude* contaminated windows (plus boundary recovery margins) so normal reference statistics remain uncorrupted.
- **Frozen normal reference**: Once fitted on clean reference data, the normal reference distribution and thresholds are **immutable** during online operation. Online adaptive statistics (such as clipped EWMA in the Gate 2 wakeup controller) govern *compute scheduling only* and never update normal reference parameters.

### 1.3 Non-Neural, Inspectable Mathematical Operators
NSAD uses **no neural networks, gradient training, or stochastic online weights**. Every stage is built from deterministic linear algebra, order statistics, and sequential statistical operators:
- Regularized Gaussian Mixture Models (GMM) with BIC regime selection and empirical log-likelihood support floors.
- Six complementary causal streaming observers (multi-scale local jump, Gaussian-smoothed sustained gradient, local mean drift, delay-embedding SVD reconstruction, degree-3 polynomial RKHS distance, and delay-trajectory step smoothness).
- Orthogonal-complement (`1^\perp`) projection, sensor-aligned and Helmert-subspace-whitened Page CUSUM accumulators, and token-bucket compute allocators.
- Dual-path spatial and 1-lag temporal covariance/correlation diagnostics with Ledoit-Wolf shrinkage and empirical reference calibration.

Every alarm carries explicit mathematical grounds: which regime was active, whether the observation remained inside known regime support, which temporal or spatial structural axis departed, which sensor coordinates or sensor pairs localized the departure, and whether a regime transition occurred concurrently.

### 1.4 Three-Layer Observation Governance & Unobservability Honesty
Following [doc/architecture.md §13](../doc/architecture.md), the package enforces two strict operational boundaries:
1. **Before / During / After separation**: Structural input vocabularies (`adapters/`), core normal-structure observation and structural diagnosis (`streaming/`, `regime/`, `gate2/`), and downstream asset-specific maintenance policies remain decoupled. Furthermore, `EpisodeDiagnosisRecord.auto_suppressed` is structurally locked to `False`: diagnostic triage classifies, holds, or aggregates notifications under explicit rules without silently erasing underlying candidate episodes.
2. **Unobservable $\neq$ Normal**: Missing samples (`NaN` / `Inf`), communication gaps, duplicate or out-of-order timestamps, and under-sampled normal references (`HOLD`) are isolated into explicit operational status codes. They **never** produce a `normal_confirmed_mask = True` verdict and **never** advance or poison internal detector state.

---

## 2. Current V5.2.1 Architecture

### 2.1 System Overview

```mermaid
flowchart TD
    subgraph Before["Before Layer: Optional Structural Vocabularies (lambda3_detector.adapters)"]
        RAW["Raw Multivariate Telemetry X_raw (m x d)"] --> ADP["Fault-Agnostic Adapters (optional)<br/>vibration_features / extract_cycle_phase_features"]
    end

    ADP --> GUARD["Operational Input & Reference Health Guard<br/>NaN/Inf, ID/timestamp monotonicity, comm-loss gap, reference sufficiency"]
    RAW --> GUARD

    GUARD -->|"Rejected / Held rows<br/>(normal_confirmed = False)"| OPSTAT["Explicit Operational Status<br/>UNOBSERVABLE_* / REJECTED_* / HOLD"]
    GUARD -->|"Valid observable frames"| G1["Frozen Gate 1: StatefulGate1Engine (RegimeAwareDetector)<br/>1000-frame ring + K-Regime GMM + ll_floor + 6 Causal Scorers + tau_k"]

    G1 -->|"regimes, binary, unknown_mask,<br/>score, severity_margin, fired_scorers"| G2_CU["Gate 2 Dynamic Observer: StatefulTwoStageCUSUM<br/>Standardized 1-perp Projection BEFORE Whitening"]

    subgraph CUSUM["Adaptive Two-Stage 1-perp CUSUM (Mode E_adaptive_allocator)"]
        G2_CU --> S1["Stage 1: O(d) Sensor-Aligned 1-perp CUSUM<br/>+ Unfrozen Cumulative Excess Ledger"]
        S1 --> WAKE["Wakeup Controller (Clipped EWMA + Short CUSUM + Safety Triggers)<br/>Controls compute activation ONLY; frozen reference untouched"]
        G2_CU --> SCOUT["Coarse 16-Frame Block-Mean Exact Whitened Scout<br/>Low-slack Sub-CUSUM (subslack_k=0.25) + Whitening Gain"]
        SCOUT --> ALLOC["Coupled Base & Causal ECDF 3-Tier Extra Audit Token Buckets<br/>64-pt Reference Sketch + 192-block Causal Sliding ECDF"]
        WAKE -->|"Primary spans"| S2["Stage 2: O(d^2) Helmert Subspace-Whitened 1-perp CUSUM<br/>Bounded 128-Frame Ring (RETRO_CAP=128)"]
        ALLOC -->|"Silent-region & sub-slack audits"| S2
    end

    G1 --> LIFE_RT["Horizon-0 Real-Time Episode Lifecycle<br/>StatefulEpisodeLifecycleManager"]
    S2 -->|"Horizon-0 realtime_ratio / realtime_flagged"| LIFE_RT

    S2 -->|"Valid-clock commit hook<br/>(RETRO_MATURATION_LAG = 56)"| MATQ["Bounded 56-Frame Maturation Queue<br/>Chunk-Size-Independent Retrospective Commit (F10)"]
    G1 --> MATQ
    MATQ --> LIFE_RETRO["Retrospective V5.1-Equivalent Lifecycle<br/>StatefulEpisodeLifecycleManager"]

    subgraph Spatial["Gate 2 Structural Diagnosis: SpatialMomentDiagnosis (Mode E)"]
        RING["CausalRegimeRingBuffer<br/>Two-tier clean background vs active frames<br/>Short W=32 + Long W=max(64, 2d), saddle=2"] --> SPDIAG["Dual-Path Spatial & 1-Lag Diagnosis<br/>Path A: ZCA-Whitened Invariants<br/>Path B: Sensor Location / Var / Fisher-z Corr / Lag-1<br/>+ Multi-Reference Disagreement Ledger"]
    end

    LIFE_RT <--> Spatial
    LIFE_RETRO <--> Spatial

    LIFE_RT --> OUT_RT["Horizon-0 Real-Time Outputs<br/>gate1_*, stage1_ratio, realtime_*,<br/>diagnosed_episodes, emitted_notifications"]
    LIFE_RETRO --> OUT_RET["Retrospective V5.1 Triage Outputs<br/>retrospective_v51_episodes,<br/>retrospective_v51_decisions, retrospective_updates"]

    CKPT["Atomic Persistence & Identity Guard (F11)<br/>Outer SHA256 Corruption Check + 6-Region Identity Fingerprint<br/>(CheckpointIdentityError on mismatch)"] <--> G1
    CKPT <--> CUSUM
    CKPT <--> LIFE_RT
    CKPT <--> LIFE_RETRO
```

### 2.2 Gate 1: Normal Operating Regimes & Six Mathematical Observers
`RegimeAwareDetector` (executed statefully in `O(1)` memory by `StatefulGate1Engine`) decomposes clean normal telemetry into $K \in \{1, \dots, K_{\max}\}$ operating regimes via full-covariance Gaussian Mixture Modeling with BIC selection (subject to `min_frames_per_regime >= 50`).

- **Three-State Regime-Attributed Output (`state`)**:
  - `0`: Inside known normal regime support and within all per-regime structural thresholds (`OBSERVED_NORMAL` when Gate 2 also confirms).
  - `1`: Inside known regime support (`ll >= ll_floor`), structural departure detected (`binary == 1`).
  - `2`: Outside known normal regime support (`ll < ll_floor`, `unknown_mask == True`), signaling that the frame lies beyond the empirical support boundary of calibrated normality (`unknown_ll_percentile = 0.5%`), accompanied by a non-saturating IQR-scaled `severity_margin = (ll_floor - ll) / ll_clean_iqr`.
- **Six Causal Observers**:
  1. `StreamingJumpScorer` (`jump`): Multi-window (`W \in \{10, 30, 100, 200\}`) causal z-score of abrupt shifts on the standardized channel-mean signal $\bar{x}_t = \frac{1}{d}\mathbf{1}^\top \tilde{\mathbf{x}}_t$.
  2. `StreamingGradualScorer` (`gradual`): Multi-window (`W \in \{50, 200, 500\}`) causal half-Gaussian trend filter measuring sustained trend gradient magnitude over `W // 4` lookback rings.
  3. `StreamingStructuralDriftScorer` (`drift`): Causal local window (`W = 200`) mean displacement of $\bar{x}_t$ from the calibrated global reference mean.
  4. `StreamingReconstructionScorer` (`recon`): Delay-coordinate embedding ($W = 20$, dimension $W \cdot d$) projected onto the top-$k$ ($k = 5$) reference singular vectors; measures orthogonal reconstruction residual norm.
  5. `StreamingKernelScorer` (`kernel`): Feature-normalized degree-3 polynomial Reproducing Kernel Hilbert Space (RKHS) distance to the empirical normal distribution centroid.
  6. `StreamingStructuralScorer` (`struct`): Delay-window ($W = 20$) trajectory step-distance z-score $\|\mathbf{Z}_t - \mathbf{Z}_{t-1}\|_F$, capturing high-frequency chatter or smoothness breakdown.
- **Per-Regime Trimmed-Percentile Calibration & Familywise `combined_tau`**:
  Each scorer $s$ is calibrated per regime $k$ using trimmed 99th-percentile thresholds $\theta_{k,s}$ (`trim_fraction = 0.01`). With `calibrate_combined=True` (the frozen V5.2.1 setting), the max-ratio $r_t = \max_s (\text{raw}_{t,s} / \theta_{k_t, s})$ is re-normalized by the regime-specific 99th-percentile $\tau_{k_t}$ (`combined_tau`), correcting the 6-scorer OR-voting familywise false-alarm inflation from $\sim 6\%$ back to the designed $\sim 1\%$ normal flag rate.

### 2.3 Gate 2: Dual-Path Spatial & 1-Lag Temporal Structural Diagnosis
Earlier Gram-matrix prototypes (`DirectStructuralDiagnosis` on $W \times W$ temporal Gram matrices $X X^\top$) were invariant to orthogonal rotations in sensor space $\mathbb{R}^d$, making pure sensor-pair coupling rotations invisible and collapsing high-dimensional windows when $W < d$. `SpatialMomentDiagnosis` operates directly on spatial ($d \times d$) and 1-lag temporal moments in sensor space via two strictly separated paths:

- **Path A — Regime-Conditioned ZCA-Whitened Structural Detection**:
  Transforms window frames by the regime's regularized ZCA whitening matrix $\mathbf{\Sigma}_k^{-1/2}(\mathbf{x}_t - \boldsymbol{\mu}_k)$ and tests global departure from the identity second-moment structure (mean energy, log-variance dispersion, off-diagonal Frobenius coupling, spectral excess, and whitened 1-lag temporal Frobenius norm). Because full whitening mixes physical sensor axes, **Path A is never used to localize individual faulty sensors or pairs**.
- **Path B — Original Sensor-Coordinate Localization (Scale-Correlation Decoupled)**:
  Preserves physical sensor coordinates $j \in \{0, \dots, d-1\}$:
  - Per-sensor standardized mean shift $z_{\text{loc}, j}$ (`top_location_sensors`).
  - Per-sensor log-variance shift $z_{\text{var}, j}$ (`top_variance_sensors`).
  - Scale-decoupled pairwise correlation shift via Fisher $z$-transformation $\operatorname{atanh}(R_{ij}) - \operatorname{atanh}(R_{\text{ref}, k, ij})$, preventing single-sensor variance inflation from masquerading as a pairwise coupling fault (`top_coupling_pairs`).
  - 1-lag autocovariance shift $\Gamma_1(j, j)$ and lead-lag asymmetry $\Gamma_1(i, j) - \Gamma_1(j, i)$ (`top_temporal_sensors`, `top_temporal_pairs`).
- **Four-Channel Preservation & Multi-Reference Disagreement Ledger**:
  Location, variance, coupling, and 1-lag temporal z-scores are calibrated empirically against normal reference windows (median/MAD robust scaling against `z_threshold = 4.0`) and **never collapsed into a single scalar**. A `RegimeDisagreement` ledger evaluates the window simultaneously against the GMM-assigned regime, the translation-invariant Wishart-KL covariance-matched regime, and the prior stable regime `prev_stable_regime`. This prevents both *forward regime hijack* (a large common-mode shift misassigned to a neighboring regime, creating phantom covariance alarms) and *reverse covariance absorption* (a genuine covariance mutation absorbed by switching regime labels), while retaining the uncorrected GMM view intact.

### 2.4 Orthogonal Complement (`1^\perp`) & Adaptive Two-Stage CUSUM
Gate 1's three signal scorers (`jump`, `gradual`, `drift`) project $\tilde{\mathbf{x}}_t \in \mathbb{R}^d$ onto the 1-D common-mode subspace $\operatorname{span}(\mathbf{1}_d)$. Any differential sensor drift satisfying $\sum_{j=1}^d \delta_j = 0$ lies in the $(d-1)$-dimensional orthogonal complement $\mathbf{1}^\perp$—the exact nullspace of those scorers.

- **Projection-Before-Whitening Invariance**:
  Gate 1's nullspace is defined in Gate 1's standardized sensor coordinates, **not** in whitened coordinates. Because $\mathbf{\Sigma}_k^{-1/2} \mathbf{1}_d \neq c \mathbf{1}_d$ whenever sensors have heterogeneous correlations, whitening before projecting leaks common-mode operational shifts into the differential channel. `OrthogonalComplementCUSUM` therefore removes the common mode **first**:
  $$\mathbf{x}_{\perp, t} = \mathbf{P}_{\mathbf{1}^\perp} \mathbf{x}_t = \mathbf{x}_t - \left(\frac{1}{d}\sum_{j=1}^d x_{t,j}\right)\mathbf{1}_d$$
  and only then applies either diagonal sensor-aligned scaling (Stage 1) or exact $(d-1)$-dimensional Helmert-basis covariance whitening $\mathbf{S}_k = \mathbf{H}^\top (\mathbf{H}\mathbf{\Sigma}_k\mathbf{H}^\top + \lambda \mathbf{I}_{d-1})^{-1/2}\mathbf{H}$ (Stage 2). Both stages are mathematically invariant to arbitrary common-mode shifts $\mathbf{x}_t \mapsto \mathbf{x}_t + c_t \mathbf{1}_d$.
- **Two-Stage Compute Hierarchy (`TwoStageOrthoCUSUM` / `StatefulTwoStageCUSUM`)**:
  - **Stage 1 (`O(d)` continuous monitor)**: Runs on every valid frame in sensor-aligned $\mathbf{1}^\perp$ coordinates with frozen reference thresholds, maintaining an unfrozen cumulative excess ledger (`frozen_cumulative_ledger`) that never forgets long-horizon sub-threshold stress.
  - **Wakeup Controller**: Uses a slow, clipped per-regime EWMA (`ewma_alpha = 0.025`, `ewma_clip_sigma = 3.0`) + short-memory wakeup CUSUM (`wakeup_decay = 0.96`) + forced severe/onset triggers (`severe_z_force = 4.5`) **solely to wake Stage 2**, keeping Stage 2 idle during routine operation while never modifying frozen normal references.
  - **Stage 2 (`O(d^2)` whitened subspace monitor)**: Evaluates exact covariance-whitened $\mathbf{1}^\perp$ innovations across woken primary spans (with `warmup_frames = 20` causal lookback on a 128-frame ring) and budgeted silent-audit spans.

### 2.5 Causal Per-Regime Ring Buffer (`CausalRegimeRingBuffer`)
In high-dimensional systems (such as SMD with $d = 38$ and short diagnostic window $W_{\text{short}} = 32 < d$), single-window sample covariances are rank-deficient, and naive long windows ($W \ge 2d$) either mix multiple operating regimes during short regime visits or dilute acute short-lived faults with normal background frames.

`CausalRegimeRingBuffer` (paired with `SpatialMomentDiagnosis(estimator_mode='E_regime_ring_multiresolution')`) maintains `O(d)`-update per-regime FIFO pools strictly up to evaluation time $t$:
- **Settled Clean Background Pool**: Excludes `ring_saddle_frames = 2` regime-transition boundary chord frames and excludes all flagged alarm/unknown episode frames, preventing post-fault afterglow from poisoning background covariance baselines.
- **Active Episode Pool**: Retains unthinned active visit frames so short-window location/variance tests ($W_{\text{short}} = 32$) retain full acute sensitivity while long-window Ledoit-Wolf-shrunk coupling/temporal estimation ($W_{\text{long}} = \max(64, 2d)$) draws pure same-regime history without regime mixing.
- **Disjoint Splice Safety**: Preserves original frame timestamps across spliced ring buffers and computes 1-lag products **only** across genuinely consecutive indices (`t_idx[m+1] - t_idx[m] == 1`), eliminating synthetic jump artifacts across regime visits.

### 2.6 Coarse-to-Fine Whitened Scout & Causal Sequential Resource Allocation
Weak correlated drifts whose per-frame whitened magnitude lies below Stage 2's CUSUM slack (`slack_k = 0.5`) can evade Stage 1 without triggering primary wakeups. Mode `E_adaptive_allocator` solves this causally within a bounded compute budget:
- **Coarse 16-Frame Block-Mean Whitened Scout**: Accumulates regime-centered departures $\bar{\boldsymbol{\delta}}_m$ over $L = 16$ frames in $O(d)$ time and performs **one** $O(d^2)$ subspace-whitened matrix-vector product $\mathbf{w}_m = \sqrt{L}\,\mathbf{S}_{k_{\text{dom}}}\bar{\boldsymbol{\delta}}_m$ per block (costing $1/16 = 0.0625$ equivalent $O(d^2)$ fraction).
- **Low-Slack Multi-Block Sub-CUSUM**: Passes normalized block vectors through a multi-block frozen CUSUM with `subslack_k = 0.25` and `subslack_decay = 0.90`, breaking the single-frame `slack_k = 0.5` deadzone by $\sqrt{16} = 4\times$ SNR gain.
- **Causal Sequential Token-Bucket Allocators**:
  - *Base scout bucket* governs routine block audits within `allocator_base_stage2_budget = 0.11`.
  - *Extra silent-audit bucket* (`_CausalExtraAuditTokenBucket`, default `extra_silent_audit_budget = 0.02`) accumulates tokens strictly at `rate * m_len` from initial fill `0.0` (zero borrowing from the future), ranks block priority causally against an **anchored 64-point frozen reference sketch + 192-block sliding causal ECDF**, and dispatches audits via a **3-tier emergency reserve** (Tier 0 emergency $\ge 99.5\%$ reference sketch; Tier 1 ECDF priority above `0.25 * capacity` reserve; Tier 2 patrol only near saturation $\ge 0.88 * capacity$). Total extra spend never exceeds $\text{rate} \cdot T$ at any prefix $T$, with zero knowledge of total stream length.

### 2.7 Episode Diagnosis & Causal Notification Lifecycle
`StatefulEpisodeLifecycleManager` extracts contiguous candidate episodes (`gap_tolerance = 2` frames) across Gate 1 (`binary`, `unknown_mask`) and Gate 2 (`ortho_flagged`) in bounded `O(1)` memory—even if an episode remains open for $> 10^6$ frames—and assigns one of 10 structural mechanisms:

| Mechanism Constant | String Identifier | Structural Meaning |
|---|---|---|
| `TRANSITION_ECHO` | `'transition_echo'` | Clean operating-regime switch echo that settles into the post-switch regime without spatial/temporal structural deviation |
| `TRANSITION_PLUS_DEVIATION` | `'transition_plus_deviation'` | Regime switch accompanied by confirmed post-saddle spatial/temporal moment deviation or sustained unknown departure |
| `ISOLATED_SPIKE` | `'isolated_spike'` | $\le 2$-frame transient single-scorer impulse whose causal post-onset window remains structurally consistent |
| `COMMON_MODE_LOCATION_SHIFT` | `'common_mode_location_shift'` | Coherent shift dominated by $\operatorname{span}(\mathbf{1}_d)$ common-mode energy ($\ge 0.65$) |
| `SENSOR_VARIANCE_OR_SHIFT` | `'sensor_variance_or_shift'` | Localized sensor mean shift or variance inflation in Path B without pairwise coupling breakdown |
| `COUPLING_CHANGE` | `'coupling_change'` | Scale-decoupled pairwise correlation/covariance structure departure (`Fisher-z` / off-diagonal Frobenius) |
| `TEMPORAL_DYNAMICS_CHANGE` | `'temporal_dynamics_change'` | 1-lag autocovariance or lead-lag directional asymmetry departure |
| `DIFFERENTIAL_DRIFT` | `'differential_drift'` | Zero-sum / differential drift recovered in $\mathbf{1}^\perp$ by `TwoStageOrthoCUSUM` |
| `REGIME_DISAGREEMENT_CHIMERA` | `'regime_disagreement_chimera'` | Irreconcilable regime disagreement between GMM assignment and Wishart-KL covariance geometry |
| `UNCLASSIFIED_ALARM` | `'unclassified_alarm'` | Gate 1/Gate 2 departure without dominant single-axis spatial localization (e.g., short/held boundary) |

Under the `online_causal` lifecycle policy, each diagnosed episode receives an `EpisodeLifecycleDecision`:
- **Causal Hold (`spike_hold_frames = 2`, `echo_hold_frames = 8`)**: Holds isolated spikes and onset regime-switch echoes briefly to verify clean structural settlement (`hold_resolved_spike`, `hold_resolved_echo`) before paging operators; immediately promotes if departure persists or spatial moments deviate.
- **Ticket Coalescing**: Aggregates recurring common-mode shifts (`shift_coalesce_gap = 48`, `aggregate_shift_primary` / `aggregate_attached_update`) and multi-mechanism bursts (`multi_coalesce_gap = 16`).
- **Immediate Promotion / Escalation**: Promotes localized coupling (`promote_spatial_coupling`), temporal (`promote_temporal_dynamics`), standard (`promote_standard`), and multi-mechanism (`escalate_multi_mechanism`) episodes with `emits_notification = True`.

---

## 3. Mathematical Foundations & Engineering Correspondence

### 3.1 Core Mathematical Operators and Their Purpose

1. **Regime Mixture Support & Unknown Floor (`RegimeAwareDetector`)**:
   $$\ell(\tilde{\mathbf{x}}_t) = \log \sum_{k=1}^{K_{\text{eff}}} \pi_k \,\mathcal{N}\!\left(\tilde{\mathbf{x}}_t \;\middle|\; \boldsymbol{\mu}_k, \mathbf{\Sigma}_k\right), \qquad u_t = \mathbb{I}\!\left[\ell(\tilde{\mathbf{x}}_t) < \ell_{\text{floor}}\right], \qquad m_t = \frac{\ell_{\text{floor}} - \ell(\tilde{\mathbf{x}}_t)}{\operatorname{IQR}(\ell_{\text{clean}})}$$
   *Purpose*: Separates "abnormal within a known operating mode" from "operating in an unmodeled regime where per-regime thresholds have no statistical support."

2. **Exact Constant-Memory Degree-3 Polynomial RKHS Reformulation (`StatefulGate1Engine`)**:
   For `StreamingKernelScorer` with $k(\mathbf{u}, \mathbf{v}) = (\mathbf{u}^\top \mathbf{v} + c)^3$ over $N_{\text{cal}}$ reference frames, naive evaluation costs $O(N_{\text{cal}} d)$ per frame and retains all $N_{\text{cal}} \times d$ calibration vectors. Expanding the cubic polynomial yields an **exact** algebraic identity in terms of three precomputed reference moments $\boldsymbol{\mu}_1 \in \mathbb{R}^d$, $\mathbf{M}_2 \in \mathbb{R}^{d \times d}$, and $\mathbf{M}_3 \in \mathbb{R}^{d^2 \times d}$:
   $$\frac{1}{N_{\text{cal}}}\sum_{i=1}^{N_{\text{cal}}} (\mathbf{y}^\top \mathbf{y}_i + c)^3 = c^3 + 3c^2 \mathbf{y}^\top \boldsymbol{\mu}_1 + 3c\,\mathbf{y}^\top \mathbf{M}_2 \mathbf{y} + (\mathbf{y} \otimes \mathbf{y})^\top \mathbf{M}_3 \mathbf{y}$$
   *Purpose*: Eliminates $O(N_{\text{cal}})$ per-frame scan latency during streaming inference while reproducing batch RKHS distances to IEEE-754 floating-point precision.

3. **Helmert Subspace Whitening on $\mathbf{1}^\perp$ (`OrthogonalComplementCUSUM`)**:
   Let $\mathbf{H} \in \mathbb{R}^{(d-1) \times d}$ be the orthonormal Helmert basis satisfying $\mathbf{H}\mathbf{1}_d = \mathbf{0}$ and $\mathbf{H}\mathbf{H}^\top = \mathbf{I}_{d-1}$, $\mathbf{H}^\top\mathbf{H} = \mathbf{P}_{\mathbf{1}^\perp}$. The Stage-2 subspace-whitening operator for regime $k$ is:
   $$\mathbf{S}_k = \mathbf{H}^\top \left(\mathbf{H}\mathbf{\Sigma}_k\mathbf{H}^\top + \lambda \mathbf{I}_{d-1}\right)^{-1/2} \mathbf{H}, \qquad \mathbf{z}_{2,t} = \mathbf{S}_{k_t}(\mathbf{x}_t - \boldsymbol{\mu}_{k_t})$$
   followed by leaky two-sided Page CUSUM recursion $g_{t,j}^{\pm} = \max\!\left(0,\; \gamma g_{t-1,j}^{\pm} \pm z_{t,j} - \kappa\right)$ with $\gamma = 0.995, \kappa = 0.5$.
   *Purpose*: Inverts the covariance strictly *inside* $\mathbf{1}^\perp$ (avoiding rank deficiency from $\mathbf{P}_{\mathbf{1}^\perp}\mathbf{\Sigma}_k\mathbf{P}_{\mathbf{1}^\perp}$'s zero eigenvalue along $\mathbf{1}_d$) while mapping innovations back into sensor-aligned coordinates $\mathbb{R}^d$.

4. **Oracle-Approximating Ledoit-Wolf Shrinkage & Scale-Decoupled Fisher-$z$ Coupling (`SpatialMomentDiagnosis`)**:
   $$\hat{\mathbf{\Sigma}}_{\text{shrunk}} = (1 - \hat{\alpha})\,\hat{\mathbf{S}} + \hat{\alpha}\,\frac{\operatorname{tr}(\hat{\mathbf{S}})}{d}\mathbf{I}_d, \qquad \Delta Z_{ij}^{\text{corr}} = \operatorname{atanh}\!\left(\operatorname{clip}(\hat{R}_{ij}, \pm 0.999)\right) - \operatorname{atanh}\!\left(\operatorname{clip}(R_{k,ij}^{\text{ref}}, \pm 0.999)\right)$$
   *Purpose*: Stabilizes covariance conditioning when active visit counts are comparable to $d$, and mathematically orthogonalizes pairwise correlation changes from marginal sensor variance changes.

### 3.2 Mathematical Observation to Engineering Implementation Map

| Mathematical Role | Mathematical Operator | Streaming Implementation Class / Module | Time Complexity (per frame) | Dynamic State Memory |
|---|---|---|---|---|
| Regime assignment & unknown support boundary | Full-covariance GMM Cholesky log-density $\ell(\tilde{\mathbf{x}}_t)$ vs $\ell_{\text{floor}}$ | `StatefulGate1Engine._eval_gmm_batch` (`gate2/streaming_engine.py`) wrapping `RegimeAwareDetector` (`regime/regime_detector.py`) | $O(K d^2)$ vectorized BLAS | Static Cholesky factors only |
| Multi-scale acute / trend / drift on $\operatorname{span}(\mathbf{1}_d)$ | Multi-window z-score, incremental causal Gaussian filter, local window mean | `StatefulGate1Engine` (`1024`-slot double-mirror ring + `deque(W//4)` gradient rings) replicating `StreamingJump/Gradual/StructuralDriftScorer` | $O(\sum W)$ ($W \le 500$, independent of $T$) | Fixed `1024` scalar ring + `3` deques |
| Delay-subspace & trajectory smoothness | Delay-embedding $(W=20)$ SVD orthogonal residual & 1-step Frobenius norm | `StatefulGate1Engine` replicating `StreamingReconstructionScorer` & `StreamingStructuralScorer` | $O(k W d)$ ($k=5, W=20$) | Fixed `1024 x d` double-mirror ring |
| Nonlinear distribution shape departure | Cubic polynomial RKHS MMD distance via $(\boldsymbol{\mu}_1, \mathbf{M}_2, \mathbf{M}_3)$ | `StatefulGate1Engine._eval_kernel_batch` replicating `StreamingKernelScorer` | $O(d^3)$ amortized BLAS (independent of $N_{\text{cal}}$) | Static $d^2 \times d$ tensor |
| Continuous $\mathbf{1}^\perp$ monitoring & chronic ledger | Sensor-aligned $\mathbf{1}^\perp$ leaky CUSUM + monotone excess sum | `StatefulTwoStageCUSUM` Stage 1 (`gate2/streaming_engine.py`, `gate2/ortho_cusum.py`) | $O(d)$ | $2d$ floats + 1 scalar |
| Selective covariance-whitened $\mathbf{1}^\perp$ tracking | Wakeup EWMA + 16-frame block whitened scout + 3-tier ECDF token bucket + Helmert Stage 2 | `StatefulTwoStageCUSUM` + `_CausalExtraAuditTokenBucket` (`RETRO_CAP = 128` ring) | $O(d)$ baseline + $\frac{1}{16}O(d^2)$ scout + budgeted $O(d^2)$ spans | `128 x d` ring + `192`-float ECDF deque |
| Pure-regime multi-resolution spatial & lag-1 estimation | Two-tier causal regime pools ($W_s=32, W_l=\max(64,2d)$) + Path A/B moments + disagreement ledger | `CausalRegimeRingBuffer` + `SpatialMomentDiagnosis` (`gate2/spatial_moment.py`) | $O(d)$ per-frame ring insert; $O(W_l d^2)$ only at episode close/hold | Bounded $K \times (2W_l + W_s) \times d$ pools |
| Episode segmentation, causal hold & ticket coalescing | `gap_tolerance=2` state machine, horizon-0 & `+56`-matured lifecycles | `StatefulEpisodeLifecycleManager` & `NSADStreamingEngine` (`gate2/streaming_engine.py`, `gate2/episode_triage.py`) | $O(d)$ per frame | `256 x d` tail ring + $\le 56$-item maturation queue + $O(1)$ open-episode accumulators |

---

## 4. V5.2.1 Stateful Streaming Guide & API Reference

### 4.1 Quick Start (Pure Public Package API — Verified)

The example below uses **only** `lambda3_detector` public package modules (zero imports from `tests/`), fits Gate 1 and Gate 2 purely on clean normal reference data, runs single-frame and chunked streaming, saves and verifies an identity-fingerprinted checkpoint, handles missing samples and communication loss without false-normal fabrication, and flushes trailing state.

```python
import pathlib
import tempfile
from types import SimpleNamespace
import numpy as np

from lambda3_detector.regime import RegimeAwareDetector
from lambda3_detector.gate2 import (
    CheckpointIdentityError,
    NSADStreamingEngine,
    OP_UNOBSERVABLE_MISSING,
    RegimeMoments,
    SpatialMomentDiagnosis,
    TwoStageOrthoCUSUM,
)

# 1. Clean normal reference telemetry (n_ref, d) — no fault labels or patterns
rng = np.random.default_rng(42)
d = 8
feature_names = tuple(f"sensor_{j:02d}" for j in range(d))
X_ref = rng.standard_normal((1600, d))
X_ref[:, 0] += 0.5 * np.sin(np.arange(1600) / 30.0)

# 2. Fit Frozen Gate 1 (RegimeAwareDetector) on clean normal data
det = RegimeAwareDetector(
    K="auto",
    calibrate_combined=True,
    percentile=99.0,
    threshold_method="trimmed_percentile",
    random_state=0,
)
ref_out = det.fit_predict(X_ref, np.zeros(len(X_ref), dtype=bool))
ll_ref = ref_out["log_likelihood"]
q75, q25 = np.percentile(ll_ref, [75.0, 25.0])
ll_clean_iqr = float(abs(q75 - q25)) + 1e-12
Z_ref_g1 = (X_ref - det.clean_mu) / det.clean_sd

# Package-level Gate-1 reference bundle (.det, .ll_clean_iqr, .train_norm, .feature_names)
g1_ref = SimpleNamespace(
    det=det,
    ll_clean_iqr=ll_clean_iqr,
    train_norm=Z_ref_g1,
    feature_names=feature_names,
)

# 3. Fit Gate 2 SpatialMomentDiagnosis & TwoStageOrthoCUSUM (dead-channel safe)
dead = X_ref.std(axis=0) <= 1e-8
safe_sd = np.where(dead, 1.0, det.clean_sd)
Z_ref = (X_ref - det.clean_mu) / safe_sd
ref_regimes = det.gmm.predict(Z_ref_g1).astype(np.int32)

scale_fix = np.where(dead, det.clean_sd / safe_sd, 1.0)
covs = np.asarray(det.gmm.covariances_).copy()
if np.any(dead):
    covs = covs * (scale_fix[None, :, None] * scale_fix[None, None, :])
moments = RegimeMoments.from_means_covs(
    np.asarray(det.gmm.means_) * scale_fix[None, :],
    covs,
    np.asarray(det.gmm.weights_),
    reg_lambda=1e-3,
)

spatial_diag = SpatialMomentDiagnosis(
    moments=moments,
    min_reference_windows=30,
    z_threshold=4.0,
    estimator_mode="E_regime_ring_multiresolution",
    base_window_size=32,
    long_window_size=max(64, 2 * d),
    ring_saddle_frames=2,
).fit([Z_ref], reference_regimes=[ref_regimes])

cusum_blocks = [Z_ref[i : i + 2000] for i in range(0, len(Z_ref), 2000)]
regime_blocks = [ref_regimes[i : i + 2000] for i in range(0, len(ref_regimes), 2000)]
cusum_model = TwoStageOrthoCUSUM().fit(
    cusum_blocks, moments=moments, reference_regimes=regime_blocks
)

# 4. Construct NSADStreamingEngine (V5.2.1) with causal reference lookback tails
engine = NSADStreamingEngine(
    g1_ref,
    cusum_model,
    spatial_diag,
    wakeup_mode="E_adaptive_allocator",
    extra_silent_audit_budget=0.02,
    gate2_mu=det.clean_mu,
    gate2_sd=safe_sd,
    feature_names=feature_names,
    cusum_lookback_X=Z_ref[-64:],
    cusum_lookback_regimes=ref_regimes[-64:],
    ring_lookback_X=Z_ref[-512:],
    ring_lookback_regimes=ref_regimes[-512:],
    expected_sampling_interval=1.0,
)

# 5. Stream single frames and variable-size chunks
X_live = rng.standard_normal((320, d))
X_live[:, 0] += 0.5 * np.sin(np.arange(1600, 1920) / 30.0)
X_live[120:165, 3] += 4.0   # sustained single-sensor structural departure
X_live[210, 2] = np.nan     # missing sample (must never be reported as normal)

res_f0 = engine.step_frame(X_live[0], frame_id=0, timestamp=0.0)
res_c1 = engine.process_chunk(
    X_live[1:180],
    frame_ids=np.arange(1, 180),
    timestamps=np.arange(1.0, 180.0),
)

# 6. Atomic checkpoint save & F11 6-region identity verification on restore
with tempfile.TemporaryDirectory() as tmpdir:
    ckpt = pathlib.Path(tmpdir) / "plant_unit_01.ckpt"
    digest = engine.save_checkpoint(ckpt, include_fitted_models=True)

    # Permuted feature schema is explicitly rejected before any state mutation
    swapped_names = (feature_names[1], feature_names[0]) + feature_names[2:]
    try:
        NSADStreamingEngine.load_checkpoint(ckpt, expected_feature_names=swapped_names)
    except CheckpointIdentityError:
        pass  # expected rejection

    engine = NSADStreamingEngine.load_checkpoint(
        ckpt,
        expected_feature_names=feature_names,
        expected_config={"extra_silent_audit_budget": 0.02},
    )

# 7. Record communication outage, ingest remaining stream, and flush finite tail
engine.notify_comm_loss(current_timestamp=190.0, reason="heartbeat_timeout")
res_c2 = engine.process_chunk(
    X_live[180:],
    frame_ids=np.arange(180, 320),
    timestamps=np.arange(200.0, 340.0),
)
final_tail = engine.flush()

assert res_c2.operational_status[210 - 180] == OP_UNOBSERVABLE_MISSING
assert not bool(res_c2.normal_confirmed_mask[210 - 180])
summary = engine.operational_summary()
```

### 4.2 Reference Model Construction & Evaluation-Harness Dependency Disclosure

`NSADStreamingEngine` accepts three fitted reference objects `(g1_model, ts_model, spatial_diag)`. It is essential not to conflate the **public package API** (`lambda3_detector.*`) with **benchmark evaluation wrappers** (`tests/smd/*`):

1. **Public Package Interface (`g1_model` contract in `StatefulGate1Engine`)**:
   - Passing a fitted `RegimeAwareDetector` directly uses `ll_clean_iqr = 1.0` for `gate1_severity_margin`.
   - Passing any lightweight container with `.det` (`RegimeAwareDetector`), `.ll_clean_iqr` (`float`), optional `.train_norm` (`np.ndarray` for automatic 1000-frame Gate 1 lookback warm-up), and optional `.feature_names` (`Tuple[str, ...]`)—such as `SimpleNamespace` in §4.1—enables full IQR-standardized unknown severity margins and automatic Gate 1 ring warm-up using **only** `lambda3_detector`.
2. **Explicit Disclosure of Evaluation-Harness Reference Builders (`tests/smd/`)**:
   In the SMD and V5.1/V5.2/V5.2.1 benchmark harnesses (`tests/gate2/experiments/*`), Gate 1 reference construction uses two helper classes located in the test harness tree rather than `lambda3_detector/`:
   - [`tests.smd.nsad_wrapper.FrozenNSAD`](../tests/smd/nsad_wrapper.py) and `ChunkedKernelScorer`: Separates `fit(train)` from `predict(test)`, computes `.ll_clean_iqr` and `.train_norm`, and evaluates the calibration-time degree-3 polynomial Gram mean $\frac{1}{N^2}\sum_{i,j} K(\mathbf{x}_i, \mathbf{x}_j)$ in `2048 x 2048` blocks. Standard `StreamingKernelScorer.calibrate` materializes the full $N \times N$ Gram matrix during `.fit_predict()`, which is fast for $N \lesssim 5{,}000$ (~200 MB) but requires ~4–6.6 GB at $N \approx 28{,}000$. (Once calibrated, online inference inside `StatefulGate1Engine` always uses the constant-memory $(\boldsymbol{\mu}_1, \mathbf{M}_2, \mathbf{M}_3)$ tensor reformulation regardless of how `det` was fitted.)
   - [`tests.smd.phase2a.block_nsad.BlockNSAD`](../tests/smd/phase2a/block_nsad.py): Fits `RegimeAwareDetector` across *multiple disjoint contiguous normal blocks* `[block_1, block_2, ...]` so time-dependent scorers (`jump`, `gradual`, `drift`, `recon`, `struct`) never look back across a splice boundary between non-contiguous healthy segments. On a single contiguous training block, `BlockNSAD.fit_blocks([X_ref])` is mathematically equivalent to `FrozenNSAD.fit(X_ref)`.
   - *Production integration note*: Applications fitting on large ($N > 10{,}000$) or multi-segment disconnected healthy archives should either segment calibration windows without cross-boundary lookback (following `BlockNSAD`) or port `BlockNSAD` / `ChunkedKernelScorer` into their commissioning pipeline rather than importing `tests/` in production services.

### 4.3 `NSADStreamingEngine` API Summary

| Method / Property | Signature & Role |
|---|---|
| `__init__` | `NSADStreamingEngine(g1_model, ts_model, spatial_diag, *, wakeup_mode='E_adaptive_allocator', extra_silent_audit_budget=0.02, target_total_budget=None, gate2_mu=None, gate2_sd=None, feature_names=None, gate1_lookback_norm=None, cusum_lookback_X=None, cusum_lookback_regimes=None, ring_lookback_X=None, ring_lookback_regimes=None, nonfire_exclude_gate1_binary=True, pass_unknown_to_cusum=True, enable_retrospective_v51_triage=True, expected_sampling_interval=1.0, comm_loss_gap_multiplier=3.5, saddle_frames=3, spike_hold_frames=2, echo_hold_frames=8)` |
| `step_frame` | `step_frame(x_raw, *, frame_id=None, timestamp=None) -> StreamingEngineChunkResult` — Ingests a single `(d,)` raw observation frame statefully (delegates to `process_chunk(x_raw[None, :])`). |
| `process_chunk` | `process_chunk(X_raw, *, frame_ids=None, timestamps=None) -> StreamingEngineChunkResult` — Ingests `(m, d)` frames across arbitrary chunk boundaries (`m = 1` to whole-stream batches) with identical internal state evolution. **Note**: If explicit `frame_ids` / `timestamps` are used, keep passing monotonic IDs/timestamps consistently across restarts (do not mix explicit IDs with auto-generated `0..m-1` IDs). |
| `notify_comm_loss` | `notify_comm_loss(current_timestamp, reason='heartbeat_timeout') -> dict` — Records an explicit telemetry outage (`OP_COMM_LOSS_GAP`, `is_observable=False`, `normal_confirmed=False`) without advancing detector state or fabricating normal frames. |
| `flush` | `flush() -> dict` — Evaluates any trailing partial scout block ($\ge 4$ frames), drains the remaining $\le 56$ items in `_retro_maturation_queue`, and finalizes any open/pending real-time and retrospective episodes at finite-stream termination. |
| `save_checkpoint` | `save_checkpoint(path, *, include_fitted_models=True) -> str` — Atomically writes (`tmp` + `replace`) engine state, 6-region identity fingerprints, and optional lambda-free Gate 1/2 models; returns outer SHA256 hex digest. |
| `load_checkpoint` | `NSADStreamingEngine.load_checkpoint(path, *, fitted_models=None, expected_config=None, expected_feature_names=None) -> NSADStreamingEngine` — Verifies outer SHA256 integrity and 6-region identity before restoring state. |
| `get_state_dict` / `load_state_dict` | In-memory state serialization and atomic identity-verified restoration onto an existing `NSADStreamingEngine` instance. |
| `get_identity_fingerprint` | Returns structured `dict` containing `schema_version`, `n_features`, `feature_names`, the 6 domain SHA256 digests, and `composite_sha256`. |
| `operational_summary` / `state_memory_bytes` | Returns cumulative valid frames, operational status counts, compute fractions (`cumulative_stage2_active_fraction`, `cumulative_equivalent_od2_fraction`, `cumulative_extra_audit_fraction`), notification counts, and dynamic state byte size. |

### 4.4 Real-Time Output vs. Retrospective Re-Analysis (and Causality vs. Delivery Timing)

`StreamingEngineChunkResult` carries **two distinct output channels** that serve different operational roles and must never be conflated:

| Property | Real-Time Channel (Primary Operator Channel) | Retrospective Re-Analysis Channel (V5.1 Batch Equivalence) |
|---|---|---|
| **Result Fields** | `gate1_*`, `stage1_ratio`, `realtime_stage2_ratio`, `realtime_ratio`, `realtime_flagged`, `realtime_stage2_flagged`, `realtime_audit_flagged`, `in_candidate_episode_mask`, `in_notification_hold_mask`, `diagnosed_episodes`, `lifecycle_decisions`, `emitted_notifications` | `retrospective_v51_episodes`, `retrospective_v51_decisions`, `retrospective_updates` |
| **Causal Horizon** | **Horizon 0** — uses strictly frames $\le t$; zero dependence on future frames | **Valid-Clock Maturation Lag `RETRO_MATURATION_LAG = 56`** — incorporates bounded Stage-2 warmup/scout/sub-slack lookback writes within $\le 56$ valid frames |
| **Commit Mechanism** | Emitted immediately during `process_chunk` Pass 3 & Pass 4 | Committed frame-synchronously inside `StatefulTwoStageCUSUM.process_chunk` via `on_frame_committed` whenever `v_t - item.v_t >= 56` (completely decoupled from caller chunk size `m`; F10 fix) |
| **V5.1 Batch Counterpart** | Framewise `realtime_*` arrays match `TwoStageOrthoCUSUM.score_series`; episode triage has no offline counterpart because batch `diagnose_episodes` reads matured `flagged` | Reproduces offline V5.1 `diagnose_episodes` + `simulate_episode_management(policy_mode='online_causal')` **identically across all chunk sizes** once `flush()` is included |

> **Critical Distinction — Horizon-0 Decision Causality vs. Notification Delivery Latency**
> 1. **Frame-level observation arrays** (`gate1_binary`, `gate1_unknown_mask`, `realtime_flagged`, `realtime_ratio`) are emitted at **zero lag** on the exact frame $t$ they are ingested.
> 2. **Episode lifecycle decisions** (`lifecycle_decisions`, `emitted_notifications`) operate on *candidate episodes*. When an episode opens at `start_frame` $a$, the `online_causal` policy may place an isolated spike (`spike_hold_frames = 2`) or regime-switch echo (`echo_hold_frames = 8`) into a brief causal hold, and finalizes the `EpisodeDiagnosisRecord` once post-onset settlement completes (or when the episode closes / `flush()` runs).
> 3. In `EpisodeLifecycleDecision`, `notification_frame` records the **attributed causal decision frame** ($t \ge a$), whereas physical delivery of the Python object occurs in the chunk where episode finalization completes. Therefore:
>    - A notification is **never** delivered before its recorded `notification_frame` (`delivery_last_index >= notification_frame`).
>    - Delivery order across episodes of different durations is **not** identical to onset or attribution order.
>    - Retrospective channel lag (`end_frame + 56` valid frames) is a **retrospective reporting maturation delay**, not a real-time detection delay.

### 4.5 Checkpointing, Process Restarts & 6-Region Identity Guarantee (F11)

`save_checkpoint` (`CHECKPOINT_FORMAT_VERSION = 'nsad_v5.2.1_stateful_streaming_v2'`) persists all 8 stateful subsystems (`StatefulGate1Engine` ring & trend deques, `StatefulTwoStageCUSUM` accumulators, 128-frame Stage-2 ring, partial scout block, base & extra token buckets, causal ECDF history, real-time & retrospective `StatefulEpisodeLifecycleManager` rings/tickets, and `_retro_maturation_queue`) so an OS process restart continues **bit-identically** to an uninterrupted stream.

To prevent silent state corruption from loading a checkpoint against incompatible models or settings, V5.2.1 embeds a deterministic, `PYTHONHASHSEED`-independent fingerprint (`IDENTITY_SCHEMA_VERSION = 'nsad_v5.2.1_identity_v1'`) verified across **six regions**:

1. `gate1_model_sha256`: Gate 1 dimensionality, `K_eff`, GMM weights/means/covariances/Cholesky factors, floor PCA/GMM, and all 6 scorers' structural configurations and basis matrices.
2. `cusum_model_sha256`: `TwoStageOrthoCUSUM` hyperparameters, Stage-1 `_mu_perp` / `_inv_tau`, Stage-2 Helmert `_sub_op`, and `RegimeMoments`.
3. `spatial_model_sha256`: `SpatialMomentDiagnosis` estimator mode, window/saddle parameters, `_n_ref`, `RegimeMoments`, and recursive long-window diagnostic structure.
4. `calibration_state_sha256`: All empirical thresholds (`thresholds_per_regime`, `combined_tau`, `ll_floor`, `ll_clean_iqr`, `clean_mu`, `clean_sd`, Stage-1/2/wakeup/sub-slack/scout thresholds, reference priority sketches, and Path A/B empirical location/scale statistics)—sensitive down to a **1-ULP** change.
5. `observation_config_sha256`: Runtime observation kwargs (`wakeup_mode`, `extra_silent_audit_budget`, `target_total_budget`, sampling/gap settings, hold durations), `RETRO_MATURATION_LAG`, `gate2_mu`, `gate2_sd`, and `scorer_names`.
6. `feature_order_sha256`: `n_features`, ordered `feature_names`, and ordered per-channel coordinate vectors across Gate 1, Gate 2 standardization, CUSUM, and Spatial Diagnosis.

**Atomic Restore Order & Trust-Boundary Scope**:
- On `load_checkpoint`, validation checks: envelope version $\to$ outer SHA256 corruption digest $\to$ identity schema version $\to$ upfront `feature_count` check (raising `CheckpointIdentityError` rather than an incidental NumPy broadcast error) $\to$ engine construction $\to$ `load_state_dict` 6-region & composite verification **before mutating a single byte of live state**.
- **Trusted Storage Requirement**: Checkpoints use Python `pickle` and unkeyed SHA256. Outer SHA256 detects accidental storage/transport corruption, and `identity_fingerprint` prevents operational model/config/schema mix-ups; neither provides cryptographic authenticity against an adversary with write access to the checkpoint file who modifies the payload and recomputes digests. Only the engine's dedicated service account may have write permission to the checkpoint directory.
- **Physical Sensor Wiring Scope**: Supplying `feature_names` makes renamed or permuted column schemas detectable on restore, whereas omitting `feature_names` leaves `feature_names=None`. Even with `feature_names` supplied, software checkpointing cannot detect two physical sensor cables swapped upstream of the data-acquisition interface.

### 4.6 Missing Data, Communication Loss & Unobservable State Semantics

Every row $i \in \{0, \dots, m-1\}$ in `StreamingEngineChunkResult` is assigned one of 8 explicit `operational_status` codes:

| Status Constant (`lambda3_detector.gate2`) | `observable_mask` | `hold_mask` | `normal_confirmed_mask` | Advances Detector State? | Condition |
|---|---|---|---|---|---|
| `OP_OBSERVED_NORMAL` (`'OBSERVED_NORMAL'`) | `True` | `False` | **`True`** | Yes | Finite valid frame, sufficient reference, `gate1_binary == 0`, `~gate1_unknown_mask`, and `~realtime_flagged` |
| `OP_OBSERVED_ALARM` (`'OBSERVED_ALARM'`) | `True` | `False` | `False` | Yes | Valid frame flagged by Gate 1 (`binary == 1`) or Gate 2 (`realtime_flagged`) |
| `OP_OBSERVED_UNKNOWN_REGIME` (`'OBSERVED_UNKNOWN_REGIME'`) | `True` | `False` | `False` | Yes | Valid frame outside known normal support (`ll < ll_floor`) without binary/CUSUM flag |
| `OP_REFERENCE_INSUFFICIENT_HOLD` (`'REFERENCE_INSUFFICIENT_HOLD'`) | `False` | **`True`** | `False` | No (watermarks only) | Gate 1 or `SpatialMomentDiagnosis` reference window count is below minimum threshold (`HOLD`) |
| `OP_UNOBSERVABLE_MISSING` (`'UNOBSERVABLE_MISSING_VALUE'`) | `False` | `False` | `False` | No (watermarks only) | Any `NaN`/`Inf` sensor value, non-finite timestamp, or input column count $\neq d$ |
| `OP_REJECTED_DUPLICATE` (`'REJECTED_DUPLICATE_INPUT'`) | `False` | `False` | `False` | No | `frame_id == last_frame_id` or `timestamp == last_timestamp` |
| `OP_REJECTED_OUT_OF_ORDER` (`'REJECTED_OUT_OF_ORDER'`) | `False` | `False` | `False` | No | `frame_id < last_frame_id` or `timestamp < last_timestamp` |
| `OP_COMM_LOSS_GAP` (`'COMM_LOSS_GAP'`) | Event / Counter | — | `False` | No | Recorded in `comm_loss_events` & `op_counts` when $\Delta t > \text{multiplier} \cdot \Delta t_{\text{expected}}$ or via `notify_comm_loss()` |

Rejected/unobservable rows emit `NaN` on continuous score arrays and `False`/`0`/`-1` on boolean/regime arrays, and leave internal Gate 1/Gate 2 state identical to a stream in which those corrupted rows never arrived.

---

## 5. Independent Verification, Performance & PoC Conditions

### 5.1 PR #35 Final Independent Verification Summary

NSAD `v5.2.1` underwent pre-registered independent QA in PR #35 ([doc/explorations/v521_release_qa.md](../doc/explorations/v521_release_qa.md)), where independent harnesses and 33 independent tests (`tests/gate2/test_v521_f10_f11_independent.py`) evaluated the frozen implementation without treating developer regression tests as evidence:

- **F10 (Chunk Independence of Retrospective Re-Analysis) — `CLOSED`**:
  - **Synthetic Sweep (`38 / 38` schedules equivalent)**: Exact agreement with the frozen V5.1 batch oracle across 38 chunk schedules—including all 7 PR #33 counterexamples (`fixed112`, `fixed128`, `fixed333`, `fixed900`, `random1`, `random3`, `boundary_in_every_anomaly`), threshold-straddling sizes (`55, 56, 57` around `RETRO_MATURATION_LAG=56`; `127, 128, 129` around `RETRO_CAP=128`), and large chunks (`256, 500, 1000, 2048`, full series).
  - **24-Machine SMD Real-Data Confirmation (`72 / 72` runs equivalent)**: Across the 24 held-out SMD confirmation machines ($d = 38$, `613,634` test frames total; the 4 exploratory machines `machine-1-4`, `2-3`, `2-8`, `3-4` remained hard-blocked in code), `fixed64`, `fixed500`, and adversarial `random` (`1..400`) achieved **48/48** fixed-vs-oracle, **24/24** random-vs-oracle, and **24/24** fixed-vs-random equivalence (resolving all 36 divergent runs from V5.2).
  - **Valid-Clock Maturation & Eviction Guard**: `0` releases prior to `t + 56` valid frames, `0` chunk-granularity release discrepancies against the 1-frame reference clock, `16 / 16` chunk-invariant fault injections (`NaN`/`Inf`, dropped rows, `notify_comm_loss`, duplicate/out-of-order IDs) inside the 56-frame maturation window, `3 / 3` identical cross-process `subprocess` restarts inside the window, and **`0` eviction-guard exceptions** across every synthetic, fault, restart, and real-data run.
- **F11 (Checkpoint & Model Identity) — `CLOSED`**:
  - **`11 / 11` independent region mutations rejected** with `CheckpointIdentityError` for both `include_fitted_models=True` and `False` (same-dimension refitted Gate 1 / CUSUM / Spatial models, **1-ULP** threshold perturbations, `extra_silent_audit_budget` and `wakeup_mode` changes, **1-ULP** `gate2_mu` perturbation, transposed/renamed `feature_names`, and `n_features` mismatch), with **byte-for-byte zero state mutation** on rejection and deterministic cross-process restoration.
- **Non-Regression & Test Suite — `PASS` (`356 passed, 0 failed`)**:
  - Side-by-side execution against `v5.2-frozen` (`44ad3bf`) loaded directly from `git` confirmed **bit-identical** outputs across all 18 real-time arrays and real-time notifications on `5 / 5` schedules, `5 / 5` counterfactual-future causality tests, `0.0` extra-audit budget overrun frames, and byte-identical V5.1 mathematical core files (`ortho_cusum.py` `73502639a52be83b`, `spatial_moment.py` `b64de7e6e1837b4b`, `episode_triage.py` `30dfb58c25acedd6`, `direct_structural.py` `142df04c078189f0`).
  - Full Gate 2 test suite (`pytest tests/gate2 -q`): **356 passed, 0 failed**.

### 5.2 Measured Throughput, Latency Distribution & State Memory

Independent measurements on the V5.2.1 path from PR #35 §8.1 (`NSADStreamingEngine` end-to-end including Gate 1, Gate 2 CUSUM, real-time & retrospective episode lifecycles; single Linux container process, single-threaded BLAS `OMP/OPENBLAS/MKL_NUM_THREADS=1`, chunk size `64`, `wakeup_mode='E_adaptive_allocator'`, `extra_silent_audit_budget=0.02`; single-frame latency measured via `step_frame()` over `20,000` frames):

| Metric | $d = 12$ (`100,000` frames) | $d = 38$ (`25,000` frames) |
|---|---|---|
| **Chunked Throughput (`chunk = 64`)** | **4,026 frames/s** (`24.84 s` wall) | **3,381 frames/s** (`7.39 s` wall) |
| **Single-Frame Throughput (`step_frame`)** | **2,420 frames/s** | **2,112 frames/s** |
| **Single-Frame Latency — Median (`p50`)** | **0.324 ms** | **0.353 ms** |
| **Single-Frame Latency — `p95` / `p99` / `max`** | `0.748 ms` / `1.97 ms` / `6.08 ms` | `0.838 ms` / `3.49 ms` / `12.40 ms` |
| **Dynamic State Memory (final / peak-to-peak)** | `537.5 KB` / `110.6 KB` | `1,627.9 KB` / `259.0 KB` (`2.53–4.38 MB` on 24 SMD machines) |
| **State Memory OLS Slope ($\pm$ SE)** | **`+495 ± 1,467 B / 100k frames`** | **`−28,732 ± 37,257 B / 100k frames`** |
| **Maturation Queue Max Depth / Budget Overrun** | `56` entries / `0.0` overrun frames | `56` entries / `0.0` overrun frames |

*Interpretation & Measurement Boundary*: Both OLS state-memory slopes lie well within one standard error of zero (confirming bounded `O(1)` dynamic state with no detectable growth over time, consistent with the 1.05M-frame endurance audit in [doc/explorations/v52_final_qa.md](../doc/explorations/v52_final_qa.md)). Throughput and latency numbers characterize order-of-magnitude single-core performance in the validation container (thousands of frames/s and sub-millisecond median frame latency at $d = 12\text{--}38$); they are **not** a hardware-independent real-time SLA guarantee.

### 5.3 Settled Applicability Boundaries & Mandatory PoC Operational Conditions

1. **Settled Design & Applicability Boundaries (F8 & F9)**:
   - **Compute Budget (`F8`)**: Under the frozen V5.1/V5.2.1 parameters on SMD ($d = 38$), measured total `equivalent_od2` fraction (active Stage-2 frames + $1/16$ coarse scout cost) is `0.4301` (24 confirmation machines) to `0.4859` (4 exploratory machines) against the original `< 0.40` research target, while reducing full $O(d^2)$ Stage-2 work by $> 50\%$ relative to an always-on whitened monitor.
   - **Weak-Drift Floor (`F9`)**: Under strong AR(1) autocorrelation ($\phi \ge 0.80$), differential drifts below $\sim 0.25\sigma$ L2 magnitude define the statistical observability boundary of the frozen configuration.
2. **Mandatory Conditions for Physical-Equipment PoC Deployment**:
   - **Trusted Checkpoint Storage**: Restrict write access on the checkpoint directory exclusively to the streaming service account (`pickle` + unkeyed SHA256 is an integrity/identity guard, not cryptographic authenticity).
   - **Explicit `feature_names` & Physical Wiring Verification**: Pass `feature_names` on engine construction and `expected_feature_names` on `load_checkpoint`; verify physical sensor-to-channel wiring independently at commissioning.
   - **Diagnostic Region List Interpretation**: Because `feature_order_sha256` includes ordered per-channel statistics, model or `gate2_mu` mismatches also list `feature_order` in `CheckpointIdentityError`; treat the region list as a diagnostic hint.
   - **Channel & Timing Separation in Operator UIs**: Drive immediate operator alerts from the horizon-0 real-time channel; document the `+56` valid-frame maturation reporting lag on `retrospective_v51_*` and the distinction between `notification_frame` (decision attribution) and episode-close delivery timing.
   - **Stop-and-Escalate on Eviction Guard**: Treat any `RuntimeError` from `_feed_matured_retro_item` in field operation as a stop-and-escalate integrity event rather than masking it with automatic retries.

---

## 6. Package Module Layout

```text
lambda3_detector/
├── adapters/                        # [ACTIVE — BEFORE LAYER] Fault-agnostic structural vocabularies
│   ├── __init__.py                  #   Public exports: vibration_features, extract_cycle_phase_features, ...
│   └── vibration.py                 #   Sample-rate-generic 20-D vibration/envelope/spectral-entropy adapter
│
├── streaming/                       # [ACTIVE — FROZEN GATE 1 SCORERS & TIER 0 BASELINE]
│   ├── __init__.py                  #   Exports StreamingScorer bank + Lambda3StreamingDetector
│   ├── base.py                      #   Abstract causal StreamingScorer interface
│   ├── detector.py                  #   Tier 0 zero-shot streaming detector (head-segment calibration, no regimes)
│   ├── jump_streaming.py            #   Multi-window local z-score jump observer (1-D channel mean)
│   ├── gradual_streaming.py         #   Multi-window causal half-Gaussian sustained trend observer
│   ├── drift_streaming.py           #   Local-window mean displacement observer
│   ├── reconstruction_streaming.py  #   Delay-coordinate (W=20) SVD subspace residual observer
│   ├── kernel_streaming.py          #   Polynomial / RBF RKHS empirical distribution distance observer
│   ├── structural_streaming.py      #   Delay-trajectory step-smoothness observer
│   └── periodic_streaming.py        #   Optional periodic observer (research inventory; not in default 6-scorer bank)
│
├── regime/                          # [ACTIVE — FROZEN GATE 1 REGIME ENGINE & COMMISSIONING]
│   ├── __init__.py                  #   Exports RegimeAwareDetector, UnitCommissioning, commission_unit
│   ├── regime_detector.py           #   Tier 2 RegimeAwareDetector (GMM+BIC, per-regime thresholds, tau_k, ll_floor)
│   └── commissioning.py             #   Role-bounded fleet->asset healthy-admission location/scale bridge
│
├── gate2/                           # [ACTIVE — GATE 2 STRUCTURAL DIAGNOSIS & V5.2.1 STREAMING ENGINE]
│   ├── __init__.py                  #   Unified public exports for Gate 2 & V5.2.1 streaming API
│   ├── streaming_engine.py          #   V5.2.1 NSADStreamingEngine, StatefulGate1Engine, StatefulTwoStageCUSUM,
│   │                                #     StatefulEpisodeLifecycleManager, CheckpointIdentityError, F10/F11 guards
│   ├── ortho_cusum.py               #   Frozen V5.1 OrthogonalComplementCUSUM, TwoStageOrthoCUSUM, token-bucket ECDF
│   ├── spatial_moment.py            #   Frozen V5.1 SpatialMomentDiagnosis, RegimeMoments, CausalRegimeRingBuffer
│   ├── episode_triage.py            #   Frozen V5.1 EpisodeDiagnosisRecord, EpisodeLifecycleDecision, online_causal policy
│   ├── direct_structural.py         #   Gate 2a temporal-Gram structural diagnostic & outcome constants (CONSISTENT/DEVIATION/HOLD)
│   ├── reference_health.py          #   Gate 2b normal-reference sample/conditioning sufficiency audit
│   ├── combined.py                  #   Gate 2 multi-channel (A/B/C) verdict combiner & HOLD remedies
│   ├── arms.py                      #   Stage-2 pre-registered comparative evaluation arms (M0..M4)
│   ├── quadrants.py                 #   2x2 Gate-1 vs Gate-2 concordance/discordance quadrant accounting
│   └── power.py                     #   Independent episode extraction & two-sided binomial sign-test resolution checks
│
├── features/                        # [MIXED — PROMOTED CYCLIC ADAPTER + LEGACY FEATURE EXTRACTION]
│   ├── extractor.py                 #   Contains promoted extract_cycle_phase_features + legacy batch feature extractor
│   └── optimizer.py                 #   Legacy feature-selection helper
│
├── core/                            # [LEGACY LAMBDA³ RESEARCH INVENTORY — NOT ON V5.2.1 STREAMING PATH]
│   ├── adaptive_params.py           #   Batch adaptive window/parameter heuristics
│   ├── entropy_jit.py               #   Numba-JIT entropy routines
│   ├── inverse_problem_jit.py       #   Dense Tikhonov/jump-penalized inverse problem solver
│   ├── inverse_problem_sparse_jit.py#   Sparse L-BFGS / proximal inverse problem solver
│   ├── jump_penalty_smooth_jit.py   #   Smooth jump-penalty objective kernels
│   ├── jumps_jit.py                 #   Batch jump extraction kernels
│   ├── kernels_jit.py               #   Batch kernel Gram routines
│   ├── pulsation_jit.py             #   Pulsation / synchronization metrics
│   └── topology_jit.py              #   Topological winding / charge estimators
│
├── analysis/                        # [LEGACY LAMBDA³ RESEARCH INVENTORY]
│   ├── structure_tensor.py          #   Dense batch structure-tensor analysis
│   ├── structure_tensor_sparse.py   #   Sparse batch structure-tensor analysis
│   ├── multiscale_jumps.py          #   Batch multiscale jump decomposition
│   ├── drift_detection.py           #   Batch drift analysis routines
│   └── physical_quantities.py       #   Derived structural scalar quantities
│
├── scorers/                         # [LEGACY BATCH SCORERS — PRE-STREAMING GENERATION]
│   └── base.py, jump_scorer.py, gradual_scorer.py, drift_scorer.py, hybrid_scorer.py,
│       kernel_scorer.py, structural_scorer.py, structural_drift_scorer.py,
│       polarity.py, score_integrator.py
│
├── gpu/                             # [LEGACY OPTIONAL GPU ACCELERATORS FOR BATCH INVENTORY]
│   └── backend.py, inverse_sparse_gpu.py, scorers_gpu.py
│
└── __init__.py, config.py, detector.py, detector_dual.py, io_utils.py, visualization.py
                                     #   Package-root facade preserved for backward compatibility with legacy
                                     #   Lambda3ZeroShotDetector / Lambda3DualDetector / L3Config batch callers
```

**Architectural Boundary Between Active NSAD and Legacy Lambda³ Inventory**:
Per [doc/architecture.md §13.8–§13.9](../doc/architecture.md), the live V5.2.1 observation and diagnosis engine depends **only** on `streaming/`, `regime/`, `gate2/`, and (when raw waveforms or cyclic machines require structural pre-processing) `adapters/`. The legacy `core/`, `analysis/`, `scorers/`, `gpu/`, and `detector*.py` modules are retained intact as a mathematical research inventory (candidate forensic *after-layer* consumers or future adapter candidates subject to pre-registered promotion), ensuring backward compatibility without entering the deployed streaming path.

---

## 7. Existing Research Assets, Tier Baselines & Provenance

### 7.1 Structural Input Adapters (`lambda3_detector.adapters` — Before Layer)
Promoted fault-agnostic structural vocabularies governed by the §13.2 qualification law (causal, self-calibrated on normal data, severity-preserving, zero fault-shape assumptions):

```python
from lambda3_detector.adapters import (
    vibration_features,             # 20 structural features/channel, sample-rate generic
    vibration_bands,                # multi-band spectral energy profile
    envelope_bands,                 # demodulated envelope band profile
    spectral_entropy,               # normalized power-spectrum entropy
    extract_cycle_phase_features,   # cyclic machinery: phase profile + cycle-duration timing
)
```

### 7.2 Commissioning Bridge (`lambda3_detector.regime.commission_unit`) & Strict Role Boundary
`commission_unit` maps a newly installed unit's healthy log-likelihood distribution onto a fleet reference scale using two robust scalars (median + IQR):

```python
from lambda3_detector.regime import commission_unit

cal = commission_unit(reference_ll, new_unit_healthy_ll)  # healthy commissioning window ONLY
admitted = cal.alarm_margin(unit_ll, det.ll_floor) <= 0   # healthy admission check
```

> **Measured Role Boundary (Pre-Registered — Do Not Widen)**:
> - **Valid use — Healthy Admission Calibration**: Restored designed false-alarm rates (`0.10%` vs `0.50%` target) on unseen healthy bearings from ~64 s of healthy operation at zero severity cost ([doc/preregistrations/experiment_plan_paderborn3.md §7](../doc/preregistrations/experiment_plan_paderborn3.md)).
> - **Invalid use — Failure Alarming**: On run-to-failure assets, fleet-commissioned margins delayed sustained fault detection by 11–14% of asset life or missed failures entirely because units with wider baseline IQR divide down genuine damage displacement ([doc/preregistrations/experiment_plan_ims.md §4, H3L](../doc/preregistrations/experiment_plan_ims.md)). **Failure alarms must always be calibrated against the asset's own accumulated normal history** ([doc/preregistrations/nsad_deployment_principles.md](../doc/preregistrations/nsad_deployment_principles.md)).

### 7.3 Standalone Gate 1 Tiers (`Tier 2` & `Tier 0`) and Unknown-Floor Guardrails

- **Tier 2 (`RegimeAwareDetector` standalone offline/batch evaluation)**:
  ```python
  from lambda3_detector.regime import RegimeAwareDetector

  det = RegimeAwareDetector(
      K="auto",
      calibrate_combined=True,
      # Optional density guardrails validated in frozen-transfer / Paderborn / IMS studies
      # (defaults are None to preserve exact baseline paper numbers):
      floor_holdout_fraction=0.4,   # out-of-sample ll_floor estimation (prevents in-sample percentile drift)
      floor_reduce_dims=16,         # PCA(90%) subspace density guardrail for high-d unknown floor
  )
  result = det.fit_predict(events, anomaly_mask)
  ```
- **Tier 0 (`Lambda3StreamingDetector` controlled ablation baseline)**:
  ```python
  from lambda3_detector.streaming import Lambda3StreamingDetector
  ```
  Uses the identical 6-scorer causal bank with head-segment calibration, OR voting, strict no-future-leakage, and **no regime layer**, isolating the multi-regime layer's exact contribution.

### 7.4 Legacy Lambda³ Batch Mode
Retained at the package root for historical reproducibility of pre-NSAD batch analyses (structure tensor, Tikhonov/jump-penalized inverse problem, topological charge):

```python
from lambda3_detector import Lambda3ZeroShotDetector, L3Config

result = Lambda3ZeroShotDetector(L3Config()).analyze(events)
```

*(Historical note: `lambda3_detector` originated from splitting the former monolith `lambda3_detector_v2.py`; `tests/legacy/test_split_equivalence.py` is preserved as historical inventory outside active CI suites.)*

### 7.5 Documentation, Pre-Registrations & Reproducibility Index

All evaluation runners, synthetic probes, dataset loaders, and pre-registered validation scripts reside in [`../tests/`](../tests/README.md) (which consumes `lambda3_detector` and is never imported by package modules):

- **Official V5.2.1 PoC Freeze & Release Record**: [doc/releases/v5.2.1_release_record.md](../doc/releases/v5.2.1_release_record.md)
- **V5.2.1 Final Independent QA (PR #35)**: [doc/explorations/v521_release_qa.md](../doc/explorations/v521_release_qa.md) (`tests/gate2/test_v521_f10_f11_independent.py`, `tests/gate2/experiments/v521_*.py`)
- **V5.2 Independent Streaming QA (PR #33)**: [doc/explorations/v52_final_qa.md](../doc/explorations/v52_final_qa.md) (`tests/gate2/test_v52_stateful_streaming.py`)
- **V5.1 Causal Sequential Confirmation**: [doc/explorations/v51_final_confirmation.md](../doc/explorations/v51_final_confirmation.md) (`tests/gate2/test_v51_causal_sequential.py`)
- **V5 Causal Ring & Adaptive Allocator Confirmation**: [doc/explorations/v5_independent_confirmation.md](../doc/explorations/v5_independent_confirmation.md) (`tests/gate2/test_v5_independent_confirmation.py`)
- **Three-Layer Architecture & Promotion Log**: [doc/architecture.md](../doc/architecture.md)
- **Deployment Principles & Pre-Registered Studies (#1–#6)**: [doc/preregistrations/nsad_deployment_principles.md](../doc/preregistrations/nsad_deployment_principles.md) · [doc/preregistrations/](../doc/preregistrations/)
- **Benchmark Reproduction Entry-Point Table (NAB, SKAB, TEP, SMD, Paderborn, IMS, Hydraulic)**: [tests/README.md](../tests/README.md)
