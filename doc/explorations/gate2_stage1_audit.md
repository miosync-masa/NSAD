# Stage 1 — mathematical and numerical audit of the Lambda³ diagnostic assets

**Scope.** Stage 1 of the Adaptive Two-Stage Gate development. For each mathematical observer, the
eight criteria the instruction sets: definition versus implementation, exact identities and
invariance, known counterexamples and blind spots, numerical precision and stability, response to
input deformation, redundancy and complementarity, comparability against a normal reference, and
cost. Known problems are reproduced as tests **first** and kept as the regression tests for any
later correction.

**What this document is not.** It is not a list of bugs to fix on sight. Three distinctions are kept
apart throughout, because the instruction's §4 requires it: *the mathematics is implemented*, *the
implementation is a measuring instrument*, and *the instrument adds diagnostic value*. A quantity can
pass the first and fail the second — a charge that is not an invariant — or pass both and fail the
third — a measurement that repeats one already in the vector.

**Nothing in the frozen engine is changed, and nothing can be.** A test asserts it on the source:
no module under `lambda3_detector/streaming/` imports `topology_jit`, either inverse-problem module,
`entropy_jit`, `pulsation_jit` or anything in `analysis/`. The frozen six scorers and the Lambda³
diagnostic stack are already disjoint at the import level, so a correction in the stack cannot move
a frozen number, and an import added later by gate work fails that test rather than coupling them
quietly.

**Baseline.** `nsad_baseline_m0.md` (M0, repository at `11aecd5`). **Tests.** `tests/gate2/`
(39 passing) and `tests/core/test_gate2_candidate_identities.py` (9 passing).

---

## 1. Status of the audit

| observer | audited | tests | verdict so far |
|---|---|---|---|
| topological charge, segment stability | yes | 9 | **mathematically wrong as a charge**; corrected sibling added |
| sparse Gram data fit, pair selection | yes | — | **identifiability defect** (§3.3) |
| objective vs gradient, TV / L1 / jump / jump-consistency | yes | 9 | **objective discontinuous; no analytic gradient; jump term unbounded below** |
| Topo regulariser, phase wrap, CPU vs GPU wrap | yes | — | wrap **agrees exactly**; GPU gradient denominator differs from the true derivative |
| abs-MAX composition, row normalisation | yes | — | **not a minimiser of either parent**, and normalisation is a second departure |
| entropies (Shannon, Rényi 2, Tsallis 1.5, max/min/var) | yes | 9 | **two of six outputs are one measurement** |
| FFT amplitude, intra-period phase | yes | — | complementary **only with an exogenous cycle origin** |
| pulsation energy, asymmetry | yes | 9 | **drift-blind; not length-normalised; asymmetry not invariant** |
| lagged synchronisation profile | yes | 9 | **reports a value it never attains** on negative profiles |
| latent projection into event space | yes | 12 | **sign-discarding**; invariant under the ±1 gauge subgroup only |
| score standardisation (`_standardize_scores`, `_adaptive_standardize`) | yes | 12 | **the magnitude of the anomaly is removed before any threshold sees it** |
| `explain_anomaly` | yes | 12 | **no normal reference; thresholds are window units; zero entropy reported as missing** |
| reported reconstruction error | yes | 12 | **not the functional that was minimised** |
| CPU solver iteration budget | yes | 6 | **both drivers set `maxiter` and not `maxfun`; 1 iteration at 500 frames** (§12.1) |
| `Lambda3DualDetector` | yes | 4 | **late `max(z, z)` inherits §5.1's blindness; both tracks re-seed the global RNG** (§9.6) |
| analysis cache key (`Lambda3ZeroShotDetector.analyze`) | yes | 7 | **Diagnostic Health failure: a second segment of equal shape silently returns the first's result** (§9.7) |
| anchor-type sparse Gram (proposed alternative) | yes | 5 | identity `G = gᵀK⁻¹g` **exact at exact rank**; removes the §3.3 freedom at O(n·r) pairs (§9.3) |
| CPU vs GPU solver agreement, float32 | **not attempted** | — | no GPU in this container; see §6 |

---

## 2. The topological charge

### 2.1 Definition versus implementation — the charge is not a charge

`compute_topological_charge_jit` closes the path by appending `path[0]`, which is what makes
`theta[n-1] = atan2(path[0], path[n-1])`, and then sums `theta[i+1] - theta[i]` for `i < n-1`. A
cycle of `n` phases has `n` differences; the one that closes it, `theta[0] - theta[n-1]`, is never
added. The wrapped sum over a *closed* cycle is 2π times an integer; over an open chain it is not.

| | median | max |
|---|---|---|
| \|Q − nearest integer\|, as shipped | **0.2599** | 0.4968 |
| the same with the closing difference | **0.0000** | **0.0000** (1.42e-14 worst residual) |

200 random paths of length 97. On a linear ramp the shipped value is **−0.749196** where the closed
cycle gives exactly **−1**. The quantity is a phase accumulation, not a winding number.

The right-hand row above is **not** evidence that the corrected form is well sampled. The raw
differences over a closed cycle sum to zero by telescoping, and wrapping only adds integer multiples
of 2π, so the corrected `Q` is an integer for *every* input whatever the phase resolution. The
`0.0000` is an arithmetic identity, not a measurement of quality. §9.2 records this correction and
what replaces it.

### 2.2 What was done, and what was deliberately not done

`compute_topological_charge_closed_jit` is **added**; the shipped function is **unchanged**, because
`physical_quantities`, `detector`, `detector_dual`, `features/extractor` and the batch structural and
hybrid scorers all consume its value and changing it would move every downstream number silently.
The corrected form returns the winding number **and its own integrality residual**, which is the
first instance in this work of the §4 requirement that a diagnostic carry its own quality channel:
a residual far from zero means the phase sequence was not resolved.

Two further findings are recorded and **not** fixed, because fixing them changes the function's
meaning:

- **Units.** `stability` is the standard deviation of the per-segment sums in **radians**; `Q_Lambda`
  is in **turns**. The segment sums also omit the `n_segments − 1` inter-segment differences, so on
  cos(3t) with n = 200, `sum(segments)/2π = −2.964626` against a charge of `−2.999292`. `stability`
  is therefore not a decomposition of the charge and the two cannot be combined without a conversion
  the implementation does not apply.
- **The singular point.** `atan2(0, 0) = 0` by convention, so a numerically zero path is not
  reported as undefined. A zero path with a single 1e-18 spike returns `Q = 0` with
  `stability = 0.471239`, and because the charge is invariant to positive rescaling the size of the
  spike is irrelevant — only its presence. **The corrected form's residual does not catch this
  case**, which is why integrality is not the only quality channel this observer needs.

### 2.3 Deformation response, redundancy, comparability, cost

The corrected charge is **invariant to cyclic shift** (max change 1e-9 over shifts of 1, 7, 31, 95)
— and so is the FFT amplitude spectrum (§A6.2). On that axis the two are **redundant**, which is
recorded so the dispatch map does not pair them as independent observers. Both charges are invariant
to positive rescaling, so an amplitude-only deviation is invisible to both. The shipped form is
*not* shift-invariant, because its missing step sits at a fixed index.

Comparability against a normal reference is **not established**: the charge is per-path, `paths[i]`
is a row of Λ, and the Gram data fit is invariant under `Λ → UΛ`, which mixes rows. Over 100 random
(Λ, U) pairs the per-path charge moves by up to **10.46** while the Gram is unchanged to 1.8e-15. A
per-path charge is a function of a coordinate choice the data does not make. Cost is O(n), one pass.

---

## 3. The inverse problem

### 3.1 The objective is discontinuous in Λ

The jump regulariser sets its threshold from Λ itself — `mean(|ΔΛ|) + 2.5 std(|ΔΛ|)` per path — and
then sums `jump_weight · |ΔΛ|` over the steps that exceed it. As Λ moves, a step crossing the
threshold enters the sum **at its full value**, so the objective jumps by `jump_weight · threshold`.

Walking one entry of Λ across a 3e-4 grid: largest single step **2.011**, median step **1.45e-3** —
a ratio of **1,387**. With `jump_weight = 0` the same walk has a maximum-to-median step ratio below
20. The discontinuity is the jump term's.

### 3.2 There is no analytic gradient, so a discontinuous function is differentiated numerically

`solve_inverse_problem_sparse` and the dense `structure_tensor` driver both call
`scipy.optimize.minimize(..., method='L-BFGS-B')` with **no `jac`**. SciPy therefore forms a
two-point finite-difference gradient of the objective of §3.1. Finite differences across a jump
discontinuity return the jump divided by the step size — an arbitrarily large, arbitrarily signed
number. This is the single largest numerical finding of Stage 1.

The GPU path does supply gradients, and there the inconsistency is explicit and documented in the
source: the jump term's threshold is treated as **stop-gradient**, so the GPU gradient is not the
gradient of the GPU objective either. `_smooth_sign(x, eps=1e-8)` pairs a smoothed sign with the
exact `|·|` in the objective; the error is **50 %** at |x| = 1e-8 and **9 %** at 1e-7.

**The convergence state is discarded.** `res_no` and `res_to` are read only for `.x`; `.success`,
`.nit`, `.status` and `.message` are never touched, so a solve that hit `maxiter = 1000` without
converging is indistinguishable downstream from one that converged. This is exactly the channel §4
of the instruction requires, and it is currently thrown away at the source.

### 3.3 Identifiability — the pair selection leaves a per-column rotational freedom

The module docstring claims that forcing the diagonal `(i, i)` for every frame anchors each column's
norm and so preserves identifiability. The first half is true; the second does not follow.

`compute_significant_pairs` includes: the jump vicinity × itself (dense), the jump vicinity × a
random sample of up to **50** static frames (both directions), that sample × itself, and the
diagonal for every frame. A frame that is neither in the jump vicinity nor in the sample therefore
appears in **exactly one** pair, `(i, i)`, and the sparse data fit depends on its column only through
`‖Λ[:, i]‖²`.

Measured, with a frame in that position and 50 random orthogonal rotations of its column alone:

| | data-fit change |
|---|---|
| column in no off-diagonal pair | **exactly 0.0** |
| column inside the dense jump block | up to **24.05** |

So the data constrains such a column's **norm only**; its direction is fixed entirely by TV and L1.
This is a freedom of `O(k)` **per column**, strictly larger than the global orthogonal gauge of
§A3.1, which rotates every column together. Any Gate 2 diagnostic read off such a column is reading
the regulariser's preference, not the data. The static sample is drawn with `seed = 0`, so *which*
frames are identifiable is a function of a fixed pseudo-random draw.

### 3.4 The jump-consistency term is a reward, not a penalty

`compute_jump_consistency_term` subtracts `jump_weights[i]·|ΔΛ|` at masked frames and adds
`0.1·|ΔΛ|` elsewhere. At a masked frame the term is **exactly linear with a negative coefficient**:
a step of 1, 10, 100, 1000 gives −7.60, −76.00, −760.00, −7600.00. It is unbounded below in the step
size, bounded only by the quartic growth of the data fit — and on a column of the kind in §3.3,
where the data fit sees only the norm, that bound is weak.

### 3.5 Phase wrap: CPU and GPU agree exactly

A **positive** result, recorded as one, and a correction to an earlier claim of this work that there
is "no unwrap anywhere". There is no call to `np.unwrap`, but both paths wrap explicitly: the CPU
objectives by two branches, the GPU by `raw − round(raw/2π)·2π`. Since `raw_q` is a difference of two
`atan2` values it lies in (−2π, 2π), and on that range the two forms are **identical to the last
bit** — 0 disagreements over 2,000,001 sample points.

The GPU **gradient**, however, uses `D = a² + b² + eps` with `eps = 1e-8` where the true derivative
of `atan2` has `a² + b²`. At `a = b = 1e-5` the implemented derivative is **1.96 %** of the true one;
at 1e-3 it is 99.5 %. Damping an ill-posed derivative is defensible, but it makes the gradient the
gradient of a different function than the objective reported beside it, and the discrepancy is
largest exactly where the phase is least meaningful.

### 3.6 The composition discards the fit it was optimised for

`solve_inverse_problem_sparse` ends with `L_max = maximum(|L_no|, |L_to|)` and then divides **each
row by its norm**. The sign is gone and the scale is gone. §A3.3 measured the abs-MAX step alone as
worse than **both** parents in 200/200 random trials (7.2 – 15.7 %, median 11.1 %); row normalisation
is a further, larger departure, and the returned object's data fit exceeds the better parent's by
more than 50 % on the audit problem. The published paths cannot reproduce the objective that
produced them. `L_no`, `L_to` and `L_max` are candidates for separate storage, as the instruction
suggests.

---

## 4. Pulsation and synchronisation

### 4.1 Pulsation: drift-blind, not length-normalised, and the asymmetry is not an invariant

- **Blind spot.** The threshold is `mean(|ΔΛ|) + 2 std(|ΔΛ|)` of the path's own steps, so a
  **constant-slope ramp has std 0 and produces exactly zero pulsation** — intensity, asymmetry and
  power all 0.0. A pure drift, the thing a `gradual` or `drift` axis exists to catch, is invisible
  here. A single step in a 200-frame window is detected but its power is 0.005, diluted by the
  window length.
- **Not comparable across windows.** `power = jump_intensity · n_jumps / n`, and both factors grow
  with `n` for an unchanged distribution, so the ratio does too: mean power **0.76** at n = 100,
  **1.42** at 200, **2.84** at 400, **5.24** at 800, **11.16** at 1600, **21.47** at 3200. Any Gate 2
  comparison of pulsation across windows of different length compares the lengths.
- **Scale.** Intensity and power are homogeneous of degree 1 and the jump mask is scale-invariant —
  a clean positive result. The **asymmetry is not invariant**: with the guard,
  `asymmetry(c) = c(P − N)/(c(P + N) + 1e-10)`, verified against the implementation in closed form to
  1e-14. The deviation from the epsilon-free limit is −1.03e-07 at c = 1e-6 and −1.03e-10 at
  c = 1e-3: negligible at the amplitudes these paths take, since rows are normalised to unit norm
  first, but the quantity is not an invariant and a reference comparison across differently scaled
  data would compare the guard too.
- **Two formulas, one name.** `compute_pulsation_energy_from_jumps` multiplies by `(1 + avg_tension)`
  and is handed its mask; `compute_pulsation_energy_from_path` has no tension factor and computes its
  own threshold. They are not interchangeable and the difference is not in either name.

### 4.2 Synchronisation: the profile reports a value it never attains

`calculate_sync_profile_jit` initialises `max_sync = 0.0` and only ever raises it. For a pair whose
whole profile is negative, the initialiser is returned. Measured on a perfectly anti-synchronised
pair (period 1000, lag window 5): every profile value negative, profile maximum **−0.500000**,
returned `max_sync = 0.000000` at `optimal_lag = 0` — **a value that occurs nowhere in the profile**,
at a lag chosen by the default rather than the data. An anti-synchronised pair is reported as
unsynchronised.

Two further properties:

- The statistic is `mean(a·b)`, an **unnormalised cross-moment**, not a correlation: scaling one
  series by 3 scales the whole profile by 3 (verified exactly). Two pairs are not comparable unless
  standardised first, and `max_sync` has no scale-free meaning.
- The mean at lag L averages `n − |L|` terms, so its sampling variance grows with |L| while its
  expectation does not, and the argmax drifts outward. Under independence with sparse binary series,
  `|optimal_lag| ≥ 55` of a 60-lag window occurs in **19.3 %** of trials against a uniform 9.9 % —
  **1.95×**; an equal-n re-estimate of the same statistic gave **1.60×**.
  **This attribution was wrong and is corrected in §9.5.** `P(|lag| ≥ 55)` mixes the candidate count
  into the quantity being measured, so the residual 1.60× was read as "the generic effect of an
  argmax over 121 lags" when the statistic could not separate the two. The corrected design compares
  the *per-lag density* at the ends against the middle, in which the candidate count cancels by
  construction: **1.69×** raw, falling below **1.25×** once each lag is divided by its own standard
  error. The concentration is the overlap heteroscedasticity. Lag interdependence is still not
  separated — neighbouring lags share samples — and that is a Stage 3 item, not a settled result.
- **A hypothesis that was tested and refuted**, kept as a test so it is not raised again: the scan
  `if sync_values[i] > max_sync` over ascending `i` resolves ties to the most negative lag, which
  looked like it would give the reported lag a sign preference. It does not — ties occur in **0.8 %**
  of profiles and the sign split is **0.498 / 0.499**.

Per §5 of the instruction, the profile remains an observation of **synchrony, association or
propagation candidacy**, not of causality, and nothing in this audit changes that.

---

## 5. The detector level: standardisation, explanation, projection

### 5.1 The magnitude of the anomaly is removed before any threshold sees it

`_standardize_scores` is `(s − median) / (1.5 · IQR)`, which is **exactly affine-invariant in the
window**: verified to 1e-8 under `s → a·s + b` for a ∈ {1e-6, 10, 1e6} and b up to 1e9. So the
absolute size of a deviation is discarded, and the hard-coded `> 2.0` / `> 1.0` of `explain_anomaly`
are window units, not physical ones.

In those units: 1.5 · IQR of a standard normal is **2.0235 σ**, so the "Critical" threshold is
**4.05 σ** and the "Moderate" threshold is **2.02 σ**. On a **pure-noise** window of 200,000
samples, 3.0e-5 of frames exceed 2.0 and **2.15 %** exceed 1.0 — so about one frame in fifty of a
perfectly normal window receives *"Moderate anomaly detected. Monitor adjacent events for cascading
effects."* by construction.

**The decisive case.** A window whose scores all sit at 50 + noise standardises to the **identical
array** as the noise alone — to 1e-9, at offsets of 50, 1e3 and 1e6. The ladder's verdict never
sees the offset. **No threshold on a window-standardised score can detect a uniform deviation**;
only a normal reference outside the window can. That is §A5's requirement, as a number.

Two mechanisms by which the verdict nevertheless moves without the data moving:

- **The constant set.** If IQR and standard deviation are both exactly 0 the function returns its
  input unchanged. So a constant window at 1e6 reads "Critical" and a constant window at 1.0 reads
  "Low" — the function is affine-invariant everywhere *except* on the constant set, where it is the
  identity.
- **Quantisation.** A 1e-9 ripple on an offset X is progressively destroyed as X grows:

  | X | distinct values | standardised max | verdict |
  |---|---|---|---|
  | 0 | 500 | 1.4630 | Moderate |
  | 1e5 | 230 | 1.4626 | Moderate |
  | 1e6 | 48 | 1.3846 | Moderate |
  | **1e7** | **4** | **3.2616** | **Critical** — manufactured by rounding |
  | 1e8 | 1 | 1.0000e8 | Critical — the identity branch |

  For one input family the verdict moves from noise-like to critical as a function of the offset
  alone, and at 1e7 the mechanism is float64 quantisation of the ripple.

`_adaptive_standardize` carries a third: its MAD branch and its standard-deviation branch differ by
a factor of about **8** across an infinitesimal change in the input (maximum 8.57 when MAD is
exactly 0, **69.1** when MAD is 1e-9). It also evaluates `log1p(|z| − 2)` on **every** element
because `np.where` is eager, so the call emits `invalid value encountered in log1p` on any input
with |z| < 1. The result is correct — the NaNs land in the discarded branch — but a rewrite that
stops discarding them would leak NaN into the score.

### 5.2 `explain_anomaly`

Beyond §5.1's thresholds:

- It calls `self.detect_anomalies(result, events)` — the **whole scoring pipeline** — to explain a
  **single** event index. Explaining m events costs m pipelines.
- `'jump_conditional': float(jump_entropy) if jump_entropy else None` is a **falsy-zero**: an
  entropy of exactly 0, which is the most concentrated distribution there is and therefore the most
  structured case, is reported as a missing value, indistinguishable from "not computed".
- Its topological section triggers on `|ΔΛ| > 2·std(ΔΛ)` of the path's own steps — self-referential,
  like the jump regulariser and the pulsation threshold — and reads `charge`, `stability`,
  `classification` **per path**, which §A3.1 shows is gauge-dependent. Its energetic section reads
  `paths[p][event_idx]**2`, also per path. Its entropic section reads per-path Shannon. **Three of
  the five accounts are gauge-dependent**, as Addendum A stated; this audit adds that the trigger is
  self-referential as well.
- `recommendation` is a fixed string ladder computed inside the numeric function, which is exactly
  the fusion §5 of the instruction asks to be separated: the mathematical diagnosis and its
  verbalisation are one call.

### 5.3 The reported reconstruction error is not the objective

`compute_lambda3_reconstruction_error` divides **both** Grams by their Frobenius norms before
differencing. Verified: scaling Λ by 10 changes the per-event error by 5.6e-17, and scaling the
events by 10 by the same. So the error is blind to the scale of either side and cannot see a
magnitude mismatch at all — while the objective the solver minimised is the **unnormalised** fit.
Minimising one does not minimise the other, and the published paths have in any case been abs-MAXed
and row-normalised (§3.6), which removes scale a second time.

### 5.4 The latent-to-event projection

`compute_lambda3_hybrid_tikhonov_scores` forms
`structural_component[i] = Σ_p |Λ[p, i]| · path_anomaly[p]`.

- **Sign is discarded by construction.** Flipping the sign of whole paths changes the output by
  **exactly 0.0**. Since `diag(±1)` is orthogonal, this is a *positive* result stated precisely: the
  score is **gauge-invariant under the ±1 subgroup**. Under a general rotation it is not — the
  charges and stabilities are computed from the rotated rows and move with them (§A3.1 measured up
  to 10.46), and the score then changes by more than 0.1.
- The output is **standardised within the window**: mean 0 to 1e-12 and standard deviation exactly
  1 by construction. So §5.1's conclusion applies here too — a window in which every event is
  equally anomalous scores ≈ 0.
- The `use_union=False` branch selects a "main path" by `|Σ ΔΛ|`, which **telescopes** to
  `|Λ[p, −1] − Λ[p, 0]|`: the ranking is by net displacement between the first and last frame, and
  is O(1) to compute. Not wrong, but it is not a topological quantity and the name suggests one.

---

## 6. Stage 2 classification, so far

| category | assets |
|---|---|
| **reusable as is** | the phase-wrap arithmetic (CPU and GPU agree exactly); the jump mask's scale invariance; pulsation intensity and power as degree-1 homogeneous quantities *within one window length*; the Gram, singular values, latent distances and trajectory step norms as gauge invariants (§A3.1) |
| **needs a mathematical correction** | the topological charge (done, as an added sibling); `calculate_sync_profile_jit`'s `max_sync` initialiser; `stability`'s units and its missing inter-segment steps; the jump-consistency term's sign |
| **needs a numerical correction** | an analytic gradient for the CPU solver, or an optimiser that does not assume differentiability; `_smooth_sign`'s eps against the exact `|·|`; the GPU topo gradient's `+eps` denominator; the discontinuity of the jump regulariser itself |
| **needs calibration or reference management** | pulsation power (length normalisation); the sync statistic (standardisation); **`explain_anomaly` and every window-standardised score — §5.1 shows a uniform deviation is provably invisible to them, so a reference outside the window is not an improvement but a prerequisite**; anything read off a column that is not identifiable (§3.3) |
| **redundant with another observer** | `entropies[1]` and `entropies[5]` — Rényi(2) and the normalised variance are one measurement, exact to 5.0e-16; the corrected charge and the FFT amplitude spectrum, *for cyclic shift* |
| **identifiability insufficient as a diagnostic** | every per-path functional, until gauge stability is shown (§A3.1); specifically, any quantity read off a column appearing in no off-diagonal pair (§3.3); three of `explain_anomaly`'s five accounts (§5.2) |
| **the verbalisation must be separated from the measurement** | `explain_anomaly`'s `recommendation` ladder (§5.2) |

---

## 7. Not attempted, and why

- **CPU versus GPU solver agreement, and float32.** `lambda3_detector/gpu/` requires CuPy and a CUDA
  device; this container has neither, and the Phase 2 baseline exercised the CPU path only. The two
  implementations' **phase wrap** is compared symbolically in §3.5 because that comparison needs no
  device. Everything else — the data-fit scatter kernel's atomics, the float32 reductions, the
  end-to-end agreement of the two solvers — is **unrun**, and no claim is made about it. It is the
  first item for a session with a GPU.
- **Initial-value and pair-selection dependence of the solved Λ.** The mechanism is established in
  §3.3 (a per-column freedom fixed by the regulariser) but the *magnitude* on real data is not
  measured, because that requires running the solver over many seeds on the Rack 30 features, which
  is Stage 3 work and not an audit.
- **`Lambda3DualDetector`.** Queued. `Lambda3ZeroShotDetector`'s standardisation, explanation and
  projection are audited in §5; the dual detector's own two-path composition is not, and it is the
  asset §2 of the re-integration instruction asks to keep as acute and chronic channels, so it needs
  its own pass before that reading is fixed.
- **The detector pipelines end to end on real features.** §5 audits the pure functions -- the
  standardisers, the projection, the reconstruction error, the explanation's arithmetic -- because
  those are the parts whose properties are provable. Running `analyze` and `detect_anomalies` over
  Rack 30's features to see what the composition does on real data is Stage 4 work, not an audit.
- **The abs-MAX composition on real near-minimiser pairs.** §A3.3's 200/200 result uses random Λ,
  which are not two near-minimisers of nearby objectives, so it pins the mechanism and not the
  magnitude. Measuring the magnitude needs real solver output: Stage 3.

---

## 8. What Stage 1 has established for the architecture

1. **The isolation is real and is now tested.** The frozen engine imports none of this. Gate 2 can be
   developed without touching M0.
2. **A diagnostic's own quality channel is not optional.** Three independent instances appeared in
   one pass: the charge's integrality residual, the solver's discarded convergence state, and the
   identifiability of the column a quantity is read from. §4's fourth output value — *the diagnostic
   computation did not succeed* — has concrete content.
3. **The dispatch map must stay unwritten until the response matrix is measured.** Every finding
   above is a case where a plausible table entry would have been wrong: a charge that is not an
   invariant, a pulsation that cannot see drift, a synchronisation that reports zero for perfect
   anti-synchronisation, two entropy slots that are one measurement, and a phase channel that is
   empty without an exogenous origin.
4. **"The code exists" is the weakest of the three claims.** Of fourteen observers audited, the
   mathematics is implemented in all fourteen; **ten** have a defect that disqualifies them as
   measuring instruments until corrected; and at least **two** pairs are redundant.
5. **A window-relative score cannot be a Gate 2 output.** §5.1 is the sharpest result of Stage 1 for
   the architecture: three of the stack's score paths — `_standardize_scores`,
   `_adaptive_standardize` and the hybrid projection — are affine-invariant or standardised inside
   their window, which makes a uniform deviation **provably** invisible, and makes a verdict movable
   by float64 quantisation alone. Gate 2's three channels of §3 of the instruction (equipment,
   reference, diagnostic health) cannot be built on a quantity that discards the magnitude of what
   it measures.

---

## 9. Amendments after review

Five corrections and two new observers. Each amendment is classified by **kind**, because the
audit's first pass used "defect" for things that are not the same sort of finding.

### 9.1 The taxonomy the rest of this section uses

| kind | what it means | consequence for Gate 2 |
|---|---|---|
| **arithmetic identity** | the quantity must equal something regardless of input | carries no information; must not be reported as a quality channel |
| **mathematical mismatch** | the implementation computes something other than its definition | correct it, or rename it to what it computes |
| **numerical defect** | definition and intent agree, the floating-point realisation does not | correct it; keep the old form for comparison |
| **observational blind spot** | the instrument is insensitive to a deformation **by specification** | preserve as specification; never rely on this observer alone for that deformation |
| **identifiability limit** | the data cannot determine the quantity | not repairable by better code; needs a different observation or a declared gauge |
| **applicability gap** | correct and determined, but its preconditions are unstated | state the preconditions and refuse outside them |

Reclassifying what §2–§5 recorded:

- **Pulsation's insensitivity to a constant-slope ramp is an observational blind spot, not a
  defect.** `threshold = mean(|Δ|) + 2·std(|Δ|)` and a constant slope has `std = 0`, so nothing
  exceeds it and all three outputs are exactly 0. Pulsation is an instrument for abrupt change; being
  blind to a ramp is its stated scope. The test is renamed
  `test_pulsation_is_blind_to_a_constant_slope_by_specification` and kept so that a later change
  which makes a ramp register is caught as a change of meaning. What a two-stage gate must not do is
  rely on pulsation alone to see slow drift.
- **Not length-normalised** (0.76 → 21.47 for n 100 → 3200) stays a numerical defect: nothing in the
  specification asks the power to grow with the window.
- **The asymmetry guard ε** stays a numerical defect. **The per-column rotational freedom (§3.3)**
  and **every per-path functional under the gauge (§A3.1)** stay identifiability limits. **FFT and
  intra-period phase** are an applicability gap: they need an exogenous cycle origin.

### 9.2 Topological charge: the integrality residual is arithmetic (correction)

The earlier claim — that `|Q − round(Q)|` far from zero would flag an unresolved phase sequence —
is **wrong**, and the corrected function's docstring said so. Over a closed cycle the raw phase
differences telescope to zero and `wrap` adds only integer multiples of 2π, so `Q ∈ ℤ` for every
input. Measured residual over deliberately adversarial inputs:

| input | Q | residual |
|---|---|---|
| pure noise, n = 50 | −4 | 0.0e+00 |
| pure noise, n = 3 | −1 | 0.0e+00 |
| coarse circle, n = 5 | −1 | 0.0e+00 |
| path scaled to 1e−12 | −3 | 0.0e+00 |
| span 1e−14 … 1e3 | −2 | 0.0e+00 |
| aliased, f = 33 of 64 | **−31** | 8.9e−16 |

The aliased row is the point: the residual is ~0 while `Q` is wrong by 64. `|Q|` can never exceed
`n/2`, so every frequency above the fold aliases silently — at n = 64, f = 33 → −31, f = 40 → −24,
f = 63 → −1, all with residual ~0. The docstring is corrected to state this, and the residual is
now described as a consistency check on the summation.

What replaces it is `compute_winding_quality_jit`, returning three scale-free quantities (each
divided by the mean embedded radius, so invariant to positive rescaling), reported as a **separate
channel and never folded into Q**:

| channel | f=1 | f=30 | f=31 | f=40 | f=63 | offset 0.98 | offset 1.02 |
|---|---|---|---|---|---|---|---|
| rel. point distance | 0.1026 | 0.1526 | 0.1026 | 0.5738 | 0.1026 | 0.0109 | 0.0221 |
| rel. **segment** distance | 0.0767 | 0.0150 | 0.0038 | 0.2234 | 0.0767 | **0.0091** | 0.0219 |
| max \|Δφ\|/π | 0.4980 | 0.9938 | 0.9985 | 0.8824 | 0.4980 | — | — |

Read honestly:

- **`max|Δφ|/π` flags proximity to the fold, not aliasing.** It reaches ~1 at f = 30–31, but a path
  already folded far past it reads *low* again (0.8824 at f = 40; 0.4980 at f = 63, which is
  indistinguishable from f = 1). A high value is a refusal to certify; a low value is **no
  information**.
- **The segment distance is the near-origin channel.** Displacing a unit circle across offset 1.0
  collapses the winding from −1 to 0; the segment distance falls to 0.0091 while the point distance
  is still 0.0109, so it is the quantity that moves first. Far from the origin it is large again
  (0.80 at offset 5.0) and `Q = 0` is then correct.
- The geometric channels do **not** separate aliasing, and the phase channel does **not** separate
  origin proximity. They are two different failure modes and are reported as two channels.
- **None of the three is sufficient.** Certifying the winding number of the underlying continuous
  trajectory needs a sampling condition this function cannot supply. Stated in the docstring as a
  limit, not as a to-do.

Tests: `test_stage1_corrections.py`, 7 of 22.

### 9.3 Anchor-type sparse Gram (new observer, a candidate not an adoption)

For a Gram of exact rank `r`, pick an anchor set `A` of `r` columns, let `K = G[A, A]` and
`g_i = G[A, i]`. Then

> **G_ij = g_iᵀ K⁻¹ g_j**

whenever `K` is regular, because `Λ_A(Λ_Aᵀ Λ_A)⁻¹Λ_Aᵀ` is the identity on an r-dimensional space.
Fixed as a test and measured:

| n | r | max rel. error | cond(K) | pairs `n·r + r²` | vs `n²` |
|---|---|---|---|---|---|
| 200 | 4 | 5.0e−16 | 5.6e+01 | 816 | 40,000 |
| 600 | 6 | 2.9e−13 | 1.7e+04 | 3,636 | 360,000 |

This is the direct answer to §3.3: the per-column rotational freedom exists because a diagonal-only
column has **exactly 0.0** data-fit sensitivity to rotation. Giving every column its inner products
against `r` fixed anchors determines that column outright, at O(n·r) pairs rather than O(n²).

Departure from exact rank degrades it, and the degradation is reported rather than assumed away:

| perturbation ε | rel. reconstruction error | cond(K) |
|---|---|---|
| 0 | 3.4e−14 | 3.3e+03 |
| 1e−6 | 2.4e−05 | 6.3e+03 |
| 1e−3 | 6.7e−04 | 7.2e+00 |
| 1e−1 | **6.6e−01** | 6.6e+01 |

At ε = 0.1 it is not usable. Real data is approximately low rank, not exactly, so **the identity is a
claim about the exact-rank case and the error at the realised rank is an experimental quantity, not
a derived one.** Stage 3 therefore compares three arms on equal footing — the shipped jump-vicinity
pair selection, this anchor selection, and **direct SVD / Gram diagnosis with no inverse problem at
all** — on reconstruction error, cond(K), pair count and runtime. Which to adopt is a Stage 3
result. Nothing is adopted here.

Tests: `test_stage1_corrections.py`, 5 of 22.

### 9.4 Objective and gradient: the knee, and what is actually unbounded

**Candidate forms for the jump penalty.** The shipped term is an indicator, `Σ_{δ>θ} w·δ`:

| form | value jump at the knee | one-sided slopes at θ |
|---|---|---|
| indicator (shipped) | **+0.500000** | 0 → +500.5 |
| hinge `w·max(0, δ−θ)` | 0 | 0 → +0.5 (C⁰) |
| squared hinge `w·max(0, δ−θ)²` | 0 | 0 → ~0 (C¹) |

The indicator is the only discontinuous one; the squared hinge is the only one with a continuous
derivative, which is what L-BFGS-B actually assumes.

**Fixed versus adaptive threshold are different problems.** `θ = mean(|Δ|) + 2.5·std(|Δ|)` is itself
a function of Λ: perturbing one delta by +1.0 moves θ by **+0.062**. So a hinge on an adaptive
threshold still has a Λ-dependent knee, and any smoothed gradient must carry `∂θ/∂Λ` or it is not
the gradient of the smoothed objective. A fixed θ and an adaptive θ are to be compared as two
variants, not treated as the same penalty with a parameter.

**Unboundedness, separated.** The earlier text fused two facts. They are distinct:

| scale c on Λ | jump consistency | diagonal Gram fit alone | sum |
|---|---|---|---|
| 1 | −6.18 | 2.0e−30 | −6.18 |
| 10 | −61.8 | 5.9e+06 | 5.9e+06 |
| 1000 | −6,179 | 6.0e+14 | 6.0e+14 |

The consistency term is **exactly degree one** (ratio 1000.000 across a factor of 1000) and has no
lower bound on its own; the diagonal fit is **degree four**. The *whole* objective, with the
diagonal pairs that `compute_significant_pairs` forces for every frame, is therefore bounded below.
The term's sign remains a mathematical mismatch — a quantity named a consistency *penalty* that
lowers the objective — but "the objective is unbounded" was an overstatement and is withdrawn.

**What the regularisers do to the unidentified directions — the priority item.** The conclusion
drawn below is **corrected in §12.2**: the penalties are not gauge-invariant, as measured here,
but in the solver as shipped the *initialisation* dominates the diagnosis and the penalty form
barely moves it, because the run is truncated long before a minimiser (§12.1). Over 60 random
rotations `Λ → UΛ` of a fixed Λ:

| term | spread over the orbit |
|---|---|
| data fit | **< 1e−18 · scale** (invariant to machine precision) |
| TV | 27.5 |
| L1 | 7.5 |
| jump | 7.3 |
| jump consistency | 5.3 |
| topo | 72.0 |

The data is indifferent to the gauge; **every penalty is not.** So the point the solver lands on
inside the unidentified directions is selected by the penalty, not by the series. This is sharper
than "per-path functionals are gauge-dependent": it means the per-path numbers *are* determined in
practice, and determined by a modelling choice nobody calibrated. Any Gate 2 quantity read off a
path inherits that choice. Stage 3 must therefore measure how far a diagnosis moves when `α`, `β`,
`topo_weight` and the penalty *form* change, with the data held fixed — a sensitivity that no
previous experiment has reported.

**CPU/GPU objective–gradient consistency** remains unverified: no CUDA device here (§7).

Tests: `test_stage1_corrections.py`, 5 of 22.

### 9.5 Synchronisation: five quantities, and the corrected attribution

`calculate_sync_profile_jit` returns one `(value, lag)` pair where there are **five** separate
observables. On an all-negative profile (n = 500, lag window 20):

| quantity | value |
|---|---|
| returned `max_sync` | **0.000000** — occurs nowhere in the profile |
| signed maximum | −0.933451, at lag **+17** |
| maximum absolute value | 0.988072, at lag **+6** |
| sign at the absolute maximum | −1 |
| overlap count at that lag | 494 |

The signed maximum and the largest absolute value **sit at different lags**, so no single
`(value, lag)` pair can carry both. The five are to be returned separately.

**Normalised and unnormalised are two observables, not two scalings.** The statistic is `mean(a·b)`,
degree one in amplitude: scaling `a` by 10 scales the whole profile by exactly 10, while the Pearson
correlation at the same lag is unchanged to 1e−12. Amplitude and coupling are not separable from the
cross-moment. Both are to be computed and reported; neither replaces the other.

**The argmax concentration is overlap heteroscedasticity.** Comparing *per-lag density* at the 16
outermost lags against the 15 central ones — a design in which the candidate count cancels — for
independent white noise, N = 200, lag window ±40:

| | edge/middle density ratio |
|---|---|
| raw profile | **1.69×** |
| each lag divided by its own standard error `1/√(N−|lag|)` | **< 1.25×** |

The per-lag standard deviation runs 0.0707 at lag 0 to 0.0791 at lag ±40 (1.118×). Standardising per
lag removes most of the concentration, so the mechanism is the variance growing as the overlap
shrinks. Two things this does **not** show: tie-breaking is not the mechanism (tested and refuted
earlier, ties in 0.8 % of profiles, sign split 0.498/0.499, kept as a test), and **lag
interdependence is not separated** — neighbouring lags share samples, so the residual 1.25× is not
attributed. Search range, variance and interdependence remain three distinct contributions and only
the variance one is measured.

Tests: `test_stage1_corrections.py` (3) and `test_stage1_sync_and_pulsation.py` (9).

### 9.6 `Lambda3DualDetector`

Fusion is `np.maximum(_z(acute), _z(chronic))` after each track is z-standardised on its own.

- **The late max inherits §5.1's blindness, twice.** Adding a constant 100 to the entire acute track
  changes `_z(acute)` by at most **1.1e−14** and leaves the fused score bit-identical. Which track is
  worse *in absolute terms* is destroyed before the max sees it.
- **The fusion is not itself a z-score.** For two independent standard tracks the fused score has
  mean **0.5645** (theory `1/√π` = 0.5642) and sd **0.8240** (theory `√(1−1/π)` = 0.8257). The
  fraction above a fixed threshold is **1.85×** a single z-score's at 1.0 and **1.97×** at 2.0, so any
  threshold calibrated on a z-score is mis-calibrated on the fusion by about a factor of two.
- **A flat track becomes a floor at zero.** `_z` returns `x − mean(x)` when `std < 1e-10`, which for a
  constant input is all zeros — a change of meaning, not of scale. The max then clips the live
  track's entire negative half: 504 of 1000 negative values became 0.
- **Both scoring methods call `np.random.seed(0)`** — five occurrences in the module — so a scoring
  call resets the caller's process-wide legacy RNG state.
- `analyze` calls `_config.update_global_constants(...)`, mutating module-level window sizes as a
  side effect of analysis.

Per §2 of the re-integration instruction the acute and chronic channels stay **independent
information**; the current `max` composition is preserved as a comparison arm only. The module
docstring rests the acute/chronic split on "the difference between the sparse-path and full-path
solutions" — a difference between two solver outputs, which §3.3 (per-column identifiability) and
§9.4 (the penalties select the gauge) both bear on directly. **The physical reading of acute versus
chronic is therefore not fixed here**, and nothing in Stage 1 licenses it.

Tests: `test_stage1_dual_detector.py`, 4.

### 9.7 Diagnostic Health: a diagnosis silently returned for the wrong segment

`Lambda3ZeroShotDetector.analyze` keys its cache on `f"{events.shape}_{n_paths}"`. The key is a
function of the frame count, the sensor count and `n_paths` — **never of the contents**. Two
different segments of the same shape collide, and the second call returns the first segment's
`Lambda3Result` **object**, not a recomputation.

Reproduced on synthetic input in both orders, A→B and B→A: `r2 is r1` is `True`, the cache holds one
entry for two distinct segments, the returned paths differ from the standalone analysis of that
segment by up to **0.3355**, and **nothing is raised and nothing is warned**. That silence is what
makes this a Diagnostic Health failure rather than an ordinary bug: the output is well formed and
wrong, so no downstream check on the output can see it. It belongs to channel **C**, alongside
Reference Health (**B**) and Equipment Health (**A**).

Two further properties found while fixing the test:

- **`update_global_constants` runs *before* the cache check**, so a cache *hit* still mutates the
  module-level window sizes (measured 17/25 → 37/55). The stale result is then paired with constants
  it was not computed under, and a cached call cannot be treated as a pure lookup by a scheduler.
- The cache has **no eviction and no exposed way to clear it**, so a long-lived instance accumulates
  one entry per distinct shape for the life of the process and never recomputes any of them.

The requirement is fixed as a **strict xfail** in both orders,
`test_both_orders_must_reanalyse_each_segment`: processing two equal-shaped segments through one
instance must give each the analysis it would have received alone. When Stage 2 includes the
contents in the key it will start passing, and `strict=True` then fails the suite until the marker
is removed — so the fix cannot land without the test being promoted to a regression test.

Scope: reported from reading the shipped code at `11aecd5`. **Stage 7 cannot reuse one detector
instance across segments until the key is fixed and a bound exists.** The frozen six-scorer engine
does not construct this class — `test_the_frozen_engine_does_not_import_the_lambda3_diagnostic_stack`
holds that as a test — so no published number can move through this path. **Reproduction on real
data has not been attempted, and this is a separate matter from the Rack 30 Phase 2 results.**

Tests: `test_stage1_diagnostic_health.py`. **Corrected in Stage 2 — see §10.2**; the file now
holds the regression tests and the strict xfail markers are gone.

### 9.8 Tally after the amendments

Sixteen observers audited; the mathematics is implemented in all sixteen. One remains not
attempted (CPU/GPU solver agreement — no CUDA device here). Permanent tests: **70 passing, 2 strict
xfail**, in seven files under `tests/gate2/`.

Sorted by the §9.1 taxonomy, naming the findings rather than counting them:

- **arithmetic identity misread as a quality channel** — the closed-cycle integrality residual
  (corrected, §9.2).
- **mathematical mismatch** — the shipped charge's missing closing difference; `stability`'s units
  and its dropped inter-segment steps; the jump-consistency term's sign; `max_sync`'s initialiser;
  abs-MAX as a composition that minimises neither parent.
- **numerical defect** — finite-differencing a discontinuous objective; the jump regulariser's own
  discontinuity; `_smooth_sign`'s ε; the GPU topo gradient's `+eps` denominator; the asymmetry
  guard's ε; pulsation power's missing length normalisation; float64 quantisation manufacturing a
  "Critical" verdict at offset 1e7; `_adaptive_standardize`'s 8× MAD/std branch.
- **observational blind spot, preserved as specification** — pulsation on a constant-slope ramp;
  `max|Δφ|/π` carrying no information below the fold.
- **identifiability limit** — every per-path functional under the orthogonal gauge; any quantity
  read off a column in no off-diagonal pair; three of `explain_anomaly`'s five accounts.
- **applicability gap** — FFT amplitude with intra-period phase, which need an exogenous cycle
  origin.
- **exact redundancy** — `entropies[1]` with `entropies[5]` (5.0e−16); the corrected charge with the
  FFT amplitude spectrum, for cyclic shift only.
- **Diagnostic Health failure** — the analysis cache key (§9.7).

Not every asset needs rescuing. What §9 changes about Stage 2's plan is which ones are worth the
repair: the charge (corrected, with an honest quality channel), the sync profile (decomposed into
five), the jump penalty (a smoothed form with the threshold's own derivative), and the cache key.
The per-path functionals are not on that list until §9.4's sensitivity measurement is done, because
the number they produce is currently selected by an uncalibrated modelling choice.

---

## 10. Stage 2 — corrections made and assets recovered

Two corrections so far. In both the shipped behaviour is either left in place or
reproduced exactly, so nothing downstream moves except where the old behaviour had no
defensible meaning.

### 10.1 The lagged synchronisation observer, recovered

`calculate_sync_profile_jit` is **unchanged** — `analysis/multiscale_jumps.py` consumes its
`(max_sync, optimal_lag)` — and two siblings are added in the same module.

`sync_profile_channels_jit` returns **three profiles and the overlap count**, with no reduction:

| channel | what it is | scale behaviour |
|---|---|---|
| `cross_moment` | `mean(a·b)` over the overlap — the shipped quantity | degree one in amplitude |
| `correlation` | Pearson over the same overlap | invariant |
| `studentised` | centred cross-moment ÷ `sd(a)·sd(b)/√n_overlap` | invariant |
| `overlap` | the number of products averaged | — |

`sync_profile_reduce_jit` returns the **five quantities separately**: signed maximum and its
lag, largest absolute value and its lag, the sign there, and the overlap count there.

What each repair fixes, against the §9.5 measurements:

- **No initialiser is ever returned as if observed.** The first finite value seeds both maxima;
  an all-NaN profile returns NaN in every field rather than 0.0 at lag 0.
- **The two maxima keep their own lags**, because they need not coincide (+17 against +6).
- **`studentised` is the only channel an argmax may be taken over**, because it is the only one
  whose null distribution does not depend on the lag. Fixed as a test: the end/middle argmax
  density ratio falls from above 1.3 on the raw profile to below 1.3 on this one.
- **The unnormalised cross-moment is kept, not replaced.** Being degree one in amplitude is
  information about amplitude, not an error; the correlation is a *second* observable. Both are
  returned and neither is presented as a rescaling of the other.

Applicability is **enforced rather than documented**: a lag whose overlap is below
`min_overlap` is NaN in every channel instead of 0.0, and a correlation needs non-zero variance
in both overlapping segments or it is NaN. The module comment states that every channel is an
observation of synchrony, association or propagation candidacy and that **no channel is evidence
of a causal direction, whatever the sign of the lag**.

The recovery is held to the old meaning by
`test_the_cross_moment_channel_reproduces_the_shipped_statistic`: with `min_overlap=1` the new
`cross_moment` matches `calculate_sync_profile_jit`'s profile to 1e−12, and the overlap counts
match `n − |lag|` exactly. Tests: `test_stage2_sync_recovery.py`, 7.

### 10.2 The analysis cache key, corrected

The collision in §9.7 has no defensible semantics — `analyze` returning another segment's
result is not a design choice — so this one is **fixed in place** rather than duplicated.

The key now carries a blake2b digest of the canonical C-contiguous bytes together with the
shape and dtype, so two segments of equal shape no longer collide and a reshaped or re-typed
view of the same bytes does not collide with the original either. The cost is microseconds
against a solve measured in seconds.

**One finding dissolves as a consequence.** `update_global_constants` still runs before the
cache check, so a cached call is still not a pure lookup; but a hit now means the input is
byte-identical, and the adaptive window sizes are a function of those same bytes, so the
mutation can no longer leave the returned result paired with constants it was not computed
under. The measured 17/25 → 37/55 divergence is gone. The residual — that a cached call does
redundant work — is recorded, not repaired.

The cache is now **bounded** (`_analysis_cache_max`, default 32, insertion-order eviction) and
`clear_analysis_cache()` is exposed, which was the other half of the §9.7 finding and the
condition Stage 7 needs before one instance can be reused across segments.

`tests/gate2/test_stage1_diagnostic_health.py` is rewritten as **regression tests**: the strict
xfail markers are gone, `r2 is r1` has become `r2 is not r1`, one cache entry for two segments
has become two, and both orders now match the standalone analysis to 1e−8. The measured defect
is kept in the module docstring so a reversion is legible.

Scope, restated because it has not changed: the frozen six-scorer engine does not construct
this class, which is held as a test, so **no published number moves**. Reproduction on real
data was never attempted, and this remains separate from the Rack 30 Phase 2 results.

### 10.3 The jump penalty, made differentiable with an exact gradient

`lambda3_detector/core/jump_penalty_smooth_jit.py` is **new and wired into nothing**. It offers
the hinge and squared-hinge forms §9.4 named, each returning its value *and* its exact
gradient, plus `jump_penalty_indicator_jit`, the shipped indicator isolated so the three forms
are comparable on one input (held to the shipped `jump_reg` block to 1e−12 by a test).

**The gradient is the gradient.** Verified against central finite differences of the same
smoothed objective, in all four variants (hinge / squared hinge × adaptive / fixed threshold):
worst relative error **4.2e−10**. This is what the shipped path cannot claim, since neither CPU
driver passes `jac` and the function being finite-differenced is discontinuous.

**The threshold's own derivative is carried, and is not droppable.** With
`θ = mean(δ) + 2.5·std(δ)`,

> `dJ₂/dδ_u = 2w·r_u − 2w·R·( 1/T + 2.5(δ_u − m)/(T·s) )`,  `r_t = max(0, δ_t − θ)`, `R = Σ r_t`

so θ couples every difference in a path to every other one. Measured on a 3×40 Λ: a path with
**one** difference above θ has a nonzero derivative at **all 40 frames**; a path with none has
an identically zero gradient, because `R = 0` kills both terms; and with θ fixed the support is
local instead. A gradient computed as if θ were constant has strictly smaller support than the
true one, so it is not an approximation of it.

**The discontinuity, measured at a real crossing.** 31 frames, 30 equal steps of 0.30, one step
grown across θ:

| | step at the knee | median later step | max step |
|---|---|---|---|
| indicator (shipped) | **0.175000** | 0.025000 | 0.175000 |
| hinge | 0.012948 | 0.012948 | 0.012948 |
| squared hinge | 0.000335 | — | 0.011735 |

The indicator's knee step is **7×** its own later steps and **>10×** the squared hinge's largest
step anywhere. The hinge's steps are uniform; the squared hinge's grow from near zero.

**A defect found in my own code and fixed.** The degeneracy test on `s` was absolute (`s == 0`)
and would almost never fire: a mathematically constant slope is not exactly constant in float64,
with `std(δ) = 3.5e−17` for `linspace(0, 1, 50)` and `4.2e−16` for a `cumsum`, so only an
exactly representable slope such as `arange(50)*1.0` reached it. An absolute test both misses
every realistic constant slope and leaves the `1/(T·s)` factor free to blow up just above zero.
It is now relative, `s ≤ 1e−12·mean(δ)`, which catches all three and bounds the factor. The
`n_nondiff` return value reports every substitution of a subgradient for a derivative, so a
caller can see it happened rather than infer it.

Whether a smoothed penalty improves a diagnosis is **not claimed**: that is a Stage 5/6
comparison, and the shipped indicator stays the baseline arm. Tests:
`test_stage2_jump_penalty.py`, 9.

### 10.4 Segment charges, retiled and put in one unit

`compute_topological_charge_jit` is still unchanged. `compute_charge_segments_closed_jit` is the
corrected sibling, fixing the two §2.3 findings and one more that only showed up on measurement.

| | shipped | corrected |
|---|---|---|
| `Q` on a 97-point path | −12.599061 | **−13.000000** |
| `sum(segment sums)` equals `Q`? | **no** | **yes, to 1e−12** |
| units of the spread | radians | turns |
| spread on that path | 2.781075 | 0.040488 turns/step |

1. **Units.** The shipped `stability` is the std of per-segment sums in *radians* while
   `Q_Lambda` is in *turns*, so the two could not be compared or added. Everything returned is
   now in turns.
2. **The segments did not tile the cycle.** Each shipped segment summed only the differences
   strictly inside it, dropping the `n_segments − 1` inter-segment steps and the closing one.
   The `n` wrapped differences of the closed cycle are now partitioned contiguously, so
   `sum(segment_charges) == Q` exactly — fixed as a test across three path lengths and three
   segment counts.
3. **Segment length leaked into the spread.** `n // n_segments` leaves unequal segments and a
   longer one accumulates proportionally more phase. The returned `stability_rate` is the std of
   charge **per step**, verified to equal `std(seg / length)` to 1e−12.

**Two things correction 3 does not buy, measured rather than assumed.** The second is a
correction to my own first docstring for it.

- **It is not comparable across `n_segments`.** The std of a per-segment mean still shrinks as
  segments lengthen: on one 100-point path the rate reads 0.0561 at `n_segments=10`, 0.0336 at 7
  and 0.0177 at 3. **`n_segments` is part of the observable** and has to be reported with it.
  That is an applicability condition, not a defect.
- **There is no uniform-rotation baseline at which it vanishes.** I first wrote that a uniform
  rotation would leave it at 0. That is wrong: the delay embedding of a sinusoid is an ellipse,
  not a circle, and its per-step phase advance runs from **−1.570796 to −0.000055 rad** on a
  600-point cosine (std 0.0984). A nonzero rate on such a path is the embedding's geometry, not
  an instability of the series, so the quantity has no zero to compare against and only
  differences between comparable paths mean anything.

Tests: `test_stage2_segment_charge.py`, 14.

### 10.5 Still open in Stage 2

**The jump-consistency sign — why it is deliberately not corrected here.** The term is named a
consistency *penalty* and lowers the objective, which §2's classification calls a mathematical
mismatch. But a sign flip is not the available repair, and nothing else is obviously the right
one:

- Flipping the sign makes large differences at jump frames *costly*, which inverts the stated
  intent of the term rather than correcting its expression of that intent.
- A non-negative form that preserves the intent — penalising a jump frame whose difference falls
  *short* of what is expected — needs a target magnitude per frame. No such target exists in the
  current formulation, and inventing one here would be a new modelling choice presented as a bug
  fix.
- Bounding the reward (for example `−w·δ/(1+δ)`, saturating at `−w`) removes the unbounded
  descent direction, but §9.4 established the *whole* objective is already bounded below by the
  quartic diagonal fit, so that repairs a problem the objective does not have.

So the mismatch is recorded and the term is left exactly as shipped. Choosing among these forms
is a comparison, not an audit finding, and §4 of the re-integration instruction is explicit that
an asset found redundant or unidentifiable need not be forced into Gate 2. Writing a variant now
would be exactly the forcing that warns against.

**The rest, in the order the audit's findings rank them.** Wiring a smoothed penalty and its
`jac` into a solver variant, which is a Stage 5 experiment and not an edit to the shipped
drivers; and the §9.4 sensitivity measurement — how far a diagnosis moves when `α`, `β`,
`topo_weight` and the penalty *form* change with the data held fixed — which gates whether any
per-path functional is worth recovering at all. The GPU items (§7) stay unrun.

---

## 11. The §9.4 sensitivity measurement, pre-registered

Written before running it, because it is the measurement that decides whether any per-path
functional is recoverable at all, and that makes it the one most easily bent toward a wanted
answer.

### 11.1 What it measures, and what it is not

**The question.** With the data held fixed, how far does a per-path diagnostic move when the
regularisation changes? §9.4 established that the data fit is invariant under `Λ → UΛ` to
machine precision while every penalty varies over the same orbit, so the solver's landing point
inside the unidentified directions is selected by the penalty. This measures the size of that
selection effect on the quantities Gate 2 would read.

**It is not a tuning study.** No configuration is to be preferred, reported as better, or
carried forward. The output is a spread, not an optimum. If a sweep produced a configuration
with a visibly nicer diagnosis, that is not a result and must not be reported as one.

### 11.2 Design

Fixed inputs: one synthetic set with a known jump structure, and one real window drawn from the
Rack 30 features **without using any evaluation label to pick it**. Selecting the window by
whether it contains a labelled event would be selection on the outcome.

Varied, one factor at a time and then in a small factorial:

| factor | levels |
|---|---|
| `alpha` (TV) | ×{0.1, 1, 10} of the shipped value |
| `beta` (L1) | ×{0.1, 1, 10} |
| `topo_weight` | {0, shipped, ×10} |
| jump penalty form | indicator (shipped), hinge, squared hinge |
| threshold | adaptive (shipped), fixed |
| initialisation | jump-aware (shipped), eigenvector, random with 5 seeds |
| pair selection | shipped jump-vicinity, anchor (§9.3), full Gram |

Reported for each cell, all of them, including the cells that fail to converge:

1. the solver's convergence state, which the shipped drivers discard (§3.2);
2. the data-fit value at the returned point, so cells that fit worse are visible;
3. the gauge-invariant quantities — Gram, singular values, latent distances, trajectory step
   norms — which should move little if the data is doing the work;
4. the per-path quantities Gate 2 would read — corrected charge, segment-charge rate,
   pulsation, entropies — which are the ones at risk;
5. the winding quality channels (§9.2), so a path whose embedding passes near the origin is not
   read as unstable;
6. `n_nondiff` where a smoothed penalty is used.

### 11.3 The decision rule, fixed in advance

- If the per-path quantities move **less** than the gauge-invariant ones across the sweep, the
  penalties are not driving them and per-path functionals go to Stage 3 as candidates.
- If they move **comparably or more**, a per-path functional is reporting the regularisation as
  much as the series, and it is **not** recovered for Gate 2 — the gauge-invariant quantities go
  forward instead.
- If the sweep cannot be completed (non-convergence in a large fraction of cells), that is the
  result: the inverse problem is not a stable instrument at these settings, and it is recorded as
  such rather than retried with settings chosen to converge.

Writing the rule down first is the point. Reading the spread and then deciding what counts as
"small" is how this measurement would otherwise produce whatever answer the rest of the work
wants.

### 11.4 What it still will not settle

It measures sensitivity to the penalty, not identifiability. A quantity that is stable across
every penalty in the sweep may still be undetermined by the data and merely stabilised by a
feature all the penalties share — all of TV, L1, jump and topo prefer smooth, small, sparse Λ.
A direct structural diagnosis with no inverse problem remains the mandatory comparison arm
(Stage 3), precisely because it has no penalty to be stabilised by.

---

## 12. The sensitivity measurement, run — and what it found instead

The sweep specified in §11 was run on the synthetic arm (26 cells,
`tests/gate2/experiments/sensitivity_synthetic.py`). It answered its own question, and on the way
it found something larger that **corrects §9.4's attribution**.

### 12.1 The pre-registered third branch fired: 0 of 26 cells converged

Every cell returned `success = False`, `status = 1`,
`STOP: TOTAL NO. OF F,G EVALUATIONS EXCEEDS LIMIT`, at 28–54 iterations against the
`maxiter = 1000` that was asked for.

**The cause is in the shipped drivers, not in the sweep.** Both
`structure_tensor.solve_inverse_problem` and
`structure_tensor_sparse.solve_inverse_problem_sparse` call

```python
minimize(..., method='L-BFGS-B', options={'maxiter': 1000})
```

and never set `maxfun`. Because no `jac` is passed (§3.2), L-BFGS-B finite-differences the
gradient, so **one iteration costs about `n_vars + 1` function evaluations** and scipy's default
`maxfun = 15000` ends the run. The iteration limit the code sets is unreachable at every size
measured, and the budget **collapses as the window grows**:

| n_events | n_paths | n_vars | iterations actually performed | nfev |
|---|---|---|---|---|
| 80 | 3 | 240 | **54** | 15,183 |
| 150 | 4 | 600 | **17** | 15,025 |
| 300 | 5 | 1,500 | **3** | 15,010 |
| 500 | 5 | 2,500 | **1** | 15,006 |

At 500 frames the solver performs **one iteration and returns**. So the longer the window, the
closer the returned Λ is to its initialisation — and since both drivers discard `res.success`,
nothing reports it. Raising the budget converges normally: on the sweep's fixture, nit 50 → 484
and the objective **−2.856616 → −4.840133**; on the test fixture, nit 63 → 501 and 0.994303 →
0.501189. That gap is not a tuning gain. It is the distance between what the shipped driver
returns and a minimiser of the objective it claims to minimise.

This also sharpens §3.6. The abs-MAX composition was recorded as "not a minimiser of either
parent". Neither parent is a minimiser of anything.

Per the §11.3 rule this is recorded as the result — **the inverse problem is not a stable
instrument at these settings** — and is *not* retried with settings chosen to converge. Wiring a
raised `maxfun`, or the analytic `jac` from §10.3, into a driver would move every number the
inverse problem has ever produced, so it is a Stage 5 comparison and not an in-place edit.

### 12.2 The spread, decomposed by factor — and the correction to §9.4

§11.3's other branch also fires, and the decomposition says why. Relative spread
(range ÷ median) across cells, with one factor varied at a time:

| factor varied | gauge invariants (median) | per-path quantities (median) | ratio |
|---|---|---|---|
| **initialisation only** (5 random seeds) | 0.030 | **1.130** | **38×** |
| regularisation weights only (α, β, topo) | 0.013 | 0.092 | 7× |
| penalty form and threshold only | 0.002 | **0.004** | 2× |

**§9.4 said the penalties select the gauge. That is true as stated and wrong as an explanation of
what happens in the solver.** §9.4 measured penalty *values* over a rotation orbit and found they
vary — so the penalties are not gauge-invariant, which still holds. But operationally the
penalty form barely moves the diagnosis at all (0.004), while the **initialisation moves it by of
order its own size** (1.130, with `data_fit` ranging 3.71 to 179.28 across the five seeds). The
reason is §12.1: the run is truncated at ~50 iterations and never gets far enough for the
penalty's preference to assert itself, so **where you start decides where you land**. The
corrected statement is that the penalties break the gauge in principle and the initialisation
decides in practice.

### 12.3 What is recovered, and what is not

Applying §11.3 as written:

- **Per-path functionals are not recovered for Gate 2.** The corrected charge, the segment-charge
  rate and the pulsation power all move comparably to or more than the gauge invariants, and the
  dominant factor is an arbitrary initialisation. A quantity that is re-drawn by the random seed
  is not a measurement of the equipment.
- **The gauge invariants go forward, but not all of them.** The set is narrower than §11 assumed:
  `gram_fro` (0.001) and the top singular value (0.000) are stable across seeds; the **smallest**
  singular value (0.424) and the mean trajectory step norm (0.426) are not. Only the stable ones
  are candidates, and this is why the comparison was run per key rather than as a single score.
- **No configuration is carried forward.** The cell with the lowest `data_fit` is not "better" and
  is not reported as such. The sweep's output is the spread.

One negative result worth recording because it was looked for: **no cell produced a path passing
through the origin** (`min_seg_distance` 0 in 0 of 26), so the §9.2 winding-quality channel did
not have to excuse any instability here. The instability is the solver's, not the embedding's.

### 12.4 Not done

The real-window arm of §11.2 is not run. It would be measured on Rack 30 features with the window
drawn without consulting any evaluation label, and on the evidence of §12.1 the result at a
realistic window length is predictable in direction but not in size — at 300–500 frames the
solver performs 1–3 iterations, so the per-path quantities there are closer to a function of the
initialisation than of the data. Predictable is not measured, and it is not claimed.

---

## 13. Stage 3 — the A–E classification, after §12

The classification the instruction asks for. §12 changed what belongs where, so it is written
after the measurement rather than before it: the per-path column emptied out and class **E**
grew.

**A — computable directly from the original series.** No Gram, no inverse problem.
Multiscale jump mask and importance; jump intensity and asymmetry on the raw channels; local
std and ρT; FFT amplitude; window-relative scores (with §5.1's caveat that they are blind to a
uniform deviation, which makes them Gate-1 material and not Gate-2 evidence).

**B — computable from the observed Gram components.** Needs inner products of observed frames,
nothing more. The Gram itself and its Frobenius norm; its eigenvalues and the top singular
value; cosine distances between frames; the lagged cross-moment and correlation profiles of
§10.1. **This is where §12.3 sends the surviving diagnostic weight.**

**C — needs Gram completion or the inverse problem.** Any Λ-derived quantity: the reconstruction
error of §5.3, the hybrid Tikhonov score, the per-path charge, segment-charge rate, pulsation
and entropies. §12 moves this whole class from "candidate" to "not usable as shipped", because
the Λ it is read off is 1–54 iterations from an arbitrary initialisation. It is not that the
mathematics is wrong; it is that the input to the mathematics is not determined.

**D — needs fixed, stable latent coordinates.** The latent-to-event projection (§5.4) and
anything comparing path *k* of one window against path *k* of another. Blocked twice over: by
the orthogonal gauge (§A3.1) and now by §12.2's initialisation dependence, which means even the
same window twice with different seeds does not give the same coordinates.

**E — identifiability unknown or insufficient.** A column appearing in no off-diagonal pair
(§3.3, exactly 0.0 data-fit sensitivity to rotation). The smallest singular value and the mean
trajectory step norm, which §12.3 found unstable across seeds (0.424, 0.426) despite being
gauge invariants — so being gauge-invariant is **necessary and not sufficient** for stability,
which is the sharpest single lesson of the sweep. The acute/chronic split of `Lambda3DualDetector`,
which rests on a difference between two solver outputs that are each truncated.

### 13.1 The three distinctions the instruction asks to keep apart

- **Orthogonal-gauge invariance** is a property of a *functional*: is it unchanged under
  `Λ → UΛ`. Decidable by inspection, and §A3.1 did.
- **Identifiability** is a property of the *data and the pair set*: does the observed Gram
  determine Λ at all, up to the gauge. §3.3 showed the shipped pair set leaves per-column freedom
  larger than the global gauge; §9.3 showed an anchor set removes it at exact rank.
- **Sparse Gram observation** is a property of the *estimator*: which entries were looked at.
  Independent of both — a fully identifiable problem can still be solved badly, which is exactly
  what §12.1 is.

§12 adds a fourth that was not on the instruction's list and is now first in practice:
**solver attainment** — whether the returned point is a minimiser at all. A functional can be
gauge-invariant, identifiable, and observed through a sufficient pair set, and still report an
arbitrary initialisation because the optimisation stopped at one iteration.

### 13.2 The mandatory comparison arm, now not merely mandatory

The instruction requires a direct structural diagnosis with no inverse problem as a comparison
arm. §12 upgrades it from a control to the **leading candidate**: it has no initialisation to
depend on, no truncation to suffer, and its quantities sit in classes A and B. Gate 2a is
therefore to be built first and Gate 2b judged against it, which inverts the order the plan
assumed.

### 13.3 Not decided here

Whether a raised `maxfun` or the §10.3 analytic `jac` makes class C usable is a Stage 5
measurement, not an inference from §12.1. It is plausible and it is not established: a converged
minimiser of an objective whose penalties break the gauge is still gauge-dependent, so
convergence would remove the initialisation dependence and leave §9.4's in place. Both have to
be measured, and in that order.

---

## 14. Stage 2 (continued): the winding number's sampling condition

### 14.1 The correction, and why §9.2 was not yet enough

§9.2 corrected the claim that the closed-cycle integrality residual detects
phase aliasing. It recorded that `|Q| ≤ n/2`, so frequencies above the fold
alias silently. That was right but it still left the residual as the only
reported quantity, and it left open the suggestion that a geometric quality
measured on the path could fill the gap.

It cannot, and the counterexample is sharper than the one in §9.2. At `n = 8`
with the embedding delay fixed at one sample, `cos(2πt)` and `cos(18πt)` sample
to the **same vector**, to within float64 argument reduction — measured
`max|a − b| = 3.2e-15` — because `9 ≡ 1 (mod 8)`. Both return `Q = −1` with
residual `1.1e-16` and `0.0`. The continuous trajectories wind −1 and −9 times.

This is not a weak diagnostic. There is one sampled path and two continuous
trajectories nine turns apart, so **no function of the path can separate them**.
`compute_winding_quality_jit` necessarily returns the same three numbers for
both (0.7321 / 0.5176 / 0.5000), as it must.

> An earlier draft of this section and of the test asserted the two vectors were
> *bit-identical*. They are not; they differ in the last few float64 bits. The
> substantive point is unaffected, and the measured figure is now stated.

### 14.2 What the path-side guard does and does not do

`max|Δφ|/π` was proposed in §9.2 as a geometric quality candidate. Measured at
`n = 64`, it is a **partial** guard:

| f | true winding | Q returned | residual | max\|Δφ\|/π |
|---|---|---|---|---|
| 1 | −1 | −1 | 3.3e-16 | 0.500000 |
| 5 | −5 | −5 | 8.9e-16 | 0.500000 |
| 15 | −15 | −15 | 3.6e-15 | 0.500000 |
| 31 | −31 | −31 | 0.0 | 0.998464 |
| 32 | −32 | **0** | 0.0 | 1.000000 |
| 33 | −33 | **−31** | 7.1e-15 | 0.998464 |
| 40 | −40 | **−24** | 0.0 | 0.891827 |
| 63 | −63 | **−1** | 0.0 | **0.500000** |
| 65 | −65 | **−1** | 0.0 | **0.500000** |

It fires near the fold (0.998 at f=31, 1.000 at f=32, 0.892 at f=40) and is
**exactly silent at integer multiples of the fold**: f=63 and f=65 read
0.500000, the same value as f=1. So it is worth reporting and must never be
read as certification.

The residual is worse than useless as an ordering: the aliased f=40 case has a
residual of `0.0` against `8.9e-16` for the correct f=5 case, so the aliased one
is the *smaller*. No threshold on the residual can separate them in either
direction. This is pinned in
`tests/gate2/test_stage2_winding_observability.py::test_the_residual_never_distinguishes_a_certified_case_from_an_aliased_one`.

### 14.3 What was implemented

`winding_sampling_condition(f_max, dt, n_samples=None, margin=0.8)` —
deliberately **not** a JIT kernel and deliberately **without a path argument**,
which a test enforces by inspecting its signature. It takes the band limit from
outside the data because the data cannot carry it, and returns `certified`,
`samples_per_period`, `phase_advance_over_pi = 2·f_max·dt` (exactly 1.0 at the
fold) and a `reason` string naming which condition decided.

`margin` defaults to 0.8, not 1.0, because the fold is not a safe operating
point — the charge is already collapsing at f=31–32. A margin at or above 1.0
is refused with `ValueError`.

The three channels are now explicitly separate, and the docstring of
`compute_topological_charge_closed_jit` says so:

1. **integrality residual** — arithmetic consistency of the summation. Near zero
   for every input. Not a quality channel.
2. **geometric preconditions** (`compute_winding_quality_jit`) — distance from
   the origin, approach of the principal value to π. Partial; silent at
   multiples of the fold.
3. **sampling condition** (`winding_sampling_condition`) — whether the rotation
   was observable at all. Needs external metadata.

**All three are necessary and none is sufficient.** A winding number may be
reported as *observed* only when (2) and (3) both hold; (1) only says the sum
did not lose precision. 11 permanent tests, `tests/gate2/test_stage2_winding_observability.py`.

### 14.4 Consequence for Gate 2

Topological charge is therefore **not** usable as a Gate 2 axis on Rack 30 data
until the band limit and the embedding delay are recorded alongside each window.
They are not currently carried in the feature path. This is a *missing input*,
not a defective observer — a distinction the §9.1 taxonomy requires — and it is
listed as such rather than being worked around.

---

## 15. Gate 2a: the direct structural diagnosis

Implemented at `lambda3_detector/gate2/direct_structural.py`; 14 permanent tests
at `tests/gate2/test_gate2a_direct_structural.py`.

### 15.1 Why this arm is first

§13.2 inverted the planned order. §12 measured that the inverse-problem path
returns 54 / 17 / 3 / **1** L-BFGS-B iterations at 240 / 600 / 1500 / 2500
variables, and that across five initialisations the per-path quantities move by
1.130 relative against 0.030 for the gauge invariants and 0.004 for the choice of
penalty form. A quantity re-drawn by the random seed is not a measurement of the
equipment. Gate 2a therefore computes from classes A and B only, has no
initialisation, no optimiser and no convergence state, and so cannot report one.

A test enforces this structurally: the module's imports are scanned with `ast`
and must name nothing but `numpy`, `dataclasses`, `typing`, `__future__` and
`math`. Gate 2a stays buildable if class C is never recovered. A second test
checks the frozen streaming engine imports nothing from `gate2`.

### 15.2 The four outcomes, kept separate

| outcome | meaning | channel |
|---|---|---|
| `CONSISTENT` | the window agrees with the normal reference | A Equipment Health |
| `DEVIATION` | the window supports a structural departure | A Equipment Health |
| `HOLD` | the reference cannot decide | B Reference Health |
| `UNCOMPUTABLE` | the diagnostic itself did not run | C Diagnostic Health |

They are not collapsed, and a test asserts `HOLD` and `UNCOMPUTABLE` are
distinct states. `DirectStructuralVerdict.__post_init__` refuses an unknown
outcome, so a fifth state cannot be introduced by a string typo.

The asymmetry is deliberate and tested: a reference below
`min_reference_windows` returns `HOLD`, **and a window that would otherwise read
as a deviation also returns `HOLD`**, never `DEVIATION`. Reference Health is not
Equipment Health. Per §3 of the directive, this does not suppress a severe
primary alarm — Gate 1 is not routed through Gate 2a.

### 15.3 Axes and scoring

`_gram_axes` returns seven quantities or `None` — a number is never invented for
a window that cannot support them. The reference is median and 1.4826·MAD per
axis, so a few contaminated reference windows do not set the scale. Scoring is
per-axis, because §12.3's lesson is that axes differ in stability and a single
fused score hides which one spoke; `min_axes_for_decision = 4`.

Only the axes §12.3 found stable across seeds are used for a decision. Measured
there: `gram_fro` 0.001 and the top singular value 0.000 are stable; the
smallest singular value 0.424 and mean step norm 0.426 are not — **being
gauge-invariant is necessary and not sufficient for stability.**

A test records which axes are permutation-invariant (`gram_fro`,
`sv_top_share`, `eff_rank`) and which are not (`step_mean`, `step_max`), so that
a later change making the step axes order-invariant is caught: an axis that
cannot see a time-order shuffle cannot see a reordering fault.

### 15.4 What is not claimed

No comparison against Gate 1 under a common inspection budget has been run, so
no statement is made about diagnostic value. §11's pre-registration governs
that, including that a result showing Gate 2 ineffective is kept. The real-window
arm (§11.2, Rack 30, window drawn without consulting any evaluation label) is
not run. No physical fault diagnosis, no causality and no production readiness
is claimed.

---

## 16. Channel B: Reference Health

Implemented at `lambda3_detector/gate2/reference_health.py`; 23 permanent tests at
`tests/gate2/test_gate2b_reference_health.py`. Judged against
`doc/explorations/reference_health_spec.md`, which was written first and is not
revised to match the implementation.

### 16.1 The acceptance case, and what it returns

Spec §4 fixes the acceptance condition: node 615's reference is reported
insufficient **without asserting anything about its equipment**. Run from the
published table alone, against the three peer budgets:

| quantity | status | value |
|---|---|---|
| effective frame count | `INSUFFICIENT` | 0.4024 (14,187 / 35,253) |
| temporal coverage | `INSUFFICIENT` | 0.5501 (49,291 / 89,610) |
| operating-condition coverage | `NOT_ASSESSED` | — |
| reference age | `NOT_ASSESSED` | — |
| distribution stability | `NOT_ASSESSED` | — |
| shared versus individual | `NOT_ASSESSED` | — |
| volume and selection sensitivity | `NOT_ASSESSED` | — |

**Two of seven measured as inadequate, five unmeasured.** That is the honest
answer from the published table and it is what the caveat line says. The
candidates/consumed gap is reported even though it is below tolerance (0.00881),
because conflating the two is the error D4 records.

`NOT_ASSESSED` is deliberately **not a pass**: a report in which nothing was
measured has an empty `sufficient` list and an empty `insufficient` list, and
says "not fully assessed". A test holds that distinction, because it is the one
the whole channel turns on.

### 16.2 The calibration window, kept out on purpose

Spec §4 notes that node 615's calibration window (11,403) is *ordinary* against
the peer range 11,188–11,519, so a channel built on that one quantity would have
reported nothing. A test asserts no assessment is keyed on it, so a later
implementation cannot quietly become that channel.

### 16.3 What it refuses, structurally rather than by convention

Each of §3's four "may not" clauses is a test, and three of them are enforced by
the type rather than by discipline:

* `equipment_verdict` raises `TypeError` — "Inferring Channel A from Channel B,
  in either direction, is the error this channel exists to prevent." Both
  directions are tested: a thin reference yields no abnormal verdict, and a
  sufficient reference yields no normal verdict.
* `float()` and `int()` raise `TypeError` — the seven quantities fail in
  different ways and a scalar cannot say which. `score`, `severity` and
  `sufficiency` are asserted absent.
* `may_suppress_alarm` is a class constant `False`. The caveat is a line to
  carry *alongside* a Channel-A alarm, never a gate on it. This is the one place
  the channels are deliberately asymmetric.
* A `ReferenceHealthReport` missing any of the seven quantities, or carrying one
  twice, is refused at construction; an unknown status string or quantity name is
  refused on the `Assessment`.

### 16.4 The holds do not collapse

Spec §5's third open item requires that Gate 2a's `HOLD` and this channel's hold
not become one label. They carry different names in different modules —
`ReferenceHealthReport.holds_channel_a` against `direct_structural.HOLD` — and a
test asserts the report exposes no bare `hold` attribute. How the two are
*presented together* is still undecided and is recorded as such.

### 16.5 Thresholds: declared, not calibrated

Spec §5 forbids setting thresholds from the Rack 30 evaluation labels, because
that is selection on the outcome. They are implemented as a `Thresholds`
dataclass whose docstring states they are **comparability conventions** and
**not claimed to be calibrated against any outcome** — and a test asserts that
wording stays there, so it cannot drift into an implied calibration. The caller
can move any of them; a test moves `max_age_days` from 30 to 365 and watches the
same input change status.

### 16.6 What is not done

Not wired into any detector, and nothing measured on real data beyond the budget
figures already published. Four of the seven quantities have no input in the
current feature path: regimes (and §5 has not decided whether they come from the
frozen engine's own `K = auto` partition or an independent one), sub-span means,
the P2-A/P2-I verdict pair per node, and the subsample control, which
`m100_phase2_results.md` §5.2 names and which has never been run. **No conclusion
about node 615's equipment state is recorded, and this implementation does not
license one.**

---

## 17. The Gate 1 / Gate 2a comparison, pre-registered

**Written before running it**, as §11 was, and for the same reason: this is the
measurement the rest of the work would most like a particular answer from. The
decision rule is fixed below. Reading the numbers and then deciding what counts
as an improvement is how this measurement would otherwise produce whatever
answer is wanted.

### 17.1 The data, and that it exists

The Rack 30 per-node features are present in this checkout at
`results/m100_phase2/cache/node6*.parquet` — 18 nodes, 89,608–89,610 rows each on
a 15-minute grid — together with the frozen engine's own output at
`nsad_eval_P2-A.parquet` (239,320 rows; `state` 0/1/2 counts 224,507 / 10,105 /
4,708) and `nsad_scorers_P2-A.parquet`. §11.2's real-window arm was recorded as
"not run" and I had assumed the source data was absent from a fresh container.
It is not. The arm is runnable and is being run.

Node 615's published Reference Health figures are confirmed against the primary
data rather than against the published table: 49,291 of 89,610 rows present
(0.550061) and 44,506 unlabelled frames, both exact. Its coverage sits outside
the entire peer range (0.8658–0.9670), the next lowest being node 618.

### 17.2 What is compared

**Gate 1** is the frozen engine, unchanged: a primary alarm is `state == 1`.
`state == 2` is `unknown` and is not an alarm.

**The two-stage gate** is Gate 1 followed by Gate 2a
(`lambda3_detector/gate2/direct_structural.py`) on the window ending at each
Gate-1 alarm frame. Per the standing directive's §7, a severe primary alarm must
be notifiable without waiting for Gate 2, so the run reports two variants
separately and does not merge them:

* **strict** — notify only when Gate 1 fires *and* Gate 2a returns `DEVIATION`.
* **with-severe-bypass** — notify when Gate 1 fires and either Gate 2a returns
  `DEVIATION` or the alarm is severe, severity being taken from the frozen
  engine's own `severity_margin` at a quantile fixed in §17.4 and **not** from
  any label.

`HOLD` and `UNCOMPUTABLE` are counted and reported as their own outcomes in both
variants. They are never recoded as `DEVIATION` or as `CONSISTENT`.

### 17.3 Equal inspection budget

Gate 1 alone emits `N` alarms; the two-stage gate emits `N' ≤ N`. Comparing those
two directly would credit Gate 2 for nothing but emitting less. So the baseline is
**Gate 1 truncated to the same count**: its alarm frames ranked by its own
`score`, descending, and cut at `N'`. The comparison is then
`Gate1-top-N'` against `two-stage-N'` at identical budget, as the directive
requires ("同一検査予算、同一最終通知率").

Both arms are also reported at full `N` so the truncation's own cost is visible.

### 17.4 Everything numeric, fixed now

| parameter | value | why it is this and not tuned |
|---|---|---|
| window length `W` | 32 frames (8 h) | ≥ 4·(number of feature columns used) so the Gram is not rank-starved |
| features | the 14 `DIRECT` power/temperature columns, `present & core_ok` rows only | fixed by `data_p1.DIRECT`, not chosen here |
| standardisation | mean/sd from the **reference period only** (`< B_CAL = 2021-12-25`) | an eval-period statistic would leak the window being judged |
| Gate 2a reference windows | non-overlapping `W`-frame windows from `< B_CAL`, capped at 200 per node | selected by **time**, never by label |
| `z_threshold` | 4.0 | the shipped default, unchanged |
| `min_reference_windows` | 30 | the shipped default, unchanged |
| `min_axes_for_decision` | 4 | the shipped default, unchanged |
| severe quantile | 90th percentile of `severity_margin` over that node's own Gate-1 alarms | from the frozen engine's output, not from labels |
| episode definition | maximal run of `label != 0` on a node, merging gaps ≤ 4 frames (1 h) | fixed before the run |
| capture | an episode is captured if ≥ 1 notified frame falls inside it | fixed before the run |

Labels are read **only** to score capture after the fact. They are not used to
pick windows, pick nodes, set a threshold, or choose the severe quantile.

### 17.5 The decision rule, fixed in advance

Let `C₁` be Gate 1's episode capture at budget `N'` and `C₂` the two-stage gate's
at the same `N'`.

- `C₂ > C₁` — Gate 2 adds diagnostic value at this budget. Report the margin and
  the variant it came from.
- `C₂ = C₁` — **no added value.** Gate 2 reorders without improving, and that is
  the result.
- `C₂ < C₁` — Gate 2 is discarding true episodes. That is the result, reported as
  plainly as the opposite would be.
- If `HOLD` or `UNCOMPUTABLE` covers a large fraction of the alarms, that is the
  result: Gate 2a is not a usable instrument on these windows at these settings,
  recorded as such **rather than retried with settings chosen to make it
  decide.** One re-run is permitted only to fix an outright error (a crash, a
  misaligned index), never to move a verdict.

Per the directive: 性能改善を前提に実験を組まない, and 有効性が示されない場合も
結果として保存する. A null or negative result is written to
`tests/gate2/experiments/` and kept.

### 17.6 What will not be claimed, whatever comes out

No physical fault diagnosis, no causality, no confirmed diagnosis, no SOTA, no
online normality acquisition, no production readiness. A capture-rate difference
on one rack over one eval span is not any of those. Node 615 in particular gets
no equipment verdict: §16's Reference Health report holds Channel A for it, and
this comparison does not overturn that — if node 615 appears in the results, its
row carries the reference caveat.

---

## 18. The Gate 1 / Gate 2a comparison, run — a negative result, kept

Run exactly as §17 pre-registered it (commit `2fad575`, pushed before the run).
Harness `tests/gate2/experiments/gate1_vs_gate2a.py`, output
`gate1_vs_gate2a.json`. 18 nodes, no node skipped, 44 s.

### 18.1 The pre-registered verdict

| | count | episodes captured (of 129) |
|---|---|---|
| Gate 1, full budget | 10,105 alarms | **5** |
| two-stage, strict | 7,380 notified | **1** |
| Gate 1 truncated to 7,380 by its own score | 7,380 | **5** |
| two-stage, severe-bypass | 7,552 | **1** |
| Gate 1 truncated to 7,552 | 7,552 | **5** |

`C₂ = 1 < C₁ = 5`. §17.5's third branch applies verbatim: **Gate 2 is discarding
true episodes. That is the result, reported as plainly as the opposite would
be.** Four of the five episodes Gate 1 captured had their alarm frames marked
`CONSISTENT` by Gate 2a and were dropped.

No re-run with different settings was made, and none will be: §17.5 permits one
only for an outright error, never to move a verdict. There was no error to fix —
`HOLD` and `UNCOMPUTABLE` were both **0**, every node had a sufficient reference
(200 windows each) and every window was computable.

### 18.2 The limitation that matters more than the verdict

**Gate 1 itself captures 5 of 129 episodes — 3.9 %.** The entire comparison
therefore rests on five episodes across four nodes (603, 612, 617, 619). A
difference of 5 against 1 on a base of five is close to anecdotal, and no
reliable statement about Gate 2's diagnostic value can be built on it in either
direction.

That is a defect in **my own pre-registration**, not a finding about Gate 2.
§17.3 fixed the budget and §17.5 fixed the decision rule, but neither asked
whether `C₁` would be large enough for the comparison to resolve anything. It is
recorded here rather than repaired after the fact, because repairing a
pre-registration once its numbers are known is the thing pre-registration exists
to prevent. A comparison with enough episodes to resolve this needs a different
episode definition, a different eval span, or a primary gate with a far higher
capture rate — all of which are new designs, to be pre-registered separately.

### 18.3 Why it came out this way: Gate 2a is not mis-calibrated

A separate measurement, not part of the comparison and not revising it:
`tests/gate2/experiments/gate2a_specificity.py`, three `DEVIATION` rates per node
at the same pre-registered settings, 250-frame samples.

| cell | median | range over 18 nodes |
|---|---|---|
| held-out reference windows (fit on half, judge the other half) | **0.010** | 0.000 – 0.030 |
| eval period, non-alarm (`state == 0`) | **0.186** | 0.068 – 0.284 |
| eval period, Gate-1 alarm (`state == 1`) | **0.690** | 0.456 – 0.860 |

Three things follow, and they are not the same thing:

1. **The instrument is honestly calibrated.** The reference judges itself as
   consistent at 1 %, close to what `z_threshold = 4.0` on seven axes should
   give. Gate 2a is not a broken detector that fires on everything.
2. **There is real eval-period drift.** 18.6 % of ordinary non-alarm frames read
   `DEVIATION` against a reference from before `B_CAL = 2021-12-25`, five months
   earlier. Part of what Gate 2a sees is the passage of time, not the equipment.
3. **It nevertheless tracks Gate 1 well above that base rate**, 0.690 against
   0.186, and `alarm > non-alarm` **on 18 of 18 nodes**. Whatever Gate 1's six
   scorers respond to, the Gram-geometry axes see it too.

So the negative result in §18.1 is not "Gate 2a measures nothing". It is: Gate 2a
measures something that agrees with Gate 1, passes 69 % of its alarms — removing
only 27 % of the inspection budget — and among the few frames that actually land
inside a labelled episode it happened to call four of five `CONSISTENT`. A gate
that filters this weakly cannot improve capture at equal budget, and on five
episodes it cannot be shown to harm it either.

### 18.4 Node 615 gets no verdict from this

Node 615 contributed 523 alarms and **0 of its 7 episodes** to Gate 1's capture,
so it contributes nothing to the comparison in either arm. Its `DEVIATION` rate
on alarms (0.675) sits inside the rack range. §16's Reference Health report holds
Channel A for it on two of seven quantities, and nothing here overturns or
supports that. **No conclusion about node 615's equipment state is recorded.**

### 18.5 What is not claimed

No physical fault diagnosis, no causality, no confirmed diagnosis, no SOTA, no
online normality acquisition, no production readiness. Not "Gate 2 does not
work": the comparison was underpowered by its own design, and §18.3 shows the
instrument responds to something real. Not "Gate 2 works either": it did not
improve capture, and the one number it moved, it moved the wrong way.

The honest summary is that **the first pre-registered Gate 1 / Gate 2a comparison
did not resolve the question, and the result is kept as it came out.**

---

## 19. The next design: separating observation capability from alarm rejection

**§17 and §18 are frozen.** Their conditions and their numbers are not revised,
and M1's negative result stays in the comparison rather than being dropped from
it. Everything here is a *new* design, recorded so that the next experiment is
pre-registered against it.

The purpose, stated so it is not mistaken later: **the aim is not to negate Gate
1 with Gate 2.** It is to mobilise different mathematical observers adaptively
and so extend diagnostic capability. §18's negative result is about one
composition of two observers, not about either observer.

### 19.1 What a Gate 2a `CONSISTENT` means, narrowed

`CONSISTENT` now means exactly: **no significant deviation from the normal
reference was confirmed on the axes this diagnosis measured.** It does not
negate Gate 1's reason for firing and it is not evidence that the equipment is
normal.

The ground for that limit is measured, not asserted. Over 200 random
permutations of a fixed window, **five of the seven axes are invariant to 1e-16
relative**:

| axis | worst relative deviation over 200 permutations | |
|---|---|---|
| `gram_fro` | 1.3e-16 | invariant |
| `sv_top_share` | 8.1e-16 | invariant |
| `eff_rank` | 8.4e-16 | invariant |
| `cos_mean` | 3.5e-16 | invariant |
| `cos_std` | 1.4e-16 | invariant |
| `step_mean` | 8.6e-02 | order-dependent |
| `step_max` | 2.7e-01 | order-dependent |

The reason is structural: a row permutation conjugates the Gram, leaving its
spectrum and the multiset of its off-diagonal entries untouched. Only the two
step axes read `np.diff` and so see time order.

The consequence, on a constructed case: a monotone ramp and the **identical
frames shuffled** give the five invariant axes the same values to 1e-15, while
`step_mean` moves by **11.2×** and `step_max` by **19.6×**. Same frames, same
Gram, two entirely different trajectories.

So Gate 2a is largely blind to ordering and Gate 1's scorers — dynamic observers
— are not. Two instruments with *different* blind spots do not overrule each
other, which is why a `CONSISTENT` here cannot dismiss a Gate-1 alarm. Pinned in
`tests/gate2/test_gate2a_axis_blindspots.py` (5 tests), including a test that the
narrowed wording cannot drift back out of the source.

### 19.2 The four quadrants, and the two that are easy to misread

`lambda3_detector/gate2/quadrants.py`, 10 permanent tests.

| | Gate 2a no deviation | Gate 2a deviation |
|---|---|---|
| **Gate 1 silent** | `Q00` neither | `Q01` Gate 2a only |
| **Gate 1 fired** | `Q10` Gate 1 only | `Q11` both |

**Q10 is not a false positive**, and the type refuses to let it be read as one:
`QuadrantTally.false_positives` raises `TypeError`. Gate 1 fired on a dynamic
axis and five of Gate 2a's seven axes cannot see frame order, so their
disagreement is not evidence against Gate 1. Q10 is exposed as
`further_observer_candidates` — the condition under which a different
mathematical instrument is worth starting.

**Q01 requires auditing the normal region.** A pipeline that runs Gate 2a only on
Gate-1 alarms has no information about Q01, so `gate2a_only` returns **`None`,
not `0`** unless the caller states the normal region was sampled; and supplying
Gate-1-silent frames while claiming it was not is refused.

`HOLD` and `UNCOMPUTABLE` are a fifth state, `UNDECIDED`, and are never folded
into `CONSISTENT`: "the reference could not decide" and "no deviation was found"
are different claims. The module imports nothing but `dataclasses`, `typing` and
its own sibling, reads no label and computes no metric — a test scans its
identifiers and imports to hold that.

### 19.3 The M0–M4 comparison structure

| arm | composition |
|---|---|
| **M0** | Gate 1 alone |
| **M1** | Gate 1 + Gate 2a strict — **§18's negative result; retained, not dropped** |
| **M2** | Gate 1 + Gate 2a as added diagnostic grounds, **no alarm suppression** |
| **M3** | Gate 1 + a further diagnosis triggered by Gate 1 / Gate 2a disagreement |
| **M4** | adaptive diagnosis including a normal-region audit |

**Three separate budgets**, never summed into one number: notification count,
precise-diagnosis invocation count, and compute cost. M2 by construction has the
same notification count as M0 and a different diagnosis budget, which a single
combined budget would hide.

### 19.4 Evaluation design, and what Rack 30 cannot be used for

**Rack 30's Nagios labels are not ground truth for equipment failure.** §18's
comparison is therefore **not** an evaluation of physical anomaly-detection
performance, and is not to be cited as one. That restriction applies
retroactively to §18's own numbers as a matter of interpretation; §18's text is
unchanged and this is where the restriction is recorded.

Candidate datasets for the next comparison, each with a *different* verification
purpose, assigned rather than pooled: **SMD**, **Ferrara**, and **controlled
synthetic deformation**. A single dataset answering several purposes at once is
how a confirmation becomes a selection.

**Before any final evaluation**, a procedure must run first: count the
independent episodes the primary gate captures, and estimate the comparison's
power. §18.2 is the case for this — a comparison resting on five episodes
resolves nothing, and that was discovered after the run rather than before.
**The stopping condition for insufficient resolution is pre-registered too**: if
the power procedure says the design cannot resolve the question, the comparison
is not run and that is reported, instead of running it and reading the noise.

**A design that used known evaluation results is distinguished from an
independent confirmation experiment**, in writing, per arm. §17 was the former in
one respect — the eval span and the episode definition were chosen with Rack 30's
published behaviour already known — and the next design says so for each arm it
contains.

### 19.5 Harness audit items for the next design

Carried forward as requirements, not as repairs to the old harness:

1. **Normal candidates versus merely valid reference frames** — `present &
   core_ok` is availability, not normality, and §17.4 used it as the reference
   filter.
2. **Reference window temporal coverage and regime coverage** — §17.4 took the
   first 200 non-overlapping windows in time order, which covers the start of
   the reference span and not its regimes.
3. **The real elapsed length of a 32-frame window that spans gaps** — windows
   were built from usable rows, so a "8-hour" window can span far more wall-clock
   time where rows are missing. Node 615, at 55 % coverage, is where this bites
   hardest.
4. **What a Nagios label means, and how missing labels are handled** — §17.4's
   episode definition treated `NaN` as not-an-event via `fillna(0)`.
5. **`state == 1` against the native `binary` column** — §17 used `state`, and the
   two are not verified to agree.
6. **Pre-calibration of the severe bypass** — §17.4 took a per-node 90th
   percentile of `severity_margin` computed over that node's own alarms, i.e. from
   the same data it then gated.
7. **Integrating Reference Health's hold with Gate 2a's `HOLD`** — §16.4 and
   spec §5 leave their joint presentation undecided; the next design must decide
   it rather than carry two holds.

### 19.6 Also added here: per-feature distribution stability

`Assessment` for `distribution_stability` now accepts a 2-D
(sub-spans × features) array and reports the **worst coefficient of variation
with the responsible feature named**, because a scalar per sub-span cannot say
which feature drifted and spec §3 requires the channel report what is
responsible. A feature whose sub-span means average to zero has an undefined CV
and is excluded **and named**, never silently counted as stable; if that leaves
no feature the quantity is `NOT_ASSESSED`, not a pass. The 1-D path is unchanged.
6 further tests.

### 19.7 Still not claimed

No physical fault diagnosis, no causality, no confirmed diagnosis, no SOTA, no
online normality acquisition, no production readiness. Nothing in §19 has been
run: it is a design, and the arms in §19.3 are unmeasured.

---

## 20. The resolution procedure, pre-registered — and two harness items measured

§19.4 requires a procedure that runs **before** any final evaluation: count the
independent episodes the primary gate captures, estimate the comparison's power,
and pre-register the stopping condition for insufficient resolution. This is it.
§17 and §18 remain frozen; nothing below revises their conditions or numbers.

### 20.1 The floor is derived, not chosen

A paired comparison of two gates on the same episodes carries information only
in the **discordant** pairs — episodes exactly one arm captured. Concordant pairs
say the same about both arms. The exact test is the sign test, and at a two-sided
α = 0.05 the most extreme possible split reaches:

| discordant pairs | most extreme two-sided p | |
|---|---|---|
| 1 | 1.00000 | cannot reach 0.05 |
| 2 | 0.50000 | cannot reach 0.05 |
| 3 | 0.25000 | cannot reach 0.05 |
| 4 | 0.12500 | cannot reach 0.05 |
| 5 | **0.06250** | **cannot reach 0.05** |
| 6 | 0.03125 | first n that can |

**With five or fewer discordant pairs, no outcome whatsoever reaches
significance, in either direction.** Six is arithmetic, not a threshold someone
picked, and `minimum_discordant(alpha)` recomputes it every call so the constant
is never taken on trust (5 at α = 0.10, 8 at α = 0.01).

Discordant pairs cannot exceed the episodes the primary gate captures, so that
capture count is a hard ceiling on what any design can resolve.

### 20.2 §18's design, checked in advance

Fed §18's own capture count, the procedure returns:

```
check_resolution({'rack30_P2-A': 5})
  -> STOP_UNDERPOWERED
     "5 captured episode(s) ... at alpha=0.05 no split of fewer than 6
      discordant pairs can reach significance, so no outcome of this
      comparison would be interpretable in either direction.
      Pre-registered action: do not run it, and report this."
```

§18.2 reached the same conclusion **after** the run and called it "close to
anecdotal". It was not a matter of taste: the design was provably unable to
resolve the question before a single window was built. §18's result stands as
recorded, and this is the correction to the *method*, not to the result.

### 20.3 The stopping condition, and what GO does not mean

- `STOP_NO_EPISODES` — the primary gate captures nothing. Its own decision, not
  folded into underpowered.
- `STOP_UNDERPOWERED` — below the floor. **Pre-registered action: do not run the
  comparison, and report that.** Not "run it and interpret cautiously".
- `GO` — the ceiling meets the floor. **Necessary, not sufficient**: the
  discordant count is only known after the run and may still fall below six, and
  the result carries that sentence so it cannot be read as a power guarantee.

`ResolutionCheck.verdict` raises `TypeError`: the check says whether a design can
resolve a difference, never what the difference is.

**Sources are not pooled by default.** With 4 / 4 / 3 captured episodes across
three datasets the answer is `STOP_UNDERPOWERED` on a ceiling of 4, not `GO` on
11. §19.4 assigns SMD, Ferrara and synthetic deformation *different* verification
purposes, and a comparison that pools them answers none of them. Pooling must be
asked for explicitly and is recorded in the result either way.

### 20.4 The episode definition, stated instead of assumed

`independent_episodes(labels, gap_tolerance, missing_policy)`:

- **`gap_tolerance` defaults to 0 — no merging.** §17.4 used 4 frames, which was
  not derived from anything. On the same label series the count moves 3 → 2 → 1
  for tolerances 0 → 2 → 4, so the resolution of any comparison depends on this
  convention and it must be reported with the count.
- **`missing_policy` must be stated.** The default `MISSING_IS_UNKNOWN` lets a
  missing label neither start nor end an episode and **blocks a merge across
  it**, because "no label here" is not "no event here"; the number of merges the
  missing labels forbade and the number of episodes adjacent to missing labels
  are both returned. `MISSING_IS_NOT_EVENT` reproduces §17.4's `fillna(0)` —
  kept because it must reproduce, not because it is right — and
  `MISSING_IS_EVENT` is the opposite bound. On a six-frame example the three
  policies give 2 / 2 / 1 episodes, so they do not agree.

18 permanent tests, `tests/gate2/test_power_and_episodes.py`.

### 20.5 Harness audit items 5 and 3, measured on the real data

Two of §19.5's seven could be settled now rather than carried as open questions.

**Item 5 — `state == 1` against the native `binary` column.** Merged on
(node, timestamp), all 239,320 rows:

| | count |
|---|---|
| `state == 1` | 10,105 |
| native `binary == 1` | 10,760 |
| `state == 1 & binary == 0` | **0** |
| `binary == 1 & state != 1` | **655** |

`state == 1` is a **strict subset** of `binary == 1`. All 655 of the difference
went to `state == 2` (unknown) — none to 0 — of which 523 carry `nc` and 47
`power_off_like`. The eval and scorer `binary` columns agree exactly (0 rows
differ), and `state == 2` agrees exactly with `unknown`. So §17 used the
**narrower, more conservative** alarm set, which it never verified. Recorded;
the next design states which column it uses and why.

**Item 3 — the real elapsed length of a 32-frame window spanning gaps.** Over
*all* usable-frame windows the tail is extreme: ~0.9 % exceed twice the nominal
7.75 h, and node 615's worst spans **9,406 h (392 days)**.

But over the 10,105 windows §17 actually built at Gate-1 alarms:

| | count | share |
|---|---|---|
| exactly nominal 7.75 h | 10,009 | **0.9905** |
| over 2× nominal | 27 | 0.0027 |
| over 24 h | 25 | 0.0025 |
| worst | 72.5 h (3.0 days), node 604 | |

So the defect is real but **far smaller in the windows that were used than the
global tail suggested**, and node 615's alarm windows top out at 13.5 h, not
392 days. My own expectation in §19.5 that node 615 would bite hardest here was
wrong, and the measurement is recorded over the guess. The next design still
carries the elapsed span per window, because 0.27 % of windows being multi-day
is a property that has to be visible rather than assumed away.

### 20.6 What is still not claimed

Nothing in §19 or §20 has been run as a comparison. §20 is a gate on whether a
comparison may run, and the M0–M4 arms remain unmeasured. No physical fault
diagnosis, no causality, no SOTA, no production readiness.

---

## 21. Harness audit items 1, 2 and 6 — and a correction to §18.3's interpretation

§17 and §18 stay frozen: their conditions and their numbers are unchanged.
§21.3 corrects **my own gloss** on the mechanism in §18.3, not any measurement.

### 21.1 Item 1 — normal candidates versus merely valid reference frames

§17.4 filtered the reference on `present & core_ok` and no feature `NaN`. That is
**availability, not normality**, and the project has its own declared definition
of normality: `tests/m100/phase0/audit_m100.py` builds normal-candidate segments
as frames with `label == 0`, present, no feature `NaN`, at least **6 h** from any
`label > 0`, `NaN` label or missing row, in contiguous runs of at least **24 h**.

That artifact exists but **not for these nodes**:
`results/m100_phase0/normal_candidate_segments.csv` carries nodes 2–19, and
Rack 30's are 601–619. So §17.4 did not substitute carelessly; there was no
normal-candidate artifact for Rack 30. The definition is reusable, and applying
it verbatim to Rack 30's reference period gives:

| | frames |
|---|---|
| §17.4's filter | 864,850 |
| Phase 0's normal-candidate definition | **712,088** |
| ratio | **0.8234** |

**17.7 % of what §17 used as "reference" was not a normal candidate by the
project's own definition.** Node 615 is the worst at 0.7506; the rest fall in
0.8157–0.8346.

And the stricter filter is **affordable**: every node still yields at least 503
non-overlapping 32-frame windows (node 615; median 1,172), far above the 200
§17.4 took and the 30 Gate 2a requires. So the next design can use the correct
definition at no cost in reference budget — the only reason not to was not
knowing the artifact did not cover these nodes.

### 21.2 Item 2 — temporal coverage of the reference windows

§17.4 took "the first 200 non-overlapping windows in time order". Measured, that
is far narrower than it reads:

| | value |
|---|---|
| reference span | 2020-03-09 → 2021-12-24, **655 days** |
| windows available per node | median **1,541** |
| windows used | 200 (**0.130** of those available) |
| span actually covered | 2020-03-09 → **2020-06-19**, 101 days |
| **fraction of the reference span** | **0.1542** (range 0.1542–0.1573) |

So the normal reference against which every Gate 2a axis was scored came from
**the first 101 days of a 655-day span**, and the remaining 554 days — including
everything closer to the eval period — were never used. Regime coverage was
therefore never established either: it was whatever the spring of 2020 happened
to contain.

### 21.3 The correction this forces to §18.3's interpretation

§18.3 measured 18.6 % of ordinary non-alarm eval frames reading `DEVIATION`, and
I glossed it as drift "against a reference from before `B_CAL = 2021-12-25`, five
months earlier". **The five months is wrong as an account of the axis
reference.** Standardisation did use the whole reference period, so five months
is right for that. But the *windows* that set each axis's median and 1.4826·MAD
ended **2020-06-19**, and the eval period starts 2022-05-09:

| quantity | days | months |
|---|---|---|
| gap I claimed in §18.3 (to `B_CAL`) | 135 | 4.4 |
| **gap of the windows actually used** | **688–689** | **22.6** |

(688 for node 614, whose last used window ends 2020-06-20; 689 for the other
seventeen, which end 2020-06-19. The harness reports the 688 because it takes
the latest across nodes.)

The measured 18.6 % stands; what it is drift *over* is nearly two years, not five
months. That makes the drift unsurprising rather than surprising, and it makes
the §18.1 verdict harder to attribute to Gate 2a as an instrument: an axis
reference 23 months stale is a property of the harness.

This does not revise §18's numbers and does not revive its comparison — §20
already shows that comparison could not resolve anything at five captured
episodes. It is recorded because I published the five-month figure and it was
mine, not the data's.

Reference Health now has a real input for its fourth quantity. Node 615 with
`reference_age = 689` days (its own last used window ends 2020-06-19) moves from two of seven inadequate to **three of
seven**, with four still unmeasured:

```
insufficient: effective_frame_count, temporal_coverage, reference_age
not_assessed: operating_condition_coverage, distribution_stability,
              shared_versus_individual, volume_and_selection_sensitivity
```

### 21.4 Item 6 — the severe bypass cannot be pre-calibrated from these artifacts

§17.4 set the severe threshold as a per-node 90th percentile of
`severity_margin` over **that node's own Gate-1 alarms** — the same data it then
gated. In-sample calibration, and §19.5 item 6 asks for it to be pre-calibrated.

It cannot be, from what is on disk. `nsad_eval_P2-A.parquet` spans
2022-05-09 → 2022-09-28; only **3,087** of its 239,320 rows fall before
`B_EVAL = 2022-05-11`, and those are the guard overlap, not the calibration
period. **There is no out-of-sample `severity_margin` to calibrate on**, so the
next design either regenerates the frozen engine's output over the calibration
period or does not use a severity bypass. Recorded as a blocking constraint
rather than worked around with a threshold from the evaluation span.

### 21.5 Status of the seven items

| item | state |
|---|---|
| 1 normal candidates vs valid frames | **measured** (§21.1): 0.8234, affordable to fix |
| 2 reference temporal / regime coverage | **measured** (§21.2): 0.1542 of the span |
| 3 real elapsed window length | measured (§20.5): 0.9905 exactly nominal |
| 4 Nagios label meaning / missing handling | **partly**: the policy is now explicit and testable (§20.4); what a label *means* is still open |
| 5 `state == 1` vs native `binary` | measured (§20.5): strict subset, 655 to `state == 2` |
| 6 severe bypass pre-calibration | **blocked** (§21.4): no out-of-sample `severity_margin` on disk |
| 7 integrating the two HOLDs | **decided** (§22): they are reported side by side, not merged |

### 21.6 What is not claimed

Nothing here is a comparison and nothing here revises §17 or §18's numbers. No
physical fault diagnosis, no causality, no SOTA, no production readiness. Node
615 still receives no equipment verdict.

## 22. Harness audit item 7 — the two HOLDs, presented together and not merged

Item 7 was the last of §19.5's seven and the only one `reference_health_spec.md`
§5 left undecided. §16.4 recorded the state exactly: both channels can withhold
judgement, and "how the two are *presented together* is still undecided."

### 22.1 The decision

**They are not merged.** `lambda3_detector/gate2/combined.py` reports each hold
by its own name, side by side with the other two channels, and refuses to
produce a single `hold` or a single `severity`.

The reason is not taxonomic tidiness — it is that **the two holds have different
remedies**, and one label would send an operator after the wrong one:

| hold | channel | remedy |
|---|---|---|
| `gate2a_axis_reference_thin` | A, via the diagnosis | hand the diagnosis more reference windows — a harness change, and §21.1/§21.2 measured that the windows exist: 503 available under the correct filter, 200 used, covering 0.1542 of the span |
| `node_reference_budget_inadequate` | B | **often nothing.** The node's history is what it is; node 615's 14187 candidates against its peers' 35000–43000 cannot be increased after the fact |
| `diagnostic_did_not_compute` | C | fix the diagnostic. Says nothing about the equipment and nothing about the reference |

Collapsing the first two into one "inconclusive" would tell an operator to wait
for windows that, for node 615, are never coming. Collapsing the third in would
report a software failure as a measurement about a machine.

### 22.2 The invariant

`CombinedFinding.may_suppress` is `False`

- whenever the primary alarm is severe — spec §3's deliberate asymmetry, the one
  place the channels are *not* symmetric, and it holds for all four Gate 2a
  outcomes and with or without a reference report;
- whenever **any** channel is holding, because a hold is not evidence;

and `True` only where Gate 2a actually decided `CONSISTENT` on a non-severe
alarm with no holds. `notifiable_by_gate1_alone` is never reduced by a hold.

Permitted is not wise, and the docstring says so: §18 measured that acting on
`CONSISTENT` lost four of five captured episodes. The module chooses **no**
notification policy — the M0–M4 arms of §19.3 do that — and holds this invariant
whichever arm runs. `severity`, `float()` and `hold` raise `TypeError`.

An absent reference report means Channel B was **not assessed**, which is not the
same as adequate; a report whose seven quantities are all `NOT_ASSESSED` says so
explicitly, and unmeasured is not a hold.

### 22.3 Fixed in tests

`tests/gate2/test_combined_channels.py`, 16 tests: the holds named separately
and `hold` refused; each hold carrying its own distinct remedy; a severe alarm
unsuppressible over every combination; any hold blocking suppression; the three
channels readable independently and never fused; construction refusing an
unknown outcome and severe-without-fired; and the module importing nothing
beyond its siblings and the stdlib.

### 22.4 What is not claimed

This wires nothing into any detector. No notification rate changes, no
comparison is run, no §17/§18 number is revised. It fixes a presentation
invariant so that the next design cannot accidentally suppress on a hold.
