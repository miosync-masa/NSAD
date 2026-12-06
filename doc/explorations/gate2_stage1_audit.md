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
| `Lambda3DualDetector` | not yet | — | queued (§6) |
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
  **1.95×**. An equal-n re-estimate of the same statistic still gives **1.60×**, so the shrinking
  window accounts for only about a 1.2× factor and most of the enrichment is the generic effect of
  an argmax over 121 lags. Both numbers are kept so neither is overstated.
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
