# NSAD scorer response matrix — proposal, not a result

**Status: PROPOSAL. Nothing here has been run. No result in this file.** Recorded so the design is
not lost; it is not part of the frozen M100 Phase 1 plan, it changes no Phase 1 hypothesis, and it
is not the Phase 2 plan either. Proposed by the user (2026-12-05) after the Phase 1 §13 results.

## Why

Phase 1 §13 established three things about the frozen six-scorer NSAD on idle rack 0:

1. The NSAD **unknown** channel is the GMM T0 channel, frame for frame, by construction.
2. There is a substantial **scorer-only** quadrant (Q01: unknown = 0, native binary = 1) that the
   likelihood channel cannot reach at all — 2.4–3.0 % of evaluation frames, and under the T1
   threshold about 14× the size of the unknown-only quadrant.
3. Q01 is almost entirely **dynamic**-scorer territory: the one instantaneous scorer
   (`StreamingKernelScorer`, which reads `X[t]` alone) carries 0.5 % of Q01 but 36.9 % of Q11.
   This holds under all three attribution rules tried (`nsad_attribution_rules.csv`): the
   argmax-ratio scorer, every scorer at or over its own regime threshold counted once each, and
   the share of frames with at least one such scorer. In Q01 the static share is 0.33–0.97 % under
   each; the rules differ only in Q11, where both classes often fire together. The mean number of
   scorers over threshold in a Q01 frame is 1.47–1.52.

§13 then tried to justify the scorer channel by asking whether Q01 episodes *precede* an unknown
state. With a matched, censored design that enrichment turns out to be weak (≈1.4–2.1× at 1–6 h,
gone by 48 h) and, worse, the scorer that produces half of all Q01 episodes
(`StreamingStructuralScorer`, 389 of 1,103 under T1) shows **no** precedence at all (1.00 at 6 h).

That test was the wrong question. Asking whether the scorer channel anticipates the likelihood
channel is asking one instrument to predict another. The GMM represents **where normal is**; the
scorers measure **how the trajectory is departing**; what a departure means is a decision for a
layer above both. A scorer that reacts to a structural change which never becomes a
low-likelihood state has not failed — it has measured something the likelihood channel does not
represent.

What is missing is not a better detection metric, and — correcting an earlier statement in the
§13 discussion — it is not the measurand either. Each scorer **already has** a mathematical
measurand, by definition:

| instrument | measurand |
|---|---|
| GMM floor | log-likelihood under the reference mixture, a function of the current frame alone |
| `StreamingJumpScorer` | local abruptness, over rolling windows 5 / 20 / 50 / 200 |
| `StreamingGradualScorer` | smoothed temporal displacement, causal Gaussian weighting |
| `StreamingStructuralDriftScorer` | sustained structural displacement, local window 200 |
| `StreamingReconstructionScorer` | reconstruction residual of a delay-embedded window (20) |
| `StreamingKernelScorer` | distance in the polynomial kernel feature space, current frame alone |
| `StreamingStructuralScorer` | structural change of the delay-embedded trajectory (20) |

What does not exist is the **response specification** of those instruments: sensitivity,
detection limit, selectivity, invariance, response and recovery time, blind spots, redundancy.
This is a **second** calibration stage, not a first. NSAD already performs a statistical
calibration against reference-normal data: each scorer's per-regime threshold is a percentile of
its own score distribution on the calibration blocks, the combined score is divided by that
regime's `combined_tau`, and the unknown floor is a percentile of the reference log-likelihood.
That stage fixes *how much of this scorer's own scale counts as unusual here*. What it does not fix
is *which mathematical property of the input the scorer is answering to*. An accelerometer is
specified in both stages too: zero and span against a known reference first, then frequency
response, cross-axis sensitivity and rectification against known inputs. The response matrix is
the second stage, and §13's weak precedence result is what a stage-1-only instrument looks like.

## What to measure

With the fitted model frozen, each scorer is a map \(S_k\) and each transformation a map
\(T_{j,\varepsilon}\) on the input, so the response is

\[ R_{kj}(\varepsilon) \;=\; S_k\!\left(T_{j,\varepsilon}X\right) - S_k(X). \]

Three things have to be pinned down before that expression means anything, because the streaming
NSAD is not quite \(S_k:\mathcal X\to\mathbb R\) frame by frame:

1. **\(S_k\) is windowed.** It is \(S_k(X, t)\), reading \(X[\,t-w+1 : t\,]\). The response is
   therefore a function of \(t\) relative to where the transformation was applied, which is what
   gives response and recovery time for free.
2. **The threshold is per regime.** The reported quantity must be given in both forms: the raw
   score difference, and the difference in the ratio to that scorer's own threshold. The latter is
   the one that decides the binary channel.
3. **The regime assignment can move under \(T\).** If it does, the threshold moves with it, and a
   response then mixes scorer sensitivity with regime reassignment. Every cell is therefore
   measured twice: once with the regime **held** at its untransformed assignment, and once with the
   regime **re-inferred** from the transformed input. The difference between the two is itself a
   result — it says how much of the NSAD response is regime routing rather than scoring.

No refit, no threshold change, no change to `FROZEN_CONFIG`.

The transformations each hold something fixed and break something else, so a response localises
which property the scorer reads:

| # | transformation | holds fixed | breaks | question |
|---|---|---|---|---|
| T1 | random permutation of the time order of frames | the marginal distribution of every feature, exactly | all temporal structure | which scorers read time order at all? |
| T2 | per-feature independent circular shift | every marginal, every autocorrelation | the cross-feature correlation structure | which scorers read between-feature relations? |
| T3 | phase randomisation per feature (surrogate with the same power spectrum) | marginals approximately, the autocovariance exactly | higher-order / non-linear temporal structure | which scorers read more than second-order time structure? |
| T4a | rotation of the **input only** by a random orthogonal matrix | the covariance spectrum of the data | the alignment with the fitted basis — and, for a fixed anisotropic mixture, the likelihood is **not** preserved | which scorers are basis-dependent? |
| T4b | rotation of the input **and** of the reference together (GMM \(\mu,\Sigma\), every scorer's calibration) | the likelihood exactly, and every quantity built from inner products or norms in the rotated space | the per-coordinate identity of the features | coordinate invariance — but only for the scorers that *should* be invariant; see below |
| T5 | local time warping (compress or dilate a window, resample) | the visited set of states | the rate along the trajectory | which scorers read speed rather than position? |
| T6 | local trajectory deformation (displace a short window along one principal direction, return to the original path) | the start and end state, the global distribution | the path between them | which scorers read the path rather than the endpoints? |
| T7 | monotone marginal transform (rank-preserving, e.g. per-feature quantile map to another shape) | the rank order of every feature in time | the marginal shape and so the likelihood | separates rank/order structure from distributional position |
| T8 | amplitude scaling of one subsystem only | everything about the other subsystems | that subsystem's scale | per-subsystem sensitivity, for comparison with §11 |

Each row is applied at several strengths, including strength zero as a negative control, and the
largest strength applied is recorded with every cell so that a null entry can be read as the bound
it is. Each is also applied over several window lengths so that the window parameters of the scorers (jump 5/20/50/200, gradual's
causal Gaussian window, drift 200, struct and recon 20) can be read off the response curves.

### Which scorers must be rotation-invariant, and which are basis-dependent by definition

T4b is **not** a test that all six must pass. Requiring identity from every scorer would be wrong:
some of them are basis-dependent in their definition, and that is a property to be specified, not a
bug to be found. The classification below is derived from the implementations, before any
measurement, so the test has something to be wrong against:

| channel | reads | rotation-invariant under T4b? |
|---|---|---|
| GMM floor | \(x_t\) against \(\mu,\Sigma\) | **yes** — rotating \(\mu\) and \(\Sigma\) with the data leaves the Gaussian density unchanged |
| `StreamingStructuralScorer` | \(\lVert z_t - z_{t-1}\rVert\) of the flattened delay window, z-scored against its own calibration | **yes** — the block-diagonal rotation is orthogonal, so the step norm and its calibration mean and sd are all unchanged |
| `StreamingReconstructionScorer` | residual norm after projecting the centred delay vector on the top-\(r\) SVD subspace | **yes** for a corresponding rotation of the stored subspace; **not guaranteed** if the SVD is recomputed — see below |
| `StreamingJumpScorer` | rolling statistics of `buf.mean(axis=1)` | **no, by definition** — the scalar \(\tfrac1d\mathbf 1^\top x\) is not rotation-invariant |
| `StreamingGradualScorer` | causal Gaussian weighting of the same scalar | **no, by definition** |
| `StreamingStructuralDriftScorer` | local window of the same scalar | **no, by definition** |
| `StreamingKernelScorer` | polynomial kernel distance — **after a per-feature z-normalisation** | **no** — the polynomial kernel itself needs only inner products, but `_normalize` divides each coordinate by that coordinate's own calibration sd, which rotation does not commute with |

#### Reconstruction needs two separate tests, not a tolerance

An earlier version of this note said the reconstruction scorer is invariant "up to the sign and the
degenerate-subspace freedom of the SVD, so a numerical tolerance is needed". The sign part was
beside the point: the scorer uses the **projector**

\[ P_r = V_r V_r^\top, \]

and flipping the sign of any right singular vector leaves \(P_r\) unchanged, so the residual
\(\lVert z_c - P_r z_c\rVert\) is sign-invariant outright. No tolerance is needed for that.

The real boundary is the **truncation**. The frozen scorer keeps \(r = 5\) components of a delay
window of 20 frames. If \(\sigma_r = \sigma_{r+1}\), the retained subspace is not unique at all:
any rotation inside the degenerate eigenspace gives a different \(P_r\), and an arbitrarily small
perturbation of the input can move the subspace by a finite amount. A numerical tolerance does not
cover that, because the difference is not small.

So T4b splits once more for this scorer:

| test | what is rotated | expected |
|---|---|---|
| T4b-i | the **stored** subspace: \(V_r \to V_r B^\top\) and the stored mean, with \(B\) the block-diagonal rotation on the delay window | **exact identity** of the residual. A difference is an implementation fault. This is the coordinate-invariance test. |
| T4b-ii | the calibration data, with the **SVD recomputed** on it | identity only when the spectrum is well separated at the cut. A difference measures **subspace-selection non-uniqueness**, a property of truncating at \(r\), not coordinate dependence. |

Reporting T4b-ii without T4b-i would conflate the two, which is why they are separated.

The spectral gap at the cut is therefore a required diagnostic beside every reconstruction cell.
It has been measured on this data (`recon_subspace_spectral_gap.csv`), over the compact reference
blocks of each condition, 41,869 delay vectors each:

| condition | delay dimension | \(\sigma_5\) | \(\sigma_6\) | \(\sigma_5/\sigma_6\) | relative gap |
|---|---|---|---|---|---|
| M1-A | 400 | 980.96 | 813.59 | 1.206 | 17.1 % |
| **M1-B** | 400 | 658.56 | 633.65 | **1.039** | **3.8 %** |
| M1-C1 | 80 | 245.57 | 208.45 | 1.178 | 15.1 % |
| M1-C2 | 480 | 856.10 | 714.50 | 1.198 | 16.5 % |

Strict degeneracy does not occur, so the subspace is well defined everywhere — but on **M1-B** the
two singular values are 3.8 % apart, which is close enough that a rotation followed by a refit can
reorder them or turn the retained subspace by a large angle. The concern is live on this data for
that condition, not hypothetical, and it is the condition most of §13 is reported on.

#### The same split applies wherever calibration fits a basis

This is not special to the reconstruction scorer. Any channel whose calibration contains a fitted
basis, a clustering or an ordering has the same two tests: rotate the fitted object, which must be
exact, against refit on rotated data, which need not be. The GMM floor is the other instance —
rotating \(\mu\) and \(\Sigma\) is exact, whereas refitting by EM on rotated data need not
reproduce it, since the initialisation is not rotation-equivariant even with the seed fixed. Every
cell of the matrix therefore states which of the two it is.

The kernel row corrects an expectation of mine: because the polynomial kernel is a function of
inner products alone, it looks rotation-invariant, and it would be without the per-feature
normalisation in front of it. So T4b splits into an **identity requirement** on the first three
rows — where any difference beyond numerical tolerance is an implementation fault — and a
**measurement** on the last four, whose basis dependence is then a specified characteristic with a
magnitude attached.

Where the rotation is applied matters as much as whether it is. The inference path already
normalises per feature, `buf = (X - clean_mu) / clean_sd`, before anything else runs. A rotation
applied to the raw features is therefore partly undone by that step. T4b must be applied to the
**normalised** buffer, with the GMM parameters and every scorer's calibration rotated to match;
T4a, the input-only sensitivity test, is applied at the same point so the two differ in one thing
only.

### The history-controlled contrast

The cleanest cell of the whole matrix needs no transformation strength, no fault label and no
future unknown state. Construct two input histories, A and B, that reach the **same current frame**
through different paths — for instance a smooth transition and a reordered one — with the set of
visited states held identical:

| held identical between A and B | measured |
|---|---|
| the set of visited states | — |
| the final frame \(x_t\) | — |
| the GMM log-likelihood at \(t\) | **identical by construction** |
| `StreamingKernelScorer` at \(t\) | **identical by construction** |
| the five windowed scorers at \(t\) | the experiment |

The first two rows are not predictions, they are identities: both read \(x_t\) alone against a
fixed reference. That makes this contrast serve two purposes at once. It measures the **magnitude**
of the windowed scorers' history dependence — if their output differs while the current frame does
not, they are measuring information that the current state does not determine, stated directly and
without any matched-control machinery. And the two identity rows are a **implementation integrity
test**: if the GMM likelihood or the kernel score differs at all between A and B, the inference
path is leaking history somewhere it should not.

This is the contrast that §13.4's matched-control analysis was reaching for and could only
approximate. Here the confounding is removed by construction rather than by matching.

## Outputs

- **Response matrix** `scorer × transformation × strength`: the per-scorer ratio, with the
  strength at which each scorer first exceeds its own threshold (its detection floor for that
  property) and the strength at which it saturates.
- **Blind-spot table**, stated as a bound and never as an absolute. Two separate columns, because
  they are different claims:
  - *proved invariance* — the response is zero by a derivation, as in the first three rows of the
    T4b table above. This is the only column that may say "does not respond".
  - *no response up to the strength tested* — the largest \(\varepsilon\) actually applied, with
    the observed response and the noise floor beside it, so the entry reads "no response up to
    \(\varepsilon_{\max}=\dots\)" and never "blind". An untested strength is not a blind spot,
    and nothing here can establish blindness outside the range run.
- **Redundancy structure**: which scorers respond to the same transformations, i.e. where the six
  overlap and where each is alone. The expectation from §13 is that the kernel scorer's column
  resembles the GMM likelihood's column; this would measure that instead of assuming it.
- **The likelihood channel's own row**, so that what the GMM represents and what it does not is
  stated in the same units as the scorers. A null response is a result: if permuting the time order
  leaves the likelihood unchanged, that is the instantaneous definition behaving correctly, not a
  defect.

### The specification this is meant to produce

| instrument characteristic | how it is measured here |
|---|---|
| sensitivity | \(\partial R_{kj}/\partial\varepsilon\), the response against transformation strength |
| detection limit | the smallest \(\varepsilon\) at which the scorer crosses its own threshold |
| selectivity | the profile across \(j\) at fixed \(\varepsilon\): which properties it answers to |
| response time | frames from the onset of the transformation to the threshold crossing |
| recovery time | frames from the end of the transformation back inside the threshold |
| invariance | the transformations that leave the response inside the noise floor |
| blind spots | the transformations with no response up to the largest strength tested, reported as that bound; absolute invariance only where it is derived |
| redundancy | the correlation of response columns between scorers |

With those eight, the six scorers stop being an ensemble to be averaged and become a set of
instruments to be selected from, per machine and per observation goal — which is also where the
compute saving is, since a condition that needs only two of the six need not run all six.

Added by §A3.2, for the two delay-embedded scorers: the **ratio \(L/W\)** of input deformation
duration to observation window length, and **beside it the observed co-firing run duration**, which
is what the instrument shows and is measured to be nearly independent of \(L\) (at \(L=1\) the
observed run is already \(\approx W\)). Both are required: \(L/W\) is the design knob, the
observed duration is the only quantity that also exists in the field. Retained unchanged: the
separation of static from dynamic redundancy (§A4), the **signed** structural z rather than its
absolute value, and the memory-bound identity as a permanent test
(`test_scorer_identities.py::test_memory_length_is_exactly_the_predicted_last_affected_frame`).

## Constraints

- The frozen NSAD core, `FROZEN_CONFIG` and the production default are not changed. The
  transformations act on the **input**, never on the model.
- Synthetic transformations of real reference data are not a fault model and not a benchmark. The
  result is a statement about what each scorer can observe, not about detection performance, and
  not about any failure mode of a real machine.
- Nothing here licenses a claim of fault detection, diagnosis, causality or production readiness.
- A scorer's response to a synthetic transformation does not establish that the corresponding
  physical change occurs on real hardware, nor at what rate.

## Relation to the other phases

Independent of Phase 2 (conditional normality on rack 30), which needs real workload-conditioned
data. This proposal needs no new data at all: reference-normal frames and a fitted model are
enough. It could therefore run in parallel with Phase 2 data preparation, and its output is what a
later phase would need in order to say which scorer to read for which kind of departure.

---

# Addendum — recovery dynamics and dynamic redundancy

Added after §13.6 and §13.7 of the Phase 1 results. Those sections observed, in all four input
representations, that the composite firing state enters as `recon+struct` and leaves through
`struct`: reconstruction falls silent before structural at 2.67–5.39:1, a ratio that 0–2 of 20
base-rate-and-autocorrelation-preserving surrogate draws reach. Onset order shows no such
consistency. This addendum turns that observation into something the response matrix can test.

The separation of record kept throughout: **derived** (follows from a definition), **predicted**
(fixed before the experiment), **observed** (measured), **unresolved** (physical interpretation).
Nothing in the first two categories is revised after seeing a result.

## A1. Derived: what the two delay-embedded scorers measure

With window \(W\), normalized observation \(x_t \in \mathbb{R}^d\), and the delay embedding
\(z_t = (x_{t-W+1}, \dots, x_t) \in \mathbb{R}^{Wd}\):

$$D_R(t) = \lVert (I - P_r)(z_t - \mu)\rVert, \quad P_r = V_r^{\!\top} V_r \qquad
D_S(t) = \lVert z_t - z_{t-1}\rVert$$

Because \(z_t\) and \(z_{t-1}\) overlap in \(W-1\) blocks, the difference is the stack of one-step
displacements, and

$$D_S(t)^2 \;=\; \sum_{s=t-W+1}^{t} \lVert x_s - x_{s-1}\rVert^2
\qquad
D_S(t)^2 - D_S(t-1)^2 \;=\; \lVert x_t - x_{t-1}\rVert^2 - \lVert x_{t-W} - x_{t-W-1}\rVert^2$$

So the structural measurand is a window-integrated squared displacement in the **original**
observation space, updated by one displacement entering and one leaving. The reconstruction
measurand is a perpendicular distance from a fitted subspace. The two are geometrically different
objects:

| idealized mathematical state | \(D_R\) | \(D_S\) (the measurand) |
|---|---|---|
| inside the normal subspace, ordinary motion | small | typical |
| inside the normal subspace, excessive motion | small | large |
| outside the normal subspace, at rest | large | small |
| outside the normal subspace, excessive motion | large | large |

**Status: derived, and checked against the shipped code.**
`tests/m100/phase1/test_scorer_identities.py` verifies both identities on a real normalized M100
feature buffer to machine precision (atol 1e-9 and 1e-8), and verifies that
\(P_r = V_r^{\!\top}V_r\) is symmetric idempotent and that flipping the sign of every stored basis
vector leaves the residual bit-identical. Delay vectors overlap, so a test input must be built as
a sequence in \(x\), never as independent \(z\) vectors.

### A1.1 One property the geometry alone does not show

The table above is about the **measurand**. The published score is not the measurand in both
cases, and the difference matters for every prediction below.

| scorer | published score | shape |
|---|---|---|
| reconstruction | \(D_R(t)\) | one-sided, monotone in the measurand |
| structural | \(\bigl\lvert (D_S(t) - m_{\text{cal}}) / s_{\text{cal}} \bigr\rvert\) | **two-sided** |

Structural publishes the absolute calibrated z-score of its measurand, so an abnormally **small**
step distance scores as highly as an abnormally large one. A frozen trajectory is not a silent
frame for this scorer; the test file asserts this directly (a held-constant segment gives a
measurand below the calibration mean and a score above 1.0). Reading the third row of the table as
"structural stays quiet while the system sits displaced and still" is therefore wrong.

This has a direct consequence for the recovery asymmetry of §13.7, and it is a **hypothesis-B
mechanism sharper than "different relaxation rates"**: if the system is transiently quieter than
calibration-normal while settling after a disturbance ends, structural keeps firing on the quiet
side of its own two-sided statistic while reconstruction, being one-sided, has already cleared.
That would reproduce "structural clears last" with no dynamical property of the machine
whatsoever. The pulse test must therefore record the **signed** z-score of \(D_S\), not only its
absolute value, so that a late structural firing can be classified as above-mean or below-mean.
A below-mean tail is instrument; an above-mean tail is not explained this way.

## A2. Predicted: memory length, fixed before any pulse is run

Let the deformation be present for the last time at frame \(T\) and the series be returned exactly
to the undeformed one from \(T+1\). Neither delay-embedded scorer carries recursive state — both
are pure functions of the current window given a frozen calibration — so the last frame whose
score the deformation can change is fixed by the window alone:

| observer | last frame the deformation can affect | why |
|---|---|---|
| GMM | \(T\) | function of the current frame |
| kernel | \(T\) | reads \(X[t]\) alone |
| reconstruction | \(T + W - 1\) | reads \(z_t\) |
| structural | \(T + W\) | reads \(z_t\) **and** \(z_{t-1}\) |

**Status: predicted and already verified numerically**, by the parametrized test in the file
above: a one-frame impulse changes the score at exactly \(T+W-1\) and \(T+W\) respectively and not
one frame later. At \(W = 20\) and a 15-minute frame this is a 5 h window with a **15-minute**
difference between the two.

This is the range over which the input deformation can still reach the score. It is **not** a
prediction that the measured difference in threshold-crossing recovery time will be 15 minutes.
The crossing times depend on the projection direction, the deformation strength and shape, the
underlying series and the two thresholds, and nothing fixes them to the memory bound. Observing
\(\Delta t_{\mathrm{rec}}\) much larger than 15 min would not contradict this table; observing a
response **after** \(T+W\) would, and would mean the implementation holds state it is not supposed
to hold.

## A3. The pulse test

Against the same undeformed reference series as control:

- impulse; rectangular pulse; ramp; damped oscillation; time-reversed pulse,
- several strengths, several durations (shorter than \(W\), comparable to \(W\), longer than
  \(W\)), several directions in feature space — including directions inside and outside the
  retained subspace \(\mathrm{range}(V_r)\), since the two scorers' geometry says that is the axis
  that separates them.

The rectangular pulse is the discriminating case and is why it is listed. During the flat interior
of an additive rectangular pulse the one-step displacement is unchanged, so the structural
measurand returns to its undeformed value while reconstruction stays displaced; the two edges, by
contrast, inject a displacement that stays in the structural window for \(W\) frames. A single
rectangle therefore drives the two scorers in different parts of its own duration, which is the
cleanest available separation of "displaced" from "moving".

Recorded per run: raw score difference against the control series; each scorer's ratio to its own
threshold; **signed** structural z-score; firing start and end; residual response after release;

$$\Delta t_{\mathrm{rec}} = t_{\mathrm{struct\ off}} - t_{\mathrm{recon\ off}}$$

together-off rate, struct-last rate, recon-last rate; the firing bit pattern and the path through
it; and the net flux of the resulting state sequence.

**Termination rules, fixed now and not after seeing a run.** A scorer is *off* at the first frame
at which its ratio is below 1 and stays below 1 for \(W\) consecutive frames; the off time is that
first frame. A run that has not satisfied this by \(T + 4W\) is **censored** and contributes to no
rate — not counted as "never recovered" and not dropped silently, the mistake §13.7 corrects in
§13.6. A scorer that re-crosses after being declared off starts a **new** episode and the original
off time stands.

### What the test can and cannot settle

| | mechanism | what the pulse test shows |
|---|---|---|
| **B — the instrument** | the scorers' definitions, windows, projections, thresholds and the two-sidedness of A1.1 produce an ordering even for a deformation that is released completely | the ordering is reproduced from a known single deformation |
| **A — the object** | the machine's own motion structure stays disturbed after its position has returned | the ordering is **not** reproduced, or not at the observed magnitude |

Whatever B reproduces becomes part of the instrument specification. Whatever remains is a question
for the next study and **not** evidence for A: the residual is a measurement that A would explain,
not a proof that A is the explanation. It could equally be a deformation shape not in the test set.

### A3.1 Results of the first pulse run

`tests/m100/phase1/pulse_test.py`, 204 runs on one real undeformed rack-0 reference series
(node 2, M1-B, 1,600 reference-period frames; calibration on the first 800, deformation from frame
900), the six frozen scorer classes at the frozen 99th percentile, each against its own threshold.
This rig has no GMM, so its six-bit state is not the production state of §13.6 — the same six
scorers and the same bit order driven by one known input, nothing more. The two probe directions
are derived, not chosen: an offset along \(u\) held over the window perturbs the delay vector by
\(\mathbf{1}_W \otimes u\), so the in-subspace energy fraction is \(u^{\!\top}Mu / (W u^{\!\top}u)\)
with \(M = \sum_j (\sum_w V_j[w,:])(\sum_w V_j[w,:])^{\!\top}\), and the extremes are that matrix's
top and bottom eigenvectors; measured, they are 0.99994 and \(-0.0000\).

**The memory bound holds.** In all 204 runs the largest change against the control series after
\(T+W-1\) (reconstruction) and \(T+W\) (structural) is exactly 0.0. The A2 prediction is confirmed
on the shipped code, and no scorer holds state it is not supposed to hold.

**The rectangle behaves as derived.** For \(L = 60\) frames, averaged over amplitudes:

| direction | part | reconstruction ratio | structural ratio | structural **signed** z |
|---|---|---|---|---|
| out of subspace | flat interior | **6.16** | 0.15 | **−0.69** |
| out of subspace | onset edge | 4.25 | 1.49 | +6.40 |
| out of subspace | release edge | 3.95 | 1.49 | +6.41 |
| in subspace | flat interior | 0.24 | 0.15 | −0.69 |
| in subspace | onset edge | 1.95 | 1.49 | +6.39 |

Inside the flat interior the system is displaced and not moving: reconstruction fires at 6.16 while
structural is silent at 0.15, and its measurand sits *below* its calibration mean. The edges invert
it. The third row of the A1 table is reproduced directly, and the projection direction alone moves
the interior reconstruction ratio by a factor of 26. Structural never fired without reconstruction
in any run (reconstruction alone in 20 runs, structural alone in 0).

**Hypothesis B reproduces the §13.7 ordering, and overshoots it.** Of 94 runs where both fired and
neither was censored: struct-last 49, recon-last 25, together 20. 99.9 % of the §13.7 field runs are
shorter than \(W\) (median 1 h, p90 4.25 h, max exactly 5 h = \(W\)), and restricted to that regime
the bench gives

| | struct-last : recon-last |
|---|---|
| bench, deformation ≤ 17 frames | **9.50** |
| field, §13.7, five conditions | 2.68 – 5.39 |

> **This table is superseded by §A3.2 and its conclusion of "roughly twice the field magnitude" is
> withdrawn.** It is kept here because it is what was concluded from the first run, and because the
> two reasons it was wrong are themselves findings. It stratifies on the *input* duration \(L\),
> which §A3.2 measures to be almost uninformative about what the instrument actually shows — at
> \(L = 1\) the observed co-firing run is already 19–20 frames long — and it puts a bench ratio
> computed under the pre-registered termination rule beside a field ratio computed under the
> legacy one-step rule of §13.7. On the one observable both sides have, and under one rule, the
> bench **under**-produces the asymmetry rather than overshooting it.

A known deformation, released completely, with no object dynamics whatever, produces the asymmetry
in the same direction and at **roughly twice the field magnitude**. Per the A3 table this makes B
sufficient: the field observation carries no residual that requires A. It does not show that no
object-side effect exists — only that this measurement cannot be evidence for one, because an
instrument with nothing behind it does the same thing more strongly.

**The mechanism is the memory bound, not the two-sidedness, and A1.1's proposed mechanism is
falsified here.** In 47 of the 49 struct-last runs \(\Delta t_{\mathrm{rec}}\) is exactly **+1
frame** — the difference between \(T+W\) and \(T+W-1\), 15 minutes, and nothing else. And of the 88
runs with a structural tail after release, **all 88** have a tail lying entirely *above* the
calibration mean (signed z, per-run mean, +4.81 to +43.14, median +15.47). The A1.1 mechanism — a
transiently quiet system keeping the two-sided structural statistic alive on its low side — does
**not** occur in this rig. Recording the signed z is what made that decidable, and it decided
against the mechanism this plan proposed.

**The ordering is not an instrument constant; it is a function of duration.**

| deformation duration | recon-last | struct-last | together |
|---|---|---|---|
| 1 frame | 0 | **20** | 10 |
| 5 frames | 4 | 18 | 2 |
| 20 frames \(= W\) | 8 | 9 | 3 |
| 60 frames \(> W\) | **13** | 2 | 5 |

Shorter than the window, structural clears last by one frame; longer than the window, reconstruction
clears last, by up to 79 frames. "Structural clears last" is therefore a statement about
deformations shorter than the delay window, not about the pair.

**What this leaves open** *(written before §A3.2; the first two sentences are now answered there)*.
The comparison above matches the *rate*, not the *size*: §13.7 recorded
which scorer cleared last but not \(\Delta t_{\mathrm{rec}}\) itself. The bench says the
instrument's own answer is +1 frame almost always. Measuring the field
\(\Delta t_{\mathrm{rec}}\) distribution from the same caches is the sharpest remaining test and
is cheap: concentrated at +1 frame, the instrument explanation is complete; a long tail is the part
this rig does not explain. Also not settled: one reference series, one node, one condition; five
shapes; additive deformations only; and the bench thresholds are each scorer's own calibration
percentile rather than the per-regime thresholds and `combined_tau` of production.

### A3.2 The field distribution, and the comparison on one observable

`tests/m100/phase1/dt_rec_field.py` on the frozen pass 2 caches, and the sensitivity pass added to
`pulse_test.py`. Nothing in §13 is recomputed or altered; no scorer is recalibrated; the frozen core
is untouched. 1,271 composite runs over 15 of the 16 rack-0 nodes (node 19 contributes none in any
condition) and all five input conditions, found as maximal intervals in which both ratios are at or
above 1 on each node's own 15-minute grid.

**Termination is now one rule on both sides.** \(\Delta t_{\mathrm{rec}} = t_{\mathrm{struct,off}} -
t_{\mathrm{recon,off}}\) with the pre-registered A3 rule — off at the first frame below 1 followed by
\(W\) frames all below 1, unresolved by \(T+4W\) is censored. Censoring is negligible: 3 runs by the
rule, 7 by missing data, 0 by the end of a record, out of 1,271. Re-firing after an off is *not*
negligible — 42 to 292 reconstruction re-fires and 64 to 300 structural re-fires per condition — so
these are runs whose scorers cross back, and the first off time is what is being measured.

| condition | runs | resolved | \(\Delta t = +1\) | \(\Delta t = 0\) | \(>0\) | \(<0\) | \(\lvert\Delta t\rvert \ge 2\) | \(\ge W\) | median | min | max |
|---|---|---|---|---|---|---|---|---|---|---|---|
| M1-A | 170 | 170 | 0.329 | 0.082 | 0.753 | 0.165 | 0.541 | 0.035 | +1 | −13 | +24 |
| M1-B | 284 | 280 | 0.343 | 0.196 | 0.707 | 0.096 | 0.411 | 0.029 | +1 | −48 | +32 |
| M1-C1 | 206 | 205 | 0.312 | 0.122 | 0.688 | 0.190 | 0.527 | 0.024 | +1 | −22 | +28 |
| M1-C2 | 261 | 260 | 0.408 | 0.165 | 0.689 | 0.146 | 0.377 | 0.012 | +1 | −7 | +24 |
| M1-I | 350 | 346 | 0.327 | 0.202 | 0.653 | 0.145 | 0.436 | 0.006 | +1 | −38 | +10 |
| **pooled** | **1,271** | **1,261** | **0.345** | **0.164** | **0.692** | **0.144** | **0.447** | **0.019** | **+1** | −48 | +32 |

The modal value is +1 frame and the median is +1 in every condition, which is the instrument's own
answer and is reproducible across conditions to within 0.31–0.41. But **+1 accounts for only a third
of the runs**, 44.7 % sit at \(\lvert\Delta t\rvert \ge 2\), and there is a clear +2 shoulder (435
runs at +1, 219 at +2) and tails to −48 and +32 frames. Per node the picture is not uniform: over
the 48 (condition, node) cells with at least 10 runs, 40 have structural clearing last in a majority,
8 do not, and the per-cell \(\Delta t = +1\) rate runs the whole way from 0.00 to 1.00 (median 0.33).
A few cells invert outright — M1-A node 4, 13 runs, median \(-2\), structural last in none of them.

**The legacy rule beside it.** §13.7's one-step rule — which bit is still up in the single state-run
immediately after the composite run — measures no gap, so it can only say which scorer, not by how
much. On the runs enumerated here it reproduces §13.7's published counts: struct-last / recon-last of
97/18, 120/28, 107/40, 159/37, 124/32 against the published 97/18, 120/28, 107/40, 160/37, 125/32 —
exact in three conditions and one run out in two — hence published ratios 5.39, 4.29, 2.67, 4.32,
3.91 against 5.39, 4.29, 2.68, 4.30, 3.88. The `together` count and therefore the run total differ
substantially (M1-A: 55 here against 89 published) because the two definitions of "together" are not
the same: the legacy rule calls a run together when the *next state-run* has both bits down, this
module when both ratios fall below 1 at the same frame. The published ratio is unaffected. Where the
legacy rule does name a scorer, the two rules agree in 86.9 % of runs; it is silent (calls
"together") in 493 of 1,261, where the pre-registered rule resolves a signed gap in 326 of those 493.

Under the pre-registered rule the field ratios are 4.57, 7.33, 3.62, 4.71, 4.52 — same direction as
§13.7, somewhat larger, because the finer rule converts "together" into a signed gap.

**The comparison condition, unified.** The input duration \(L\) and the observed co-firing run
duration are not the same quantity, and on the bench they are nearly unrelated: at \(L = 1\) the
observed co-firing run is already 19–20 frames long, at \(L = 60\) it is 17–38 (median 19.5). The
bench's observed duration is set by \(W\), not by \(L\) — which is why stratifying on \(L\) was the
wrong comparison. Recording the co-firing duration on the bench, on exactly the field's definition,
gives:

| co-firing run, frames | field runs | share | bench runs | share |
|---|---|---|---|---|
| 1 | 276 | 0.219 | 0 | 0.00 |
| 2–5 | 318 | 0.252 | 0 | 0.00 |
| 6–20 | 628 | 0.498 | 62 | 0.66 |
| > 20 | 39 | 0.031 | 32 | 0.34 |
| median | 6 frames | | 20 frames | |

**The bench never produces a short co-firing run at all.** Its 5th percentile is 17 frames; 47 % of
the field's runs are shorter than that, so for half of the field distribution there is no bench
counterpart to compare against. Within the overlap:

| co-firing run | side | n | \(\Delta t = +1\) | \(\Delta t = 0\) | \(\Delta t \ge 2\) | \(\Delta t \le -2\) | struct-last : recon-last |
|---|---|---|---|---|---|---|---|
| 6–20 | field | 628 | 0.379 | 0.070 | 0.392 | 0.110 | **4.84** |
| 6–20 | bench | 62 | 0.484 | 0.242 | **0.032** | 0.210 | **2.13** |
| > 20 | field | 39 | 0.667 | 0.000 | 0.256 | 0.051 | **12.0** |
| > 20 | bench | 32 | 0.531 | 0.156 | **0.000** | 0.188 | **1.70** |

So, on one observable and one rule: the bench reproduces the **sign** and the **modal +1** — it is in
fact *more* concentrated at +1 than the field in the 6–20 bucket (0.484 against 0.379) — and it
reproduces **none of the positive gap of two frames or more**, which is 0.392 of field runs in that
bucket and 0.032 of bench runs, a factor of 12. Pooled over everything the figures are 0.347 against
0.021, a factor of 16. The bench's own \(\lvert\Delta t\rvert \ge 2\) mass is almost all *negative*
and comes from long rectangles where reconstruction clears last by up to 79 frames.

**Threshold sensitivity.** This rig has one global threshold per scorer; production has one per
regime. Since \(\mathrm{ratio} = \mathrm{score}/\mathrm{threshold}\) and nothing else in the
termination rule touches the threshold, a production threshold is applied *exactly* by rescaling the
bench ratio by \(\mathrm{thr}_{\mathrm{bench}}/\mathrm{thr}_{\mathrm{prod}}\). The 20 per-regime
pairs recovered from the pass 2 caches as `raw/ratio` span reconstruction 8.34–309.7 and structural
1.30–47.70, a factor of 37 each, and what matters is their *ratio*, which spans 2.18–15.13 against
the bench's 6.85. Re-reading all 204 runs against each:

* structural clears last in a majority in **20 of the 21 threshold sets** (rates 0.418–0.750). The
  one exception is M1-C1 regime 3, the smallest threshold ratio at 3.91, where recon-last 0.434
  edges out struct-last 0.418. The direction of the §13.7 ordering is therefore not an artefact of
  this rig's thresholds.
* the \(\Delta t = +1\) concentration is **not** robust: 0.083 to 0.735 across sets, with the median
  gap moving to +2 for M1-I regime 4. The modal value is threshold-dependent in a way the ordering
  is not.

**The signed structural z is not recoverable from these caches**, and this is a cache-design
limitation, not a result. The pass 2 cache stores `raw` \(= \lvert z\rvert = \lvert D_S - m\rvert/s\)
and the per-regime calibration constants \(m, s\) are not cached; no Phase 1 model was saved, so they
cannot be recovered after the fact. One exact statement does survive without them: a below-mean frame
has \(D_S \ge 0\), hence \(\lvert z\rvert = (m - D_S)/s \le m/s\), so **if \(m/s\) is below the
threshold then no below-mean frame can fire at all** and every structural firing is necessarily an
over-displacement. On the bench series this is decisive — \(m/s = 2.15\) against a threshold of
4.47 — and it agrees with the measured result of §A3.1, where all 88 structural tails lay entirely
above the mean. Settling it in the field needs one float per (condition, regime): caching \(m/s\),
or one extra pass recording the signed z. Until then the field's over- / under-displacement split is
**unmeasured**, and nothing here assigns it. Note also the converse: the sign alone would not
separate an object-side cause from an instrument-side one even if it were measured — the flat
interior of a bench rectangle is below-mean with no object behind it at all.

#### Interpretation

Settled: a known deformation, applied to a real undeformed series and released exactly, with no
object dynamics whatever, reproduces the §13.7 recovery asymmetry **in the same direction**, and the
mechanism is the \(T+W\) against \(T+W-1\) memory bound. That stands unchanged, and it stands in all
but one of the 21 production threshold sets.

Not settled, and now quantified: the artificial deformation does **not** reproduce the field
distribution. It never produces a short co-firing run, so half the field distribution has no bench
counterpart; and where the two do overlap it produces essentially no positive gap of two frames or
more, which is a third of the field's runs. The field's +2 shoulder, its 0.447 mass beyond
\(\lvert\Delta t\rvert = 1\), and its per-node heterogeneity are unexplained by this rig.

That unexplained part is **not** attributed to object-side recovery dynamics, and this measurement
cannot support such an attribution. The bench covers five shapes, two directions, four input
durations, one node, one condition, one reference series, additive deformations only, and a single
clean release — and the field's own re-firing counts (up to 300 per condition) say the field is
mostly *not* in the single-clean-release regime the bench tests. Candidate explanations that are
entirely instrument- or environment-side and are not yet excluded: deformations that are never fully
released, or released in stages; a regime change inside a run, which moves both thresholds and has
no bench analogue at all (the sensitivity pass shows the modal gap is threshold-sensitive); input
shapes outside the five tested; and node-to-node differences in the retained subspace. Separating
those from an object-side cause needs a different measurement, not a reading of this one.

#### What goes into the specification

\(L/W\) — input deformation duration over observation window length — is now part of the response
characteristic, recorded per run in `pulse_runs.csv`, together with the observed co-firing run
duration, because the two are measured here to be nearly independent and only the second exists on
both the bench and the field. A specification that quotes only \(L/W\) would not predict what the
instrument shows; one that quotes only the observed duration would not say what was injected.

**Outputs.** `dt_rec_field_runs.csv` (1,271 runs, both rules per run),
`dt_rec_field_summary.csv`, `dt_rec_field_per_node.csv`, `dt_rec_field_histogram.csv`,
`dt_rec_field_by_cofire_duration.csv`, `dt_rec_production_thresholds.csv`,
`dt_rec_unified_comparison.csv`, `pulse_threshold_sensitivity.csv` (4,488 rows),
`pulse_threshold_sensitivity_summary.csv`, `pulse_by_cofire_duration.csv`.

## A4. Four kinds of redundancy

§13.6 measured a strong per-frame overlap between reconstruction and structural (Jaccard
0.50–0.60). §13.7 measured what the sequence loses if either is dropped: 34–46 % of the distinct
observed transitions and 36–58 % of the net directional flux, in every condition and both
directions, and the recovery asymmetry becomes unobservable by construction. These are different
quantities and the design must name which one it is using.

| kind | what it compares |
|---|---|
| static | firing overlap at the same instant |
| dynamic | overlap in transitions, order, dwell and recovery path |
| geometric | the measurands themselves and their responses to deformation |
| engineering | whether removal loses information the stated purpose needs |

Deleting an observation axis is a projection \(f\) on the state space, under which

$$J'_{uv} = \sum_{a:\,f(a)=u}\ \sum_{b:\,f(b)=v} J_{ab}
\qquad\Longrightarrow\qquad
\sum_{u,v}\lvert J'_{uv}\rvert \;\le\; \sum_{a,b}\lvert J_{ab}\rvert$$

on the same transition counts, by the triangle inequality. **The decrease is therefore a property
of the projection and is not by itself evidence that the axis was needed** — any projection
decreases it, and a flux that was pure noise would decrease too. What §13.7 measured that does
carry information is *which* transitions and *which* cycle disappear: the
`none → recon+struct → struct → none` triangle, whose asymmetry is the one structure in §13.6 that
beat both surrogates. A future pruning study should therefore report the lost cycles by name, not
only the lost flux total, and should check a randomly chosen axis as a baseline for how much flux
an arbitrary projection removes.

**Design rule.** Do not prune a scorer on co-firing rate alone. State the observation information
the deployment must keep, then choose the set. Reconstruction and structural both stay for now.

### A4.1 Open research questions, fixed after §A3.2 and before the next experiment

§A3.2 left a measured, quantified gap: the bench reproduces the sign and the modal value of the
field recovery asymmetry and reproduces neither its spread nor half of its distribution. These are
the questions that gap raises, written down **now**, before any new deformation is chosen, so that
the next experiment is designed against a fixed list rather than fitted to the field distribution.
None of them is a hypothesis about the object.

**Q1. Separate four things that are all called "memory".** They are different quantities and this
study has so far conflated at least the first and the third.

| | what it is | where it is fixed | measured? |
|---|---|---|---|
| mathematical memory | the last frame whose score a deformation can change: \(T+W-1\) and \(T+W\) | the scorer's own definition; an identity | yes, exactly, 204/204 runs |
| statistical calibration | \(m\), \(s\), the percentile threshold — what counts as large | the calibration window | partly; the field \(m, s\) are not cached |
| decisional memory | how long the *ratio* stays at or above 1, and the termination rule's \(W\)-frame hold | the A3 rule, a choice | yes, on both sides, as \(\Delta t_{\mathrm{rec}}\) |
| the object's own history dependence | whether the system's state at \(t\) depends on its past | the physical system | **not measured, and not claimed** |

**The mathematical memory identity is maintained, and it is not an upper bound on
\(\Delta t_{\mathrm{rec}}\).** It says that after \(T+W\) the score equals its undeformed value; it
says nothing about when the *ratio* falls below 1 and stays there, which depends on the undeformed
series, the threshold, and the \(W\)-frame hold of the rule. The field's \(\lvert\Delta t\rvert\)
reaches 48 frames, well past \(W = 20\), and that is **not** a violation of the identity — it is
the difference between the two rows of the table above. Any future statement that reads the bound
as a bound on the return-time difference is wrong.

**Q2. Separate threshold *level* sensitivity from threshold *switching*.** §A3.2 measured the
first: re-reading all 204 bench runs against each of 20 production per-regime threshold pairs
leaves the ordering intact in 20 of 21 sets but moves the \(\Delta t = +1\) concentration over
0.083–0.735. It did **not** measure the second: production can change regime *inside* a run, which
moves both thresholds mid-recovery, and the bench has no analogue of that at all. The next rig must
be able to switch thresholds at a chosen frame, so that a fixed-threshold response and a
switching-threshold response are two separate measurements rather than one unresolved mixture.

**Q3. Three new deformation classes, chosen before seeing how they compare.**

* **staged release** — the deformation is removed in two or more steps instead of one, so that the
  "completely released" assumption of §A3 is relaxed in a controlled, known way;
* **repeated pulses** — a train at several inter-pulse spacings relative to \(W\), because the field
  shows 42–292 reconstruction and 64–300 structural re-fires per condition and the bench tests a
  single episode;
* **near-threshold deformations** — amplitudes placed so that the ratio hovers at 1 rather than
  crossing it decisively, because the \(W\)-frame hold of the termination rule is exactly where a
  marginal crossing is expected to behave unlike a clear one.

**Q4. What produces a short co-firing run?** *(Q4-A and Q4-B answered analytically in §A4.3:
constructible in all five durations, but only on amplitude intervals of order \(10^{-4}\) relative,
none of which survives a \(\pm 10\,\%\) perturbation; four results preserved in §A4.4. **Q4-C
remains an open research question and is not executed**, and the bench is not widened further.)* This is the sharpest single question §A3.2 leaves. The
bench's 5th percentile co-firing run is 17 frames; the field's median is 6 and 47 % of its runs are
shorter than anything the bench produced. Until some input produces a run of 1–5 frames, half the
field distribution has no bench counterpart and no comparison over it is possible. Candidate
mechanisms to test, in this order: a near-threshold amplitude (Q3), a regime switch that raises the
threshold mid-run (Q2), and a deformation whose direction has low in-subspace energy so that
reconstruction crosses only marginally.

**Q5. Compare more than the recovery order, on the same observables and the same rule.** §13.6 and
§13.7 measured re-firing, cycles and net directional flux in the field; the bench so far reports a
state path and an exit-eligible flux per run but these have never been set beside the field figures.
All four — recovery order, re-firing rate, the `none → recon+struct → struct → none` cycle and the
net flux — should be compared under one termination rule and stratified on the observed co-firing
duration, as §A3.2 did for the order alone. Flux comparison must use the exit-eligible estimator
(D12) on both sides, and must report lost cycles by name and against a random-axis baseline, per
§A4 above.

**Q6. Fix the design before the comparison, not after.** The deformation classes, amplitudes,
durations and directions of the next run are to be fixed and written down before any of them is
compared with the field distribution. Choosing a shape or an amplitude *because* it matches the
field's \(\Delta t\) histogram would make the match uninformative: it would fit the instrument model
to the data it is supposed to explain, and the result could no longer distinguish "the instrument
does this" from "a parameter was tuned until it did". This is the reason §A3.1's widened amplitude
grid was published as a probe rather than quietly adopted, and the same rule applies to everything
in Q2–Q4.

**Q7. Cache what is needed to settle the sign.** §A3.2 could not measure the field's over- against
under-displacement split because the pass 2 cache stores \(\lvert z\rvert\) and the per-regime
\(m, s\) are not kept. Future caches should carry the **signed** structural z, or at minimum \(m\)
and \(s\) per (condition, regime) — one or two floats, which also makes the exact criterion
\(m/s < \mathrm{threshold}\) checkable in the field. This is a change to **what is recorded**, in a
new pass that writes new files; **the frozen engine is not modified**, no scorer is recalibrated and
no existing cache is overwritten. Even once the sign is measured, the sign alone will not separate
an object-side from an instrument-side cause — the flat interior of a bench rectangle is below-mean
with nothing behind it — so Q7 removes a blind spot, it does not answer Q1's fourth row.

**And the constraint that outlives all of them.** Whatever these questions return, the part of the
field distribution the instrument does not reproduce is **not** attributed to the object's physical
recovery dynamics. That attribution needs a measurement designed to make it falsifiable — a known
mechanical input on instrumented hardware, §A5 — and not a residual left over from a bench test.

### A4.2 A methodological result: the comparison quantity and the termination rule are part of the claim

This is kept as a finding in its own right, with its history intact, because the correction was
larger than the thing corrected.

§A3.1 concluded that the bench reproduces the §13.7 ordering "at roughly twice the field magnitude",
and from that, that hypothesis B was sufficient and the field observation carried no residual. The
numbers behind it were correct. The conclusion was wrong, for two reasons that had nothing to do
with the numbers:

1. **the two sides were stratified on quantities that are not the same quantity.** The bench knob is
   the input duration \(L\); the field has no \(L\). What both have is the observed co-firing run
   duration — and on the bench these two are nearly independent, because the observed duration is
   set by \(W\): at \(L = 1\) it is already 19–20 frames, at \(L = 60\) it is 17–38. Matching on
   \(L\) was therefore matching on almost nothing.
2. **the two sides were read under different termination rules.** The bench ratio came from the
   pre-registered A3 rule, which measures a signed gap; the field ratio came from §13.7's one-step
   rule, which measures only which scorer and calls 39 % of runs "together".

Fixing both — one observable, one rule — **reversed the direction of the conclusion**: the bench
does not over-produce the asymmetry at twice the field magnitude, it **under**-produces it
(struct-last : recon-last of 2.13 and 1.70 against the field's 4.84 and 12.0 in the two buckets
where the two overlap), and it fails to reach half the field distribution at all. Both the
superseded table and this account are kept in place; nothing is deleted.

The general lesson, which is what makes this worth recording rather than merely admitting: **a
quantitative agreement between a bench model and a field measurement is only as meaningful as the
observable they are matched on and the decision rule they are read under.** Both of those are
choices, both were made separately on the two sides, and neither appeared in the claim. A
reproduction claim should therefore state, as part of the claim: the observable both sides are
stratified on, the termination or decision rule applied to both, and the share of the field
distribution that lies inside the range the bench actually reaches. §A3.2's figures are reported in
that form. The third of those is the one this episode nearly cost us: 47 % of field runs had no
bench counterpart at all, and no amount of agreement over the other 53 % would have said anything
about them.

### A4.3 Q4 answered analytically: short co-firing runs are constructible, on a knife edge

`tests/m100/phase1/firing_boundary.py`. **Not an amplitude sweep, and nothing here is fitted to the
field histogram.** Nothing fits or changes the frozen core, no §13 or Phase 1 result is touched, no
existing cache is read or written, and none of this is used to select anything on Rack 30.

#### Q4-A. The closed forms, and what they settle before any run

Put the deformed series at \(x'_t = x_t + a h_t\), \(h\) a fixed shape times a fixed unit direction,
with the normalization, the basis \(V\), the calibration constants and the thresholds held fixed.
Then both delay-embedded measurands are **exactly quadratic in \(a\)**. With
\(d_s = x_s - x_{s-1}\), \(e_s = h_s - h_{s-1}\), \(\eta_t\) the delay vector of \(h\),
\(g_t = (I-P)\eta_t\) and \(w_t = (I-P)(z_t-\mu)\):

$$D_S(t;a)^2 = A_t a^2 + 2B_t a + C_t,\qquad
A_t=\textstyle\sum_s\lVert e_s\rVert^2,\;\; B_t=\sum_s\langle d_s,e_s\rangle,\;\; C_t=D_S(t;0)^2$$

$$D_R(t;a)^2 = P_t a^2 + 2Q_t a + R_t,\qquad
P_t=\lVert g_t\rVert^2,\;\; Q_t=\langle w_t,g_t\rangle,\;\; R_t=D_R(t;0)^2$$

with \(A_t, P_t \ge 0\), so both parabolas open upwards. **Checked against the shipped
implementation over 850 (shape, duration, direction, amplitude, frame) combinations: maximum
relative error \(6.1\times10^{-16}\) for structural and \(5.4\times10^{-16}\) for reconstruction.**
Both identities are now permanent tests (`test_scorer_identities.py`, 9 tests).

**The two firing rules are different shapes, read off the shipped code and not assumed.**
`StreamingReconstructionScorer.score` returns \(D_R\) itself, uncentred — **one-sided**, fires iff
\(D_R \ge \mathrm{thr}_R\). `StreamingStructuralScorer.score` returns \(\lvert (D_S-m)/s\rvert\)
against a threshold calibrated on \(\lvert z\rvert\) — **two-sided**, fires iff \(D_S \ge U := m+s\,
\mathrm{thr}_S\) **or** \(D_S \le L := m-s\,\mathrm{thr}_S\). So, with \(A_t>0\):

* reconstruction fires **outside** the roots of \(P_t a^2 + 2Q_t a + (R_t - \mathrm{thr}_R^2)\);
* structural fires **outside** the roots of \(A_t a^2 + 2B_t a + (C_t - U^2)\), and **between** the
  roots of \(A_t a^2 + 2B_t a + (C_t - L^2)\).

**Squaring adds no spurious solutions, and the reason is a condition to test rather than a
remark.** \(D_S \ge U \Leftrightarrow D_S^2 \ge U^2\) because \(D_S\ge 0\) and \(U>0\);
\(D_S \le L \Leftrightarrow D_S^2 \le L^2\) because \(D_S\ge 0\) **and only when \(L\ge 0\)**. On
this calibration \(m = 10.9088\), \(s = 5.0774\), \(\mathrm{thr}_S = 4.4694\), so

$$L = m - s\,\mathrm{thr}_S = -11.78 < 0 .$$

**The structural lower branch is therefore empty for every amplitude, every shape and every
direction**, and the module solves no quadratic whose roots would not be roots of the original
inequality. This upgrades a §A3.1 observation into a consequence: "all 88 structural tails lay
above the calibration mean" is not an empirical regularity of that run but what
\(m/s = 2.1485 < \mathrm{thr}_S\) forces — the exact criterion §A3.2 reported, now shown to hold at
every amplitude rather than at the ones that happened to be tried. It is also a *calibration*
property, not a property of the scorer: a calibration with \(m/s \ge \mathrm{thr}_S\) would reopen
the branch, which is why the test asserts the equivalence and skips rather than passes when the
branch is reachable.

**Negative \(a\) is kept.** \(-a\,h\) is the same shape applied in the opposite direction and is as
physical an input as \(+a\,h\), so a negative critical amplitude is a boundary and not an artefact.
Of the widest short-run intervals found below, half are at \(a \approx -340\).

**Direction and amplitude separate, and asymmetrically — but less cleanly than the leading
coefficients suggest.** For a unit \(u\) and scalar shape \(g\), \(e_s = (g_s-g_{s-1})u\), so
\(A_t = \lVert u\rVert^2\sum_s (g_s-g_{s-1})^2\) **cannot depend on the direction**; measured,
\(\lvert A^{\mathrm{in}}_t - A^{\mathrm{out}}_t\rvert \le 4\times10^{-16}\). \(P_t\) does: for a
rectangle of \(L = W\) the out-of-subspace direction gives \(P_t = 20.0\) against \(2.58\)
in-subspace, a factor of **7.8**. So putting reconstruction near its threshold is a two-knob
problem, which is why §A4.1's Q4 listed direction and amplitude as separate candidates.

> **Correction.** An earlier draft of this paragraph concluded from \(A_t\) that "turning the
> direction moves the reconstruction boundary and leaves the structural one where it was". That is
> **wrong**, and §A4.4 states the correct version: the cross term \(B_t(u) = \sum_s\langle d_s,
> e_s\rangle\) pairs the deformation against the undeformed series and *is* direction-dependent,
> and the critical amplitudes are \((-B_t \pm \sqrt{B_t^2 - A_t(C_t-U^2)})/A_t\), so they move with
> the direction too. Measured on this series the smallest positive upper-branch critical amplitude
> shifts by 0.33 % (rectangle, \(L=W\)) and 0.41 % (`reversed`, \(L=60\)) between the two extreme
> directions, and the largest root displacement is **4.14 amplitude units** — one to two orders of
> magnitude more than the widths of the Q4-B short-run intervals below. Direction-independence holds
> for the leading coefficient, not for the boundary.

**The partition.** The union of all critical amplitudes over the horizon cuts the \(a\)-axis into
open intervals on which every frame's reconstruction and structural bit is constant, hence on which
the whole bit sequence is. Over 34 (shape, duration, direction) cells and \(\lvert a\rvert \le 512\)
this gives **5,038 intervals**, of which 3,310 have a co-firing run. The partition is exact for
these two scorers only — the other four are not quadratic in \(a\) — and they are not needed,
because the co-firing run of Q4 is defined by exactly these two bits. **Verified numerically at 992
representative interval midpoints: the predicted bit sequence is identical to the measured one in
992 of 992, with 0 bit mismatches over the whole horizon, and the predicted co-firing duration
matches the measured one in 992 of 992.** The below-mean fraction of every structural tail at those
992 points is exactly 0.000, as \(L<0\) requires; signed-\(z\) tail means run \(+4.47\) to
\(+112.09\).

#### Q4-B. Short co-firing runs: yes, and only on a knife edge

**A co-firing run of 1–5 frames is constructible in a fixed regime with a single pulse.** All five
durations occur, in both directions, in 17 of the 34 cells: 973 of the 3,310 firing intervals carry
one. So the constructibility question is answered **positively**, and the bench's failure in §A3.2
to produce any run shorter than 17 frames was a property of the amplitude grid that was tried, not
of the instrument.

**But the amplitude intervals that do it are extremely narrow, and the structure is bimodal.**

| mechanism | intervals | max width | max relative width | median relative width |
|---|---|---|---|---|
| the whole response is short (one co-firing run, ≤ 5 frames total) | 178 | **0.269** | **0.96 %** | 0.10 % |
| short *first* episode of a fragmented response (e.g. `3\|56`) | 795 | 17.43 | 5.12 % | 0.03 % |

* **Stability: 12 of 973 short-run intervals (1.2 %) survive a \(\pm 1\,\%\) perturbation of the
  amplitude. None of 973 survives \(\pm 10\,\%\).** Against a median \(\lvert a\rvert\) of 31, the
  median interval is 0.01–0.02 wide.
* **A genuinely short whole response is never wider than 0.27 in amplitude**, i.e. under 1 % of the
  amplitude, in any shape, duration or direction tried.
* The wide intervals all belong to the second mechanism and to one identifiable configuration:
  `reversed`, \(L = 60 > W\), \(\lvert a\rvert \approx 320\!-\!365\), every one of them with
  `struct_refires = 1`, state path `0 → 1 → 3 → 2`, \(\Delta t_{\mathrm{rec}} = +1\), reconstruction
  firing for 72–73 frames and structural for 59–62. The short run there is the first of two
  co-firing episodes in a long fragmented response — **the structural bit drops out briefly and
  re-fires** — not a short response.

**What this does and does not say.** It says a single pulse in a fixed regime *can* produce a short
co-firing run, and it says the amplitude set that does so has measure on the order of \(10^{-4}\)
relative. It does **not** say this is what the field does, and no inference about the field's 594
short runs is drawn from it: constructibility and frequency of occurrence are different questions,
and §A4.1's Q6 forbids choosing an amplitude because it would match the field. What the analysis
does supply, without any fitting, is a **direction for Q4-C**: the one mechanism that produced short
co-firing runs over amplitude intervals two orders of magnitude wider than the rest was
**re-firing**, and re-firing is what the field has most of (42–292 reconstruction and 64–300
structural re-fires per condition, §A3.2). That is a lead derived from the geometry, not from the
histogram, and it is the first thing Q4-C should test.

**Q4-C is not started, and the fixed-threshold analysis above is not to be mixed with it.**
Everything in §A4.3 holds one regime and one threshold pair fixed. The pre-registered order stays:
(1) near-threshold deformations, (2) a threshold switch inside a run, (3) a change of deformation
direction, (4) staged release and repeated pulses if needed. A regime-switching analysis is a
separate measurement and will be reported separately, because mixing it with this one would make
neither interpretable.

**Outputs.** `firing_boundary_identities.csv` (850), `firing_boundary_intervals.csv` (5,038),
`firing_boundary_duration_census.csv` (74), `firing_boundary_verification.csv` (992),
`firing_boundary_constants.csv` (2). Three permanent tests added.

### A4.4 Four results preserved from Q4, for the response-characteristic study

Q4-A and Q4-B are **closed** at §A4.3 and the bench is not widened further; Q4-C stays an open
research question, unexecuted. What follows is kept because it is cheap to state and expensive to
rediscover, and because two items correct statements made above. **No additional experiment is
required for any of it**; everything here is either an identity or a figure already measured.

#### 1. The amplitude symmetrization identities, and why the firing boundary is *not* direction-free

The quadratic splits into a part that cannot see the direction and a part that is nothing but the
direction. For the structural measurand, at fixed \(t\) and fixed unit direction \(u\):

$$\frac{D_S(t;a,u)^2 + D_S(t;-a,u)^2}{2} = A_t\,a^2 + C_t,
\qquad
D_S(t;a,u)^2 - D_S(t;-a,u)^2 = 4\,a\,B_t(u)$$

The **symmetrized** part carries \(A_t\) and \(C_t\) and is direction-free: \(A_t\) because
\(e_s = (g_s-g_{s-1})u\) makes it \(\sum_s (g_s-g_{s-1})^2\) for any unit \(u\), and \(C_t\) because
it is the undeformed value. The **antisymmetrized** part is exactly \(4aB_t(u)\) and is *all* of the
direction dependence, and all of the dependence on the sign of the amplitude. Checked against the
implementation over three shapes, both directions, three amplitudes and every seventh frame of the
horizon: maximum relative error \(4.9\times10^{-16}\) for the symmetric identity and
\(1.4\times10^{-11}\) for the antisymmetric one (the latter larger only because \(4aB_t\) passes
through zero, so a relative error is the wrong denominator there).

**The consequence, which corrects §A4.3.** \(A_t\) being direction-free does **not** make the
structural firing boundary direction-free, because the critical amplitudes are

$$a_{\pm} = \frac{-B_t(u) \pm \sqrt{B_t(u)^2 - A_t\,(C_t - U^2)}}{A_t}$$

and \(B_t(u)\) sits in both terms. Measured between the two extreme directions on this series: the
smallest positive upper-branch critical amplitude shifts by **0.33 %** for a rectangle of \(L=W\)
and **0.41 %** for `reversed`, \(L=60\), and the largest displacement of a matched root is **4.14
amplitude units**. Set against §A4.3's short-run intervals — a median width of 0.01–0.02 and a
maximum of 0.269 for a genuinely short whole response — **the direction shift is one to two orders
of magnitude larger than the intervals themselves**, so the knife-edge amplitudes that produce a
short co-firing run are not merely narrow: they are not in the same place for two different
directions. Any future response-characteristic table must therefore index the structural boundary by
\((shape, L/W, \text{direction})\) and not by \((shape, L/W)\) alone.

#### 2. \(\kappa\): one dimensionless number decides which structural branches exist

$$\boxed{\;\kappa \;=\; \frac{m}{s\,\mathrm{thr}_S}\;}$$

* \(\kappa < 1 \iff L = m - s\,\mathrm{thr}_S < 0\): **the lower branch is empty**, at every
  amplitude, shape and direction. Structural can then fire only above its calibration mean, and the
  over- / under-displacement question has one answer by construction.
* \(\kappa = 1\): \(L = 0\), so the lower branch is the single boundary condition \(D_S = 0\) — a
  **perfectly frozen trajectory** over the whole window, and nothing else.
* \(\kappa > 1\): the lower branch is a genuine interval \(0 \le D_S \le m - s\,\mathrm{thr}_S\), and
  an abnormally *quiet* window fires.

On this reference series \(\kappa = \mathbf{0.4807}\), which is why §A4.3 finds the lower branch
empty and why §A3.1's "all 88 structural tails lay above the calibration mean" was never an
empirical regularity. \(\kappa\) is a property of the **calibration**, not of the scorer and not of
the object: it is the ratio of the normal step distance to the width the threshold allows, so a
quieter calibration window or a lower percentile raises it. It is therefore to be **recorded
per calibration** — per condition, per regime, per node, and per derived series in the hardware work
(§A5.1, item 3) — and reported beside any statement about the sign of a structural excursion.
\(\kappa\) is also the single number that makes the field question decidable: §A3.2 could not settle
the field's over- against under-displacement split because \(m\) and \(s\) are not cached, and
caching \(\kappa\) alone would settle **which branches exist**, though not which one a given frame
is on.

#### 3. The two hardware sampling series, stated so they cannot be confused

From one high-rate recording of one physical event, with \(L_{\mathrm{phys}}\) the event duration
and \(\Delta t\) the derived sampling interval:

| | \(W\) | \(\Delta t\) | physical window \(W\Delta t\) | \(L/W\) | what it varies |
|---|---|---|---|---|---|
| **A** | fixed | varied | **varies** | **varies** \(= L_{\mathrm{phys}}/(W\Delta t)\) | the time ratio of the phenomenon to the memory |
| **B** | varied | varied | **fixed** | **fixed** \(= L_{\mathrm{phys}}/W_{\mathrm{phys}}\) | the discretization resolution, at a fixed time ratio |

In B, \(L = L_{\mathrm{phys}}/\Delta t\) and \(W = W_{\mathrm{phys}}/\Delta t\) scale together, so
\(L/W\) is fixed **up to the rounding of \(L\) to an integer number of samples** — the only residual
is that discretization error, which should be reported per derived series rather than ignored. B is
thus the control for A: a response difference in A at matched \(L/W\) cannot be attributed to the
time ratio, and a response difference in B cannot be attributed to it at all, since the ratio did
not move. The three controls of §A5.1 — the decimation rule, a separate calibration per series, and
\(\kappa\) per series — apply to both and must be identical across them.

#### 4. A design principle for event and excursion management

§A4.3 found two mechanically different objects that both present as a short co-firing run, and the
field's own convention (a maximal interval with both bits up) cannot tell them apart:

* an **independent short response** — one co-firing episode, ≤ 5 frames in total;
* a **fragment of a long response** — a short first episode followed by a long one (`3|56`),
  produced by the structural bit dropping out and re-firing, with `struct_refires ≥ 1` and a state
  path that leaves and re-enters the composite state.

In §A4.3 these differ by two orders of magnitude in how wide an amplitude interval produces them
(maximum 0.269 against 17.43), so they are not a distinction of degree. **Any event or excursion
management built on these scorers must separate them**, and the separation is cheap: record, per
composite run, the number of co-firing episodes in the enclosing response, the total co-firing
frames, and each scorer's re-firing count — all of which `dt_rec_field.py` and `pulse_test.py`
already emit. Counting maximal intervals alone will merge a genuinely brief excursion with a
fragment of a long one and will report the second as a population of the first. This is a statement
about **how to count**, not about which of the two the field contains; §A3.2's re-firing counts
(42–292 reconstruction and 64–300 structural per condition) say only that the question is not
hypothetical.

## A5. Mechanical systems — recovery dynamics monitoring

A machine returning to its commanded position, speed or pressure is not the same event as its
internal dynamic response returning to normal. The quantities A1–A3 give that distinction a
measurable form, and these are the candidates to carry into hardware work:

- time to return to the normal subspace;
- time for the dynamic displacement to normalize;
- the difference between the two;
- the firing order along the recovery path, and whether the path is a cycle;
- how those change over the life of the machine under the *same* command and the *same*
  disturbance.

**Unresolved, and to be established only by instrumented hardware:** which physical mechanism —
stiffness, damping, friction, control response — each mathematical measurand tracks. Nothing in
Phase 1 or in this proposal establishes any such correspondence, and a scorer responding to a
synthetic deformation says nothing about the rate at which a real mechanism would move it.

### A5.1 A calibration and validation plan for instrumented hardware

**No claim about any real machine is made here, and none is added by this section.** No mechanical
data has been examined. What follows is a plan, written at the point where §A3.2 made clear what
such a plan has to supply, and it is to be read as a specification of work not yet done.

**What hardware adds that neither source so far can give.** The two measurements in hand are
complementary and both incomplete in the same place:

| | the release time \(T\) | an object behind the signal | an independent measurement of the physical recovery |
|---|---|---|---|
| M100 field (§13.7, §A3.2) | unknown | yes | no |
| bench (§A3.1, §A3.2) | known exactly | **no** | not applicable |
| instrumented hardware | known, commanded | yes | **yes, by design** |

Every ambiguity §A3.2 reports comes from that table. The field cannot say when the deformation
ended, so a return time cannot be separated from an onset time; the bench knows when it ended but
has no mechanism, so it can specify the instrument and nothing else. Hardware is the only
arrangement in which a **known input**, a **real mechanism** and an **independent measurement of
that mechanism's recovery** are present together, and it is therefore the only one in which the
fourth row of Q1 — the object's own history dependence — can be addressed at all.

**The ground truth must come from outside NSAD.** The recovery of the physical quantity is to be
measured by an instrument NSAD does not read: a displacement, vibration or pressure channel sampled
well above the monitoring rate, recorded in parallel and analysed separately. Without it, "the
scorer returned at \(t\)" is compared only against another output of the same pipeline, which is
what makes the M100 reading undecidable. This is a hardware and wiring requirement, not an analysis
choice, and it is the one item that cannot be added afterwards.

**Two series, and they must not be pooled.** "Change the sampling rate" is ambiguous and the two
readings answer different questions. From one high-rate recording, derive:

* **Series A — hold \(W\) fixed, change the sampling interval \(\Delta t\).** The physical window
  \(W\Delta t\) then moves with the rate, so this varies \(L/W\) *and* the physical memory length
  together: it is the experiment that **changes the time ratio of the phenomenon to the memory**. It
  is also the series that reproduces what M100 and the bench did, where \(W = 20\) was frozen and
  \(\Delta t\) was whatever the archive gave.
* **Series B — hold the physical window \(W\Delta t\) fixed, change \(W\) and \(\Delta t\)
  together.** The instrument then looks at the same stretch of physical time at different
  resolutions. **\(L/W\) is then fixed too**, not varied: with one physical event,
  \(L = L_{\mathrm{phys}}/\Delta t\) and \(W = W_{\mathrm{phys}}/\Delta t\), so
  \(L/W = L_{\mathrm{phys}}/W_{\mathrm{phys}}\) up to the rounding of \(L\) to an integer number
  of samples. B therefore varies **the discretization resolution alone**, at a fixed ratio of event
  duration to memory length. (An earlier draft of this bullet said \(L/W\) moves in B. It does
  not; that is what makes B the control for A.) This is the series that separates "the window is
  5 hours long" from "the window is 20 samples long", which no M100 measurement can separate
  because both were fixed at once.

A result that holds in A but not in B, or the reverse, is informative; a result pooled over both is
not. Three things have to be controlled across every derived series, and each can forge the effect
being looked for:

1. **Aliasing.** Downsampling without an anti-alias decision folds high-frequency content into the
   band the scorers see, and the structural measurand is a first difference, so it is the one most
   exposed. Decimation rule (plain subsampling, block mean, or filtered) is to be declared per
   series and **the same rule used in A and B**.
2. **Calibration.** \(m\), \(s\), the basis \(V\) and both thresholds are functions of the series
   they are fitted on, so **each derived series needs its own calibration** on its own normal
   period. Carrying one calibration across rates would make every difference a calibration
   artefact.
3. **The thresholds that follow.** Since the firing boundary is set by \(\mathrm{thr}_R\) and by
   \(U = m+s\,\mathrm{thr}_S\), and §A4.3 shows the lower branch opens or closes on whether
   \(m/s < \mathrm{thr}_S\), the per-series value of \(m/s\) is to be recorded and reported beside
   every comparison. A rate change that crosses that inequality changes which branches exist, which
   would look like a change in the mechanism and would not be one.

**The first experiment follows directly from \(L/W\), and it needs no new mechanism.** §A3.2's whole
result is that the response is governed by the ratio of the input duration to the window length. On
hardware the sampling interval is a *settable* quantity, so **the same physical event can be placed
at several values of \(L/W\) by changing the sampling rate alone** — one mechanical disturbance,
recorded at several rates, scored with the same frozen \(W = 20\). That isolates the instrument's
duration dependence from everything about the mechanism, because the mechanism is identical across
the conditions by construction. It is also the cheapest discriminating experiment available, and it
should be run before any attempt to interpret a scorer's response as a mechanical property. Note
that M100's 15-minute grid fixed \(L/W\) accidentally and unobservably; nothing in Phase 1 varied it.

**The design, in the order the questions have to be answered.**

1. *Instrument response, known input, no interpretation.* Commanded disturbances of known shape,
   amplitude, duration and release — including the staged release, repeated pulses and
   near-threshold cases of Q3 — against the independent channel. Record \(L/W\), the observed
   co-firing run duration, the signed structural z and the per-regime calibration constants
   (Q7). Apply the pre-registered A3 termination rule, and the legacy rule beside it, on both the
   scorer output and the independent channel.
2. *Statistical calibration.* Establish \(m\), \(s\) and the threshold on the machine's own normal
   operation, and measure how the whole response moves when the calibration window moves. Q2's
   threshold-switching case is to be exercised deliberately here, by changing regime mid-recovery.
3. *Decisional memory.* Measure \(\Delta t_{\mathrm{rec}}\) and the co-firing duration distribution
   on hardware and compare with both §A3.2 distributions — on the shared observable, under one rule,
   reporting the share of each distribution that lies inside the range the other reaches, per §A4.2.
4. *Only then, the object's history dependence.* Repeat the identical command and the identical
   disturbance at intervals over the machine's life and ask whether the response changes. This is
   the only step that is about the machine rather than the instrument, it is last for that reason,
   and it is not attempted until steps 1–3 have specified what the instrument does by itself.

**What would falsify the useful claim, written before the data exists.** The claim worth testing is
narrow: *that a scorer's recovery measurement carries information about the physical recovery beyond
what the instrument's own memory and calibration already determine.* It is falsified if, on
hardware, the scorer return times are predicted by \(L/W\), the thresholds and the termination rule
alone — that is, if the bench model of §A3.2 fits the hardware response as well as it fits the bench
— and if the independent channel's recovery time adds nothing to that prediction. That outcome is a
real result and would be reported as one: it would make these scorers a well-specified detector of
structural change with no recovery-dynamics content, which is a smaller claim than the one in the
title of §A5 and an honest one.

**What is explicitly out of scope, at this stage and in this plan.** No correspondence between any
measurand and a named physical mechanism — stiffness, damping, friction, control response — is
asserted or will be asserted from a synthetic deformation. No fault diagnosis, no prediction, no
causal claim, no comparison against any other method, and no statement of production readiness. The
purpose stays the one §A6 states: measure the structural change, describe the process it goes
through.

## A6. Order of work

Phase 1's completion report and the rack-30 preparation come first and are not displaced.

1. mathematical identities against the implementation — **done**, 6 tests pass
   (`tests/m100/phase1/test_scorer_identities.py`);
2. memory-length and invariance predictions fixed in writing — **done**, A2 above, with the
   numerical verification in the same file;
3. pulse response tests under known deformations — **done**, §A3.1 and §A3.2
   (`tests/m100/phase1/pulse_test.py`, 204 runs, the memory bound exact in all of them);
4. reproducibility of the recovery order and of the net flux — **partly done**: the recovery order
   is reproduced and shown threshold-robust in 20 of 21 production threshold sets (§A3.2), and the
   open part is now Q5 of §A4.1 — re-firing, cycles and net flux have **not** been set beside the
   field figures under one rule and one observable;
5. comparison against the §13.7 field observation — **done, and it reversed the first reading**:
   §A3.2 on the shared observable and one termination rule, with §A4.2 recording why that mattered;
6. connection to a mechanical validation plan — **drafted**, §A5.1. No mechanical data examined and
   no claim about any real machine made.

7. Q4-A and Q4-B of §A4.1 — **done analytically**, §A4.3
   (`tests/m100/phase1/firing_boundary.py`): the two measurands are exactly quadratic in the
   deformation amplitude, verified to \(6\times10^{-16}\); the amplitude axis is partitioned
   exactly rather than swept; short co-firing runs are constructible but only on a knife edge; and
   the structural lower branch is **empty at every amplitude** on this calibration, which turns a
   §A3.1 observation into a consequence of \(m/s < \mathrm{thr}_S\). Q4-C — near-threshold
   deformations, a threshold switch inside a run, a change of direction, then staged release and
   repeated pulses — is **not started**, and the fixed-threshold analysis is not to be mixed with
   a regime-switching one.

Items 3–5 also produced the list that governs the next experiment: **§A4.1, Q1–Q7**, fixed in
writing before any new deformation is chosen, so that the next run is designed against that list and
not fitted to the field distribution (Q6).

The purpose is unchanged from NSAD's original one — extracting structural-change events from a
noisy trajectory against a reference of normality — and is **not** fault prediction. Measure the
structural change; describe the process it goes through.
