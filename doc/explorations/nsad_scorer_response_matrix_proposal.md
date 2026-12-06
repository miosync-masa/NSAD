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
