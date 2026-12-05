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

What does not exist is the **calibration specification** of those instruments: sensitivity,
detection limit, selectivity, invariance, response and recovery time, blind spots, redundancy.
An accelerometer is specified by applying known accelerations and recording the output. The
analogue here is to apply known *mathematical* transformations and record the output. §13's weak
precedence result is what an uncalibrated instrument looks like, not what an instrument without a
measurand looks like.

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
| T4b | rotation of the input **and** of the reference together | everything, by construction | nothing | coordinate-invariance check: any response here is an implementation bug, not a measurement |
| T5 | local time warping (compress or dilate a window, resample) | the visited set of states | the rate along the trajectory | which scorers read speed rather than position? |
| T6 | local trajectory deformation (displace a short window along one principal direction, return to the original path) | the start and end state, the global distribution | the path between them | which scorers read the path rather than the endpoints? |
| T7 | monotone marginal transform (rank-preserving, e.g. per-feature quantile map to another shape) | the rank order of every feature in time | the marginal shape and so the likelihood | separates rank/order structure from distributional position |
| T8 | amplitude scaling of one subsystem only | everything about the other subsystems | that subsystem's scale | per-subsystem sensitivity, for comparison with §11 |

Each row is applied at several strengths, including strength zero as a negative control, and over
several window lengths so that the window parameters of the scorers (jump 5/20/50/200, gradual's
causal Gaussian window, drift 200, struct and recon 20) can be read off the response curves.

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
- **Blind-spot table**: for each scorer, the transformations it never responds to at any strength
  tried, which is the part that matters for a specification and the part a detection benchmark
  never reports.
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
| blind spots | the transformations with no response at any strength tried |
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
