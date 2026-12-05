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

What is missing is not a better detection metric. It is a **specification**: for each scorer, which
mathematical property of the input it responds to, and which it is blind to. Until that exists,
"the scorers measure a different object" is an assertion, not a measurement; §13's weak precedence
result is exactly what an unspecified instrument looks like.

## What to do

Take the fitted model of one condition, frozen. Feed it reference-normal data that has been
transformed in a controlled way, one mathematical property at a time, and record the full response:
per scorer, the ratio to that scorer's own per-regime threshold; the combined score; the regime
assignment; the GMM log-likelihood; and the unknown mask. No refit, no threshold change.

The transformations each hold something fixed and break something else, so a response localises
which property the scorer reads:

| # | transformation | holds fixed | breaks | question |
|---|---|---|---|---|
| T1 | random permutation of the time order of frames | the marginal distribution of every feature, exactly | all temporal structure | which scorers read time order at all? |
| T2 | per-feature independent circular shift | every marginal, every autocorrelation | the cross-feature correlation structure | which scorers read between-feature relations? |
| T3 | phase randomisation per feature (surrogate with the same power spectrum) | marginals approximately, the autocovariance exactly | higher-order / non-linear temporal structure | which scorers read more than second-order time structure? |
| T4 | rotation of the feature vector by a random orthogonal matrix | the covariance spectrum, the joint Gaussian likelihood up to rotation | the alignment with the fitted basis | which scorers are basis-dependent? |
| T5 | local time warping (compress or dilate a window, resample) | the visited set of states | the rate along the trajectory | which scorers read speed rather than position? |
| T6 | local trajectory deformation (displace a short window along one principal direction, return to the original path) | the start and end state, the global distribution | the path between them | which scorers read the path rather than the endpoints? |
| T7 | monotone marginal transform (rank-preserving, e.g. per-feature quantile map to another shape) | the rank order of every feature in time | the marginal shape and so the likelihood | separates rank/order structure from distributional position |
| T8 | amplitude scaling of one subsystem only | everything about the other subsystems | that subsystem's scale | per-subsystem sensitivity, for comparison with §11 |

Each row is applied at several strengths, including strength zero as a negative control, and over
several window lengths so that the window parameters of the scorers (jump 5/20/50/200, gradual's
causal Gaussian window, drift 200, struct and recon 20) can be read off the response curves.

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
  stated in the same units as the scorers.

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
