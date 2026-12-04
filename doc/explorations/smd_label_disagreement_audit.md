# SMD Phase 1 — Label Disagreement Audit (additional exploratory analysis)

**Status: independent exploratory analysis, added on request after the Phase 1
freeze.** It does not modify the frozen Phase 1 experiment, the official
labels, the official FP definition, or any Phase 1 metric. No alarm is
re-classified as a true positive anywhere in this document.

Research question:

> Are benchmark-defined false positives necessarily detection errors, or do
> some represent structural deviations outside incident-defined anomaly
> intervals?

Disclosure of what was seen before this protocol was written: interim
Phase 1 E1 numbers for 16 machines (per-machine FA rates, unknown rates on
normal frames — 9/16 machines unknown-flooded). The temporal structure of FP
frames/episodes relative to label events had **not** been examined. The
protocol (§1) and code (`tests/smd/label_disagreement.py`) were committed
before the audit was run.

SMD labels are expert annotations based on incident reports; there is no
guarantee that an annotated interval begins where departure from normal
structure begins. Equally, an alarm near an interval is not evidence of
early detection unless it exceeds what the machine's own alarm frequency and
alarm-run structure produce by chance — this is the central control,
especially for unknown-flooded machines.

## 1. Protocol (frozen before running)

Inputs: saved Phase 1 per-frame outputs (test half) and official labels /
interpretation labels. Channels: **C** State≠0 (primary), **A** native binary,
**B** State 2. FP frame = alarm on a label-0 frame (official definition).
Events = maximal label-1 runs (same as Phase 1).

1. **FP distances.** For every channel-C FP frame: frames since the previous
   event's last frame and frames until the next event's first frame
   (`fp_frames_channelC.csv.gz`).
2. **Pre-onset FP fractions.** W ∈ {5, 15, 30, 60, 120, 360}: label-0 frames
   1…W before an event start. Per channel: fraction of all FP frames in these
   windows, alarm rate inside the windows, and **enrichment** = window alarm
   rate ÷ the machine's FP rate on all label-0 frames (1.0 = what uniform
   alarm frequency predicts).
3. **Post-end FP fractions.** Same, 1…W after the event's last frame.
4. **Episodes.** Maximal alarm runs per channel classified as
   `pre_connected` (starts on label-0 frames and runs continuously into an
   event; lead = event start − episode start), `inside_or_trailing` (starts
   inside an event; trail = frames after event end), or `isolated` (no
   overlap; gaps to nearest events). Duration recorded for all.
5. **Pre-connected cases** extracted to `pre_connected_cases.csv`.
6. **Channel agreement (interpretation_label).** For each channel-C
   pre-connected episode: robust |z| per channel (train median / 1.4826·MAD,
   fallback σ; train-constant channels excluded as candidates); change score
   = mean |z| over the lead portion [episode start, event start) minus mean
   over the 120 frames before the episode. Top-k channels (k = number of
   official contributing dims for that event, interpretation entry matched by
   maximal overlap; dims are 1-based → ch = dim−1) vs official dims:
   overlap and Jaccard; chance expectation k²/n_candidates; reference = the
   same procedure on the first ≤60 frames inside the event.
7. **Far FP episodes.** Channel-C isolated episodes with > 360 frames to both
   neighbouring events: duration, State-1/2 fractions, margin (median/max),
   median ll, regimes visited, regime confidence, max robust |z| over
   non-constant channels, top-3 channels, max per-scorer ratio
   (raw / (thr_regime,scorer · τ_regime)) and the dominant scorer.
8. **Categories** (precedence order, fixed): `const_channel` (any frame where
   a train-constant channel departs from its train value) → `persistent_shift`
   (duration ≥ 120 frames) → `transient_marginal` (some non-constant channel
   robust |z| > 3) → `unexplained` (none of the above: joint-only deviation
   with no marginal exceedance).
9. **Chance controls.** (a) Enrichment against the machine's own FP rate
   (§2). (b) Time-structure-preserving null: the machine's whole alarm
   sequence is circularly shifted against the labels by a random offset in
   [1000, n−1000] (1000 draws, seed 20261205 + machine index). This keeps
   alarm occupancy, episode lengths and autocorrelation intact — exactly the
   explanation to be ruled out for unknown-flooded machines. Statistics:
   number of events with an alarm at both s−1 and s (pre-connected), and
   number of alarmed label-0 frames 1…30 before onsets. One-sided p =
   (1 + #null ≥ obs)/(1 + 1000), per machine and pooled (sum per draw),
   stratified by unknown-flooded vs not (Phase 1 §6.4 category).

Interpretation rule (fixed): "pre-onset alarm concentration beyond chance"
requires pooled p < 0.05 under the circular-shift null **within the stratum**;
enrichment alone is not sufficient. Even when met, these alarms remain
official FPs; the finding would be that some FPs are temporally coupled to
incident intervals, not that they are correct detections.

## 2. Results

Run: `python -m tests.smd.label_disagreement` (protocol/code commit `611a52c`).
Outputs: `results/smd_phase1/label_disagreement/` (`machine_summary.csv`,
`fp_frames_channelC.csv.gz`, `alarm_episodes.csv`, `pre_connected_cases.csv`,
`channel_agreement.csv`, `far_fp_episodes.csv`, `audit_summary.json`).
Stratum = Phase 1 E4 category *unknown-flooded* (19 machines) vs not (9).

### 2.1 Where the official FPs are (channel C, 264,118 FP frames)

| FP frames in … | flooded (19) | not flooded (9) |
|---|---|---|
| episodes running continuously **into** an event (pre-connected) | 86,970 | 676 |
| episodes that start inside an event and **trail** past its end | 95,742 | 2,867 |
| isolated episodes ≤ 360 frames from an event | 17,513 | 4,174 |
| isolated episodes > 360 frames from any event ("far") | 52,740 | 3,436 |
| **total** | **252,965 (95.8%)** | **11,153 (4.2%)** |

95.8% of all official FP frames come from the unknown-flooded machines.
Most of that mass sits in a handful of very long alarm runs that touch an
event somewhere along their length (e.g. machine-3-4: one run of 20,945
frames from the first label onset to the end of the test half; machine-3-7,
1-1, 3-9, 3-1: runs of 7k–23k frames). In those machines "FP near an
event" is mostly a consequence of almost everything being alarmed.

### 2.2 Pre-onset and post-end FP fractions (items 2, 3)

Channel C, pooled over 28 machines (enrichment = window alarm rate ÷ the
machine's FP rate on all label-0 frames; median over machines):

| W | pre: % of all FP | pre: alarm rate | pre: median enrichment | post: % of all FP | post: alarm rate | post: median enrichment |
|---|---|---|---|---|---|---|
| 5 | 0.26 | 0.42 | 1.45 | 0.46 | 0.75 | 2.44 |
| 15 | 0.75 | 0.40 | 1.39 | 1.36 | 0.73 | 2.40 |
| 30 | 1.44 | 0.39 | 1.22 | 2.37 | 0.64 | 2.33 |
| 60 | 2.81 | 0.38 | 1.18 | 4.35 | 0.59 | 2.10 |
| 120 | 5.55 | 0.38 | 1.18 | 7.71 | 0.53 | 1.96 |
| 360 | 14.87 | 0.36 | 1.20 | 18.88 | 0.46 | 1.68 |

Pre-onset enrichment is weak (≈1.2–1.45×). **Post-end enrichment is
clearly stronger (≈1.7–2.4× pooled; 3.6–14.9× on the non-flooded
machines 1-2, 1-7, 2-x, 3-2, 3-3 at W=30)**: alarms persist after the
annotated end far more than they precede the annotated start. The
post-end side was not given a circular-shift test in §1, so this is
descriptive only.

### 2.3 Chance control (item 9) — the decisive test

Circular-shift null (1000 draws per machine; preserves each machine's
alarm occupancy and run structure). Pooled within stratum:

| channel | stratum | events with alarm at s−1 and s: observed | null mean (95th pct) | p | alarmed label-0 frames 1–30 before onset: observed | null mean | p |
|---|---|---|---|---|---|---|---|
| C | flooded | 132 | 102.8 (113) | 0.001 | 3,447 | 3,224 | 0.097 |
| C | not flooded | 14 | 6.3 (11) | 0.016 | 350 | 249 | 0.073 |
| A | flooded | 80 | 60.9 (70) | 0.002 | 2,081 | 1,880 | 0.101 |
| A | not flooded | 8 | 5.1 (9) | 0.147 | 259 | 183 | 0.110 |
| B | flooded | 129 | 94.8 (105) | 0.001 | 3,254 | 3,000 | 0.063 |
| B | not flooded | 10 | 2.0 (4) | 0.004 | 173 | 101 | 0.032 |

Reading under the fixed rule (§1: pooled p < 0.05 within stratum):

- **Alarm volume in the 30 frames before onset is NOT concentrated beyond
  chance** for C or A in either stratum (p 0.07–0.11). Only B on the
  non-flooded machines passes (173 vs 101 frames, p=0.032). So, for the
  flooded machines in particular, **pre-onset FPs are explained by the
  machine's alarm frequency and alarm-run structure** — the possibility
  raised in the request is confirmed.
- **Continuity into the onset (alarm at s−1 and s) is beyond chance** for
  C and B in both strata and for A in the flooded stratum. This statistic
  is, however, confounded by construction: under the null the alarm at s
  is random, whereas in the data alarms are enriched *at* event onsets
  (that is true detection), and alarm runs are autocorrelated. An excess of
  "s−1 and s" pairs therefore follows from onset detection plus run
  persistence without requiring any pre-onset information. It is reported,
  but it does not by itself establish early detection.

### 2.4 Pre-connected episodes (items 4, 5)

Channel C: 73 pre-connected episodes (15,093 isolated, 811
inside/trailing). Lead (frames from episode start to label onset):

| stratum | n | median lead | IQR | max |
|---|---|---|---|---|
| not flooded | 9 | **2** | 1–2 | 37 |
| flooded | 64 | 15.5 | 3–174 | 7,841 |

On the non-flooded machines, 8 of 9 pre-connected episodes start **1–2
frames** before the annotated onset — this is onset-boundary jitter, not
a lead. The single exception is machine-2-7 (episode from 18,602, onset
18,639, lead 37 frames, 954 frames long). The long leads (hundreds to
thousands of frames) occur only on flooded machines, inside alarm floods,
where §2.3 shows the pre-onset volume is at chance level; they cannot be
read as anticipations. 44/73 cases have lead ≥ 5 frames; 43 of those are
on flooded machines.

### 2.5 Channel agreement with interpretation_label (item 6)

For the 73 channel-C pre-connected episodes (top-k changed channels in the
lead portion vs the official contributing dims, k = 628 summed):

| | overlap | per k |
|---|---|---|
| lead portion | 374 | 0.596 |
| first ≤60 frames inside the event (reference) | 453 | 0.721 |
| chance expectation k²/n | 305.1 | 0.486 |

Lead-portion overlap exceeds chance by **0.110 per k (machine-cluster
bootstrap 95% CI 0.054–0.158)**: the channels that move during
pre-connected lead portions are somewhat more often the officially blamed
channels than random channels would be, but less so than inside the event.
Non-flooded: 24/49 vs chance 18.3; flooded: 350/579 vs 286.9. Note that
many SMD interpretation sets are large (k up to ~30 of 38 channels), which
makes chance overlap high and the test weak.

### 2.6 Far FPs (items 7, 8)

Channel-C isolated episodes > 360 frames from any event: 10,603 episodes,
56,176 frames, category by the fixed precedence rule:

| category | episodes | frames | machines | median duration | mean State-2 fraction | where |
|---|---|---|---|---|---|---|
| const_channel | 6 | 5,813 | 3 | 810 | 0.41 | flooded only |
| persistent_shift (≥120 f) | 50 | 17,695 | 11 | 208 | 0.85 | flooded only |
| transient_marginal (some robust |z|>3) | 9,916 | 31,810 | 28 | 1 | 0.81 | 8,445 flooded / 1,471 not |
| unexplained (joint-only, no |z|>3) | 631 | 858 | 24 | 1 | 0.57 | 487 / 144 |

- Every **persistent** far FP (const_channel, persistent_shift) is on a
  flooded machine. They are long State-2 dwellings (margins up to ~110 IQR
  units, several regimes visited) whose deviation is carried mainly by the
  kernel scorer (27/50) and the jump scorer (12/50); top channels repeat
  within machine (e.g. machine-3-8: ch08 in 4 of its 4 longest episodes;
  machine-2-6: 4,144-frame episode, 100% State 2, ch05/ch29/ch06). These are
  sustained departures from the train-half normal structure with no
  incident annotation — consistent with operational distribution shift
  (the Phase 1 E4 finding), and not separable from it here.
- The bulk of far FPs are **single-frame transients** (median duration 1)
  with a marginal |z| > 3 on some channel, spread over all 28 machines and
  over all six scorers' dominance. On the non-flooded machines these are
  the residual false-alarm floor of the detector (3,436 far frames over 9
  machines).
- `unexplained` episodes (631, mostly 1 frame) are joint-structure
  departures with no single channel beyond |z| 3.

## 3. Answer to the research question (exploratory)

> Are benchmark-defined false positives necessarily detection errors, or do
> some represent structural deviations outside incident-defined anomaly
> intervals?

- **Not all are random errors — but the audit does not show that they
  anticipate incidents.** 95.8% of official FPs sit on the 19
  unknown-flooded machines, mostly in long State-2 dwellings that are
  genuine, sustained departures from the *train-half* normal structure
  without incident labels. They are structural deviations outside
  annotated intervals in the literal sense, but the most parsimonious
  reading is train→test operational shift, i.e. a mismatch between the
  normal reference and the test period, not unlabeled incidents.
- **Pre-onset concentration is explained by alarm frequency.** The volume
  of alarms in the 30 frames before onset is at chance level once
  occupancy and run structure are preserved (C, A in both strata), with the
  single exception of the State-2 channel on non-flooded machines
  (p = 0.032, 173 vs 101 frames).
- **Label-boundary disagreement is visible at the end, not the start.**
  Alarms persist after annotated ends (enrichment ≈2× pooled, up to ~15×
  on non-flooded machines) much more than they precede starts; at the
  start, non-flooded disagreement is 1–2 frames (boundary jitter). One case
  (machine-2-7, lead 37 frames) is a credible pre-onset deviation
  candidate and is listed in `pre_connected_cases.csv` for inspection.
- Channels moving during pre-connected leads overlap the officially
  contributing channels modestly above chance (+0.11 per k, CI 0.05–0.16).

All of the above leaves the official FP counts and Phase 1 metrics
unchanged; nothing is re-labeled as a true positive.

Next questions extracted (not done here): a circular-shift test for the
post-end side; whether an asset-specific rolling normal reference (the
repository's "personalize the baseline and the history" principle) removes
the flooded-machine FP mass while keeping the post-end persistence; manual
inspection of the machine-2-7 lead case and the machine-3-8 recurrent ch08
far episodes.
