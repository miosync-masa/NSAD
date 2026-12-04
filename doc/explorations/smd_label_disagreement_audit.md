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

(filled after the run)
