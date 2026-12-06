# Reference Health — separating the diagnosed object from the diagnostic

**Status.** **Implemented** at `lambda3_detector/gate2/reference_health.py`, 23 permanent
tests at `tests/gate2/test_gate2b_reference_health.py`. Still **not wired into any detector**
and nothing here is measured on real data beyond the node 615 budget figures already published.
This document was written before the implementation and is not revised to match it: the
implementation is judged against it, and §4's acceptance condition is a test
(`test_node_615_is_reported_insufficient_without_any_equipment_claim`).

Each of §3's four "may not" clauses is also a test. The thresholds §5 leaves open are still
open: they are implemented as *declared conventions* on a `Thresholds` dataclass whose docstring
says they are not calibrated against any outcome, and a test asserts that wording stays there.
§5's other two open items -- which partition supplies the regimes, and how B is presented beside
a Gate 2 hold -- are unresolved; the second is partly addressed in that the two holds carry
different names in different modules (`ReferenceHealthReport.holds_channel_a` against
`direct_structural.HOLD`), which a test enforces, but how they are *presented together* is not
decided.

**Why it exists.** Rack 30 Phase 2 produced a case that the system as it stands cannot report
honestly. Node 615's co-firing rise accounted for 343 of 406 co-firing frames and 327 of 355
composite frames; on the other 17 nodes the count *fell*, 189 → 63. Node 615 also has the
smallest reference budget in the rack: **14,187 reference candidates** against 35,253–42,760 for
its peers, and **14,062 frames consumed by the fit** against 34,767–42,276. Two explanations fit
both frozen conditions equally well — the node deviates, or its reference is too thin to judge it
— and **they are not separable from P2-A and P2-I alone**. The system's single output channel
forced those two into one number. This specification exists so that it stops doing that.

---

## 1. Three channels, independent by construction

| channel | question it answers | may it be inferred from another? |
|---|---|---|
| **A — Equipment Health** | is the monitored equipment deviating from its normal structure? | no |
| **B — Reference Health** | is the normal reference sufficient to judge this equipment, now? | no |
| **C — Diagnostic Health** | did the diagnostic computation itself succeed and mean what it says? | no |

The channels are reported **side by side and never fused into a severity**. A system that emits
one number cannot express "I do not have the reference to answer that", which is the exact state
node 615 is in.

Channel C already has its first registered case and its first fix: the analysis cache keyed on
input shape alone, so a second segment of equal shape silently received the first segment's
result — well formed, wrong, and raising nothing (`gate2_stage1_audit.md` §9.7, §10.2).

## 2. What Reference Health must report

A bare count of reference frames is **not** a sufficiency test and must not be used as one. Node
615's 14,187 is a third of its peers', and that fact alone settles nothing: a third of a large
budget may be ample, and a large budget concentrated in one operating condition may be useless.
The channel reports the following, each separately:

1. **Effective reference frame count** — and separately the count the fit actually consumed.
   These differ and have been conflated before: 14,187 against 14,062 for node 615, 677,512
   against 669,102 pooled, because `blocks_per_node` drops remainders shorter than `MIN_BLOCK`.
   Reporting one as the other is the error D4 records.
2. **Temporal coverage and gap structure** — the span the reference covers and where it is
   missing, not just how much of it there is. Node 615 has 49,291 of 89,610 grid rows present
   (55.0 %); a reference that is half absent is a different object from one that is dense over
   half the span.
3. **Operating-condition coverage** — which regimes the reference contains, against which the
   equipment is now running. A reference with no example of the current condition cannot judge
   it, however many frames it holds.
4. **Reference age** — how far the reference sits from the frames being judged. Node 615's
   composite runs fall 2022-08-11 … 2022-09-20, three to four months past `B_EVAL`. Age is not
   itself a verdict, but a channel that omits it cannot distinguish a thin reference from a stale
   one.
5. **Reference distribution stability** — whether the reference is internally consistent over its
   own span, so that "normal" means one thing across it.
6. **Shared-versus-individual reference consistency** — whether a pooled reference and this
   node's own reference agree about this node. The P2-A/P2-I pair is exactly this comparison, and
   the fact that the two conditions disagree on node 615 and agree elsewhere is a Reference
   Health signal that was only visible post hoc.
7. **Sensitivity to reference volume and selection method** — how much the verdict moves when the
   reference is subsampled or selected differently. The subsample control named in
   `m100_phase2_results.md` §5.2 is this measurement. It was named, is not in the plan, and has
   not been run; and when it is run, **it can establish the influence of reference volume and
   cannot by itself establish the presence or absence of an equipment deviation.**

## 3. What the channel may and may not conclude

**May.** Report insufficient reference. Report a hold. Report which of the seven quantities is
responsible. Report that A cannot be evaluated for this equipment under this reference.

**May not.**

- **Conclude that the equipment is abnormal** because its reference is thin. Thin reference is a
  statement about B, and inferring A from it is the error this channel exists to prevent.
- **Conclude that the equipment is normal** because its reference is thin. The symmetric error.
- **Suppress a severe primary alarm because the reference is insufficient.** This is the one
  place where the channels are deliberately not symmetric: a hold on B must never gate a serious
  Channel-A alarm. The alarm goes out and carries the reference caveat with it.
- **Reduce to a single sufficiency score.** The seven quantities fail in different ways and a
  scalar cannot say which.

## 4. Node 615 as the registered case

Recorded so that any implementation is tested against it rather than against a synthetic
fixture:

| quantity | node 615 | rack peers |
|---|---|---|
| reference candidates | 14,187 | 35,253 – 42,760 |
| frames consumed by the fit | 14,062 | 34,767 – 42,276 |
| grid rows present | 49,291 / 89,610 (55.0 %) | — |
| unlabelled frames | 44,506 | — |
| calibration window | 11,403 | 11,188 – 11,519 |
| composite-run dates | 2022-08-11 … 2022-09-20 | — |

The calibration window is **ordinary**, which is itself informative: whatever is different about
node 615 is not visible in that one quantity, so a channel built on it alone would have reported
nothing. **No conclusion about node 615's equipment state is recorded here or anywhere else, and
this specification does not license one.** The acceptance test for an implementation is that it
reports node 615's reference as insufficient *without* asserting anything about its equipment.

## 5. Open, and deliberately not decided here

- Thresholds for each of the seven quantities. Setting them from the Rack 30 evaluation labels
  would be selection on the outcome, which the standing constraints forbid.
- Whether coverage is measured against regimes the frozen engine already assigns (`K = 'auto'`,
  `K_max = 5`) or against an independent partition. The first is cheaper and couples B to A's
  own model; the second is honest and costs a second clustering. Not resolved.
- How B is presented alongside a Gate 2 hold, given that Gate 2 already has a "判定保留" state
  for a different reason (`gate2_stage1_audit.md` §5 of the plan). Two kinds of hold that mean
  different things must not collapse into one label.
