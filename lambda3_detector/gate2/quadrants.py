"""The Gate 1 / Gate 2a agreement quadrants, kept as four states.

Two observers with different blind spots (see `direct_structural`'s note on
`CONSISTENT`: five of its seven axes cannot see frame order, while Gate 1's
scorers are dynamic) do not reduce to agreement and disagreement. Their four
combinations are four different situations and this module refuses to collapse
them:

| | Gate 2a no deviation | Gate 2a deviation |
|---|---|---|
| **Gate 1 silent** | `Q00` neither | `Q01` Gate 2a only |
| **Gate 1 fired**  | `Q10` Gate 1 only | `Q11` both |

What each is *for*, and the two that are easy to get wrong:

* **Q01** is only observable if the normal region is audited too. A pipeline
  that runs Gate 2a solely on Gate-1 alarms can never produce a Q01 and will
  report its count as zero, which is not the same as there being none. This
  module therefore refuses to build a tally unless the normal region was
  actually sampled, rather than silently reporting `Q01 = 0`.

* **Q10 is NOT a false positive**, and this module will not let it be read as
  one. Gate 1 fired on a dynamic axis; Gate 2a saw nothing on five axes that
  cannot see frame order. That is a disagreement between instruments with known,
  different blind spots, not evidence against Gate 1. Q10 is a *candidate
  trigger for a further observer* -- the condition under which a different
  mathematical instrument is worth starting -- and `QuadrantTally` exposes it
  under that name.

Nothing here suppresses an alarm, scores a detector, or compares to a label.
Counting is all it does.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

from .direct_structural import CONSISTENT, DEVIATION, HOLD, UNCOMPUTABLE

Q00 = "Q00"   # neither
Q01 = "Q01"   # Gate 2a only
Q10 = "Q10"   # Gate 1 only
Q11 = "Q11"   # both
UNDECIDED = "UNDECIDED"   # Gate 2a returned HOLD or UNCOMPUTABLE

QUADRANTS = (Q00, Q01, Q10, Q11)
#: Not a quadrant. HOLD and UNCOMPUTABLE are Reference Health and Diagnostic
#: Health respectively, and neither is a statement about agreement.
NON_QUADRANT = (UNDECIDED,)


def classify(gate1_fired: bool, gate2a_outcome: str) -> str:
    """One frame's quadrant, or UNDECIDED when Gate 2a did not decide.

    HOLD and UNCOMPUTABLE are never folded into `CONSISTENT`: "the reference
    could not decide" and "no deviation was found" are different claims.
    """
    if gate2a_outcome in (HOLD, UNCOMPUTABLE):
        return UNDECIDED
    if gate2a_outcome not in (CONSISTENT, DEVIATION):
        raise ValueError(f"unknown Gate 2a outcome {gate2a_outcome!r}")
    deviated = gate2a_outcome == DEVIATION
    if gate1_fired:
        return Q11 if deviated else Q10
    return Q01 if deviated else Q00


@dataclass(frozen=True)
class QuadrantTally:
    """Counts of the four quadrants, plus the undecided frames, side by side."""

    counts: Dict[str, int]
    normal_region_sampled: bool
    n_gate1_fired: int
    n_gate1_silent: int

    def __post_init__(self) -> None:
        missing = [q for q in QUADRANTS + NON_QUADRANT if q not in self.counts]
        if missing:
            raise ValueError(f"tally is missing states: {missing}")
        if not self.normal_region_sampled and (self.counts[Q00] or self.counts[Q01]):
            raise ValueError(
                "Q00/Q01 counts are non-zero but normal_region_sampled is False")

    # --- the two that must not be misread ---------------------------------

    @property
    def gate2a_only(self) -> Optional[int]:
        """Q01, or None when the normal region was never sampled.

        None, not 0: a pipeline that only ever ran Gate 2a on Gate-1 alarms has
        no information about Q01, and reporting zero would assert that there are
        none.
        """
        return self.counts[Q01] if self.normal_region_sampled else None

    @property
    def further_observer_candidates(self) -> int:
        """Q10, under the name that says what it is for.

        Gate 1 fired on a dynamic axis and Gate 2a's largely order-blind axes saw
        nothing. A disagreement between instruments with different blind spots is
        a reason to start a third instrument, not a verdict against the first.
        """
        return self.counts[Q10]

    @property
    def false_positives(self):
        raise TypeError(
            "Q10 is not a false-positive count. Gate 1 fired on a dynamic axis "
            "and five of Gate 2a's seven axes cannot see frame order, so a "
            "disagreement between them is not evidence against Gate 1. Read "
            "`further_observer_candidates`, and score against a label only in a "
            "pre-registered evaluation."
        )

    # --- plain reporting ---------------------------------------------------

    @property
    def n_undecided(self) -> int:
        return self.counts[UNDECIDED]

    @property
    def n_classified(self) -> int:
        return sum(self.counts[q] for q in QUADRANTS)

    def as_dict(self) -> Dict[str, object]:
        return {
            'counts': dict(self.counts),
            'normal_region_sampled': self.normal_region_sampled,
            'n_gate1_fired': self.n_gate1_fired,
            'n_gate1_silent': self.n_gate1_silent,
            'gate2a_only': self.gate2a_only,
            'further_observer_candidates': self.further_observer_candidates,
            'n_undecided': self.n_undecided,
        }


def tally(pairs: Sequence[Tuple[bool, str]], normal_region_sampled: bool) -> QuadrantTally:
    """Build a tally from (gate1_fired, gate2a_outcome) pairs.

    `normal_region_sampled` must be stated by the caller: it is a fact about how
    the frames were drawn, which the frames themselves cannot report. Passing
    False while supplying Gate-1-silent frames is refused, because then the
    sampling claim and the data disagree.
    """
    counts = {k: 0 for k in QUADRANTS + NON_QUADRANT}
    n_fired = n_silent = 0
    for fired, outcome in pairs:
        counts[classify(bool(fired), outcome)] += 1
        if fired:
            n_fired += 1
        else:
            n_silent += 1
    if n_silent and not normal_region_sampled:
        raise ValueError(
            f"{n_silent} Gate-1-silent frames were supplied but "
            "normal_region_sampled is False; the sampling claim contradicts the data")
    return QuadrantTally(counts=counts, normal_region_sampled=normal_region_sampled,
                         n_gate1_fired=n_fired, n_gate1_silent=n_silent)
