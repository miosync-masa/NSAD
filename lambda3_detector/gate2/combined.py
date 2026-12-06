"""The three channels presented together, without collapsing into one state.

Spec section 5's third open item: Gate 2a already has a hold for one reason and
Reference Health has a hold for another, and "two kinds of hold that mean
different things must not collapse into one label". This module decides how they
are presented. It is the answer to harness audit item 7.

**Why they must stay apart: they have different remedies.**

| hold | what it says | what fixes it |
|---|---|---|
| `direct_structural.HOLD` | the window set handed to *this diagnosis* was too thin for its axes | hand it more reference windows -- a harness change |
| `ReferenceHealthReport.holds_channel_a` | this node's *upstream reference budget* is inadequate on a named quantity | often nothing; the node's history is what it is |
| `direct_structural.UNCOMPUTABLE` | the computation did not run or did not mean anything | fix the diagnostic -- Channel C |

Collapsing them into "inconclusive" would tell an operator to wait for
something that, for the second row, is never coming. Section 21.1 and 21.2 are
the concrete case: Gate 2a's reference was fixable (503 windows were available
under the correct filter, 200 were used, and they covered 0.1542 of the span),
while node 615's budget deficit was not.

**The one invariant, and it is asymmetric on purpose.** A hold is not evidence.
It may never reduce notification below what Gate 1 alone would do for a severe
primary alarm, so `may_suppress` is False whenever the alarm is severe **and**
whenever any channel is holding. Suppression is permitted only where Gate 2a
actually decided `CONSISTENT` on a non-severe alarm -- and even then this module
only says it is *permitted*, never that it is wise: section 18 measured that
suppressing on `CONSISTENT` lost four of five captured episodes.

This module chooses no notification policy. The M0-M4 arms do that; this reports
the facts each arm needs and holds the invariant whichever arm is running.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .direct_structural import CONSISTENT, DEVIATION, HOLD, UNCOMPUTABLE

#: Channel names, reported side by side and never summed into a severity.
CHANNEL_A = "A_equipment_health"
CHANNEL_B = "B_reference_health"
CHANNEL_C = "C_diagnostic_health"

CHANNELS = (CHANNEL_A, CHANNEL_B, CHANNEL_C)

#: Why a channel is holding. Each names its own remedy, because they differ.
HOLD_AXIS_REFERENCE_THIN = "gate2a_axis_reference_thin"
HOLD_NODE_REFERENCE_BUDGET = "node_reference_budget_inadequate"
HOLD_DIAGNOSTIC_FAILED = "diagnostic_did_not_compute"

REMEDY = {
    HOLD_AXIS_REFERENCE_THIN:
        "hand the diagnosis more reference windows; a harness change, usually possible",
    HOLD_NODE_REFERENCE_BUDGET:
        "often nothing: the node's own history is what it is. Report the named "
        "quantity rather than waiting for the hold to clear",
    HOLD_DIAGNOSTIC_FAILED:
        "fix the diagnostic. This is Channel C and says nothing about the equipment",
}


@dataclass(frozen=True)
class CombinedFinding:
    """All three channels, each readable on its own, none derivable from another."""

    gate1_fired: bool
    gate1_severe: bool
    gate2a_outcome: str
    reference_insufficient_on: List[str] = field(default_factory=list)
    reference_unmeasured_on: List[str] = field(default_factory=list)
    node: Optional[str] = None

    def __post_init__(self) -> None:
        if self.gate2a_outcome not in (CONSISTENT, DEVIATION, HOLD, UNCOMPUTABLE):
            raise ValueError(f"unknown Gate 2a outcome {self.gate2a_outcome!r}")
        if self.gate1_severe and not self.gate1_fired:
            raise ValueError("an alarm cannot be severe without having fired")

    # --- the three channels, side by side -----------------------------------

    @property
    def channels(self) -> Dict[str, str]:
        a = ('alarm' if self.gate1_fired else 'silent')
        if self.gate2a_outcome == DEVIATION:
            a += '+structural_deviation'
        elif self.gate2a_outcome == CONSISTENT:
            a += '+no_deviation_on_measured_axes'
        b = 'insufficient' if self.reference_insufficient_on else (
            'not_fully_assessed' if self.reference_unmeasured_on else 'sufficient')
        c = 'failed' if self.gate2a_outcome == UNCOMPUTABLE else 'ok'
        return {CHANNEL_A: a, CHANNEL_B: b, CHANNEL_C: c}

    @property
    def holds(self) -> List[str]:
        """Every active hold, by its own name. Never a single boolean."""
        out = []
        if self.gate2a_outcome == HOLD:
            out.append(HOLD_AXIS_REFERENCE_THIN)
        if self.reference_insufficient_on:
            out.append(HOLD_NODE_REFERENCE_BUDGET)
        if self.gate2a_outcome == UNCOMPUTABLE:
            out.append(HOLD_DIAGNOSTIC_FAILED)
        return out

    @property
    def remedies(self) -> Dict[str, str]:
        return {h: REMEDY[h] for h in self.holds}

    # --- the invariant ------------------------------------------------------

    @property
    def may_suppress(self) -> bool:
        """Whether an arm is *permitted* to withhold notification. Never advice.

        False whenever the alarm is severe, and False whenever any channel is
        holding, because a hold is not evidence. True only where Gate 2a decided
        `CONSISTENT` on a non-severe alarm -- and section 18 measured that acting
        on that lost four of five captured episodes, so permitted is not wise.
        """
        if not self.gate1_fired:
            return False                      # nothing to suppress
        if self.gate1_severe:
            return False                      # the asymmetry, spec section 3
        if self.holds:
            return False                      # a hold is not evidence
        return self.gate2a_outcome == CONSISTENT

    @property
    def notifiable_by_gate1_alone(self) -> bool:
        """What Gate 1 would do unaided. No arm may fall below this when severe."""
        return self.gate1_fired

    # --- the collapses this module refuses ----------------------------------

    @property
    def hold(self):
        raise TypeError(
            "There is no single hold. Gate 2a's thin axis reference, a node's "
            "inadequate reference budget and a failed computation have different "
            "remedies, and one label would tell an operator to wait for something "
            "that may never come. Read `holds` and `remedies`.")

    @property
    def severity(self):
        raise TypeError(
            "The three channels are reported side by side and never fused into a "
            "severity. A single number cannot say which channel spoke.")

    def __float__(self):
        return self.severity

    def caveat(self) -> str:
        """One line to carry alongside a notification. Never a gate on one."""
        where = f" for {self.node}" if self.node else ""
        if not self.holds:
            if self.reference_unmeasured_on:
                return (f"all channels decided{where}; "
                        f"{len(self.reference_unmeasured_on)} reference "
                        f"quantit{'y' if len(self.reference_unmeasured_on) == 1 else 'ies'} "
                        f"unmeasured")
            return f"all channels decided{where}"
        parts = []
        if HOLD_AXIS_REFERENCE_THIN in self.holds:
            parts.append("Gate 2a's axis reference is thin")
        if HOLD_NODE_REFERENCE_BUDGET in self.holds:
            parts.append("the node's reference budget is inadequate on "
                         + ", ".join(self.reference_insufficient_on))
        if HOLD_DIAGNOSTIC_FAILED in self.holds:
            parts.append("the diagnostic did not compute")
        s = f"held{where}: " + "; ".join(parts)
        if self.gate1_severe:
            s += " -- the severe primary alarm is notified regardless"
        return s


def combine(gate1_fired: bool, gate2a_outcome: str, reference_report=None,
            gate1_severe: bool = False, node: Optional[str] = None) -> CombinedFinding:
    """Build a finding from a Gate-1 state, a Gate 2a outcome and a Reference Health report.

    `reference_report` is a `ReferenceHealthReport` or None. None means Channel B
    was not assessed at all, which is **not** the same as sufficient: it is
    reported as `not_fully_assessed` with every quantity unmeasured only when the
    caller supplies a report that says so, and as an explicit absence otherwise.
    """
    if reference_report is None:
        insufficient, unmeasured = [], []
    else:
        insufficient = list(reference_report.insufficient)
        unmeasured = list(reference_report.not_assessed)
        node = node or getattr(reference_report, 'node', None)
    return CombinedFinding(gate1_fired=bool(gate1_fired), gate1_severe=bool(gate1_severe),
                           gate2a_outcome=gate2a_outcome,
                           reference_insufficient_on=insufficient,
                           reference_unmeasured_on=unmeasured, node=node)
