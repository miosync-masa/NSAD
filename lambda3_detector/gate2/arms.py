"""The M0-M4 comparison arms of the Stage 2 design, as policies over alarms.

Section 19.3 of the audit names five arms. This module is the only place they
are defined, so that every dataset runs the same five, and so that the three
budgets -- notifications, diagnostic invocations, compute -- are counted
separately rather than summed into one number.

What the arms are:

    M0  Gate 1 alone. No Gate 2a, no second observer.
    M1  Gate 1 + Gate 2a strict. The ONE arm that suppresses: a non-severe
        alarm whose Gate 2a outcome is CONSISTENT is not notified. Section 18
        measured this unfavourably (it lost four of five captured episodes on
        Rack 30) and the result is kept, not dropped from the comparison.
    M2  Gate 1 + Gate 2a as diagnostic grounds, NO suppression. Notification
        set is identical to M0 by construction; it buys an explanation, and it
        is paid for in diagnostic invocations.
    M3  M2 + a second observer invoked only where the two disagree (Q10 / Q01).
        Still no suppression.
    M4  M3 + a normal-region audit: Gate 2a is also run on frames Gate 1 did
        not fire on, so that Q01 can be observed at all. Still no suppression;
        a Q01 finding escalates to the second observer, it does not notify.

The invariant that makes M2-M4 safe to run next to M0: **they cannot reduce
capture**, because their notification set is exactly M0's. Only M1 can, and
only M1 does. This is a property of the code, fixed in a test, not a hope.

What this module does NOT do: choose an arm, read a label, or score anything.
Labels enter the experiment that calls this, after the arms have run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .direct_structural import CONSISTENT, DEVIATION, HOLD, UNCOMPUTABLE
from .quadrants import Q00, Q01, Q10, Q11, classify

__all__ = [
    'ARMS', 'M0', 'M1', 'M2', 'M3', 'M4',
    'AlarmRecord', 'ArmResult', 'run_arm', 'run_all_arms',
]

M0 = 'M0_gate1_alone'
M1 = 'M1_gate2a_strict'
M2 = 'M2_grounds_no_suppression'
M3 = 'M3_second_observer_on_disagreement'
M4 = 'M4_adaptive_with_normal_audit'
ARMS: Tuple[str, ...] = (M0, M1, M2, M3, M4)

#: Arms that may ever withhold a notification Gate 1 would have made.
SUPPRESSING_ARMS: Tuple[str, ...] = (M1,)

_OUTCOMES = (CONSISTENT, DEVIATION, HOLD, UNCOMPUTABLE)


@dataclass(frozen=True)
class AlarmRecord:
    """One frame offered to the arms, alarm or not.

    ``gate2a_outcome`` is what Gate 2a *would* say on this frame. Supplying it
    for every frame is what lets the arms be compared at equal information;
    which arms actually pay for it is counted in ``diagnostic_invocations``,
    not decided by what this record holds.
    """

    key: object                        # an opaque frame id (timestamp, index, ...)
    gate1_fired: bool
    gate2a_outcome: str
    gate1_severe: bool = False
    gate1_score: float = 0.0
    axes_evaluated: int = 0            # compute actually spent by Gate 2a here

    def __post_init__(self) -> None:
        if self.gate2a_outcome not in _OUTCOMES:
            raise ValueError(f'unknown Gate 2a outcome: {self.gate2a_outcome!r}')
        if self.gate1_severe and not self.gate1_fired:
            raise ValueError('an alarm cannot be severe without having fired')

    @property
    def quadrant(self) -> str:
        return classify(self.gate1_fired, self.gate2a_outcome)


@dataclass(frozen=True)
class ArmResult:
    """What one arm did. Three budgets, kept apart on purpose."""

    arm: str
    notified: List[object] = field(default_factory=list)
    #: Frames where Gate 2a was run and the arm paid for it.
    gate2a_invocations: List[object] = field(default_factory=list)
    #: Frames escalated to a second, more expensive observer.
    second_observer_invocations: List[object] = field(default_factory=list)
    #: Frames the arm suppressed that Gate 1 alone would have notified.
    suppressed: List[object] = field(default_factory=list)
    #: Axis evaluations spent, a deterministic compute proxy.
    axis_evaluations: int = 0
    quadrant_counts: Dict[str, int] = field(default_factory=dict)

    @property
    def n_notified(self) -> int:
        return len(self.notified)

    @property
    def budgets(self) -> Dict[str, int]:
        """The three budgets. Never added together -- they are not commensurable."""
        return {
            'notifications': len(self.notified),
            'diagnostic_invocations': (len(self.gate2a_invocations)
                                       + len(self.second_observer_invocations)),
            'axis_evaluations': self.axis_evaluations,
        }

    @property
    def cost(self):
        raise TypeError(
            'There is no single cost. Notifications are an operator budget, '
            'diagnostic invocations an engineering budget and axis evaluations '
            'a compute budget; section 19.3 keeps them separate. Read .budgets.')


def _audit_sampler(n: int, every: int) -> set:
    """Which non-alarm frame positions the normal-region audit visits.

    Deterministic and label-free: every ``every``-th frame. A random sample
    would make the arm's cost irreproducible and is not needed -- the audit's
    purpose is coverage of the normal region, not an unbiased estimate.
    """
    if every <= 0:
        raise ValueError('audit_every must be positive')
    return set(range(0, n, every))


def run_arm(arm: str, records: Sequence[AlarmRecord], *,
            audit_every: int = 32) -> ArmResult:
    """Run one arm over ``records`` in the order given.

    No labels, no scores beyond what Gate 1 already produced, no fitting.
    """
    if arm not in ARMS:
        raise ValueError(f'unknown arm: {arm!r}')

    notified: List[object] = []
    g2a: List[object] = []
    second: List[object] = []
    suppressed: List[object] = []
    axes = 0
    quad: Dict[str, int] = {}

    non_alarm_positions = [i for i, r in enumerate(records) if not r.gate1_fired]
    audited = set()
    if arm == M4 and non_alarm_positions:
        pick = _audit_sampler(len(non_alarm_positions), audit_every)
        audited = {non_alarm_positions[i] for i in pick}

    for i, r in enumerate(records):
        pays_for_gate2a = (
            arm in (M1, M2, M3, M4) and r.gate1_fired
        ) or (arm == M4 and i in audited)

        if pays_for_gate2a:
            g2a.append(r.key)
            axes += r.axes_evaluated
            quad[r.quadrant] = quad.get(r.quadrant, 0) + 1

        if r.gate1_fired:
            if arm == M1 and not r.gate1_severe and r.gate2a_outcome == CONSISTENT:
                suppressed.append(r.key)       # the only suppression in the design
            else:
                notified.append(r.key)
        # a non-alarm frame is never notified by any arm; M4 may escalate it

        if arm in (M3, M4) and pays_for_gate2a:
            if r.quadrant in (Q10, Q01):
                second.append(r.key)

    return ArmResult(arm=arm, notified=notified, gate2a_invocations=g2a,
                     second_observer_invocations=second, suppressed=suppressed,
                     axis_evaluations=axes, quadrant_counts=quad)


def run_all_arms(records: Sequence[AlarmRecord], *,
                 audit_every: int = 32) -> Dict[str, ArmResult]:
    """Run all five arms over the same records. M1's negative result is kept."""
    return {a: run_arm(a, records, audit_every=audit_every) for a in ARMS}
