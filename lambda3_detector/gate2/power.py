"""Can the comparison resolve anything? Answered before it is run, not after.

Section 18 compared two arms on **five** captured episodes and recorded the
difference, 5 against 1, as "close to anecdotal". That judgement was made after
the run. It should have been available before it, and it is derivable rather
than a matter of taste:

A paired comparison of two gates on the same episodes carries information only
in the **discordant** pairs -- the episodes one arm captured and the other did
not. Concordant pairs say the same thing about both arms. The exact test on
discordant pairs is the sign test, and at a two-sided alpha of 0.05 the most
extreme possible split reaches

    n = 1   p = 1.000      n = 4   p = 0.125
    n = 2   p = 0.500      n = 5   p = 0.0625   <- still cannot reach 0.05
    n = 3   p = 0.250      n = 6   p = 0.03125  <- the first n that can

So **with five or fewer discordant pairs no outcome whatsoever reaches
significance**, whichever direction it points. `MIN_DISCORDANT_FOR_ALPHA_05 = 6`
is that arithmetic, not a chosen threshold, and `minimum_discordant` recomputes
it for any alpha so the figure is never taken on trust.

Discordant pairs cannot exceed the episodes the primary gate captures, so the
primary gate's capture count is a hard ceiling on what the design can resolve.
Section 18's five episodes put it below the floor: **that comparison could not
have resolved the question in either direction**, and reporting it as a negative
result about Gate 2a would have been reading noise. Section 18 reported it as
the result it was and said the base was too small; this module makes the same
statement checkable in advance.

Nothing here reads a label, scores a detector or decides an outcome. It answers
one question -- is this design able to resolve the difference it is looking for
-- and the pre-registered answer to "no" is: **do not run the comparison, and
report that.**
"""

from __future__ import annotations

from dataclasses import dataclass
from math import comb
from typing import Dict, List, Optional, Sequence, Tuple

#: The arithmetic floor at a two-sided alpha of 0.05. Derived, not chosen.
MIN_DISCORDANT_FOR_ALPHA_05 = 6

GO = "GO"
STOP_UNDERPOWERED = "STOP_UNDERPOWERED"
STOP_NO_EPISODES = "STOP_NO_EPISODES"


def sign_test_two_sided(n_a: int, n_b: int) -> float:
    """Exact two-sided sign-test p-value on discordant pairs.

    `n_a` episodes only arm A captured, `n_b` only arm B. Concordant pairs carry
    no information and are not arguments here, so that they cannot be smuggled
    into the denominator.
    """
    if n_a < 0 or n_b < 0:
        raise ValueError("counts must not be negative")
    n = n_a + n_b
    if n == 0:
        return 1.0
    k = min(n_a, n_b)
    tail = sum(comb(n, i) for i in range(0, k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def minimum_discordant(alpha: float = 0.05, max_n: int = 200) -> Optional[int]:
    """The smallest number of discordant pairs at which *any* split can reach `alpha`.

    Recomputed from the sign test every call, so the constant above is never
    taken on trust. Returns None if `max_n` pairs still cannot reach `alpha`.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    for n in range(1, max_n + 1):
        if 2.0 * (0.5 ** n) < alpha:
            return n
    return None


@dataclass(frozen=True)
class ResolutionCheck:
    """Whether a design can resolve what it is looking for. Computed in advance."""

    decision: str
    n_episodes_captured: int
    max_possible_discordant: int
    minimum_discordant_required: int
    alpha: float
    reason: str
    per_source: Dict[str, int]

    @property
    def may_run(self) -> bool:
        return self.decision == GO

    @property
    def verdict(self):
        raise TypeError(
            "A resolution check reports whether the design can resolve a "
            "difference, never what the difference is. Run the pre-registered "
            "comparison for that, and only if may_run is True."
        )


def check_resolution(episodes_captured_per_source: Dict[str, int],
                     alpha: float = 0.05,
                     pool_sources: bool = False) -> ResolutionCheck:
    """The pre-registered gate on whether to run a comparison at all.

    `episodes_captured_per_source` is the count of independent episodes the
    **primary** gate captures, per dataset or verification purpose. Sources are
    **not pooled by default**: a comparison that pools datasets with different
    verification purposes answers none of them, so pooling has to be asked for
    explicitly and is recorded in the result.

    The ceiling is the capture count, because an episode neither arm captured is
    concordant and an episode both captured is concordant too -- only an episode
    exactly one arm captured carries information, and there can be no more of
    those than there are captured episodes.
    """
    counts = {str(k): int(v) for k, v in episodes_captured_per_source.items()}
    if any(v < 0 for v in counts.values()):
        raise ValueError("episode counts must not be negative")
    need = minimum_discordant(alpha)
    if need is None:
        raise ValueError(f"no finite number of pairs reaches alpha={alpha}")

    if pool_sources:
        ceiling = sum(counts.values())
        where = "pooled across sources, as explicitly requested"
    else:
        ceiling = max(counts.values()) if counts else 0
        where = "the largest single source; sources are not pooled"

    if ceiling == 0:
        decision, reason = STOP_NO_EPISODES, (
            "the primary gate captures no episodes, so there is nothing to compare")
    elif ceiling < need:
        decision, reason = STOP_UNDERPOWERED, (
            f"{ceiling} captured episode(s) in {where}; at alpha={alpha} no split of "
            f"fewer than {need} discordant pairs can reach significance, so no "
            f"outcome of this comparison would be interpretable in either "
            f"direction. Pre-registered action: do not run it, and report this.")
    else:
        decision, reason = GO, (
            f"{ceiling} captured episode(s) in {where} meets the floor of {need} "
            f"discordant pairs at alpha={alpha}. Necessary, not sufficient: the "
            f"discordant count is only known after the run and may fall below it.")
    return ResolutionCheck(decision=decision, n_episodes_captured=ceiling,
                           max_possible_discordant=ceiling,
                           minimum_discordant_required=need, alpha=alpha,
                           reason=reason, per_source=counts)


# ---------------------------------------------------------------------------
# independent episodes
# ---------------------------------------------------------------------------

#: How a frame with no label is treated. Stated, because section 17.4 used
#: `fillna(0)` -- i.e. `MISSING_IS_NOT_EVENT` -- without saying so, and harness
#: audit item 4 asks what a missing label means.
MISSING_IS_NOT_EVENT = "missing_is_not_event"
MISSING_IS_UNKNOWN = "missing_is_unknown"
MISSING_IS_EVENT = "missing_is_event"

_MISSING_POLICIES = (MISSING_IS_NOT_EVENT, MISSING_IS_UNKNOWN, MISSING_IS_EVENT)


def independent_episodes(labels: Sequence[Optional[float]],
                         gap_tolerance: int = 0,
                         missing_policy: str = MISSING_IS_UNKNOWN,
                         ) -> Tuple[List[Tuple[int, int]], Dict[str, int]]:
    """Maximal runs of labelled event, and what the missing labels did to them.

    Returns `(episodes, stats)`. `gap_tolerance` merges runs separated by at most
    that many non-event frames; **0 merges nothing**, which is the default
    because merging is a modelling choice and section 17.4's choice of 4 was not
    derived from anything.

    `missing_policy` must be stated:

    * `MISSING_IS_UNKNOWN` (default) -- a missing label neither starts nor ends
      an episode and **blocks a merge across it**, because "no label here" is not
      "no event here". The count of episodes adjacent to missing labels is
      returned, so the ambiguity is visible rather than resolved silently.
    * `MISSING_IS_NOT_EVENT` -- what `fillna(0)` does. Kept so section 17.4's
      choice is reproducible, not because it is right.
    * `MISSING_IS_EVENT` -- the opposite extreme, for a sensitivity bound.

    Reporting the episode count under more than one policy is the honest form:
    if the count moves, the comparison's resolution depends on a convention.
    """
    if missing_policy not in _MISSING_POLICIES:
        raise ValueError(f"unknown missing_policy {missing_policy!r}; "
                         f"expected one of {list(_MISSING_POLICIES)}")
    if gap_tolerance < 0:
        raise ValueError("gap_tolerance must not be negative")

    n = len(labels)
    n_missing = 0
    state: List[str] = []
    for v in labels:
        if v is None or v != v:          # None or NaN
            n_missing += 1
            state.append({MISSING_IS_NOT_EVENT: 'off',
                          MISSING_IS_EVENT: 'on',
                          MISSING_IS_UNKNOWN: 'unknown'}[missing_policy])
        else:
            state.append('on' if v != 0 else 'off')

    runs: List[List[int]] = []
    i = 0
    while i < n:
        if state[i] != 'on':
            i += 1
            continue
        j = i
        while j + 1 < n and state[j + 1] == 'on':
            j += 1
        runs.append([i, j])
        i = j + 1

    merged: List[List[int]] = []
    n_blocked = 0
    for r in runs:
        if merged:
            gap = range(merged[-1][1] + 1, r[0])
            if len(gap) <= gap_tolerance:
                if any(state[k] == 'unknown' for k in gap):
                    n_blocked += 1           # a merge the missing labels forbade
                else:
                    merged[-1][1] = r[1]
                    continue
        merged.append(r)

    adjacent = sum(1 for a, b in merged
                   if (a > 0 and state[a - 1] == 'unknown')
                   or (b + 1 < n and state[b + 1] == 'unknown'))
    stats = {'n_frames': n, 'n_missing_labels': n_missing, 'n_runs_before_merge': len(runs),
             'n_episodes': len(merged), 'n_merges_blocked_by_missing': n_blocked,
             'n_episodes_adjacent_to_missing': adjacent}
    return [(a, b) for a, b in merged], stats
