"""Channel B — Reference Health: is the normal reference sufficient to judge this equipment?

Implements `doc/explorations/reference_health_spec.md`, which was written first so
this could be judged against it.

The one thing this module exists to prevent is the inference the system as it
stands cannot avoid: node 615's co-firing rise accounted for 343 of 406
co-firing frames while the count *fell* on the other 17 nodes, and node 615 also
has the rack's smallest reference budget (14,187 candidates against
35,253-42,760). Two explanations fit both frozen conditions equally well -- the
node deviates, or its reference is too thin to judge it -- and a single output
channel forced them into one number.

So this module reports, and refuses to conclude:

* It never says the equipment is abnormal because the reference is thin.
* It never says the equipment is normal because the reference is thin.
* It never suppresses a Channel-A alarm. `may_suppress_alarm` is a constant
  False and a test holds it there.
* It never reduces to a single sufficiency score. The seven quantities fail in
  different ways and a scalar cannot say which, so `ReferenceHealthReport`
  raises on `float()` and on any attempt to read a scalar from it.

Three statuses per quantity, kept apart:

* ``SUFFICIENT``    -- measured, and adequate under the stated threshold.
* ``INSUFFICIENT``  -- measured, and inadequate. A statement about the
  reference, never about the equipment.
* ``NOT_ASSESSED``  -- the input this quantity needs was not supplied. Not a
  pass. Four of the seven read this way for node 615 from the published
  table, and that is the honest answer, not a gap to paper over.

The hold this channel issues is NOT the same object as Gate 2a's ``HOLD``.
Gate 2a holds when its own reference set is thin for its own axes; this channel
holds on the upstream reference budget of a node. Spec section 5 requires the
two not collapse, so they carry different names and live in different modules,
and a test asserts the label strings differ.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

SUFFICIENT = "SUFFICIENT"
INSUFFICIENT = "INSUFFICIENT"
NOT_ASSESSED = "NOT_ASSESSED"

_STATUSES = frozenset({SUFFICIENT, INSUFFICIENT, NOT_ASSESSED})

# The seven quantities of spec section 2, in its order. Named here so a quantity
# cannot be silently dropped: the report asserts it carries all seven.
QUANTITIES = (
    "effective_frame_count",
    "temporal_coverage",
    "operating_condition_coverage",
    "reference_age",
    "distribution_stability",
    "shared_versus_individual",
    "volume_and_selection_sensitivity",
)


@dataclass(frozen=True)
class Assessment:
    """One of the seven quantities. `status` is never inferred from another."""

    name: str
    status: str
    value: Optional[float] = None
    basis: str = ""
    detail: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.status not in _STATUSES:
            raise ValueError(f"unknown status {self.status!r}; expected one of {sorted(_STATUSES)}")
        if self.name not in QUANTITIES:
            raise ValueError(f"{self.name!r} is not one of the seven specified quantities")

    @property
    def measured(self) -> bool:
        return self.status != NOT_ASSESSED


@dataclass(frozen=True)
class ReferenceBudget:
    """What is known about one node's normal reference.

    Only `candidates` is required. Everything else is optional, and a quantity
    whose input is missing reports NOT_ASSESSED rather than being skipped or
    assumed adequate. `frames_consumed` is kept separate from `candidates`
    deliberately: conflating them is the error D4 records (14,187 against
    14,062 for node 615; 677,512 against 669,102 pooled, because
    `blocks_per_node` drops remainders shorter than MIN_BLOCK).
    """

    node: str
    candidates: int
    frames_consumed: Optional[int] = None
    grid_rows_present: Optional[int] = None
    grid_rows_total: Optional[int] = None
    calibration_window: Optional[int] = None
    # reference age: days between the end of the reference and the frames judged
    reference_end_day: Optional[float] = None
    judged_start_day: Optional[float] = None
    # operating-condition coverage: regimes present in the reference, and the
    # regime(s) the equipment is now running in. Both must be supplied.
    reference_regimes: Optional[Sequence[Any]] = None
    current_regimes: Optional[Sequence[Any]] = None
    # distribution stability: a per-sub-span summary of the reference itself.
    # 1-D (sub-spans,) for a single summary per sub-span, or 2-D
    # (sub-spans, features) to keep which feature drifted. The 2-D form is
    # preferred: a scalar per sub-span cannot say which feature moved, and spec
    # section 3 requires the channel report what is responsible.
    reference_subspan_means: Optional[Sequence[Any]] = None
    reference_subspan_feature_names: Optional[Sequence[str]] = None
    # shared vs individual: did a pooled reference and this node's own agree?
    shared_verdict: Optional[str] = None
    individual_verdict: Optional[str] = None
    # sensitivity: verdicts under reference subsampling, if that control was run
    subsample_verdicts: Optional[Sequence[str]] = None


@dataclass(frozen=True)
class Thresholds:
    """Stated, not calibrated.

    Spec section 5 leaves every threshold open, and forbids setting them from the
    Rack 30 evaluation labels because that would be selection on the outcome.
    These defaults are therefore **comparability conventions**, declared here so
    a reader can see and change them, and they are NOT claimed to be calibrated
    against any outcome:

    * `min_peer_fraction` 0.5 -- a reference under half the smallest peer's is
      not comparable with its peers. Node 615 is 14,187 / 35,253 = 0.402.
    * `min_coverage` 0.8 -- a reference missing a fifth of its span is a
      different object from a dense one. Node 615 is 49,291 / 89,610 = 0.550.
    * `max_age_days` 30.0 -- declared so that age is reported rather than
      omitted; the spec says age is not itself a verdict.
    * `max_subspan_cv` 0.25 -- internal consistency of the reference over its
      own span.

    `consumed_mismatch_tol` 0.05 flags a candidates/consumed gap worth naming;
    node 615's is 0.0088, which is below it and reported anyway.
    """

    min_peer_fraction: float = 0.5
    min_coverage: float = 0.8
    max_age_days: float = 30.0
    max_subspan_cv: float = 0.25
    consumed_mismatch_tol: float = 0.05


class ReferenceHealthReport:
    """The seven quantities side by side. Deliberately not reducible to a number."""

    __slots__ = ("node", "assessments", "peer_n")

    def __init__(self, node: str, assessments: Sequence[Assessment], peer_n: int) -> None:
        names = [a.name for a in assessments]
        missing = [q for q in QUANTITIES if q not in names]
        if missing:
            raise ValueError(f"report is missing specified quantities: {missing}")
        if len(names) != len(set(names)):
            raise ValueError("a quantity appears twice")
        self.node = node
        self.assessments = {a.name: a for a in assessments}
        self.peer_n = int(peer_n)

    # --- what it reports -----------------------------------------------------

    @property
    def insufficient(self) -> List[str]:
        return [n for n in QUANTITIES if self.assessments[n].status == INSUFFICIENT]

    @property
    def not_assessed(self) -> List[str]:
        return [n for n in QUANTITIES if self.assessments[n].status == NOT_ASSESSED]

    @property
    def sufficient(self) -> List[str]:
        return [n for n in QUANTITIES if self.assessments[n].status == SUFFICIENT]

    @property
    def reference_is_insufficient(self) -> bool:
        """True when at least one measured quantity is inadequate.

        A statement about the reference only. It licenses no claim about the
        equipment in either direction, and `equipment_verdict` below refuses to
        supply one.
        """
        return bool(self.insufficient)

    @property
    def holds_channel_a(self) -> bool:
        """Whether Channel A should be reported as unevaluable under this reference.

        Named `holds_channel_a`, not `hold`, so it cannot be confused with Gate
        2a's HOLD, which is a different object for a different reason.
        """
        return self.reference_is_insufficient

    # --- what it refuses -----------------------------------------------------

    #: Spec section 3: the one deliberate asymmetry. A hold on B must never gate a
    #: serious Channel-A alarm; the alarm goes out carrying the reference caveat.
    may_suppress_alarm = False

    @property
    def equipment_verdict(self):
        raise TypeError(
            "Reference Health reports no equipment verdict. Inferring Channel A "
            "from Channel B -- in either direction -- is the error this channel "
            "exists to prevent."
        )

    def __float__(self):
        raise TypeError(
            "Reference Health does not reduce to a sufficiency score: the seven "
            "quantities fail in different ways and a scalar cannot say which."
        )

    def __int__(self):
        return self.__float__()

    def caveat(self) -> str:
        """One line to carry alongside a Channel-A alarm. Never a suppression."""
        if not self.reference_is_insufficient:
            if self.not_assessed:
                return (f"reference not fully assessed for {self.node}: "
                        f"{len(self.not_assessed)} of 7 quantities unmeasured "
                        f"({', '.join(self.not_assessed)})")
            return f"reference assessed sufficient for {self.node} on all 7 quantities"
        parts = [f"{n}={self.assessments[n].value:.4g}" if self.assessments[n].value is not None
                 else n for n in self.insufficient]
        s = (f"reference insufficient for {self.node} on {len(self.insufficient)} of 7: "
             f"{'; '.join(parts)} -- this is a statement about the reference, "
             f"not about the equipment")
        if self.not_assessed:
            s += f"; {len(self.not_assessed)} unmeasured ({', '.join(self.not_assessed)})"
        return s

    def __repr__(self) -> str:
        return (f"ReferenceHealthReport(node={self.node!r}, "
                f"insufficient={self.insufficient}, "
                f"not_assessed={self.not_assessed}, peer_n={self.peer_n})")


# ---------------------------------------------------------------------------
# the seven assessments
# ---------------------------------------------------------------------------


def _q1_frame_count(t: ReferenceBudget, peers: Sequence[ReferenceBudget],
                    th: Thresholds) -> Assessment:
    detail: Dict[str, Any] = {"candidates": t.candidates,
                              "frames_consumed": t.frames_consumed}
    if t.frames_consumed is not None and t.candidates > 0:
        gap = abs(t.candidates - t.frames_consumed) / t.candidates
        detail["consumed_gap"] = gap
        detail["consumed_gap_exceeds_tol"] = bool(gap > th.consumed_mismatch_tol)
    if not peers:
        return Assessment("effective_frame_count", NOT_ASSESSED, float(t.candidates),
                          "a bare count is not a sufficiency test (spec section 2); "
                          "no peer cohort was supplied to compare against", detail)
    peer_min = min(p.candidates for p in peers)
    frac = t.candidates / peer_min if peer_min > 0 else float("inf")
    detail.update({"peer_min": peer_min, "peer_max": max(p.candidates for p in peers),
                   "fraction_of_smallest_peer": frac})
    status = INSUFFICIENT if frac < th.min_peer_fraction else SUFFICIENT
    return Assessment("effective_frame_count", status, frac,
                      f"{t.candidates} against a smallest peer of {peer_min} "
                      f"(fraction {frac:.3f}, convention {th.min_peer_fraction})", detail)


def _q2_temporal_coverage(t: ReferenceBudget, th: Thresholds) -> Assessment:
    if t.grid_rows_present is None or t.grid_rows_total is None or t.grid_rows_total <= 0:
        return Assessment("temporal_coverage", NOT_ASSESSED, None,
                          "grid_rows_present/total not supplied")
    cov = t.grid_rows_present / t.grid_rows_total
    status = INSUFFICIENT if cov < th.min_coverage else SUFFICIENT
    return Assessment("temporal_coverage", status, cov,
                      f"{t.grid_rows_present} of {t.grid_rows_total} grid rows present "
                      f"({cov:.3f}); gap structure, not only amount",
                      {"present": t.grid_rows_present, "total": t.grid_rows_total,
                       "absent": t.grid_rows_total - t.grid_rows_present})


def _q3_condition_coverage(t: ReferenceBudget) -> Assessment:
    if t.reference_regimes is None or t.current_regimes is None:
        return Assessment("operating_condition_coverage", NOT_ASSESSED, None,
                          "reference_regimes and current_regimes not supplied; spec "
                          "section 5 also leaves undecided whether regimes come from the "
                          "frozen engine's own partition or an independent one")
    ref = set(t.reference_regimes)
    cur = set(t.current_regimes)
    uncovered = sorted(cur - ref, key=repr)
    frac = (len(cur & ref) / len(cur)) if cur else 1.0
    status = INSUFFICIENT if uncovered else SUFFICIENT
    return Assessment("operating_condition_coverage", status, frac,
                      f"{len(cur & ref)} of {len(cur)} current regimes present in the "
                      f"reference; uncovered {uncovered}",
                      {"uncovered": uncovered, "n_reference_regimes": len(ref)})


def _q4_age(t: ReferenceBudget, th: Thresholds) -> Assessment:
    if t.reference_end_day is None or t.judged_start_day is None:
        return Assessment("reference_age", NOT_ASSESSED, None,
                          "reference_end_day and judged_start_day not supplied")
    age = float(t.judged_start_day - t.reference_end_day)
    status = INSUFFICIENT if age > th.max_age_days else SUFFICIENT
    return Assessment("reference_age", status, age,
                      f"{age:.1f} days between the reference and the frames judged; "
                      f"age is reported, and is not itself a verdict (spec section 2.4)",
                      {"age_days": age, "convention_days": th.max_age_days})


def _q5_distribution_stability(t: ReferenceBudget, th: Thresholds) -> Assessment:
    """Internal consistency of the reference over its own span.

    Accepts a 1-D sequence (one summary per sub-span) or a 2-D array
    (sub-spans x features). In the 2-D case a coefficient of variation is
    computed **per feature** and the worst one is reported with its name, so the
    channel can say which feature is responsible rather than only that something
    is. A feature whose sub-span means average to zero has an undefined CV and
    is excluded and named, not silently treated as stable; if that leaves no
    feature, the quantity is NOT_ASSESSED rather than a pass.
    """
    m = t.reference_subspan_means
    if m is None or len(m) < 2:
        return Assessment("distribution_stability", NOT_ASSESSED, None,
                          "reference_subspan_means not supplied (needs at least 2 sub-spans)")
    a = np.asarray(m, dtype=float)
    if a.ndim > 2:
        return Assessment("distribution_stability", NOT_ASSESSED, None,
                          f"reference_subspan_means has {a.ndim} dimensions; expected 1 or 2")
    if not np.all(np.isfinite(a)):
        return Assessment("distribution_stability", NOT_ASSESSED, None,
                          "reference_subspan_means contains a non-finite value")
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    n_spans, n_feat = a.shape
    names = list(t.reference_subspan_feature_names or [])
    if len(names) != n_feat:
        names = [f"f{i}" for i in range(n_feat)]

    means = a.mean(axis=0)
    usable = np.abs(means) > 1e-12
    excluded = [names[i] for i in range(n_feat) if not usable[i]]
    if not usable.any():
        return Assessment("distribution_stability", NOT_ASSESSED, None,
                          "every feature's sub-span means average to zero, so no "
                          "coefficient of variation is defined; not a pass",
                          {"excluded_zero_mean": excluded, "n_subspans": n_spans})

    cvs = np.full(n_feat, np.nan)
    cvs[usable] = a[:, usable].std(axis=0) / np.abs(means[usable])
    worst = int(np.nanargmax(cvs))
    cv = float(cvs[worst])
    status = INSUFFICIENT if cv > th.max_subspan_cv else SUFFICIENT
    per_feature = {names[i]: float(cvs[i]) for i in range(n_feat) if usable[i]}
    return Assessment("distribution_stability", status, cv,
                      f"worst coefficient of variation {cv:.4f} on {names[worst]!r} over "
                      f"{n_spans} sub-spans of {n_feat} feature(s): whether 'normal' means "
                      f"one thing across the reference's own span"
                      + (f"; excluded for a zero mean: {excluded}" if excluded else ""),
                      {"n_subspans": n_spans, "n_features": n_feat, "cv": cv,
                       "worst_feature": names[worst], "cv_per_feature": per_feature,
                       "excluded_zero_mean": excluded})


def _q6_shared_vs_individual(t: ReferenceBudget) -> Assessment:
    if t.shared_verdict is None or t.individual_verdict is None:
        return Assessment("shared_versus_individual", NOT_ASSESSED, None,
                          "shared_verdict and individual_verdict not supplied")
    agree = t.shared_verdict == t.individual_verdict
    return Assessment("shared_versus_individual",
                      SUFFICIENT if agree else INSUFFICIENT,
                      1.0 if agree else 0.0,
                      f"pooled reference says {t.shared_verdict!r}, this node's own says "
                      f"{t.individual_verdict!r}: {'agree' if agree else 'disagree'}. A "
                      f"disagreement is a Reference Health signal, not an equipment verdict",
                      {"shared": t.shared_verdict, "individual": t.individual_verdict})


def _q7_sensitivity(t: ReferenceBudget) -> Assessment:
    v = t.subsample_verdicts
    if v is None or len(v) < 2:
        return Assessment("volume_and_selection_sensitivity", NOT_ASSESSED, None,
                          "the subsample control named in m100_phase2_results.md section 5.2 "
                          "has not been run; it is not in the plan. When it is run it can "
                          "establish the influence of reference volume and cannot by itself "
                          "establish the presence or absence of an equipment deviation")
    uniq = set(v)
    stable = len(uniq) == 1
    return Assessment("volume_and_selection_sensitivity",
                      SUFFICIENT if stable else INSUFFICIENT,
                      1.0 if stable else 0.0,
                      f"{len(v)} subsample verdicts, {len(uniq)} distinct "
                      f"({sorted(uniq)}): the verdict "
                      f"{'did not move' if stable else 'moved'} under resampling",
                      {"n_subsamples": len(v), "distinct": sorted(uniq)})


def assess_reference_health(target: ReferenceBudget,
                            peers: Sequence[ReferenceBudget] = (),
                            thresholds: Optional[Thresholds] = None) -> ReferenceHealthReport:
    """Report Channel B for one node. Concludes nothing about Channel A.

    `peers` is the cohort the target is compared against for quantity 1 only; a
    bare count is not a sufficiency test, so with no peers that quantity reports
    NOT_ASSESSED rather than guessing.
    """
    th = thresholds or Thresholds()
    peers = [p for p in peers if p.node != target.node]
    return ReferenceHealthReport(target.node, [
        _q1_frame_count(target, peers, th),
        _q2_temporal_coverage(target, th),
        _q3_condition_coverage(target),
        _q4_age(target, th),
        _q5_distribution_stability(target, th),
        _q6_shared_vs_individual(target),
        _q7_sensitivity(target),
    ], peer_n=len(peers))
