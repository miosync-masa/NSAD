"""Gate 2a — direct structural diagnosis, with no inverse problem.

Why this exists, and why it is first rather than a control. The Stage 3 sweep
(`gate2_stage1_audit.md` §12) measured the shipped CPU solvers performing 54
iterations at 240 variables, 17 at 600, 3 at 1500 and **1 at 2500**, because both
drivers set `maxiter` and never `maxfun` while L-BFGS-B finite-differences the
gradient. Decomposing the spread one factor at a time, the per-path quantities
moved 1.130 (relative) across five random initialisations against 0.030 for the
gauge invariants, while the penalty form moved them 0.004. A quantity re-drawn by
the random seed is not a measurement of the equipment, so every Λ-derived
quantity is class C and unusable as shipped (§13).

This module therefore computes a diagnosis from classes **A** (directly from the
series) and **B** (from the observed Gram components) only. It has no
initialisation, no optimiser and no convergence state, so it cannot report one.

What it is not. It is not a detector and does not replace the frozen engine's
six scorers: it answers "given that Gate 1 fired here, what structure changed?"
against a normal reference, and it is allowed to answer that it cannot tell.

The four outcomes are kept separate and are **not** collapsed into a score,
following §5 of the development instruction:

  ``CONSISTENT``    consistent with the normal reference
  ``DEVIATION``     the evidence supports a structural deviation
  ``HOLD``          the evidence is insufficient to decide
  ``UNCOMPUTABLE``  the diagnostic itself did not stand up

`UNCOMPUTABLE` is Channel C (Diagnostic Health) and `HOLD` is where Channel B
(Reference Health) lands; they are different states and are reported as such.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

# Outcome labels, kept as module constants so a caller cannot invent a fifth.
# ---------------------------------------------------------------------------
# What CONSISTENT does and does not mean.
#
# CONSISTENT means exactly: no significant deviation from the normal reference
# was confirmed **on the axes this diagnosis measured**. It does NOT negate
# Gate 1's reason for firing, and it is not evidence that the equipment is
# normal.
#
# The reason is measured, not asserted. Five of the seven axes -- gram_fro,
# sv_top_share, eff_rank, cos_mean, cos_std -- are invariant under a permutation
# of the window's frames, to 1e-16 relative over 200 random permutations. They
# are functions of the Gram's spectrum and of the multiset of its off-diagonal
# entries, both of which a row permutation leaves alone. Only step_mean and
# step_max see time order (relative deviation 8.6e-02 and 2.7e-01 over the same
# permutations).
#
# So this diagnosis is largely blind to the ordering of a window, and Gate 1's
# scorers are not: they are dynamic observers.
# The two observers have different-blind-spots, which is why a CONSISTENT here
# cannot overrule a Gate-1 alarm.
# Pinned in tests/gate2/test_gate2a_axis_blindspots.py.
# ---------------------------------------------------------------------------

CONSISTENT = 'CONSISTENT'
DEVIATION = 'DEVIATION'
HOLD = 'HOLD'
UNCOMPUTABLE = 'UNCOMPUTABLE'


@dataclass
class DirectStructuralVerdict:
    """One window's diagnosis, with every axis kept separate."""

    outcome: str
    axes: Dict[str, float] = field(default_factory=dict)
    z_scores: Dict[str, float] = field(default_factory=dict)
    reasons: List[str] = field(default_factory=list)
    reference_n: int = 0
    window_n: int = 0

    def __post_init__(self):
        if self.outcome not in (CONSISTENT, DEVIATION, HOLD, UNCOMPUTABLE):
            raise ValueError(f'unknown outcome {self.outcome!r}')

    @property
    def decided(self) -> bool:
        return self.outcome in (CONSISTENT, DEVIATION)


def _gram_axes(X: np.ndarray) -> Optional[Dict[str, float]]:
    """Class B axes: functions of the observed Gram alone, all gauge invariants.

    Returns None when the window cannot support them, which the caller turns
    into UNCOMPUTABLE rather than into a number.
    """
    n = X.shape[0]
    if n < 3:
        return None
    G = X @ X.T
    if not np.all(np.isfinite(G)):
        return None

    sv = np.linalg.svd(X, compute_uv=False)
    total = float((sv ** 2).sum())
    if total <= 0.0:
        return None

    # participation ratio of the spectrum: how many directions carry the window
    p = (sv ** 2) / total
    eff_rank = float(1.0 / np.sum(p ** 2))

    steps = np.linalg.norm(np.diff(X, axis=0), axis=1)
    diag = np.sqrt(np.clip(np.diag(G), 0.0, None))
    denom = np.outer(diag, diag)
    with np.errstate(invalid='ignore', divide='ignore'):
        C = np.where(denom > 0, G / denom, np.nan)
    off = C[~np.eye(n, dtype=bool)]
    off = off[np.isfinite(off)]
    if off.size == 0:
        return None

    return {
        # §12.3 found these two stable across initialisations; they are the
        # quantities that survived the sweep.
        'gram_fro': float(np.linalg.norm(G)),
        'sv_top_share': float(p[0]),
        # the rest are reported because they are cheap and class B, not because
        # the sweep validated them
        'eff_rank': eff_rank,
        'step_mean': float(steps.mean()) if steps.size else 0.0,
        'step_max': float(steps.max()) if steps.size else 0.0,
        'cos_mean': float(off.mean()),
        'cos_std': float(off.std()),
    }


@dataclass
class DirectStructuralDiagnosis:
    """A normal reference, and the axes measured against it.

    The reference is a set of normal windows. Each axis gets a location and a
    scale from the reference (median and 1.4826*MAD, so a few contaminated
    reference windows do not set the scale), and a window is scored per axis.
    Per-axis, because §12.3's lesson is that axes differ in stability and a
    single score hides which one spoke.
    """

    min_reference_windows: int = 30
    z_threshold: float = 4.0
    min_axes_for_decision: int = 4

    _loc: Dict[str, float] = field(default_factory=dict, repr=False)
    _scale: Dict[str, float] = field(default_factory=dict, repr=False)
    _n_ref: int = 0

    def fit(self, reference_windows: List[np.ndarray]) -> 'DirectStructuralDiagnosis':
        """Build the reference. Raises nothing on a thin reference: it records it."""
        rows = []
        for W in reference_windows:
            axes = _gram_axes(np.asarray(W, dtype=float))
            if axes is not None:
                rows.append(axes)
        self._n_ref = len(rows)
        if not rows:
            self._loc, self._scale = {}, {}
            return self

        keys = sorted(rows[0])
        for k in keys:
            v = np.array([r[k] for r in rows], dtype=float)
            med = float(np.median(v))
            mad = float(np.median(np.abs(v - med)))
            self._loc[k] = med
            # 1.4826*MAD estimates sigma for a normal; 0 means a degenerate axis
            self._scale[k] = 1.4826 * mad
        return self

    def diagnose(self, window: np.ndarray) -> DirectStructuralVerdict:
        X = np.asarray(window, dtype=float)
        axes = _gram_axes(X)

        if axes is None:
            return DirectStructuralVerdict(
                UNCOMPUTABLE, reasons=['the window does not support the Gram axes'],
                reference_n=self._n_ref, window_n=int(X.shape[0]))

        if not self._loc:
            return DirectStructuralVerdict(
                HOLD, axes=axes, reasons=['no usable normal reference'],
                reference_n=self._n_ref, window_n=int(X.shape[0]))

        reasons: List[str] = []
        if self._n_ref < self.min_reference_windows:
            reasons.append(
                f'reference has {self._n_ref} windows, below the required '
                f'{self.min_reference_windows}')

        z: Dict[str, float] = {}
        degenerate: List[str] = []
        for k, v in axes.items():
            s = self._scale.get(k, 0.0)
            if k not in self._loc:
                continue
            if s <= 0.0:
                degenerate.append(k)
                continue
            z[k] = float((v - self._loc[k]) / s)

        if degenerate:
            reasons.append('axes with zero reference spread: ' + ', '.join(sorted(degenerate)))

        if len(z) < self.min_axes_for_decision:
            reasons.append(
                f'only {len(z)} usable axes, below the required {self.min_axes_for_decision}')
            return DirectStructuralVerdict(HOLD, axes=axes, z_scores=z, reasons=reasons,
                                           reference_n=self._n_ref, window_n=int(X.shape[0]))

        if self._n_ref < self.min_reference_windows:
            # A thin reference cannot decide CONSISTENT, and must not be read as
            # DEVIATION either. Reference Health, not Equipment Health.
            return DirectStructuralVerdict(HOLD, axes=axes, z_scores=z, reasons=reasons,
                                           reference_n=self._n_ref, window_n=int(X.shape[0]))

        exceeded = {k: zz for k, zz in z.items() if abs(zz) > self.z_threshold}
        if exceeded:
            reasons.append('axes beyond the threshold: ' + ', '.join(
                f'{k}={zz:+.2f}' for k, zz in sorted(exceeded.items())))
            return DirectStructuralVerdict(DEVIATION, axes=axes, z_scores=z, reasons=reasons,
                                           reference_n=self._n_ref, window_n=int(X.shape[0]))

        return DirectStructuralVerdict(CONSISTENT, axes=axes, z_scores=z, reasons=reasons,
                                       reference_n=self._n_ref, window_n=int(X.shape[0]))


def diagnose_direct(reference_windows: List[np.ndarray],
                    window: np.ndarray,
                    **kwargs) -> DirectStructuralVerdict:
    """One-shot convenience wrapper; builds the reference and diagnoses once."""
    return DirectStructuralDiagnosis(**kwargs).fit(reference_windows).diagnose(window)
