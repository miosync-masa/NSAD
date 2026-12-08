"""Independent synthetic multi-context telemetry generator.

Deliberately NOT derived from any Alibaba adapter: the generator defines its own ground truth so
that causal invariants can be checked without the trace archives, and so that a regression failure
cannot be blamed on data availability.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

D_DEFAULT = 5
FEATURE_NAMES = ("ch_a", "ch_b", "ch_c", "ch_d", "ch_e")

# Three operating conditions with genuinely different normal structure (mean AND covariance).
CONTEXT_SPECS: Dict[str, Dict[str, object]] = {
    "IDLE": {
        "mean": np.array([10.0, 8.0, 2.0, 1.0, 5.0]),
        "sd": np.array([1.0, 0.8, 0.4, 0.3, 0.9]),
        "corr": 0.10,
    },
    "BATCH": {
        "mean": np.array([62.0, 55.0, 30.0, 25.0, 40.0]),
        "sd": np.array([5.0, 4.0, 3.0, 2.5, 4.5]),
        "corr": 0.65,
    },
    "ONLINE": {
        "mean": np.array([35.0, 70.0, 12.0, 48.0, 18.0]),
        "sd": np.array([3.0, 6.0, 1.2, 5.0, 2.0]),
        "corr": -0.35,
    },
}


def _cov(sd: np.ndarray, corr: float) -> np.ndarray:
    d = len(sd)
    c = np.full((d, d), float(corr))
    np.fill_diagonal(c, 1.0)
    # Project to the nearest PSD correlation matrix (eigenvalue clip) so sampling is always valid.
    w, v = np.linalg.eigh(c)
    w = np.maximum(w, 1e-6)
    c = v @ np.diag(w) @ v.T
    dsd = np.diag(sd)
    return dsd @ c @ dsd


def sample_context(tag: str, n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw `n` normal frames from operating condition `tag`."""
    spec = CONTEXT_SPECS[tag]
    mean = np.asarray(spec["mean"], dtype=np.float64)
    cov = _cov(np.asarray(spec["sd"], dtype=np.float64), float(spec["corr"]))
    return rng.multivariate_normal(mean, cov, size=int(n))


@dataclass(frozen=True)
class SyntheticStream:
    X: np.ndarray
    tags: List[str]
    frame_ids: np.ndarray
    timestamps: np.ndarray
    switch_indices: Tuple[int, ...]

    def __len__(self) -> int:  # pragma: no cover - trivial
        return len(self.X)


def build_stream(
    segments: Sequence[Tuple[str, int]],
    *,
    seed: int,
    dt: float = 10.0,
    start_frame: int = 0,
) -> SyntheticStream:
    """Concatenate `(tag, n_frames)` segments, each drawn from that tag's own normal distribution."""
    rng = np.random.default_rng(seed)
    blocks: List[np.ndarray] = []
    tags: List[str] = []
    switches: List[int] = []
    cursor = 0
    prev_tag = None
    for tag, n in segments:
        if prev_tag is not None and tag != prev_tag:
            switches.append(cursor)
        blocks.append(sample_context(tag, n, rng))
        tags.extend([tag] * int(n))
        cursor += int(n)
        prev_tag = tag
    X = np.vstack(blocks) if blocks else np.zeros((0, D_DEFAULT))
    fids = np.arange(start_frame, start_frame + len(X), dtype=np.int64)
    ts = fids.astype(np.float64) * dt
    return SyntheticStream(X, tags, fids, ts, tuple(switches))


def reference_stream(seed: int = 20261208, per_tag: int = 1200) -> SyntheticStream:
    """Balanced reference period covering all three operating conditions."""
    segs: List[Tuple[str, int]] = []
    for rep in range(4):
        for tag in ("IDLE", "BATCH", "ONLINE"):
            segs.append((tag, per_tag // 4))
    return build_stream(segs, seed=seed)
