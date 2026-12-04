"""Phase 2A — normal block manifest, common evaluation split, reference sets.

Frozen in doc/explorations/experiment_plan_smd_phase2a.md §2–§3.

Timeline per machine: official train (frames 0..n_tr-1, all label-0
candidates) followed by official test (frames 0..n_te-1, labelled).
Every frame gets exactly one role:

  train_ref   official-train chunk in the reference pool
  test_ref    test label-0 chunk in the reference pool
  eval_normal test label-0 frame evaluated as normal (eval chunks +
              anomaly-boundary margins)
  anomaly     test label-1 frame (always evaluated, never trained on)
  guard       test label-0 frame neither trained on nor evaluated
              (separates the reference pool from evaluated frames)

Labels are used here (retrospective normal-reference coverage experiment).
No synthetic data: reference sets are sets of measured contiguous blocks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from tests.smd.smd_datasets import label_events, load_labels, load_train, machine_ids

CHUNK = 1000          # chunk length (≥ max scorer reach ≈ 626 frames)
MARGIN = 50           # mask_margin around label events (Phase 1 config)
GUARD = 50            # reference-pool frames removed next to any evaluated frame
STRATUM = 5           # time strata of 5 test chunks → 1 eval chunk (20%)
SEED_SPLIT = 20261206
SEED_ORDER = 20261207
LADDER = (0.10, 0.25, 0.50, 0.75, 1.00)


@dataclass
class Chunk:
    machine: str
    source: str          # 'train' | 'test'
    start: int           # original index within its source (inclusive)
    end: int             # exclusive
    role: str            # 'train_ref' | 'test_ref' | 'eval_normal'
    chunk_id: int = -1

    @property
    def length(self) -> int:
        return self.end - self.start


def runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    m = np.asarray(mask).astype(np.int8)
    d = np.diff(np.concatenate([[0], m, [0]]))
    return list(zip(np.where(d == 1)[0].tolist(), np.where(d == -1)[0].tolist()))


def chunk_segment(s: int, e: int, L: int = CHUNK) -> List[Tuple[int, int]]:
    """Split [s, e) into chunks of length L; remainder < L joins the last
    chunk; a segment shorter than L is one chunk."""
    n = e - s
    if n <= 0:
        return []
    k = max(1, n // L)
    bounds = [s + i * L for i in range(k)] + [e]
    return [(bounds[i], bounds[i + 1]) for i in range(k)]


def machine_split(mi: int, m: str) -> Dict:
    """Roles for every test frame + chunk lists. Deterministic (seeded)."""
    y = load_labels(m).astype(bool)
    n_te = len(y)
    n_tr = len(load_train(m))
    ev = label_events(y.astype(int))
    margin = np.zeros(n_te, bool)
    for s, e in ev:
        margin[max(0, s - MARGIN):min(n_te, e + MARGIN)] = True
    margin &= ~y
    cand = ~y & ~margin
    segs = runs(cand)
    test_chunks = [c for s, e in segs for c in chunk_segment(s, e)]
    # time-stratified 20% evaluation chunks
    rng = np.random.default_rng(SEED_SPLIT + mi)
    is_eval = np.zeros(len(test_chunks), bool)
    for g in range(0, len(test_chunks), STRATUM):
        size = min(STRATUM, len(test_chunks) - g)
        if size == STRATUM or rng.random() < size / STRATUM:
            is_eval[g + rng.integers(0, size)] = True
        else:
            rng.integers(0, size)            # keep the draw sequence fixed
    role = np.full(n_te, 'guard', dtype=object)
    role[y] = 'anomaly'
    role[margin] = 'eval_normal'
    for (s, e), ev_ in zip(test_chunks, is_eval):
        role[s:e] = 'eval_normal' if ev_ else 'test_ref'
    # guard: reference frames within GUARD of any evaluated frame
    evaluated = (role == 'eval_normal') | (role == 'anomaly')
    near = np.zeros(n_te, bool)
    idx = np.flatnonzero(evaluated)
    if len(idx):
        d = np.full(n_te, np.inf)
        pos = np.arange(n_te)
        j = np.searchsorted(idx, pos)
        left = idx[np.clip(j - 1, 0, len(idx) - 1)]
        right = idx[np.clip(j, 0, len(idx) - 1)]
        d = np.minimum(np.abs(pos - left), np.abs(right - pos))
        near = d <= GUARD
    role[(role == 'test_ref') & near] = 'guard'
    # final test reference chunks = test_ref runs inside the original chunks
    ref_chunks = []
    for (s, e), ev_ in zip(test_chunks, is_eval):
        if ev_:
            continue
        for a, b in runs(role[s:e] == 'test_ref'):
            ref_chunks.append(Chunk(m, 'test', s + a, s + b, 'test_ref'))
    eval_chunks = [Chunk(m, 'test', s, e, 'eval_normal')
                   for (s, e), ev_ in zip(test_chunks, is_eval) if ev_]
    train_chunks = [Chunk(m, 'train', s, e, 'train_ref')
                    for s, e in chunk_segment(0, n_tr)]
    pool = train_chunks + ref_chunks
    for i, c in enumerate(pool):
        c.chunk_id = i
    # fixed reference-candidate order for A2 / A3 (nested prefixes)
    order = np.random.default_rng(SEED_ORDER + mi).permutation(len(pool))
    return dict(machine=m, n_train=n_tr, n_test=n_te, role=role, pool=pool,
                eval_chunks=eval_chunks, order=order, events=ev,
                margin=margin)


def select(split: Dict, condition: str) -> List[Tuple[str, int, int]]:
    """Reference set for a condition as (source, start, end) pieces in
    original coordinates. Adjacent selected pieces are merged into one
    contiguous block (they are truly contiguous in the source)."""
    pool, order = split['pool'], split['order']
    if condition == 'A0':
        pieces = [(c.source, c.start, c.end) for c in pool if c.source == 'train']
    elif condition == 'A1':
        pieces = [(c.source, c.start, c.end) for c in pool]
    else:
        total = sum(c.length for c in pool)
        if condition == 'A2':
            target = split['n_train']
        elif condition.startswith('L'):          # L10 L25 L50 L75 L100
            target = int(round(float(condition[1:]) / 100.0 * total))
        else:
            raise ValueError(condition)
        target = min(target, total)
        pieces, acc = [], 0
        for i in order:
            c = pool[i]
            if acc >= target:
                break
            take = min(c.length, target - acc)
            pieces.append((c.source, c.start, c.start + take))   # truncate tail
            acc += take
    return merge(pieces)


def merge(pieces):
    out = []
    for src in ('train', 'test'):
        ps = sorted((a, b) for s, a, b in pieces if s == src)
        for a, b in ps:
            if out and out[-1][0] == src and out[-1][2] == a:
                out[-1] = (src, out[-1][1], b)
            else:
                out.append((src, a, b))
    return out


def eval_mask(split: Dict) -> np.ndarray:
    r = split['role']
    return (r == 'eval_normal') | (r == 'anomaly')


CONDITIONS_MAIN = ('A1', 'A2')
CONDITIONS_LADDER = ('L10', 'L25', 'L50', 'L75')       # L100 ≡ A1 (same frames)


def all_splits():
    return {m: machine_split(i, m) for i, m in enumerate(machine_ids())}
