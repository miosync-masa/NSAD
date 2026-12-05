"""Phase 2B — group definitions and group-pooled reference sets.

Frozen in doc/explorations/experiment_plan_smd_phase2b.md §3–§4.

Every reference piece is a measured, contiguous block of ONE machine,
taken from that machine's Phase 2A reference pool (train_ref ∪ test_ref
chunks; anomaly frames, 50-frame margins, evaluation chunks and guards are
never in the pool). Pieces of different machines are never joined, and
pieces of one machine are merged only when contiguous in their source.

  B1  group-pooled full reference: for every machine of the group, its
      Phase 2A A1 pieces (= its whole pool).
  B2  group-pooled compact reference: group budget = median of the group's
      Phase 2A A2 reference sizes (= median official-train length);
      equal per-machine quota; per machine, time-stratified chunk draw
      (one chunk per stratum, q = ceil(quota / CHUNK) strata over the
      time-ordered pool), seed SEED_B2 + machine_index; pieces taken in time
      order and the last one truncated at its tail to meet the quota; if
      the q chunks fall short of the quota, further chunks are taken from a
      seeded permutation of the remaining pool.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np

from tests.smd.phase2a import blocks as bk
from tests.smd.smd_datasets import machine_ids

SEED_B2 = 20261209
GROUPS = (1, 2, 3)
CONDITIONS = ('B1', 'B2')

Piece = Tuple[str, str, int, int]          # (machine, source, start, end)


def group_of(m: str) -> int:
    return int(m.split('-')[1])


def group_machines(g: int) -> List[str]:
    return [m for m in machine_ids() if group_of(m) == g]


def b2_budget(g: int, splits: Dict) -> int:
    return int(np.median([splits[m]['n_train'] for m in group_machines(g)]))


def b2_quotas(g: int, splits: Dict) -> Dict[str, int]:
    ms = group_machines(g)
    tot = b2_budget(g, splits)
    base, rem = divmod(tot, len(ms))
    return {m: base + (1 if i < rem else 0) for i, m in enumerate(ms)}


def b2_machine_pieces(m: str, sp: Dict, quota: int) -> List[Tuple[str, int, int]]:
    mi = machine_ids().index(m)
    rng = np.random.default_rng(SEED_B2 + mi)
    # time order: all train chunks precede all test chunks
    pool = sorted(sp['pool'], key=lambda c: (0 if c.source == 'train' else 1, c.start))
    q = max(1, math.ceil(quota / bk.CHUNK))
    strata = np.array_split(np.arange(len(pool)), q)
    picks = [int(s[rng.integers(0, len(s))]) for s in strata if len(s)]
    chosen = sorted(set(picks))
    rest = [i for i in rng.permutation(len(pool)).tolist() if i not in chosen]
    seq = chosen + rest            # picks in time order, then the fallback draws
    pieces, acc = [], 0
    for i in seq:
        if acc >= quota:
            break
        c = pool[i]
        take = min(c.length, quota - acc)
        pieces.append((c.source, c.start, c.start + take))
        acc += take
    return bk.merge(pieces)


def group_pieces(g: int, cond: str, splits: Dict = None) -> List[Piece]:
    splits = bk.all_splits() if splits is None else splits
    out: List[Piece] = []
    if cond == 'B1':
        for m in group_machines(g):
            out += [(m, s, a, b) for s, a, b in bk.select(splits[m], 'A1')]
    elif cond == 'B2':
        qu = b2_quotas(g, splits)
        for m in group_machines(g):
            out += [(m, s, a, b) for s, a, b in b2_machine_pieces(m, splits[m], qu[m])]
    else:
        raise ValueError(cond)
    return out


def load_blocks(pieces: List[Piece], cache: Dict = None):
    from tests.smd.smd_datasets import load_test, load_train
    cache = {} if cache is None else cache
    blocks = []
    for m, s, a, b in pieces:
        if (m, s) not in cache:
            cache[(m, s)] = load_train(m) if s == 'train' else load_test(m)
        blocks.append(cache[(m, s)][a:b])
    return blocks
