"""Deterministic mixed streams shared by the split/restore and non-regression audits."""

from __future__ import annotations

import pathlib
import sys
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from independent_verification.comm_loss._common import (  # noqa: E402
    COMM_THRESHOLD, EXPECTED_DT, FEATURES, TAG_A, TAG_B,
)

# Row kinds injected into an otherwise regular 10 s stream.
# (index, kind): 'nan' non-finite features, 'nan_ts' non-finite timestamp,
# 'dup' duplicate frame id, 'ooo' reversed, 'gap' a >35 s jump before this row,
# 'gap_nan' a >35 s jump AND non-finite features on the same row - the exact path
# the patch changes, which a stream carrying 'gap' and 'nan' on adjacent rows never
# reaches.
MIXED_EVENTS: Dict[int, str] = {
    200: "gap_nan",                         # outage whose recovery row is ITSELF non-finite
    201: "nan",                             #   and a further non-finite row behind it
    400: "gap",                             # outage whose recovery row is finite
    401: "nan", 402: "nan",                 # consecutive non-finite rows after a finite recovery
    600: "nan_ts",                          # non-finite timestamp
    601: "dup",                             # duplicate frame id
    602: "ooo",                             # reversed row
    800: "gap_nan",                         # second non-finite recovery row
    1000: "gap",                            # final outage, finite recovery
}
N_FRAMES = 1200
DRIFT_FROM = 900          # a sustained excursion so Gate 1 / Gate 2 / episodes actually fire
DRIFT_AMPL = 6.0


def build_mixed(seed: int = 7771) -> Tuple[np.ndarray, List[str], List[int], List[float]]:
    """A 1200-frame stream carrying outages, non-finite rows, bad timestamps, duplicates,
    reversed rows, context switches and a sustained excursion.

    The stream's own clock advances only on rows the engine is expected to accept, so the
    duplicate and reversed rows are genuine protocol violations rather than a shifted clock.
    """
    rng = np.random.default_rng(seed)
    d = len(FEATURES)
    X = rng.normal(loc=(10.0, 20.0, 5.0, 1.0), scale=(1.0, 2.0, 0.5, 0.2), size=(N_FRAMES, d))
    X[DRIFT_FROM:] += np.array([DRIFT_AMPL, DRIFT_AMPL * 1.5, DRIFT_AMPL * 0.5, DRIFT_AMPL * 0.2])
    tags = [TAG_A if (i // 150) % 2 == 0 else TAG_B for i in range(N_FRAMES)]

    fids: List[int] = []
    ts: List[float] = []
    cur_fid, cur_t = 0, 0.0          # last values the engine is expected to accept
    for i in range(N_FRAMES):
        kind = MIXED_EVENTS.get(i)
        if kind == "dup":
            fids.append(cur_fid)
            ts.append(cur_t)
            continue
        if kind == "ooo":
            fids.append(max(0, cur_fid - 3))
            ts.append(cur_t - 30.0)
            continue
        if kind in ("gap", "gap_nan"):
            cur_fid += 9
            cur_t += COMM_THRESHOLD + 65.0
        else:
            cur_fid += 1
            cur_t += EXPECTED_DT
        if kind in ("nan", "gap_nan"):
            X[i, 1] = np.nan
        fids.append(cur_fid)
        ts.append(float("nan") if kind == "nan_ts" else cur_t)
        if kind == "nan_ts":
            # a non-finite timestamp is not accepted, so the clock must not follow it
            cur_fid -= 1
            cur_t -= EXPECTED_DT
    return np.ascontiguousarray(X), tags, fids, ts


# Chunkings compared for split invariance. Splits are also placed exactly at the
# boundaries that matter: just before an outage and just after a NaN recovery row.
def chunkings() -> Dict[str, List[int]]:
    cuts = sorted({200, 201, 202, 400, 401, 403, 800, 801, 802, 1000})
    ragged = []
    prev = 0
    for c in cuts:
        if c > prev:
            ragged.append(c - prev)
            prev = c
    ragged.append(N_FRAMES - prev)
    return {
        "whole": [N_FRAMES],
        "per_frame": [1] * N_FRAMES,
        "fixed_64": [64] * ((N_FRAMES + 63) // 64),
        "fixed_7": [7] * ((N_FRAMES + 6) // 7),
        "ragged_mixed": [1, 3, 17, 40, 2, 9, 128, 256, 11, 5, 333, 64, 1, 2],
        "boundary_cuts": ragged,
    }
