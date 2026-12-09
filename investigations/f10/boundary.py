"""Search input floats near an EXISTING fitted threshold; never change the model."""

import argparse, json, pickle, difflib
from pathlib import Path
import numpy as np
from tests.gate2.experiments._v52_fixture import new_engine

p = argparse.ArgumentParser()
p.add_argument("--cache", default="/tmp/nsad-f10-models.pkl")
p.add_argument("--output", required=True)
p.add_argument("--replay")
args = p.parse_args()
M = pickle.loads(Path(args.cache).read_bytes())
g = new_engine(M).gate1
if args.replay:
    from .probe import run, delta

    saved = json.loads(Path(args.replay).read_text())["example"]
    x = np.array([float.fromhex(v) for v in saved["input_hex"]])
    X = np.tile(x, (16, 1))
    a, ea, _ = run(M, X, 1, "original")
    b, eb, _ = run(M, X, 16, "original")
    result = {
        "fields": {f: delta(a[f], b[f]) for f in a},
        "events_equal": ea == eb,
        "event_fields_changed": [f for f in ea if ea[f] != eb[f]],
        "event_diff": {
            f: list(
                difflib.unified_diff(str(ea[f]).split(", "), str(eb[f]).split(", "))
            )
            for f in ea
            if ea[f] != eb[f]
        },
    }
    Path(args.output).write_text(json.dumps(result, indent=2))
    raise SystemExit(0)
j = g._scorer_indices[g._kernel_scorer.name]


def score(z, k):
    Z = np.tile(z, (k, 1))
    r = g._eval_gmm_batch(Z)[0][0]
    raw = g._eval_kernel_batch(Z)[0]
    return float(raw / (g._thr_matrix[r, j] + 1e-12) / g._combined_tau[r]), int(r)


rng = np.random.default_rng(123)
found = []
for trial in range(4000):
    direction = rng.normal(size=g.n_features)
    lo, hi = 0.0, 20.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if score(direction * mid, 1)[0] >= 1:
            hi = mid
        else:
            lo = mid
    factors = [lo, hi]
    for _ in range(12):
        factors.insert(0, np.nextafter(factors[0], -np.inf))
        factors.append(np.nextafter(factors[-1], np.inf))
    for factor in factors:
        z = direction * factor
        a, ra = score(z, 1)
        b, rb = score(z, 16)
        if ra == rb and (a >= 1) != (b >= 1):
            # Re-normalization at the actual public engine input is included.
            x = z / g.inv_clean_sd + g.clean_mu
            e1 = new_engine(M)
            e2 = new_engine(M)
            o1 = e1.process_chunk(x[None, :])
            o2 = e2.process_chunk(np.tile(x, (16, 1)))
            item = {
                "trial": trial,
                "factor": float(factor),
                "kernel_scores": [a, b],
                "threshold": float(g._thr_matrix[ra, j]),
                "tau": float(g._combined_tau[ra]),
                "input_hex": [float(v).hex() for v in x],
                "engine_scores": [float(o1.gate1_score[0]), float(o2.gate1_score[0])],
                "engine_binary": [int(o1.gate1_binary[0]), int(o2.gate1_binary[0])],
                "unknown": [
                    bool(o1.gate1_unknown_mask[0]),
                    bool(o2.gate1_unknown_mask[0]),
                ],
            }
            found.append(item)
            if item["engine_binary"][0] != item["engine_binary"][1]:
                Path(args.output).write_text(
                    json.dumps(
                        {
                            "found": True,
                            "tested_directions": trial + 1,
                            "example": item,
                        },
                        indent=2,
                    )
                )
                print(item)
                raise SystemExit(0)
Path(args.output).write_text(
    json.dumps({"found": False, "kernel_crossings": found}, indent=2)
)
