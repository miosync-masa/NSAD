"""Console-only preview of availability, never a replacement for results.py."""

from pathlib import Path
import json, sys, numpy as np, collections

for arg in sys.argv[1:]:
    rows = collections.defaultdict(dict)
    for f in sorted(Path(arg).glob("*.json")):
        row = json.loads(f.read_text())
        rows[row["case"]].setdefault(row["trial"], {})[row["arm"]] = row
    for case, r in rows.items():
        v = np.array(
            [
                (a["A2"]["ack_ns"] - a["B"]["ack_ns"]) * 1e-9
                for a in r.values()
                if {"B", "A2"} <= a.keys()
            ]
        )
        if len(v) == 0:
            continue
        b = np.random.default_rng(762501).integers(len(v), size=(10000, len(v)))
        print(
            case,
            len(v),
            round(float(np.median(v)), 4),
            np.quantile(np.median(v[b], 1), [0.025, 0.975]).round(4)
            if len(v) >= 10
            else "",
            int(sum(v > 0)),
        )
