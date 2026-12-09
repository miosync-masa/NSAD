"""Summarize the recorded repetitions."""

import json
from pathlib import Path
from statistics import median

root = Path(__file__).parent


def load(name):
    return list(map(json.loads, (root / name).read_text().splitlines()))


perf = load("measurements.jsonl")
assert len(perf) == 96
print(
    "|次元|行数|エンジン|PR #56|事前確保|尤度共有|併用|\n|---:|---:|---:|---:|---:|---:|---:|"
)
for d in (12, 38):
    for chunk in (1, 64):
        for n in (1, 4):
            items = []
            for variant in ("PR56", "preallocated", "reuse", "combined"):
                group = [
                    r
                    for r in perf
                    if (r["d"], r["chunk"], r["engines"], r["variant"])
                    == (d, chunk, n, variant)
                ]
                assert len(group) == 3
                items.append(
                    " / ".join(
                        f"{median([r[k] for r in group]):.1f}"
                        for k in ("fps", "p99_ms")
                    )
                )
            print(f"| {d} | {chunk} | {n} | " + " | ".join(items) + " |")
cost = load("cost.jsonl")
print("\n|単行の演算（µs）|12次元|38次元|\n|---|---:|---:|")
for key in cost[0]["times"]:
    print(
        "|", key, "|", " | ".join(f"{median(r['times'][key]):.1f}" for r in cost), "|"
    )
