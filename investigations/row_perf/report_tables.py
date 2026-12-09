"""Render medians from recorded repetitions for the investigation."""

from collections import defaultdict
from pathlib import Path
from statistics import median
import json

root = Path(__file__).parent


def records(name):
    return [json.loads(s) for s in (root / name).read_text().splitlines()]


def cell(v):
    return f"{median(v):.2f}"


rows = records("measurements.jsonl")
samples = defaultdict(list)
for row in rows:
    if "variant" in row:
        samples[row["d"], row["chunk"], row["engines"], row["variant"]].append(row)
print(
    "|次元|行/呼出|エンジン|#56|事前確保|Cループ|案Bカーネル|\n|---:|---:|---:|---:|---:|---:|---:|"
)
for d, c, n in sorted({k[:3] for k in samples}):
    entries = []
    for name in ("PR56", "preallocated", "native", "B_kernel"):
        group = samples[d, c, n, name]
        assert len(group) == 3
        entries.append(
            " / ".join(cell([r[key] for r in group]) for key in ["fps", "p99_ms"])
        )
    print("|", d, "|", c, "|", n, "|", " | ".join(entries), "|")
print(
    "\n|次元|空Python呼出|一時配列確保|64配列結合|単行行列積(out)|三次項の行列ベクトル積|Bの不一致行/64|\n|---:|---:|---:|---:|---:|---:|---:|"
)
for r in rows:
    if "micro_ns" in r:
        print(
            "|",
            r["d"],
            "|",
            " | ".join(cell(v) for v in r["micro_ns"].values()),
            "|",
            r["B_kernel_different"],
            "|",
        )
print(
    "\n|次元|64行カーネル #56 / 事前確保 / Cループ (ms)|64行GMM (ms)|\n|---:|---:|---:|"
)
for r in records("components.jsonl"):
    m = r["ms"]
    print(
        "|",
        r["d"],
        "|",
        " / ".join(
            cell(m[k]) for k in ["kernel_pr56", "kernel_preallocated", "kernel_native"]
        ),
        "|",
        cell(m["gmm_pr56"]),
        "|",
    )
print("\n|次元|no-holdout 64行 #56 / 事前確保 / Cループ (frames/s)|\n|---:|---:|")
fast = records("fast-model.jsonl")
for d in [12, 38]:
    print(
        "|",
        d,
        "|",
        " / ".join(
            cell(
                [
                    r["frames_per_second"]
                    for r in fast
                    if r["variant"] == k and r["d"] == d
                ]
            )
            for k in ["PR56", "preallocated", "native"]
        ),
        "|",
    )
