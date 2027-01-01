"""Write recipes, separate from starting an experiment. No remote commands."""

import json
from pathlib import Path


def write(label, rows):
    vals = []
    for name, n, k, i, *hist in rows:
        vals.append(
            dict(
                case=name,
                n=n,
                k=k,
                bop=i,
                cap="raised" if i > 2048 and k > 2048 else "bounded",
                kind="tag",
                pre=hist[0] if hist else 0,
                detail=False,
            )
        )
    Path(label + ".json").write_text(json.dumps(vals, indent=1))


if __name__ == "__main__":
    write("interval", [(f"u{i}", 100000, 100000, i) for i in [2048, 4096, 5120, 8192]])
    write(
        "near",
        [
            (f"n{n}_{i}", n, n, i)
            for i, n in [
                (1024, 2048),
                (1024, 3072),
                (2048, 38912),
                (2048, 40960),
                (2048, 51200),
                (2048, 53248),
                (4096, 86016),
                (4096, 90112),
            ]
        ],
    )
    write(
        "slab",
        [
            (f"s{z}_{i}", 8192, 1000, i, z)
            for i in (1024, 2048)
            for z in (10000, 25000, 50000)
        ],
    )
    write(
        "big1",
        [
            (f"l{n}_{k}_{i}", n, k, i)
            for n, k, i in [
                (1000000, 1000000, 2048),
                (1000000, 1, 2048),
                (1000000, 1000000, 4096),
            ]
        ],
    )
    write(
        "big3",
        [
            (f"l3000000_{k}_{i}", 3000000, k, i)
            for k, i in [(1, 2048), (1, 4096), (3000000, 4096), (3000000, 2048)]
        ],
    )
