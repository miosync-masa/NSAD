"""Sample an uninterrupted R3 stream without full materialisation or tracemalloc."""

import csv
import sys
import tempfile
from contextlib import closing
from pathlib import Path

from bench import high_water, rss, size, tag_for
from ledger import Ledger, Limits


def main(out):
    points = [0, 1023, 1024, 16384, 100000, 250000, 500000, 750000, 1000000]
    out.mkdir(exist_ok=True, parents=True)
    samples = []
    with tempfile.TemporaryDirectory(dir=out) as d:
        path = Path(d) / "growth.sqlite"
        limits = Limits(1024, 2048, 262144)
        with closing(Ledger(path, "R3", limits, create=True)) as ledger:
            for n in points:
                for i in range(ledger.q, n):
                    ledger.apply(i, "hold", tag_for(i, "unique"))
                samples.append(
                    [
                        *ledger.light(),
                        rss(),
                        high_water(),
                        size(path),
                        size(Path(str(path) + "-wal")),
                    ]
                )
            ledger.commit()
        with closing(Ledger(path, "R3", limits, create=False)) as restored:
            if restored.p != points[-1]:
                raise RuntimeError("position")
            cursor = restored.db.execute("SELECT tag,n FROM counts ORDER BY rowid")
            for i, record in zip(range(restored.p), cursor, strict=True):
                if record != (tag_for(i, "unique"), 1):
                    raise RuntimeError("bad entry")
    with (out / "growth.csv").open("x", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(
            [
                (
                    "p",
                    "q",
                    "total",
                    "pending_keys",
                    "pending_B",
                    "rss_B",
                    "rss_peak_B",
                    "main_B",
                    "wal_B",
                ),
                *samples,
            ]
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
