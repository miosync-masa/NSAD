"""Optional figure from published CSV only. Requires matplotlib."""

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt

plt.switch_backend("Agg")

ROOT = Path(sys.argv[1])
DATA = {}
for name in ("matrix", "r1"):
    with (ROOT / (name + ".csv")).open() as f:
        for row in csv.DictReader(f):
            DATA[
                (
                    row["mode"],
                    row["distribution"],
                    int(row["rows"]),
                    int(row["batch"] or 0),
                )
            ] = row


def value(mode, dist, n, key, b=1024):
    if mode == "R0":
        b = 0
    if mode == "R1":
        b = 1
    return float(DATA[(mode, dist, n, b)][key])


plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": "#173049",
        "axes.labelcolor": "#173049",
        "xtick.color": "#43556a",
        "ytick.color": "#43556a",
    }
)
fig, panels = plt.subplots(2, 2, figsize=(13, 8.2))
fig.subplots_adjust(
    left=0.085, bottom=0.125, right=0.97, top=0.83, wspace=0.24, hspace=0.59
)
fig.text(
    0.04,
    0.94,
    "C1   /   Exact tag counts on a single SQLite writer",
    fontsize=20,
    weight="bold",
)
fig.text(
    0.04,
    0.894,
    "Synthetic streams    •    WAL + FULL    •    R3 commits a 152,243-byte state with each batch    •    Batch target 1,024 unless labelled",
    fontsize=11,
)
blue, red, gold, green = "#3062a1", "#b54b3b", "#9b6814", "#007665"
colors = {"R0": blue, "R1": red, "R2": gold, "R3": green}
for panel in panels.flat:
    panel.grid(axis="y", color="#dde5ec")
    panel.spines[:].set_visible(False)
    panel.tick_params(length=0, pad=6)
    panel.set_axisbelow(True)
a, b, c, d = panels.flat
ds = ["one", "cycle", "skew", "unique", "unicode"]
labels = ["One", "100", "Mixed", "Unique", "Unicode"]
a.set_title("01   Peak RSS before reading all tags", loc="left", weight="bold", pad=10)
a.set_ylabel("MiB")
a.set_xlabel("Unique tags")
sizes = [16384, 100000, 1000000]
for mode in ("R0", "R3"):
    v = [value(mode, "unique", n, "rss_peak_B") / 2**20 for n in sizes]
    a.plot(range(3), v, "o-", lw=2.5, color=colors[mode], label=mode)
    for j, y in enumerate(v):
        a.annotate(
            f"{y:.1f}",
            (j, y),
            xytext=(0, 7 if mode == "R0" else -14),
            textcoords="offset points",
            color=colors[mode],
            ha="center",
        )
a.set_ylim(0, a.get_ylim()[1] * 1.1)
a.set_xticks(range(3), ["16,384", "100,000", "1,000,000"])
a.legend(frameon=False, ncol=2, loc="upper left")
b.set_title("02   Cost per row  /  16,384 rows", loc="left", weight="bold", pad=10)
b.set_ylabel("Microseconds  ·  log scale")
b.set_yscale("log")
for i, mode in enumerate(colors):
    b.scatter(
        [j + (i - 1.5) * 0.095 for j in range(5)],
        [value(mode, dist, 16384, "us_per_row") for dist in ds],
        s=48,
        label=mode,
        color=colors[mode],
    )
b.set_xticks(range(5), labels)
b.set_ylim(top=b.get_ylim()[1] * 7)
b.legend(frameon=False, ncol=4, loc="upper left", columnspacing=1)
c.set_title(
    "03   R3 writer pauses  /  100,000 unique tags", loc="left", weight="bold", pad=10
)
c.set_ylabel("Milliseconds")
c.set_xlabel("Requested batch  ·  2,048-key cap applies")
batches = [64, 256, 1024, 4096]
for pct, col in (("50", green), ("95", gold), ("99", red)):
    c.plot(
        range(4),
        [value("R3", "unique", 100000, f"commit_p{pct}_ms", n) for n in batches],
        "o-",
        color=col,
        lw=2,
        label="p" + pct,
    )
c.set_xticks(range(4), [str(x) for x in batches])
c.set_ylim(0, c.get_ylim()[1] * 1.23)
c.legend(frameon=False, ncol=3, loc="upper left")
d.set_title(
    "04   Database after checkpoint  /  1M rows", loc="left", weight="bold", pad=10
)
d.set_ylabel("MiB  ·  log scale")
d.set_yscale("log")
for mode, offset in [("R2", -0.07), ("R3", 0.07)]:
    d.scatter(
        [j + offset for j in range(5)],
        [value(mode, dist, 1000000, "db_final_B") / 2**20 for dist in ds],
        s=55,
        color=colors[mode],
        label=mode,
    )
d.set_xticks(range(5), labels)
d.legend(frameon=False, ncol=2, loc="upper left")
d.set_ylim(top=d.get_ylim()[1] * 2)
fig.text(
    0.04,
    0.032,
    "R0   Python dict       R1   Per-row SQL       R2   Batched SQL       R3   Batched SQL + state + receipts        |        One run per point",
    fontsize=10,
)
fig.savefig(ROOT / "comparison.png", dpi=150)
