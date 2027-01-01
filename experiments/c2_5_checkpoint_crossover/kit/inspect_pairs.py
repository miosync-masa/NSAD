from pathlib import Path
import sys, json, statistics, collections

med = statistics.median


def changes(x):
    return [
        (i + 1, "+" if v > 0 else "-")
        for i, v in enumerate(x)
        if not i or (v > 0) != (x[i - 1] > 0)
    ]


def main():
    for group in sys.argv[1:]:
        files = collections.defaultdict(dict)
        for f in sorted(Path(group).glob("*.json")):
            r = json.loads(f.read_text())
            files[r["case"]].setdefault(r["trial"], {})[r["arm"]] = r
        for name, jobs in files.items():
            for a in ("A2", "A1"):
                pairs = [(j[a], j["B"]) for j in jobs.values() if "B" in j and a in j]
                if not pairs:
                    continue
                xs = [r["p"] for r in pairs[0][0]["series"]]
                dd = [
                    [
                        round(
                            (
                                x["series"][i]["elapsed_ns"]
                                - y["series"][i]["elapsed_ns"]
                            )
                            / 1e9,
                            5,
                        )
                        for x, y in pairs
                    ]
                    for i in range(len(xs))
                ]
                ds = [med(z) for z in dd]
                im = [
                    round(
                        (
                            x["series"][-1]["interval_ns"]
                            - y["series"][-1]["interval_ns"]
                        )
                        / 1e9,
                        5,
                    )
                    for x, y in pairs
                ]
                print(
                    name,
                    a,
                    len(pairs),
                    "cum",
                    round(ds[-1], 3),
                    "end interval",
                    round(med(im), 4),
                    "wins",
                    sum(x > 0 for x in dd[-1]),
                    "each",
                    ",".join(str(round(v, 3)) for v in dd[-1]),
                    "changes",
                    " ".join(f"{xs[j - 1]}{u}" for j, u in changes(ds)[:15]),
                )


if __name__ == "__main__":
    main()
