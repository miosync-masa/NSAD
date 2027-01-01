"""Existing observations only. Inspect neither internal event traces nor detailed timings."""

import csv
import gzip
import hashlib
import io
import json
import os
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path

from profiles import current, forecast, past
from wire import Predictor

base = Path(__file__).resolve().parent
c25 = base.parent / "c2_5_checkpoint_crossover"
c26 = base.parent / "c2_6_history_cost"
dest = Path(os.getenv("RESULT", "results"))
dest.mkdir(exist_ok=True, parents=True)


def load(p):
    return json.loads(p.read_text())


def read(p):
    with p.open() as f:
        yield from csv.DictReader(f)


def write(p, obj):
    (dest / p).write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


def csvout(name, rows):
    with (dest / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


@contextmanager
def gz():
    with (
        (dest / "cuts.csv.gz").open("wb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as stream,
        io.TextIOWrapper(stream) as f,
    ):
        yield f


def ids(old, t):
    return t["pair_id"] + "-" + t["arm"] if old else t["id"]


def inventory():
    rows = []
    for root in [c25, c26]:
        for line in (root / "SHA256SUMS").read_text().splitlines():
            sha, path = line.split("  ", 1)
            assert hashlib.sha256((root / path).read_bytes()).hexdigest() == sha, path
            rows.append({"path": root.name + "/" + path, "sha256": sha})
    csvout("sources", rows)


def scan(old, report, sink, writer):
    predictor = Predictor()
    path = c25 / "data" if old else c26 / "results"
    version = "C25" if old else "C26"
    plan = {t["case"]: t for t in load(c26 / "plan.json")["cases"]}
    points = defaultdict(list)
    for u in read(path / "points.csv"):
        if old and u["arm"] not in ["A2", "B"]:
            continue
        points[ids(old, u)].append(u)
    cached = {}
    selected = []
    for t in read(path / "trials.csv"):
        arm = t["arm"]
        if arm not in ("A2", "B"):
            continue
        uid = ids(old, t)
        name = t["group"] + "/" + t["case"] if old else t["case"]
        group = t["group"]
        n = int(t["ops"] if old else t["N"])
        pre = int(t["pre"])
        pair = t["pair_id"] if old else t["pair"]
        log = t.get("logged") != "False"
        if not old:
            raw = load(c26 / "data" / "raw" / (uid + ".json"))
            assert len(raw["points"]) == len(points[uid])
            wall = raw["wall_ns"]
        else:
            wall = int(t["ack_ns"])
        row = {
            "version": version,
            "id": uid,
            "pair": pair,
            "case": name,
            "arm": arm,
            "rep": int(t["trial"] if old else t["rep"]),
            "group": group,
            "N": n,
            "pre": pre,
            "bop": int(t["bop"] if old else t["L"]),
            "cap": t.get("cap", "bounded"),
            "K": int(t["final_K"]),
            "M": int(t["commits"] if old else t["M"]),
            "wall_ns": wall,
            "os_write_B": t["os_write_B"],
            "end_file_B": t.get("file_B"),
            "end_wal_B": t.get("wal_B"),
            "logged": log,
        }
        if not log:
            assert not points.pop(uid)
            report.append(row)
            continue
        if old and group in ("long8", "large8"):
            raw = load(path / group / f"{t['case']}-{int(t['trial']):02d}-{arm}.json")
            assert raw["ack_ns"] == wall and len(raw["series"]) == len(points[uid])
        key = (name, arm)
        if key not in cached:
            schedule = past(t) if old else current(plan[name])
            cached[key] = list(forecast(predictor, arm, schedule))
        expected = cached[key]
        prev = 0
        pos = pre
        series = []
        H = D = 0
        for ex, u in zip(expected, points.pop(uid), strict=True):
            j = ex["j"]
            if old and group in ("long8", "large8"):
                assert all(
                    raw["series"][j - 1][k] == int(u[k])
                    for k in [
                        "p",
                        "K",
                        "changed_keys",
                        "elapsed_ns",
                        "interval_ns",
                        "pause_ns",
                        "payload_B",
                        "container_B",
                    ]
                )
            if not old:
                assert all(
                    str(v) == u[k]
                    for k, v in zip(raw["columns"], raw["points"][j - 1], strict=True)
                )
            p = int(u["p"])
            k = int(u["K"])
            d = int(u["changed_keys" if old else "D"])
            assert (p, k, d, j) == (
                ex["p"],
                ex["K"],
                ex["D"],
                int(u["cut" if old else "j"]),
            ), (uid, j, k, d, p, ex)
            logical = (
                int(u["payload_B"])
                + (int(u["container_B"]) if arm == "A2" else int(u["delta_B"]) + 128)
                if old
                else int(u["logical_B"])
            )
            delta = None if ex["pred_B"] is None else logical - ex["pred_B"]
            start = int(u["elapsed_ns"]) - int(u["pause_ns"])
            end = int(u["elapsed_ns"])
            assert prev <= start < end <= wall and end - prev == int(
                u["interval_ns"]
            ), uid
            H += k
            D += d
            result = dict(
                version=version,
                id=uid,
                pair=pair,
                arm=arm,
                **ex,
                ops=p - pos,
                elapsed_ns=end,
                start_ns=start,
                interval_ns=end - prev,
                pause_ns=end - start,
                outside_ns=start - prev,
                payload_B=int(u["payload_B"]),
                logical_B=logical,
                diff_B=delta,
                unassigned_B=logical - ex["known_B"] if delta is None else None,
            )
            if not writer:
                w = csv.DictWriter(sink, fieldnames=list(result), lineterminator="\n")
                w.writeheader()
                writer.append(w)
            writer[0].writerow(result)
            series.append(result)
            pos = p
            prev = end
        assert pos == n + pre and len(series) == row["M"]
        tail = wall - prev
        pause = sum(u["pause_ns"] for u in series)
        measured = sum(u["logical_B"] for u in series)
        assert pause + tail + sum(u["outside_ns"] for u in series) == wall
        assert pause == (
            int(t["pause_ns"]) if old else round(float(t["pause_s"]) * 1e9)
        )
        assert measured == int(float(t["logical_bytes" if old else "logical_B"]))
        covered = all(u["pred_B"] is not None for u in series)
        known = sum(u["known_B"] for u in series)
        bad = [u for u in series if u["diff_B"]]
        row.update(
            H=H,
            D=D,
            pause_ns=pause,
            outside_ns=wall - pause,
            tail_ns=tail,
            logical_B=measured,
            known_B=known,
            pred_B=known if covered else None,
            diff_B=measured - known if covered else None,
            uncalculated=0 if covered else len(series),
            unknown_B=0 if covered else measured - known,
            mismatches=len(bad),
            max_abs_B=max([abs(u["diff_B"]) for u in bad], default=0)
            if covered
            else None,
            first_j=bad[0]["j"] if bad else None,
        )
        report.append(row)
        if (
            old
            and group in ("long8", "large8")
            or not old
            and group == "I"
            and plan[name]["family"] in ("B", "D")
        ):
            selected.append((row, series))
    assert not points
    return selected


def main():
    assert __debug__
    inventory()
    report = []
    with gz() as f:
        writer = []
        picked = scan(False, report, f, writer) + scan(True, report, f, writer)
    csvout("runs", report)
    assert len(report) == 1420 and len(picked) == 72
    csvout("focus_cuts", [u for t, s in picked for u in s])
    allres = []
    with gzip.open(dest / "cuts.csv.gz", "rt") as f:
        checks = defaultdict(Counter)
        first = {}
        for u in csv.DictReader(f):
            key = (u["version"], u["arm"])
            checks[key][int(u["diff_B"]) if u["diff_B"] else None] += 1
            if u["diff_B"] and int(u["diff_B"]):
                first.setdefault(key, u)
    for (version, a), c in checks.items():
        print(version, a, c.most_common(7))
        r = [u for u in report if u["arm"] == a and u["version"] == version]
        e = [u for u in r if u.get("pred_B") is not None]
        allres.append(
            {
                "version": version,
                "arm": a,
                "runs": len(r),
                "logged": sum(t["logged"] for t in r),
                "predicted_runs": len(e),
                "cuts": sum(c.values()),
                "exact_cuts": c[0],
                "partial": c[None],
                "wrong": sum(v for k, v in c.items() if k),
                "max_abs_B": max(abs(k) for k in c if k is not None),
                "first_mismatch": first.get((version, a)),
                "max_abs_run_B": max(abs(u["diff_B"]) for u in e),
                "wrong_runs": sum(u["diff_B"] != 0 for u in e),
            }
        )
    write("bytes.json", allres)


if __name__ == "__main__":
    main()
