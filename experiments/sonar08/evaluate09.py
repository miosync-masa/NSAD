"""External clocks only. Fixed before any paired endpoint becomes available."""

import csv
import hashlib
import json
import sys
from pathlib import Path
from statistics import median

from calibrate import PIN, assess


def save(dest, name, items):
    with (dest / name).open("w", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=list(items[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(items)


def load(f):
    return json.loads(f.read_bytes())


def ratio(x, y):
    return x / y if y > 0 else None


def judge(a, b):
    w = ratio(b["G_wall_s"], a["G_wall_s"])
    u = ratio(b["G_cpu_s"], a["G_cpu_s"])
    gap = a["G_gap_s"] - b["G_gap_s"]
    gain = a["G_wall_s"] - b["G_wall_s"]
    ok = (
        a["G_wall_s"] > 0.10
        and u is not None
        and 0.85 <= u <= 1.15
        and b["G_cpu_s"] > 0
    )
    p = "unresolved"
    if not ok:
        p = "cpu_or_gradient_not_comparable"
    elif w >= 0.80 and min(a["cpu_fraction"], b["cpu_fraction"]) >= 0.70:
        p = "cpu_candidate"
    elif w <= 0.70 and gap >= 0.50 * gain:
        p = "media_candidate"
    return {
        "pair": a["pair"],
        "first": "overlay" if a["order"] < b["order"] else "tmpfs",
        "base_G_s": a["G_wall_s"],
        "alternate_G_s": b["G_wall_s"],
        "G_wall_ratio": w,
        "G_cpu_ratio": u,
        "G_gap_drop_s": gap,
        "G_wall_drop_s": gain,
        "base_UW": a["cpu_fraction"],
        "alternate_UW": b["cpu_fraction"],
        "pause_gain_s": a["pause_s"] - b["pause_s"],
        "pause_ratio": b["pause_s"] / a["pause_s"],
        "classify": p,
    }


def main(out):
    out.mkdir()
    folder = Path("contrast")
    cfg = load(folder / "calibration.json")
    design = load(folder / "design.json")
    for name, key in [("calibrate.py", cfg), ("one_factor.py", design)]:
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == key["sha"]
    assert cfg["pin"] == design["precommit"] == PIN
    assert cfg["eligible"] and assess(cfg["total_ns"])["eligible"]
    assert design["jobs"] == [
        [i, m]
        for i in range(1, 4)
        for m in (["tmpfs", "overlay"] if i == 2 else ["overlay", "tmpfs"])
    ]
    with open("../c2_7a_sonar07/results/focus_cuts.csv") as f:
        ref = [
            (int(r["p"]), int(r["pred_B"]))
            for r in csv.DictReader(f)
            if r["id"] == "large8/l1000000_1000000_8192/01-A2"
        ]
    ident = None
    runs = []
    points = []
    for order, (rep, medium) in enumerate(design["jobs"]):
        z = load(folder / "runs" / f"{rep}-{medium}.json")
        assert (z["rep"], z["medium"], z["order"]) == (rep, medium, order)
        assert (
            z["input_sha"]
            == "37ebe024ef42dbb8497c3aae8a8194d43a7bec4d9d0179284e7dc6a935cd46ea"
        )
        if ident is None:
            ident = z["checks"]
        assert z["checks"] == ident
        prev = 0
        last_cpu = 0
        rr = []
        for j, (values, (pos, cost)) in enumerate(
            zip(z["points"], ref, strict=True), 1
        ):
            r = dict(zip(z["columns"], values, strict=True))
            assert (
                r["p"] == pos == r["distinct"] and cost == r["payload_B"] + 105 + 80 * j
            )
            stop = r["elapsed_ns"]
            start = stop - r["pause_ns"]
            end_cpu = r["cpu_end_ns"]
            W = r["pause_ns"] / 1e9
            U = r["pause_cpu_ns"] / 1e9
            assert (
                0 <= prev <= start < stop <= z["wall_ns"]
                and last_cpu <= end_cpu - r["pause_cpu_ns"] < end_cpu <= z["cpu_ns"]
            )
            rr.append(
                {
                    "pair": rep,
                    "medium": medium,
                    "j": j,
                    "p": pos,
                    "ops": pos - (ref[j - 2][0] if j > 1 else 0),
                    "logical_B": cost,
                    "start_ns": start,
                    "end_ns": stop,
                    "cpu_start_ns": end_cpu - r["pause_cpu_ns"],
                    "cpu_end_ns": end_cpu,
                    "wall_s": W,
                    "cpu_s": U,
                    "gap_s": W - U,
                }
            )
            prev = stop
            last_cpu = end_cpu
        assert (
            len(rr) == 123
            and rr[-1]["ops"] == 576
            and sum(r["logical_B"] for r in rr) == 1086400579
        )
        points.extend(rr)
        A = sum(r["wall_s"] for r in rr)
        B = sum(r["cpu_s"] for r in rr)
        rec = {
            "pair": rep,
            "medium": medium,
            "order": order,
            "loop_s": z["wall_ns"] / 1e9,
            "pause_s": A,
            "pause_cpu_s": B,
            "cpu_fraction": B / A,
            "outside_s": z["wall_ns"] / 1e9 - A,
            "tail_s": rr[-1]["wall_s"],
        }
        for key in ("wall_s", "cpu_s", "gap_s"):
            l = median(r[key] for r in rr[:12])
            h = median(r[key] for r in rr[110:122])
            rec.update({"first_" + key: l, "last_" + key: h, "G_" + key: h - l})
        runs.append(rec)
    lookup = {(r["pair"], r["medium"]): r for r in runs}
    pairs = [judge(lookup[i, "overlay"], lookup[i, "tmpfs"]) for i in range(1, 4)]
    modes = {p["classify"] for p in pairs}
    conclusion = (
        pairs[0]["classify"]
        if modes in ({"cpu_candidate"}, {"media_candidate"})
        else "unresolved"
    )
    save(out, "endpoints.csv", points)
    save(out, "runs.csv", runs)
    save(out, "pairs.csv", pairs)
    result = {
        "locked_at": PIN,
        "scope": "mechanism only; tmpfs volatile",
        "intervention": "save destination",
        "open_internal_labels": False,
        "logical_B": sum(r["logical_B"] for r in points),
        "calibration": assess(cfg["total_ns"]),
        "pairs": pairs,
        "decision": conclusion,
        "median_pause_gain_s": median(r["pause_gain_s"] for r in pairs),
        "median_G_retained": median(r["G_wall_ratio"] for r in pairs)
        if all(r["G_wall_ratio"] is not None for r in pairs)
        else None,
    }
    (out / "decision.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
