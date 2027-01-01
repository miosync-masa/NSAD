"""Verify raw evidence, then reconstruct only like-for-like variables."""

from pathlib import Path
import hashlib, json, os
import pandas as pd
import numpy as np

root = Path(os.environ.get("C26_PATH", "data"))
out = Path(os.environ.get("C26_SUMMARY", "results"))
old = Path(os.environ.get("C25", "../c2_5_checkpoint_crossover")) / "data"
plan = json.loads(Path("plan.json").read_bytes())
cases = {c["case"]: c for c in plan["cases"]}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(name, f):
    out.mkdir(exist_ok=True, parents=True)
    f.to_csv(out / (name + ".csv"), index=False, float_format="%.13g")


def records(complete=True):
    traces = []
    rows = []
    start = json.loads((root / "start.json").read_bytes())
    assert start["runner"] == sha("run.py")
    assert (
        start["fixture"]
        == json.loads((root / "environment.json").read_bytes())["local_fixture_sha256"]
    )
    expected = set()
    for block in plan["blocks"]:
        g = block["group"]
        rep = block["rep"]
        for order, job in enumerate(block["tasks"]):
            case = job["case"]
            c = cases[case]
            a = job["arm"]
            pair = f"{g}-{case}-r{rep:02}"
            key = f"{pair}-{a}-{int(job['logged'])}"
            f = root / "raw" / (key + ".json")
            assert f not in expected
            expected.add(f)
            if not complete and not f.exists():
                continue
            t = json.loads(f.read_bytes())
            assert all(
                t[k] == v
                for k, v in dict(
                    **job,
                    group=g,
                    rep=rep,
                    order=order,
                    core=start["cores"][(rep - 1) % 3],
                ).items()
            )
            if a == "B":
                assert all(
                    t["sqlite"][k] == v
                    for k, v in dict(
                        journal_mode="wal",
                        synchronous=2,
                        fullfsync=1,
                        wal_autocheckpoint=1000,
                        page_size=4096,
                    ).items()
                )
            row = {
                k: t[k]
                for k in [
                    "case",
                    "group",
                    "arm",
                    "rep",
                    "order",
                    "core",
                    "logged",
                    "input_sha",
                    "input_B",
                    "switches",
                    "utc_start_ns",
                    "os_write_B",
                    "rss_start",
                    "rss_end",
                ]
            }
            row.update(t["checks"])
            row.update(
                {k: c[k] for k in ["N", "M", "L", "H", "D", "final_K", "pre", "family"]}
            )
            row.update(
                id=key,
                pair=pair,
                wall_s=t["wall_ns"] * 1e-9,
                cpu_s=t["cpu_ns"] * 1e-9,
                offcpu_s=(t["wall_ns"] - t["cpu_ns"]) * 1e-9,
                K_sd=np.std(c["Kj"]),
                D_sd=np.std(c["Dj"]),
            )
            rows.append(row)
            if not t["logged"]:
                assert not t["points"]
                continue
            assert len(t["points"]) == c["M"]
            elapsed = 0
            ts = []
            for j, v in enumerate(t["points"], 1):
                r = dict(zip(t["columns"], v, strict=True))
                k, d = c["Kj"][j - 1], c["Dj"][j - 1]
                assert r["distinct"] == (k if a == "A2" else d)
                assert r["changed_bytes"] == (0 if a == "A2" else 24 * d)
                assert r["reason"] == (
                    "interval" if a == "A2" else "keys" if d == 2048 else "operations"
                )
                assert r["p"] == c["pre"] + j * c["L"]
                extra = 105 + 80 * (j + 1) if a == "A2" else 24 * d + 128
                r.update(
                    id=key,
                    j=j,
                    K=k,
                    D=d,
                    new=c["add"][j - 1],
                    logical_B=r["payload_B"] + extra,
                    interval_ns=r["elapsed_ns"] - elapsed,
                )
                elapsed = r["elapsed_ns"]
                assert 0 < r["pause_ns"] <= r["interval_ns"] and elapsed <= t["wall_ns"]
                ts.append(r)
            traces.extend(ts)
            pause = np.array([p["pause_ns"] for p in ts])
            row.update(
                pause_s=pause.sum() / 1e9,
                pause_cpu_s=sum(p["pause_cpu_ns"] for p in ts) / 1e9,
                p50_ms=np.median(pause) / 1e6,
                p95_ms=np.percentile(pause, 95) / 1e6,
                max_ms=pause.max() / 1e6,
                payload_B=sum(p["payload_B"] for p in ts),
                logical_B=sum(p["logical_B"] for p in ts),
            )
    if complete:
        assert expected == set((root / "raw").glob("*.json"))
        assert (root / "end.json").is_file()
    df = pd.DataFrame(rows)
    # End states must also agree across paths, except II's provably unequal endpoint.
    checked = ["history", "dynamics", "next", "input_B", "switches"]
    for key, by in [
        ("case", checked + ["binding", "receipts", "input_sha"]),
        ("N", checked),
    ]:
        tmp = df.copy()
        if key == "N":
            tmp = tmp[tmp.family != "1"]
        counts = tmp.groupby(key)[by].nunique(dropna=False)
        assert counts.eq(1).all().all(), counts.to_string()
    return df, pd.DataFrame(traces)


def historical():
    assert (
        sha(old / "trials.csv")
        == "54bec2197d7ed7990e51f24b0c792109162cb0ed5bcd7d8e9a5fd83350999245"
    )
    assert (
        sha(old / "points.csv")
        == "326a7cf64ce86f76afb9fd0c781ea5d6b99d61f25db2df039bdb538f2efb2ac8"
    )
    tr = pd.read_csv(old / "trials.csv")
    pts = pd.read_csv(old / "points.csv")
    tr = tr[tr.arm.isin(["A2", "B"])].copy()
    z = pts[pts.arm.isin(["A2", "B"])].copy()
    z["logical"] = z.payload_B + np.where(z.arm == "A2", z.container_B, z.delta_B + 128)
    sums = (
        z.groupby(["pair_id", "arm"])
        .agg(
            H=("K", "sum"),
            D=("changed_keys", "sum"),
            payload=("payload_B", "sum"),
            logical=("logical", "sum"),
            M=("cut", "size"),
        )
        .reset_index()
    )
    t = tr.merge(sums, on=["pair_id", "arm"], validate="1:1")
    assert (
        len(tr) == len(t)
        and t.commits.eq(t.M).all()
        and t.logical_bytes.eq(t.logical).all()
    )
    assert (
        t.groupby("pair_id")[["H", "D", "M", "input_sha", "actual_sha", "final_K"]]
        .nunique()
        .eq(1)
        .all()
        .all()
    )
    assert t.groupby("pair_id").size().eq(2).all()
    t["subset"] = np.select(
        [t.kind.eq("mix"), t.pre.gt(0), t.detail.astype(bool)],
        ["mixed", "pre", "detail"],
        default="historical",
    )
    t["family"] = t.group
    t["case"] = t.group + "/" + t.case
    t["N"] = t.ops
    t["payload_B"] = t.payload
    t["wall_s"] = t.ack_ns / 1e9
    t["pause_s"] = t.pause_ns / 1e9
    t["logical_B"] = t.logical
    t["pair"] = t.pair_id
    return t[
        [
            "case",
            "family",
            "subset",
            "pair",
            "arm",
            "N",
            "M",
            "final_K",
            "H",
            "D",
            "pre",
            "bop",
            "payload_B",
            "wall_s",
            "pause_s",
            "logical_B",
        ]
    ]


def main():
    assert __debug__
    df, tr = records()
    save("trials", df)
    save("points", tr)
    save("c25", historical())
    print(len(df), "arms", len(tr), "cuts")


if __name__ == "__main__":
    main()
