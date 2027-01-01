"""From original per-arm JSON only. No engine imports. Bootstrap whole paired trajectories."""

import json, csv, statistics, sys, hashlib, os, collections
from pathlib import Path
import numpy as np

M = statistics.median
SEED = 762501
B = 10000


def read(p):
    return json.loads(p.read_text())


def write(d, name, rows):
    if not rows:
        return
    with (d / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(
            f, list(dict.fromkeys(k for row in rows for k in row)), lineterminator="\n"
        )
        w.writeheader()
        w.writerows(rows)


def intervals(x, idx):
    if idx is None:
        return [(None, None)] * x.shape[1]
    ret = []
    for j in range(0, x.shape[1], 12):
        sims = np.median(x[:, j : j + 12][idx], axis=1)
        ret.extend(np.quantile(sims, [0.025, 0.975], axis=0).T.tolist())
    return ret


def classify(lo, hi):
    if lo is None:
        return "SCREEN"
    if lo > 0:
        return "B"
    if hi < 0:
        return "v2"
    return "UNRESOLVED"


def fit(d):
    pre = read(d / "pre.json")
    if not pre.get("pass"):
        raise ValueError(pre)
    env = read(d / "environment.json")
    arms = []
    cuts = []
    pairs = []
    desc = []
    medians = []
    details = []
    flips = []
    exclusions = []
    for g in sorted(d.iterdir()):
        if not (g / "order.txt").exists():
            continue
        jobs = read(g / "order.txt")
        series = collections.defaultdict(dict)
        for conf, r, order in jobs:
            case = conf["case"]
            pid = f"{g.name}/{case}/{r:02d}"
            if any(
                not (g / (case + f"-{r:02d}-" + a + ".json")).is_file() for a in order
            ):
                exclusions.append(pid)
                continue
            for i, a in enumerate(order):
                t = read(g / (case + f"-{r:02d}-" + a + ".json"))
                assert (
                    all(t[k] == v for k, v in conf.items())
                    and t["model"] == env["model"]["composite_sha256"]
                )
                assert (t["arm"], t["trial"], t["order"]) == (a, r, i + 1)
                assert t["first_difference"] is None and (
                    t["arm"] == "A0" or t["actual_sha"] == t["cuts_sha"]
                )
                cp = t.pop("series")
                assert len(cp) == t["commits"] and (
                    not cp or cp[-1]["elapsed_ns"] == t["ack_ns"]
                )
                assert sum(x["pause_ns"] for x in cp) == t["pause_ns"]
                diag = t.pop("detail_ns")
                if diag:
                    inv = diag.get("invoke", 0)
                    state = diag.get("state", 0)
                    pack = (diag.get("body_incl_state", state) - state) + diag.get(
                        "v2_pack", 0
                    )
                    external = sum(
                        diag.get(k, 0)
                        for k in ("outer", "write", "sync_file", "replace", "sync_dir")
                    )
                    details.append(
                        dict(
                            id=pid,
                            arm=a,
                            normal_B=diag.get("normal_resident_B"),
                            commit_B=diag.get("commit_resident_B"),
                            direct_first_ns=diag.get("direct_first_ns"),
                            wall_ns=t["ack_ns"],
                            engine_ns=inv,
                            other_outside_save_ns=t["ack_ns"] - t["pause_ns"] - inv,
                            state_ns=state,
                            serialize_ns=pack,
                            wrapper_ns=diag.get("outer"),
                            file_ns=diag.get("write"),
                            sync_ns=diag.get("sync_file"),
                            replace_ns=diag.get("replace"),
                            dir_ns=diag.get("sync_dir"),
                            unseparated_save_ns=t["pause_ns"] - pack - state - external,
                        )
                    )
                t = dict(pair_id=pid, group=g.name, **t)
                arms.append(t)
                for m, z in enumerate(cp, 1):
                    cuts.append(dict(pair_id=pid, arm=a, cut=m, **z))
                series[case].setdefault(r, {})[a] = (t, cp)
        for case, runs in series.items():
            groups = list(runs.values())
            n = len(groups)
            first = groups[0]["B"][0]
            meta = {
                k: first[k]
                for k in [
                    "group",
                    "case",
                    "n",
                    "k",
                    "pre",
                    "bop",
                    "cap",
                    "kind",
                    "ops",
                    "commits",
                    "final_K",
                ]
            }
            for z in groups:
                for k in ["input_sha", "cuts_sha", "final_K", "holds", "model", "cpu"]:
                    assert len({it[0][k] for it in z.values()}) == 1, k
            for a in groups[0]:
                group = [z[a][0] for z in groups]
                item = dict(**meta, arm=a, pairs=n)
                for k, v in group[0].items():
                    if (
                        k not in meta
                        and k not in ["trial", "clock_ns", "cpu", "order", "detail"]
                        and (v is None or type(v) in (int, float))
                    ):
                        item[k] = M(x[k] for x in group) if v is not None else None
                item["operation_only_ns"] = M(
                    y["ack_ns"] - y["pause_ns"] for y in group
                )
                item["rss_growth_B"] = (
                    M(y["rss_current"] - y["rss_initial"] for y in group)
                    if group[0]["rss_current"]
                    else None
                )
                item["worst_pause_ns"] = (
                    max(y["max_ns"] for y in group) if group[0]["max_ns"] else None
                )
                medians.append(item)
            rng = np.random.default_rng(SEED)
            idx = (
                rng.integers(n, size=(B, n))
                if n >= 10 and not first["detail"]
                else None
            )
            for a in ["A2", "A1"]:
                if a not in groups[0]:
                    continue
                bycut = []
                for z in groups:
                    x, u = z[a]
                    y, v = z["B"]
                    row = []
                    for j, (l, r) in enumerate(zip(u, v, strict=True), 1):
                        assert all(
                            l[k] == r[k] for k in ["p", "K", "changed_keys", "delta_B"]
                        )
                        line = dict(
                            pair_id=y["pair_id"],
                            arm=a,
                            cut=j,
                            p=r["p"],
                            K=r["K"],
                            cum_d_s=(l["elapsed_ns"] - r["elapsed_ns"]) / 1e9,
                            cum_R=l["elapsed_ns"] / r["elapsed_ns"],
                            inc_d_s=(l["interval_ns"] - r["interval_ns"]) / 1e9,
                            inc_R=l["interval_ns"] / r["interval_ns"],
                            close_d_s=(x["elapsed_close_ns"] - y["elapsed_close_ns"])
                            / 1e9
                            if j == len(u)
                            else None,
                        )
                        pairs.append(line)
                        row.append(line)
                    bycut.append(row)
                for metric, key, ratio in [
                    ("cum", "cum_d_s", "cum_R"),
                    ("interval", "inc_d_s", "inc_R"),
                ]:
                    x = np.array([[q[key] for q in w] for w in bycut])
                    rr = np.array([[q[ratio] for q in w] for w in bycut])
                    bounds = intervals(x, idx)
                    r_bounds = intervals(rr, idx)
                    last = None
                    for j, col in enumerate(x.T):
                        y = bycut[0][j]
                        lo, hi = bounds[j]
                        rl, rh = r_bounds[j]
                        val = float(np.median(col))
                        item = dict(
                            **meta,
                            arm=a,
                            metric=metric,
                            count=n,
                            cut=j + 1,
                            p=y["p"],
                            K=y["K"],
                            d_s=val,
                            ratio=float(np.median(rr[:, j])),
                            B_wins=int(sum(col > 0)),
                            v2_wins=int(sum(col < 0)),
                            lo=lo,
                            hi=hi,
                            ratio_lo=rl,
                            ratio_hi=rh,
                            decision=classify(lo, hi),
                        )
                        desc.append(item)
                        if last and np.sign(last["d_s"]) != np.sign(val):
                            flips.append(
                                dict(
                                    group=g.name,
                                    case=case,
                                    arm=a,
                                    metric=metric,
                                    count=n,
                                    p0=last["p"],
                                    p1=y["p"],
                                    K0=last["K"],
                                    K1=y["K"],
                                    d0=last["d_s"],
                                    d1=val,
                                    code0=last["decision"],
                                    code1=item["decision"],
                                )
                            )
                        last = item
    for name, rows in [
        ("trials", arms),
        ("points", cuts),
        ("pairs", pairs),
        ("estimates", desc),
        ("medians", medians),
        ("timing_detail", details),
        ("crossings", flips),
    ]:
        write(d, name, rows)
    final = [x for x in desc if x["commits"] == x["cut"]]
    write(d, "endpoints", final)
    result = dict(
        source=env["source"],
        seed=SEED,
        bootstrap_pairs=B,
        method="pointwise percentile bootstrap of whole paired runs, no within-run replication",
        interpretation="positive A-B favours B. Only A2 vs B shares recovery contract. No release.",
        precheck=pre["pass"],
        first_difference=pre["first_difference"],
        unpaired=exclusions,
        arm_count=len(arms),
        cut_count=len(cuts),
        sign_change_count=len(flips),
        endpoints=final,
    )
    (d / "decision.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
    print(
        len(arms),
        "arms",
        len(cuts),
        "checkpoints",
        len(flips),
        "crossings",
        len(exclusions),
        "incomplete pairs",
    )


if __name__ == "__main__":
    fit(Path(sys.argv[1]))
