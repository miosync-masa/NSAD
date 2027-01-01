"""Extra data products for the Linux report; compute after results.py and before report.py."""

import sys, csv, json, statistics as stat
from collections import defaultdict
from pathlib import Path
from results import write
from report import (
    root as d,
    table,
    chart,
    read,
    fmt,
    ds,
    sec,
    fms,
    mib,
    period,
    winner,
    label,
    ci,
)

M = stat.median
E = read("endpoints")
U = read("medians")
X = read("estimates")
Y = read("trials")
C = read("points")
P = read("pairs")
env = json.loads((d / "environment.json").read_text())
pre = json.loads((d / "pre.json").read_text())
out = json.loads((d / "decision.json").read_text())
full = (
    json.loads((d / "fullcheck.json").read_text())
    if (d / "fullcheck.json").exists()
    else None
)
if full:
    assert full["pass"]
if not pre["pass"]:
    raise ValueError("precheck")


def I(t):
    return (
        min(t["bop"], 2048)
        if t["cap"] == "bounded" and t["final_K"] >= 2048
        else t["bop"]
    )


def s(x):
    return f"{x:,}"


def pack(seq):
    return "、".join(map(s, seq)) or "—"


def pick(arr):
    return max(arr, key=lambda x: x["count"])


def main100(row):
    return (
        row["kind"] == "tag"
        and not row["pre"]
        and row["n"] == 100000
        and row["group"] != "detail"
    )


def mrow(group, case, arm):
    return next(x for x in U if (x["group"], x["case"], x["arm"]) == (group, case, arm))


def nm(r):
    return label(r) + "/" + r["arm"]


def datafile(n):
    return d / (n + ".csv")


controls = [
    dict(case="首回不一致", **{k: pre[k] for k in ("pass", "first_difference")})
]
err = dict(
    preflight=pre["first_difference"],
    comprehensive=(full["first_difference"] if full else "not run"),
    arms_with_mismatch=[r["pair_id"] for r in Y if r["first_difference"]],
    not_run_or_unpaired=out["unpaired"],
)
(d / "first_difference.json").write_text(json.dumps(err, indent=1))
write(d, "faults", pre["faults"])
# Printed and machine-readable finite differences on the fixed-N screens
slopes = []
for i in [1024, 2048]:
    for arm in ["A1", "A2", "B"]:
        u = [
            t
            for t in U
            if main100(t)
            and I(t) == i
            and t["arm"] == arm
            and t["group"] in {"base", "sweep", "grid"}
        ]
        if not u:
            continue
        l = max(u, key=lambda t: -t["final_K"])
        h = max(u, key=lambda t: t["final_K"])
        for k in (
            "rss_current",
            "rss_initial",
            "rss_growth_B",
            "rss_peak",
            "rss_summary",
            "peak_summary",
        ):
            if l[k] is None or h[k] is None or l["final_K"] == h["final_K"]:
                continue
            slope = (h[k] - l[k]) / (h["final_K"] - l["final_K"])
            slopes.append(
                dict(
                    interval=i,
                    arm=arm,
                    N=100000,
                    from_K=l["final_K"],
                    to_K=h["final_K"],
                    metric=k,
                    low_B=l[k],
                    high_B=h[k],
                    B_per_K=slope,
                    MiB_per_100k=slope * 100000 / 2**20,
                )
            )
write(d, "rss_slope", slopes)
# Pair-level metrics including close and full-requirement queries
by = defaultdict(list)
for r in C:
    by[(r["pair_id"], r["arm"])].append(r)
extras = []
for y in Y:
    cp = by[y["pair_id"], y["arm"]]
    if not cp:
        continue
    assert (
        sum(c["container_B"] + c["payload_B"] for c in cp) == y["logical_bytes"]
        or y["arm"] == "B"
    )
    extras.append(
        dict(
            pair_id=y["pair_id"],
            arm=y["arm"],
            avg_ack_batch_ns=M(c["interval_ns"] for c in cp),
            max_ack_batch_ns=max(c["interval_ns"] for c in cp),
            end_outer_B=cp[-1]["container_B"],
            pack_total_ns=sum(c["pack_overhead_ns"] for c in cp),
            total_outer_B=sum(c["container_B"] for c in cp),
        )
    )
write(d, "ack_costs", extras)


# Lookup for the trial timing breakdown
def values(r, f):
    return [
        v[f]
        for v in extras
        if v["pair_id"].rsplit("/", 1)[0] == label(r) and v["arm"] == r["arm"]
    ]


def groups(x):
    if x["group"] == "detail" or x["kind"] != "tag" or x["pre"]:
        return
    if x["n"] == 100000:
        yield "K@" + str(I(x)), x["final_K"]
        if x["final_K"] == 100000:
            yield "interval@100000", I(x)
    if x["n"] == x["final_K"] and x["count"] >= 10:
        yield "independent_stop@" + str(I(x)), x["n"]


seqs = defaultdict(list)
for x in E:
    for axis, t in groups(x):
        seqs[
            (axis, x["arm"], x["metric"], "confirm" if x["count"] >= 10 else "screen")
        ].append((t, x))
for x in X:
    if main100(x) and x["final_K"] == 100000:
        seqs[
            (
                "trace@" + label(x),
                x["arm"],
                x["metric"],
                "confirm" if x["count"] >= 10 else "screen",
            )
        ].append((x["p"], x))
brackets = []
signed = []
regions = []
for (axis, arm, metric, stage), seq in seqs.items():
    last = lastsign = None
    seq.sort(key=lambda q: q[0])
    for j, (v, x) in enumerate(seq):

        def join(last, v=v, x=x):
            t, u = last
            return dict(
                axis=axis,
                arm=arm,
                metric=metric,
                stage=stage,
                left=t,
                right=v,
                left_run=label(u),
                right_run=label(x),
                ratio_endpoints=v / t,
                d_left=u["d_s"],
                d_right=x["d_s"],
                left_result=u["decision"],
                right_result=x["decision"],
                middle=",".join(str(t1) for t1, _ in seq if t < t1 < v),
            )

        if lastsign and lastsign[1]["d_s"] * x["d_s"] < 0:
            signed.append(join(lastsign))
        lastsign = v, x
        if x["decision"] in ("v2", "B"):
            if last and x["decision"] != last[1]["decision"]:
                brackets.append(join(last))
            last = v, x
        if j == 0 or seq[j - 1][1]["decision"] != x["decision"]:
            regions.append(
                dict(
                    axis=axis,
                    arm=arm,
                    metric=metric,
                    stage=stage,
                    status=x["decision"],
                    first=v,
                    last=v,
                    points=1,
                )
            )
        else:
            regions[-1]["last"] = v
            regions[-1]["points"] += 1
write(d, "verified_brackets", brackets)
write(d, "median_sign_flips", signed)
write(d, "observed_regions", regions)
out["brackets"] = brackets
out["interval_rule"] = (
    "Do not interpolate. Ranges consist of observed endpoints only, with unresolved interior points explicitly listed. Rechecking on a separate terminal run is distinct from a prefix."
)
out["correctness"] = err
out["eligible"] = (
    "single writer, process interruption, acknowledged receipt ranges only; no power-loss or concurrent-writer claims"
)
out["smaller_payload_not_total"] = True
out["controls"] = {
    "byte_boundary": pre["a_cat"],
    "crashes": len(pre["faults"]),
    "raw_diagnostic_blobs": pre["raw_vs_restored"],
    "large_checkpoints": [len(r["cuts"]) for r in full["cases"]] if full else None,
}
out["readme"] = "METHODS.md, RUNS.md"
(d / "decision.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
intro = []
app = []
heading = "OS・入力系列|N|実効保存間隔・回数|原版優位のK|未確定範囲|C2優位のK|累積／区間|比較契約"
rows = []
for i in [2048, 1024, 256, 3072, 4096, 5120, 6400, 8192, 100000]:
    for metric in ["cum", "interval"]:
        block = [
            x
            for x in E
            if main100(x) and I(x) == i and x["arm"] == "A2" and x["metric"] == metric
        ]
        if not block:
            continue
        candidates = {
            k: pick([x for x in block if x["final_K"] == k])
            for k in sorted(set(x["final_K"] for x in block))
        }

        def ks(*dec):
            return pack(k for k, t in candidates.items() if t["decision"] in dec)

        count = block[0]["commits"]
        if metric == "interval" and i not in (1024, 2048):
            continue
        rows.append(
            [
                "Linux・" + ("初出→循環" if len(candidates) > 1 else "全件新規"),
                "100,000",
                ("終端" if i == 100000 else s(i))
                + ("*" if i > 2048 else "")
                + " ／ "
                + s(count),
                ks("v2"),
                ks("UNRESOLVED", "SCREEN"),
                ks("B"),
                "累積" if metric == "cum" else "最終区間",
                "A2 対 B",
            ]
        )
intro.append(table(heading, rows))
intro.append(
    "<p>表のKは実測点の列挙。点の間は未測定。3組の探索だけの点も未確定欄に置いた。左の原版は再開位置と全受領をv2に封入して同期するA2。Bは変更キーをSQLite WALに確定する。* は上限拡張。末尾は端数を含む。</p>"
)


def readable(z):
    if z.startswith("trace@"):
        return "途中 " + z.split("@")[1]
    if z.startswith("K@"):
        return "10万行・K可変 間隔" + z[2:]
    if z.startswith("independent"):
        return "独立終端 N=K 間隔" + z.split("@")[-1]
    return "10万種類・間隔可変"


def signs(x):
    return "B" if x == "B" else "A2"


bmain = [x for x in brackets if x["arm"] == "A2"]
intro.append("<h3>反対の優位を確認した実測点</h3>")
intro.append(
    table(
        "対象|種類|左端|右端|短かった方式|上端/下端|間の未確定点数",
        [
            [
                readable(x["axis"]),
                "累積" if x["metric"] == "cum" else "区間",
                s(x["left"]),
                s(x["right"]),
                signs(x["left_result"]) + " → " + signs(x["right_result"]),
                fmt(x["ratio_endpoints"], 3),
                len(x["middle"].split(",")) if x["middle"] else 0,
            ]
            for x in bmain
        ],
    )
)
intro.append(
    "<p>途中と独立終端は別の比較。両端はそれぞれ10組以上の点別区間で符号が確定した最寄りの点。交点の一意性や、途中の未測定区間全体の優劣は判定しない。表にない系列は、両側の優位を確認できていない。</p>"
)
for each in ["interpretation", "budgets"]:
    path = d / (each + ".html")
    if path.exists():
        (intro if each == "interpretation" else app).append(path.read_text())
(d / "opening.html").write_text("".join(intro))

app.append("<h2>06　予算の読み方</h2>")
app.append(
    "<p>保存停止は確定を呼んでいる長さ。区間最大は連続入力で、直前の確定から次の確定までの時間。外部からの行到着が遅い場合や入力停止時の待ち時間上限を保証しない。復旧には状態を読むほかに未確定分を再生する。稼働中の再生元の保持も必要。</p>"
)
display = [
    r
    for r in U
    if r["arm"] in ("A2", "B")
    and r["group"] not in ("detail", "slab", "confN")
    and (r["n"] != 100000 or r["final_K"] in (1, 100000) or r["pairs"] >= 10)
]
app.append(
    table(
        "試行・方式|初期 ms|区間中央値 ms|区間最大 ms|終了 ms|復元 ms|全件 ms|次判定¹ ms|ACK直後 MiB|終了後 MiB",
        [
            [
                nm(r),
                fms(r["init_ns"]),
                fms(M(values(r, "avg_ack_batch_ns"))),
                fms(max(values(r, "max_ack_batch_ns"))),
                fms(r["close_ns"]),
                fms(r["restart_ns"]),
                fms(r["summary_ns"]),
                fms(r["first_ns"]),
                mib(r["needed_before_close_B"]),
                mib(r["needed_closed_B"]),
            ]
            for r in display
        ],
    )
)
app.append(
    "<small>¹ 復元・全件照会の後のIDLE。下の詳細走行では復元直後にも測定。容量は共通外部モデルと再生成可能なshmを除く。DB本体だけでは回収前の復元に不足する。A2置換中は新旧2ファイルを一時的に要する。</small>"
)
app.append("<h3>メモリ勾配　同一NにおけるK=1と10万の端点差</h3>")
app.append(
    table(
        "間隔|方式|指標|K=1 MiB|10万 MiB|B/種類|MiB/10万種類",
        [
            [
                s(r["interval"]),
                r["arm"],
                r["metric"],
                mib(r["low_B"]),
                mib(r["high_B"]),
                fmt(r["B_per_K"]),
                fmt(r["MiB_per_100k"]),
            ]
            for r in slopes
            if r["metric"] in ("rss_current", "rss_growth_B", "rss_peak", "rss_summary")
        ],
    )
)
app.append(
    "<p>各端点3組の中央値の有限差。現在値と最大値の採取方法・ページ単位が異なり、わずかな逆転もある。rss_growth_Bは各走行の処理後−開始前で、事前入力と計画の影響を弱める。負の傾きは確保済み領域の再利用やばらつきでも生じる。メモリの漸近上限として用いない。</p>"
)
app.append("<h3>容器と受領記録</h3>")
app.append(
    table(
        "A2|最終追加 B|累積追加 B|封入計 ms|v2最終 B|最終Bの動的状態 B",
        [
            [
                label(r),
                int(M(values(r, "end_outer_B"))),
                int(M(values(r, "total_outer_B"))),
                fms(M(values(r, "pack_total_ns"))),
                int(r["payload_B"]),
                int(mrow(r["group"], r["case"], "B")["payload_B"]),
            ]
            for r in display
            if r["arm"] == "A2"
        ],
    )
)
app.append(
    "<p>外側追加は105 B＋80 B×その時点までの取引数。封入計は追加ヘッダ・状態と受領の封印時間を含む。毎操作の入力照合、実際の書込み、同期は別。受領は同一範囲で両者とも保存する。時間が異なるのは同期だけの効果とはいえない。</p>"
)
if datafile("timing_detail").exists():
    app.append("<h3>主集計外の詳細走行　10万種類・49回</h3>")
    detail = read("timing_detail")
    app.append(
        table(
            "試行|合計 s|演算 s|通常残 s|抽出 s|直列化 s|封入 ms|書込 ms|ファイル同期 ms|置換 ms|親同期 ms|確定残 s|通常 MiB|確定内 MiB|直後判定 ms",
            [
                [
                    r["id"] + " " + r["arm"],
                    sec(r["wall_ns"]),
                    sec(r["engine_ns"]),
                    sec(r["other_outside_save_ns"]),
                    sec(r["state_ns"]) if r["state_ns"] else "—",
                    sec(r["serialize_ns"]) if r["serialize_ns"] else "—",
                    fms(r["wrapper_ns"]),
                    fms(r["file_ns"]),
                    fms(r["sync_ns"]),
                    fms(r["replace_ns"]),
                    fms(r["dir_ns"]),
                    sec(r["unseparated_save_ns"]),
                    mib(r["normal_B"]),
                    mib(r["commit_B"]),
                    fms(r["direct_first_ns"]),
                ]
                for r in detail
            ],
        )
    )
    app.append(
        "<p>通常残には入力の符号化・再送用ハッシュ・C2の事前予約・ループと計測コストが入る。確定残にはA1の公開保存全体、BのSQL処理・同期等を含む。RSSは内部標本の最大値。A1の確定内は未採取。全行計時は呼出しを増やすため、主比較から除外。集計ファイルの未分離欄での0は配賦なしを表す。</p>"
    )
if full:
    app.append("<h2>07　正しさと保存表現</h2>")
    app.append(
        "<p>事前の小系列に加え、計時と切り離して全件新規と混在を全操作比較した。各保存点で旧APIの保存物とA2から取り出したv2をバイト照合し、再開後に全タグ・HOLD・残りの復号状態と直後の支持済みIDLEを照合した。初回の意味差は未検出。大規模走行の全途中状態まで同じ検査を広げていない。</p>"
    )
    app.append(
        table(
            "別照合|全操作|保存点|最後の位置|結果",
            [
                [
                    r["settings"]["kind"],
                    r["ops"],
                    len(r["cuts"]),
                    r["positions"][-1],
                    r["pass"],
                ]
                for r in full["cases"]
            ],
        )
    )
app.append(
    table(
        "方式|SIGKILL位置|期待p|実測p|再生後p|猫回数",
        [
            [
                r["arm"],
                r["point"],
                r["expect_p"],
                r["actual_p"],
                r["final"],
                r["cat_count"],
            ]
            for r in pre["faults"]
        ],
    )
)
app.append(
    "<p>beforeはA2の置換直前、stateはBの取引中。before_ackは確定後ACK前。確定済みの同一再送を照会し、内容違いと再適用を拒否。26 B境界は (確定位置, 消費数) = (1,1), (2,2)。ACK後の外部配送や物理電源断は範囲外。</p>"
)
app.append(
    table(
        "初回IDLE後のdiag_ring|バイト数|保存表現SHA先頭|復号値SHA先頭",
        [
            [x, r[0], r[1][:24], r[2][:24]]
            for x, r in zip(("連続", "初期v2経由"), pre["raw_vs_restored"])
        ],
    )
)
app.append(
    "<p>保存済みv2の内容改変は拒否。復元を挟んだ後の再直列化ではdtypeの参照共有による表現差を許容し、保存物そのものの検査と混同しない。原版 engine.py 2527–2581 / 2596–2617、A2 outer.py の encode・extract・confirm、C2 adapter.py 193–231 / 299–315 / 367以降。入力再送には再直列化した状態を使わない。</p>"
)
from appendix import appendix

app.append(appendix(Y, U, X, E, slopes))
(d / "commentary.html").write_text("".join(app))
out["measurement_scope"] = {
    "fixed_rows": 100000,
    "cumulative_threshold_inference": "brackets use opposite pointwise signs only; no single monotone threshold inferred",
    "exploratory_pairs": 3,
    "confirmation_pairs": [10, 20],
    "prior_C2_or_C1_included": False,
    "unmeasured": [
        {
            "n": 3000000,
            "K": 3000000,
            "spacing": 2048,
            "reason": "representative 8192 only; cumulative write burden, not ENOSPC",
        },
        {
            "os": "Darwin",
            "reason": "no Mac/APFS in this environment; smoke path tested on Linux only",
        },
        {"n_min": 1000000, "arms": ["A0", "A1"], "reason": "primary A2/B first"},
    ],
    "crash_scope": "single writer, process interruption, simulated streams, no power-loss tests",
    "hardware": "data/provenance.json",
    "positions": "planned and observed SHA-256; series in points.csv",
    "tail_positions": "last partial group committed once, no implicit flush op",
    "prefix_acceptance": "per-operation comparison in pre.json + fullcheck.json only; all timings checked for schedule, hash, total, cardinality, restart",
    "release": "not adopted; no default changed",
}
out["file_counts"] = {
    "trials": len(Y),
    "observed_save_points": len(C),
    "paired_trajectories": len({y["pair_id"] for y in Y}),
    "case_sets": len({(r["group"], r["case"]) for r in Y}),
}
(d / "decision.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
