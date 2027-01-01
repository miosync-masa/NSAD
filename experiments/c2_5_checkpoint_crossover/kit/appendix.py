"""Extra plots for trajectories and tail-cost controls. Called by augment.py."""

import statistics as st
from collections import defaultdict
from report import table, chart, fmt, sec, fms, winner, ds, mib, ci


def appendix(Y, U, X, E, S):
    output = ["<h2>08　逆転と端数を読み分ける</h2>"]
    sampled = [
        r
        for r in E
        if r["metric"] == "cum" and r["arm"] == "A2" and r["group"] in ("confI", "gapI")
    ]
    for metric in ("cum", "interval"):
        lines = defaultdict(list)
        for z in sampled:
            for r in X:
                if (
                    r["case"] == z["case"]
                    and r["group"] == z["group"]
                    and r["arm"] == "A2"
                    and r["metric"] == metric
                ):
                    lines[f"{r['bop']:,}"].append((r["K"], r["d_s"]))
        output.append(
            chart(
                "確認群の" + ("累積差" if metric == "cum" else "区間差"),
                "全件新規。各方式10組のペア差の中央値。NとKが同時に増加。端数も図に含む。各点の区間はestimates.csv。",
                lines,
                "位置 p = K",
                "Δ 秒",
                True,
            )
        )
    lines = defaultdict(list)
    for r in X:
        if (
            r["group"] == "confI"
            and r["bop"] == 2048
            and r["metric"] == "cum"
            and r["arm"] == "A2"
        ):
            for k, v in [("中央値", "d_s"), ("点別下限", "lo"), ("点別上限", "hi")]:
                lines[k].append((r["K"], r[v]))
    output.append(
        chart(
            "49回確定の累積差と区間",
            "保存点間の比較は同じ走行の途中経過。点ごとの上下限を同時信頼帯として使わない。",
            lines,
            "位置 p = K",
            "Δ 秒",
            True,
        )
    )
    lines = defaultdict(list)
    for r in E:
        if (
            r["n"] == 100000
            and r["arm"] == "A2"
            and r["metric"] == "cum"
            and r["count"] >= 10
            and r["bop"] in (1024, 2048)
        ):
            lines[f"{r['bop']:,}"].append((r["final_K"], r["d_s"]))
    output.append(
        chart(
            "入力を10万行に揃えた場合",
            "K種類を先に出し、その後は再利用。各点が独立した終端。線は測定点を結ぶだけで補間による交点は採用しない。",
            lines,
            "最終K（N固定）",
            "Δ 秒",
            True,
        )
    )
    order = sorted(
        [r for r in E if r["metric"] == "cum" and r["group"] == "slab"],
        key=lambda r: (r["bop"], r["final_K"], r["arm"]),
    )
    output.append(
        "<h3>共通入力の追加費用</h3><p>K種類を事前に蓄え、その後、最初の1,000タグの循環列を8,192行だけ測定した。履歴区間も同じ上限で確定する。既存の受領件数もKによって異なる。探索3組。</p>"
    )
    output.append(
        table(
            "事前K|間隔|追加の確定数|比較|追加Δ秒|比|B勝数",
            [
                [
                    f"{x['final_K']:,}",
                    x["bop"],
                    x["commits"],
                    x["arm"] + "−B",
                    ds(x["d_s"]),
                    fmt(x["ratio"], 3),
                    x["B_wins"],
                ]
                for x in order
            ],
        )
    )
    output.append(
        "<h3>独立した終端と長い系列の途中</h3><p>同じpでも実行順、CPU負荷、事前に保持する入力行数などは異なる。判定の不一致を表示し、どちらか一方で上書きしない。</p>"
    )
    pairs = []
    for e in sorted(E, key=lambda r: (r["bop"], r["n"])):
        if (
            e["group"] not in ("confN", "gapN")
            or e["metric"] != "cum"
            or e["arm"] != "A2"
        ):
            continue
        rows = [
            t
            for t in X
            if t["group"] in ("confI", "gapI")
            and t["p"] == e["p"]
            and t["bop"] == e["bop"]
            and t["arm"] == "A2"
            and t["metric"] == "cum"
        ]
        t = rows[0] if rows else None
        pairs.append(
            [
                e["bop"],
                e["p"],
                ds(e["d_s"]),
                ci(e),
                winner(e),
                ds(t["d_s"]) if t else "—",
                ci(t) if t else "—",
                winner(t) if t else "—",
            ]
        )
    output.append(
        table("間隔|位置|独立終端 Δ秒|終端95%|判定|途中 Δ秒|途中95%|判定", pairs)
    )
    major = sorted(
        [
            r
            for r in E
            if r["n"] >= 1000000 and r["metric"] == "cum" and r["arm"] == "A2"
        ],
        key=lambda r: (r["n"], r["bop"], r["final_K"]),
    )

    def med(x, arm):
        return next(
            a
            for a in U
            if a["group"] == x["group"] and a["case"] == x["case"] and a["arm"] == arm
        )

    output.append("<h3>100万・300万行の代表点</h3>")
    output.append(
        table(
            "N|K|間隔|回数|A2 秒|B 秒|組Δ秒|比|B勝 / 組|A2 停止計秒|B 停止計秒|方向",
            [
                [
                    f"{r['n']:,}",
                    f"{r['final_K']:,}",
                    r["bop"],
                    r["commits"],
                    sec(med(r, "A2")["ack_ns"]),
                    sec(med(r, "B")["ack_ns"]),
                    ds(r["d_s"]),
                    fmt(r["ratio"], 3),
                    f"{r['B_wins']} / {r['count']}",
                    sec(med(r, "A2")["pause_ns"]),
                    sec(med(r, "B")["pause_ns"]),
                    winner(r),
                ]
                for r in major
            ],
        )
    )
    output.append(
        "<p>100万・300万行は代表点での探索。3組の符号で逆転の両端を認定しない。事前に保持する入力のメモリがNに比例するため、異なるNのRSS差を履歴辞書の勾配には使わない。</p>"
    )
    slopes = []
    for hi in major:
        if hi["final_K"] == 1:
            continue
        for lo in major:
            if hi["n"] == lo["n"] and lo["bop"] == hi["bop"] and lo["final_K"] == 1:
                for arm in ("A2", "B"):
                    l, h = med(lo, arm), med(hi, arm)
                    for col in ("rss_current", "rss_peak", "rss_summary"):
                        if h[col] is None or l[col] is None:
                            continue
                        diff = (h[col] - l[col]) / (hi["n"] - 1)
                        slopes.append(
                            [
                                f"{hi['n']:,}",
                                hi["bop"],
                                arm,
                                col,
                                mib(l[col]),
                                mib(h[col]),
                                fmt(diff),
                                fmt(diff * 100000 / 1048576),
                            ]
                        )
    output.append(table("N|間隔|方式|RSS|K=1 MiB|K=N MiB|B/種類|MiB/10万種類", slopes))
    if major:
        output.append("<h3>OS観測と論理量の差</h3>")
        output.append(
            table(
                "N|K|間隔|方式|論理 MiB|OS / ACK MiB|OS / 終了 MiB|保存本体 MiB|WAL MiB|回収後 MiB|復元 ms|全件 ms",
                [
                    [
                        f"{x['n']:,}",
                        f"{x['final_K']:,}",
                        x["bop"],
                        arm,
                        mib(z["logical_bytes"]),
                        mib(z["os_write_B"]),
                        mib(z["os_write_close_B"]),
                        mib(z["file_B"]),
                        mib(z["wal_B"]),
                        mib(z["needed_closed_B"]),
                        fms(z["restart_ns"]),
                        fms(z["summary_ns"]),
                    ]
                    for x in major
                    for arm in ("A2", "B")
                    for z in [med(x, arm)]
                ],
            )
        )
    return "".join(output)
