"""Standalone reader for the CSV evidence. Pure Python, no CDN."""

import csv, math, sys, statistics, html, json
from pathlib import Path
from collections import defaultdict

root = Path(sys.argv[1])


def table(head, rows, cls=""):
    rows = list(rows)
    if not rows:
        return "<p>未測定</p>"
    return (
        '<div class="flow"><table class="'
        + cls
        + '"><thead><tr>'
        + "".join("<th>" + html.escape(str(a)) + "</th>" for a in head.split("|"))
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>"
            + "".join("<td>" + html.escape(str(x)) + "</td>" for x in row)
            + "</tr>"
            for row in rows
        )
        + "</tbody></table></div>"
    )


def read(name):
    def parse(i):
        if i in ("", "None"):
            return None
        for method in (int, float):
            try:
                return method(i)
            except ValueError:
                pass
        return i

    with (root / (name + ".csv")).open() as f:
        return [{k: parse(v) for k, v in row.items()} for row in csv.DictReader(f)]


def fmt(v, n=2, scale=1):
    return "—" if v == None else f"{v / scale:,.{n}f}"


def fms(v):
    return fmt(v, 2, 1e6)


def sec(v):
    return fmt(v, 3, 1e9)


def mib(v):
    return fmt(v, 2, 1048576)


def ds(v):
    return "—" if v is None else f"{v:+.4f}"


def ci(r):
    return "未確認" if r["lo"] == None else ds(r["lo"]) + " ～ " + ds(r["hi"])


def key(r):
    return (r["group"], r["case"])


def label(r):
    return "/".join(key(r))


def winner(r):
    w = r["decision"]
    if w == "SCREEN":
        return "探索 " + ("B" if r["d_s"] > 0 else r["arm"] if r["d_s"] < 0 else "同値")
    if w == "v2":
        return r["arm"]
    return "未確定" if w == "UNRESOLVED" else "B"


def period(r):
    return (
        str(min(2048, r["bop"]) if r["final_K"] >= 2048 else r["bop"])
        if r["cap"] == "bounded"
        else ("終端" if r["bop"] == r["n"] else str(r["bop"])) + "*"
    )


def chart(title, sub, lines, xunit, yunit, zero=False):
    pts = [xy for v in lines.values() for xy in v if None not in xy]
    if not pts:
        return ""
    xs, ys = zip(*pts)
    x0, x1 = min(xs), max(xs)
    if x1 == x0:
        x0 = 0
    low = min(ys)
    high = max(ys)
    if zero:
        low = min(0, low)
        high = max(0, high)
    pad = max(1e-6, high - low) * 0.09
    low -= pad
    high += pad
    px = lambda x: 88 + 823 * (x - x0) / max(1, x1 - x0)
    py = lambda v: 294 - 248 * (v - low) / (high - low)
    colors = [
        "#097f79",
        "#ba512d",
        "#47579e",
        "#90639e",
        "#608625",
        "#2b6ca2",
        "#c18700",
    ]
    tmp = [
        "<figure><b>" + title + "</b><p>" + sub + "</p>",
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 348"><text x="10" y="21">'
        + yunit
        + "</text>",
    ]
    for i in range(6):
        y = low + (high - low) * i / 5
        x = x0 + (x1 - x0) * i / 5
        tmp.append(
            f'<path d="M88 {py(y)}H911" stroke="#e3e8ee"/><text x="78" y="{py(y) + 5}" text-anchor="end">{y:,.3f}</text><text x="{px(x)}" y="315" text-anchor="middle">{x:,.0f}</text>'
        )
    if low <= 0 <= high:
        tmp.append(
            f'<path d="M88 {py(0)}H911" stroke="#243d59" stroke-width="1.9" stroke-dasharray="6 3"/>'
        )
    tmp.append('<text x="487" y="342" text-anchor="middle">' + xunit + "</text>")
    legend = []
    for j, (name, seq) in enumerate(lines.items()):
        color = colors[j % len(colors)]
        arr = sorted(xy for xy in seq if None not in xy)
        if not arr:
            continue
        legend.append(f'<span style="color:{color}">● {name}</span>')
        points = " ".join(f"{px(x):.2f},{py(y):.2f}" for x, y in arr)
        tmp.append(
            f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round"/>'
        )
        for x, y in arr:
            tmp.append(
                f'<circle cx="{px(x):.2f}" cy="{py(y):.2f}" r="{1.9 if len(arr) > 70 else 3.5}" fill="{color}"><title>{name}　{x:,} → {y:.6f}</title></circle>'
            )
    return (
        "".join(tmp)
        + '</svg><div class="legend">'
        + " ".join(legend)
        + "</div></figure>"
    )


def card(head, value):
    return "<div><small>" + head + "</small><strong>" + value + "</strong></div>"


def note(s):
    return '<p class="note">' + s + "</p>"


def matrix(items):
    xvals = sorted(set(v["final_K"] for v in items))
    ys = sorted(
        set(v["bop"] if v["cap"] == "raised" else min(v["bop"], 2048) for v in items)
    )
    lines = []
    for y in ys:
        cells = []
        for x in xvals:
            r = [
                v
                for v in items
                if v["final_K"] == x
                and (v["bop"] if v["cap"] == "raised" else min(v["bop"], 2048)) == y
            ]
            if not r:
                cells.append('<td class="na">未測定</td>')
                continue
            z = max(r, key=lambda v: v["count"])
            cls = (
                ("positive" if z["d_s"] > 0 else "negative")
                if z["decision"] != "UNRESOLVED"
                else "na"
            )
            cells.append(
                '<td class="' + cls + '">' + ds(z["d_s"]) + "<br>" + winner(z) + "</td>"
            )
        lines.append(
            "<tr><th>"
            + ("終端*" if y == 100000 else f"{y:,}" + ("*" if y > 2048 else ""))
            + "</th>"
            + "".join(cells)
            + "</tr>"
        )
    return (
        '<div class="flow"><table><tr><th>間隔 ＼ K</th>'
        + "".join("<th>" + f"{x:,}" + "</th>" for x in xvals)
        + "</tr>"
        + "".join(lines)
        + "</table></div>"
    )


start = """<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>NSAD 76　C2.5 保存間隔と逆転点</title><style>
*{box-sizing:border-box}body{font:16px/1.77 system-ui,"Hiragino Kaku Gothic ProN",sans-serif;background:#f2f5f6;color:#172f46;margin:0}main{max-width:1240px;margin:auto;background:white;border-top:8px solid #0c7971;padding:42px 5% 80px}a{color:#02716d}header,small{color:#446476;font-size:13px;letter-spacing:.07em}header{font-weight:800}h1{font-size:clamp(24px,3.4vw,39px);line-height:1.4;margin:14px 0 22px;letter-spacing:-.03em}h2{border-top:1px solid #b9cbd4;color:#165968;padding-top:24px;margin-top:44px;font-size:23px}h3{font-size:19px;margin-top:30px}.note{background:#fff7e9;padding:16px;border-left:4px solid #ba602e}table{min-width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}td,th{padding:10px 11px;vertical-align:top;border-bottom:1px solid #d9e0e6;text-align:right;white-space:nowrap}td:first-child,th:first-child{text-align:left}th{background:#19384d;color:white;font-weight:600}tr:nth-child(even){background:#f3f7fa}.flow{overflow-x:auto;margin:1em 0}.pos,.positive{color:#08665a;background:#dcf1ec}.negative{color:#8d3715;background:#faebe1}.na{background:#f1f2f4;color:#626871}.cards{display:flex;gap:12px;flex-wrap:wrap;margin:18px 0}.cards div{padding:14px 18px;background:#edf5f5;flex:1;min-width:156px}strong{display:block;font-size:24px}figure{margin:20px 0;padding:20px;border:1px solid #dbe5ec;border-radius:8px;break-inside:avoid}figure p,.legend{font-size:14px;color:#41566a}.legend{display:flex;flex-wrap:wrap;gap:15px;font-weight:700}svg{width:100%;height:auto}text{fill:#435668;font-size:14px}summary{color:#006e6a;cursor:pointer;font-weight:bold}code{overflow-wrap:anywhere}details{padding:10px 0}li{margin:9px 0}@media print{body{font-size:10pt}main{padding:0}td,th{font-size:7pt;white-space:normal;padding:4px}th{color:black}.flow{overflow:visible}tr,h2,h3{break-inside:avoid}}
</style><main><header>NSAD　/　ISSUE 76　/　C2.5　　80fe8fa8</header><h1>全件保存と差分保存はどこで逆転するか</h1>"""


def report():
    result = json.loads((root / "decision.json").read_text())
    env = json.loads((root / "environment.json").read_text())
    L = env["system"]
    med = read("medians")
    ep = read("endpoints")
    estimates = read("estimates")
    points = read("points")
    head = [start]
    editorial = root / "opening.html"
    if editorial.exists():
        head.append(editorial.read_text())
    else:
        head.append(
            note("このホストでの再現結果。探索3組の符号と確認試行の判定を区別する。")
        )
    head.append(
        '<div class="cards">'
        + card("OS", L)
        + card("実行数", f"{result['arm_count']:,}")
        + card("保存点", f"{result['cut_count']:,}")
        + card("判定対象", "A2 対 B")
        + "</div>"
    )
    head.append(
        "<p>Δ は同じペアの原版秒数からBの秒数を引いた値。正ならBが速い。実効間隔の * は種類とバイトの上限を緩めた別系列。表と図の「探索」は符号だけを表す。未計測点の値は補っていない。</p>"
    )

    def costs(rows):
        return table(
            "実験・方式|組|行/秒|累積秒|終了込 秒|停止計 秒|p50 ms|p95 ms|最大 ms|復元 ms|全件 ms",
            [
                [
                    label(v) + " " + v["arm"],
                    v["pairs"],
                    fmt(v["frames_s"], 0),
                    sec(v["ack_ns"]),
                    sec(v["elapsed_close_ns"]),
                    sec(v["pause_ns"]),
                    fms(v["p50_ns"]),
                    fms(v["p95_ns"]),
                    fms(v["worst_pause_ns"]),
                    fms(v["restart_ns"]),
                    fms(v["summary_ns"]),
                ]
                for v in rows
            ],
        )

    def tablediff(rows):
        return table(
            "実験|N|K|間隔|回|基準|組|Δ秒|比|B勝|95%区間 秒|判定",
            [
                [
                    label(r),
                    r["n"],
                    r["final_K"],
                    period(r),
                    r["commits"],
                    r["arm"],
                    r["count"],
                    ds(r["d_s"]),
                    fmt(r["ratio"], 3),
                    r["B_wins"],
                    ci(r),
                    winner(r),
                ]
                for r in rows
            ],
        )

    base = [x for x in med if x["group"] == "base"]
    head.append("<h2>01　基準の10万行・49回</h2>" + costs(base))
    head.append(
        tablediff(x for x in ep if x["group"] == "base" and x["metric"] == "cum")
    )
    head.append(
        "<p>A0は連続処理のみ。A1は公開save_checkpointの返却まで。A2は全件v2に同一ファイル内の位置・受領・同期を追加。Bは実状態・差分・受領のWAL取引。原版モデルは全方式で外部参照。A1との比較は参考に限る。</p>"
    )
    for metric, term in [("cum", "先頭からの累積"), ("interval", "直近区間")]:
        lines = defaultdict(list)
        for x in estimates:
            if x["metric"] == metric and x["group"] == "base":
                lines[x["arm"] + " − B"].append((x["K"], x["d_s"]))
        head.append(
            chart(
                term + "時間差とゼロ線",
                "各確定位置でペア差の中央値を表示。破線は差0。端数の最終区間は1,696行。",
                lines,
                "全件新規の累積 K = p",
                "Δ 秒",
                True,
            )
        )
    head.append("<h2>02　N固定で種類数を変えた結果</h2>")

    def normal(x):
        return (
            x["kind"] == "tag"
            and not x["pre"]
            and x["n"] == 100000
            and x["group"] != "detail"
        )

    for a in ["A2", "A1"]:
        mat = [v for v in ep if normal(v) and v["metric"] == "cum" and v["arm"] == a]
        if mat:
            head.append("<h3>" + a + " − B　累積秒差</h3>" + matrix(mat))
    head.append(
        "<p>緑はB、橙は原版側が短い。複数群の同じセルは組数の多い群を表示する。判定が定まらない点は灰色。K種類を初出順に与え、その後は循環。Kと1回の取引で変わったキー数は別々に記録。</p>"
    )
    head.append("<h2>03　全件新規での推移</h2>")
    for metric in ("cum", "interval"):
        lines = defaultdict(list)
        for v in estimates:
            if (
                v["group"] in ("grid", "base")
                and v["metric"] == metric
                and v["arm"] == "A2"
                and v["commits"] > 1
            ):
                lines[period(v)].append((v["K"], v["d_s"]))
        head.append(
            chart(
                "累積差" if metric == "cum" else "区間差",
                "A2 − B。系列途中ではNとKが同時に増える。線は実測点の接続に限る。",
                lines,
                "p = K",
                "Δ 秒",
                True,
            )
        )
    head.append("<h2>04　メモリと確定停止</h2>")
    for field, title in [
        ("rss_current", "通常終了時の現在RSS"),
        ("rss_peak", "処理終了時点までの最大RSS"),
        ("rss_summary", "全件照会の返却直後の現在RSS"),
    ]:
        lines = defaultdict(list)
        for v in med:
            if (
                v["group"] in ("sweep", "base")
                and period(v) == "2048"
                and v["arm"] != "A0"
            ):
                lines[v["arm"]].append(
                    (v["final_K"], v[field] / 1048576 if v[field] != None else None)
                )
        head.append(
            chart(
                title,
                "N=100,000、実効2,048。入力配列・エンジン・ライブラリを含むプロセス値。",
                lines,
                "累積 K",
                "MiB",
            )
        )
    lines = defaultdict(lambda: defaultdict(list))
    for r in points:
        if r["pair_id"].startswith("base/"):
            lines[r["arm"]][r["K"]].append(r["pause_ns"] / 1e6)
    head.append(
        chart(
            "確定処理の長さ",
            "各点は実測停止時間の中央値。ディスク同期だけの時間ではない。",
            {
                k: [(n, statistics.median(v)) for n, v in m.items()]
                for k, m in lines.items()
            },
            "累積 K",
            "ms",
        )
    )
    head.append("<h2>05　用途別の確認結果と保留範囲</h2>")
    head.append(tablediff(x for x in ep if x["metric"] == "cum" and x["count"] >= 10))
    head.append(
        "<details><summary>全条件の累積差</summary>"
        + tablediff(x for x in ep if x["metric"] == "cum")
        + "</details>"
    )
    head.append(
        "<details><summary>端数を含む最終区間の差</summary>"
        + tablediff(x for x in ep if x["metric"] == "interval")
        + "</details>"
    )
    head.append(
        "<details><summary>全条件の時間内訳</summary>" + costs(med) + "</details>"
    )
    head.append(
        "<details><summary>保存と記帳量の内訳</summary>"
        + table(
            "実験・方式|最終payload B|受領 B|DB/ファイル B|WAL B|終了後 B|論理計 MiB|OS計 MiB|回収 ms",
            [
                [
                    label(r) + " " + r["arm"],
                    r["payload_B"] or "—",
                    r["receipt_B"],
                    r["file_B"],
                    r["wal_B"],
                    r["needed_closed_B"],
                    mib(r["logical_bytes"]),
                    mib(r["os_write_close_B"]),
                    fms(r["wal_reclaim_ns"]),
                ]
                for r in med
            ],
        )
        + "</details>"
    )
    if (root / "commentary.html").exists():
        head.append((root / "commentary.html").read_text())
    head.append(
        "<h2>再現と読取り上の注意</h2><p>合成、単一writer。確認試行は組ごとに全経路を保って10,000回再標本化した点ごとの95%区間。保存点の数を独立試行数に使っていない。探索3組の差に確証は与えない。物理電源断・製品採用は評価範囲外。ソース <code>"
        + env["source"]
        + "</code></p><p>ZIP展開後の資料　"
        + "　".join(
            f'<a href="{f}">{f}</a>'
            for f in [
                "pre.json",
                "decision.json",
                "environment.json",
                "medians.csv",
                "trials.csv",
                "points.csv",
                "pairs.csv",
                "estimates.csv",
                "crossings.csv",
                "verified_brackets.csv",
                "median_sign_flips.csv",
                "observed_regions.csv",
                "timing_detail.csv",
                "rss_slope.csv",
                "ack_costs.csv",
                "first_difference.json",
                "fullcheck.json",
                "faults.csv",
                "provenance.json",
            ]
            if (root / f).exists()
        )
        + "</p></main></html>"
    )
    (root / "report.html").write_text("".join(head))


if __name__ == "__main__":
    report()
