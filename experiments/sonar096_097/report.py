"""Portable report. All observations come from the recorded public endpoints."""

import json, sys, math
from html import escape
from pathlib import Path
from summaries import *
from statistics import median


def fmt(v, n=3, sign=False):
    if v is None or v == "":
        return "—"
    return format(float(v), ("+" if sign else "") + "." + str(n) + "f").replace(
        "-", "−"
    )


def diff(v, n=3):
    return fmt(v, n, True)


def bounds(t, n=3):
    return diff(t["low"], n) + " 〜 " + diff(t["high"], n)


def pct(x):
    return fmt(100 * float(x), 1) + "%" if x not in ("", None) else "—"


def ratio2(x, y):
    return str(x) + " / " + str(y)


def table(header, items, accent=()):
    keys = header.split("|")
    a = (
        '<div class="scroll"><table><thead><tr>'
        + "".join("<th>" + escape(k) + "</th>" for k in keys)
        + "</tr></thead><tbody>"
    )
    for idx, v in enumerate(items):
        assert len(keys) == len(v), (keys, v)
        a += (
            ('<tr class="accent">' if idx in accent else "<tr>")
            + "".join("<td>" + escape(str(x)) + "</td>" for x in v)
            + "</tr>"
        )
    return a + "</tbody></table></div>"


def svg(w, h, alt):
    return [
        f'<div class="scroll"><svg viewBox="0 0 {w} {h}" role="img" aria-label="{escape(alt)}">'
    ]


def end(z):
    return "".join(z) + "</svg></div>"


def text(x, y, t, anchor="start", extra=""):
    return (
        f'<text x="{x}" y="{y}" text-anchor="{anchor}" {extra}>{escape(str(t))}</text>'
    )


def line(x, y, u, v, c="#d5e0e6", width=1, extra=""):
    return f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{c}" stroke-width="{width}" {extra}/>'


def path(points, color):
    return (
        '<polyline fill="none" stroke-width="2" stroke="'
        + color
        + '" points="'
        + " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        + '"/>'
    )


def dot(x, y, c, t, r=4):
    return f'<circle cx="{x}" cy="{y}" fill="{c}" r="{r}"><title>{escape(str(t))}</title></circle>'


colors = ["#107867", "#bb5429", "#275d94", "#873e6c"]


def exposure(rs):
    z = svg(960, 313, "確定外区間への背景書込みの重なり")
    z += [
        text(6, 20, "投入位相"),
        text(193, 20, "重なった区間の割合"),
        text(655, 20, "経過時間に占める割合"),
    ]
    hi = max(float(r["frac"]) for r in rs)
    for k in range(6):
        r = pick(rs, phase=k // 2, label=["P3", "P4"][k % 2])
        y = 47 + 42 * k
        z.append(
            text(
                6,
                y + 5,
                "φ"
                + str(k // 2)
                + "　"
                + ("P3  overlay" if k % 2 == 0 else "P4  tmpfs"),
            )
        )
        for x, w, f, label in [
            (193, 275, int(r["hit"]) / int(r["gaps"]), r["hit"] + "/" + r["gaps"]),
            (
                655,
                176,
                float(r["frac"]) / max(hi, 1e-9),
                fmt(100 * float(r["frac"]), 2) + "%",
            ),
        ]:
            z += [
                line(x, y, x + w, y, "#e4ecf0", 15),
                line(x, y, x + w * f, y, colors[k % 2], 15),
                text(x + w + 12, y + 5, label),
            ]
    return end(z)


def reach_plot(points, method, arm):
    z = svg(958, 270, "猶予時間別の全関連事象に対する到達率")
    for q in [0, 0.25, 0.50, 0.75, 1]:
        y = 225 - 180 * q
        z.extend(
            [line(62, y, 922, y), text(49, y + 5, str(round(q * 100)) + "%", "end")]
        )
    for j, t in enumerate(
        ["＞0 s", "0.1 s", "1 s", "5 s", "10 s", "1確定", "3確定", "5確定"]
    ):
        z.append(text(108 + j * 108, 250, t, "middle"))
    z.append(line(596, 37, 596, 233, "#68879d"))
    for i, k in enumerate(
        ["div", method, "last"] if method != "last" else ["div", method]
    ):
        z.extend(
            [
                line(75 + 260 * i, 16, 101 + 260 * i, 16, colors[i], 3),
                text(110 + 260 * i, 21, k),
            ]
        )
        g = fetch(points, arm=arm, method=k)
        assert len(g) == 8
        for a, b in [(0, 5), (5, 8)]:
            curve = []
            for j in range(a, b):
                if g[j]["fraction"] == "":
                    continue
                x = 108 + j * 108
                y = 225 - 180 * float(g[j]["fraction"])
                curve.append((x, y))
                z.append(
                    dot(x, y, colors[i], k + " " + g[j]["count"] + "/" + g[j]["n"])
                )
            z.append(path(curve, colors[i]))
    return end(z)


def paired_chart(points, k):
    z = svg(960, 275, "C2 平常千確定当たりの警報数と間に合った件数")
    g = fetch(points, arm="B")
    xmax = max([float(r["per1000"]) for r in g] + [1.4]) * 1.08
    for i, r in enumerate(g):
        y = 42 + 29 * i
        name = r["method"]
        z.append(text(3, y + 4, name + ("  ★" if name == k else "")))
        v = float(r["per1000"])
        z.extend(
            [
                line(130, y, 563, y, "#e5eef2", 11),
                line(
                    130,
                    y,
                    130 + 433 * v / xmax,
                    y,
                    colors[1] if v > 1 else colors[0],
                    11,
                ),
                text(580, y + 4, fmt(v, 2)),
            ]
        )
        z.extend(
            [
                line(690, y, 879, y, "#e5eef2", 11),
                line(690, y, 690 + 189 * float(r["hit"] or 0), y, colors[2], 11),
                text(894, y + 4, r["timely"] + "/" + r["n"]),
            ]
        )
    x = 130 + 433 / xmax
    z.extend(
        [
            text(130, 17, "平常1,000確定あたり"),
            line(x, 24, x, 265, "#953817", 1.6, 'stroke-dasharray="4,3"'),
            text(x, 17, "上限 1", "middle"),
            text(690, 17, "全関連事象のうち間に合った件数"),
        ]
    )
    return end(z)


def graphics(target, kind, pts, events, runs, model, scale=None):
    if target == None:
        return "<article><h3>" + kind + "</h3>該当なし</article>"
    r = pick(runs, id=target["id"])
    m = target["method"]
    p = fetch(pts, id=target["id"])
    ee = fetch(events, id=target["id"])
    e = next((e for e in ee if e["event"] == target.get("event")), None)
    center = int(target["ta"]) if target.get("ta") else int(e["t2"])

    def x(t):
        return 255 + (int(t) - center) / 1e9 * 24

    def y(v):
        return 165 - 114 * min(1.0, v / scale[0])

    def u(v):
        return 301 - 93 * min(1.0, max(0, v / scale[1]))

    z = svg(500, 350, "時系列 " + target["id"])
    z.append(text(3, 14, "1,024操作の所要 ms　完了位置に描画"))
    z.append(text(3, 201, "警報指標 " + m + "　上限比"))
    for v in [-8, -6, -4, -2, 0, 2, 4, 6, 8]:
        loc = 255 + v * 24
        z.extend([line(loc, 31, loc, 301), text(loc, 322, str(v), "middle")])
    z.append(
        text(
            495,
            344,
            "秒　0＝" + ("警報が利用可能" if target.get("ta") else "重大区間開始"),
            "end",
        )
    )
    for t, v in [
        (y(0), 0),
        (y(scale[0]), int(scale[0])),
        (u(0), 0),
        (u(scale[1]), fmt(scale[1], 1)),
    ]:
        z.extend([line(45, t, 464, t), text(40, t + 4, str(v), "end")])
    for t in [y(model["critical_ms"]), u(1)]:
        z.append(line(45, t, 464, t, "#c45218", 1.4, 'stroke-dasharray="5,3"'))
    th = model["threshold"][m]
    for field, col, clock, fun in [
        ("service_ms", colors[2], "service_end_ns", y),
        (m, colors[0], "ta", lambda v: u(v / th)),
    ]:
        t = [
            (x(q[clock]), fun(float(q[field])), q[field])
            for q in p
            if q[field] != "" and q[clock] and 45 <= x(q[clock]) <= 464
        ]
        for future in (False, True):
            if future:
                z.append('<g class="future" opacity=".74">')
            a = [(ix, v) for ix, v, _ in t if (ix > 255) == future]
            if future and any(ix <= 255 for ix, _, _ in t):
                a = [[(ix, v) for ix, v, _ in t if ix <= 255][-1]] + a
            z.append(path(a, col))
            for ix, v, w in t:
                if (ix > 255) == future:
                    z.append(dot(ix, v, col, fmt(w, 4), 2.4))
            if future:
                z.append("</g>")
    z.append('<g class="future">')
    if e:
        for name, c, h in [
            ("t0", "#7968aa", 30),
            ("t1", "#b2632a", 52),
            ("t2", "#993257", 76),
        ]:
            if not e[name] or not 45 <= x(e[name]) <= 464:
                continue
            j = x(e[name])
            z.extend([line(j, h, j, 165, c, 1.5), text(j + 4, h, name)])
    z.append("</g>")
    z.append(line(255, 36, 255, 303, "#172e43", 1.6))
    label = (
        "重大区間を見逃し"
        if not target.get("ta")
        else "未対応"
        if not e
        else fmt(-float(target["L2_s"])) + " 秒後"
        if target["status"] == "late"
        else "猶予 " + fmt(target["L2_s"]) + " 秒"
    )
    return (
        "<article><h3>"
        + '<span class="future">'
        + kind
        + "　"
        + label
        + '</span></h3><small class="future">'
        + target["id"]
        + "　"
        + r["label"]
        + " / "
        + r["path"]
        + "</small>"
        + end(z)
        + "</article>"
    )


def pair_view(q, p, e, r, m):
    sub = [v for v in [q["best"], q["false"], q["missed"]] if v]
    if not sub:
        return "<p>該当例なし</p>"
    points = [x for x in p if x["id"] in {v["id"] for v in sub}]
    high = max([float(x["service_ms"]) for x in points] + [m["critical_ms"]])
    bound = max(
        [
            float(x[q["method"]]) / m["threshold"][q["method"]]
            for x in points
            if x[q["method"]]
        ]
        + [1.2]
    )
    scale = [50 * math.ceil(high / 50), 0.5 * math.ceil(bound * 2)]

    def pic(t, title):
        return graphics(q[t], title, p, e, r, m, scale)

    return (
        '<div class="split">'
        + pic(
            "best",
            "最短遅延" if q["best"] and q["best"]["status"] == "late" else "最長猶予",
        )
        + pic("false", "最初の平常警報")
        + '</div><details open><summary>見逃し例（なければ猶予不足例）</summary><div class="split">'
        + pic("missed", "未達")
        + "</div></details>"
    )


def timeline(events, links):
    data = fetch(events, arm="B", kind="active")
    h = 97 + 28 * len(data)
    z = svg(968, h, "C2の全関連事象。t₂から見た負荷、悪化、事象確認、発報")
    x = lambda b: 315 + 176 * b
    defs = [
        ("t0", "負荷 t₀", "#86509a", -5),
        ("t1", "悪化 t₁", "#c7831b", 5),
        ("confirm2", "確認", "#3763a3", 0),
        ("ta", "警報 tₐ", "#0b806f", 0),
    ]
    z.append(text(5, 19, "重大開始 t₂ からの秒数"))
    for k, (key, desc, col, _) in enumerate(defs):
        z.extend([dot(375 + 117 * k, 15, col, desc, 5), text(386 + 117 * k, 20, desc)])
    for t in [-1, -0.5, 0, 0.5, 1, 1.5, 2, 2.5, 3]:
        z.extend(
            [
                line(
                    x(t),
                    58,
                    x(t),
                    h - 10,
                    "#17334b" if not t else "#dce6ec",
                    2 if not t else 1,
                ),
                text(x(t), 48, "t₂ = 0" if not t else str(t), "middle"),
            ]
        )
    for i, e in enumerate(data):
        y = 75 + 28 * i
        q = pick(links, arm="B", event=e["event"], method="div")
        z.extend(
            [
                text(4, y + 4, e["id"][-3:] + "　" + e["label"]),
                line(111, y, 865, y, "#e9eff3"),
            ]
        )
        if q["ta"]:
            z.append(line(x(0), y, x(-float(q["L2_s"])), y, "#67bda8", 2))
        for field, name, col, dy in defs:
            target = (q if field == "ta" else e)[field]
            if target:
                seconds = (int(target) - int(e["t2"])) / 1e9
                z.append(
                    dot(
                        x(seconds), y + dy, col, name + " " + diff(seconds, 5) + " s", 4
                    )
                )
        z.append(
            text(
                963,
                y + 4,
                "見逃し" if not q["ta"] else fmt(-float(q["L2_s"])) + " 秒後",
                "end",
            )
        )
    return end(z)


def report(root, file):
    p = root / "phase"
    s = root / "warning"
    d = load(root / "decision.json")
    pred = load("forecast10.json")
    msg = load("findings.json")
    rates = rows(s / "rates.csv")
    leads = rows(s / "leads.csv")
    reached = rows(s / "reach.csv")
    links = rows(s / "links.csv")
    alarms = rows(s / "alarms.csv")
    events = rows(s / "events.csv")
    runs = rows(s / "runs.csv")
    pts = rows(s / "points.csv")
    models = load("model.json")
    choice = load("choice.json")
    cpu = d["transfer"]["B"]
    control = cpu["baseline"]
    x = pick(rates, arm="B", method="div")
    y = pick(rates, arm="B", method=control)
    rr = pick(leads, arm="B", method="div", field="L2_s")
    a = []
    add = a.append
    add(f"""<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>確定の前に間に合うか ｜ SONAR-09.6・09.7</title>
    <style>{Path("view.css").read_text()}</style>
    <main><header><small>NSAD CONTROL　/　SONAR 09.6 + 09.7　　EXPLORATORY</small>
    <h1>時計のずれは、どれだけ早く<br>処理の悪化を知らせるか</h1>
    <p>C2　｜　時計モデル間の予測差 div　｜　未使用4経路・8対応ブロック</p>
    <div class="kpi">
    <div><span>間に合った件数 / 全関連事象</span><strong>{x["timely"]} / {x["n"]}</strong><small>1確定・1,024操作以上の余裕</small></div>
    <div><span>確保できた時間の中央値</span><strong>{fmt(rr["median"]) + " 秒" if rr["median"] else "該当なし"}</strong><small>成功例のみ。未達には時間を代入しない</small></div>
    <div><span>平常時に鳴った回数</span><strong>{x["normal"]} 回</strong><small>{int(x["normal_stops"]):,} 確定　千確定あたり {fmt(x["per1000"])}</small></div></div>
    <p>{msg["first"]}</p>
    <nav><a href="#lead">先行時間</a><a href="#alarm">誤警報</a><a href="#phase">投入位相</a><a href="#cost">計測境界</a><a href="#sealed">開封前予測</a><a href="#examples">事例比較</a></nav></header>""")
    add("<section><h2>4つの判断を分ける</h2>")
    for title, key in [
        ("09.6　重なりの成立", "overlap"),
        ("09.6　位相効果", "phase"),
        ("09.7　早期検知", "early"),
        ("09.7　対照への上積み", "gain"),
    ]:
        add('<p><span class="badge">' + title + "</span>" + msg[key] + "</p>")
    add(
        '<p class="note">サービス側で決めた合成性能イベント。故障の予知や運用SLOの認定には使えない。関連事象は重大化した最初の1,024操作区間に実際の試験負荷が重なったもの。自然群と条件を分け、発報なしを分母に残す。</p></section>'
    )
    add(
        '<section id="lead"><h2><span>01</span>間に合った事象と、間に合わなかった事象</h2>'
    )
    add(
        "<p>t₀ は負荷の実作用開始、t₁ は最初の連続した悪化区間の開始、t₂ は重大区間の開始。tₐ は確定時計を読み取って全方式を計算し、警報ビットをpipeに書き終えた時刻。2区間連続の超過を確認して先頭まで戻すので、重大化を見届けた後の発報に先行点は与えない。</p>"
    )

    def matrix(arm):
        g = fetch(rates, arm=arm)
        key = choice["selection"][arm]
        return table(
            "方式|間に合った / 全件|達成率|1確定未満|遅延|見逃し|悪化より前¹|偶然²|＋16ずらし|自然群での達成",
            [
                [
                    v["method"] + (" ★" if v["method"] == key else ""),
                    ratio2(v["timely"], v["n"]),
                    pct(v["hit"]),
                    v["short"],
                    v["late"],
                    v["miss"],
                    v["before1"],
                    v["pre"],
                    v["shift"],
                    ratio2(v["natural_tp"], v["natural"]),
                ]
                for v in g
            ],
            [0, POL.index(key)],
        )

    add("<h3>実作用から重大化までに、何点を観測できたか</h3>" + timeline(events, links))
    add(
        '<p class="sub">太線は重大開始、青は事象を確認できた時刻。緑の横線は開始から警報までの遅れ。突発・一時負荷の紫点は開始より0.2〜2.2 ms程度遅く、図上ではほぼ同じ位置になる。縦の微小なずれは点の重なりを避けるための表示。カーソルで秒数を確認できる。</p>'
    )
    add(matrix("B"))
    add(
        '<p class="sub">★ 平常予算で較正し、別の負荷6走行から先に選んだ対照。¹ 主猶予成功のうちL₁＞0。² 予告窓にあっても負荷作用前に出た警報数。ずらしは対応可能な各予告位置を16区間巡回移動した対照。独立試行には含めない。</p>'
    )
    add("<h3>どれだけの余裕を要求すると届かなくなるか</h3>")
    add(reach_plot(reached, control, "B"))
    add(
        table(
            "C2|＞0秒|0.1秒|1秒|5秒|10秒|1確定|3確定|5確定",
            [
                [k, *[v["count"] for v in fetch(reached, arm="B", method=k)]]
                for k in POL
            ],
            [0, POL.index(control)],
        )
    )
    add(
        '<p class="sub">左は秒、右は完了した確定数。最大12通知位置の窓内のみ。上表の件数はすべて関連事象全体が分母。横軸は離散的な要求条件。</p>'
    )

    def times(arm):
        return table(
            "方式|成功数|量|最小|25%|中央値|75%|最大",
            [
                [
                    v["method"],
                    v["n"],
                    v["field"],
                    *[
                        fmt(v[k], 3 if v["field"].endswith("_s") else 1)
                        for k in ("min", "q25", "median", "q75", "max")
                    ],
                ]
                for v in fetch(leads, arm=arm)
                if v["method"] in ("div", choice["selection"][arm])
            ],
        )

    add(
        "<h3>成功例だけの猶予分布</h3><p>本試験で主猶予を取れた例はなかった。参考として重大区間開始からの遅延を全件示す。</p>"
    )
    add(
        table(
            "遅延した事象|条件|遅延 秒|遅延 操作|遅延 確定|負荷開始から 秒",
            [
                [
                    r["event"],
                    r["label"],
                    fmt(-float(r["L2_s"])),
                    -int(r["ops"]),
                    -int(r["commits"]),
                    fmt(r["after0_s"]),
                ]
                for r in fetch(
                    links, arm="B", method="div", kind="active", status="late"
                )
            ],
        )
    )
    add(
        "<details><summary>成功時のみ定義する各統計</summary>"
        + times("B")
        + "</details>"
    )
    add(
        "<p>L₂＝t₂−tₐ、L₁＝t₁−tₐ、after0＝tₐ−t₀。L₁が負なら既に悪化した後の警報。opsとcommitsはtₐから重大区間開始までに完了した操作・確定数。未検知に0秒を入れない。</p>"
    )

    def comparetable(arm):
        d0 = d["transfer"][arm]
        add(
            table(
                "同じ事象での比較|両方|divだけ|対照だけ|双方未達|達成率差 pp|95%区間 pp",
                [
                    [
                        "div − " + d0["baseline"],
                        d0["both"],
                        d0["div_only"],
                        d0["baseline_only"],
                        d0["neither"],
                        diff(100 * d0["diff"], 1) if d0["n"] else "—",
                        diff(100 * d0["low"], 1) + " 〜 " + diff(100 * d0["high"], 1)
                        if d0["n"]
                        else "—",
                    ]
                ],
            )
        )
        if d0["both"]:
            add(
                f"""<p>双方が間に合った{d0["both"]}件での div−対照の対応猶予差中央値は <b>{diff(d0["joint_median_s"])} 秒、{diff(d0["joint_median_ops"], 1)} 操作、{diff(d0["joint_median_commits"], 1)} 確定</b>。秒の対応ブートストラップ95%区間は {diff(d0["joint_ci_s"][0])} 〜 {diff(d0["joint_ci_s"][1])} 秒（有効{d0["joint_draws"]}回）。</p>"""
            )
        else:
            add("<p>双方成功した事象がないため、何秒早いかは未定義。</p>")
        add(
            table(
                "ブロック|関連事象|div達成|対照達成|達成率差 pp",
                [
                    [
                        z["block"],
                        z["n"],
                        z["div"],
                        z["baseline"],
                        diff(100 * float(z["diff"]), 1) if z["diff"] else "—",
                    ]
                    for z in fetch(rows(s / "blocks.csv"), arm=arm)
                ],
            )
        )

    add("<h3>主対照は進捗のみ。比較できる差はどこまでか</h3>")
    add(
        "<p>選択用6走行のC2関連3件、A2関連5件に対し、どの対照も間に合わなかった。同点時の発報数が最も少ない progress が選ばれた。閾値63を超える判定位置はない。無発報との件数差を、稼働中の手法より何秒早いかに読み替えられない。</p>"
    )
    comparetable("B")
    add("<p>" + msg["paired"] + "</p>")

    def allctrl(a):
        data = fetch(rows(s / "all_controls.csv"), arm=a)
        return table(
            "対照|双方予算内|両方達成|divだけ|対照だけ|差 pp|95%区間 pp|秒差|操作差|確定差",
            [
                [
                    r["baseline"],
                    "○" if r["budget_both"] == "True" else "超過",
                    r["both"],
                    r["div_only"],
                    r["baseline_only"],
                    diff(100 * float(r["diff"]), 1) if r["diff"] else "—",
                    " 〜 ".join(diff(100 * float(r[t]), 1) for t in ("low", "high"))
                    if r["low"]
                    else "—",
                    diff(r["joint_median_s"]),
                    diff(r["joint_median_ops"], 1),
                    diff(r["joint_median_commits"], 1),
                ]
                for r in data
            ],
        )

    add("<h3>参考　全対照と同じ事象で比較</h3>" + allctrl("B"))
    add(
        '<p class="sub">div − 対照。達成率差の分母は全関連事象。時間・操作・確定の差は、両方が間に合った事象に限定した対応差の中央値。選び直しなし。共通の予算上限に対する比較であり、実際の発報数まで一致するとは限らない。</p>'
    )
    add("<h3>負荷別の成否</h3>")
    add(
        table(
            "C2|条件|全件|達成|短い|遅延|見逃し",
            [
                [
                    t["method"],
                    t["group"],
                    t["n"],
                    t["timely"],
                    t["short"],
                    t["late"],
                    t["miss"],
                ]
                for t in fetch(rows(s / "by_condition.csv"), arm="B", dimension="label")
                if t["method"] in ("div", control)
            ],
        )
    )
    opp = rows(s / "opportunities.csv")
    add("<h3>介入後、1確定以上の予告機会があったか</h3>")
    add(
        table(
            "条件|関連事象|うち重大開始≦実作用|機会なし|機会あり|機会数の中央値",
            [
                [
                    a + " / " + k,
                    len(sub),
                    sum(v["critical_before_load"] == "True" for v in sub),
                    sum(v["opportunities"] == "0" for v in sub),
                    sum(v["opportunities"] != "0" for v in sub),
                    fmt(median(int(v["opportunities"]) for v in sub), 1)
                    if sub
                    else "—",
                ]
                for arm, a in (("B", "C2"), ("A2", "A2"))
                for k in LOAD
                for sub in [fetch(opp, arm=arm, label=k)]
            ],
        )
    )
    add(
        '<p class="sub">最初の重大区間の途中から負荷が働くとt₂がt₀より前に戻る。機会ゼロにもそのまま未達を記録した。負荷のない時期の警報で埋め合わせていない。</p>'
    )
    add("<p>" + msg["mix"] + "</p>")
    add("<h3>事象の開始前に使えた C2 の全8判定</h3>")
    add(
        table(
            "事象|確定番号|div ms|発報閾値 ms",
            [
                [r["event"], r["j"], fmt(r["div_ms"]), fmt(r["threshold_ms"])]
                for r in fetch(rows(s / "eligible_positions.csv"), arm="B")
            ],
        )
    )
    add("</section>")
    add('<section id="alarm"><h2><span>02</span>同じ誤警報予算に収まったか</h2>')
    add(
        "<p>各閾値は平常較正1,024確定から固定。平常は無介入、通知だけ、通常変動を合計し、ここで鳴った全てを予算に課す。上限は千確定あたり1回。低率の推定には短い曝露であり、点推定が上限内でも真の誤警報率の保証にはならない。</p>"
    )
    add(paired_chart(rates, control))

    def false_table(arm):
        return table(
            "方式|平常回数|/千確定|/時間|上限内|全発報|未対応|適合率|全陰性走行の発報 / 本数",
            [
                [
                    v["method"],
                    v["normal"],
                    fmt(v["per1000"]),
                    fmt(v["per_hour"], 1),
                    "○" if v["budget"] == "True" else "超過",
                    v["alarms"],
                    v["unmatched"],
                    pct(v["precision"]),
                    ratio2(v["negative_calls"], v["negative_runs"]),
                ]
                for v in fetch(rates, arm=arm)
            ],
            [0, POL.index(choice["selection"][arm])],
        )

    add(false_table("B"))
    add(
        f"""<p class="sub">C2平常 {x["normal_stops"]}確定、{fmt(x["normal_s"])}秒。/時間は稼働1時間に換算した回数。未対応は関連・自然とも対応しない警報。適合率は関連事象の主猶予達成 / 全警報。新規警報だけを使い、解除は2回連続非超過、再通知は最短12確定後。</p>"""
    )
    add("<h3>判定に使った時計と較正値</h3>")
    descriptions = [
        "WとWCによる次停止予測の絶対差",
        "直近4点ΣR/ΣW",
        "累積Rの位置中央値からの絶対差",
        "直前停止W",
        "WのEWMA（0.3）",
        "W予測の既観測絶対誤差",
        "直近R",
        "確定進捗",
    ]
    add(
        table(
            "方式|入力|C2閾値|A2閾値",
            [
                [k, v, *[fmt(models[arm]["threshold"][k], 5) for arm in ["B", "A2"]]]
                for k, v in zip(POL, descriptions)
            ],
        )
    )
    add(
        '<p class="sub">時間量はms。shareは比、progressは確定番号。次停止の線形予測は08の旧固定係数を09.5から継承。進捗別の累積Rの基準のみ今回の訓練から算出。試験系列での再較正なし。</p>'
    )
    add("<h3>別集計　A2への移送</h3><p>" + msg["transfer"] + "</p>")
    add(
        "<details><summary>A2の比較内訳</summary>"
        + matrix("A2")
        + false_table("A2")
        + times("A2")
        + reach_plot(reached, choice["selection"]["A2"], "A2")
    )
    comparetable("A2")
    add(allctrl("A2"))
    add("</details></section>")

    add(
        '<section id="phase"><h2><span>03</span>背景書込みと次の操作区間は重なったか</h2>'
    )
    add(
        "<p>主処理の保存先は全条件でtmpfs。P3の背景だけがoverlay、P4は別のtmpfsファイル、Nは通知だけ。φ0は確定開始、φ1は終了直後、φ2は開始時点から事前に無作為化した遅延で動作。</p>"
    )
    exposed = rows(p / "exposure.csv")
    add(exposure(exposed))
    add(
        '<p class="sub">左は区間数、右は区間内に重なった秒数の割合の走行平均（右の軸上限は実測最大）。確定jの終了から次の確定開始まで。旧09.5の直前列ならj＋1。子の実開始から完了までの和集合で集計した。</p>'
    )
    add(
        table(
            "媒体|位相|本数|重なり 秒|区間比|Y 秒|確定内重なり 秒|通知費 ms|残件最大¹|回収 ms",
            [
                [
                    v["label"],
                    "φ" + v["phase"],
                    v["runs"],
                    fmt(v["gap_overlap"]),
                    pct(v["frac"]),
                    fmt(v["gap_W"]),
                    fmt(v["stop_overlap"]),
                    fmt(float(v["signal_s"]) * 1000),
                    v["max_pending"],
                    fmt(float(v["join_s"]) * 1000),
                ]
                for v in exposed
            ],
        )
    )
    add(
        '<p class="sub">走行あたりの平均。¹ 各走行で観測した最大残件数の条件内最大。回収は主ループの計時後。主処理が終了した後に残った書込み時間は、別の観測量として exposure.csv の tail_after に記録した。</p>'
    )
    effects = rows(p / "effects.csv")
    bs = rows(p / "blocks.csv")

    def effect(m, k):
        return pick(effects, measure=m, contrast=k)

    def diffs(m, k):
        t = effect(m, k)
        return [
            m + "　" + k,
            *[diff(r[k]) for r in fetch(bs, measure=m)],
            diff(t["mean"]),
            bounds(t),
            t["wins"] + "/" + t["n"],
        ]

    add(
        "<h3>何秒長くなったか</h3><p>DID1 は (P3−P4)φ1 − (P3−P4)φ0。Yは1走行の122空白の合計で先頭・末尾を含めない。3@1−0 はP3内のφ1−φ0。Nは同じ位相で通知のみ。正なら増加。</p>"
    )
    add(
        table(
            "秒|組1|組2|組3|平均|95%区間|正／組",
            [
                diffs("gap_W", k)
                for k in [
                    "DID1",
                    "3-4@0",
                    "3-4@1",
                    "3@1-0",
                    "4@1-0",
                    "N@1-0",
                    "3-N_DID1",
                    "4-N_DID1",
                    "DID2",
                ]
            ]
            + [
                diffs(j, "DID1")
                for j in [
                    "gap_U",
                    "gap_S",
                    "gap_R",
                    "complete_gap_W",
                    "stop_W",
                    "total_W",
                ]
            ],
            [0],
        )
    )
    add(
        "<p>"
        + msg["clock"]
        + '</p><p class="note">試験010は外部中断。確定前の断片を再利用せず再実行しなかった。該当する第2組の差は欠測。完備2組のt区間は非常に広い。短縮較正は除外し、全長試験だけで計算した。</p>'
    )
    add(
        "<p>Y＝主ループ壁時計 − 先頭区間 − 全確定 − 末尾区間。最後の576操作はYに含み、除外時を complete_gap_W とした。Yの交互作用はuserとsysと残差の和に一致する。確定停止時間は通知から子の終了を待つ時間とは別。主処理の保存先は全条件で揮発性で、運用上の耐久性を保証しない。</p>"
    )
    add("<h3>φ2の実重なりを起点にした記述</h3>")
    local = rows(p / "phi2_summary.csv")
    add(
        table(
            "対照との差|位置|組1 ms|組2 ms|組3 ms|件数",
            [
                [
                    lab + "−N",
                    z,
                    *[
                        fmt(1000 * float(t["mean_s"]), 2, True)
                        if t["n"] != "0"
                        else "—"
                        for t in fetch(local, label=lab, group=k)
                    ],
                    sum(int(t["n"]) for t in fetch(local, label=lab, group=k)),
                ]
                for lab in ["P3", "P4"]
                for k, z in [
                    ("previous", "投入直前"),
                    ("first_overlap", "重なり"),
                    ("next", "次"),
                ]
            ],
        )
    )
    add(
        "<p>"
        + msg["timing"]
        + '</p><p class="sub">実際の重なりは主処理の遅さにも左右される。直前は実開始より前に完了した最終空白。重なりと次は重なりが実現した場合に限る。分母は同一でない。主判定は割付の位置を変えずに行った。</p></section>'
    )
    add('<section id="cost"><h2><span>04</span>どこまでを測ったか</h2>')
    add(
        "<p>主処理の区間は単調時計。前端はuser・sys、process、壁時計の順、後端は逆順。C＝U＋S、R＝W−C。Rには読取り差やスケジューリングも含まれる。子プロセスのCPUは別。前後の負荷、空き容量、負のR、全通知、実行と残件の生データは再現ZIPへ収録した。</p>"
    )
    add("<p>" + msg["cost"] + "</p>")
    mm = rows(s / "overhead.csv")
    add(
        table(
            "短縮対|計装なし 秒|計装あり 秒|差 ms",
            [
                [name + str(i), fmt(b), fmt(t), diff((t - b) * 1000, 2)]
                for name, i, b, t in [
                    ("09.6 / ", q["pair"], float(q["without_s"]), float(q["with_s"]))
                    for q in rows(p / "overhead.csv")
                ]
                + [
                    (
                        "09.7 / " + label + " / ",
                        i,
                        *[
                            float(pick(mm, arm=k, pair=i, on=v)["W"])
                            for v in (False, True)
                        ],
                    )
                    for k, label in (("B", "C2"), ("A2", "A2"))
                    for i in (1, 2)
                ]
            ],
        )
    )
    add(
        table(
            "方式|警戒 ms|重大 ms|警報まで p50 ms|同 p95 ms|同 最大 ms",
            [
                [
                    a,
                    fmt(models[k]["warning_ms"]),
                    fmt(models[k]["critical_ms"]),
                    *[
                        fmt(
                            float(
                                np.quantile(
                                    [
                                        float(v["latency_ms"])
                                        for v in fetch(pts, arm=k)
                                        if v["ta"]
                                    ],
                                    q,
                                )
                            ),
                            4,
                        )
                        for q in [0.5, 0.95, 1]
                    ],
                ]
                for a, k in [("C2", "B"), ("A2", "A2")]
            ],
        )
    )
    add(
        '<p class="sub">警報までの時間は確定端点から外部FDへの書出し完了まで。8方式の計算を含む。下流での配送時間は含めない。平常と刺激は合成入力で同じ処理を使い、悪化は別プロセスのCPU競合で生じさせた。CPU時間や刺激予定を正解にしていない。</p>'
    )
    add(
        "<p>95%区間は位相試験で対応ブロックのt区間、警報の差で8ブロックを単位とした1万回の百分位ブートストラップ。4経路の各2反復は同一ホストを共有する。低頻度誤警報の保証、未知ホストへの移送、製品性能は未実証。装置・順序効果も分離しきれない。</p></section>"
    )
    add(
        '<section id="sealed"><h2><span>05</span>SONAR-10　未開封のまま引き渡す</h2><p>'
        + pred["scope"]
        + "</p>"
    )
    for u in pred["tests"]:
        add(
            "<h3>"
            + u["name"]
            + "</h3><p>"
            + u["expected"]
            + '</p><p class="sub">'
            + u["reject"]
            + "</p>"
        )
    add('<p class="sub">' + pred["alignment"] + pred["decision_detail"] + "</p>")
    add('<p class="note">' + pred["limits"] + "</p></section>")
    add('<section id="examples"><h2><span>06</span>その時点で見分けられたか</h2>')
    add(
        '<p>横軸を警報時刻0秒に固定。上段は独立サービス側で完了した区間の所要時間、下段は指標とその閾値の比。破線は重大水準と発報閾値。青い上段と事後に確定するラベルは検知器に渡していない。見逃しは重大区間開始が0秒。</p><button type="button" aria-pressed="false" onclick="this.setAttribute(\'aria-pressed\',document.body.classList.toggle(\'hide\'))">未来と事後ラベルの表示を切替</button>'
    )
    ex = d["examples"]
    add("<h3>C2　主候補 div</h3>")
    add(
        "<p>事前指定した最良の成功例は該当なし。下の左は参考として、重大開始後に最も遅れが短かった例。右は平常で最も早く出た警報。両方とも成功に数えていない。</p>"
    )
    closest = min(
        fetch(links, arm="B", method="div", kind="active", status="late"),
        key=lambda r: -float(r["L2_s"]),
        default=None,
    )
    shown = dict(ex[0], best=closest)
    add(pair_view(shown, pts, events, runs, models["B"]))
    add(
        table(
            "警報が出た時点|完了確定数|div ms|直前W ms|直前C ms|直近4点 ΣR/ΣW|累積R ms",
            [
                [
                    v["id"],
                    v["known_n"],
                    fmt(v["div"]),
                    fmt(v["last_W_ms"]),
                    fmt(v["last_C_ms"]),
                    pct(v["share"]),
                    fmt(float(v["sum_W_ms"]) - float(v["sum_C_ms"])),
                ]
                for v in reversed(fetch(rows(s / "examples.csv"), method="div"))
            ],
        )
    )
    add(
        '<p class="sub">事後に最短遅延を選んだ例示。右の平常条件にも自然群の事象が記録されたが、発報はその区間が終わった約0.477秒後で、どの事象とも対応しない。</p>'
    )
    if not (ex[0]["best"] and ex[0]["false"]):
        second = next((q for q in ex if q["best"] and q["false"]), None)
        if second:
            add(
                "<h3>参考　同一方式で両例がある "
                + second["method"]
                + "</h3>"
                + pair_view(second, pts, events, runs, models["B"])
            )
    add('<p class="lead">' + msg["examples"] + "</p></section>")
    add(
        "<footer>NSAD Control　·　09.6 / 09.7　·　前向き探索　·　基準 ba346f1049eff6126348c4763676d0dd21f6ff21<br>再集計と拡大表示には同梱のCSVを利用できます。外部通信なし。</footer></main></html>"
    )
    file.write_text(chr(10).join(a) + chr(10))


if __name__ == "__main__":
    report(Path(sys.argv[1]), Path(sys.argv[2]))
