"""Generate a standalone report from measured rows. No external assets."""

from pathlib import Path
from html import escape
import re
import json
import numpy as np
import pandas as pd
from collect import out, plan, root
from analyse import ARM, F, TARGET


def read(name):
    return pd.read_csv(
        out / (name + ".csv"), dtype={"family": str, "left": str, "right": str}
    )


def table(names, rows):
    return (
        '<div class="table"><table><thead><tr>'
        + "".join("<th>" + k + "</th>" for k in names.split("|"))
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in rows
        )
        + "</tbody></table></div>"
    )


def fmt(x, k=3):
    return f"{x:,.{k}f}" if pd.notna(x) else "—"


def line(x, y, u, v, c="#d5e2e8", w=1):
    return f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{u:.1f}" y2="{v:.1f}" stroke="{c}" stroke-width="{w}"/>'


def label(x, y, s, anc="middle"):
    return f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anc}">{escape(str(s))}</text>'


def pic(svg, w, h, title):
    return f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{escape(title)}">{svg}</svg>'


def dot(x, y, r, c, title):
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{c}" opacity=".88"><title>{escape(str(title))}</title></circle>'


palette = ["#be5023", "#116c9b", "#047661", "#75539f"]


def chart(lines, title, unit, axislabel, xt=None):
    x0 = 55
    x1 = 451
    h = 304
    count = len(lines[0][1])
    maxy = max(max(vals) for _, vals in lines) * 1.07
    y = lambda f: 234 - 162 * f / maxy
    x = lambda j: x0 + (x1 - x0) * j / (count - 1)
    svg = label(4, 17, title + "  ·  " + unit, "start")
    for a in np.linspace(0, maxy, 5):
        svg += line(x0, y(a), x1, y(a)) + label(
            x0 - 9, y(a) + 4, f"{a:.0f}" if maxy > 12 else f"{a:.2f}", "end"
        )
    for a in [0, count // 2 - 1, count - 1] if xt is None else range(count):
        svg += label(x(a), 255, xt[a] if xt else str(a + 1))
    for m, (g, vals) in enumerate(lines):
        color = palette[m]
        svg += line(15 + m * 111, 43, 36 + m * 111, 43, color, 3) + label(
            42 + m * 111, 48, g, "start"
        )
        pts = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(vals))
        svg += f'<polyline points="{pts}" stroke="{color}" fill="none" stroke-width="2.25"/>'
        if count < 10:
            for i, v in enumerate(vals):
                svg += dot(x(i), y(v), 4, color, f"{g} {xt[i]} → {v:.4f}")
    return pic(svg + label(253, 285, axislabel), 480, h, title)


def forest(q):
    rows = q[(q.group == "I") & (q.target == "wall_s")].sort_values(
        ["arm", "left", "right"]
    )
    lo = (np.floor(min(0.9, rows.lo90.min()) * 20) - 1) / 20
    hi = (np.ceil(max(1.1, rows.hi90.max()) * 20) + 1) / 20
    x = lambda v: 128 + 596 * (v - lo) / (hi - lo)
    s = f'<rect x="{x(0.95):.1f}" y="8" width="{x(1.05) - x(0.95):.1f}" height="366" fill="#dbf3ed"/>'
    for v in (
        np.arange(round(lo * 20), round(hi * 20) + 1, 1 if hi - lo < 0.51 else 2) / 20
    ):
        s += line(x(v), 8, x(v), 374) + label(x(v), 397, f"{v:.2f}")
    s += line(x(1), 8, x(1), 374, "#50787b", 1.5)
    for i, r in enumerate(rows.itertuples()):
        y = 22 + i * 30
        c = palette[2 if r.eq5 else 0]
        s += label(6, y + 4, f"{names[r.arm]}   {r.left} / {r.right}", "start")
        s += line(x(r.lo90), y, x(r.hi90), y, c, 2) + dot(x(r.ratio), y, 4, c, r.ratio)
        s += label(749, y + 4, f"{r.ratio:.3f}  [{r.lo90:.3f}, {r.hi90:.3f}]", "start")
    return pic(s, 932, 413, "各方式における経路間の総時間比と90%区間")


def scatter(rows, select):
    # Sign prediction without clipping. Scatter is A2 minus C2 in seconds.
    s = ""
    scale = max(abs(rows.actual).max(), abs(rows[select]).max(), 0.1) * 1.10
    x = lambda v: 256 + 173 * v / scale
    y = lambda v: 201 - 173 * v / scale
    s += '<rect x="83" y="201" width="173" height="173" fill="#e4f5ef"/><rect x="256" y="28" width="173" height="173" fill="#e4f5ef"/>'
    for v in [-scale, 0, scale]:
        s += (
            line(x(v), 28, x(v), 374)
            + line(83, y(v), 429, y(v))
            + label(x(v), 395, fmt(v, 1))
            + label(72, y(v) + 4, fmt(v, 1), "end")
        )
    s += line(83, 374, 429, 28, "#506a7e", 1.4)
    for _, r in rows.iterrows():
        s += dot(
            x(r.actual),
            y(r[select]),
            4.2,
            palette[1] if r.actual * r[select] > 0 else palette[0],
            f"{r['case']}  実測 {r.actual:+.3f}  予測 {r[select]:+.3f}",
        )
    s += label(256, 417, "実測差  s") + label(5, 18, "予測差  s", "start")
    return pic(s, 476, 429, "総時間の実測差と予測差")


names = {"A2": "A2", "B": "C2"}
jp = {
    "wall_s": "総時間",
    "pause_s": "停止合計",
    "logical_B": "論理量",
    "p95_ms": "停止p95",
    "pause_cpu_s": "停止CPU",
    "cpu_s": "CPU合計",
}
foldnames = {
    "primary": "両端＋断続",
    "scale": "規模保持",
    "family": "経路保持",
    "c25_historical": "C2.5 移送",
    "c25_pre": "C2.5 事前蓄積",
    "c25_mixed": "C2.5 混在",
    "c25_detail": "C2.5 詳細計時",
    "fit_only": "全点適合",
}


def eq(b):
    return '<span class="yes">内</span>' if b else '<span class="no">保留</span>'


def main():
    m = read("series")
    q = read("ratios")
    ctr = read("coefficients")
    metric = read("metrics")
    direction = read("direction")
    gap = read("advantages")
    col = read("collinearity")
    df = read("trials")
    pts = read("points")
    dec = json.loads((out / "decision.json").read_text())
    info = json.loads((root / "environment.json").read_text())
    p = []
    add = p.append
    s1 = m[m.group == "I"].sort_values(["arm", "family"])
    s2 = m[m.group == "II"].sort_values(["arm", "D"])

    def ratio(group, a, target, left, right):
        return q[
            (q.group == group)
            & (q.arm == a)
            & (q.target == target)
            & (q.left == left)
            & (q.right == right)
        ].iloc[0]

    def pair(t):
        return f"{t.ratio:.3f} [{t.lo90:.3f}, {t.hi90:.3f}]"

    def hit(split, name="initial_M2_M3", target="wall_s"):
        row = direction[
            (direction.split == split)
            & (direction.target == target)
            & (direction.model == name)
        ].iloc[0]
        return f"{row.correct}/{row.cases}"

    def scores(split, name, arm, target):
        return metric[
            (metric.split == split)
            & (metric.target == target)
            & (metric.arm == arm)
            & (metric.model == name)
        ].iloc[0]

    def show_cases(t):
        return table(
            "方式|経路 / Dⱼ|ℋ|𝒟|総時間 s|停止合計 s|p50 ms|p95 ms|最大 ms|論理 MB|OS MB",
            [
                [
                    names[r.arm],
                    r.family,
                    fmt(r.H, 0),
                    fmt(r.D, 0),
                    fmt(r.wall_s),
                    fmt(r.pause_s),
                    fmt(r.p50_ms, 2),
                    fmt(r.p95_ms, 2),
                    fmt(r.max_ms, 2),
                    fmt(r.logical_B / 1e6),
                    fmt(r.os_write_B / 1e6),
                ]
                for r in t.itertuples()
            ],
        )

    add(f"""<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NSAD C2.6 ｜ タグ履歴と保存コスト</title>
    <style>{Path("style.css").read_text()}</style><header><div><div class="id">NSAD CONTROL  /  C2.6　 ·　 ISSUE #76</div><h1>同じ最終状態に至る、異なる保存コスト</h1>
    <p>全件を保存する A2 と、診断件数の差分を確定する C2。診断タグが増えた順番と、書き直すキー数を独立に変えた。</p>
    <div class="id">LINUX　/　46 条件　/　{len(df)} 走行　/　単一 writer・合成 HOLD</div></div></header>
    <main><nav><a href="#one">成長経路</a><a href="#two">更新種類数</a><a href="#three">未知系列</a><a href="#fit">係数と残差</a><a href="#limits">範囲と制約</a></nav>
    <section><div class="label">RESULTS</div><h2>どこまで予測できたか</h2>""")
    if (
        json.loads((root / "start.json").read_text())["utc_start_ns"]
        == 1798804830953493510
    ):
        answers = (
            Path("README.md")
            .read_text()
            .split("## 六つの問いへの回答")[1]
            .split("## 適用範囲")[0]
        )
        items = [
            re.sub(r"\*\*(.*?)\*\*", r"<strong>\1</strong>", escape(t[3:]))
            for t in answers.splitlines()
            if re.match(r"^[1-6]\. ", t)
        ]
        assert len(items) == 6
        add(
            "<details open><summary>六つの問いへの回答</summary><ol>"
            + "".join("<li>" + t + "</li>" for t in items)
            + "</ol></details>"
        )
    a = ratio("I", "A2", "wall_s", "B", "D")
    b = ratio("I", "B", "wall_s", "B", "D")
    add(
        f"""<p class="lead">主要比較の中央集中 B ÷ 両端集中 D は、A2 が {pair(a)}、C2 が {pair(b)}。角括弧は対応比の90%区間。±5%の同等性は A2 が{"成立" if a.eq5 else "保留"}、C2 が{"成立" if b.eq5 else "保留"}。</p>"""
    )
    for arm, model, label in [
        ("A2", "M2", "累積種類数の和 ℋ"),
        ("B", "M3", "更新種類数の和 𝒟"),
    ]:
        text = []
        for target in TARGET:
            s = scores("primary", model, arm, target)
            text.append(
                f"{jp[target]} {fmt(s.MAE / 1e6, 6)} MB"
                if target == "logical_B"
                else f"{jp[target]} {fmt(s.MAE)} 秒"
            )
        add(
            f"<p><strong>{names[arm]}・{model}</strong>　操作数、確定回数、{label}で推定。主保持10条件の平均絶対誤差は、{'、'.join(text)}。</p>"
        )
    add(
        f"""<aside>初期モデルで総時間の優位方向が合ったのは、主保持 {hit("primary")}、規模保持 {hit("scale")}、C2.5への移送 {hit("c25_historical")}。同じ方式が全勝する集合では、方向の正答率だけで選択能力を評価できない。</aside></section>"""
    )
    add(
        '<section id="one"><div class="label">01　｜　経路を変える</div><h2>1万種類をどの時点で追加したか</h2><p>204,800操作、2,048操作ごとに100回。計時前に1種類を登録。全経路で最終10,001種類、更新合計10,100。参照モデル上はすべて未知のため、登録済みのキーもHOLDになる。</p>'
    )
    paths = [("前方 A", "A"), ("中央 B", "B"), ("後方 C", "C"), ("両端 D", "D")]
    add(
        '<figure class="grid">'
        + chart(
            [
                (
                    name,
                    np.array(
                        next(
                            t["Kj"]
                            for t in plan["cases"]
                            if t["study"] == "I" and t["family"] == key
                        )
                    )
                    / 1000,
                )
                for name, key in paths
            ],
            "各確定時点の累積種類数",
            "千種類",
            "確定番号",
        )
        + chart(
            [
                (
                    name,
                    pts[
                        pts.id.str.startswith("I-I-" + key + "-")
                        & pts.id.str.endswith("A2-1")
                    ]
                    .groupby("j")
                    .logical_B.median()
                    .cumsum()
                    .values
                    / 1e6,
                )
                for name, key in paths
            ],
            "A2 の累積論理書込み",
            "MB",
            "確定番号",
        )
        + "</figure>"
    )
    ten = read("ten_cut_profile")
    add(
        '<h3>確定10回ずつの停止時間の推移</h3><div class="grid">'
        + "".join(
            chart(
                [
                    (
                        name,
                        ten[(ten.arm == arm) & (ten.family == key)].pause_ms.to_numpy(),
                    )
                    for name, key in paths
                ],
                names[arm] + " の確定1回当たり",
                "ms",
                "10回ごとの区分",
            )
            for arm in ARM
        )
        + '</div><p class="note">各走行で10確定ごとの平均時間を求め、12組の中央値を表示した。経路ごとの形と、停止合計の同等性は分けて評価する。</p>'
    )
    add(show_cases(s1))
    add(
        '<p class="note">各欄は12試行の中央値。p50・p95・最大は1走行内の確定呼出し時間を集約後、走行間で中央値を採用した。OSはLinuxのプロセス別write_bytes差。MBは百万バイト。</p>'
    )
    add("<h3>判別実験　同じℋで経路が異なる2系列</h3>")

    def rows(r):
        return [
            [
                names[t.arm],
                jp[t.target],
                pair(t),
                fmt(t.lo95) + " – " + fmt(t.hi95),
                eq(t.eq2),
                eq(t.eq5),
                eq(t.eq10),
            ]
            for t in r.itertuples()
        ]

    add(
        table(
            "方式|対象|比と90%区間|95%区間|±2%|±5%|±10%",
            rows(
                q[
                    (q.group == "I")
                    & (q.left == "B")
                    & (q.right == "D")
                    & q.target.isin(jp)
                ]
            ),
        )
    )
    add(
        "<p>比は同じCPU・反復内で取った対数比の平均を指数変換。表中の中央値同士の比とは異なる。「内」は90%区間が両側とも許容範囲内。時間は片側5%の対応TOST。固定バイト数では実数比の範囲確認だけを行う。</p>"
    )
    add(
        "<figure>"
        + forest(q)
        + "<figcaption>総時間比の90%区間。薄緑は±5%。縦線の左では左側経路が速い。</figcaption></figure>"
    )
    add(
        table(
            "方式|対象|±2% 内|±5% 内|±10% 内",
            [
                [
                    names[arm],
                    jp[target],
                    *[f"{int(t['eq' + str(k)].sum())}/6" for k in (2, 5, 10)],
                ]
                for (arm, target), t in q[
                    (q.group == "I") & q.target.isin(TARGET)
                ].groupby(["arm", "target"])
            ],
        )
    )
    add(
        "<p>全6対の成立を全経路同等の条件とした。比較単位は独立に起動した12組。100確定を独立標本には数えない。個別の方向区間は多重比較調整前。保留は非同等の確証でもない。</p></section>"
    )
    add(
        '<section id="two"><div class="label">02　｜　更新対象を変える</div><h2>全件数を固定し、区間ごとの種類数だけを増やす</h2><p>全2,048種類を事前登録し、262,144操作・128確定。16〜2,048の5条件では全タグが最終129回。1種類だけの条件は128タグへの集中で、末尾タグと遷移数も異なる。両端を比べる際はこの違いが残る。</p>'
    )
    add(
        '<div class="grid">'
        + "".join(
            chart(
                [(names[a], s2[s2.arm == a][col].to_numpy() / unit) for a in ARM],
                title,
                u,
                "区間の更新種類数（離散条件）",
                list(s2[s2.arm == "A2"].family),
            )
            for col, title, unit, u in [
                ("pause_s", "停止合計", 1, "秒"),
                ("logical_B", "論理書込み", 1e6, "MB"),
            ]
        )
        + "</div>"
    )
    add(show_cases(s2))
    for low in ["1", "16"]:
        add(
            f"<h3>Dⱼ = {low} ÷ 2,048</h3>"
            + table(
                "方式|対象|比と90%区間|95%区間|±2%|±5%|±10%",
                rows(
                    q[
                        (q.group == "II")
                        & (q.left == low)
                        & (q.right == "2048")
                        & q.target.isin(TARGET)
                    ]
                ),
            )
        )
    add("</section>")
    add(
        '<section id="three"><div class="label">03　｜　系列と規模を保持</div><h2>見ていない経路に移す</h2><p>各入力系列の試行中央値を等重みで使用。実験Ⅲは98,304、303,104、999,424操作と、1,024・2,048・8,192間隔の組合せで、各3組。前方、均等、後方、断続の4種類。主保持は実験Ⅰの両端集中と実験Ⅲの断続9系列の全体で、残り36系列から推定した。</p>'
    )
    add(
        "<p>規模保持では実験Ⅲの各Nを丸ごと除外。経路保持は実験Ⅲの各経路をまとめて除外し、実験Ⅰに対応する経路があれば訓練から外した。C2.5は全46条件で学習した式を過去の別測定に当てた。各分割の結果は重複するため合算しない。</p>"
    )
    add(
        table(
            "分割|系列数|実測A2優位|実測C2優位|M2対M3|M0|M1|M2|M3|M4|M5参考",
            [
                [
                    foldnames[sp],
                    int(t.cases),
                    int(t.A2_faster),
                    int(t.C2_faster),
                    *[hit(sp, n) for n in ["initial_M2_M3", *F]],
                ]
                for sp in foldnames
                for t in [
                    direction[
                        (direction.split == sp)
                        & (direction.target == "wall_s")
                        & (direction.model == "initial_M2_M3")
                    ].iloc[0]
                ]
            ],
        )
    )
    add(
        '<p class="note">初期式はA2にM2、C2にM3を適用。他列は両方式に同名のモデル。実測優位は各ペアの壁時計差の中央値の符号。小差も含む。M5は実測ペイロードを使うため事前予測の対象外。「全点適合」は訓練内。</p>'
    )
    add(
        '<div class="grid">'
        + "".join(
            "<figure><strong>"
            + foldnames[sp]
            + "</strong>"
            + scatter(
                gap[(gap.split == sp) & (gap.target == "wall_s")], "initial_M2_M3"
            )
            + "</figure>"
            for sp in ["primary", "scale"]
        )
        + '</div><p class="note">A2 − C2。正ならC2が速い。対角線上は予測と実測の差が一致。薄緑は方向一致。点にカーソルを置くと系列名と時間差が読める。</p>'
    )
    add(
        "<h3>主保持の誤差</h3><p>M0は操作数だけ。M1は操作数・確定回数・最終K。M2は最終Kをℋへ、M3は𝒟へ置き換える。M4は操作数・確定回数・ℋ・𝒟。M5はさらに実測ペイロード累計を使う。</p>"
    )

    def errors(sp):
        return table(
            "方式|式|総時間 MAE s|RMSE s|R²|停止 MAE s|RMSE s|R²|量 MAE MB|RMSE MB|R²",
            [
                [
                    names[a],
                    md,
                    *[
                        fmt(v, 4)
                        for col in TARGET
                        for u in [scores(sp, md, a, col)]
                        for v in [
                            u.MAE / (1e6 if col == "logical_B" else 1),
                            u.RMSE / (1e6 if col == "logical_B" else 1),
                            u.R2,
                        ]
                    ],
                ]
                for a in ARM
                for md in F
            ],
        )

    add(errors("primary"))
    add(
        '<p class="note">R²は保持した予測を連結し、保持先の全平均からの二乗和で規格化した。変動ゼロは算出不能。負値は保持先平均より二乗誤差が大きい。M5による書込みの説明には目的変数の一部が含まれる。</p>'
    )
    for sp in ["family", "scale", "c25_historical", "fit_only"]:
        add(
            "<details><summary>"
            + foldnames[sp]
            + " の誤差</summary>"
            + errors(sp)
            + "</details>"
        )
    add("</section>")
    add(
        '<section id="fit"><div class="label">04　｜　何が残るか</div><h2>係数と説明しきれない差</h2><p>切片なし最小二乗。数値安定のため列の長さを1にして解き、元の単位に戻した。全46系列の再標本化2,000回による係数の百分位区間。両方式で同じ入力系列の抽出を共有する。設計点の選び方に対する感度を示し、このホスト以外での精度保証には使わない。</p>'
    )
    primary = ctr[
        ((ctr.arm == "A2") & (ctr.model == "M2"))
        | ((ctr.arm == "B") & (ctr.model == "M3"))
    ]
    add(
        table(
            "方式|目的変数|単位|項|係数|95%下限|95%上限|ランク不足",
            [
                [
                    names[t.arm],
                    jp[t.target],
                    "B" if t.target == "logical_B" else "µs",
                    t.feature,
                    *[
                        fmt(v * (1 if t.target == "logical_B" else 1e6), 4)
                        for v in [t.estimate, t.lo95, t.hi95]
                    ],
                    t.rank_dropped,
                ]
                for t in primary.itertuples()
            ],
        )
    )
    add(
        table(
            "方式|式|列正規化後の条件数|最大VIF|対象列",
            [
                [
                    names[a],
                    md,
                    fmt(t.uncentered_scaled_condition.iloc[0], 1),
                    fmt(t.centered_vif.max(), 2),
                    t.loc[t.centered_vif.idxmax(), "feature"],
                ]
                for (a, md), t in col.groupby(["arm", "model"])
            ],
        )
    )
    add(
        "<p>論理量は A2 が Σ v2サイズ ＋ 105M ＋ 40M(M+3) バイト。事前登録の受領も毎回含む。C2 は Σ 動的状態サイズ ＋ 24𝒟 ＋ 128M バイト。受領と位置を含む論理的な量で、SQLiteのページ・索引・WAL回収や媒体の書込み増幅は含めない。A2の受領再保存には二次項がある。M2がそのまま厳密式にはならない。</p>"
    )
    fam = read("residual_family")
    add(
        "<h3>経路を一つずつ保持したときの総時間の残差</h3>"
        + table(
            "方式|式|保持した経路|件数|平均 s|中央値 s|最小 s|最大 s",
            [
                [
                    names[r.arm],
                    r.model,
                    r.family,
                    r.size,
                    *[fmt(v) for v in [r.mean, r.median, r.min, r.max]],
                ]
                for r in fam[
                    (fam.split == "family")
                    & (fam.target == "wall_s")
                    & (
                        ((fam.arm == "A2") & (fam.model == "M2"))
                        | ((fam.arm == "B") & (fam.model == "M3"))
                    )
                ].itertuples()
            ],
        )
    )
    add(
        "<p>残差は実測−予測。時系列順に履歴が大きい区間がどこに現れるか、タグ切替回数、整数・辞書の符号長、CPU時間と壁時間の差は同じ説明変数でも変わり得る。関連の強さは residual_corr.csv に記録した。目的変数を含む計測量との相関から原因を断定しない。GC、辞書の内部確保量、個別のWAL回収時刻は計時中に取得していない。</p></section>"
    )
    add(
        '<section id="limits"><div class="label">05　｜　測定範囲</div><h2>何を同じにしたか</h2>'
    )
    add(
        "<p>固定C2.5の全件v2容器と事前予約版C2を使用。A2は同一FSの一時ファイルを明示同期、置換、親ディレクトリ同期。C2は件数差分・状態・位置・受領を同一のWAL取引で確定。受領は事前分も含む全区間で、開始位置・終了位置・入力内容を照合。外部モデルは双方共通。物理電源断での等価性は未検証。</p>"
    )
    add(f"""<p>{info["system"]} {info["kernel"]} / {info["fs"]} / CPython {info["python"]} / SQLite {info["sqlite"]}。WAL、synchronous=2、fullfsync=1、標準の自動回収1,000ページ。LinuxでmacOSのF_FULLFSYNCは使わない。別プロセス・新規保存先、コア固定、各CPUに1走行、最大3並行。ホストとストレージの競合を含む。再現用の実行順序は plan.json に収録。</p>
    <p>計時は事前登録後の最初の操作から最後の確定応答まで。確定停止は内数で、状態抽出・直列化・同期等を含む。入力生成・記録ファイル出力・復元・終了処理は外側。原記録の主測定は{len(df[df.group != "LOG"])}走行、追加の計測負荷比較は12走行。準備・検算・並行処理を含む全体の経過は {dec["elapsed_wall_s"] / 60:.1f} 分、主測定論理書込み合計は {df[df.group != "LOG"].logical_B.sum() / 1e9:.3f} GB。</p>""")
    log = read("overhead")
    add(
        "<h3>計測ログあり・なしの別走行</h3>"
        + table(
            "方式|組|あり s|なし s|相対変化 %",
            [
                [
                    names[r.arm],
                    r.rep,
                    fmt(r.instrumented_s),
                    fmt(r.plain_s),
                    fmt(r.change_pct, 2),
                ]
                for r in log.itertuples()
            ],
        )
    )
    add(
        "<p>各3組のみ。ホストの変動も含む比較で、主測定の値から差し引いていない。実験ⅠのB系列で比較した。</p>"
    )
    add(
        "<p>全走行について確定位置、HOLD総数、全タグ別件数、正規化した復元状態、復元後の次の支持済み判定を照合した。入力順によって受領内容が変わるため、異なる経路どうしの受領ハッシュ一致は要求しない。本実験は各行の全出力の再監査、製品設定の選択や変更、自動切替を含まない。</p></section>"
    )
    add(
        "<footer>NSAD C2.6　·　基準 "
        + plan["base"]
        + "　·　実測の範囲は短い未知タグと固定モデルに限る。</footer></main></html>"
    )
    (out / "report.html").write_text("\n".join(p))


if __name__ == "__main__":
    main()
