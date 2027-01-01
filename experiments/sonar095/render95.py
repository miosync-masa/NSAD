"""Render an offline report from public clock aggregates only."""

from html import escape
import sys
from pathlib import Path
from common import rows, load, PRE, AD, NEW, FIT, ARMS, mean
import json


def f(x, n=3, sign=True):
    return format(float(x), ("+" if sign else "") + "." + str(n) + "f").replace(
        "-", "−"
    )


def val(x, n=3):
    return f(x, n, False)


def interval(c, n=3):
    return f(c["low"], n) + " 〜 " + f(c["high"], n)


def fmt(c, n=3):
    return f(c["mean"], n) + " [" + interval(c, n) + "]"


def table(keys, lines, highlight=()):
    body = (
        '<div class="scroll"><table><thead><tr>'
        + "".join("<th>" + escape(k) + "</th>" for k in keys.split("|"))
        + "</tr></thead><tbody>"
    )
    for i, v in enumerate(lines):
        assert len(v) == len(keys.split("|"))
        body += (
            ('<tr class="focus">' if i in highlight else "<tr>")
            + "".join("<td>" + escape(str(s)) + "</td>" for s in v)
            + "</tr>"
        )
    return body + "</tbody></table></div>"


def pick(items, **cond):
    matches = [e for e in items if all(str(e[k]) == str(v) for k, v in cond.items())]
    assert len(matches) == 1, cond
    return matches[0]


def forest(values, dots, unit, margin, digits):
    # symmetric shared scale. Horizontal intervals show individual t intervals.
    low, high = 200, 726
    m = (
        max(
            [abs(float(r[a])) for label, r in values for a in ["low", "high"]]
            + [margin]
            + [abs(x) for xs in dots for x in xs]
        )
        * 1.06
    )

    def x(k):
        return (low + high) / 2 + (high - low) * 0.5 * float(k) / m

    h = 70 + len(values) * 62
    svg = [
        f'<div class="scroll"><svg viewBox="0 0 980 {h}" role="img" aria-label="対応差と95%区間"><rect x="{x(-margin)}" width="{x(margin) - x(-margin)}" y="20" height="{h - 55}" fill="#e1f5f0"/>'
    ]
    for i in [-2, -1, 0, 1, 2]:
        v = i * 0.5 * m
        a = x(v)
        c = "#58717b" if i == 0 else "#d8e1e5"
        svg.append(
            f'<path d="M{a} 20 V{h - 35}" stroke="{c}"/><text x="{a}" y="{h - 10}" text-anchor="middle">{val(v, digits - 1)} {unit}</text>'
        )
    for j, ((label, r), vec) in enumerate(zip(values, dots, strict=True)):
        y = 46 + j * 62
        color = (
            "#0a786a"
            if float(r["low"]) > 0
            else "#b04e2d"
            if float(r["high"]) < 0
            else "#275679"
        )
        l, u, c = x(r["low"]), x(r["high"]), x(r["mean"])
        svg.append(
            f'<text x="9" y="{y + 4}">{escape(label)}</text><path d="M{l} {y}H{u} M{l} {y - 6}v12 M{u} {y - 6}v12" stroke="{color}" stroke-width="3"/><circle cx="{c}" cy="{y}" r="6" fill="{color}"/><text x="747" y="{y + 4}">{fmt(r, digits)}</text>'
        )
        for v in vec:
            svg.append(
                f'<circle cx="{x(v)}" cy="{y + 15}" r="3.7" fill="#fff" stroke="{color}" stroke-width="1.6"><title>{f(v, digits + 1)}</title></circle>'
            )
    return "".join(svg) + "</svg></div>"


def choice(id, name, opts):
    return (
        "<label>"
        + name
        + f'<select id="{id}">'
        + "".join(f'<option value="{v}">{s}</option>' for v, s in opts)
        + "</select></label>"
    )


def traces(points, bs, labels):
    controls = (
        choice("block", "ブロック", [(v, v) for v in bs])
        + choice("compare", "差", [(c, c) for c in labels])
        + choice("phase", "区間", [("outside", "確定の直前"), ("inside", "確定内")])
        + choice("metric", "時計", [(m, m) for m in "WUSCR"])
        + choice("kind", "表示", [("raw", "点別差"), ("sum", "累積差")])
    )
    data = {b: {} for b in bs}
    for b in bs:
        for phase in ["inside", "outside"]:
            d = data[b][phase] = {}
            g = [v for v in points if v["block"] == b and v["phase"] == phase]
            for m in "WUSCR":
                d[m] = {
                    label: [float(v[m]) for v in g if v["label"] == label]
                    for label in AD
                }
                assert all(len(a) == 123 for a in d[m].values())
    return (
        controls
        + f"""<div class="scroll"><svg id="trace" viewBox="0 0 980 340" role="img" aria-label="各確定の時間差"></svg></div>
    <input id="j" type="range" aria-label="確定番号" min="1" max="123" value="1"><div id="tip"></div>
    <script type="application/json" id="traces">{json.dumps(data, separators=(",", ":"))}</script>
    <script>{Path("charts.js").read_text()}</script>"""
    )


def render(root, out):
    def get(name):
        return rows(root / (name + ".csv"))

    score = load(root / "decision.json")
    ar = score["AD"]
    main = ar["outside_W"]
    prim = main["P3-P4"]
    e = score["E"]["primary"]
    blocks = get("blocks")
    runs = get("AD_runs")
    b = [q["block"] for q in blocks if q["metric"] == "outside_W"]
    contrasts = get("contrasts")
    labels = list(main)
    ad = score["sizing"]["AD"]
    es = score["sizing"]["E"]
    env = load("environment.json")
    msg = load("interpretation.json")
    a = []

    def add(s):
        a.append(s)

    add(f"""<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>保存経路とCPU時計 ｜ SONAR-09.5</title>
    <style>{Path("visual.css").read_text()}</style><main>
    <header><small>NSAD CONTROL　/　SONAR–09.5　　EXPLORATORY</small>
    <h1>保存経路を戻すと、<br>確定の外でも遅くなるか</h1>
    <p>{msg["delay"]}</p><p>{msg["clocks"]}</p><p>{msg["predict"]}</p>
    <div class="hero"><div>確定外　P3 − P4<strong>{f(prim["mean"])} s</strong><span>95%区間　{interval(prim)}</span></div>
    <div>確定外　O − T<strong>{f(main["O-T"]["mean"])} s</strong><span>95%区間　{interval(main["O-T"])}</span></div>
    <div>C2　予測誤差の改善<strong>{f(e["mean"], 4)} ms</strong><span>95%区間　{interval(e, 4)}</span></div></div>
    <nav><a href="#ad">保存負荷</a><a href="#component">時計内訳</a><a href="#timeline">時系列</a><a href="#transfer">予測</a><a href="#limits">限界</a><a href="#prediction">開封前予測</a></nav></header>""")

    add(f"""<section id="ad"><h2><i>01</i>等量の背景書込みを比較する</h2>
    <p>A2の主処理は全件新規100万種類、8,192操作ごとに確定。最後の576操作を含む123確定で毎回合計1,086,400,579 B。Oは主overlayのP0・P1平均、Tは主tmpfsのP2a・P2b平均。P3・P4の主処理はtmpfsを使い、別プロセスがそれぞれoverlay・tmpfsへ同じ予定量を書いた。</p>
    <p>各条件を1回ずつ走らせた6走行で1ブロック。正なら左の条件ほど遅い。主比較はP3−P4。白丸は個別ブロック、太線は平均の両側95% t区間、緑の帯は事前幅 ±3秒。帯内への収まりと、差の方向を別に読む。</p>""")
    add(
        forest(
            list(main.items()),
            [
                [float(t[k]) for t in blocks if t["metric"] == "outside_W"]
                for k in labels
            ],
            "s",
            3,
            2,
        )
    )
    add(
        table(
            "確定外の差（秒）|"
            + "|".join("組" + i for i in b)
            + "|平均|95%区間|SD|dz|正数|幅内",
            [
                [
                    k,
                    *[f(t[k]) for t in blocks if t["metric"] == "outside_W"],
                    f(v["mean"]),
                    interval(v),
                    val(v["sd"]),
                    f(v["dz"], 2) if v["dz"] != None else "—",
                    v["wins"],
                    "○" if v["within_margin"] else "—",
                ]
                for k, v in main.items()
            ],
            [0],
        )
    )
    add('<p class="note">' + msg["variability"] + "</p>")
    add("<details><summary>各走行の順序と主プロセスの計測値（秒）</summary>")
    add(
        table(
            "組|順|条件|全体|確定内|確定外|外 U|外 S|外 R|開始前|確定間|終端",
            [
                [
                    r["block"],
                    r["order"],
                    r["label"],
                    *[
                        val(r[k], 6 if k == "tail_W" else 3)
                        for k in (
                            "total_W",
                            "inside_W",
                            "outside_W",
                            "outside_U",
                            "outside_S",
                            "outside_R",
                            "pre_W",
                            "between_W",
                            "tail_W",
                        )
                    ],
                ]
                for r in runs
            ],
        )
    )
    add(
        '<p class="sub">開始前はループ開始から初回確定直前まで。終端は末尾確定終了からループ終了まで。子の回収と復元検査は外す。</p></details></section>'
    )

    add('<section id="component"><h2><i>02</i>主プロセスのどの時計が動いたか</h2>')
    add(
        "<p>W は経過時間、U は user、S は sys、C は U＋S。差 R＝W−C にはスケジューリングや端点の読取り差も含む。負値を残し、I/O待ちとは同一視しない。表は各ブロック差の平均［95%区間］を秒で示す。</p>"
    )
    for area, title in [("outside", "確定外"), ("inside", "確定内"), ("total", "全体")]:
        if area != "outside":
            add(f"<details><summary>{title}の対応差</summary>")
        add(
            table(
                title + "|W|U|S|R",
                [
                    [
                        k,
                        *[
                            fmt(
                                pick(contrasts, metric=area + "_" + clock, contrast=k),
                                3,
                            )
                            for clock in "WUSR"
                        ],
                    ]
                    for k in labels
                ],
                [0],
            )
        )
        if area != "outside":
            add("</details>")
    add("<p>" + msg["accounting"] + "</p>")
    add(
        "<h3>背景仕事がどこまで重なったか</h3><p>通知は確定の入口で全条件共通。子は専用ファイルを4分割で書き、ファイル同期、置換、親同期を逐次実行する。下の「内」「外」「後」は子の呼出し時間と主処理の区間の積集合。単位は秒。要求遅れはトリガから実行までの最大値。</p>"
    )
    add(
        table(
            "組|負荷|要求 B|内|外|後|最大遅れ ms|先行残 最大|終端残|回収 ms",
            [
                [
                    r["block"],
                    r["label"],
                    f"{int(r['helper_actual']):,}",
                    *[val(r["helper_" + x], 5) for x in ["inside", "outside", "after"]],
                    val(1000 * float(r["max_delay"])),
                    r["max_pending"],
                    r["uncompleted"],
                    val(1000 * float(r["join_s"])),
                ]
                for r in runs
                if r["label"] in ("P3", "P4")
            ],
        )
    )
    add(
        table(
            "組|空白開始時の両背景|区間数|重なりあり|P3−P4 秒|P3−T 秒|P4−T 秒",
            [
                [
                    r["block"],
                    "完了" if r["group"] == "complete" else "片側以上が未完",
                    r["n"],
                    r["actual_overlap_n"],
                    *[f(r[k]) if r[k] else "—" for k in ["P3-P4", "P3-T", "P4-T"]],
                ]
                for r in get("gap_groups")
            ],
        )
    )
    add(
        "<p>"
        + msg["overlap"]
        + '</p><p class="sub">共通の確定間122区間だけを事後分類。前後端を含む主判定と分けた。子が戻ってもOS内部の後処理や共有資源の影響は残り得る。子のCPU時計は別記録。</p></section>'
    )

    add('<section id="timeline"><h2><i>03</i>123点の合計と典型的な点を分けて見る</h2>')
    add(
        "<p>点別と累積、確定内とその直前の空白を切り替えられる。確定番号1は最初の8,192操作、123は端数576操作。中央の網掛けは第2区間。確定外のグラフには最後のループ復帰を含めていない。</p>"
    )
    add(traces(get("AD_phases"), b, labels))
    add("<h3>終盤の合計と中央値</h3>")
    add(
        "<p>旧09の3対目は終盤41点の確定内 O−T 合計が−0.508秒、点ごとの差の中央値は＋19.18 msで、正22点。新規は同じ41点分割の全区間を残した。Gは各条件で111〜122の中央値から1〜12の中央値を引き、対比を取った値。最後の端数はGからのみ外す。</p>"
    )
    rows3 = get("thirds")
    gs = get("G")
    add(
        table(
            "組|区間|対比|終盤合計 秒|中央値 ms|正|負|同|G差 秒",
            [
                [
                    r["block"],
                    "内" if r["phase"] == "inside" else "外",
                    r["contrast"],
                    f(r["total"]),
                    f(float(r["median"]) * 1000, 2),
                    r["positive"],
                    r["negative"],
                    r["ties"],
                    f(
                        pick(gs, block=r["block"], phase=r["phase"], metric="W")[
                            r["contrast"]
                        ]
                    ),
                ]
                for r in rows3
                if r["metric"] == "W"
                and r["third"] == "3"
                and r["contrast"] in ("O-T", "P3-P4")
            ],
        )
    )
    add("<p>" + msg["third"] + "</p></section>")

    add(
        '<section id="transfer"><h2><i>04</i>停止履歴にCPU時計を足すと、次の停止が読めるか</h2>'
    )
    add(
        "<p>予測する量は次の確定内W（ms）。初回を除く各63点に対し、前回までの累積と直前増分だけを与えた。Wの予測誤差からW＋Cの予測誤差を引く。正なら改善。係数は旧08の前方・均等・後方各3走行で固定した。</p>"
    )
    legacy = rows("prior/legacy_mae.csv")
    add("<h3>既読の6走行ずつで計算を再現</h3>")
    oldtable = []
    for a0 in ARMS:
        sub = [q for q in legacy if q["arm"] == a0]
        oldtable.append(
            [
                "C2" if a0 == "B" else a0,
                *[val(mean(float(q[m]) for q in sub), 4) for m in ["C", "W", "WC"]],
                f(mean(float(q["gain"]) for q in sub), 4),
                str(sum(float(v["gain"]) > 0 for v in sub)) + "/6",
            ]
        )
    add(table("旧中央・漸増|C|W|W＋C|改善 ms|勝", oldtable))
    add(
        "<h3>未使用の成長経路へ移送</h3><p>65,536操作、初期1種類から8,192種類を追加。1,024操作ごとに64確定。bowは山型、twinは二山、fallは漸減。白丸1個は1反復、3経路の平均を主単位とした。緑の帯は ±0.05 ms。経路ごとの区間は副次解析。</p>"
    )
    mae = get("MAE")
    mr = get("MAE_rep")
    nov = []
    dots = []
    for g0 in ["novel", *NEW, "known"]:
        nov.append(
            (
                "C2　" + dict(novel="新3経路", known="既知4経路").get(g0, g0),
                pick(mae, source="08", arm="B", group=g0),
            )
        )
        dots.append(
            [
                float(v["gain"])
                for v in mr
                if v["source"] == "08" and v["arm"] == "B" and v["group"] == g0
            ]
        )
    add(forest(nov, dots, "ms", 0.05, 4))

    def scores(arm):
        selected = [
            pick(mae, arm=arm, source="08", group=k)
            for k in ["novel", *NEW, "known", *FIT, "middle"]
        ]
        return table(
            "経路|前回値|C|W|W＋C|改善 ms|改善率|改善の95%区間|勝走行",
            [
                [
                    r["group"],
                    *[val(r[k], 4) for k in ["last", "C", "W", "WC"]],
                    f(r["mean"], 4),
                    f(float(r["relative"]) * 100, 2) + "%",
                    interval(r, 4),
                    r["run_wins"] + "/" + r["runs"],
                ]
                for r in selected
            ],
            [0, 4],
        )

    add(scores("B"))
    add("<p>" + msg["generalization"] + "</p>")
    add("<details><summary>A2の移送結果</summary>" + scores("A2") + "</details>")
    add(
        "<h3>何が平均を動かしたか</h3><p>未使用経路でのC2の各反復。カッコ内は予測直前までの累積Rが旧学習9走行の同じ位置での最大を超えた点数（全63点）。事後の記述であり除外条件にはしない。</p>"
    )
    ts = get("transfer_support")

    def transfer(i, path):
        v = pick(ts, rep=i, arm="B", path=path)
        return f(v["gain"], 4) + " （" + v["above_at_j"] + "）"

    add(
        table(
            "反復|bow 改善 ms|twin|fall|3経路平均",
            [
                [r["rep"], *[transfer(r["rep"], k) for k in NEW], f(r["gain"], 4)]
                for r in mr
                if r["source"] == "08" and r["group"] == "novel" and r["arm"] == "B"
            ],
        )
    )
    add(
        '<p>第5反復のbowとtwinでは第63確定までの累積Rが354.1、311.7 ms。旧学習の177.6〜213.8 msを超えた。両走行の平均符号付き誤差（予測−実測）はWで−0.61、−0.66 ms、WCで−6.16、−5.82 ms。どちらも過小予測が強まった。</p><p class="note">同じ予測をW＋Rで書くと、旧C2の累積R係数は−0.07492。他の説明列が一定なら累積Rが100 ms増すと予測は約7.49 ms短くなる。これはモデルの感度で、実際の停止時間が縮むという機構ではない。実測した全反復を含めた。</p>'
    )

    add("<h3>同じ情報を別の列で表す</h3>")
    add(
        f"""<p>W＋R と W＋C は切片を含む同じ列空間。全予測の最大差は {score["E"]["max_equiv_error_ms"]:.3g} ms。CPUの固有機構の証明にはならない。旧08には確定別user・sysがなく、新規の前方・均等・後方のみで再適合した副次比較を分けた。単位はms。</p>"""
    )
    sv = []
    for a0 in ["B", "A2"]:
        for z, name in [
            ("08", "旧係数"),
            ("process", "従来CPU時計"),
            ("refit", "新規再適合"),
        ]:
            r = pick(mae, arm=a0, source=z, group="novel")
            sv.append(
                [
                    "C2" if a0 == "B" else a0,
                    name,
                    *[val(r[k], 4) if r[k] else "—" for k in ["W", "WC", "WUS"]],
                    f(r["mean"], 4),
                    interval(r, 4),
                ]
            )
    add(table("方式|未使用3経路|W|W＋C|W＋U＋S|W−WC|95%区間", sv))
    add(
        '<details><summary>新規再適合でUとSを分けた効果</summary><p class="sub">独立した未使用3経路に限る。正ならW＋U＋Sで誤差が減った。旧係数による主判定には使わない。</p>'
    )
    add(
        table(
            "方式|比較|改善 ms|95%区間|正／反復",
            [
                [
                    "C2" if r["arm"] == "B" else "A2",
                    r["comparison"],
                    f(r["mean"], 4),
                    interval(r, 4),
                    r["wins"] + "/" + r["n"],
                ]
                for r in get("refit_check")
                if r["group"] == "novel"
            ],
        )
    )
    add("</details>")
    params = load(root / "coefficients.json")
    add(
        table(
            "学習|方式|列|階数|列規格化条件数|1経路除外時の最大係数変動",
            [
                [
                    name,
                    "C2" if d["arm"] == "B" else "A2",
                    d["model"],
                    str(d["rank"]) + "/" + str(len(d["coef"])),
                    val(d["cond"], 1),
                    val(100 * d["max_relative_norm_drift"], 1) + "%",
                ]
                for source, name in [("08", "旧08"), ("refit", "新規")]
                for d in params[source]
                if d["model"] in ("W", "WC", "WR", "WUS")
            ],
        )
    )
    add(
        '<p class="sub">条件数は設計行列の列ごとのL2規格化後。係数変動は切片込みの全係数ベクトルの相対ノルム差。入力単位にも依存する。相関の強い列を分けて個々の因果的寄与は読めない。</p></section>'
    )

    over = score["overhead"]
    add(f"""<section id="limits"><h2><i>05</i>何を固定し、何が残ったか</h2>
    <p>計画 152f7521、割付 29cc2cb7。Linux {env["kernel"]}、Xeon Platinum 8573C、CPython {env["python"]}、プロセス別にCPU 1と2を指定。4 CPU相当の共有枠、メモリ32 GiB。初期空きはoverlay {env["free_B"][0] / 2**30:.2f} GiB、tmpfs {env["free_B"][1] / 2**30:.2f} GiB。大域キャッシュの操作なし。原記録に開始負荷、前後のDirty・Writeback・空きと受領照合を記録。</p>
    <p>短縮較正のP3−P4 SDを行数で換算すると {ad["sd"]:.2f} 秒。6秒差の正規近似は{ad["normal_approx"]}組で、下限{ad["selected"]}組を採用。Eの旧SDは{es["sd"]:.4f} ms、0.11 ms差の概算{es["normal_approx"]}反復に対して上限{es["selected"]}反復。全て探索結果。区間は個々のブロック差の独立性と平均のt近似に依存し、多重比較の調整なし。時間依存と順序効果は残る。</p>
    <h3>計測あり − なし、短縮4対のみ</h3>""")
    add(
        table(
            "追加時計の影響|秒|95%区間|正数",
            [
                [label, f(over[k]["mean"], 5), interval(over[k], 5), over[k]["wins"]]
                for k, label in [
                    ("inside_s", "確定内"),
                    ("outside_s", "確定外"),
                    ("total_s", "全体"),
                ]
            ],
        )
    )
    add(f"""<p>短縮比較は確定ごとの追加読取りを切り替えた。総時計と通知は共通。差を全長に換算して補正しない。U・Sは各1 μs、プロセスCPUと単調時計の公称分解能は1 ns。Cと従来のprocess秒の区間別最大絶対差はA〜Dで {ar["max_abs_clock_error_s"] * 1e6:.2f} μs、Eで {score["E"]["max_abs_clock_error_s"] * 1e6:.2f} μs。A〜Dの確定内・直前・末尾を合わせ、Rが負の区間は{ar["negative_R"]}件。</p>
    <p>A〜Dは主{ar["runs"]}走行、{ar["commits"]:,}確定で {ar["main_B"]:,} B、背景は {ar["helper_B"]:,} B。要求長はアプリケーションで揃えた。OSの実書込み量、永続性、内容依存の最適化や物理媒体の同一性は未確認。tmpfsは揮発性。終了待ち、復元、次の判定照合は主時計外。子の最終読戻しは末尾と並行し得る。</p>
    <p class="note">旧3対、今回の短縮試験、全長試験、予測移送は別標本。旧300万種類の695.931秒に今回の値は配賦しない。製品の採否と既定値変更も対象外。</p></section>""")
    add(
        "<section><h2>CPU時計の読取り差と負値</h2><p>同じ処理区間を挟む前端はuser・sys、process、Wの順、後端は逆順。連続する端点のずれは打ち消し合い得る。末尾の短い区間は読取り誤差と同程度になり得る。</p>"
    )
    add(
        table(
            "試験|区間|数|R負|中央値 μs（絶対）|最大 μs（絶対）|平均 μs（符号付）",
            [
                [
                    r["study"],
                    dict(
                        inside="確定内", outside="確定直前", tail="末尾", total="総計"
                    )[r["phase"]],
                    r["n"],
                    r["neg_R"],
                    val(r["median_abs_us"], 2),
                    val(r["max_abs_us"], 2),
                    f(r["signed_mean_us"], 2),
                ]
                for r in get("clock_check")
            ],
        )
    )
    add(
        '<p class="sub">読取り差はU＋Sからprocessを引いた量。件数は区間数であり、独立反復数には使わない。</p></section>'
    )
    add('<section id="prediction"><h2><i>06</i>SONAR-10　開封前の予測</h2>')
    pred = load("forecast10.json")
    add("<p>" + pred["scope"] + "</p>")
    add(
        "<details><summary>照合と保留の共通条件</summary><p>"
        + pred["alignment"]
        + "</p></details>"
    )
    for v in pred["ordered"]:
        add(
            "<h3>"
            + str(v["rank"])
            + "　"
            + v["name"]
            + "</h3><p>"
            + v["prediction"]
            + "</p><p><strong>棄却・保留</strong>　"
            + v["reject"]
            + "</p>"
        )
    add(
        '<p class="sub">'
        + pred["missing"]
        + '</p><p class="note"><b>次の操作候補は一つ</b>　'
        + pred["next"]
        + "</p></section>"
    )
    add(
        "<footer>NSAD Control　·　SONAR-09.5　/　公開時計による探索　·　SONAR-10 未開封<br>基準 "
        + score["parent"]
        + "　·　描画用の全データをHTML内に保持し、外部通信は行わない。</footer></main></html>"
    )
    out.write_text(chr(10).join(a) + chr(10))


if __name__ == "__main__":
    render(Path(sys.argv[1]), Path(sys.argv[2]))
