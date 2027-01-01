"""Build the offline Japanese report using public endpoint tables only."""

import csv
import json
import sys
from collections import defaultdict
from html import escape
from pathlib import Path

labels = {
    "N": "操作数",
    "H": "ℋ",
    "D": "𝒟",
    "bytes": "論理バイト",
    "CPU": "確定内CPU秒",
    "process": "全処理CPU秒",
    "last": "前回停止",
    "mean": "訓練平均",
}
five = list(labels)[:5]
arms = ["A2", "B"]


def read(name):
    with open(name) as f:
        return list(csv.DictReader(f))


def load(name):
    return json.loads(Path(name).read_text())


def table(header, rows):
    return (
        '<div class="scroll"><table><thead><tr>'
        + "".join("<th>" + escape(h) + "</th>" for h in header.split("|"))
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>"
            + "".join(
                '<td class="win">' + escape(v[1:]) + "</td>"
                if v.startswith("*")
                else "<td>" + escape(v) + "</td>"
                for v in row
            )
            + "</tr>"
            for row in rows
        )
        + "</tbody></table></div>"
    )


def number(rows, k, field, nd=4, keys=five):
    if k not in rows or not rows[k][field]:
        return "—"
    v = float(rows[k][field])
    s = f"{v:.{nd}f}"
    if k in keys and v == min(
        float(rows[x][field]) for x in rows if x in keys and rows[x][field]
    ):
        return "*" + s
    return s


def group(items, **choices):
    return {r["clock"]: r for r in items if all(r[k] == v for k, v in choices.items())}


def overview():
    align = read("tables/alignment.csv")
    paths = read("tables/shape_by_path.csv")
    raw = read("tables/shape.csv")
    fc = read("tables/errors.csv")
    cells = []
    allrows = []
    for a in arms:
        arm = "A2" if a == "A2" else "C2"
        r = group(align, arm=a, band="new_hold")
        m = group(paths, arm=a, case="middle")
        t = group(paths, arm=a, case="ramp")
        for k in five + ["process"]:
            h = r[k]
            cells.append(
                [
                    arm,
                    labels[k],
                    number(r, k, "norm_rmse"),
                    number(m, k, "norm_rmse"),
                    number(t, k, "norm_rmse"),
                    number(r, k, "common_rmse"),
                    number(r, k, "raw_rmse_ms", 2),
                    str(
                        sum(
                            float(item["norm_rmse"]) < float(item["flat_rmse"])
                            for item in raw
                            if item["arm"] == a
                            and item["clock"] == k
                            and item["band"] == "new_hold"
                        )
                    )
                    + "/6",
                    h["within_4"] + "/6",
                ]
            )
        cells.append(
            [
                arm,
                "平坦対照",
                *[f"{float(g['N']['flat_rmse']):.4f}" for g in [r, m, t]],
                "—",
                "—",
                "—",
                "—",
            ]
        )
        for band, name in [
            ("archive_I", "Ⅰ・4経路"),
            ("archive_II", "Ⅱ・更新数"),
            ("archive_III", "Ⅲ・3規模"),
            ("new_repeat", "新規・反復"),
            ("large_unique", "旧・全新規"),
            ("large_repeat", "旧・反復"),
        ]:
            q = group(align, arm=a, band=band)
            allrows.append(
                [arm, name]
                + [number(q, k, "norm_rmse") for k in five]
                + [f"{float(q['N']['flat_rmse']):.4f}"]
            )
    rows = []
    for k in [*five, "process", "last", "mean"]:
        r = [labels[k]]
        for src, band in [
            ("C26", "new_hold"),
            ("C26", "new_scale_all5"),
            ("fresh_reference", "new_hold"),
        ]:
            for a in arms:
                r.append(
                    number(
                        group(fc, arm=a, mode="lag", train=src, band=band),
                        k,
                        "mae_ms",
                        3,
                    )
                )
        rows.append(r)
    pack = defaultdict(list)
    for v in read("tables/fresh_points.csv"):
        pack[v["id"]].append(v)
    js = []
    for i, grouped in pack.items():
        p, rep, a = i.split("-")
        js.append(
            dict(
                p=p,
                r=rep,
                a=a,
                y=[float(g["pause_ms"]) for g in grouped],
                **{k: [float(g[k]) for g in grouped] for k in five + ["process"]},
            )
        )
    return (
        table(
            "方式|進捗の時計|保持2経路|中央|漸増|共通内挿域|原単位 ms|平坦より良好|±4的中",
            cells,
        ),
        table("時計・対照|保持 A2|保持 C2|5経路 A2|5経路 C2|同規模 A2|同規模 C2", rows),
        table("方式|比較|操作|ℋ|𝒟|バイト|CPU|平坦", allrows),
        json.dumps(js, separators=(",", ":")),
    )


def front():
    shapes, predictions, others, curves = overview()
    return (
        """<!doctype html><html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NSAD Control ｜ SONAR-08・09</title><style>"""
        + Path("visual.css").read_text()
        + """</style></head><body><main>
    <header><small>NSAD CONTROL　 /　 SONAR 08　　MULTIPLE CLOCKS</small>
    <h1>どの時計で、確定停止の波形が揃うか</h1>
    <p>新規の中央集中と漸増では、全件保存A2でℋ、差分保存C2で𝒟が形状誤差の最小値を取った。ただしA2で平坦対照との差はわずか、C2では平坦対照が上回る。安定して選べる共通の時計は見つからなかった。</p>
    <div class="cards"><div>事後波形の誤差・最小<strong>ℋ 0.2874 ／ 𝒟 0.2175</strong>平坦対照は0.2878 ／ 0.2030</div><div>変化位置・±4確定以内<strong>最大 1/6 ／ 0/6</strong>時刻を絞る根拠は弱い</div><div>次の停止の予測 MAE<strong>10.18 ／ 6.56 ms</strong>5時計中は確定内CPUが最小</div></div>
    <p>数値順はA2 ／ C2。C2.6で係数を決めた場合、前回停止の流用は7.29 ／ 4.98 ms。3項目の数字は異なる問いに答える。</p>
    <nav><a href="#view">波形を動かす</a><a href="#align">整合度</a><a href="#fore">次点予測</a><a href="#active">09 保存先比較</a><a href="#notes">条件と限界</a></nav></header>
    <section id="view"><small>01　/　同一の観測を横に引き直す</small>
    <h2>縦軸を保ち、時計を切り替える</h2>
    <p>横軸の刻みは各確定までに進んだ量に比例する。ℋなら後半で大きくなった辞書が、𝒟なら更新が集中した区間が幅を取る。色は新規タグの入る時期を表す。</p>
    <select id="arm" aria-label="方式"><option>A2</option><option value="B">C2</option></select>
    <select id="mode" aria-label="縦軸"><option value="shape">平均で正規化</option><option value="level">停止時間 ms</option></select>
    <select id="rep" aria-label="反復"><option value="1">反復1</option><option value="2">反復2</option><option value="3">反復3</option><option value="all">3反復すべて</option></select>
    <label><input type="checkbox" id="only" checked>保持した2経路のみ</label>
    <div id="pick"></div><p class="sub" id="hints"></p><div id="legend"></div>
    <div id="graph" class="scroll"></div><div id="tip"></div>
    <p class="sub">確定内CPU秒はこれまでの同期確定の中でプロセスが使った秒の累計。全処理CPU秒には最初の操作から各確定終了までの確定外処理も含む。生の64点に平滑化なし。横軸の終端を使う表示は事後の観察に限る。</p></section>
    <section id="align"><small>02　/　保持した2経路 × 3反復</small><h2>わずかな首位差は、経路を変えると入れ替わる</h2>
    <p>合計65,536操作。各1,024操作で確定。共通キー1種類を計時前に登録し、新規8,192種類を投入する。参照は前方・均等・後方。保持経路では中央16区間に集中、または第j区間までに2j²種類を投入した。全6経路を両方式で3回ずつ測定し、対照では共通キーだけを反復した。</p>
    """
        + shapes
        + """
    <p class="sub">小さいほど揃う。緑は主要5時計内の各列最小。全処理CPUは新規走行限定の感度。原単位列は平均で割らずmsで比較。平坦対照は正規化後に全て1。参照経路ごとに3反復の中央値、その後3経路の中央値を使用した。</p>
    <p class="note">A2のℋが平坦対照を上回ったのは2/6、C2の𝒟は0/6。中央では𝒟の進捗が波形の一部に集中する。全時計・全参照で端の延長を要しないのは中央16/64点、漸増52/64点。共通域での最小がA2で操作数、C2で確定内CPUに変わる。共通域が狭い中央の順位は特に不安定。</p>
    <h3>変化位置</h3><p>前後4確定の中央値の差が最大の点を取り、絶対差が走行中央値の20%未満なら保留。参照側で多数の向きと一致したのはA2で4/6、C2で3/6。±4確定という事前許容幅に入った数は表の最終列。大きな一時変動も選ばれ得る。真の変化点を観測したという主張はできない。</p>
    <details><summary>旧記録と1種類反復の比較を開く</summary>"""
        + others
        + """
    <p class="sub">Ⅰ〜Ⅲは同一規模・間隔で経路を丸ごと外す。C2.5の100万・300万と新規1種類は同経路で他反復との整合を調べた。入力が同一だと予定時計の座標も同じなので、各時計で同じ反復を補間して比較する限り同点になる。旧C2.5では点別のCPU時計がない。</p></details></section>
    <section id="fore"><small>03　/　終端を見ずに予測</small><h2>次の確定が何ミリ秒かを予測する</h2>
    <p>前回確定時点までの時計の累積と直前増分を使う。切片付き線形予測。表は走行ごとのMAEを反復、経路の順に等重み平均した値。旧46条件から新規保持2経路、新規成長5経路への移送と、新規の同規模3経路から保持2経路への予測を分けた。</p>"""
        + predictions
        + """
    <p>旧記録から移すと前回停止の流用が5時計より良い。同規模で係数を合わせると確定内CPUでも前回停止を上回る。A2では全処理CPUも有力だが、外部の規模まで通用する保証はない。ストレージ・スケジューラ・実施時期の影響が残る。</p>
    <p class="sub">全処理CPUの旧記録欄は欠測。事前に判明する今回の増分を使った4時計の感度は errors.csv の scheduled。初回は全時計から除いた。表の首位は因果順位ではない。</p></section>
    <script>const raw="""
        + curves
        + ";\n"
        + Path("plot.js").read_text()
        + "</script>"
    )


def panel(metric, caption):
    values = read("media/endpoints.csv")
    top = max(float(r[metric]) for r in values) * 1.03
    body = f'<h3>{caption}　全123確定</h3><div class="scroll"><svg style="min-width:660px;display:block" viewBox="0 0 948 250" role="img" aria-label="{caption}">'
    for i in range(3):
        x0 = 50 + 300 * i
        body += (
            f'<text x="{x0}" y="20" fill="#17394d" font-size="15">ペア {i + 1}</text>'
        )
        for y in [0, 0.5, 1]:
            v = 211 - y * 170
            body += f'<path d="M{x0} {v}h268" stroke="#d7e0e4"/>'
            if i == 0:
                body += f'<text text-anchor="end" x="43" y="{v + 4}" font-size="12">{top * y:.2f}</text>'
        for left in [1, 111]:
            body += f'<rect x="{x0 + (left - 1) * 268 / 122:.3f}" y="41" width="{11 * 268 / 122:.3f}" height="170" fill="#fbecce" fill-opacity=".7"/>'
        for k in [1, 61, 123]:
            body += f'<text x="{x0 + (k - 1) * 268 / 122:.2f}" y="233" text-anchor="middle" font-size="12">{k}</text>'
        for m, t in [("overlay", "#184e92"), ("tmpfs", "#ce420e")]:
            rows = [r for r in values if r["medium"] == m and int(r["pair"]) == i + 1]
            coords = [
                (x0 + (int(r["j"]) - 1) * 268 / 122, 211 - 170 * float(r[metric]) / top)
                for r in rows
            ]
            dots = " ".join(f"{x:.3f},{y:.3f}" for x, y in coords)
            body += f'<polyline points="{dots}" stroke="{t}" fill="none" stroke-width="1.35" opacity=".88"/>'
            for r, (x, y) in zip(rows, coords, strict=True):
                body += f'<circle cx="{x:.3f}" cy="{y:.3f}" r="3" fill="{t}" opacity=".04"><title>{m} #{r["j"]}　{float(r[metric]):.4f} s</title></circle>'
    return body + "</svg></div>"


def shot():
    d = load("media/decision.json")
    labels9 = {
        "media_candidate": "媒体依存の待機と整合",
        "cpu_candidate": "CPU処理の寄与と整合",
        "cpu_or_gradient_not_comparable": "CPU勾配などが条件外",
        "unresolved": "識別保留",
    }
    cal = d["calibration"]

    def pct(z):
        return "—" if z is None else f"{100 * z:.1f}%"

    run_table = table(
        "対|保存先|全体 s|停止計 s|CPU計＊ s|CPU比|停止外 s|末尾停止 s",
        [
            [r["pair"], r["medium"]]
            + [f"{float(r[k]):.3f}" for k in ["loop_s", "pause_s", "pause_cpu_s"]]
            + [pct(float(r["cpu_fraction"]))]
            + [f"{float(r[k]):.3f}" for k in ["outside_s", "tail_s"]]
            for r in read("media/runs.csv")
        ],
    )
    judge_table = table(
        "対|先行|元 G(W) s|比較 G(W) s|壁保持|CPU保持|G(W−U)低下 s|判別",
        [
            [
                str(r["pair"]),
                r["first"],
                f"{r['base_G_s']:.3f}",
                f"{r['alternate_G_s']:.3f}",
                pct(r["G_wall_ratio"]),
                pct(r["G_cpu_ratio"]),
                f"{r['G_gap_drop_s']:+.3f}",
                labels9[r["classify"]],
            ]
            for r in d["pairs"]
        ],
    )
    return f"""<section id="active"><small>04　/　SONAR 09　　ONE FACTOR</small>
    <h2>保存先だけを変更　{labels9[d["decision"]]}</h2>
    <p>08の推定と比較条件を <code>5a57dd61</code> で固定後、overlayと揮発性のtmpfsを比較。16 MiBの較正でtmpfsが{cal["wins"]}/6対で短く、中央値で{cal["gain_ns"] / 1e6:.2f} ms短縮、所要時間比は{cal["ratio"]:.3f}。条件成立後にA2全新規100万種類、間隔8,192の3対を同一CPUで逐次測定した。</p>
    <div class="note">ファイル・親のfsyncは共通。tmpfsは電源断で失われる。媒体を変えたときの応答だけが対象。保存先の推奨や製品の性能認定には使えない。</div>
    <h3>完全区間の終盤から序盤を引いた差 G</h3><p>Wは停止壁時計、Uはその間のプロセスCPU秒。先頭12確定と第111〜122確定の各中央値を使う。保持率はtmpfs / overlay。G(W−U)は各点で引いた後に集計する。I/O待ち以外にスケジューリング等も含む。</p>
    {judge_table}
    <p>G(W)の対別保持率中央値は {pct(d["median_G_retained"])}。停止累計の短縮中央値（元−比較）は {d["median_pause_gain_s"]:+.3f} s。3対とも停止累計が短くなった一方、3対目のG(W)は増加した。G(U)の比は全対が85〜115%を外れ、事前条件では原因を分離できなかった。</p>
    <p class="sub">元のG(W)が0.10 s超、両G(U)が正で保持85〜115%の場合にだけ比較可能。両CPU比70%以上で壁保持80%以上ならCPU候補。壁保持70%以下で短縮の半分以上を差勾配の縮小が伴えば媒体候補。3対の全一致を要求。いずれも探索的な目安。</p>
    <p><b style="color:#184e92">● overlay</b>　<b style="color:#ce420e">● tmpfs</b>　縦軸は秒、横軸は確定番号。淡い帯は勾配に使った区間。</p>
    {panel("wall_s", "確定内の壁時計 W")}{panel("cpu_s", "確定内のプロセスCPU時計 U")}
    {run_table}<p class="sub">＊ CPU計は各確定内の合計。末尾576操作を含めた合計。両系列の計上論理量は毎回1,086,400,579 B。受領履歴・復旧・次の判定まで照合。保存先の変更はOSキャッシュ、割当、帯域にも影響し得る。確定外も3対すべてで短縮したため、総時間差を同期短縮とみなせない。</p></section>"""


def main(output, include_shot=True):
    parts = [front()]
    if include_shot:
        parts.append(shot())
    parts.append("""<section id="notes"><small>05　/　観測範囲</small><h2>時計は何を数えたか</h2>
    <p>操作数は同期確定間の操作を積算。ℋは各確定時点の累積タグ種類数の和、𝒟は各区間の更新キー種類数の和。論理量はC2.7-Aの符号長式で入力計画から予測した量。実測との照合は計時外で行った。1区間のCPU時間を、その区間の事前予測には使用していない。</p>
    <p>小規模な保持経路での誤差や今回の保存媒体差から、旧300万種類の予測残差695.93秒を個別原因に配賦することはできない。点単位の独立性を仮定しない。08で利用したCPU時計は独立な答え合わせに再利用しない。</p>
    <p>固定基準 <code>ea3154b4</code>　計画 <code>c41bdef8</code>　推定固定 <code>5a57dd61</code>。SONAR-10の内部計装は未開封。A2・C2の実装と既定値は無変更。</p></section>
    <footer>NSAD CONTROL　　SYNTHETIC INPUTS　 /　 EXPLORATORY　 /　 OFFLINE REPORT</footer></main></body></html>""")
    Path(output).write_text("\n".join(parts))


if __name__ == "__main__":
    main(sys.argv[1])
