"""Render a portable report with local SVG controls."""

import json
from collections import defaultdict
from html import escape
from pathlib import Path

from audit import dest, load, read


def tab(header, rows):
    return (
        '<div class="scroll"><table><thead><tr>'
        + "".join("<th>" + escape(x) + "</th>" for x in header.split("|"))
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join(f"<td>{escape(str(x))}</td>" for x in row) + "</tr>"
            for row in rows
        )
        + "</tbody></table></div>"
    )


def num(x, d=3):
    return f"{float(x):,.{d}f}"


def part(i, title):
    return f'</section><section id="s{i}"><div class="num">SONAR 07　/　{int(i):02d}</div><h2>{title}</h2>'


def main():
    data = load(dest / "decision.json")
    runs = list(read(dest / "sonar_runs.csv"))
    maincase = "long8/l3000000_3000000_8192"
    picked = sorted(
        [t for t in runs if t["case"] == maincase], key=lambda t: (t["arm"], t["rep"])
    )
    ts = defaultdict(list)
    for v in read(dest / "trace.csv"):
        ts[v["id"]].append(
            [
                int(v["K"]),
                round(float(v["wall"]) * 1e9),
                round(float(v["pause"]) * 1e9),
                float(v["wall_hat"]),
                float(v["pause_hat"]),
            ]
        )
    traces = [
        {
            "id": t["id"],
            "key": t["case"],
            "rep": int(t["rep"]),
            "arm": t["arm"],
            "data": ts[t["id"]],
        }
        for t in sorted(runs, key=lambda t: int(t["rep"]))
    ]
    labels = {
        maincase: "300万・全件新規",
        "long8/l3000000_1_8192": "300万・反復",
        "large8/l1000000_1000000_8192": "100万・全件新規",
        "large8/l1000000_1_8192": "100万・反復",
        "I-B-204800-2048": "Ⅰ・中央集中 B",
        "I-D-204800-2048": "Ⅰ・両端集中 D",
    }
    arm = {"A2": "A2", "B": "C2"}
    choices = "".join(f'<option value="{k}">{v}</option>' for k, v in labels.items())
    med = data["transfer_A2_long8_marginal_medians"]
    assert round(med["pause_res"], 3) == 576.867
    page = [
        """<!doctype html><html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>C2.7-A × SONAR-07 ｜ 695.93秒の所在</title><style>""",
        Path("style.css").read_text(),
        """</style></head><body><main>
    <section id="lead"><div class="num">NSAD CONTROL　/　C2.7-A　＋　SONAR-07　　　EXPLORATORY</div>
    <h1>695.93秒の差は、どこで広がったか</h1>
    <p>300万種類のA2。総時間の予測残差のうち、<b>82.9%が同期確定の区間内</b>に現れた。最大の5回だけで説明できる差ではない。</p>
    <div class="stat">+695.931 秒</div><div class="bar"><i style="width:82.8914%"></i><i></i></div>
    <div class="gap"><b>確定内 ＋576.867 秒</b><span style="color:#ffcc87">確定外 ＋119.064 秒</span></div>
    <p>実測中央値 1,292.829 秒 − 移送予測 596.898 秒。走行03が総・確定・確定外の三つとも中央値。バーは各実測から対応する予測を引いた差を示す。</p>
    <div class="eq">A2　Σ v2 ＋ 105M ＋ 80rM ＋ 40M(M＋1)<br>C2　Σ 動的状態 ＋ 24𝒟 ＋ 128M　（12 B タグ）</div>
    <p>rは計時前の受領数、Mは確定回数、𝒟は区間更新種類数の和。固定スキーマ・全行HOLDの<b>145,304点でバイト一致</b>。混在18点は部分導出。実行秒数や物理I/Oの一致は意味しない。</p>
    <p><b>残る二候補</b>　全件複製・符号化のCPU仕事と、書込み・同期の待機。次の最小観測は、同じ確定呼出しの両端で測るプロセスCPU秒。今回その計装は行っていない。</p></section>
    <nav><a href="#s1">走行別内訳</a><a href="#s2">対話図</a><a href="#s3">成長段階</a><a href="#s4">バイト算術</a><a href="#s5">保証範囲</a></nav>""",
    ]
    add = page.append
    add(part(1, "確定要求を時刻の基準にする"))
    add(
        "<p>A2は外部モデルv2と全受領を同期保存。C2は差分と動的状態をSQLiteの単一取引で確定。各走行は8,192操作間隔、末尾1,728操作を含む367確定。時間単位は秒。予測はC2.6の46系列から移送した。</p>"
    )
    add(
        tab(
            "方式・走行|総実測|総予測|総残差|確定実測|確定予測|確定残差|外実測|外予測|外残差",
            [
                [
                    arm[t["arm"]] + " · " + t["rep"],
                    *[
                        num(t[k])
                        for k in (
                            "wall",
                            "wall_hat",
                            "wall_res",
                            "pause",
                            "pause_hat",
                            "pause_res",
                            "outside",
                            "outside_hat",
                            "outside_res",
                        )
                    ],
                ]
                for t in picked
            ],
        )
    )
    add(
        "<p>確定開始は終了−停止長から復元。壁時計の区間重複はなく、各走行で総時間＝停止の和＋停止外がns単位で成立した。確定内には状態抽出・直列化・封印・同期・置換等を含む。確定外には予約、入力照合、通常処理、ループ等を含む。開始前の準備、計時前登録、closeや再開は対象外。</p>"
    )
    add("<h3>差を取る順序</h3>")
    add(
        tab(
            "A2−C2|走行01|走行02|走行03|ペア差の中央値|各中央値の差",
            [
                [
                    d["target"],
                    *[num(v) for v in d["A2_minus_B"]],
                    num(d["pair_median"]),
                    num(d["difference_of_medians"]),
                ]
                for d in load(dest / "paired.json")[:3]
            ],
        )
    )
    add(
        '<p class="box">総残差695.931秒はA2の実測とモデルの差。A2とC2の実測時間差は、ペア差の中央値で1,113.398秒。別の問いに答える値である。</p>'
    )
    add(part(2, "確定番号と累積種類数で見る"))
    add(f"""<div class="gap"><label>系列<select id="case">{choices}</select></label><label>方式<select id="arm"><option>A2</option><option value="B">C2</option></select></label>
    <label>走行<select id="run"></select></label><label>時間<select id="field"><option value="1">確定内</option><option value="2">確定外</option><option value="0">総時間</option></select></label>
    <label>値<select id="mode"><option value="res">残差</option><option value="obs">実測</option><option value="fit">モデル</option></select></label></div>
    <div id="series" class="key"></div><div class="cols" id="plots"></div><noscript>対話図にはローカルJavaScriptが必要。全数値はtrace.csvに収録。</noscript>
    <p class="small">上段は確定番号、下段はK。左は区間、右は累積。縦軸はパネル別。Kが同じ点は重なる。C2.6は12組を選択可能。点にカーソルを置くと確定番号と秒数を表示。全件新規ではKと確定番号がほぼ比例するため、横軸の変更だけでは原因を識別できない。</p>""")
    add(
        "<p>実測には開始・終了の時計差を使用。局所予測は各係数を「直前確定からの操作数、確定1回、当該KまたはD」に適用して加算した。確定外予測は総予測−確定予測。元の走行予測に戻ることを検算したが、局所精度は独立に検証されていない。ⅠのBとDは訓練内、C2.5は移送先。</p>"
    )
    add(part(3, "残差は後半の多数の確定にわたる"))
    add(
        "<p>確定番号を92、92、92、91点に分けた。走行03では第3区分に確定内残差263.69秒が現れ、第4区分では117.88秒まで縮小した。走行01と02は最終区分が最大。全走行に共通する単一の段差位置は確定できない。</p>"
    )
    add(
        tab(
            "A2走行|確定番号|区分末 K|確定中央値 s|総残差 s|確定残差 s|外残差 s",
            [
                [
                    t["id"][-5:-3],
                    t["j0"] + "–" + t["j1"],
                    num(t["k1"], 0),
                    *[
                        num(t[k])
                        for k in ("med_pause", "wall_res", "pause_res", "outside_res")
                    ],
                ]
                for t in read(dest / "quarters.csv")
                if t["id"].startswith(maincase + "/") and t["id"].endswith("-A2")
            ],
        )
    )
    add(
        tab(
            "方式・走行|最初10% s|最後10% s|最長5回の比率|最後10%の比率|最大段差の直前 j|段差 s|上昇数|末尾 s",
            [
                [
                    arm[t["arm"]] + " · " + t["rep"],
                    num(t["first10_med"]),
                    num(t["last10_med"]),
                    num(float(t["top5_share"]) * 100, 2) + "%",
                    num(float(t["last10_share"]) * 100, 1) + "%",
                    t["step_before_end"],
                    num(t["step_s"]),
                    t["positive_steps"] + "/" + t["steps"],
                    num(t["end_pause"]),
                ]
                for t in picked
            ],
        )
    )
    add(
        '<p class="small">前後10%は各37点の停止中央値。比率分母は停止累計。段差は非重複20点の完全ブロック間で隣接中央値の絶対差が最大の箇所を符号付き表示。上昇数はその全隣接比較中の正差。変化点の検定ではない。</p>'
    )
    add("<h3>同じ傾向が別系列にも現れるか</h3>")
    add(
        tab(
            "系列|方式|確定回数|総残差 s|確定残差 s|最初10% s|最後10% s",
            [
                [
                    labels[t["case"]],
                    arm[t["arm"]],
                    num(t["M"], 0),
                    *[
                        num(t[k])
                        for k in ["wall_res", "pause_res", "first10_med", "last10_med"]
                    ],
                ]
                for t in read(dest / "descriptive_medians.csv")
            ],
        )
    )
    add(
        "<p>各欄は走行集計の中央値。100万全件新規でもA2の停止中央値は約0.10秒から1.83秒に上がる。300万の1種類反復ではA2は約0.038秒のまま。300万全件新規のC2にも同規模の伸びは見られない。共通の固定費だけではこの違いを説明しにくい。</p>"
    )
    add(part(4, "保存形式から数えられたバイト"))
    add(
        tab(
            "記録|方式|全走行|点別ログ|完全導出|全点|一致点|部分導出|最大絶対差 B",
            [
                [
                    r["version"],
                    arm[r["arm"]],
                    r["runs"],
                    r["logged"],
                    r["predicted_runs"],
                    num(r["cuts"], 0),
                    num(r["exact_cuts"], 0),
                    r["partial"],
                    r["max_abs_B"],
                ]
                for r in data["bytes"]
            ],
        )
    )
    add(
        "<p>最大絶対差は完全導出点だけで算出。該当する各走行の合計差も0 B。C2.5の支持済み入力を含む混在は各方式3走行9点で状態を未導出。C2.6のログなし6走行は総時間のみ。全HOLD限定で両方式ともバイト一致、対象全体では一部導出。</p>"
    )
    add(
        "<h3>同じℋで生じた21,414 Bの差</h3><p>実験ⅠのA2。中央集中Bも両端集中Dもℋは505,100。後続のメモ参照番号が255を超えると、1参照が2 Bから5 Bに延びる。Bの最初の45確定ではKが1のまま。この期間で延びなかった155参照 × 3 B × 45回が差の主成分となった。</p>"
    )
    bd = {r["code"]: r for r in read(dest / "same_H.csv") if r["arm"] == "A2"}
    amounts = [
        ("固定スキーマ", "fixed_schema_B"),
        ("フレーム", "frame_B"),
        ("カウンタ等", "position_status_last_B"),
        ("後続参照の伸び", "late_reference_B"),
        ("辞書区切り", "table_delim_B"),
        ("タグ本文", "tag_text_B"),
        ("キー符号", "tag_opcode_B"),
        ("件数値", "count_value_B"),
        ("v2外包", "envelope_B"),
        ("受領", "receipt_B"),
        ("固定容器", "fixed_B"),
        ("合計", "logical_B"),
    ]
    add(
        tab(
            "A2 項目|中央 B|両端 D|B−D バイト",
            [
                [
                    s,
                    num(bd["B"][k], 0),
                    num(bd["D"][k], 0),
                    num(int(bd["B"][k]) - int(bd["D"][k]), 0),
                ]
                for s, k in amounts
            ],
        )
    )
    add(
        "<p>実験ⅠのA−B、B−Cを丸め前のバイトで割ると17.051378、17.051400 B/種類。タグ本文12 B、短形式とメモ化3 B、小整数2 Bの17 Bに、可変項が加わった局所傾き。C2のB−Dは切替数の符号幅による−45 Bだけであった。</p>"
    )
    add(
        "<p>実験Ⅱでは16→2,048種類で24×128×2,032＝6,242,304 B増加。C2の24 Bは固定12＋タグ12の計測規約であり、SQLiteの物理レコード幅ではない。主保持10系列のC2論理量MAEはM3回帰が192.086 B、今回の解析式が0 B。時間予測の誤差とは別である。</p>"
    )
    add(
        '<p class="small">初案の誤りも保存した。Kが1,000の倍数のときの空の辞書区切りと、事前登録の2,047切替を反映して訂正。小規模な合成境界検査100項目を照合した。未使用データによる評価ではない。</p>'
    )
    add(part(5, "何が分かり、何が残ったか"))
    add(
        tab(
            "観点|結論",
            [
                ["再現", "元の学習系列と係数で総残差＋695.931秒を再現"],
                ["分解", "時計上の確定内・外に分解可能。原因の時間配分は未識別"],
                ["候補が分かれる観測", "1種類反復のA2と全件新規のC2では同じ伸びが弱い"],
                ["未識別", "CPU仕事、同期待ち、GC、再確保、ホスト競合の内訳"],
                ["次の最小観測", "確定開始・終了でプロセスCPU時計を同時に取得"],
            ],
        )
    )
    add("""<p>実行環境の記録は両版ともLinux 6.18.64、overlayfs、CPython 3.13.5、SQLite 3.46.1。物理ホストや負荷の同一性は確認できない。C2.5の全件新規は8,192操作を実現するため差分上限を拡大。1種類反復とC2.6は通常上限。C2.6のB対Dについて±5%同等性の判定保留を維持する。</p>
    <div class="box"><b>次の候補は一つ</b>　同じ100万全件新規のA2で保存先だけを低遅延媒体に変える。CPU仕事主体なら停止時間の伸びは残り、同期待ち主体なら停止内の壁時計とCPU時計の差が縮む見込み。耐久性が変わる場合は機構探索に限定する。</div>
    <p>08は複数時計と保持系列、09は介入予測、10は独立計装との照合を計画した。いずれも未実施。内部イベントの照合専用記録は開封していない。製品選定や自動切替への移行は行わない。</p></section>
    <footer>NSAD #76　·　C2.6 30403e875e29d24a6a976928f4a1f3df1707ceb8　·　計画 b0ad7cdfc7f9caa3176a7e5ed9fc5cb5dacf0f27</footer></main>""")
    add(
        "<script>const records="
        + json.dumps(traces, separators=(",", ":"))
        + ";\n"
        + Path("plots.js").read_text()
        + "</script></body></html>"
    )
    (dest / "report.html").write_text("\n".join(page))


if __name__ == "__main__":
    main()
