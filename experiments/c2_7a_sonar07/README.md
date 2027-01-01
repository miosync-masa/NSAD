# NSAD Control C2.7-A　保存形式の算術と SONAR-07

[HTML報告書](results/report.html) を保存してブラウザで開く。外部通信不要。図中で走行・方式・横軸を切替可能。[計画](PLAN.md) · [式とソース](ACCOUNTING.md) · [判定](results/decision.json) · [次段階の計画](ROADMAP.md)

## どこまで分かったか

全件新規300万種類、8,192操作ごと、367確定。過去のA2総時間の中央値 1,292.829318 s と、C2.6からの移送予測 596.897837 s の差 **+695.931481 s** を再現した。総時間の中央走行03では停止と停止外も各々中央値だった。

|同じ走行・単位 s|実測または時計差|予測|実測−予測|
|---|---:|---:|---:|
|確定呼出し内|1,013.492|436.625|+576.867|
|確定外|279.337|160.273|+119.064|
|合計|1,292.829|596.898|+695.931|

- 予測残差の82.9%が確定呼出し内に現れた。ここには直列化や同期も含む。特定の要因に帰属できた秒数は未確定。
- 3走行とも長い停止上位5回の占有は停止合計の3.2〜3.4%。確定番号で4分したとき、停止残差が最大なのは01・02で第4区間、03で第3区間。03では第185〜276確定の停止残差だけで+263.69 s。局所予測は元の加法式を各区間に適用したモデル上の分解。
- 1種類反復や同規模C2では同じ増加を認めない。3組の実測A2−C2はペア差中央値+1,113.398 s、方式別中央値の差+981.143 s。上表はA2実測とA2予測の比較。3走行を独立単位とし、367点を367反復とは数えない。
- A2は `Σv2 + 105M + 80rM + 40M(M+1)`、C2は12 Bタグなら `Σ動的状態 + 24𝒟 + 128M`。rは計時前受領数。全HOLD 145,304点で両方式ともバイト一致。混在18点は一部導出、無計装6走行は総時間のみ。全件を一括して完全導出とはしない。
- 17.051 BはA2の局所傾き。ℋが同じ中央集中Bと両端集中Dの差 −21,414 B のうち −20,925 B は後続共有参照の番号幅による。C2の24 Bは測定規約。主保持系列のC2論理量MAEは回帰M3で192.086 B、今回の式で0 B。既存結果を見た後の照合であり、±5%同等性の保留を維持する。

**次に識別したい二候補**は全件複製・直列化のCPU負荷と、書込み・同期の待機。次は確定の両端で壁時計とプロセスCPU秒を併記し、保存先だけを変更する比較を提案する。今回は既存記録と小規模な符号境界の確認まで。08〜10は未実施。

## 出所と再現

計画commit `b0ad7cdfc7f9caa3176a7e5ed9fc5cb5dacf0f27`。その親が[再集計元のC2.6](https://github.com/miosync-masa/NSAD/tree/30403e875e29d24a6a976928f4a1f3df1707ceb8/experiments/c2_6_history_cost)。[C2.5記録](https://github.com/miosync-masa/NSAD/tree/99344c979fc6a1c4c0323b82239162b943a922a4/experiments/c2_5_checkpoint_crossover) と[製品](https://github.com/miosync-masa/NSAD/tree/80fe8fa8eff49dbe033218eec7ebbdc4f8d4a3b1)を区別した。計測版と集計版のSHA-256は [versions.csv](versions.csv)、全原記録と両研究の資産一覧は [sources.csv](results/sources.csv) にある。後者のパスは `experiments/` 相対。計装専用ファイルは整合性ハッシュの対象に限る。

Linux x86_64、CPython 3.13.5、C2.6と同じ依存版、GNU coreutils、unzip。新規に取得したツリーで実行する。ZIPだけで読む場合も再計算には同じ相対位置にある過去2フォルダが必要。今回のZIPには選択した再現用の親資産も同梱している。

```bash
# Git経由の場合。配布ZIPを展開した場合は、そのルートから3行目以降へ
git clone --single-branch --branch astra/issue-76-c27a-sonar07 https://github.com/miosync-masa/NSAD.git
cd NSAD
cd experiments/c2_7a_sonar07
sha256sum --quiet -c SHA256SUMS
python3.13 -m venv /tmp/nsad27-env
export PYTHON=/tmp/nsad27-env/bin/python
"$PYTHON" -m pip install -r ../c2_6_history_cost/requirements.txt
bash reproduce.sh analyse /tmp/nsad27-aggregate
# 任意。上の再集計に合成fixtureからの符号表の再作成と小規模境界検査を追加
bash reproduce.sh full /tmp/nsad27-full
```

各出力先は未作成のパスを指定する。`analyse` は保存済み符号表だけを使用する。`full` は過去と同じ合成fixture（seed 20261208、薄支持側76）を一時領域で生成し、100検査を行う。今回のfixture SHA-256は `814354a93a16643e2ec5242520665a7c5521c4cc44e2b14032c9c2e6992473aa`。大規模走行を呼び出すモードはない。旧版の再集計と係数検算は丸め誤差を許すが、最終diffはファイル単位の完全一致を要求する。BLAS、Python、圧縮ライブラリ等の差があればまず出力先を比較し、浮動小数・圧縮差と整数バイトの不一致を分ける。

## 結果ファイルの読み方

|ファイル|内容|
|---|---|
|[cuts.csv.gz](results/cuts.csv.gz) / [runs.csv](results/runs.csv)|各確定と各走行。C2.5のA2・C2が952走行63,338点、C2.6が468走行81,984点。キーは version・id・j。Bは方式名C2、実験Ⅰの系列名Bは中央集中|
|[bytes.json](results/bytes.json) / [初回の記録](initial_check.json) / [boundary.csv](results/boundary.csv)|現行の照合、初案の不一致、合成境界テストを分離。初案の二つの誤りと訂正根拠はACCOUNTING.md|
|[same_H.csv](results/same_H.csv) / [fit.json](results/fit.json)|中央・両端の論理量内訳、モデルの学習系列と係数。内訳の親項と部分項は重複加算しない|
|[focus_cuts.csv](results/focus_cuts.csv) / [trace.csv](results/trace.csv)|72走行の確定点と区間・累積時間。100万、300万の全件新規・反復各3ペア、B・D各12ペア|
|[sonar_runs.csv](results/sonar_runs.csv) / [quarters.csv](results/quarters.csv) / [descriptive_medians.csv](results/descriptive_medians.csv) / [paired.json](results/paired.json)|走行別、4区間別、記述中央値、300万全件新規の対応差|

`_B` はバイト、`_ns` はナノ秒、SONARのwall・pause・outsideは秒。`cuts` のoutsideは直前終了から今回開始まで。`runs` は最後のtailを足し、`trace` は最終区間にtailを含める。H、Dは走行列では各点のK、Dの累計。点別の開始は終了−停止で復元。`logical_B` は当時計測器の定義（25は点別内訳から再計算し総計と照合）、`pred_B` は入力仕様からの予測。`diff_B` は実測−予測。未知項のある混在では `known_B` が下界で、未配賦量は点別 `unassigned_B` と走行別 `unknown_B`。空欄は非該当または未取得。`end_file_B` と `end_wal_B` は25のclose・WAL回収前のファイル長、`os_write_B` は主時計のOS報告量。26の終端ファイル長と点別の実デバイス書込み量は未取得。
