# PR #57 再QA

更新済み #56 の `19a15d3` を取り込み、製品バイトを `6028673` に固定した。比較用の #56 製品ソースは `5545a844` で独立ロードする。

|独立QA指摘|変更と対照|
|---|---|
|E1・E3|保存時の生の運用記録から演算同一性を抽出する。StandardはBLASスレッド数を除外する。12/38次元・K=2で、同じ入力を用いて、1スレッド連続処理と「4スレッドで保存 → 新規プロセスの1または4スレッドで推論」を比較した。18配列、5種類の記録、flushのダイジェストが次元ごとに一致。Optimizedは4スレッドに変更中の保存を拒否し、1スレッドで保存・復元した際に同じダイジェストを得た。Python両版で再現した。|
|E2|EPYC 9V74の実機でPython 3.12.14/3.13.18・両経路を各12契約で照合した。Python 3.13.18の独立wheelでは実選択経路と非公開APIモジュールのロード有無を検査し、別プロセス復元も照合した。sklearn 1.8.0でOptimizedを要求した場合はStandardになり、フォールバック対照として記録した。|
|E4|公開フィッタが生成する条件付き参照で到達しない `PerContextNormalModel` の尤度共有分岐を削除し、単行の `eval_gmm` に戻した。コア側の適格なGMMフォールバックでのみ尤度を共有する。|

900行のF10シナリオで、PR #56の単行オラクルに対し、64行分割と不規則分割の双方で診断9件、ライフサイクル決定9件、通知9件、回顧的エピソード・決定各6件が全件一致した。数値契約には閾値反例、K=1/2、正常参照・校正、M2/M3、HOLD、タグ変更が含まれる。無改変基準で5ガードはすべて成功し、M1〜M8は8件すべて検知した。各検知器の結果を [mutations.json](results/mutations.json) に収録した。

GitHub ActionsのPython 3.13.18でも3台のうち1台で実際にOptimizedが選択され、wheel・契約・実イベント・スレッド対照が完了した。残り2台のStandard選択はOptimizedの合格件数に含まれない。[適格性ジョブ](https://github.com/miosync-masa/NSAD/actions/runs/48241597875/job/148089737838)

## 再現手順

両経路の条件、旧エンジンを継続する場合、v3移行、#51統合時の要件は[運用手順](../README.md)を参照。全回帰はリポジトリの既存pytest収集規則をそのまま使用する。

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=2
export PYTHONPATH="$PWD/phase2_embedded"
for mode in Standard Optimized; do
    NSAD_GATE1_PATH=$mode python -m validation.optimized_gate1.contracts
done
python -m validation.optimized_gate1.events
python -m validation.optimized_gate1.thread_control
NSAD_GATE1_PATH=Standard OPENBLAS_NUM_THREADS=4 python -m validation.optimized_gate1.reqa.regression
NSAD_GATE1_PATH=Optimized python -m validation.optimized_gate1.reqa.regression
python -m validation.optimized_gate1.reqa.performance
```

全回帰ハーネスは製品の経路判定に委譲して実際の選択数を記録する。Standardでは親のBLAS初期化後に子の環境変数を1へ変更し、E1のロード順を再現する。独立wheelでは保存した状態をチェックアウト外の `python -I` 子プロセスで復元する。wheelのSHA256、経路判定と出力ダイジェスト、Python別の契約・スレッド対照は [results](results/) に収録した。

## 回帰試験

両経路とも、全回帰で他のGate 2試験に続いてF10/F11を実行し、各42成功・既存スキップ1件。E1で失敗していた `test_f11_cross_process_hashseed_determinism_and_trust_boundary` は双方で成功した。GitHub Actionsの通常の全Gate 2ジョブ、F10/F11ジョブも成功した。[全Gate 2](https://github.com/miosync-masa/NSAD/actions/runs/48241606876/job/148089887872)・[F10/F11](https://github.com/miosync-masa/NSAD/actions/runs/48241606876/job/148089887906)

ローカルGate 2はStandardで360成功・5失敗・1スキップ、Optimizedで361成功・4失敗・1スキップ。共通の4件はRack 30の参照ファイル不足、区間再解析の2順序、ソルバーの反復予算で、更新済み#56でも記録されている。Standardで加わる1件は4スレッド時の対角フレーム回転の厳密ゼロ検査で、#56でも同じ4スレッド条件で差 `2.2737367544323206e-13` を再現した。[#56対照](results/56-threads4.txt)

|全670件（Python 3.12.14）|成功|失敗|エラー|既存skip|ハーネスが観測した経路選択|
|---|---:|---:|---:|---:|---|
|Standard、親BLAS 4|591|21|2|56|366件すべてStandard|
|Optimized、親BLAS 1|592|20|2|56|366件すべてOptimized|

Gate 2以外で失敗した16件の内訳は、legacyモジュール欠落3件、M100参照区間のNaN変換1件、SMD評価データ・参照区間・集計前提12件。セットアップエラー2件もSMDで、これらのノードは初回提出時の#56対照でも再現した。全回帰は両経路とも未合格。既存skipにはローカルにないデータを必要とする探索試験が含まれる。許容誤差・除外条件の変更はない。[Standard全ログ](results/regression-Standard.txt)・[Optimized全ログ](results/regression-Optimized.txt)

## 性能測定

Python 3.13.18、検証対象CPU・BLAS各1スレッド、K=2。同じ適合済み参照から各条件で新しいエンジンを生成し、64行で暖機した。全回帰終了後に実施し、各条件で経路の順序を乱数シード固定で入れ替え、3回反復した。下表は反復の中央値。行/秒は全エンジンの合計、p99は各エンジンの1回の呼出時間（ミリ秒）。1行入力は各エンジン96呼出、64行入力は12呼出なので、後者のp99は観測最大値に近い。並列時は4エンジンに別々のワーカーを割り当てた。ピークRSSは同一プロセスの累積最大値で、経路ごとの追加メモリ量を示す値ではない。[全反復の測定値](results/performance.jsonl)

|次元|行/呼出|エンジン|Standard 行/秒|Optimized 行/秒|Standard p99 ms|Optimized p99 ms|
|---:|---:|---:|---:|---:|---:|---:|
|12|1|1|855|996|4.09|3.45|
|12|64|1|1319|1574|55.30|45.40|
|12|1|4|545|622|28.04|27.02|
|12|64|4|932|1074|320.65|267.31|
|38|1|1|1211|1425|2.25|2.29|
|38|64|1|1573|2265|74.04|35.05|
|38|1|4|632|711|28.47|28.98|
|38|64|4|1145|1430|277.90|239.92|

プロセス全体のピークRSSは 421.9 MiB。

## E12 の最終確認と継続検証

旧提出 `501a196` では、Numba がOpenMPプールを遅延初期化すると、以降の新規エンジンがStandardを選択し、冷間子がOptimizedを選択して復元を拒否した。#57の `489b4a53` で経路選択とチェックポイント照合のプール集合を統一した。`openmp_order` は実際の並列カーネルでOpenMPを起動し、前後の新規エンジンの経路、BLASの負対照、別プロセスF11を検査する。`7443d615` の適格性ジョブと#62の独立QAで解消を確認した。[修正後のCI](https://github.com/miosync-masa/NSAD/actions/runs/48253143241/job/148130232167)・[独立最終確認](../../../doc/verification/pr57_e12_final_independent_confirmation.md)

R8の継続検証は `python -m validation.optimized_gate1.reqa.openmp_outputs`。同じ適合済みモデル・900行の入力を使い、97行刻みの全チャンク出力とflushを、保存・復元を経ない親エンジンと比較する。前半97行を処理してNumba初期化前に保存し、未初期化の別プロセスで復元して残りを照合する。さらに実OpenMPを1・4・8スレッドで起動した別プロセスで、同じ初期状態から全系列を照合する。CIはStandardと実選択されたOptimizedを別々に実行する。
