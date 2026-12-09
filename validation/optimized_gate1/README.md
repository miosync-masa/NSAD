# Gate 1 の演算経路と復元契約

更新済み PR #56（19a15d3）を基準とし、その製品コード 5545a844 を独立比較に使う。起動前に環境変数 NSAD_GATE1_PATH を Standard（既定）または Optimized に設定する。各エンジンの構築時に一度解決する。Standard は PR #56 の単行評価を使用する。Optimized は校正済み多項式カーネルの作業領域を事前確保し、対応するGMMフォールバックで各行の重み付き対数尤度を regime と confidence に共有する。独立floor GMMとfloor PCAは元の公開APIで単行評価する。校正用バッチ呼出と既存の高速GMMは元の計算を使用する。

## 運用

```python
info = engine.execution_info
print(info["path"], info["reason"], info["environment"]["libraries"])
```

同じプロパティをNSADStreamingEngine、StatefulGate1Engine、ContextConditionedNSADEngineが提供する。結果はコピーで、ライブラリ版、CPU、BLAS構成とスレッド数、array API設定を含む。未知の設定値は構築エラーとする。Optimized要求が検証条件に合わない場合は構築時にStandardを選び、理由を返す。条件付き参照では全コンテキストの型を先に確認する。実行中の環境変数変更は選択済み経路を切り替えない。演算エラーは呼出元に伝播する。

対応範囲はLinux x86_64 / AMD EPYC 9V74、Python 3.12.14 または 3.13.18、NumPy 2.5.5、SciPy 1.18.1、scikit-learn 1.9.1、Numba 0.68.1、llvmlite 0.50.0。NumPy/SciPy同梱のOpenBLAS（0.3.34.237.2 / 0.3.31.dev、SkylakeX、pthreads）、各BLASプール1スレッド、NumPy配列経路を使用する。起動前に OPENBLAS_NUM_THREADS=1、OMP_NUM_THREADS=1 を設定する。対象モデルは正確なGaussianMixture型のfull covariance・float64のNumPy配列、PCAは未使用または正確なPCA型。互換性判定は execution_path.py に隔離した。非公開sklearn APIに依存するモジュールは条件を満たした場合に初めてロードする。製品全体のsklearn最低版を引き上げていない。

## チェックポイント

NSADStreamingEngine の形式は `nsad_stateful_streaming_v3`。モデル、校正、特徴順、設定の指紋に加え、保存時の実選択経路・Python版・数値ライブラリ版・CPU・OS・アーキテクチャ・array API・BLAS実装/版/アーキテクチャ/スレッド方式を照合する。保存環境の観測値全体は `execution_info.environment`、照合対象は `execution_info.numerical_identity` に入る。旧v3に後者がない場合は前者から導出する。構築時との照合は保存・復元の両方で行い、復元時は状態の更新に先立つ。

StandardではBLASスレッド数の変化を許す。両経路でOpenMPプールの有無とスレッド数は運用情報として記録し、経路選択とチェックポイントの数値同一性の照合から除く。NUMBA_NUM_THREADS の固定はOptimizedの適格条件に含まれない。OMP_NUM_THREADS=1 は検証環境を再現する起動例である。Optimizedでは起動時に各BLASプール1スレッドを要求し、稼働期間全体で同じBLAS構成・各1スレッドを維持する。保存・復元時に再検査し、不一致は例外を返す。入力行ごとの環境検査は行わない。稼働中のBLASプール再設定はOptimizedの保証外である。保証は同一数値環境内のチャンク不変性を対象とする。CPU間の一致は未認定。条件別GMMは公開フィッタで到達できる単行の `eval_gmm` を使用する。

### v2ストリームの移行と切り戻し

1. 旧 #56 のwheel、依存版、モデル、構築引数、信頼済みv2チェックポイント、最終処理IDを保管する。既存ストリームを旧環境で継続し、新しく開始できるストリームからv3に割り当てる。
2. 稼働中のストリームを移す場合は、既知の初期状態からそのストリームの完全な入力列をv3 Standardへ再生する。同じ適合済みモデル・設定・特徴順を使い、ID、時刻、欠測、通信途絶、元のflush境界も復元する。照合中の通知は外部送信せずに記録する。
3. 最終IDまでの18フィールド、累積台帳、エピソード、通知を旧系と照合し、一致した境界でv3を保存する。別プロセスで復元を確認し、次の未処理IDから配信を切り替える。再送は配信済み通知IDを照合する。
4. 再生履歴が欠けるストリームは、正規の終了境界まで旧エンジンで運用する。切り戻しには保存したv2とその後の入力を使う。v2の版番号だけの書換えでは同一性を証明できない。StandardからOptimizedへの切替も新規開始または照合付き再生で行う。

### PR #51との統合条件

#51の条件付きエンジンにチェックポイントを導入する際は、コアと形式を別管理する。#51の現行案 `nsad_v5.2.1_phase2_context_streaming_v1` は経路を保存していないので、統合案では条件付き形式をv2に上げる。共通の `numerical_identity` と実経路の照合に加え、条件付き参照、特徴とタグの対応、レジーム順、各コンテキストの状態、保留中の台帳・通知の同一性を、状態を変更する前に検証する。旧形式の継続・再生移行を文書化し、タグ切替と途絶をまたぐ別プロセス復元を統合時に検証する。#51と本PRの状態ファイルを相互に読み込めるという契約は現時点では存在しない。

## 検証手順

contracts.py は Git のPR #56ソースを独立ロードし、実際に各エンジンが指定経路を選んだことを確認しつつ既存の12試験を実行する。events.py はF10シナリオ900行のPR #56単行結果を固定/不規則分割と照合する。selection.py は未対応モデルサブクラスとarray APIバックエンドの選択を検証する。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
NSAD_GATE1_PATH=Standard python -m validation.optimized_gate1.contracts
NSAD_GATE1_PATH=Optimized python -m validation.optimized_gate1.contracts
python -m validation.optimized_gate1.events
python -m validation.optimized_gate1.selection
PYTHONPATH="$PWD/phase2_embedded" NSAD_GATE1_PATH=Optimized python -m pytest -q -ra
```

wheel試験では新規venvにwheelと宣言依存関係をインストールし、チェックアウト外にwheel.pyをコピーして python -I wheel.py EXPECTED_PATH result.json で実行する。Standard/Optimizedには上記の検証版を使用。もう一つのvenvに実際のscikit-learn 1.8.0を入れ、Optimized要求でStandardになること、専用の非公開APIモジュールがロードされないことも確認する。wheel.py は各環境で参照構築、ストリーム処理、チェックポイント往復、環境/経路不一致拒否、稼働中の経路固定を検証する。検査対象は18配列、診断・決定・通知・回顧的記録、flush結果である。

## 初回提出時の測定記録

更新後の試験結果は [再QA記録](reqa/README.md) に記載する。

- PR #56との数値契約はStandard・Optimized各12件成功。F10の実記録は診断9件、ライフサイクル決定9件、通知9件、回顧的記録各6件が全件一致。
- wheel 3構成のスナップショットSHA256はいずれも 86267cd49caa2f8d7d1cddc60004e96de574bd309abd6af4e338afaedc0ed439。経路・環境情報とwheelのSHA256は results/ に保存した。F11別プロセス復元も成功。
- 最終コードで収集した604試験をすべて実行し、522成功、26失敗、54スキップ、セットアップエラー2件（644.17秒）。数値判定・閾値・凍結ガードやpytestの除外条件は変更していない。全回帰は未合格。
- 失敗26件とエラー2件をPR #56の別チェックアウトで個別に再実行し、全28ノードで同じ分類を再現した。内訳はPhase 2・Gate 2の旧バッチ互換/凍結監査/参照ブランチ/ソルバー10件、legacyの旧モジュール欠落3件、M100のNaN変換1件、SMDデータ・集計前提の失敗12件とエラー2件。比較元の全604件を再実行したという意味ではない。生ログは regression.txt および baseline-*.txt。
