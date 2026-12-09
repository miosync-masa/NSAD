# Gate 1 の演算経路と復元契約

この候補は PR #56 の 5545a844 を起点とする。起動前に環境変数 NSAD_GATE1_PATH を Standard（既定）または Optimized に設定する。各エンジンの構築時に一度解決する。Standard は PR #56 の単行評価を使用する。Optimized は校正済み多項式カーネルの作業領域を事前確保し、対応するGMMフォールバックで各行の重み付き対数尤度を regime と confidence に共有する。独立floor GMMとfloor PCAは元の公開APIで単行評価する。校正用バッチ呼出と既存の高速GMMは元の計算を使用する。

## 運用

```python
info = engine.execution_info
print(info["path"], info["reason"], info["environment"]["libraries"])
```

同じプロパティをNSADStreamingEngine、StatefulGate1Engine、ContextConditionedNSADEngineが提供する。結果はコピーで、ライブラリ版、CPU、BLAS構成とスレッド数、array API設定を含む。未知の設定値は構築エラーとする。Optimized要求が検証条件に合わない場合は構築時にStandardを選び、理由を返す。条件付き参照では全コンテキストの型を先に確認する。実行中の環境変数変更は選択済み経路を切り替えない。演算エラーは呼出元に伝播する。

対応範囲はLinux x86_64 / AMD EPYC 9V74、Python 3.12.14、NumPy 2.5.5、SciPy 1.18.1、scikit-learn 1.9.1、Numba 0.68.1、llvmlite 0.50.0。NumPy/SciPy同梱のOpenBLAS（0.3.34.237.2 / 0.3.31.dev、SkylakeX、pthreads）、各プール1スレッド、NumPy配列経路を使用する。起動前に OPENBLAS_NUM_THREADS=1、OMP_NUM_THREADS=1 を設定する。対象モデルは正確なGaussianMixture型のfull covariance・float64のNumPy配列、PCAは未使用または正確なPCA型。互換性判定は execution_path.py に隔離した。非公開sklearn APIに依存するモジュールは条件を満たした場合に初めてロードする。製品全体のsklearn最低版を引き上げていない。

## チェックポイント

NSADStreamingEngineの新形式は nsad_stateful_streaming_v3。保存時の選択経路と実行環境をモデル同一性情報とともに記録する。復元は現在の設定でエンジンを構築し、保存時と同じ経路・環境であることを状態書換え前に要求する。選択要求の文字列ではなく、実際に選択された経路を比較する。稼働中の数値ライブラリ設定は固定すること。状態取得・復元時には現在のCPU・依存版・スレッドプール等を再取得し、エンジン構築時の記録とも照合する。経路・環境の不一致、または経路情報欠落の場合は復元を拒否する。v2は環境を証明できず、この候補との相互復元対象外。旧状態の継続には保存元のエンジンを使う。異なるCPU間のビット一致は保証しない。スナップショットは信頼済み保存領域で扱う。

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

## 実測結果

- PR #56との数値契約はStandard・Optimized各12件成功。F10の実記録は診断9件、ライフサイクル決定9件、通知9件、回顧的記録各6件が全件一致。
- wheel 3構成のスナップショットSHA256はいずれも 86267cd49caa2f8d7d1cddc60004e96de574bd309abd6af4e338afaedc0ed439。経路・環境情報とwheelのSHA256は results/ に保存した。F11別プロセス復元も成功。
- 最終コードで収集した604試験をすべて実行し、522成功、26失敗、54スキップ、セットアップエラー2件（644.17秒）。数値判定・閾値・凍結ガードやpytestの除外条件は変更していない。全回帰は未合格。
- 失敗26件とエラー2件をPR #56の別チェックアウトで個別に再実行し、全28ノードで同じ分類を再現した。内訳はPhase 2・Gate 2の旧バッチ互換/凍結監査/参照ブランチ/ソルバー10件、legacyの旧モジュール欠落3件、M100のNaN変換1件、SMDデータ・集計前提の失敗12件とエラー2件。比較元の全604件を再実行したという意味ではない。生ログは regression.txt および baseline-*.txt。
