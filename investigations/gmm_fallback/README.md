# 単行GMMフォールバックの尤度共有

PR #56（5545a844）を数値の比較元とし、前回の事前確保実験（7ee9d71）から調査ブランチを分岐した。変更は本ディレクトリ内のみ。研究用スクリプトを起動したプロセスだけが試作メソッドを利用する。

## sklearnの呼出経路

scikit-learn 1.9.1 の BaseMixture.predict は fitted/入力検証後、各成分の log density と log weight を加えた配列 W を求め、axis=1 の argmax を返す。predict_proba はもう一度検証と W の生成を行い、同じライブラリの _logsumexp(W, axis=1, xp=xp) で正規化項を得る。log_resp = W - norm[:, None] の後、xp.exp(log_resp) が各成分の事後確率になる。NSADはその行最大値をconfidenceに使う。混合成分の選択には丸められた確率を使用しない。

full covarianceの場合、sklearnは精度行列のCholesky因子から対数行列式を求め、各成分で (X @ prec_chol) - (mu @ prec_chol) を計算し、square、axis=1のsumを順に適用する。対数密度に成分の対数重みを加えるまでが重複していた。共有案ではこの式の括弧や縮約順序もsklearn自身に委ねる。

score_samples は検証後に自モデルの W から logsumexp を返す。floor holdout構成ではレジームモデルとfloorモデルの適合データ・パラメータが異なる。必要な場合は先にfloor PCAをtransformする。そこで評価する W は共有対象外。

本試作は(1,d)を保ち、既存のGaussianMixture._estimate_weighted_log_probを1回呼び、同じxpとsklearn関数で上の正規化を行う。事前確保した5配列に行単位で結果を書く。独立floorモデルのscore_samplesとPCA.transformは公開メソッドをそのまま呼ぶ。検証とモデル計算のキャッシュは呼出をまたがない。モデル属性の書換え、正常参照・校正・閾値の変更はない。core高速GMMはPR #56の経路を維持し、条件付きモデルはライブのsklearnフォールバックだけが対象。GaussianMixtureのサブクラスは対象外として元経路を使う。

## 数値検証

- 尤度共有単独・事前確保との併用で各12件成功（contracts-reuse.txt、contracts.txt）。既存12契約は比較元をGitから読み込んだPR #56に固定し、全18配列、判定、台帳、エピソード・通知、flush、参照/校正数値を比較。単行、不均等・固定・空分割、HOLD、タグ切替、PR #55の保存済み閾値反例の全17二分割を含む。
- stages.py は公開predict/predict_probaの内部で実際に生成されたWを両方捕捉し、試作のWとdtype・shape・全バイトを照合。正規化項、対数責務、全事後確率、選択成分、confidence、PCA射影、floor尤度、符号付きmarginと判定を比較する。
- M2(K=1)・M3(K=2)でfloor holdoutを使用し、PCA有無を各々検証。個別の中間値試験ではPCAありの検証用detectorを別に適合し、PCAなしのモデルも両実装で明示的にsklearn経路に通した。速度測定にはこの検証設定を使用していない。各モデルの学習済みfloor閾値を横切る入力を二分探索し、両側の判定を確認した。生値は stages.jsonl。
- 既存全回帰の失敗分類は [PR #56の台帳](../../validation/canonical_row/README.md) に記録されている。今回の再実行範囲は数値契約・閾値・イベント・中間値。許容誤差や除外条件の変更はない。

## 性能

同じK=2・既定holdoutの適合済み参照を4案で共有。各構成3反復、案の順を反復ごとにシャッフル。12/38次元、1/64行、1/4エンジン（1エンジン1スレッド）、BLAS/OMP各1スレッド。64行のウォームアップ後に単行96呼出または64行12呼出をエンジンごとに計測した。表は総frames/s と呼出単位のp99（ms）の反復中央値。バッチp99は標本が小さく最大値に近い。事前確保列は前回のカーネル事前確保案で、既定モデルのフォールバックGMMはPR #56と同じ。尤度共有列は今回のGMMのみ、併用列は双方を適用した。

単行演算別の表は同一モデル/行につき128呼出×5反復の中央値。check_and_validateが公開APIごとに発生する適合確認・入力検証のコスト。weightedは1回の尤度行列生成、normalize_expは既計算のWから確率を得るコスト。値にはNumPy/sklearnの呼出を含み、個別測定の和は合算測定に必ずしも一致しない。
|次元|行数|エンジン|PR #56|事前確保|尤度共有|併用|
|---:|---:|---:|---:|---:|---:|---:|
| 12 | 1 | 1 | 918.4 / 3.8 | 901.7 / 3.9 | 1040.0 / 3.7 | 1052.3 / 3.5 |
| 12 | 1 | 4 | 636.4 / 23.6 | 646.7 / 23.5 | 671.9 / 23.7 | 680.1 / 24.6 |
| 12 | 64 | 1 | 1460.1 / 49.8 | 1549.1 / 49.1 | 1838.8 / 37.7 | 1965.3 / 35.2 |
| 12 | 64 | 4 | 1040.5 / 266.5 | 1029.8 / 269.6 | 1117.4 / 246.6 | 1157.8 / 232.4 |
| 38 | 1 | 1 | 1081.8 / 2.8 | 1128.5 / 2.6 | 1168.3 / 2.3 | 1276.4 / 2.9 |
| 38 | 1 | 4 | 600.8 / 30.0 | 675.7 / 27.4 | 691.1 / 29.1 | 674.9 / 28.1 |
| 38 | 64 | 1 | 1887.1 / 38.9 | 1987.0 / 38.0 | 2313.7 / 32.8 | 2377.7 / 34.6 |
| 38 | 64 | 4 | 1202.5 / 274.0 | 1258.7 / 257.0 | 1403.0 / 217.3 | 1473.7 / 236.0 |

|単行の演算（µs）|12次元|38次元|
|---|---:|---:|
| check_and_validate | 37.9 | 37.9 |
| weighted | 27.1 | 28.2 |
| normalize_exp | 22.8 | 21.6 |
| predict | 72.0 | 77.9 |
| predict_proba | 103.9 | 115.2 |
| independent_floor_score | 107.0 | 106.8 |
| pair_public | 182.4 | 191.1 |
| pair_shared | 109.0 | 111.9 |
| reference_fallback | 291.0 | 296.0 |
| trial_fallback | 223.8 | 310.1 |

## 結果の解釈

単行のレジーム・confidence取得は12次元で182.4→109.0 µs、38次元で191.1→111.9 µs。重複していた検証が約38 µs、W計算が27–28 µsで、差の主要部分を説明する。floor scoreの約107 µsは独立モデルの評価として残る。単行フォールバック全体の個別測定では12次元291.0→223.8 µs、38次元296.0→310.1 µsで、後者は悪化した。生値は cost.jsonl。各演算を順番に計時しており、他の演算の中央値との加算整合性は保証できない。

全エンジン経路では、併用案の64行・単一エンジンのスループットがPR #56比で12次元34.6%、38次元26.0%増加。4エンジン・64行でも各11.3%、22.6%増加した。38次元のバッチでは併用案のp99が尤度共有単独より高く、12次元4エンジン単行では併用案のp99が基準より高い。処理量の改善とp99は個別に評価する。

F10の900行では診断9件・通知9件、独立floor GMMを持つK=2の900行では診断9件・通知7件が実際に発生した。両案の64行・不均等分割で各シナリオのPR #56単行スナップショットと全件ビット一致した。生ログは events.txt。

## バージョン互換性と配布

本試作が照合したのはPython 3.12.14、scikit-learn 1.9.1、NumPy 2.5.5、SciPy 1.18.1のCPU/NumPy配列経路。sklearn.mixture._base の _logsumexp・get_namespace、およびGaussianMixture._estimate_weighted_log_prob の xp 引数は公開互換契約の外にある。同名メソッドが存在しても、正規化や縮約の実装が変わればビット比較の再実行が必要になる。

pyproject.toml の現行依存範囲は scikit-learn>=1.0.0。試作は1.9.1に限定され、旧版では非公開シンボルのimport段階から失敗し得る。製品が現在の依存範囲を維持する場合、既知の版・型・バックエンドを確認してから遅延importし、それ以外はPR #56の公開API経路を使う設計が必要。依存範囲の変更、他版の独立検証、製品wheelへの取り込みは今回の調査に含まない。このブランチは配布メタデータと正常参照の保存形式を変更していない。同一環境内のビット比較から異なるCPU間の再現性は推定できない。

## 再現

このブランチのルートで、上記バージョンを使用して実行する。measure.py は全96観測をJSONLで標準出力に返す。cost.py は演算別の各反復値を返す。

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m investigations.gmm_fallback.check
python -m investigations.gmm_fallback.check --reuse-only
python -m investigations.gmm_fallback.stages
python -m investigations.gmm_fallback.events
python -m investigations.gmm_fallback.measure
python -m investigations.gmm_fallback.cost
python -m investigations.gmm_fallback.tables
```
