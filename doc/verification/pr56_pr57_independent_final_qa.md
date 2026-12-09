# PR #56 / PR #57 独立最終品質保証

実施: 黒子（独立QA）。対象は以下のコミットに固定した。

| 対象 | コミット | 備考 |
|---|---|---|
| main | `41c5e6635b3c05011dc22dfd899c5335dafea67a` | PR #53（監査基盤修復）マージ後 |
| PR #56 | `5545a84421d65fa0941392f29daf81886683f1f0` | 起点 `ae1edc16`、`fix/gate1-canonical-row` |
| PR #57 | `567ea556593c73620e2cece5ff52e9dff664c6f0` | 起点はPR #56、DO NOT MERGE |

製品コードは変更していない。許容誤差の緩和、試験の除外・xfail化、mainへのマージ、凍結タグの作成は行っていない。
`§5` の再凍結案のみ、使い捨てブランチ `claude/integ-5657` 上で検証のために適用した。

## 0. 判定

| 対象 | 判定 | 決定的な理由 |
|---|---|---|
| PR #56 単独 | **CONDITIONAL GO** | 単行演算契約は独立に成立し、**F10 欠陥は AMD EPYC 9V74 上で解消を確認**（同一ジョブ内で main 失敗／#56 通過、9V74で2回・9V45で2回）。条件は旧バッチ出力オラクル3件の破棄宣言、凍結基準の再宣言、64行バッチ約52%のスループット低下の受諾 |
| PR #57 追加 | **CONDITIONAL GO** | フォールバックとビット一致は成立。ただし**新規回帰を1件検出**（別プロセスのチェックポイント復元が拒否される。E1）。さらに Optimized は本リポジトリのCI・wheel環境のいずれでも選択されず、実効は #56 と同一（E2） |
| 最新mainとの統合 | **CONDITIONAL GO** | コンフリクト無くマージ可能。再凍結を宣言すれば監査基盤は緑に戻り、突然変異 M1〜M8 は 8/8 検知（M3 は検知が増える）。宣言が無ければ NO-GO |

条件が満たされない状態でのマージはいずれも NO-GO である。とくに次の2点は独立QAが代行できない決定である。

- **PR #56**：PR #52 が守った「正常な有限入力は凍結版とビット一致」という不変条件を意図的に破る（E5）。
- **PR #57**：E1 は未修正のままマージすると、スレッド数の環境変数を export しない運用でチェックポイント復元が壊れる。

## 1. 測定環境

| | このコンテナ（ローカル） | GitHub Actions ランナー | PR作者の検証環境 |
|---|---|---|---|
| CPU | Intel Xeon @ 2.10GHz | **AMD EPYC 9V74 80-Core Processor** | AMD EPYC 9V74 80-Core Processor |
| Python | 3.13.18 | 3.13.18 | **3.12.14** |
| NumPy | 2.5.3（wheel用venvでは2.5.5） | 2.5.5 | 2.5.5 |
| SciPy / sklearn | 1.18.1 / 1.9.1 | 1.18.1 / 1.9.1 | 1.18.1 / 1.9.1 |
| numba / llvmlite | 0.68.1 / 0.50.0 | 0.68.1 / 0.50.0 | 0.68.1 / 0.50.0 |
| OpenBLAS | 0.3.31.dev, 0.3.34.106.0（SkylakeX） | 0.3.31.dev, **0.3.34.237.2**（SkylakeX） | 0.3.31.dev, 0.3.34.237.2（SkylakeX） |

ランナーの値はプローブ `pr5657-f10-probe` が `execution_path.runtime_environment()` を実行して採取した実測値である。
全ての測定で `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1` を設定した。

## 2. PR #56 の承認判定

### 2.1 変更範囲（全ハンク確認済み）

製品コードの変更は2ファイル、合計47行。

- `lambda3_detector/gate2/streaming_engine.py`：`_eval_gmm_batch` / `_eval_kernel_batch` を1行ずつのループに置換し、
  元の式を `_eval_gmm_reference_batch` / `_eval_kernel_reference_batch` として改名保存。
  `StatefulGate1Engine.process_chunk(X_raw, *, canonical_rows: bool = True)`。
- `context_conditioned_nsad/engine.py`：`PerContextNormalModel.eval_gmm(..., canonical_rows: bool = False)` を追加。

呼出側の監査結果。`StatefulGate1Engine` の生成箇所は3つ（`streaming_engine.py:3310`、`context_conditioned_nsad/engine.py:963` と `:1115`）、
その `process_chunk` 呼出は3つだけである。

| 呼出 | 用途 | `canonical_rows` |
|---|---|---|
| `streaming_engine.py:3640` | ライブ推論 | 既定 True |
| `context_conditioned_nsad/engine.py:1448` | ライブ推論 | 既定 True |
| `context_conditioned_nsad/engine.py:967` | 共有スコアラ校正 | 明示 **False** |
| `context_conditioned_nsad/engine.py:1441` | ライブ条件付きGMM | 明示 **True** |

校正経路は明示的に旧バッチ演算を選び、ライブ経路だけが単行演算を選ぶ。設計意図と実装は一致している。
数学的定義、閾値、比較演算、校正アルゴリズムの変更は無い。

### 2.2 旧単行値との一致（全18フィールド・台帳・通知）

追加された `tests/numerical_contract/` は、比較基準を起点コミット `ae1edc16` の**ソースから** `git show` で読み込み、
別モジュールとして独立にロードする。候補自身を基準に使っていないことをソースで確認した。
比較は配列が dtype・shape・生バイト、浮動小数点スカラーが hex で、許容誤差は無い。
比較対象は18フィールド（`frozen_cumulative_ledger` を含む）、
5種のレコード（`emitted_notifications`、`diagnosed_episodes`、ライフサイクル決定、回顧的2種）、
`operational_status`、`comm_loss_events`、`flush()` の結果である。
**基準は「旧エンジンをチャンク1で駆動した値」**であり、候補を `[1]`、16行、128行、全行、空チャンク、
乱数不均等分割で駆動した結果がそれと一致することを要求する。これは依頼の「旧単行値、全18フィールド、台帳・通知とのビット一致」に正確に対応する。

独立再実行（ローカル、スレッド1固定）:

| 対象 | 結果 |
|---|---|
| `tests/numerical_contract`（PR #56） | **12 passed** (58.4 s) |
| `tests/numerical_contract`（PR #57） | **12 passed** (58.6 s) |

### 2.3 正常参照・校正値の維持

契約試験は出力の比較だけではなく、`assert_numeric_tree` により
`old_engine._raw_models` と候補の `_raw_models`、および `fit_context_conditioned_bundle` の戻り値（バンドル全体）を
数値属性まで再帰的にビット比較している。校正値・正常参照が維持されていることは、この比較で担保されている。
`K=1/2`、`K_per_context=1/auto`、12次元/38次元、M2/M3の各組合せで成立する。

### 2.4 PR #55 の閾値反例

`validation/canonical_row/pr55_boundary.json` に保存された反例（12次元、kernel score 0.9999999999999998 対 1.0、
しきい値 125.049…）を16行に複製し、**17通りすべての二分割**で旧単行出力と一致することを確認する試験が
`test_pr55_threshold_counterexample_resolved` として存在し、通過している。
反例が解消したという主張は当環境に限る、と作者自身が明記しており、その限定は妥当である。

### 2.5 AMD EPYC 9V74 での F10

F10（`test_f10_realtime_channel_is_chunk_invariant`）の合否は、同一ジョブ内では決定的だが、
同じCPUモデルでもジョブを跨ぐと反転する（本セッションの先行調査、報告 §7.3）。
したがって比較は**1ジョブ内で main / #56 / #57 を順に走らせる**形でしか成立しない。
そのためのプローブ `.github/workflows/pr5657-f10-probe.yml` を `claude/ci-pr5657-probe` に用意した。
終了状態は pytest から直接取得し、パイプの後では取らない（先行プローブの欠陥）。
F10/F11の試験ファイルは3コミットでバイト同一（blob `6b013b32…` と `1dfa7a5f…`）であり、比較は妥当である。

### 2.6 既存試験への影響（ローカル実測）

| 対象 | PR #56 | 内訳 |
|---|---|---|
| `tests/gate2` | **4 failed / 360 passed / 2 skipped** (375 s) | 旧バッチ一致2件、バイト固定2件 |
| `context_conditioned_nsad/tests`（PR #57で実行） | 3 failed / 26 passed | 旧バッチ一致1件、AST凍結1件、PR #53で修復済みの旧欠陥1件 |

F10はこの環境では**通過**した。作者環境で追加的に失敗していたソルバー4件は、この環境では再現しない。
環境依存の既存欠陥であり、#56 とは無関係である（§4）。

### 2.7 新しい単行演算契約と旧バッチ互換契約の整理

PR #56 の `validation/canonical_row/README.md` は、旧バッチ出力との全ビット一致を**保証しない**ことと、
その理由（PR #55 の反例により旧単行と旧バッチが相互に矛盾するため）を明記しており、
「全回帰合格とは報告しない」とも書いている。文章としての整理は十分である。

一方、**監査基盤の側には旧バッチ契約がそのまま残っている**。次の3件は「バイト固定」ではなく「出力オラクル」であり、
再凍結（ハッシュの付け替え）では解消しない。オラクル自体を新エンジンから再生成するという決定が別途必要である。

1. `tests/gate2/test_comm_loss_before_nonfinite.py::test_normal_finite_input_bit_identical_to_frozen_v521_tag`
2. `tests/gate2/test_v521_f10_f11_regressions.py::test_realtime_outputs_and_notifications_are_bit_identical_to_v52_frozen`
3. `context_conditioned_nsad/tests/test_comm_loss_before_nonfinite.py::test_context_engine_finite_stream_bit_identical_to_origin_main`

とくに 1 と 3 は、PR #52（通信途絶パッチ）が守った「正常な有限入力の出力は凍結版と一致する」という不変条件である。
PR #56 はこれを意図的に破る。**この不変条件の破棄は、PR #56 の承認そのものと同じ重さの決定**であり、
独立QAの側で代行できない。これが PR #56 を GO ではなく CONDITIONAL GO とする理由である。

## 3. PR #57 の承認判定

### 3.1 変更範囲

| ファイル | 行 | 内容 |
|---|---|---|
| `lambda3_detector/gate2/execution_path.py` | +114（新規） | 検証済み環境・モデル型の判定と `execution_info` の生成 |
| `lambda3_detector/gate2/_optimized_gate1.py` | +60（新規） | 非公開sklearn APIを使う尤度共有とカーネル作業領域の再利用 |
| `lambda3_detector/gate2/streaming_engine.py` | +32 | 構築時の経路解決、`execution_info`、チェックポイントv3 |
| `context_conditioned_nsad/engine.py` | +12 | `execution_info` の委譲、コンテキスト検出器の引渡し、条件付き尤度共有 |
| `pyproject.toml` | +1/-1 | `threadpoolctl>=2.0` を依存に追加、wheelに `context_conditioned_nsad` を同梱 |

### 3.2 Optimized は実際に選ばれるか（最重要）

`execution_path.resolve()` は Optimized を選ぶ条件として、依存版・OS・アーキテクチャ・BLAS版・スレッド数・モデル型に加えて
**`env["python"] == "3.12.14"` と `env["cpu"] == "AMD EPYC 9V74 80-Core Processor"` の文字列完全一致**を要求する。

実測した3つの環境すべてで Optimized は選ばれない。

| 環境 | 要求 | 選択 | 理由 |
|---|---|---|---|
| GitHub Actions ランナー（`pr5657-f10-probe` 実測） | Optimized | **Standard** | `unverified environment` |
| このコンテナ | Optimized | **Standard** | `unverified environment` |
| wheel単独venv（NumPy 2.5.5 / sklearn 1.9.1） | Optimized | **Standard** | `unverified environment` |

ランナーは CPU・NumPy・SciPy・sklearn・numba・llvmlite・OpenBLAS版・SkylakeX・pthreads・1スレッド・array API 無効の
**すべてが作者の検証環境と一致する**。唯一の不一致は Python のパッチ版（3.13.18 対 3.12.14）である。
本リポジトリのCIは3ワークフローすべてで `python-version: '3.13'` を固定しているため、
**現状のCIでは Optimized が選択されることが構造的に有り得ない**。

したがって依頼の「実際のOptimized選択を確認し、Standardへのフォールバックを成功と誤認しないこと」については、

- 誤認防止の仕掛け自体は**実装されている**。作者の検証スクリプトは
  `contracts.py` で `assert info["path"] == os.environ["NSAD_GATE1_PATH"]`、
  `events.py` で `assert engine.execution_info["path"] == mode`、
  `wheel.py` で `assert info["path"] == sys.argv[1]` と
  `("lambda3_detector.gate2._optimized_gate1" in sys.modules) == (info["path"] == "Optimized")` を課しており、
  フォールバックを成功と数えない。この設計は妥当である。
- しかし**独立QAとして Optimized の実選択を確認できた環境は無い**。Optimized 側の証拠は作者の単一サンドボックスに限られる。
  この一点は独立検証として未達であり、`§3.3` の代替測定で補っている。

### 3.3 Optimized 演算のビット一致（代替測定）

環境ゲートを開けられないため、`execution_path.resolve` を**テストハーネス側で差し替えて**
`_optimized_gate1.likelihood` を強制注入し、PR #56 の契約試験12件をそのまま実行した。製品コードは変更していない。

| 実行 | 結果 |
|---|---|
| `tests/numerical_contract`（Optimized 強制） | **12 passed** (51.1 s) |
| 実際に実行された Optimized カーネル | `likelihood` 2344回 / 13923行、`kernel` 450回 / 23602行 |

呼出回数を計測して、分岐が実際に通ったことを確認している（通らずに緑になっていない）。
Intel Xeon / Python 3.13.18 / NumPy 2.5.3 という**検証環境ではない**CPU・依存版でも、
Optimized の演算は旧単行値とビット一致した。等価性が単一サンドボックスの偶然ではないことの傍証である。

### 3.4 試験されていない分岐

`context_conditioned_nsad/engine.py:1443` の
`if shared is not None and not cmod.fast_gmm_ok:` は、**どの試験からも実行されない**。
強制注入下での呼出元を型別に集計すると `likelihood` の呼出元は `StatefulGate1Engine` のみで、
`PerContextNormalModel` は一度も現れない。

`PerContextNormalModel.fast_gmm_ok` が False になるのは `det.floor_pca is not None` の場合だけであり、
`floor_pca` は `floor_reduce_dims` を明示したときにしか生成されない。
`fit_context_conditioned_bundle` はこの引数を公開していないため、公開フィッタ経由では到達できない。
属性互換性（`det` / `ll_floor` / `ll_clean_iqr` / `regime_offset`）はソース上で確認したが、実行は確認できていない。
数値経路に未実行の分岐が残ることは記録しておく。

### 3.5 チェックポイント v3

`CHECKPOINT_FORMAT_VERSION` は `nsad_v5.2.1_stateful_streaming_v2` から `nsad_stateful_streaming_v3` へ変わり、
`get_state_dict()` に `execution_info`（経路＋実行環境）が入る。独立に13項目を確認した（全件成立）。

| 項目 | 結果 |
|---|---|
| C1 v3形式で保存できる | ○ |
| C2 同一プロセス復元で `execution_info` が保持される | ○ |
| C3 別プロセスで復元できる | ○ |
| C4 別プロセス復元後の続きの出力が18フィールド・記録までビット一致 | ○ |
| C5 復元後の経路が一致 | ○ |
| C6 CPU文字列の差異を拒否 | ○ |
| C7 経路の差異を拒否 | ○ |
| C8 `execution_info` 欠落を拒否 | ○ |
| C9 依存版の差異を拒否 | ○ |
| C10 BLASスレッド数の差異を拒否 | ○ |
| C11 v2形式の state_dict を拒否（`Incompatible checkpoint version`） | ○ |
| C12 v2形式のエンベロープを拒否（`Invalid or unsupported … envelope`） | ○ |
| C13 稼働中に `NSAD_GATE1_PATH` を変えても選択済み経路は動かない | ○ |

移行手順について。v2 は拒否されるだけで、v2→v3 の変換手段は無い。READMEの指示は
「旧状態の継続には保存元のエンジンを使う」であり、**実質的に移行手順は存在しない**。
ローリング更新では旧プロセスで状態を使い切る運用が前提になる。この点は明記されており、運用判断の対象である。

### 3.5.1 新規回帰：F11 の別プロセス復元が落ちる（#57 のみ）

> **訂正あり**: 本節は「E1 は CI では隠れる」と結論しているが、`gate2-full` ジョブでは実際に発火する。§10.3 を参照のこと。

`tests/gate2/test_v521_f10_f11_regressions.py::test_f11_cross_process_hashseed_determinism_and_trust_boundary`
が **#57 で失敗する**。main と #56 では通る。CIプローブ5ジョブ全て（EPYC 9V74×2、9V45×2、Intel Xeon 6975P-C×1）で再現し、
ローカルでも再現した。

原因を特定した。`execution_info.environment.pools[].num_threads` がチェックポイント同一性の一部であり、
この値は「BLASが初期化された時点の環境変数」で決まる。

- 親（pytest）プロセス：`tests/gate2/experiments/_v52_fixture.py:19-21` が
  `os.environ.setdefault('OMP_NUM_THREADS', '1')` 等を**import時に**実行する。
  その時点でBLASは既に初期化済みなので、親の `num_threads` は 4（= nproc）。
- 子プロセス：同じ環境変数を**起動時から**受け取るので `num_threads` は 1。
- よって保存時 4、復元時 1 となり `CheckpointIdentityError: Checkpoint numerical path/environment mismatch` で拒否される。

診断出力（ローカル再現、`load_state_dict` を計測用に包んで取得）:

```
V3DIFF keys=['pools'] path='Standard'/'Standard'
V3DIFF pools saved=[… "num_threads": 4 …]
V3DIFF pools now  =[… "num_threads": 1 …]
```

重要なのは次の2点である。

1. **CIでは見えない。** main の `regression.yml` はジョブ全体に `OMP_NUM_THREADS: '1'` を export するため、
   親も子も 1 になり緑になる。プローブの `threads=default` 系列だけがこの欠陥を露出させた。
2. **本リポジトリ自身が同じ書き方をしている。**
   `context_conditioned_nsad/experiments/run_stage2_p1b_tag_swap.py:763-764` は
   `os.environ.setdefault("OMP_NUM_THREADS", "1")` をPython内で実行する。
   この型の起動スクリプトから保存したチェックポイントは、子プロセスでは復元できない。

数値的には何も壊れていない復元を同一性検査が拒否している。スレッド数は「数値環境の同一性」の指標として不適切である
（観測値がBLAS初期化のタイミングに依存する）。**これは #57 の欠陥として研究開発部門に返す。**

付随して、同じ仕掛けから次の2点も観測した（ローカル、`threadpoolctl.threadpool_limits(2)` 下）。

- `get_state_dict()` と `save_checkpoint()` が
  `CheckpointIdentityError: Numerical environment changed since engine construction` で**失敗する**。
  sklearn / joblib / numba がスレッドプールを一時的に制限している最中に定期チェックポイントが走ると、保存が失われる。
- 復元側で `OMP_NUM_THREADS` が 2 になっているだけで復元が拒否される（設計通りだが、ホスト移行・設定変更での再開は不可能になる）。

なお `execution_info` は `copy.deepcopy` を返す防御的コピーであり、外部からの改変は効かない（確認済み）。
`NSAD_GATE1_PATH` に不正値を与えると構築時に `ValueError: NSAD_GATE1_PATH must be Standard or Optimized` で止まる（確認済み）。

### 3.6 wheel単独環境と別プロセス復元

#57 から wheel を自前でビルドし（`lambda3_detector-0.1.1-py3-none-any.whl`、
sha256 `a59cb509af339d4c903f178f9483af0f3b8f14f9cd24a5c6aa3ac0604f44fc52`）、
チェックアウト外の新規venvへ**宣言依存ごと**インストールし、`python -I` で15項目を確認した。

| 構成 | 選択 | 理由 | ダイジェスト |
|---|---|---|---|
| wheel venv（NumPy 2.5.5 / sklearn 1.9.1）、Standard要求 | Standard | `requested Standard` | `6d3137af…` |
| 同、Optimized要求 | **Standard** | `unverified environment` | `6d3137af…` |
| 実物の scikit-learn **1.8.0** の venv、Optimized要求 | **Standard** | `unverified environment` | `6d3137af…` |

3構成すべてで18フィールド＋記録＋flushのダイジェストが一致し、`_optimized_gate1` は
`sys.modules` に一度も現れなかった（非公開API依存モジュールは条件を満たすまでロードされない）。
`lambda3_detector` と `context_conditioned_nsad` は venv 内から import され、
`sys.path` にリポジトリへ戻る経路は無い（検査済み）。
別プロセス復元も成立し、続きの出力はビット一致した。

`pyproject.toml` の `include` は `context_conditioned_nsad`（`*` 無し）で、サブパッケージ
`experiments` / `tests` を意図的に外している。実行時に必要なモジュールは6件すべて同梱されており、妥当である。
`threadpoolctl>=2.0` が `Requires-Dist` に入り、sklearn の下限は `>=1.0.0` のまま引き上げられていない。

### 3.7 性能の独立再測定

**PR #57 は性能改善を主張していない。** PR本文にも `validation/optimized_gate1/README.md` にも数値が無い。
したがって「再測定すべき主張」は存在しないため、判断材料として自前に測定した。

同一コンテナ、Intel Xeon、スレッド1固定、12次元 K=2、各条件で新規プロセス・warm up 2回・256呼出。
64行は3反復、1行は1反復。信頼区間は算出していない。

| chunk | 対象 | frames/s（中央値） | main比 | #56比 |
|---|---|---|---|---|
| 64 | main `41c5e663` | 2364.8 | — | — |
| 64 | PR #56 | 1134.2 | **−52.0%** | — |
| 64 | PR #57（実際に選ばれる Standard） | 1134.7 | −52.0% | **+0.0%** |
| 64 | PR #57（Optimized 強制） | 1333.1 | **−43.6%** | +17.5% |
| 1 | main `41c5e663` | 927.2 | — | — |
| 1 | PR #56 | 924.8 | −0.3% | — |
| 1 | PR #57（Standard） | 904.1 | −2.5% | −2.2% |
| 1 | PR #57（Optimized 強制） | 958.8 | +3.4% | +3.7% |

64行バッチで約52%のスループット低下を独立に確認した（作者報告の12次元 約55%と整合）。
Optimized を強制してもその損失の約3分の1しか回復せず、main 比では依然 −43.6% である。
そして `§3.2` の通り Optimized は実際には選ばれないため、**#57 を入れても実効スループットは #56 と同じ**である。

参考として、`StatefulGate1Engine._fast_gmm_ok` はコアエンジンの既定構成で **False** である
（`det.floor_gmm is gmm` が成り立たないため）。したがってコア Gate 1 は1行ごとに
sklearn の `predict` / `score_samples` / `predict_proba` を呼ぶ遅い経路を通る。
#57 の `likelihood` はこれを1回の `_estimate_weighted_log_prob` に畳む。最適化対象の選定自体は妥当である。

## 4. 回帰・統合監査（26失敗・2エラーの分類）

作者が `validation/optimized_gate1/results/regression.txt` に記録した 26 failed + 2 errors の
**全28ノードを抽出**し、ソルバー3件を除く25ノードを main `41c5e663` と PR #57 で同一条件・同一環境で実行して突き合わせた。

| 分類 | 件数 | ノード | main `41c5e663` での結果 | 由来 |
|---|---|---|---|---|
| A 既存欠陥（#56/#57と無関係） | 16 failed + 2 errors | `tests/legacy/test_split_equivalence.py` 3件、`tests/m100/phase2/test_phase2.py` 1件、`tests/smd/phase2b` 4件＋収集エラー2件、`tests/smd/phase2b_k` 8件 | **全件同じく失敗** | データ欠如・集計前提・旧モジュール欠落 |
| B 既存欠陥（当環境では再現せず） | 3 | `test_both_orders_reanalyse_each_segment` 2件、`test_raising_the_budget_converges_and_improves_the_objective` | 当環境では通過（#56適用の `tests/gate2` 全走でも通過） | 未変更のソルバー。作者環境では起点でも再現と報告 |
| C 既存欠陥（PR #53 で修復済み） | 1 | `test_p1b_tag_swap.py::test_verification_targets_and_existing_p1_are_completely_untouched` | **通過** | #56/#57 の起点 `ae1edc16` が #53 を含まないため単独では失敗。統合後は通過 |
| D 新規・意図的（旧バッチ出力オラクル） | 3 | `test_normal_finite_input_bit_identical_to_frozen_v521_tag`、`test_realtime_outputs_and_notifications_are_bit_identical_to_v52_frozen`、`test_context_engine_finite_stream_bit_identical_to_origin_main` | 通過 | #56 の単行統一。再凍結では解消しない（§2.7, §5.3） |
| E 新規・意図的（バイト/ダイジェスト固定） | 3 | `test_pinned_artefacts`、`test_pinned_module_digests`、`test_frozen_v521_core_is_completely_untouched` | 通過 | #56/#57 の変更を正しく検知。再凍結で解消（§5.2） |

合計 18 + 3 + 1 + 3 + 3 = **28**。作者の分類と一致し、**#56/#57 に起因する新規回帰はD・Eの6件のみ**で、
いずれも意図された契約変更ないしその検知である。

`comm -13` による突き合わせ結果（25ノード、同一コマンド・同一環境）:

- main `41c5e663`: 16 failed / 7 passed / 2 errors
- PR #57 `567ea556`: 23 failed / 0 passed / 2 errors
- 差分7件 = D 3件 + E 3件 + C 1件。main のみで失敗するノードは**ゼロ**。

### 4.1 作者の28件に入っていない新規回帰が1件ある

`§3.5.1` の `test_f11_cross_process_hashseed_determinism_and_trust_boundary` は作者の28件に含まれない。
README の再実行手順が `export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` を前置しているため、
**作者の測定条件ではこの欠陥が隠れる**。スレッド変数を export しない条件でのみ露出する。
したがって回帰件数は正しくは **26+1 失敗・2エラー**（#57時点、スレッド変数非設定時）である。


## 5. 最新mainとの一時統合と凍結基準の再宣言案

### 5.1 統合

`origin/main` (`41c5e663`) に `pr/56` → `pr/57` の順でマージした。**両方ともコンフリクト無し**。
統合コミット `34fcde8`（使い捨てブランチ `claude/integ-5657`、mainへは push しない）。

統合直後の監査基盤:

| 対象 | 結果 |
|---|---|
| `tests/freeze_guards` | **4 failed / 57 passed / 3 skipped** |
| `context_conditioned_nsad/tests` | **2 failed / 27 passed** |

4件の内訳は、監査基盤が #56/#57 の変更を**正しく検知している**ことを示す。

1. `test_frozen_tree[v5.2.2-candidate]`：`ae1edc16` 比で `streaming_engine.py` が変更
2. `test_frozen_segments[streaming_engine]`：`NSADStreamingEngine.get_state_dict` / `load_state_dict` /
   `StatefulGate1Engine`（`__init__`、`_eval_gmm_batch`、`_eval_kernel_batch`、`process_chunk`）が変更
3. `test_no_module_level_statement_was_lost[streaming_engine]`：
   `CHECKPOINT_FORMAT_VERSION = 'nsad_v5.2.1_stateful_streaming_v2'` が消えた
4. `test_frozen_segments[context_engine]`：`ContextConditionedNSADEngine`、`PerContextNormalModel.eval_gmm`、
   `fit_context_conditioned_bundle` が変更

ガード自身のメッセージが述べる通り、これらは「機能追加」ではなく「凍結された定義の変更」であり、
carve-out を広げるのではなく**再凍結の決定**が必要である。

PR #53 で修復した `test_p1b_tag_swap`（削除済みブランチ参照）は統合後に**通る**。
PR #56/#57 単独で失敗していたのはこの既存欠陥であり、#56/#57 とは無関係である。

### 5.2 再宣言案（V5.2.3候補）

検証のために `claude/integ-5657` 上で次を適用した（コミット `0fbffb9`）。製品コードは一切触っていない。

| ファイル | 変更 |
|---|---|
| `tests/freeze_guards/_freeze_manifest.py` | `RELEASES` に `"v5.2.3-candidate": (34fcde8…, {CORE: cf3473a1303ee842, CONTEXT: 669e257791bd93e2})` を追加。`v5.2` / `v5.2.1` / `v5.2.2-candidate` の行は履歴として保持 |
| 同 | `V522_TREE_BASELINE/PREFIXES` → `V523_TREE_BASELINE/PREFIXES`（活性な木凍結の基準を前進させる） |
| 同 | `SEGMENT_FROZEN[CORE_ENGINE]` → `(34fcde8…, ())`、`SEGMENT_FROZEN[CONTEXT_ENGINE]` → `(34fcde8…, ())`。**carve-out はゼロ** |
| 同 | `LEGACY_FIXTURE_PINS` の `_v521_fixture.V521_STREAMING_DIGEST` 行を新ダイジェストへ |
| `tests/freeze_guards/test_frozen_tree.py` | `BASELINES` の活性行を `v5.2.3-candidate` に |
| `tests/gate2/experiments/_v52_fixture.py` | `PINNED` の `streaming_engine.py` を `cf3473a1303ee842` に |
| `tests/gate2/experiments/_v521_fixture.py` | `V521_STREAMING_DIGEST` を `cf3473a1303ee842` に |
| `context_conditioned_nsad/tests/test_stage0_causal_schema.py` | 比較基準を `v5.2.1` タグから `FREEZE_COMMIT` に変更。`v5.2.1` タグ不変性の検査は維持。AST許容集合（`NSADStreamingEngine` と `process_chunk`）を**撤去** |

`COMM_LOSS_PREDICATE`、`V51_FROZEN_MODULES`、`P1B_*`、`PINNED_TAGS` は変更不要（#56/#57 は触っていない）。

適用後の結果:

| 対象 | 結果 |
|---|---|
| `tests/freeze_guards` | **62 passed / 3 skipped**（`v5.2.3-candidate` 行追加で試験総数は 64→65） |
| `context_conditioned_nsad/tests` | **1 failed / 28 passed** |
| `v52_digest_pin` / `v521_digest_pin` | 両方成立 |
| 突然変異 M1〜M8 | **8/8 検知、未変異の木で5ガードすべて緑、事前に落ちているガードは無し** |

| 突然変異 | 検知したガード |
|---|---|
| M1 凍結クラス内の数値定数 | freeze_guards, legacy_frozen_core, v52_digest_pin, v521_digest_pin |
| M2 `process_chunk` 以外のメソッド | freeze_guards, legacy_frozen_core, v52_digest_pin, v521_digest_pin |
| M3 `process_chunk` 内の途絶判定 | freeze_guards, **legacy_frozen_core**, v52_digest_pin, v521_digest_pin |
| M4 他の凍結Gate 2モジュール | 5ガードすべて |
| M5 `phase2_embedded` の定数 | freeze_guards, legacy_frozen_core, legacy_p1b_baseline |
| M6 Phase 2 の途絶判定 | freeze_guards |
| M7 凍結モジュールの削除 | freeze_guards, legacy_frozen_core, legacy_p1b_baseline, v521_digest_pin |
| M8 名前を覆う新規モジュール | freeze_guards |

M3 は再宣言前は `legacy_frozen_core` の射程外だった（`process_chunk` が carve-out だったため）。
carve-out を撤去したことで**検知が増えている**。検知能力は維持どころか向上する。

### 5.3 再宣言では解消しない3件

`§2.7` の3件は出力オラクルであり、ダイジェストの付け替えでは解消しない。
再凍結を適用した統合ブランチでも
`context_conditioned_nsad/tests/test_comm_loss_before_nonfinite.py::test_context_engine_finite_stream_bit_identical_to_origin_main`
は残る。**オラクルを新エンジンから再生成するという決定が別途必要**で、これは独立QAの権限ではない。

## 6. PR #51（Phase 2 チェックポイント／状態管理）との将来的な統合影響

PR #51 は Phase 2 専用のチェックポイント
`CONTEXT_CHECKPOINT_FORMAT_VERSION = "nsad_v5.2.1_phase2_context_streaming_v1"` と、
`ContextConditionedNSADEngine.get_state_dict` / `load_state_dict` / `save_checkpoint` / `load_checkpoint` を追加する
（コア `NSADStreamingEngine` のものとは意図的に別系統）。その `state` には
`gate1_scorers_state`（= `StatefulGate1Engine.get_state()`）が入る。

#57 は **コア側だけ** に `execution_info` を追加する。#51 の Phase 2 チェックポイントには経路・環境の同一性が入らない。
両者が入ると次の非対称が生じる。

1. **Phase 2 の状態は経路・環境を証明しない。** Optimized で保存した Phase 2 状態を Standard のエンジンへ、
   あるいは別CPUへ、拒否されずに復元できる。コア側は拒否する。同じ製品内で保証水準が食い違う。
2. **版名の規約が分岐する。** #57 はコア側を `nsad_v5.2.1_…` から `nsad_stateful_streaming_v3` に改名して
   版接頭辞を落としたが、#51 は `nsad_v5.2.1_phase2_context_streaming_v1` のままである。
3. `ContextConditionedNSADEngine.execution_info`（#57が追加、読み取り専用）は存在するので、
   #51 の `get_state_dict` に `execution_info` を入れ、`load_state_dict` で
   `path` と `environment` を照合し、`CONTEXT_CHECKPOINT_FORMAT_VERSION` を `v2` に上げるのが最小の整合策である。
   ただし `§3.5.1` の欠陥（`pools[].num_threads` を同一性に含めること）を先に直さないと、
   同じ復元拒否が Phase 2 にも複製される。

したがって**マージ順の条件**として次を提示する。#51 と #57 のうち後にマージする側が、
Phase 2 チェックポイントの同一性情報を揃える責任を負う。先に #57 が入る場合は、
#51 側の受入条件に「`execution_info` の記録と照合」を追加すること。

## 7. 所見（研究開発部門へ返す）

凍結実装・製品コードは変更していない。以下は新規欠陥ないし決定事項として返す。

| ID | 対象 | 種別 | 内容 |
|---|---|---|---|
| **E1** | PR #57 | **欠陥（高）** | `pools[].num_threads` をチェックポイント同一性に含めたため、数値的に正しい別プロセス復元が拒否される。`test_f11_cross_process_hashseed_determinism_and_trust_boundary` が CI プローブ5ジョブ全てとローカルで失敗。さらにリポジトリ既存の `regression` ワークフローの `gate2-full` ジョブでも、スレッド変数が与えられているにもかかわらず2回とも失敗した（§10.3）。スレッド数の観測値はBLAS初期化のタイミングに依存するため同一性指標に不適。リポジトリ自身の起動スクリプト（`run_stage2_p1b_tag_swap.py:763`）が同じ書き方をしている（§3.5.1） |
| **E2** | PR #57 | 設計 | Optimized の選択条件が `python == "3.12.14"` と CPU 文字列の完全一致を要求するため、本リポジトリのCI（`python-version: '3.13'` 固定）、このコンテナ、wheel単独venv のいずれでも選択されない。ランナーは Python のパッチ版だけが不一致で他は全一致。実効上 #57 は no-op（§3.2, §3.7） |
| **E3** | PR #57 | 欠陥（中） | sklearn / joblib / numba がスレッドプールを一時制限している間、`get_state_dict()` と `save_checkpoint()` が `CheckpointIdentityError` で失敗する。定期チェックポイントがその瞬間に当たると保存が失われる（§3.5.1） |
| **E4** | PR #57 | 被覆 | `context_conditioned_nsad/engine.py:1443` の条件付き尤度共有分岐は、公開フィッタが `floor_reduce_dims` を出さないため到達不能で、作者の検証ハーネスを含めどの試験からも実行されない（§3.4） |
| **E5** | PR #56 | **決定要求** | PR #52 が守った「正常な有限入力はPhase 2・コアとも凍結版とビット一致」という不変条件を意図的に破る。旧バッチ出力オラクル3件は再凍結では解消せず、オラクル再生成の決定が必要（§2.7, §5.3） |
| **E6** | PR #56 | 性能 | 64行バッチで約52%のスループット低下を独立に確認。#57 の Optimized を強制してもその約3分の1しか回復しない（§3.7） |
| **E7** | 統合 | 決定要求 | 監査基盤の再凍結宣言が必要。ガード自身が「carve-out の拡大ではなく再凍結の決定」を要求する。再宣言案で M1〜M8 は 8/8 検知、M3 の検知は増える（§5.2） |
| **E8** | PR #51 × #57 | 整合 | Phase 2 チェックポイントに経路・環境の同一性が入らず、保証水準がコア側と食い違う。後にマージする側の受入条件に加えること。ただし E1 を先に直すこと（§6） |
| **E9** | PR #57 | 軽微 | `StatefulGate1Engine` の構築ごとに `threadpool_info()` と `/proc/cpuinfo` を読む。校正用の一時エンジン（`context_conditioned_nsad/engine.py:963`）でも毎回走る |
| **E10** | PR #57 | 軽微 | `_optimized_gate1.py` は wheel に同梱される。ゲート外から誤って import されると、import 時点で非公開 sklearn API を参照するため他版で破綻する。ロードはゲート通過後に限る設計なので現状は問題ないが、`__init__` 等からの誤参照を防ぐ手当てが望ましい |
| **E11** | main（既存） | 観測性 | `regression.yml` がランナーの CPU 型番もスレッド環境も記録しないため、F10 と solver budget の間欠的な赤／緑の原因をログから事後判定できない。同一コミットの2実行で `v521-f10-f11` が failure と success に分かれた。凍結基準の信頼性に直接かかわる（§10.6） |

## 8. 最終判定

### 8.1 PR #56 単独：CONDITIONAL GO

満たされている:

- 旧単行値との全18フィールド・台帳・通知・status・途絶イベント・flush のビット一致（許容誤差なし、基準は起点コミットのソースから独立ロード）
- 正常参照・校正値の維持（`assert_numeric_tree` による数値属性の再帰ビット比較）
- PR #55 の閾値反例の解消（16行・17分割すべて）
- **AMD EPYC 9V74 での F10 欠陥の解消**（同一ジョブ内で main 失敗／#56 通過を 9V74 で2回、9V45 で2回）
- 新契約と旧バッチ契約の文章としての整理（保証しない範囲の明示を含む）

承認条件:

1. 旧バッチ出力オラクル3件の破棄（またはオラクル再生成）を明示的に宣言すること（E5）
2. `§5.2` の凍結基準再宣言を採用すること（E7）
3. 64行バッチで約52%のスループット低下を受諾すること（E6）

条件1・2が未決のままマージすると監査基盤が赤のまま残り、M6/M8 の唯一の検知手段が失われるため **NO-GO** とする。

### 8.2 PR #57 追加：CONDITIONAL GO（ただし現状の実効は no-op）

満たされている:

- Standard での #56 とのビット一致（3構成の wheel 環境で同一ダイジェスト）
- Optimized 演算の #56 とのビット一致（強制注入、呼出回数を計測して分岐到達を確認、非検証CPUでも成立）
- 非対応環境・モデル型・依存版での安全なフォールバック（sklearn 1.8.0 実物を含む）。フォールバックを成功と誤認しない検査が作者ハーネスに実装済み
- 稼働中の演算経路固定（環境変数の後からの変更は効かない）
- wheel単独環境と別プロセス復元（15項目）
- checkpoint v3 の環境・経路不一致拒否と v2 拒否（13項目）

承認条件:

1. **E1 を修正すること。** これは新規回帰であり、現状では CI がスレッド変数を export しているために隠れている。
   `pools[].num_threads` を同一性から外す（あるいはスレッド数を同一性ではなく参考情報として記録する）
2. E3 を修正すること（保存が落ちない設計にする）
3. E2 について、Optimized を実際に選べる環境を定義するか、Python のパッチ版一致要求を緩めるか、
   いずれにせよ「どこで有効になるのか」を運用として確定すること。現状では本リポジトリのCIで一度も有効にならない
4. E4 の分岐に到達する試験を用意するか、分岐を落とすこと
5. v2→v3 の移行手順（旧プロセスで状態を使い切る運用）を運用文書に明記すること

E1 が未修正のままマージすると、スレッド変数を export しない運用で**チェックポイント復元が壊れる**ため **NO-GO** とする。

### 8.3 最新mainとの統合：CONDITIONAL GO

- 両PRは `41c5e663` へ**コンフリクト無く**マージできる
- 再凍結を宣言しなければ `tests/freeze_guards` 4件＋Phase 2 2件が赤のまま
- `§5.2` の再宣言を適用すると `tests/freeze_guards` 62 passed / 3 skipped、Phase 2 は残り1件（E5のオラクル）、
  突然変異 **M1〜M8 は 8/8 検知**、M3 の検知は再宣言前より増える
- PR #51 と同時に進めるなら E8 のマージ順条件を適用すること

したがって統合の判定は「再凍結の宣言が先行する限り GO、宣言が無ければ NO-GO」である。

## 9. 変更していないもの

- 製品コード（`lambda3_detector/`、`context_conditioned_nsad/`、`phase2_embedded/`）
- 閾値・許容誤差・比較演算・数学的定義
- 既存試験の除外、skip/xfail 化、パラメータの削除
- PR #56 / PR #57 のファイル
- 既存の結果ファイル（`results/` 配下の既存JSON・ログ）
- `main` への反映、および凍結タグの作成

`§5.2` の再凍結案は使い捨てブランチ `claude/integ-5657` 上の検証用適用のみで、`main` には入れていない。


## 10. 追補: GitHub Actions による CI レベルの追認（2026-12-09）

§1〜§9 はすべて手元の三環境（本コンテナ／自作1ジョブプローブ／wheel専用venv）での実測である。報告書を PR として上げたところ、リポジトリ既存のワークフローが main・#58（報告のみ）・#59（統合＋再凍結案）の三者に走ったので、その結果で §2.5 / §3.5.1 / §4 / §5 を照合した。CI 設定・製品コード・試験はいずれも変更していない。

なお `v521-f10-f11` と `gate2-full` は**同一コミットに対して2回ずつ**走っている（ブランチ push と PR の二重起動）。この重複がかえって有用な情報を与えた。

### 10.1 観測されたジョブ結果

| 対象 | head | run / job | ジョブ | 結果 | 失敗ノード |
|---|---|---|---|---|---|
| main | `41c5e663` | 48227735363 | freeze-guards | success | — |
| main | `41c5e663` | 48227735626 / 148043551209 | v521-f10-f11 | failure | `test_f10_realtime_channel_is_chunk_invariant` |
| main | `41c5e663` | 48227735626 / 148043551198 | gate2-full | failure | `test_stage3_solver_budget::test_raising_the_budget_converges_and_improves_the_objective`（1F/363P/2S） |
| main | `41c5e663` | 48227735626 | phase2-context / phase2-embedded / v52-streaming-regression / causal-invariants | success | — |
| #58 | `254d5167` | 48235065842, 48235131734 | freeze-guards | success | — |
| #58 | `254d5167` | 48235065823 / 148068000073 | v521-f10-f11 | **failure** | `test_f10_realtime_channel_is_chunk_invariant`（1F/41P/1S） |
| #58 | `254d5167` | 48235131628 / 148068218855 | v521-f10-f11 | **success** | —（42P/1S） |
| #58 | `254d5167` | 48235065823 / 148068000107 | gate2-full | failure | solver budget（1F/363P/2S） |
| #58 | `254d5167` | 48235131628 / 148068218857 | gate2-full | failure | `test_f10_realtime_channel_is_chunk_invariant`（1F/363P/2S） |
| #58 | `254d5167` | 両run | phase2-context / phase2-embedded / v52-streaming-regression / causal-invariants | success | — |
| #59 | `0fbffb93` | 48235141064, 48235186448 | freeze-guards | success | — |
| #59 | `0fbffb93` | 48235186441 | guard-self-test | success | — |
| #59 | `0fbffb93` | 148068248736, 148068400419 | v521-f10-f11 | failure | 旧バッチ照合オラクル1件のみ（1F/41P/1S、**F10・F11 は通過**） |
| #59 | `0fbffb93` | 148068249011, 148068400541 | phase2-context | failure | `test_comm_loss_before_nonfinite::test_context_engine_finite_stream_bit_identical_to_origin_main`（1F/28P） |
| #59 | `0fbffb93` | 148068249072, 148068400510 | gate2-full | failure | **4件、2回とも同一**（下記 §10.3・§10.5） |
| #59 | `0fbffb93` | 両run | phase2-embedded / v52-streaming-regression / causal-invariants | success | — |

### 10.2 §2.5（F10）— CI は整合するが、CI 単独では証明にならない

重要な注意点が出た。**同一コミット `254d5167` の2回の `v521-f10-f11` が逆の結果を返した**（job 148068000073 は F10 で失敗、job 148068218855 は 42 passed で全緑）。`gate2-full` も同じコミットで失敗ノードが solver budget と F10 の間で入れ替わっている。

したがって GitHub ランナー上の F10 は非決定的であり、これは §2.5 の実測（AMD EPYC 9V74 / 9V45 で失敗、Intel Xeon 6975P-C で通過）と整合する。ジョブに割り当てられる CPU が抽選であるためと解釈できるが、`regression.yml` は CPU 型番を記録していないので**ログからは事後確認できない**（§10.6）。

結論: **F10 解消の証拠は §2.5 の1ジョブプローブのままである**（main・#56・#57 を同一ジョブ・同一 CPU 上に並べ、`model name` を記録し、9V74×2・9V45×2 で main のみ失敗、#56/#57 は通過）。#59 で F10 が通ること自体は整合する追加観測にすぎず、単独では抽選と区別できない。§2.5 の判定は変更しない。

### 10.3 §3.5.1（E1）— CI でも実際に発火する。所見の格上げ

§3.5.1 では「`regression.yml` がステップ `env:` で `OMP/OPENBLAS/MKL_NUM_THREADS=1` を与えるため、E1 は CI では隠れる」と書いた。前半は正しいが、後半は**誤りだったので訂正する**。

#59 の `gate2-full`（job 148068249072）で `test_f11_cross_process_hashseed_determinism_and_trust_boundary` が、スレッド変数が与えられているにもかかわらず失敗した。子プロセス側の例外は E1 と同一である。

```
File "lambda3_detector/gate2/streaming_engine.py", line 4257, in load_state_dict
  raise CheckpointIdentityError("Checkpoint numerical path/environment mismatch or missing identity")
```

この失敗は `gate2-full` の2回の実行で同一（4 failed / 360 passed / 2 skipped、失敗ノードも同一）であり、抽選ではない。一方、同じノードは同じコミット・同じスレッド環境でも `v521-f10-f11` ジョブ（2回）では通過する。差は**同一プロセス内で先に走る `tests/gate2` の他の試験**だけである。つまり環境変数が固定されていても、プロセス内でスレッドプール構成が動けば（§3.5 の E3 と同じ機構、すなわち `threadpool_limits` 相当の介入）同一性判定は落ちる。

この節の帰結は二つある。

1. E1 は「export を忘れた環境でのみ出る」ものではなく、**`tests/gate2` 全体を1プロセスで回すだけで出る**順序依存の CI 失敗である。main と #58 の `gate2-full`（計3回）では同ノードは通過し、#59 では2回とも失敗するので #57 由来と特定できる。
2. `pools[].num_threads` をチェックポイント同一性に含める設計は、環境変数の固定では守れない。環境変数は同一性の十分条件ではない。

よって E1 の重大度を「新規回帰（運用上の阻害要因）」から **「新規回帰（CI で再現する阻害要因）」** に格上げする。§8 の #57 判定は CONDITIONAL GO のままだが、条件の根拠がより強くなった。

### 10.4 §5（再凍結案）の CI 追認

`claude/integ-5657` 上で `guard-self-test` と `freeze-guards` がいずれも success である。すなわち §5.2 の再凍結案を当てた状態で、凍結3規則と突然変異 M1〜M8 の 8/8 検知が CI 上でも成立する。§5.4 の手元測定（62 passed / 3 skipped）と一致する。

### 10.5 意図的な新規オラクル（D/E 類）の CI 上の現れ方と差分の大きさ

#59 で赤くなるのは §4 の D/E 類、すなわち「旧版とのビット同一」を主張する試験だけである。`gate2-full`（job 148068249072）の4件は次のとおり分類できる。

| 失敗ノード | 分類 |
|---|---|
| `test_v521_f10_f11_regressions::test_realtime_outputs_and_notifications_are_bit_identical_to_v52_frozen` | D（意図的・旧バッチ照合オラクル） |
| `test_comm_loss_before_nonfinite::test_normal_finite_input_bit_identical_to_frozen_v521_tag` | E（意図的・v5.2.1 タグとのバイト固定） |
| `test_stage3_solver_budget::test_raising_the_budget_converges_and_improves_the_objective` | B（main 上でも間欠的に赤。§10.6） |
| `test_v521_f10_f11_regressions::test_f11_cross_process_hashseed_determinism_and_trust_boundary` | **新規回帰 E1**（§10.3） |

E 類の差分の大きさが CI ログで初めて定量化できた。`test_normal_finite_input_bit_identical_to_frozen_v521_tag` は 180 要素のうち 21 要素（11.7%）が不一致で、**最大絶対差 1.55e-15、最大相対差 4.33e-15** である。これは #56 の再計算順序変更による ULP 水準の差であり、数値的な劣化ではない。許容誤差を緩めればこの試験は通るが、§9 のとおり緩和は行っていない。再凍結の宣言で基準側を差し替えるのが正しい処理である。

### 10.6 新規所見 E11（CI の観測性の欠落、main 側の既存欠陥）

同一コミット `254d5167` に対する2回の実行で、`v521-f10-f11` は failure と success、`gate2-full` は solver budget と F10 に分かれた。差分はドキュメントのみなので、**両ノードは同一コードの上で非決定的**である。

- F10 は §2.5 により CPU 依存と判明している。
- `test_raising_the_budget_converges_and_improves_the_objective` は §4 で B 類（手元で再現しない）としていたが、CI では main 上でも間欠的に赤になる。CI ログ上の理由は `STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT`（`nfev: 252809`、`success: False`）で、反復上限に対する収束の揺れである。

ところが `regression.yml` はランナーの CPU 型番もスレッド環境も記録していないため、**どちらの要因で赤／緑になったのかをログから事後判定できない**。main の `v521-f10-f11` が緑で返っても F10 が無いことの証拠にはならない。これは凍結基準の信頼性に直接かかわる。

推奨（本監査では未実施）: 各ジョブの冒頭で `/proc/cpuinfo` の `model name`、`OMP/OPENBLAS/MKL_NUM_THREADS`、および #57 の `execution_info.path` / `reason` を出力すること。#57 の `runtime_environment()` が既にこの情報を持っているので追加実装はほぼ不要である。

### 10.7 判定への影響

§8 の三判定（いずれも CONDITIONAL GO）は変更しない。追補される点は次の三つである。

1. **#57 の条件が強まった**: E1 は手元環境限定ではなく、`tests/gate2` 全体を回す CI ジョブで再現する。修正は必須であり、「環境変数を export すれば回避できる」という緩和は成り立たない（§10.3）。
2. **#57 の条件に E1 の検出手段を追加**: `pools[].num_threads` を同一性から外すか、プロセス内でのプール変化に耐える設計にするかを決めること。現行の `v521-f10-f11` 単独ジョブでは E1 は通過してしまうため、検出は `gate2-full` の順序に依存している。
3. **E11 は main 側の既存欠陥**として研究開発部門に返す。#56 / #57 の判定には影響しない。

§2.5 の F10 解消、§5 の再凍結案、§4 の回帰分類はいずれも CI と整合した。意図しない回帰は #59 の E1 以外には現れていない。
