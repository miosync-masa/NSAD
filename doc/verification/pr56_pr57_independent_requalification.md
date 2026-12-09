# PR #56 / PR #57 独立再QA報告（指摘事項解消確認）

- 監査区分：独立再品質保証（re-QA）。前回独立QA報告（PR #58 / `doc/verification/pr56_pr57_independent_final_qa.md`）を基準とし、**指摘事項の解消確認に限定**する。
- 監査者：独立検証担当（製品コード変更・試験緩和・マージ・凍結タグ作成はいずれも行っていない）。
- 対象コミット（すべて固定・再取得して検証）

| 対象 | コミット | 完全SHA |
|---|---|---|
| main | `2f9a6a0` | `2f9a6a0e318f51739bd704361aa5dcf4d543cebe` |
| PR #56 | `19a15d3` | `19a15d3a9b9c411b7c8afe49ca113f31d8a7e6cf` |
| PR #57 | `501a196` | `501a19694e9e8a321c5b06225ca37f8e14f98b07` |

- 系統関係：`2f9a6a0e` → `19a15d3` → `501a196`。**PR #57 は PR #56 を内包する。** 本報告では #56 を `19a15d3` 単体で評価し、#57 は差分 `19a15d3..501a196` を加えた状態で評価した。承認判定は §8 のとおり**完全に独立**に提出する。
- 前回監査時の製品ツリーとの同一性：`19a15d3` の `lambda3_detector/` `phase2_embedded/` `context_conditioned_nsad/` は前回の #56 ヘッド `5545a844` とバイト一致。`501a196` と凍結ピン `6028673` の差分は**製品モジュール 0 件**（新規CIワークフロー1件、試験5件、`validation/` の検証成果物のみ）。したがって凍結基準の対象バイト列は前回監査で検証したものと同一である。

**判定要約**

| PR | 判定 | 備考 |
|---|---|---|
| **#56** | **GO** | 提示条件 6/6 達成。残存所見は軽微1件のみ。 |
| **#57** | **CONDITIONAL GO** | 提示条件 7/7 達成。ただし本再QAで**新規回帰 E12**（§6.1）を検出したため、その処分を条件とする。 |

残存回帰試験失敗の分離結論：既存欠陥1件（ソルバー予算節点、main 時点から CPU 依存で失敗）、**#56 の新規回帰 0 件**、**#57 の新規回帰 1 件（E12、既定 Standard 運用では発火しない）**。

---

## 1. 監査環境

| 項目 | 値 |
|---|---|
| ローカル | Python 3.13.18 / numpy 2.5.3 / scipy 1.18.1 / scikit-learn 1.9.1 / numba 0.68.1 / llvmlite 0.50.0 / threadpoolctl 3.8.0 |
| ローカルCPU | Intel Xeon @2.10GHz, 4 コア |
| CI（GitHub Actions） | 引いたホストは AMD EPYC 7763 / Intel Xeon 6975P-C / **AMD EPYC 9V74** の3種 |
| 輸入隔離 | `PYTHONPATH=<worktree>` を明示（`/home/user/NSAD` の editable install による遮蔽を排除）。各実行で `inspect.getfile` により実際に読み込まれたモジュールのパスを照合した。 |

---

## 2. 凍結ダイジェストの独立再計算（E7 前提）

監査側スクリプトで `RELEASES` の各行を独立に再計算し、マニフェスト記載値と照合した。

| リリース行 | コミット | core digest | ctx digest | 照合 |
|---|---|---|---|---|
| v5.2.2-candidate | `ae1edc16` | `43c954344de063f6` | `67503ad32ead72f9` | 一致 |
| main | `2f9a6a0e` | `43c954344de063f6` | `67503ad32ead72f9` | 一致 |
| v5.2.3-candidate | `5545a844`（= `19a15d3` の製品バイト） | `38c8179f589d1464` | `52d5c41e421c6b9b` | 一致 |
| pr57-candidate | `6028673`（= `501a196` の製品バイト） | `f4af106cecb02f4d` | `46049b6544f81b34` | 一致 |

---

## 3. PR #56 — 指摘事項の解消確認

### 3.1 E5：旧オラクル3件の独立した旧単行演算基準への移行 → **解消**

製品側は `canonical_rows` キーワードを導入し、**実時間推論は既定で正準単行経路**、校正は歴史的バッチ演算（`_eval_gmm_reference_batch` / `_eval_kernel_reference_batch`、明示 `canonical_rows=False`）を保持する。旧オラクル3件は、**候補コード自身のバッチ経路ではなく、不変の旧コミットのコードに1行ずつ与えた結果**を基準に置き換えられた。

| 試験 | 基準 | 比較 |
|---|---|---|
| `tests/gate2/test_comm_loss_before_nonfinite.py::test_normal_finite_input_bit_identical_to_old_single_row` | `ae1edc16` のコードを `git show` で読み込み、1行ずつ投入 | `tobytes()` 一致 |
| `tests/gate2/test_v521_f10_f11_regressions.py::test_realtime_outputs_and_notifications_are_bit_identical_to_v52_frozen_single_rows` | v5.2 凍結タグのコード、1行ずつ投入 | `tobytes()` 一致。通知の配送インデックスは包含チャンク終端へ再写像 |
| `context_conditioned_nsad/tests/test_comm_loss_before_nonfinite.py::test_context_engine_finite_stream_bit_identical_to_old_single_row` | 旧 ctx コード、かつ**旧コードで独立に再適合した束**（`_build_world(old_context.fit_context_conditioned_bundle)`） | `tobytes()` 一致 |

前回指摘した「基準が欠落時に `pytest.skip` で静かに退避する」点は `pytest.fail('v5.2-frozen oracle is required')` に修正済み（監査側で確認）。

**非空虚性（vacuity）の独立証明**：使い捨て worktree（実 git worktree。`.git` を欠いた複製では `git show` 基準が別理由で失敗するため避けた）で `canonical_rows` の既定値のみを旧挙動へ戻したところ、

- 上記3件すべてが失敗、
- `tests/numerical_contract` の12節点のうち**11件が失敗**（唯一無反応なのは `test_pr55_threshold_counterexample_resolved`。これは同一行のタイル入力のため当該反転に対して原理的に不感であり、期待どおり）。

よって3件は「通るように作られた同一性」ではなく、実際に正準単行演算を拘束している。

### 3.2 E7：再凍結基準の妥当性と歴史的ダイジェストの保持 → **解消**

- `RELEASES` に `v5.2.3-candidate`（`5545a844`）と `pr57-candidate`（`6028673`）を追加。**`ae1edc16`（v5.2.2-candidate）および v5.2 / v5.2.1 の行は provenance として保持**（削除なし）。
- `V523_TREE_BASELINE` → `ACTIVE_TREE_BASELINE` へ改称し、能動基準を一箇所に集約。
- 両エンジンの `SEGMENT_FROZEN` 除外枠（carve-out）を撤去。`test_stage0_causal_schema` も `process_chunk` の除外なしで凍結コミットと比較する。これは**前回より厳格**な方向の変更である。
- `mutation_suite.all_detected` が `not dead` を追加要件とし、「全ガードが常に失敗する＝死んだガード」による偽の全検知を排除。
- M3 は `legacy_frozen_core` でも捕捉されるようになった。
- `freeze-guards`：ローカル **62 passed / 3 skipped**、CI でも `claude/reqa-56`・`claude/reqa-56p` の両方で success。

**軽微所見（承認阻害せず）**：`test_release_commits_are_ordered_and_reachable` の docstring は「main の祖先であること」も述べるが、実際の assert は行間の対ごとの祖先関係のみである。新規2行はまだ main の祖先ではない（マージ前として正しい）。docstring と assert の範囲の不一致を将来整合させることを推奨する。

### 3.3 E11：CIの実行環境記録 → **解消**

`.github/scripts/numerical_environment.py` が追加され、`lscpu`、ライブラリ版、6本のスレッド環境変数、`threadpool_info()` を出力する。`freeze-guards` / guard self-test / `regression` の各ジョブから呼ばれる。新規ジョブ `canonical-single-row` が `tests/numerical_contract` を実行する。

**この記録は本再QAで即座に有用だった**：§6 のソルバー節点の分離は、ジョブごとに CPU を同定できたことによって初めて可能になった。

### 3.4 数値契約・F10/F11・通信途絶・校正値の維持 → **維持**

**校正値については、標本的な一致ではなく全入力に対する一致を構造的に証明した。**

| 比較 | 結果 |
|---|---|
| main `_eval_gmm_batch` の本体 vs #56 `_eval_gmm_reference_batch` の本体 | sha256(先頭16) `bcf5236ae67b3cb7` = `bcf5236ae67b3cb7`、**バイト一致** |
| main `_eval_kernel_batch` の本体 vs #56 `_eval_kernel_reference_batch` の本体 | `c0202e03ef205a2b` = `c0202e03ef205a2b`、**バイト一致** |
| ctx `eval_gmm` の差分 | 署名に `canonical_rows: bool = False` を追加し、`canonical_rows and len > 1` のときだけ発火する早期 return を**前置**しただけ。以下の歴史的演算は無改変。 |

校正側の呼び出しは `engine.py:967`（明示 `canonical_rows=False`）と `fit_context_conditioned_bundle` 内の `cmod.eval_gmm(z_chunk)`（既定 `False`）の2箇所のみであり、いずれも上記の無改変経路に落ちる。したがって**校正値は main と全入力で一致する**（1回の適合で一致を確認したのではなく、演算そのものが同一である）。

ローカル（スレッド固定、`PYTHONPATH` 明示）で `19a15d3`：

| 対象 | 結果 |
|---|---|
| `freeze-guards` | 62 passed / 3 skipped |
| `canonical-single-row`（`tests/numerical_contract`） | 12 passed |
| `v521-f10-f11` | 42 passed / 1 skipped |
| `v52-streaming-regression` | 17 passed |
| `phase2-context` | 29 passed |
| `phase2-embedded` | 16 passed（CI同様 `PYTHONPATH=…:phase2_embedded` が必要） |
| `causal-invariants` | 21 passed |

CI（`claude/reqa-56` = `19a15d3`）では `regression` ワークフローの**7ジョブすべて success**（`gate2-full` 364 passed / 2 skipped、Intel Xeon 6975P-C）。

### 3.5 M1〜M8 の 8/8 検知 → **達成**

`19a15d3` で 8/8。無変異ツリーで5ガードすべて緑、死んだガードなし、`all_detected` は `not dead` を要件とする。

### 3.6 E6（性能低下）

暫定コストとして承認済みのため判定対象外。実測値は §7 に記録する。

---

## 4. PR #57 — 指摘事項の解消確認

### 4.1 E1・E3：Standard のスレッド数変動下での保存・復元回帰 → **解消**

`numerical_identity(path, environment)` が `path != "Optimized"` のとき `num_threads` を落とし、`internal_api == "openmp"` のプールを除外する。`CHECKPOINT_FORMAT_VERSION = 'nsad_stateful_streaming_v3'`。

監査側の独立検証：

- **実プールドリフト下の保存**：4スレッドで構築し、保存時に実際に 4→1、4→2 へ縮小した状態で保存 → いずれも受理。
- **別プロセス復元**：`OPENBLAS_NUM_THREADS` を 1 / 2 / 4 / 未設定、`PYTHONHASHSEED` も変えた**別プロセス**で復元 → d=12・d=38 ともに継続出力がバイト一致。
- CI：`v521-f10-f11` をスレッド環境変数**未設定**で実行し 6/6 ホストで pass（42 passed / 1 skipped）。`tests/gate2` 全体をスレッド変数未設定で実行しても Intel 6975P-C ホストで完全 pass。

### 4.2 E2：強制注入なしでの Optimized 実選択と数値契約

受理条件は `env["python"] ∈ {3.12.14, 3.13.18}`、`cpu == "AMD EPYC 9V74 80-Core Processor"`、numpy 2.5.5 / scipy 1.18.1 / sklearn 1.9.1 / numba 0.68.1 / llvmlite 0.50.0 の厳密一致、BLAS 版 `{0.3.34.237.2, 0.3.31.dev}`、SkylakeX、pthreads、全プール `num_threads == 1`、array_api off、`GaussianMixture`/`PCA` の型厳密一致、float64。

監査側は、この受理条件が**documented set と厳密に一致し、迂回路が存在しない**ことを独立に検査した。`runtime_environment` を差し替えた述語検査であり（したがって「強制注入なしの実選択」の証拠ではない）、目的は迂回路の不在と近傍環境の確実な排除の確認である。

- 近傍 **22 件**を投入し、**21 件を `unverified environment` で拒否**。documented に許容される `python 3.12.14` のみ受理。
- 拒否された近傍の例：`AMD EPYC 9V45 96-Core Processor`、`AMD EPYC 9V74 **64**-Core Processor`、CPU 文字列末尾の空白1個、`numpy 2.5.3`、`libraries` への1キー追加、BLAS 版集合の増減、`num_threads 2`、`architecture Haswell`、`threading_layer omp`、`internal_api mkl`、`num_threads 8` の openmp プール追加。
- **強制変数による迂回は存在しない。** `NSAD_GATE1_PATH` は *要求* のみで、受理条件を上書きできない。`NSAD_GATE1_FORCE` / `NSAD_FORCE_OPTIMIZED` / `NSAD_GATE1_SKIP_CHECKS` / `NSAD_GATE1_ALLOW_UNVERIFIED` を設定しても不適合 CPU は Standard のままだった。`resolve()` の呼び出し元は `streaming_engine.py:419` の1箇所のみ。
- 併せて判明した事実：`_optimized_gate1` は sklearn 1.9.1 の通常ホストでも import に成功する。つまり**環境述語が唯一の防御**であり、その述語は上記のとおり厳密である。
- 選択条件は openmp プールを含む**全**プールに `num_threads == 1` を要求する一方、`numerical_identity`（E1 修正）は openmp プールを除外する。当初はこの非対称性を「選択側が厳しいだけで安全側」と評価したが、**§6.1 でこれが実際の失敗を引き起こすことを確認したため、この評価は撤回する**。E1・E3 の修正が選択側に適用されていないことが E12 の根本原因である。

**実環境での無注入観測（監査側ホスト）**

| ホスト CPU | 経路 | 備考 |
|---|---|---|
| AMD EPYC 9V45 96-Core | `Standard \| unverified environment` | 9V74 の近傍型を実機で正しく排除 |
| Intel Xeon Platinum 8573C | `Standard \| unverified environment` | |
| AMD EPYC 7763 64-Core / Intel Xeon 6975P-C | `Standard \| unverified environment` | 前回監査時と同じ |

**実選択の一次記録（GitHub 自身のジョブログ。著者の主張ではない）**

適格ホストは監査側のランナープールでは引けなかった（下表のとおり 9V74 以外ばかりを引いた）。そのため実選択は **GitHub Actions のジョブログそのもの**を一次資料として検証した：run `48241597875` / job `148089737838`（`Gate 1 numerical qualification`、ジョブ名 `qualify (2)`）。

まず**証拠の帰属**を確認した。この適格化ジョブの head_sha は `317c13b56ddc46b46ba41c6c8ec6b70b38a22d4b`（ブランチ `feat/optimized-gate1`）であり、**提出ヘッド `501a196` とは別コミットである**。そこで製品バイトを照合した。

| 比較 | `lambda3_detector/` | `phase2_embedded/` | `context_conditioned_nsad/` | `validation/optimized_gate1/wheel.py` |
|---|---|---|---|---|
| `317c13b5` vs `501a196` | **一致** | **一致** | **一致** | **一致** |
| `317c13b5` vs `6028673` | **一致** | **一致** | 差あり（試験1件のみ） | — |

Gate 1 の実行経路判定と流処理エンジン、および適格化ハーネス `wheel.py` は提出ヘッドとバイト一致である。したがって**この適格化結果は提出ヘッドにそのまま帰属する**。

あわせて、**凍結ピン `6028673` と提出ヘッド `501a196` の差分に製品モジュールは1件も含まれない**ことを確認した（差分は新規CIワークフロー1件、試験5件、`validation/` の検証成果物のみ）。よって §2 の再計算ダイジェストは提出ヘッドの製品バイトを正しく記述している。

ジョブログの内容（抜粋、いずれも GitHub 側の記録）：

- ホスト：`AMD EPYC 9V74 80-Core Processor` / Python 3.13.18 / OpenBLAS `0.3.34.237.2`・`0.3.31.dev`、`architecture: SkylakeX`、`threading_layer: pthreads`、`num_threads: 1`。
- `NSAD_GATE1_PATH=Standard` で `contracts` → **12 passed**。
- `NSAD_GATE1_PATH=Optimized` で `contracts` → **12 passed**、続けて `events`（`diagnosed_episodes 9 / lifecycle_decisions 9 / emitted_notifications 9 / retrospective_v51 6`）と `thread_control` が成功：

  | d | path | threads | 継続ハッシュ |
  |---|---|---|---|
  | 12 | Standard | 1 | `2d6903e09f9ccf78…` |
  | 12 | Standard | 4 | `2d6903e09f9ccf78…` |
  | 12 | Optimized | 1 | `2d6903e09f9ccf78…` |
  | 38 | Standard | 1 | `e82c8fa031ea9b30…` |
  | 38 | Standard | 4 | `e82c8fa031ea9b30…` |
  | 38 | Optimized | 1 | `e82c8fa031ea9b30…` |

  **経路間・スレッド数間で継続出力が完全一致**している。
- 当該ステップは `bash -e` であり、最後の `touch "$RUNNER_TEMP/qualified"` が実行された（成果物 `gate1-host-2` に `qualified` が含まれる）ことから、上記すべてが成功したことが裏づけられる。
- アップロード成果物の `Optimized.json` は `path="Optimized"`, `reason="validated"`、`Standard.json` は `path="Standard"`, `reason="requested Standard"` を記録し、**両者のダイジェストは同一** `86267cd49caa2f8d7d1cddc60004e96de574bd309abd6af4e338afaedc0ed439` である。
- 著者の全回帰ログ `regression-Optimized.txt` の末尾には `Resolver observations: {"Optimized/validated": 366}` が記録されている。すなわち当該ホストでの**366回のエンジン構築すべてが resolver 自身の理由文字列で `validated` と判定**されている（Standard 側は `{"Standard/requested Standard": 366}`）。

これに §4.2 冒頭の「`NSAD_GATE1_PATH` は要求のみで上書き不能、強制変数による迂回なし、`resolve()` の呼び出し元は1箇所、近傍環境 21/22 を拒否」を併せると、**強制注入なしの実選択が成立していること、およびその数値契約が満たされていることは確認できた**と判断する。

**監査側ホストで引いた CPU（いずれも無注入で Standard に正しく後退）**

| CPU | 経路 | `tests/numerical_contract` | スレッド未設定 `v521-f10-f11` | スレッド未設定 `tests/gate2` 全体 |
|---|---|---|---|---|
| AMD EPYC 7763 64-Core（4 シャード） | `Standard \| unverified environment` | pass | pass | ソルバー節点1件のみ失敗（§6 の既存欠陥） |
| AMD EPYC 9V45 96-Core | 同 | pass | pass | **完全 pass** |
| Intel Xeon Platinum 8573C | 同 | pass | pass | **完全 pass** |
| Intel Xeon Platinum 8370C | 同 | pass | pass | **完全 pass** |
| Intel Xeon 6975P-C（2 シャード、前回分） | 同 | pass | pass | **完全 pass** |

**監査側ホストでの実選択の直接観測（達成）**

その後、監査側のプローブが **AMD EPYC 9V74 80-Core Processor を 5 シャードで引き当て**、監査側が用意したホスト上で以下を直接観測した（強制注入なし。`NSAD_GATE1_PATH=Optimized` は要求のみで、§4.2 冒頭のとおり上書き不能）。

| 観測項目 | 5 シャードすべての結果 |
|---|---|
| 経路判定 | `ROUTE Optimized \| validated` |
| 共有尤度関数の実呼び出し（監査側カウンタ） | `SHARED_LIKELIHOOD_CALLS 1`、`OPTIMIZED_EXECUTED ok` |
| `tests/numerical_contract`（Optimized 下） | 12 passed |
| `context_conditioned_nsad/tests`（Optimized 下） | 29 passed |
| `test_v521_f10_f11_*`（Optimized 下、単独実行） | 42 passed / 1 skipped |
| `tests/gate2` 全体（Optimized 下） | **1 failed / 363 passed / 2 skipped** — §6.1 の新規所見 |
| Standard 対 Optimized の処理時間（chunk 1 / 64） | Optimized が **−10.6%〜−12.1% / −16.7%〜−18.3%** |

すなわち **E2 の「強制注入なしでの Optimized 実選択」と「数値契約」はいずれも監査側ホストで直接確認された**。同時に、`tests/gate2` 全体を Optimized 要求下で走らせた場合にのみ再現する新規の失敗を検出した（§6.1）。



### 4.3 E4：未検証分岐の削除による影響 → **解消**

`shared(cmod, …)` 分岐は残存せず、ctx 側の呼び出しは `cmod.eval_gmm(Z_sub, canonical_rows=True)` の1箇所のみ。校正専用経路（`fit_context_conditioned_bundle` 内）は `canonical_rows` 既定 `False` で歴史的演算を保持する。

**所見（承認阻害せず）**：`context_detectors` は依然 `resolve()` に渡され、未検証の ctx モデルがあると Standard へ落ちる。削除後は保守的に過ぎる側へ倒れているだけであり、安全側。

### 4.4 wheel 単独・別プロセス復元・v2/v3 移行契約 → **確認**

- **wheel 単独**：チェックアウト外の新規 venv に検証済み依存を厳密に入れ、`python -I` で実行。経路 Standard、`Optimized` 要求は `unverified environment` で正しく後退、`_optimized_gate1` は一度も import されず、チャンク分割不変（行単位/16/全体で同一ハッシュ `63ba8659ee1f94d2…`）、別プロセス復元はスレッド 1/4/未設定で一致。wheel sha256 `e7d82005223bfaed0e34814509237929819e3a7809d02729a14f65713679e3d1`。
  - 監査側の計測誤り（`stream_hash` が チャンクごとの blob を入れ子に連結していた）を訂正したうえでの結果である。
- **v2/v3 移行契約**：v2 封筒は `Invalid or unsupported NSAD V5.2.1 checkpoint envelope` で拒否。改竄 v3 は `execution_info` 欠落・経路ラベル書換え・CPU/numpy/python/BLAS アーキテクチャ変更・`numerical_identity` 不整合・封筒ラベル書換え・sha256 失効のいずれでも拒否。設計どおり受理されるのは「Standard のプール `num_threads` 変更」と「`numerical_identity` 欠落（旧 v3）」。
  - **軽微所見**：`payload['format_version']` は書かれるが読まれないため、その複製のみを書き換えても検知されない（封筒と state 側は検証されるため挙動上は無害）。
- README に v2→v3 の4段 drain 手順とロールバック手順が記載されている。

### 4.5 M1〜M8 の 8/8 検知 → **達成**

`501a196` で 8/8、無変異ツリーで 63 passed / 3 skipped。

### 4.6 性能改善の独立確認

§7 を参照。監査側ホスト（9V74）で Standard 対 Optimized を直接測定し、5 シャードすべてで改善を再現した。あわせて著者の生測定 48 件を独立に再集計し、報告が忠実であることを確認した。

---

## 5. 両PRの CI 実測（監査側ブランチ）

監査側は製品コードを一切変えず、プローブ用ワークフローのみを足したブランチで CI を実行した。

| ブランチ | 製品ヘッド | `freeze-guards` | `regression` |
|---|---|---|---|
| `claude/reqa-56` | `19a15d3`（素） | success | **success（7/7ジョブ）** |
| `claude/reqa-56p` | `19a15d3` + プローブ | success | `gate2-full` のみ failure（AMD EPYC 7763） |
| `claude/reqa-57` | `501a196` + プローブ | success | `gate2-full` のみ failure（AMD EPYC 7763） |

---

## 6. 残存回帰試験失敗の分離（既存欠陥 / 新規回帰）

両PRの `regression` ワークフロー上で失敗する節点は**1件のみ**である：

```
tests/gate2/test_stage3_solver_budget.py::test_raising_the_budget_converges_and_improves_the_objective
```

まず CI の素の観測では、同一節点が CPU と相関していた。

| ジョブ | CPU | 結果 |
|---|---|---|
| `claude/reqa-56` `gate2-full` | Intel Xeon 6975P-C | 364 passed / 2 skipped |
| `claude/reqa-56p` `gate2-full` | AMD EPYC 7763 | 1 failed / 363 passed / 2 skipped |
| `claude/reqa-57` `gate2-full` | AMD EPYC 7763 | 1 failed / 363 passed / 2 skipped |
| main 自身の CI（run 48227735626） | — | 同節点が failure |

これを確定させるため、監査専用ワークフロー `reqa-solver-triage`（run **48246700550**）を `ae1edc16` から分岐したブランチ上に置き（リポジトリ側ワークフローが発火しないようにするため）、**1ホスト内で `git checkout --detach` により main → #56 → #57 を切り替え、同一節点を各3回**実行した。

| shard | CPU | main `2f9a6a0` | #56 `19a15d3` | #57 `501a196` |
|---|---|---|---|---|
| 1 | AMD EPYC 7763 | **3/3 失敗** | **3/3 失敗** | **3/3 失敗** |
| 2 | AMD EPYC 7763 | **3/3 失敗** | **3/3 失敗** | **3/3 失敗** |
| 6 | AMD EPYC 7763 | **3/3 失敗** | **3/3 失敗** | **3/3 失敗** |
| 3 | AMD EPYC 9V74 | 3/3 成功 | 3/3 成功 | 3/3 成功 |
| 4 | AMD EPYC 9V74 | 3/3 成功 | 3/3 成功 | 3/3 成功 |
| 5 | Intel Xeon 6973P-C | 3/3 成功 | 3/3 成功 | 3/3 成功 |

計 **54 観測（6ホスト × 3コミット × 3回）**。結果は CPU によって完全に二分され、**同一ホスト内では3コミットの間に差が一切ない**。

さらに、監査側プローブで `tests/gate2` 全体をスレッド変数未設定で走らせた追加ホストでも同節点は成功した（Intel Xeon 6975P-C、Intel Xeon Platinum 8573C、AMD EPYC 9V45）。失敗が観測されたのは AMD EPYC 7763 のみである。

**分離結論**

- **既存欠陥**：`test_stage3_solver_budget::test_raising_the_budget_converges_and_improves_the_objective` は **main 時点で既に同一ホスト上で再現する既存欠陥**であり、CPU／BLAS マイクロアーキテクチャ依存（AMD EPYC 7763 で失敗、Intel Xeon 6975P-C および AMD EPYC 9V74 で成功）。PR #56・#57 はこの挙動を変えていない。
- **新規回帰**：**0 件**。PR #56 も PR #57 も、`regression` ワークフローの対象面に新しい失敗を導入していない。
- リポジトリ全体（`regression` ワークフローの対象外にある探索的・旧式スイート。生データ不在に依存するものを含む）の残存失敗は前回報告 §(クラスA) で既存欠陥として分類済みであり、本再QAでも新規発生は観測していない。

なお、この分離が可能になったのは E11 で CPU が記録されるようになったためである。E11 の修正は所見の解消にとどまらず、監査能力そのものを回復させている。

---

## 6.1 新規所見 E12（PR #57 固有）：Optimized 要求下でのプロセス内経路不一致

監査側が引き当てた **AMD EPYC 9V74** 上で、`NSAD_GATE1_PATH=Optimized` を**プロセス全体に設定して `tests/gate2` を一括実行**した場合にのみ、次の1節点が失敗する。

```
tests/gate2/test_v521_f10_f11_regressions.py::test_f11_cross_process_hashseed_determinism_and_trust_boundary
lambda3_detector.gate2.streaming_engine.CheckpointIdentityError:
    Checkpoint numerical path mismatch or missing identity
```

**同一ホスト・同一スイート順序での対照**

| 実行条件 | 結果 |
|---|---|
| `tests/gate2` 全体、スレッド変数未設定（= Standard） | **364 passed / 2 skipped**（完全 pass） |
| `tests/gate2` 全体、`NSAD_GATE1_PATH=Optimized` | **1 failed / 363 passed / 2 skipped** |
| 当該ファイル単独、`NSAD_GATE1_PATH=Optimized` | **42 passed / 1 skipped**（pass） |
| `tests/numerical_contract`、`NSAD_GATE1_PATH=Optimized` | 12 passed |

再現性：監査側の 9V74 シャード **5/5 で同一の失敗**。さらに別途投入した診断ワークフロー `reqa-optdiag` が独立に 9V74 を 3 シャード引き当て、**3/3 で同一の失敗と同一の機序**を記録した（§下記）。合計 8 回の独立観測であり、反例はない。

**実行環境の正当性**：当該実行でスレッド環境変数は `OMP_NUM_THREADS=1`・`OPENBLAS_NUM_THREADS=1`・`MKL_NUM_THREADS=1` を設定した。これは**リポジトリ自身の `regression.yml`（79-81行）および `gate1-qualification.yml`（24-26行）が設定しているものと同一の3変数**である。したがって監査側が独自に貧弱な環境を作って failure を誘発したものではない。また `tests/gate2/` 配下に `threadpool_limits`・`sklearn.set_config`・`NSAD_GATE1_PATH` を書き換える試験は存在しない（grep で確認）。

**発火した判定**は `load_state_dict` の

```python
if not isinstance(saved, dict) or saved.get("path") != current["path"]:
    raise CheckpointIdentityError("Checkpoint numerical path mismatch or missing identity")
```

であり、保存時の経路と復元時の経路が食い違っている。当該試験は親プロセスでチェックポイントを保存し、`PYTHONHASHSEED` を変えた**子プロセス**で復元する。子は親の環境変数を継承するため `NSAD_GATE1_PATH` は同一であり、それでも経路が食い違う。

**由来の判定（既存欠陥か新規回帰か）**

| 事実 | 確認結果 |
|---|---|
| `execution_path.py` / `_optimized_gate1.py` の存在 | **#57 のみ**（main・#56 には無い） |
| `CHECKPOINT_FORMAT_VERSION` | main・#56 = `nsad_v5.2.1_stateful_streaming_v2`、#57 = `nsad_stateful_streaming_v3` |
| 失敗した試験 `test_f11_cross_process_hashseed_determinism_and_trust_boundary` の存在 | main・#56・#57 のすべてに存在 |
| 同試験の内容（`19a15d3` → `501a196`） | **差分なし（未変更）** |
| 同試験の結果 | main・#56 では CI で pass、#57 では Optimized 要求下で 5/5 失敗 |

すなわち、**#57 が自ら追加した試験が落ちているのではなく、以前から存在する未変更の回帰試験が #57 の新規コード経路によって落ちている**。したがってこれは**既存欠陥ではなく、PR #57 が導入した新規回帰**である。

**影響範囲の限定**：`NSAD_GATE1_PATH` の既定は `Standard` であり、適格ホストであっても明示的に Optimized を要求しなければ発火しない。したがって既定の運用構成は影響を受けない。ただし Optimized を要求することが PR #57 の存在理由そのものである。

**PR 本文の記述との関係**：PR #57 本文は「両経路の全回帰順序で F11 別プロセス復元が成功」と述べている。`tests/gate2` 一括順序における上記 5/5 の観測はこの記述と整合しない。著者の全根スイート実行ログ `regression-Optimized.txt`（適格ホスト、`Resolver observations: {"Optimized/validated": 366}`）には当該節点の失敗が記録されていないため、**実行順序に依存する**所見と考えられる。

**機序（監査側の計測により確定）**

適格ホスト上で `tests/gate2` を Optimized 要求下で実行し、スイート開始時と当該節点の直前に `threadpool_info()` を採取した。

| 採取点 | 検出されたプール |
|---|---|
| セッション開始時 | `openblas 0.3.31.dev / 1 / SkylakeX / pthreads`、`openblas 0.3.34.237.2 / 1 / SkylakeX / pthreads`、`openmp / 1` |
| 当該節点の直前 | 上記3つ **＋ `openmp / num_threads=4`（新規出現）** |
| 同時点のプロセス内経路判定 | `Standard \| unverified environment` |
| 同時点に起動した新規子プロセスの経路判定 | `Optimized \| validated` |

4番目の `openmp / 4` プールの出所を監査側ローカルで再現・特定した。

```
start            []
after sklearn    [openblas/1, openblas/1, openmp/1]
NUMBA default num_threads = 4 | threading_layer = default
after numba par  [openblas/1, openblas/1, openmp/1, openmp/4]   <-- 増えた
numba.threading_layer() = omp
```

すなわち **`@njit(parallel=True)` の初回呼び出しで Numba の OpenMP スレッド層が `NUMBA_NUM_THREADS`（既定＝コア数）でプールを立てる**。`OMP_NUM_THREADS=1` はこれを拘束しない。そして製品コード自身が当該カーネルを **10 箇所**保持している（`lambda3_detector/core/inverse_problem_jit.py` 3件、`inverse_problem_sparse_jit.py` 2件、`analysis/drift_detection.py` 2件、`core/topology_jit.py`・`core/kernels_jit.py`・`core/jumps_jit.py` 各1件）。

**因果連鎖**

1. プロセス起動直後は全プールが1スレッドのため `resolve()` は Optimized を選択する。
2. スイート中のいずれかの試験が製品の `parallel=True` カーネルを初めて実行し、`openmp / 4` プールが出現する。
3. `resolve()` の受理条件 `all(p["num_threads"] == 1 for p in pools)` は **openmp プールを含む全プール**を走査するため、以降に構築されるエンジンは `Standard | unverified environment` に落ちる。
4. 当該試験の親エンジンは `path="Standard"` でチェックポイントを保存する。子プロセスはまだ並列カーネルを実行していないため `Optimized | validated` と判定する。
5. `load_state_dict` の `saved["path"] != current["path"]` が発火し `CheckpointIdentityError` となる。

**根本原因の所在**

E1・E3 の修正は `numerical_identity()` に対して「openmp プールを除外し、Standard では `num_threads` を無視する」という形で適用された。しかし**同じ扱いが選択側の `resolve()` には適用されていない**。

```python
# numerical_identity: openmp プールを除外する（E1 の修正）
for pool in environment["pools"] if pool["internal_api"] != "openmp"

# resolve: openmp プールを含む全プールに num_threads == 1 を要求する（未修正）
and all(p["num_threads"] == 1 for p in pools)
```

したがって、**プロジェクト自身が「数値的に無関係」と宣言したプール（openmp）が、経路選択の可否を左右している**。この非対称性により、同一プロセス内で先に構築したエンジンと後に構築したエンジンが異なる経路を取り、相互にチェックポイントを交換できなくなる。

**運用上の含意（試験に限らない）**

これは試験環境固有の問題ではない。長時間稼働するプロセスで、逆問題・トポロジ・ジャンプ検出・ドリフト検出のいずれかを一度通した後に構築したエンジンは Optimized に乗らない。そのため、

- 同一プロセス内で構築時期の異なるエンジン同士、
- あるいは並列カーネルを通した親と通していない子（別プロセス復元）

の間でチェックポイントの受け渡しが拒否される。既定の運用手順（`validation/optimized_gate1/README.md` 14・38行：`OPENBLAS_NUM_THREADS=1`・`OMP_NUM_THREADS=1`）は `NUMBA_NUM_THREADS` に言及していないため、手順どおりに運用してもこの状態に至る。

**著者環境で再現しなかった理由（推定）**：Numba のスレッド層選択は `default`（tbb → omp → workqueue の順に選択）である。TBB が利用可能な環境では層が `tbb` となり、`threadpool_info()` は openmp プールとして報告しない。監査側ホストでは `omp` が選択された。なお著者の再QA手順書 `validation/optimized_gate1/reqa/README.md` 20行は `NUMBA_NUM_THREADS=2` を設定しており、omp 層が選択された環境ではこの値でも（1 ではないため）同じ失敗に至る。この一文は推定であり、監査側で確認した事実ではない。

**是正の方向（提案のみ。本監査では製品コードを変更していない）**：`resolve()` の `num_threads` 検査を `numerical_identity()` と同じ基準に揃える（openmp プールを除外する、または BLAS プールに限定する）。あるいは経路判定をプロセス開始時に一度だけ行い全エンジンで共有する。いずれを採るかは研究開発部門の判断に委ねる。


**評価**

緩和要因：拒否の方向自体は保守側である（異なる演算基盤のチェックポイントを黙って継続せず復元を拒否する）。既定の `NSAD_GATE1_PATH=Standard` では発火せず、リポジトリ自身の `regression` ワークフローは緑のままである。したがって **#56 のマージ判断および Standard 経路のみを使う運用には影響しない。**

重大性を支える要因：

1. #57 が存在理由とする適格環境（AMD EPYC 9V74）そのもので発火する。
2. 落ちているのは #57 が追加した試験ではなく、main から**未変更**で存在する回帰試験である。
3. 再現性 5/5。
4. PR 本文の「両経路の全回帰順序で F11 別プロセス復元が成功」という受理主張と整合しない。
5. **機序は試験固有ではない。**引き金は製品コード自身が持つ `@njit(parallel=True)` カーネルであり、文書化された運用手順に従っても発生する。すなわち稼働プロセスにおいて、逆問題・トポロジ・ジャンプ・ドリフトのいずれかを一度通した後は Optimized に乗らず、構築時期の異なるエンジン間でチェックポイント交換が拒否される。

以上より、**本件は PR #57 が導入した新規回帰として処分（dispositioning）を要する**と判断する。製品コードの修正は本監査の禁止事項であるため、研究開発部門へ新規欠陥として返す。

---

## 7. 性能

著者が添付した生測定 `validation/optimized_gate1/reqa/results/performance.jsonl`（48 レコード）を監査側で独立に再集計した。

| d | chunk | engines | Standard 中央値 (rows/s) | Optimized 中央値 (rows/s) | 改善 |
|---|---|---|---|---|---|
| 12 | 1 | 1 | 854.6 | 995.9 | +16.5% |
| 12 | 1 | 4 | 545.0 | 622.1 | +14.2% |
| 12 | 64 | 1 | 1318.5 | 1574.4 | +19.4% |
| 12 | 64 | 4 | 932.5 | 1073.8 | +15.2% |
| 38 | 1 | 1 | 1211.4 | 1425.0 | +17.6% |
| 38 | 1 | 4 | 632.2 | 711.5 | +12.5% |
| 38 | 64 | 1 | 1572.6 | 2264.7 | **+44.0%** |
| 38 | 64 | 4 | 1144.6 | 1430.3 | +25.0% |

- PR 本文の見出し数値「64行・単一エンジンの中央値は12次元で 1,319→1,574、38次元で 1,573→2,265」は、生 48 測定から**そのまま再現された**（再計算値 1319→1574、1573→2265）。報告は忠実であり、数値の改変はない。
- 見出しは 8 条件のうち最良の2セルだが、**8 条件すべてで改善している**（+12.5%〜+44.0%）ため、都合の良いセルだけを示した報告ではない。
- 測定ハーネス `reqa/performance.py` は `assert e.execution_info["path"] == name` を含む。すなわち Optimized の測定は**実際に Optimized が選択された場合にしか記録されない**。`Optimized.json` の記録どおり測定ホストは AMD EPYC 9V74 であり、§4.2 のとおり経路を強制する手段は存在しない。したがってこの測定は適格ホスト上の実選択下で取られたものである。
- 本項は著者の生測定の再集計である。監査側ホストでの独立測定は本節冒頭の表に示したとおり、改善を再現している。

**監査側ホスト（AMD EPYC 9V74）での独立実測 — Standard 対 Optimized**

同一ジョブ・同一ホスト内で両経路を連続測定した（処理時間。小さいほど速い）。

| シャード | chunk=1 Standard | chunk=1 Optimized | 差 | chunk=64 Standard | chunk=64 Optimized | 差 |
|---|---|---|---|---|---|---|
| A | 966.6 ms | 863.7 ms | **−10.6%** | 677.5 ms | 562.2 ms | **−17.0%** |
| B | 976.5 ms | 861.9 ms | **−11.7%** | 677.6 ms | 564.3 ms | **−16.7%** |
| C | 978.5 ms | 870.5 ms | **−11.0%** | 691.2 ms | 572.2 ms | **−17.2%** |
| D | 971.9 ms | 854.8 ms | **−12.1%** | 670.1 ms | 554.9 ms | **−17.2%** |
| E | 979.5 ms | 866.2 ms | **−11.6%** | 687.8 ms | 561.6 ms | **−18.3%** |

5 シャードすべてで符号・大きさが一致しており、**Optimized の性能改善は監査側で独立に再現された**。著者の報告（rows/s ベース、別フィクスチャ）と指標は異なるが、改善の向きと桁は整合する。

**ローカル（Standard 経路のみ、参考）**

監査側ローカル機（Intel Xeon @2.10GHz、4コア）での E6（#56 の性能低下）の再測定は、本報告の提出時点で実行中であり値を確定できていない。前回報告の測定値は負荷平均 8.78（4コア）下で取得されたため汚染されており、**本報告では #56 の性能低下の定量値を主張しない**。E6 は暫定コストとして既に承認済みであり、本再QAの判定対象外である。#57 の性能は上表のとおり監査側ホストで直接測定した。


---

## 8. 承認判定（#56 と #57 を独立に提出）

### PR #56 — **GO**

| 承認条件 | 判定 |
|---|---|
| E5：旧オラクル3件の独立した旧単行演算基準への移行 | 達成（非空虚性も独立に証明） |
| E7：再凍結基準の妥当性と歴史的ダイジェストの保持 | 達成（ダイジェスト再計算一致、歴史行保持、除外枠撤去） |
| E11：CIの実行環境記録 | 達成（記録が実際に機能することを確認） |
| 数値契約・F10/F11・通信途絶・校正値の維持 | 維持 |
| M1〜M8 の 8/8 検知 | 8/8 |
| 残存失敗 | 既存欠陥1件のみ、新規回帰 0 件 |

E6 の性能低下は暫定コストとして承認済み。**本判定は PR #57 の完了状況に一切依存しない。**

残る所見はいずれも軽微であり、承認を阻害しない：(a) `test_release_commits_are_ordered_and_reachable` の docstring と assert の範囲不一致。

### PR #57 — **CONDITIONAL GO**

| 承認条件 | 判定 |
|---|---|
| E1・E3：Standard のスレッド数変動下での保存・復元回帰の解消 | **達成**（実プールドリフト保存＋別プロセス復元＋CIスレッド未設定を複数ホストで確認） |
| E2：強制注入なしでの Optimized 実選択と数値契約 | **達成**（監査側ホスト 9V74 で `Optimized \| validated` を直接観測、共有尤度の実呼び出しを確認、数値契約 12/12。GitHub 一次記録でも確認し、対象コミットと提出ヘッドの Gate 1 製品バイト一致を照合） |
| E4：未検証分岐の削除による影響の確認 | **達成**（分岐は残存せず、残る制約は保守側） |
| wheel 単独・別プロセス復元・v2/v3 移行契約 | **確認** |
| 性能改善の独立確認 | **達成**（監査側 9V74 で Optimized が chunk 1 で −10.6%〜−12.1%、chunk 64 で −16.7%〜−18.3%。著者の生測定 48 件も独立再集計して報告の忠実性を確認） |
| M1〜M8 の 8/8 検知 | **8/8** |
| 残存失敗の既存欠陥／新規回帰の分離 | **完了**（§6・§6.1） |

**提示した承認条件は 7/7 すべて満たされている。** 判定を CONDITIONAL とする理由はただ一つ、§6.1 の新規回帰 **E12** である。

**条件**：E12 の処分（修正、または「Optimized 要求下の既知の制約」としての明示的な受容と文書化）。

E12 を軽微所見ではなく承認条件として扱う根拠：

1. #57 が存在理由とする適格環境（AMD EPYC 9V74）そのもので発火する。
2. 落ちているのは #57 が追加した試験ではなく、**main から未変更で存在する回帰試験** `test_f11_cross_process_hashseed_determinism_and_trust_boundary` である。
3. 再現性 5/5。
4. PR 本文の「両経路の全回帰順序で F11 別プロセス復元が成功」という受理主張と整合しない。

一方で、承認を過度に妨げない事情も併記する：既定の `NSAD_GATE1_PATH=Standard` では発火せず、リポジトリ自身の `regression` ワークフローは緑であり、失敗の方向は保守側（異なる演算基盤の継続を黙認せず拒否する）である。したがって **#56 のマージ判断、および Standard 経路のみを使う運用には影響しない。**

**本判定は PR #56 の承認状況に依存しない**（系統上 #57 は #56 を内包するが、#57 固有の差分 `19a15d3..501a196` を独立に評価した）。また **E12 は #56 には存在しえない**（#56 に経路判定機構は無い）ため、#56 の GO は E12 の影響を受けない。

その他の軽微所見（承認阻害せず）：

(a) `payload['format_version']` は書かれるが読まれない（封筒と state 側は検証されるため挙動上は無害）。
(b) `context_detectors` が依然 `resolve()` に渡されるため、未検証 ctx モデルがあると Standard へ落ちる（保守側）。
(c) `CheckpointIdentityError("Checkpoint numerical path mismatch or missing identity")` は食い違った2つの経路名を出力しないため、診断に追加の計測を要した。

---

## 8.1 所見一覧（E12 のみ承認条件、他は承認阻害せず。いずれも新規欠陥として研究開発部門へ返す）

| # | 対象 | 内容 |
|---|---|---|
| R1 | #56 | `test_release_commits_are_ordered_and_reachable` の docstring が「main の祖先」を述べるが assert は行間の対ごとの祖先関係のみ |
| R2 | #57 | `payload['format_version']` が書かれるが読まれない |
| R3 | #57 | `context_detectors` を `resolve()` に渡す制約が E4 削除後は過剰に保守的 |
| R4 | 既存 | `test_stage3_solver_budget::test_raising_the_budget_converges_and_improves_the_objective` が AMD EPYC 7763 で決定的に失敗（main 時点から。§6） |
| **E12** | **#57（新規回帰）** | **適格ホストで `NSAD_GATE1_PATH=Optimized` を設定して `tests/gate2` を一括実行すると、未変更の回帰試験 `test_f11_cross_process_hashseed_determinism_and_trust_boundary` が `CheckpointIdentityError: Checkpoint numerical path mismatch` で失敗（5/5 再現）。§6.1** |
| R5 | #57 | 上記エラーメッセージが食い違った2つの経路名を含まないため診断が困難 |


---

## 9. 本監査で行わなかったこと

製品コードの変更、試験の緩和・除外、許容誤差の変更、main へのマージ、正式凍結タグの作成はいずれも行っていない。監査側が追加したのは監査専用ブランチ（`claude/reqa-56`, `claude/reqa-56p`, `claude/reqa-57`, `claude/reqa-solver-triage`）上のプローブ用ワークフローのみであり、製品ツリーには触れていない。
