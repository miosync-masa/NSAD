# PR #57 E12 修正 — 独立最終確認

## 0. 監査の枠組み

|項目|内容|
|---|---|
|依頼|PR #57 の E12 修正（提出 HEAD `7443d615`）の独立最終確認|
|確認対象|(1) `resolve()` と `numerical_identity()` のスレッドプール判定の整合性 / (2) Numba の OpenMP 初期化前後で Optimized 経路が維持されること / (3) BLAS 自体が非適格な場合は Standard へフォールバックすること / (4) 実 Optimized 環境での全 Gate 2 実行順序における F11・別プロセス復元 / (5) 数値契約 12/12・突然変異 M1〜M8 の 8/8 検知 / (6) E12 修正による新規回帰の有無|
|既出 7 条件|本差分による影響範囲のみ再確認（§7）|
|禁止事項|製品コード変更・試験緩和・main へのマージ・正式凍結タグ作成。いずれも行っていない（§10）|

本書は監査者が独立に実行した測定のみを根拠とする。著者の主張・著者の試験の合否を引用する箇所は、そのことを明記する。

## 1. 固定した対象

|対象|コミット|
|---|---|
|PR #57 提出 HEAD|`7443d61512eb1691b7518479772cea85212020c8`（draft、`feat/optimized-gate1`、base `fix/gate1-canonical-row`）|
|同 PR 内の中間コミット|`489b4a53d8e627774990b8153e8d40a733a25eea`|
|前回 QA 時の #57 HEAD（対照）|`501a19694e9e8a321c5b06225ca37f8e14f98b07`|
|PR #57 凍結ピン|`6028673beaa1eec74140e2e394386d83162519da`|
|main|`144f659`（PR #60・#61 マージ後）|

監査環境: Python 3.13.18 / numpy 2.5.3 / scipy 1.18.1 / scikit-learn 1.9.1 / numba 0.68.1 / llvmlite 0.50.0 / threadpoolctl 3.8.0、Intel Xeon @2.10GHz 4 コア、Linux x86_64。
監査ホストの numpy は 2.5.3 であり、Optimized の適格条件（2.5.5）を満たさない。したがって監査ホストで Optimized 経路を動かす箇所は、すべて §3.2.2 のラッパ経由であることを明記する。

GitHub Actions: 監査者専用ワークフロー `reqa-e12`（ブランチ `claude/reqa-57b`、`7443d615` の製品内容に監査用プローブのみを追加、`audit/` と当該ワークフローのみ）を 8 ホストで実行。割り当てられたホストは次のとおりで、うち 2 台が検証対象 CPU である。

|ジョブ|CPU|Optimized 選択|
|---|---|---|
|`e12 (1)`|AMD EPYC 7763 64-Core Processor|否|
|`e12 (2)`|AMD EPYC 9V45 96-Core Processor|否|
|`e12 (3)`|INTEL(R) XEON(R) PLATINUM 8573C|否|
|`e12 (4)`|Intel(R) Xeon(R) 6975P-C|否|
|`e12 (5)`|INTEL(R) XEON(R) PLATINUM 8573C|否|
|**`e12 (6)`**|**AMD EPYC 9V74 80-Core Processor**|**選択**|
|`e12 (7)`|AMD EPYC 9V45 96-Core Processor|否|
|**`e12 (8)`**|**AMD EPYC 9V74 80-Core Processor**|**選択**|

8 ジョブすべて success。非適格 6 台では Optimized 依存の手順が設計どおり skip され、ホスト非依存の述語行列のみが実行された（6/6 で 29/29）。

## 2. 差分の全量と凍結境界

`501a196..7443d615` は 5 ファイル・67 挿入・8 削除。

|ファイル|性質|
|---|---|
|`lambda3_detector/gate2/execution_path.py`|製品。E12 修正本体（8 挿入 5 削除）|
|`tests/freeze_guards/_freeze_manifest.py`|`ACTIVE_TREE_BASELINE` を `6028673` → `489b4a53` に移動|
|`.github/workflows/gate1-qualification.yml`|適格ジョブに `NUMBA_THREADING_LAYER=omp` / `NUMBA_NUM_THREADS=4` と 2 手順を追加|
|`validation/optimized_gate1/reqa/openmp_order.py`|新規。著者自身の E12 試験|
|`validation/optimized_gate1/README.md`|「各プール」→「各 BLAS プール」等の文言|

製品の変更は `execution_path.py` 1 ファイルのみである。共有ヘルパ `_numerical_pools()` を新設し、`numerical_identity()` と `resolve()` の双方がこれを使う。`resolve()` の `all(p["num_threads"] == 1 for p in pools)` が `... for p in blas)` に変わった。

### 2.1 凍結境界の独立検証

凍結基準の移動は、それ自体が凍結の緩和になり得るため独立に検査した。本リポジトリの digest は「ファイルバイト列の SHA-256 先頭 16 桁」であることを確認し、自分で再計算した。

|検査|結果|
|---|---|
|`6028673..489b4a53` の凍結接頭辞（`lambda3_detector`・`phase2_embedded`）配下の差分|`execution_path.py` のみ 8 挿入 5 削除。E12 修正そのものだけ|
|`489b4a53..7443d615` の同配下の差分|**空**。ツリーガードの基準は HEAD に対して緊密|
|`CORE_ENGINE`（`streaming_engine.py`）の `SEGMENT_FROZEN` 基準|`6028673`、carve-out なしのまま。`6028673` と `7443d615` でバイト同一（`f4af106cecb02f4d`、独立再計算）|
|`CONTEXT_ENGINE`（`context_conditioned_nsad/engine.py`）|同じく `6028673` 基準・carve-out なし。バイト同一（`46049b6544f81b34`、独立再計算）|
|`6028673` の provenance|`RELEASES["pr57-candidate"]` に保持されている（削除されていない）|

したがって基準の移動が許すのは E12 修正 1 件のみであり、2 つの凍結エンジンは `6028673` に対して依然バイト固定である。凍結の実質的な緩和はない。

## 3. 依頼 6 項目の判定

### 3.1 `resolve()` と `numerical_identity()` の整合性 — 一致

構造的には同一関数 `_numerical_pools()` の共用であり、`resolve()` は `env["pools"]` を直接参照しなくなった。これを読解で済ませず、監査者自身の述語行列で測定した（`audit/predicate.py`、29 ケース）。`runtime_environment()` を合成環境に差し替え、`reason` 文字列で「どの関門が落としたか」を判定する。

|群|ケース|期待|結果|
|---|---|---|---|
|openmp を無視すべき|openmp プール `num_threads` = 0 / 1 / 4 / 80 / None、version・architecture・threading_layer に無関係な値、openmp 2 本|いずれも Optimized 判定を変えない|8/8 一致|
|BLAS 非適格は落とすべき|BLAS 片側 `nt=2`、両側 `nt=2`、片側 `nt=4`、未知 version、version 1 種のみ、BLAS プール 0 本（openmp のみ）、プール空、architecture `Haswell`、threading_layer `openmp`、`mkl` プール追加、第 3 の openblas（arch 不一致）、第 3 の openblas（`nt=2`）|すべて Standard|12/12 一致|
|E2 述語の残り|cpu `EPYC 7763`、cpu 空、Python 3.11.9、Python 3.12.14、`aarch64`、`Darwin`、`array_api_dispatch=True`、numpy 2.5.3、numba 0.68.0|3.12.14 のみ可、他は Standard|9/9 一致|

あわせて不変条件を検査し、すべて成立した。

- `numerical_identity()` の出力に openmp プールが混入しない（`Standard`・`Optimized` × `nt`=1/4/80/None の 8 通り）
- openmp プールの追加・増減が identity を動かさない（同 8 通り）
- `Standard` は BLAS の `num_threads` を落とし、`Optimized` は保持する
- `Optimized` identity は BLAS `num_threads` の変化に反応し、`Standard` identity は反応しない
- `resolve()`・`numerical_identity()` が共に `_numerical_pools` を参照し、`resolve()` の定数に `"pools"` が残っていない
- `NSAD_GATE1_PATH` 未設定・`Standard` は `requested Standard`、不正値は `ValueError`

結果: **29/29 ケース一致、不変条件違反 0**。この述語行列は GitHub Actions の 8 ホストすべてでも実行し、全ホストで 29/29（ホスト非依存であることの確認）。

### 3.2 Numba OpenMP 初期化前後での Optimized 維持 — 維持される

#### 3.2.1 実 9V74 ホストでの測定（監査者計測）

監査者専用ワークフロー `reqa-e12` を `7443d615` の製品内容で 8 ホストに投入し、2 ホストが実際に `AMD EPYC 9V74` で Optimized を選択した。両ホストで監査者自身の計測（著者の assert ではなく、経路と openmp プール寸法の記録）を実行した。

|観測|`e12 (6)`|`e12 (8)`|
|---|---|---|
|CPU（`/proc/cpuinfo`）|`AMD EPYC 9V74 80-Core Processor`|`AMD EPYC 9V74 80-Core Processor`|
|Numba 初期化前の経路 / openmp プール|`Optimized` / `[1]`|`Optimized` / `[1]`|
|`threading_layer()`|`omp`|`omp`|
|**初期化後の経路 / openmp プール**|**`Optimized` / `[1, 4]`**|**`Optimized` / `[1, 4]`**|
|openmp プールが実際に増えたか|`True`|`True`|
|初期化前後の `numerical_identity`|一致|一致|
|初期化前のチェックポイント取得|成功|成功|
|同プロセス復元|成功|成功|
|前半ダイジェスト（無チェックポイント参照と一致）|`29c6fb338aeed887d60ea31a10625141`|`29c6fb338aeed887d60ea31a10625141`|
|復元後の継続ダイジェスト（同参照と一致）|`ad21bd2a1dc4ac691683d882044ea742`|`ad21bd2a1dc4ac691683d882044ea742`|
|冷間子プロセス（Numba OpenMP を先に起動）の経路|`Optimized`、openmp `[1, 4]`|`Optimized`、openmp `[1, 4]`|
|同、チェックポイント復元と継続ダイジェスト|成功・同プロセスと一致|成功・同プロセスと一致|
|`threadpool_limits(limits=2, user_api="blas")` 下|`Standard`（`unverified environment`）、反復再現|同じ|
|制限解除後|`Optimized` に復帰|`Optimized` に復帰|
|述語行列|29/29、不変条件違反 0|29/29、不変条件違反 0|

監査者計測 17 検査が両ホストで `ok: true`・`errors: []`。さらに**2 台の独立な 9V74 ホストでダイジェストがすべて一致**しており、9V74 上での再現性も示された。

参考として、著者自身の試験 `openmp_order.py` も両ホストで `Before / after: Optimized [1] / Optimized [1, 4]` を出力して合格した（著者試験の合否であることを明記する）。PR #57 自身の CI（`7443d615`）では `qualify (2)` が実 9V74 で Optimized を選択し、同手順が success である。

#### 3.2.2 偽装ホスト事実による実経路の再現（監査者計測）

監査ホストは 9V74 ではないため、`runtime_environment()` を監査者専用ラッパで包み、スカラのホスト事実（cpu 文字列・ライブラリ版・BLAS プールの version / architecture / threading_layer）のみを適格値へ書き換えた。**`num_threads` と openmp プールは実物をそのまま用いる。** したがって Numba は実際に openmp プールを追加・増加させ、`threadpool_limits()` は実際に BLAS を非適格化する。実行される経路は `_optimized_gate1` の実コードであり、模擬ではない。

この条件で `7443d615` は 17 検査すべてに合格した。

|検査|結果|
|---|---|
|Numba 初期化前の経路|`Optimized`（openmp プール `[1]`）|
|`compute_kernel_gram_matrix` で Numba OpenMP を起動|`threading_layer() == "omp"`、openmp プール `[1] → [1, 4]`|
|初期化後に構築したエンジンの経路|**`Optimized`**|
|初期化前後の `numerical_identity`|一致|
|初期化前に取得したチェックポイントの同プロセス復元|成功|
|復元後の継続出力|チェックポイントを経ない参照エンジンと**ダイジェスト一致**（`3093872854f702aab12b52f7ce775412`）|
|前半出力|同参照と一致（`39c9348905b68ccd0f85c49aa7c0a323`）|
|別プロセス（Numba OpenMP を先に起動した子）での経路|`Optimized`、openmp `[1, 4]`|
|同、チェックポイント復元|成功、継続ダイジェストが同プロセス復元と一致|

### 3.3 BLAS 自体が非適格な場合の Standard フォールバック — 成立

§3.1 の述語行列で、BLAS 側の非適格化 12 形態すべてが `Standard` に落ちることを確認した。加えて実経路で動的に検査した。

|操作|結果|
|---|---|
|`threadpool_limits(limits=2, user_api="blas")` 下でエンジン構築|`Standard`（`reason="unverified environment"`）|
|同条件で再度構築|`Standard`（反復再現）|
|制限解除後に構築|`Optimized` に復帰|

BLAS プールが 0 本（openmp のみ）・プール空の場合も `Standard` である。`{p["version"] for p in blas} == BLAS` が空集合で偽になるため、「BLAS を 1 本も観測できない」状況が Optimized に流れることはない。

### 3.4 実 Optimized 環境での全 Gate 2 実行順序・F11・別プロセス復元

実 9V74 2 台で、プロセス全体に `NSAD_GATE1_PATH=Optimized` / `NUMBA_THREADING_LAYER=omp` / `NUMBA_NUM_THREADS=4` を与えて `tests/gate2` 全体を既存の収集順のまま実行した。これは前回 QA で E12 が 8/8 再現した条件そのものである。

|観測|`e12 (6)`|`e12 (8)`|
|---|---|---|
|`tests/gate2` 全体（Optimized）|**364 成功・2 既存 skip・失敗 0**（322.6 秒）|**364 成功・2 既存 skip・失敗 0**（325.0 秒）|
|ハーネスが観測した経路選択|`{"Optimized/validated": 162}`（162/162）|`{"Optimized/validated": 162}`（162/162）|
|F10 / F11 単独（同条件）|42 成功・1 既存 skip（147.3 秒）|42 成功・1 既存 skip（147.3 秒）|

162 回の経路解決がすべて `Optimized/validated` であり、Gate 2 の全実行順序を通して Optimized が維持されている。前回 QA で E12 の徴候として現れた `test_f11_cross_process_hashseed_determinism_and_trust_boundary` の失敗は、両ホストで発生しない。既存 skip 2 件はローカルに存在しない探索用 SMD データセットによるもので、本差分と無関係である。

別プロセス復元は §3.2 の子プロセス検査で独立に確認した（実 9V74 および偽装ホスト事実の双方）。

### 3.5 数値契約 12/12・突然変異 8/8

|条件|結果|
|---|---|
|実 9V74 `e12 (6)`、Standard|**12 成功**（43.9 秒）|
|実 9V74 `e12 (6)`、Optimized|**12 成功**（41.8 秒）|
|実 9V74 `e12 (8)`、Standard|**12 成功**（44.4 秒）|
|実 9V74 `e12 (8)`、Optimized|**12 成功**（41.9 秒）|
|監査ホスト、Standard|**12 成功**（61.7 秒）|
|監査ホスト、Optimized（偽装ホスト事実・実経路）|**12 成功**（58.1 秒）|

`validation/optimized_gate1/contracts.py` は `resolve()` を包んで `info["path"] == NSAD_GATE1_PATH` を各呼出で検査するため、「Optimized を要求したのに Standard に落ちた」状態では契約が通らない。実 9V74 の Optimized 12/12 は、経路が実際に Optimized で解決されたうえでの 12/12 である。`events` と `thread_control` も両 9V74 ホストで success。

突然変異スイート（`tests/freeze_guards/mutation_suite.py`）を `7443d615` のツリーで監査者が実行した。

|項目|結果|
|---|---|
|未改変ツリーで green なガード|`freeze_guards`, `legacy_frozen_core`, `legacy_p1b_baseline`, `v52_digest_pin`, `v521_digest_pin`（5/5）|
|改変前から失敗していたガード|なし|
|検知|**M1〜M8 すべて 8/8**、失敗 0|

|変異|検知したガード|
|---|---|
|M1|freeze_guards, legacy_frozen_core, v52_digest_pin, v521_digest_pin|
|M2|freeze_guards, legacy_frozen_core, v52_digest_pin, v521_digest_pin|
|M3|freeze_guards, legacy_frozen_core, v52_digest_pin, v521_digest_pin|
|M4|freeze_guards, legacy_frozen_core, legacy_p1b_baseline, v52_digest_pin, v521_digest_pin|
|M5|freeze_guards, legacy_frozen_core, legacy_p1b_baseline|
|M6|freeze_guards|
|M7|freeze_guards, legacy_frozen_core, legacy_p1b_baseline, v521_digest_pin|
|M8|freeze_guards|

凍結ガード本体も監査ホストで直接実行し、63 成功・3 既存 skip・失敗 0。GitHub Actions の `freeze-guards` ワークフローも監査者ブランチで success。

### 3.6 E12 修正による新規回帰の有無

新規回帰は**検出されなかった**。根拠は 4 系統である。

#### (a) 同一ホスト・同一設定でのローカル対照

`501a196` と `7443d615` を同じ監査ホスト・同じ環境変数（`OMP/OPENBLAS/MKL_NUM_THREADS=1`、`NUMBA_NUM_THREADS=2`）で比較した。

|スイート|`501a196`|`7443d615`|差|
|---|---|---|---|
|`tests/gate2`（Standard）|1 失敗・363 成功・2 skip（428.0 秒）|1 失敗・363 成功・2 skip（414.1 秒）|**なし**|
|失敗ノード|`test_stage3_solver_budget::test_raising_the_budget_converges_and_improves_the_objective`|同一ノード|**同一**|
|`tests/freeze_guards`|63 成功・3 skip|63 成功・3 skip|**なし**|

唯一の失敗は前回 QA（§6 残存失敗の切り分け）で CPU / BLAS マイクロアーキテクチャ依存の**既存欠陥**と断定したノードであり、main・#56・#57 の 3 コミット・6 シャード・54 観測で同じ分布を示したものである。本差分で増えても減ってもいない。

#### (b) 実 9V74 での Gate 2 全体

§3.4 のとおり、2 台で 364 成功・失敗 0。前回 E12 の徴候だった F11 の失敗は発生しない。

#### (c) リポジトリ自身の回帰ワークフロー

監査者ブランチ（`7443d615` の製品内容）に対する `regression` ワークフローの 7 ジョブ（`gate2-full`, `causal-invariants`, `v521-f10-f11`, `phase2-context`, `v52-streaming-regression`, `phase2-embedded`, `canonical-single-row`）がすべて success。`freeze-guards` も success。

参考として、PR #57 自身の `7443d615` に対する CI も 21 チェックすべて success である（`gate2-full` ×2、`v521-f10-f11` ×2、`mutation`、`acceptance` を含む。著者側 CI の合否であることを明記する）。

#### (d) 版間互換

§6 のとおり `numerical_identity()` が挙動保存であり、チェックポイント形式の後退はない。

#### ハーネス由来の失敗（指摘ではない）

監査ホストで「偽装ホスト事実 + 実 Optimized 経路」で `tests/gate2` を流した場合のみ、`test_f11_cross_process_hashseed_determinism_and_trust_boundary` と `validation.optimized_gate1.thread_control` が失敗する。これは**監査者のハーネスの制約であり、製品の欠陥ではない**。根拠:

- 偽装は親プロセス内のパッチである。両者は `python -c` / `python -m` で子プロセスを起こし、子は監査ラッパを import しないため実ホスト（numpy 2.5.3）を見て `Standard` に解決する。親が保存した `path="Optimized"` と不一致になり `CheckpointIdentityError` が出る。失敗箇所は実際に子プロセスの `load_checkpoint` → `load_state_dict` である。
- 同じノードは監査ホストの **Standard では成功**する（§(a) の失敗は solver budget 1 件のみ）。
- 偽装を子にも伝播させた監査者自身の子プロセス検査（`audit/opt_route.py child`）は**監査ホストでも成功**する。
- **実 9V74 2 台では同ノードを含む `tests/gate2` が 364 成功・失敗 0**、F10/F11 単独 42 成功、`thread_control` も success。

よってこの 2 件は監査結果から除外する。前回報告で自分のワークフローの `fetch-depth: 0` 欠落による 2 件を除外したのと同じ扱いである。

## 4. 修正が効いていることの対照実験

修正の有効性は「修正後に通る」だけでは示せない。同一のプローブを修正前 `501a196` に当て、E12 が再現することを確認した。

|検査|`501a196`|`7443d615`|
|---|---|---|
|Numba 初期化後の経路|**`Standard`**（`unverified environment`）|`Optimized`|
|同プロセス復元|**`CheckpointIdentityError: Checkpoint numerical path mismatch or missing identity`**|成功|
|別プロセス（子）の経路|**`Standard`**|`Optimized`|
|同、復元|**`CheckpointIdentityError`**|成功|
|`threadpool_limits` 解除後の復帰|**`Standard`**（Numba 起動後は二度と Optimized に戻らない）|`Optimized`|
|`numerical_identity` の初期化前後安定性|一致（E1 修正済みのため）|一致|

E12 は前回 QA の報告（§6.1）で記述した機構どおりに再現し、修正後は消える。したがって本修正は E12 に対して load-bearing である。

## 5. 新規の確認 — openmp を無視することは数値的に正当か

本修正は openmp プールを**経路判定と数値同一性の双方から除外**する。著者の試験 `openmp_order.py` は「初期化前後で `numerical_identity` が一致する」ことを assert するが、identity は定義上 openmp を除外するため、この一致は構成上自明であり、**「無視した要素が数値を動かさないか」は検査されていない**。もし Numba の OpenMP スレッド数が出力を変えるなら、チェックポイント同一性は数値を動かす要素を見落とすことになる。そこで監査者が独立に測定した。

同一の適合済み参照・同一入力・同一チャンク系列（97 行刻み、900 行）を流し、22 本の出力配列・`operational_status`・回顧的区間更新・通知決定をまとめた blake2b ダイジェストで比較した。

|条件|`NUMBA_NUM_THREADS`|観測された openmp プール|経路|ストリームダイジェスト|
|---|---|---|---|---|
|監査ホスト|1|`[1, 1]`|Standard|`619a2c7c3e34ed4d9fbd904c79b6e776`|
|監査ホスト|2|`[1, 2]`|Standard|`619a2c7c3e34ed4d9fbd904c79b6e776`|
|監査ホスト|4|`[1, 4]`|Standard|`619a2c7c3e34ed4d9fbd904c79b6e776`|

openmp プール寸法は実際に変化しており（`[1,1]` → `[1,2]` → `[1,4]`）、それでもストリームダイジェスト・identity ダイジェスト・通知 9 件はすべて一致した。実 9V74 の Optimized 経路でも同じ検査を `NUMBA_NUM_THREADS` = 1 / 4 / 8 で実行した（`NUMBA_NUM_THREADS` = 1 / 4 / 8 の 3 条件で同一ストリームを流し、(a) 3 条件すべてで経路が `Optimized`、(b) openmp プール寸法が実際に 2 種以上に変化、(c) ストリームダイジェストが単一値、(d) identity ダイジェストが単一値 — の 4 条件を同一ステップ内で assert した。**両 9V74 ホストでこのステップが success**。ステップ出力はジョブ要約へ送ったためログ本文にダイジェスト値そのものは残っていないが、(b) と (c) が同時に成立したこと自体が主張の内容である）。

結論: 本修正が無視するようになった要素は、測定の範囲で数値的に不活性である。openmp の除外は便宜ではなく正当である。

## 6. 版間互換 — 修正前に書かれた v3 チェックポイント

`numerical_identity()` のリファクタが挙動を変えていれば、修正前に書かれた v3 チェックポイントが修正後に読めなくなる。10 通りの環境（BLAS のみ / openmp 1 本 / openmp 2 本 / openmp のみ / プール空 × `Standard`・`Optimized`）について両リビジョンで identity を計算し、SHA-256 で比較した。

**10/10 すべて一致**（例: `bare/Optimized` = `9ae54fad2aa2c581`、`bare/Standard` = `f21303d893b48dfd`、`omp_only` と `no_pools` が同一値に落ちることも両リビジョンで一致）。リファクタは identity に対して挙動保存であり、チェックポイント形式の後退はない。`CHECKPOINT_FORMAT_VERSION` は `nsad_stateful_streaming_v3` のまま変更なし。

## 7. 既出 7 条件への影響範囲（本差分の範囲のみ）

|条件|影響|再確認|
|---|---|---|
|E1（保存時の運用記録からの演算同一性抽出）|**影響あり**。openmp 除外の実装箇所が共有ヘルパに移動|§6 で identity が挙動保存であることを確認。§3.1 で `Standard` が BLAS `num_threads` を除外し `Optimized` が保持することを再確認|
|E2（9V74 実機・両 Python・12 契約）|**影響あり**。述語 1 項が `pools` → `blas` に変化|§3.1 で E2 述語 21 形態を再測定し、緩和がないことを確認（near-miss はすべて拒否）。§3.5 で契約を再実行|
|E3（Standard の BLAS スレッド数を運用設定として扱う）|**影響あり**。同じ除外規則が `resolve()` にも適用された|§3.1・§3.3。BLAS 側の非適格化 12 形態はすべて Standard|
|E4（`PerContextNormalModel` の到達不能分岐削除）|影響なし。`context_conditioned_nsad/engine.py` は `6028673` とバイト同一（§2.1）|バイト同一性で確認|
|wheel / v2→v3 移行|形式変更なし（§6）。`wheel.py` 無変更|§6|
|校正・閾値|`execution_path.py` に閾値はない。両凍結エンジンはバイト同一|§2.1|
|F10 / F11|**影響あり**。F11 は別プロセスで経路を再解決するため E12 の影響面|§3.2・§3.4|

E4・wheel・校正は本差分のバイト範囲外であり、再測定は行わず、バイト同一性の確認で足りると判断した。

## 8. 残存指摘

前回報告の R1〜R5 および `test_stage3_solver_budget` の CPU 依存欠陥は、本差分の範囲外であり状態に変化はない。本差分に対する新規の指摘は以下 4 件で、いずれも**製品挙動ではなく記録・試験網羅の問題であり、承認を阻害しない**。

|番号|区分|内容|
|---|---|---|
|R6|文書の非同期|`validation/optimized_gate1/reqa/README.md` が本差分で更新されていない。E12 の記載 0 件、`openmp_order` の記載 0 件、引用 CI は修正前の `48241597875` / `48241606876` のみ。再QA の記録が E12 とその修正を一切載せていない|
|R7|文書の欠落|`validation/optimized_gate1/README.md` 第20行は「後からロードされ得る OpenMP ランタイムの一覧は運用記録に残す」と書くが、**openmp プールのスレッド数が数値同一性と Optimized 保証の対象外である**ことを明記していない。本修正でこれは設計上の明示事項になったため、一文の追記を推奨する。起動手順が `OMP_NUM_THREADS=1` を要求し続けることは誤りではないが（経路判定上は既に非寄与）、`NUMBA_NUM_THREADS` に対する立場が書かれていない|
|R8|試験網羅|`openmp_order.py` の `numerical_identity` 一致 assert は、identity が定義上 openmp を除外するため構成上自明である。「無視した要素が出力数値を動かさない」ことと「初期化前に取得したチェックポイントを冷間子プロセスで復元した継続が無チェックポイント参照と一致する」ことは検査されていない。監査者が §3.2・§5 で補ったが、この性質は監査ではなくリポジトリの CI で守られるべきである。ダイジェスト比較を `reqa` ハーネスに取り込むことを推奨する|
|R9|運用手順|`ACTIVE_TREE_BASELINE` が PR 内部のコミット `489b4a53` を指している。本差分の範囲では実害がないことを §2.1 で確認したが、#57 がマージされた後も基準が PR 内部の中間コミットに留まると、以後の凍結接頭辞配下の変更が「PR 途中の状態」に対して測られることになる。マージ時に凍結コミットへ更新することを推奨する|

## 9. 判定

### 9.1 依頼 6 項目

|#|確認項目|判定|主たる根拠|
|---|---|---|---|
|1|`resolve()` と `numerical_identity()` のスレッドプール判定の整合性|**一致**|共有ヘルパ `_numerical_pools()` の共用。述語行列 29/29 + 不変条件 6 群すべて成立（§3.1）。CI 8 ホストで 29/29|
|2|Numba の OpenMP 初期化前後で Optimized 経路が維持される|**維持される**|実 9V74 2 台で `Optimized [1] → Optimized [1, 4]`、identity 一致、継続ダイジェスト一致（§3.2.1）。偽装ホスト事実の実経路でも 17/17（§3.2.2）|
|3|BLAS 自体が非適格な場合は Standard へフォールバック|**する**|非適格 12 形態すべて Standard（§3.1）。実 9V74 で `threadpool_limits(limits=2)` 下 Standard・解除後 Optimized 復帰（§3.3）|
|4|実 Optimized 環境での全 Gate 2 実行順序における F11・別プロセス復元|**成立**|実 9V74 2 台で `tests/gate2` 364 成功・失敗 0、経路解決 162/162 が `Optimized/validated`、F10/F11 単独 42 成功。冷間子プロセス復元も両ホストで成功し継続ダイジェスト一致（§3.2.1・§3.4）|
|5|数値契約 12/12、突然変異 M1〜M8 の 8/8 検知|**12/12・8/8**|実 9V74 両ホストで Standard 12/12・Optimized 12/12、監査ホストでも両経路 12/12。突然変異 8/8、未改変ツリーで 5 ガード green・既存失敗 0（§3.5）|
|6|E12 修正による新規回帰の有無|**なし**|同一ホスト対照で差ゼロ、実 9V74 で失敗 0、`regression` 7 ジョブ全 success、identity 挙動保存（§3.6）|

### 9.2 E12 の解消

E12 は解消している。修正前 `501a196` では同一プローブが E12 を完全再現し（Numba 初期化後に `Standard` 転落、同プロセス・別プロセスいずれも `CheckpointIdentityError`、`threadpool_limits` 解除後も復帰しない）、`7443d615` ではこれらがすべて消える（§4）。したがって本修正は E12 に対して load-bearing であり、「通ったから直った」ではなく「修正前に落ち、修正後に通る」ことを対照で示した。

あわせて、本修正が無視するようになった要素（Numba OpenMP プールのスレッド数）が数値的に不活性であることを独立に測定した（§5）。これは著者の試験では検査されていない性質であり、openmp 除外が便宜ではなく正当であることの根拠である。

### 9.3 既出 7 条件

本差分の影響面は E1・E2・E3・F11 の 4 条件に限られ、いずれも再測定して成立を確認した。E4・wheel/v2→v3・校正は本差分のバイト範囲外であり、凍結エンジン 2 本のバイト同一性で足りると判断した（§7）。凍結境界の実質的な緩和はない（§2.1）。

### 9.4 判定

> ## PR #57 — **正式 GO**

E12 は解消され、新規回帰は検出されなかった。残存指摘 R6〜R9 はいずれも記録・試験網羅・運用手順に関するもので、製品挙動を変えず、承認を阻害しない。

本監査はここで終了する。main へのマージ、凍結タグの作成、製品コードの修正は行っていない。最終承認はご主人さまの判断である。

## 10. 実施しなかったこと

- 製品コードの変更。`lambda3_detector/**`・`phase2_embedded/**`・`context_conditioned_nsad/**` に一切手を入れていない。
- 試験の緩和・除外・許容誤差の変更。既存の試験は一切書き換えていない。
- main へのマージ。PR #57 への push。正式凍結タグの作成。
- 閾値・パラメータの事後調整。
- 監査者が追加したファイルは、監査者専用ブランチ `claude/reqa-57b` 配下の `audit/`（3 プローブ）と `.github/workflows/reqa-e12.yml` のみで、マージ対象ではない。本報告書と結果 JSON は `claude/nifty-darwin-88b8ke` に置く。
