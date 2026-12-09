# NSAD V5.2.3 正式凍結準備（PR #63）独立最終承認報告書

|項目|内容|
|---|---|
|依頼|PR #63（`f33f2e97a59985b80cfb83f25ec4648686f4cb3c`）V5.2.3正式凍結準備の独立最終承認|
|位置づけ|製品実装の再監査ではない。凍結準備の妥当性審査。既承認の製品契約は変更しない|
|判定|**正式GO**（条件8/8充足）|
|禁止事項の遵守|mainへのマージ：未実施。正式タグ `v5.2.3` 作成：未実施。製品コード変更：なし|

## 0. 監査の枠組み

本監査は「PR #63 が、既に独立承認済みの製品を、改変せずに正式凍結へ引き渡す準備として妥当か」を問う。製品の数値契約・経路選択・保存契約そのものは PR #56／#57 の独立最終QA（`doc/verification/pr56_pr57_independent_final_qa.md`、`pr56_pr57_independent_requalification.md`）および PR #62 の E12 独立最終確認（`pr57_e12_final_independent_confirmation.md`、正式GO）で既に承認済みであり、本報告はそれを前提とする。

参照コミット：

|記号|コミット|意味|
|---|---|---|
|承認済み製品|`669699cd8a62ba0c2e7c37ad3ccafad13ca68013`|#62・#57マージ後のmain。V5.2.3製品基準|
|提出HEAD|`f33f2e97a59985b80cfb83f25ec4648686f4cb3c`|PR #63（`release/v5.2.3-freeze-prep`）|
|E12検証提出|`7443d61512eb1691b7518479772cea85212020c8`|#62でGOを出した検証対象|
|E12修正|`489b4a53d8e627774990b8153e8d40a733a25eea`|旧ツリー固定点|
|#57候補|`6028673beaa1eec74140e2e394386d83162519da`|旧セグメント固定点|

## 1. 承認済みmainとの製品コード完全一致

Gitツリーオブジェクト単位で照合した。製品3ディレクトリのツリーSHAは3コミットで完全同一である。

|コミット|`lambda3_detector`|`phase2_embedded`|`context_conditioned_nsad`|
|---|---|---|---|
|`669699cd`|`d91c1001e6a487bdbf3f645445b6d13cf83ce700`|`9ffbfbae024563b5f79e550e666dcca156b7ade2`|`e5f204d3d39bb37857f9cb5c4ad55ac21e55478c`|
|`f33f2e9`|同一|同一|同一|
|`7443d615`|同一|同一|同一|

`git diff --stat 669699cd f33f2e9 -- lambda3_detector context_conditioned_nsad phase2_embedded pyproject.toml` は空である。ツリーSHAが同一であることは、配下の全ファイル・全バイト・全モード・全パスが同一であることと同値であり、ファイル列挙漏れの余地がない。

PR #63 の差分は8ファイル・+233/-31行で、すべて凍結管理・CI・文書である。

|ファイル|増減|分類|
|---|---|---|
|`tests/freeze_guards/_freeze_manifest.py`|+4/-22|凍結基準点の前進|
|`tests/freeze_guards/test_frozen_tree.py`|+1/-1|基準キー改名 `pr57-candidate`→`v5.2.3-product`|
|`validation/optimized_gate1/reqa/openmp_outputs.py`|+117|新規検証ハーネス（R8）|
|`.github/workflows/gate1-qualification.yml`|+14/-1|上記ハーネスのCI常設化|
|`validation/optimized_gate1/README.md`|+1/-1|R7（OpenMP記述）修正|
|`validation/optimized_gate1/reqa/README.md`|+6|R6（E12経緯）追記|
|`doc/releases/v5.2.3_freeze_preparation.md`|+52|新規・タグ引渡し手順|
|`doc/technical/product_specification_ja.md`|+38/-6|第11章追加・旧章の射程明示|

**製品実装・依存定義に対する変更はゼロ**であり、「既承認の製品契約を変更しない」要件を満たす。

## 2. 製品ダイジェストの独立再計算

`doc/releases/v5.2.3_freeze_preparation.md` が照合値として掲げる5件を、提出HEADのGit格納バイトから独立に再計算した。定義は「Git に格納されたファイル内容の SHA-256」、一覧ダイジェストは `git ls-tree -rz <commit> -- <paths> | sha256sum`。

|対象|文書記載値|独立再計算|判定|
|---|---|---|---|
|製品・パッケージ定義のGitエントリ一覧|`0a326c023254dc66aa14dfee717a04e4c55942935ad2e010272118d774bfbaa4`|同一|一致|
|`lambda3_detector/gate2/streaming_engine.py`|`f4af106cecb02f4da8b2b6fa34b12fbff6445b92a8f35c5654c1922541acf91c`|同一|一致|
|`context_conditioned_nsad/engine.py`|`46049b6544f81b34e9bb77c446309c9f5d8dd9b02e4fe72dbb96ffa44eb1677e`|同一|一致|
|`lambda3_detector/gate2/execution_path.py`|`cda6561154e08e1c05d2153954fdf7fed4542bfae441ff66531cb655af600532`|同一|一致|
|`lambda3_detector/gate2/_optimized_gate1.py`|`b2525776d7a3eb09604654a7033e6e1196bb0b52ee2451abe4d5b0245cfae9df`|同一|一致|

**5/5一致。** これらは PR #62 で承認した `7443d615` の製品バイトに対する値と同一である（第1節によりバイト同一のため必然）。

## 3. R6〜R9の解消確認

PR #62 の独立最終確認で、承認を妨げない範囲の改善事項として4件を提起した。PR #63 における解消状況を確認した。

### R6（E12の経緯が再QA記録に残っていない）— 解消

`validation/optimized_gate1/reqa/README.md` に「E12 の最終確認と継続検証」節が追加され、欠陥コミット `501a196`、修正 `489b4a53`、`openmp_order` による検知、修正後CI実行（run 48253143241 / job 148130232167）、`doc/verification/pr57_e12_final_independent_confirmation.md` への参照、継続検証ハーネス `openmp_outputs` が記録された。経緯の追跡可能性が確保された。

### R7（OpenMPスレッド数の扱いが文書上あいまい）— 解消

`validation/optimized_gate1/README.md` が「両経路でOpenMPプールの有無とスレッド数は運用情報として記録し、経路選択とチェックポイントの数値同一性の照合から除く。`NUMBA_NUM_THREADS` の固定はOptimizedの適格条件に含まれない。`OMP_NUM_THREADS=1` は検証環境を再現する起動例である」と明記した。これは E12 修正後の実装の意味論（`_numerical_pools()` が openmp を除外し BLAS プールのみ1スレッドを要求する）と一致する。製品仕様書第11.1節にも同趣旨が記載された。

### R8（OpenMP数値不活性・冷間子プロセス復元の形式的検証がない）— 解消

新規 `validation/optimized_gate1/reqa/openmp_outputs.py`（117行）が追加された。独立に読み込み、非空虚性を評価した。

- `observe()` は各チャンク処理前に `engine.execution_info["path"] == os.environ["NSAD_GATE1_PATH"]` を主張する。**E12 の再発（後発エンジンがStandardへ落ちる）はここで必ず失敗する。**
- 温間子プロセスは `compute_kernel_gram_matrix(np.eye(4))` 後に `threading_layer() == "omp"` と、openmpプールが `NUMBA_NUM_THREADS` 相当で**実際に増えたこと**を主張する。プールが現れなければ試験自体が落ちるため、「不活性を主張しているが実はOpenMPが動いていない」という空虚化を防いでいる。
- 冷間子プロセスは `require_cold()`（`threading_layer()` が `ValueError` を出すこと＝Numba未初期化）を復元**前後**で確認し、Numba初期化前に保存された `prefix` チェックポイントから継続して、親の `hashes[1:]` と通知数を完全一致させる。
- 子プロセスの `numerical_identity` ダイジェストが親と一致することも主張する。
- OpenMPスレッド数は 1／4／8 を走らせ、いずれも同一のチャンク出力列を要求する。これが数値不活性の形式的主張である。

私が PR #62 で測定し推奨した2点（openmpプールサイズの数値不活性、冷間復元の別プロセス検証）を、いずれも CI 常設試験として充足している。

`.github/workflows/gate1-qualification.yml` において、本ハーネスは **Standard 経路と Optimized 経路の両方**に追加されている（Optimized 側は `steps.host.outputs.route == 'Optimized'` 条件付き、`NUMBA_THREADING_LAYER: omp`／`NUMBA_NUM_THREADS: 4`）。トリガも `push: [main, feat/optimized-gate1]` と `pull_request: [main]` に拡張され、監視対象パスに `phase2_embedded/**` が追加された。

**観測（非阻害）**：温間子プロセスは `initial` チェックポイントを復元する経路であり、「Numba初期化後に新規エンジンを構築する」経路は本ハーネスでは直接踏まない。ただしその経路は同一CIジョブ内の `openmp_order.py` が担保しており、E12 検知能力に欠落はない。

### R9（凍結基準点が承認済みmainを指していない）— 解消

`_freeze_manifest.py` の `ACTIVE_TREE_BASELINE` が `489b4a53` から `669699cd`（承認済みmain）へ前進し、`SEGMENT_FROZEN` の `CORE_ENGINE`／`CONTEXT_ENGINE` も `6028673` から `ACTIVE_TREE_BASELINE` を参照する形に統一された。`test_frozen_tree.py` の基準キーも `pr57-candidate` から `v5.2.3-product` へ改名され、名称が実体（候補ではなく製品）と一致した。

基準点移動の**バイト中立性**を独立に確認した。`489b4a53..7443d615`、`6028673..669699cd`、`669699cd..f33f2e9` の各区間について、凍結対象プレフィックス配下の差分は空である。したがって基準点の前進は、凍結の厳格さを緩めず、保護対象バイトを一切変更しない。

セグメント定義そのもの（`_segments.py`）は PR #63 で変更されていない。両エンジンの変更例外（carve-out）は引き続き空タプル `()` であり、`process_chunk` を含む全セグメントがバイト同一を要求される。**凍結範囲の緩和はない。**

## 4. 歴史的タグ・ダイジェスト・検証記録の保持

### 4.1 RELEASES 行

`_freeze_manifest.py` の `RELEASES` は5行すべてが保持され、コミットもダイジェストも変更されていない。

|キー|コミット|
|---|---|
|`v5.2`|`44ad3bf`|
|`v5.2.1`|`24d47b3`|
|`v5.2.2-candidate`|`ae1edc16`|
|`v5.2.3-candidate`|`5545a844`|
|`pr57-candidate`|`6028673`|

`test_release_provenance.py` が各行のダイジェストを Git に対して検証し、`test_release_commits_are_ordered_and_reachable` が上記順序の祖先関係を主張する。**`v5.2.3` 行は未追加**であり、これは意図的である（文書に「正式タグは凍結準備PRの独立承認・マージ後に付与する」と明記）。準備PR内に自身の将来SHAを書く循環を避ける設計として妥当。

### 4.2 固定タグ

`PINNED_TAGS` は2件が保持され、`test_pinned_tags_have_not_moved` がタグの存在と指す先を主張する。リモートの実体と照合した。

|タグ|マニフェスト|リモート実体|判定|
|---|---|---|---|
|`v5.2-frozen`|`44ad3bfb4120e32b92b086f3521504468e12f8dc`|軽量タグ、`44ad3bfb…` を直接指す|一致|
|`v5.2.1`|`24d47b395d2add8e4791f4c248a885f44d0684e7`|注釈タグ `ede4d02`、被参照 `24d47b39…`|一致|

その他の歴史的タグ（`v5.1-frozen`、`v5.1-causal-sequential`、`v5.2-stateful-streaming`、`v5.2.1-preprod`、`v5-cycle5-frozen`、`v5-cycle5-candidate`、`v4-cycle4-frozen`、`v0.1.0`）もすべてリモートに存続している。削除・移動は観測されない。`v5.2.3` はリモートに存在せず、引渡し手順の「既存タグがあれば中止」ガードが機能する前提が満たされている。

### 4.3 検証記録

`git diff --stat 669699cd f33f2e9 -- doc/verification results` は**空**である。既存の独立検証報告5件（Phase 2、#56/#57最終QA、#56/#57再QA、#57 E12最終確認、V5.2.2監査基盤修復）および `results/` 配下の全証跡は、PR #63 によって改変も削除もされていない。

製品仕様書についても、第1〜9章の V5.2.1 記述は書き換えではなく**射程の明示**によって保存されている。「対象」→「第1〜10章の基準」、「リリース識別子」→「旧版リリース識別子」、「形式」→「V5.2.1当時の形式（V5.2.3は第11章）」のように、旧記述を残したまま適用範囲を限定し、V5.2.3 の現行契約を新設の第11章に分離している。歴史的記述の破壊的上書きはない。

### 4.4 観測（非阻害）

`SEGMENT_FROZEN` に付されていた約18行の解説コメントが削除された。規範的内容（両エンジンに変更例外なし、旧固定点の記録、歴史行は元コミットで検証）は `doc/releases/v5.2.3_freeze_preparation.md` に保存されている。失われたのは「V5.2.1系統の `streaming_engine.py` の逐セグメント比較を、carve-out を広げない代償として手放した」という理由付けの説明のみである。規範は維持されており凍結の強度に影響しないが、将来この判断の経緯を追う際の手掛かりは文書側のみとなる。

## 5. 凍結基準の妥当性と M1〜M8

### 5.1 凍結ガードの独立実行

提出HEAD `f33f2e9` の独立ワークツリーで実行した。

```
python -m pytest tests/freeze_guards -q
63 passed, 3 skipped in 11.51s
```

### 5.2 突然変異検知 M1〜M8

`tests/freeze_guards/mutation_suite.py` を独立に実行した（捨てワークツリーへ変異注入、監査対象チェックアウトは不変）。

```
OK  M1  detected_by=freeze_guards,legacy_frozen_core,v52_digest_pin,v521_digest_pin
OK  M2  detected_by=freeze_guards,legacy_frozen_core,v52_digest_pin,v521_digest_pin
OK  M3  detected_by=freeze_guards,legacy_frozen_core,v52_digest_pin,v521_digest_pin
OK  M4  detected_by=freeze_guards,legacy_frozen_core,legacy_p1b_baseline,v52_digest_pin,v521_digest_pin
OK  M5  detected_by=freeze_guards,legacy_frozen_core,legacy_p1b_baseline
OK  M6  detected_by=freeze_guards
OK  M7  detected_by=freeze_guards,legacy_frozen_core,legacy_p1b_baseline,v52_digest_pin,v521_digest_pin
OK  M8  detected_by=freeze_guards

guards green on unmutated tree: ['freeze_guards', 'legacy_frozen_core', 'legacy_p1b_baseline', 'v52_digest_pin', 'v521_digest_pin']
guards already failing:         []
mutations: 8  failed: 0
```

**M1〜M8 8/8検知。** 未変異ツリーでは5ガードすべてが緑、事前失敗ゼロ。基準点を承認済みmainへ前進させた後も検知能力は維持されている。M6・M8 が `freeze_guards` のみで検知される点は PR #46 の独立QAで指摘された死角（`process_chunk` 内部変更、`context_conditioned_nsad/engine.py` 全体）に対応する新ガードの固有射程であり、設計どおりである。

### 5.3 凍結基準の妥当性評価

凍結基準は次の三層で構成され、いずれも提出HEADで有効である。

1. **ツリーバイト凍結**（`ACTIVE_TREE_BASELINE` = 承認済みmain）— 製品バイトの変更を拒否。
2. **セグメント凍結**（`SEGMENT_FROZEN`、変更例外なし）— 関数単位のAST比較。carve-out が空であるため `process_chunk` を含む全セグメントが保護される。V5.2.1系統の緩い規則より厳格。
3. **リリース出自**（`RELEASES` ダイジェスト＋`PINNED_TAGS`）— 歴史的リリースの不動を主張。

V5.2.1 オラクルモジュールの不変性は `test_v51_oracle_modules_are_unchanged_since_v51_frozen` が「`v5.1-frozen` 時点」「V5.2.2候補時点」「作業ツリー」の三方向で検証しており、オラクルの資格が維持されている。妥当と判定する。

## 6. OpenMP数値不活性・冷間子プロセス復元の形式的検証ハーネス

第3節 R8 に記述したとおり、`openmp_outputs.py` は非空虚であり、PR #62 で私が測定した性質を CI 常設の主張へ昇格させている。実測値は著者記録として `doc/releases/v5.2.3_freeze_preparation.md` に残されている（チャンク＋flush SHA-256 `ca76c2e5…`、両経路・OpenMP 1/4/8 で同一、通知9件。冷間子プロセス継続 `59b9d22f…`、通知8件）。

本セッションのローカル環境は NumPy 2.5.3 であり Optimized 適格条件（NumPy 2.5.5、AMD EPYC 9V74）を満たさないため、Optimized 経路の実測は CI 実行に依拠する。PR #62 の監査では実 9V74 ホスト2台で openmpプールサイズ 1／4／8 に対する出力同一性を独立に確認済みであり、本ハーネスはその性質を恒久化したものである。経路選択・数値契約の実測を本監査で再実施する必要はない（依頼が再監査でないことと整合）。

## 7. マージ後の正式タグ作成手順の妥当性

`doc/releases/v5.2.3_freeze_preparation.md` の手順を独立に検証した。妥当と判定する。

|ガード|手順上の実装|評価|
|---|---|---|
|対象の一意特定|`gh api` で PR #63 を `merged == true` かつ `base.ref == "main"` かつ `head.ref == "release/v5.2.3-freeze-prep"` で絞り、`merge_commit_sha` を取得。`test -n` で空を排除|マージ前・別PR・別ブランチの誤タグ付けを防ぐ|
|系統の健全性|`git merge-base --is-ancestor 669699cd <target>` と `--is-ancestor <target> origin/main`|承認済み製品を含み、かつ実際にmainに載っていることを双方向で確認。mainが先に進んでいても安全|
|製品バイトの不変|`git diff --exit-code 669699cd <target> -- lambda3_detector context_conditioned_nsad phase2_embedded pyproject.toml`|マージ時に製品が混入・改変されていれば中止|
|ダイジェスト照合|`git ls-tree -rz … | sha256sum` を `0a326c02…` と `test` 比較|第2節で独立再計算済みの値。私の計算と一致|
|多重タグ防止|`test -z "$(git tag --list v5.2.3)"`|既存タグの上書きを拒否。現在リモートに `v5.2.3` は存在しない|
|タグ実体の確認|`git tag -a` 後に `git rev-parse 'v5.2.3^{commit}'` が `<target>` に等しいことを `test`|注釈タグの指す先を作成後に検証|
|失敗時の中断|冒頭 `set -euo pipefail`|いずれかのガード失敗で以降を実行しない|
|公開後の確認|`git ls-remote origin refs/tags/v5.2.3 'refs/tags/v5.2.3^{}'`|push結果をリモート側で確認|

循環参照の回避（準備PR内に自身のマージSHAを書かない）も設計として正しい。`v5.2.3` の `RELEASES` 行を本PRで追加していないのは、この設計の必然的帰結であり欠落ではない。

**補足**：タグ付与後、`RELEASES` へ `v5.2.3` 行と `PINNED_TAGS` へ `v5.2.3` を追記する後続PRが必要である。それが入るまで、`v5.2.3` タグの不動は凍結ガードで主張されない。手順書にその後続作業への言及を加えることを推奨する（本承認の条件ではない）。

## 8. 初回Gate 2失敗の分類

PR #63 の CI では `regression` ワークフローの初回試行で `gate2-full` が失敗し、再試行で成功した。**原因は特定済みであり、「原因不明」ではない。**

### 8.1 事実

- PR実行 48273719733、試行1、ジョブ 148197899765、`gate2-full` 失敗。
- 失敗ノード：`tests/gate2/test_stage3_solver_budget.py::test_raising_the_budget_converges_and_improves_the_objective`
- 集計：`1 failed, 363 passed, 2 skipped in 411.94s`
- 主張の詳細：

```
>       assert full.success is True
E       assert False is True
E        +  where False =   message: STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT
E                           success: False
E                            status: 1
E                               fun: 0.30099152279317165
E                              nfev: 252809
E                              njev: 1049
```

- 試行2の `gate2-full` は成功。

### 8.2 原因

試験は `minimize(..., method='L-BFGS-B', options={'maxiter': 1000, 'maxfun': 300000})` として**関数評価予算 `maxfun` のみを引き上げ、反復上限 `maxiter=1000` を据え置いている**。BLAS 実装やCPUによって探索軌道がわずかに変わるホストでは、関数評価予算より先に反復上限が拘束し、`status=1`（反復上限到達）で `success=False` となる。`njev: 1049` は反復上限 1000 を超えた勾配評価回数であり、反復上限が実際に拘束したことを裏づける。

これは**試験設計のCPU／BLAS依存性**であり、製品コードは一切関与しない。

### 8.3 既存欠陥であることの裏づけ

|証拠|内容|
|---|---|
|同一HEADの別実行|push起動の実行 48273706303 では同一分で `gate2-full` が成功|
|再試行|試行2で成功（同一コード、別ホスト）|
|製品バイト|PR #63 の製品コード変更はゼロ（第1節）。因果的に新規回帰ではあり得ない|
|旧main|`144f659`（実行 48253201725、ジョブ 148128550803）が**同一ノード・同一集計**（`1 failed, 363 passed, 2 skipped in 423.71s`）で失敗|
|母数の広い観測|PR #56／#57 の独立QAで同ノードを54観測。AMD EPYC 7763 で3/3失敗、AMD EPYC 9V74 で3/3成功、Intel Xeon 6973P-C で3/3成功。main／#56／#57 のいずれでも同傾向|

PR #63 自身も製品仕様書第11.3節に「既知問題」として本件を記録し、「正式凍結準備の対象外として記録し、ソルバー・閾値・試験条件を維持する」と明記している。**凍結実装を変更せず、既知欠陥として記録する**という方針に合致しており、本監査もこれを支持する。閾値や試験条件の事後調整は行っていない（行うべきでもない）。

### 8.4 追加観測：CPU機種で決まる現象ではない（本報告PRでの再現）

本報告書を提出した PR #64（docs 2ファイル追加のみ、製品・試験コード変更ゼロ）の `gate2-full` でも同一ノードが失敗した（実行 48280547637 / ジョブ 148221640410、`1 failed, 363 passed, 2 skipped in 434.75s`）。これにより宿主依存の様相がより正確に把握できた。

|観測|コミット|CPU|結果|数値指紋 `fun` / `nfev` / `njev`|
|---|---|---|---|---|
|旧main|`144f659`|AMD EPYC 7763|失敗|`0.30099152279317165` / `252809` / `1049`|
|PR #63 試行1|`f33f2e9`|AMD EPYC **9V74**|失敗|同一|
|PR #64|`733bf37`|AMD EPYC 7763|失敗|同一|
|承認済みmain先端|`669699cd`|AMD EPYC 9V45|**成功**|—|
|PR #63 試行2|`f33f2e9`|（別割当）|成功|—|

二点が明らかになった。

1. **CPU機種で決まる現象ではない。** PR #56／#57 の54観測では 9V74 は 3/3 成功だったが、PR #63 試行1 は 9V74 で失敗した。Gate 1 適格判定ジョブは `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` を与えるのに対し、`gate2-full` はスレッド数を固定しない。探索軌道はCPU機種だけでなく実効BLASスレッド数にも依存するため、同一機種でも結果が分かれ得る。先の54観測を否定するものではなく、その観測条件を限定するものである。
2. **失敗時の数値指紋が3観測で完全一致する。** `fun`・`nfev`・`njev` が桁まで同一であることは、失敗した3実行が同一の探索軌道をたどったことを意味する。すなわち失敗は確率的な揺らぎではなく、**ある軌道に入れば決定的に反復上限 `maxiter=1000` が拘束する**という試験設計の帰結である。「フレーク」ではなく欠陥として扱うべき根拠がここにある。

PR #64 は文書2ファイルの追加のみで `tests/gate2/` にも製品にも触れていないため、本失敗が当該PR由来であり得ないことは因果的に確定している。本監査では試験・ソルバー・閾値を一切変更していない。修正は研究開発部門の判断に委ねる（`maxiter` を `maxfun` と整合する水準へ引き上げるか、収束判定を目的関数値の改善で評価する等）。

### 8.5 併せて分類した `acceptance` の失敗（依頼外・材料として記録）

同PRの Gate 1 qualification 実行 48273719777 では `acceptance` が試行1〜3で失敗し、試行4で成功した。失敗内容は `AssertionError: No verified Optimized runner completed the contracts` である。全試行で `qualify (1..3)` の3ジョブはすべて成功しており、試行4では `qualify (1)` のみが実際の Optimized 適格判定を実行し、(2)(3) はスキップされていた。

すなわち **Optimized 適格ホスト（AMD EPYC 9V74）が3台の割当に当たらなかった**ことによる失敗であり、製品欠陥ではない。独立観測では 9V74 の出現率は概ね 2/8 程度であり、3台で1台も当たらない確率は無視できない。CI設計上の脆弱性として記録する（`acceptance` が3台のホスト抽選に依存する）。本承認の条件ではない。

## 9. 既承認条件への影響範囲

PR #62 で承認した7条件および E12 修正の性質に対し、PR #63 は製品バイトを変更しないため、数値契約12/12、突然変異検知、経路選択、チェックポイント v3 互換性、F11・別プロセス復元のいずれにも影響を与えない。影響があり得るのは凍結ガードと CI 構成のみであり、本報告第4・5・6節で個別に検証した。

## 10. 判定

依頼された8条件のすべてを充足する。

|#|条件|結果|
|---|---|---|
|1|承認済みmain `669699cd` との製品コード完全一致|充足（ツリーSHA完全同一、差分空）|
|2|製品ダイジェストの独立再計算|充足（5/5一致）|
|3|R6〜R9の解消確認|充足（4/4解消）|
|4|歴史的タグ・ダイジェスト・検証記録の保持|充足（RELEASES 5行、固定タグ2件がリモート実体と一致、検証記録・結果の差分空、旧章は射程明示で保存）|
|5|凍結基準の妥当性とM1〜M8の8/8検知|充足（ガード63 passed、M1〜M8 8/8、基準点前進はバイト中立、carve-outなし）|
|6|OpenMP数値不活性・冷間子プロセス復元の形式的検証ハーネス|充足（`openmp_outputs.py` 非空虚、両経路でCI常設）|
|7|マージ後の正式タグ作成手順の妥当性|充足（8ガード、循環回避、ダイジェストは独立再計算と一致）|
|8|初回Gate 2失敗の分類|充足（原因特定済み：`test_stage3_solver_budget` の `maxiter=1000` 拘束。旧mainで再現する既存欠陥。原因不明ではない）|

### **正式GO**

PR #63 は V5.2.3 正式凍結準備として妥当である。承認済み製品 `669699cd` をバイト単位で改変せず、凍結基準を承認済みmainへ健全に前進させ、歴史的記録を保存し、PR #62 の改善事項4件を解消し、正式タグ付与手順に必要なガードを備えている。初回Gate 2失敗は既存の試験設計欠陥であり、新規回帰ではない。

**マージおよび正式タグ `v5.2.3` の作成は所有者の判断に委ねる。本監査では実施しない。**

## 11. 本監査で実施しなかったこと

- mainへのマージ：禁止事項。未実施。
- 正式タグ `v5.2.3` の作成：禁止事項。未実施。また本セッションのGitプロキシはタグ作成・参照削除を HTTP 403 で拒否するため、技術的にも実施できない。
- 製品コードの変更・試験条件の緩和：なし。既知欠陥（`test_stage3_solver_budget`）は記録のみで、閾値・ソルバー設定・試験条件を一切変更していない。
- Optimized 経路の実測再実行：本セッション環境は NumPy 2.5.3 で適格条件外。PR #62 で実 9V74 ホスト2台による実測を完了しており、依頼が再監査でないため再実施しない。
- 数値契約12/12・F11の再実行：既承認であり、製品バイト不変のため影響なし。

## 付記：監査成果物の保存状況

PR #57 E12 の独立監査コードは、タグ `archive/qa-pr57-e12`（`285c51671c2be4383292597d3ff44d5c0deacaf6`）としてリモートに保存されており、同タグから参照可能である。作業ブランチ `claude/reqa-57b` および `claude/archive-qa-pr57-e12` はリモートから削除済みであることを確認した。
