# PR #70 独立QA および P1 統合製品 最終承認

- 対象 HEAD: `7e7c348e6cb472805a2c36357d826082cae0de4a`
- 比較基準 (main): `e4f5b886343c7470541af25e6fd8e889bd54ecae`
- 監査日: 2026-12-09
- 監査主体: 独立検証 (Claude Code / 黒子)。製品コードは一切変更していない。試験の緩和、閾値・パラメータの事後調整、正式タグの変更、main へのマージはいずれも行っていない。
- 判定: **正式 GO**（P1 統合製品として承認可能。残存所見 G3・F1・F2・F3・F4・O4 はすべて解消を確認）

---

## 0. 監査方法

本監査は「読んで納得する」ことを根拠にしない。すべての主張は、独立に実行した測定か、バイト列の一致で裏づけている。

1. PR の HEAD を専用の git worktree (`$S/wt/pr70`) に取得し、main と per-file blob SHA で比較した。
2. CI と同等の仮想環境 (`$S/p70/venv`, Python 3.13.18 / numpy 2.5.5) を構築し、製品の受入スクリプトを CI と同じ順序・同じ環境変数で実行した。
3. 新規に追加された試験が空虚でないことを、**負の対照**（当該修正を元に戻すと試験が落ちること）で確認した。
4. 凍結ガードの検知能力は、**20 件の意図的な変異**を使い捨て worktree に注入して測定した。
5. 製品運用契約は、公開 API のみを使った**独立の端から端までの歩行**で確認した。

---

## A. 残存所見の解消確認

### A-1. G3・F1 — 製品CIの常設化、実経路確認、成果物、acceptance 判定の非空虚性

**所見の内容（前回）**: P1 の公開 API 試験と統合プローブが製品CIに常設されておらず、Optimized 経路で実際に走った証拠と成果物が残らない。acceptance 判定が「落ちない」だけで通る余地があった。

**解消の確認**:

| 確認項目 | 方法 | 結果 |
|---|---|---|
| 常設化 | `.github/scripts/p1-acceptance.sh` (新規 10 行) が `gate1-qualification.yml` の両経路ステップから呼ばれる | **成立** |
| 実経路確認 | `probe.py` の `require_route()` が `engine.execution_info["path"]` を `NSAD_GATE1_PATH` と照合して不一致なら `AssertionError`。`_child_runner.py` の `reference_stream` / `checkpoint_tail` も同じ照合を行い `execution_path` を返す | **成立** |
| 成果物 | `public-api-*.xml` (junit) と `p1-integration-*.json` が artifact としてアップロードされる | **成立** |
| 非空虚性 | `gate1-qualification.yml` の `require_integration()` が `expected_execution_path == mode`、`accepted`、`n_checks == 30`、`n_failed == 0`、junit XML の存在を主張。さらに `assert hosts, "No verified Optimized runner completed the contracts"` により、Optimized ランナーが 1 台も完走しなければ acceptance が落ちる | **成立** |
| 判定の厳格化 | `probe.py` の `accepted` が `n_checks == EXPECTED_CHECKS(30)` かつ **チェック名の重複なし** (`len({c["check"] for c in CHECKS}) == 30`) かつ `n_failed == 0` を要求。`json.dumps(..., allow_nan=False)` で非有限値混入時に報告自体が失敗 | **成立** |
| トリガ網羅 | 製品ディレクトリ (`lambda3_detector`, `context_conditioned_nsad`, `phase2_embedded`, `tests`) に CI トリガ非被覆のファイルは **0 件** | **成立** |

**独立実行の結果** (CI と同一手順、Standard 経路):

```
public-api-Standard.xml : tests=46 failures=0 errors=0 skipped=0 (33.716s)
p1-integration-Standard.json : n_checks=30 distinct=30 n_failed=0 accepted=True
environment : python 3.13.18 / numpy 2.5.5 / expected_execution_path=Standard
```

T4（wheel 単独復元）は、`probe.py` が新設した数値依存の constraints ファイル
(`numpy`, `scipy`, `scikit-learn`, `numba`, `llvmlite` の実測版を固定) により、ローカルでも初めて通過した。

**判定: G3・F1 解消**

### A-2. F2・O4 — 2500行参照および既定 percentile の実効性と変異検知

**所見の内容（前回）**: CUSUM の 2000 行ブロック境界と `poly3` の既定 percentile が、既存の試験資材（600 行）では到達不能で、どちらも事実上無検査だった。

**独立に測定した到達性と感度**:

| 定数 | 到達性 | 感度 |
|---|---|---|
| CUSUM ブロック境界 2000 | 2001 行未満では到達不能。**2500 行**で `blocks=(2000, 500)`, `reference_regimes=(2000, 500)` が 2 回観測され、`fit` への実引数として記録された | 2000→2001 に変異させると `test_cusum_multiblock_nonregression` が **FAIL** |
| `poly3` 既定 percentile | 既定値 **99.0**。適合後の閾値は有限値 **69.33118322531126** に収束（空虚な `inf`/`nan` ではない） | 99.0→99.0001 に変異させると `test_poly3_default_percentile_nonregression` が **FAIL**。override (98.9) との閾値不一致も主張される |

新規試験は凍結側の実装 (`frozen_source`) と現行実装の同一性を `get_identity_fingerprint()` および `assert_numeric_tree` で突き合わせており、非回帰試験として機能する。

**判定: F2・O4 解消**（負の対照つき）

### A-3. F3 — 内容・モード・ファイル種別・インデックスの保護能力

**所見の内容（前回）**: 凍結ガードがファイル内容のみを見ており、実行権限ビット、シンボリックリンクへの差し替え、Git インデックス上のモード変更を検知しない。

**独立に測定した結果（凍結対象 3 ファイル × 4 軸、11 ケース）: 11/11 検知**

| 軸 | 実装 | 検知 |
|---|---|---|
| 内容 | 従来どおりの blob 比較 | 検知 |
| モード（作業ツリー） | `worktree_mode()` が `100644` / `100755` / `120000` を判定し `tree_modes()` と照合 | 検知 |
| ファイル種別 | 同一バイト列のシンボリックリンクに差し替えても、`120000` のダイジェストが `readlink` のバイト列から計算されるため不一致 | 検知 |
| Git インデックス | `index_modes()` (`git ls-files --stage`, stage 0) と照合。作業ツリーを戻してインデックスだけ `--chmod=+x` した場合も検知 | 検知 |

新規ガード `test_frozen_segment_file_mode` は `SEGMENT_FROZEN` の各パスについて、ツリー・インデックス・作業ツリーの 3 者のモード一致を主張する。

**ガード総数: 70 → 72**（新規 2 パラメータ化）

**harness 側の注意として記録**: 初回測定では `git checkout -- .` が chmod を戻さないため、実行権限ビットがケース間に漏れていた。`git read-tree --reset -u HEAD` + `git checkout -f -- .` + 明示的な `chmod` に修正し、各ケース前にガードが緑であることを主張してから再測定している。報告した 11/11 は修正後の測定である。

**判定: F3 解消**

### A-4. F4 — 厳格JSON対応、イベント保存則、前処理状態と復元の非回帰

**所見の内容（前回）**: 通信途絶イベントの `timestamp` に非有限値が入ると、厳格 JSON (`allow_nan=False`) で直列化できないイベントが生成され得る。

**製品の修正**: `lambda3_detector/preprocessing.py` 189 行目の 1 行のみ。

```python
-                        timestamp=float(ts),
+                        timestamp=float(ts) if np.isfinite(ts) else None,
```

**独立に測定した結果（177 分割構成 × nan / +inf / -inf の 3 アーム）: PASS**

| 確認項目 | 結果 |
|---|---|
| 変更行の到達 | 非有限タイムスタンプを**ギャップ復帰行**（index 20, 21, 40, 50）に置くことで到達。`null_timestamps_observed = 6`（0 件ではない） |
| 厳格JSON | 全構成で `json.dumps(events, allow_nan=False)` が成功。非有限 float フィールドの残存なし |
| イベント保存則 | 分割実行と一括実行でイベント列が完全一致 |
| 状態転送と復元 | `pickle` による状態転送をすべての切断点で実施し、`values` がビット同一 |
| 非回帰 | 有限タイムスタンプのみのアームで従来の挙動が変わらないことを確認 |

**負の対照**: 当該 1 行を元に戻すと、厳格 JSON 違反 **180 件**と製品側試験 **3 件**が失敗する。新規試験は空虚ではない。

新規試験 `test_unknown_event_timestamps_are_strict_json_after_state_transfer` は、状態転送後の `observable_mask` が `[False]*5 + [True]`、イベント 2 件の `timestamp=None` と理由 `recovery_after_notification` / `input_gap`、最終的な `json.dumps(..., allow_nan=False)` が `[3.0, None, None]` を返すことまで主張する。

**なお、`preprocessing.py` の 219〜220 行には PR 以前から同じ `np.isfinite(ts) else None` の語法が存在する。** 私の初期 harness がこれを拾って「修正が戻っていない」と誤表示した。実質的な負の対照の結果（180 件失敗）はこの表示とは独立で、影響を受けない。

**判定: F4 解消**

---

## B. 製品同一性

### B-1. 製品コードの変更が F4 の 1 行のみであること

`main` (`e4f5b88`) と HEAD (`7e7c348e`) の製品ディレクトリ差分:

```
 lambda3_detector/preprocessing.py | 2 +-
 1 file changed, 1 insertion(+), 1 deletion(-)
```

`lambda3_detector`, `context_conditioned_nsad`, `phase2_embedded`, `validation`, `pyproject.toml` の全体で、変更は上記 1 行のみ。他の全エントリは blob SHA が同一である。

変更ファイル全 15 件の内訳:

| 区分 | 件数 | 内容 |
|---|---|---|
| 製品コード | 1 | `lambda3_detector/preprocessing.py`（F4 の 1 行） |
| CI | 3 | `p1-acceptance.sh`(新規), `gate1-qualification.yml`, `guard-self-test.yml` |
| 独立検証資材 | 3 | `probe.py`, `_child_runner.py`, `integration/README.md` |
| 試験 | 6 | `freeze_guards/` 4 件、`public_api/` 2 件 |
| 文書 | 1 | `doc/technical/public_model_builder.md` |
| 合計 | 15 | |

`guard-self-test.yml` の変更はトリガパスの追加（`tests/public_api/test_model_builder.py`, `lambda3_detector/model_builder.py`）とコメントの更新のみで、ガード判定の緩和はない。`test_frozen_tree.py` の変更は失敗メッセージと docstring の文言のみで、主張の論理は変わっていない。

### B-2. ダイジェスト、凍結数学、正式タグ、歴史的記録の維持

| 対象 | 期待値 | 実測 |
|---|---|---|
| コア `lambda3_detector/gate2/streaming_engine.py` | `f4af106cecb02f4d` | **一致** |
| Phase 2 `context_conditioned_nsad/engine.py` | `b942354ab664bdd8` | **一致** |
| `lambda3_detector/preprocessing.py` | `3d16888fdb127680` | 一致（変更後の値） |
| 凍結マニフェスト `tests/freeze_guards/_freeze_manifest.py` | 変更なし | **差分ゼロ** |

凍結マニフェストの内容（`ACTIVE_TREE_BASELINE = V523_APPROVED_PRODUCT_COMMIT = 669699cd…`、`PHASE2_LIFECYCLE_APPROVED_COMMIT = 7488de57…`、`PINNED_TAGS = {v5.2-frozen: 44ad3bfb…, v5.2.1: 24d47b39…, v5.2.3: e00697c0…}`、`V523_ANNOTATED_TAG = 128758fc…`、`V51_FROZEN_COMMIT = 23565560…`、`P1B_BASELINE_COMMIT = 5a09063b…`）はいずれも変更されていない。正式タグの付け替えも、歴史的記録の書き換えもない。

**凍結数学への影響がないことの根拠**: 変更された `lambda3_detector/preprocessing.py` は、凍結の各基準コミット（`669699cd`, `7488de57`, `23565560`, `5a09063b`）より後に導入されたファイルであり、どの凍結集合にも属さない。したがって凍結された数学的定義には触れていない。この主張は論証ではなく、上記ダイジェスト 2 件の一致とマニフェストの差分ゼロで裏づけられている。

### B-3. M1〜M8、P1〜P7、追加5変異の 20/20 検知

使い捨て worktree に 20 件の意図的変異を注入して測定した。

- **変異前の未加工ツリーで事前に落ちていたガード: 0 件**（`guards_already_failing_before_any_mutation = []`）
- **未加工ツリーで緑だったガード: 7 件**（`cusum_block_nonregression`, `poly3_default_nonregression`, `freeze_guards`, `legacy_frozen_core`, `legacy_p1b_baseline`, `v52_digest_pin`, `v521_digest_pin`）
- **検知: 20/20**（`n_failed = 0`, `all_detected = True`）

| 群 | 件数 | 代表例 | 検知したガード |
|---|---|---|---|
| M1〜M3 | 3 | コアエンジンの書き換え | freeze_guards, legacy_frozen_core, v52_digest_pin, v521_digest_pin |
| M4 | 1 | `ortho_cusum.py` の書き換え | 上記 + legacy_p1b_baseline |
| M5 | 1 | `phase2_embedded/phase2/baseline.py` | freeze_guards, legacy_frozen_core, legacy_p1b_baseline |
| M6 | 1 | Phase 2 エンジンの閾値比較 | freeze_guards (`test_threshold_comparison_stays_strict[exactly_at-phase2]` を含む) |
| M7 | 1 | `spatial_moment.py` の削除 | 全 5 ガード（収集エラーとして） |
| M8 | 1 | 影を作る追加モジュール | freeze_guards (`test_frozen_tree_rejects_a_shadowing_addition`) |
| M9・M10・M11 | 3 | chmod / symlink / インデックス chmod | F3 の新規ガード経路 |
| P1〜P7 | 7 | 私の監査で採用された変異（P6: `_hash_feed` の引数順、P7: `ll_clean_iqr` の下限 `1e-12`→`1e-11`） | freeze_guards |
| F2・O4 | 2 | CUSUM ブロック 2000→1000、`poly3` percentile | 新規 `_nonregression` ガード |

P7 は `v52_digest_pin` が `223801daaaf87bcd != f4af106cecb02f4d` としてダイジェスト不一致を具体的に報告しており、検知が「たまたま赤」ではないことが確認できる。

**判定: 条件 B 全項目 成立**

---

## C. P1 統合最終承認

### C-1. Standard／実 Optimized 双方の公開API 46/46・統合プローブ 30/30

| 経路 | 実行環境 | 公開API | 統合プローブ |
|---|---|---|---|
| Standard | `gate1-host-1`（CI, AMD EPYC 9V74 80-Core） | **46 passed** | **checks=30, failed=0, accepted=True** |
| Optimized（実測） | `gate1-host-1`（同一ホストで numba 経路を検証） | **46 passed** | **checks=30, failed=0, accepted=True** |
| Standard | 本監査の独立環境（CI 同等手順） | **46 passed** (junit: tests=46 failures=0 errors=0) | **checks=30, distinct=30, failed=0, accepted=True** |

acceptance ジョブは Standard と Optimized の結果が同一であることを
ダイジェスト `86267cd49caa2f8d7d1cddc60004e96de574bd309abd6af4e338afaedc0ed439` として印字している。
これは「両経路が走った」だけでなく「同じ答えを出した」ことの証拠である。

HEAD `7e7c348e` の CI は **21/21 success**（acceptance, causal-invariants, guards, phase2-context, gate2-full, v52-streaming-regression, v521-f10-f11, qualify×3, canonical-single-row, phase2-embedded, mutation 他）。失敗ジョブはない。

### C-2. 製品運用契約の端から端までの確認

公開 API のみを使った独立の歩行（`$S/p70/h/e2e.py`、製品コードへの一切の改変なし）で、運用契約の全段を順に通した。

| 段 | 確認内容 | 結果 |
|---|---|---|
| 正常参照構築 | 2600 行（CUSUM の 2000 行境界を越える量）で `fit_context_reference`。サポート文脈 `DAY`, `NIGHT` | ディスク往復後の fingerprint **一致** |
| 前処理 | 240 行、2 回の途絶、復帰行に非有限タイムスタンプ、カウンタのリセットを含む | 厳格JSON **成立**、観測不能行 5、分割復元の `values` **ビット同一**、イベント **保存** |
| 実時間推論 | `process_chunk` の `operational_status` | `OBSERVED_ALARM` を観測 |
| HOLD | 文脈が未知または薄い場合 | `CONTEXT_UNSEEN_OR_THIN_HOLD` を観測 |
| 観測不能 | 欠測値の扱い | `UNOBSERVABLE_MISSING_VALUE` を観測 |
| 通信途絶 | エンジン側イベント | 2 件、厳格JSON **成立**。前処理側 3 件のうち 1 件は `timestamp: null`（F4 修正の実効を運用経路で確認） |
| 保存復元 | **239 箇所すべての切断点**で `save_checkpoint` / `load_checkpoint` | `gate1_score`, `operational_status`, `frozen_cumulative_ledger` の不一致 **0 件**、イベント保存則違反 **0 件** |
| 診断 | `flush()`（製品のストリーム終端API）後 | エピソード **1 件**（`primary_mechanism = regime_disagreement_chimera`）、レコード整形 **正常**、`operational_summary()["realtime_diagnosed_episodes"] = 1` と一致 |
| 通知 | ライフサイクル判定 | 判定 **1 件**、通知 **1 件** |
| 遡及 | V5.1 遡及エピソード | **1 件** |
| 台帳 | `frozen_cumulative_ledger` | 有限値の範囲で **単調**（`diff >= -1e-12`） |
| 診断連鎖の保存則 | 239 箇所すべての切断点で、エピソード／判定／通知／遡及の件数が一括実行と一致するか | **違反 0 件** |

**判定: PASS**

**初回測定で `diagnosed_episodes = 0` だった件の切り分け**: これは製品欠陥ではない。開いたままのエピソードは、製品が `flush()`（docstring: "Flush trailing open/pending real-time and retrospective episodes at stream end."）で終端時に確定する設計であり、私の歩行が `flush()` を呼んでいなかったことが原因である。契約どおり `flush()` を呼んだ測定で 1 件が確定した。**閾値やパラメータの事後調整は一切行っていない**。到達していなかった経路に到達させただけである（F4 で非有限タイムスタンプをギャップ復帰行に移したのと同じ性質の修正）。

### C-3. #66・#69 の独立検証証拠の継承

継承の可否は「前回と同じ結論だったから」ではなく、**対象コードのバイト同一性**で判定した。

| 証拠 | 出所 | 対象コードの同一性 | 継承 |
|---|---|---|---|
| 実 Optimized 経路の独立検証 | #69 | コア `f4af106cecb02f4d` 一致、Phase 2 `b942354ab664bdd8` 一致 | **継承可**（本監査でも実測により再確認済み） |
| 105万フレーム耐久試験 | #66 | 対象はコアおよび Phase 2 エンジン。両者のダイジェストが一致 | **継承可**（影響範囲外、再実行不要） |
| 100 回保存復元試験 | #69 | 同上 | **継承可**（本監査では独立に 239 切断点で再測定し、不一致 0 件） |
| Phase 2 ライフサイクル 123 セグメント再凍結 | #51/#69 | マニフェスト差分ゼロ | **継承可** |

PR #70 が触れた唯一の製品ファイル `lambda3_detector/preprocessing.py` は、耐久試験および Optimized 経路検証の対象であったエンジン群には含まれない。前処理層の 1 行の変更が、既承認試験の結論を変える経路はない。したがって既承認試験の再実行は不要である。

**判定: 条件 C 全項目 成立**

---

## D. 実設備PoCで検証すべき事項（製品実装の受入条件とは区別する）

以下は**製品実装の欠陥ではなく**、本監査の合成データでは原理的に確認できない事項である。製品の受入条件には含めない。

| # | 事項 | なぜ製品受入条件ではないか | PoC で確認すべきこと |
|---|---|---|---|
| D1 | `flush()` の運用設計 | 製品の設計・文書どおりの挙動であり、欠陥ではない | 実設備の運用側が、開いたままのエピソードを確定させるために `flush()` をどの周期で呼ぶか。呼ばない運用では診断・通知が遅延する |
| D2 | 実機のサンプリング間隔とギャップ倍率 | 製品は `expected_sampling_interval` と `comm_loss_gap_multiplier` を注入可能にしており、値の選択は設備側の設計事項 | 実設備の実際の欠測分布に対して、途絶判定が過検知／見逃しにならない倍率 |
| D3 | 文脈参照の十分性 | `CONTEXT_UNSEEN_OR_THIN_HOLD` は薄い文脈を正しく HOLD する正常動作 | 実設備の全運転文脈（季節・負荷帯・保守後）を参照が覆うか。覆わない文脈では HOLD が常態化する |
| D4 | 診断原因タグの妥当性 | 本監査で得たのは `regime_disagreement_chimera` 1 件のみで、タグの意味的妥当性は合成データでは評価できない | 実際の異常事象に対して、診断タグが現場の原因究明に資するか |
| D5 | 実機 CPU での Optimized 経路 | CI では AMD EPYC 9V74 で実測済み。設備側の CPU は別物 | 設備の実機 CPU で numba 経路が選択されるか、実時間制約を満たすか |
| D6 | 耐久特性の実環境での再現 | 105万フレーム耐久試験は合成データでの結果 | 実設備の長期連続運転での状態メモリ増加と台帳の挙動 |

---

## E. 所見

### E-1. 本監査で解消を確認した所見

G3、F1、F2、F3、F4、O4 — いずれも解消。負の対照により新規試験の非空虚性を確認済み。

### E-2. 新規に記録する観察（欠陥ではない）

- **O6**: Phase 2 エンジン `context_conditioned_nsad/engine.py` は、どのツリー接頭辞 (`ACTIVE_TREE_PREFIXES = ('lambda3_detector', 'phase2_embedded')`) にも属さないため、バイト固定ではなくセグメント（AST）+ モード凍結である。したがってモジュール階層のコメントや空行の追加は、公開ダイジェストを変えながらどのガードも鳴らさずに通る。**実行可能な変更は一つも通らない**ため製品の安全性は損なわれないが、公開ダイジェストを対外的な同一性証明に使う場合は、この性質を前提にする必要がある。研究開発部門への記録事項として返す。
- **O5**（既存）: 歴史的な V5.2.2 監査記録に、既に廃止された試験名が残っている。歴史的記録は書き換えない方針に従い、そのままとする。

### E-3. 今回も対象外とした既知欠陥

ソルバー予算問題（`maxiter=1000` と引き上げられた `maxfun` の不整合）。ご主人さまの指示により対象外。本監査では触れていない。

---

## F. 最終判定

**P1 統合製品として 正式 GO。**

根拠:

1. 残存所見 G3・F1・F2・F3・F4・O4 はすべて解消を確認した。確認はいずれも独立実行の測定と負の対照による。
2. 製品コードの変更は F4 の 1 行のみであり、コアおよび Phase 2 のダイジェスト、凍結マニフェスト、正式タグ、歴史的記録はすべて維持されている。
3. 凍結ガードの検知能力は 20/20。事前に落ちていたガードはなく、検知が偶然ではないことをダイジェスト不一致の具体値で確認した。
4. 公開API 46/46・統合プローブ 30/30 が Standard と実 Optimized の双方で成立し、両経路が同一の答えを出したことがダイジェストで示されている。CI は 21/21 success。
5. 製品運用契約は、参照構築から台帳までの全段を独立の歩行で通過した。239 箇所すべての切断点で保存復元がビット同一であり、診断連鎖の保存則違反もない。
6. #66・#69 の既承認証拠は、対象コードのバイト同一性を確認した上で継承できる。既承認試験の再実行は不要である。

本監査をもって終了する。製品修正、試験緩和、正式タグの変更、main へのマージはいずれも行っていない。最終承認はご主人さまの判断に委ねる。
