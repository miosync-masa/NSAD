# P1-B PR #50（公開参照構築API）独立QA報告書

|項目|内容|
|---|---|
|依頼|PR #50（`523671068e5780e5bbc3cc82989eeb8ab92c5613`）の独立QA。既定のP1-B受入条件＋重点6項目|
|基準main|`7f5d4a453fdcd118f45d3181d497867d612d4cbd`（#64マージ後）|
|正式凍結版|`v5.2.3` = `e00697c0b26bf0e66d32d7fd9341b113a2f557b3`（注釈タグ `128758fc…`）|
|判定|**GO**（重点6項目すべて充足。非阻害の所見4件）|
|禁止事項の遵守|製品修正：なし。試験緩和：なし。mainへのマージ：未実施。既知のソルバー予算問題：対象外として変更せず|

## 0. 監査環境

|項目|値|
|---|---|
|ローカル|Python 3.13.18、NumPy **2.5.3**、SciPy 1.18.1、scikit-learn 1.9.1、Numba 0.68.1、Intel Xeon @2.10GHz 4コア|
|Optimized適格性|**不適格**（NumPy 2.5.5 でなく、CPUが AMD EPYC 9V74 でない）|
|実Optimizedの確保|監査専用ワークフローを `claude/reqa-p1b-50` に設置し、6ランナーで実機を引いた。runner 1 が **AMD EPYC 9V74 80-Core／Python 3.13.18／NumPy 2.5.5** に当たり実経路 Optimized を取得|

製品コード・既存試験・既存ワークフローは一切変更していない。監査用ワークフローは監査ブランチ上のみに存在する。

## 1. 変更範囲の確定（バイト単位）

`origin/main` 時点で製品3パス配下に存在する**全117ファイル**を1件ずつオブジェクトIDで照合した。

|結果|件数|
|---|---|
|既存ファイルの変更・欠落|**1件**（`context_conditioned_nsad/tests/test_stage0_causal_schema.py` = 凍結ガード、試験ファイル）|
|追加|2件（`lambda3_detector/model_builder.py`、`lambda3_detector/preprocessing.py`）|
|**製品実装のバイト変更**|**0件**|

主要エンジンの16桁ダイジェストも不変である。

|ファイル|main|PR #50|
|---|---|---|
|`lambda3_detector/gate2/streaming_engine.py`|`f4af106cecb02f4d`|同一|
|`lambda3_detector/gate2/execution_path.py`|`cda6561154e08e1c`|同一|
|`lambda3_detector/gate2/_optimized_gate1.py`|`b2525776d7a3eb09`|同一|
|`context_conditioned_nsad/engine.py`|`46049b6544f81b34`|同一|

`lambda3_detector/__init__.py` も無変更である。したがって新規2モジュールはパッケージ公開面に組み込まれておらず、既存の import 挙動に影響しない（利用者は `lambda3_detector.model_builder` を明示的に import する）。

## 2. 正式凍結版からの参照・校正・数学的非回帰

### 2.1 演算構成の逐行照合

`fit_frozen_reference` を、正式タグ `e00697c0` の `context_conditioned_nsad/engine.py` が持つ `build_frozen_unconditioned_engine` と逐行照合した。

|工程|凍結版|公開ビルダー|
|---|---|---|
|検出器ハイパラ|`calibrate_combined=True`、`threshold_method="trimmed_percentile"`、`percentile`／`unknown_ll_percentile`／`min_frames_per_regime`／`floor_holdout_fraction`／`random_state`|**同一**|
|`ll_clean_iqr`|`abs(q75-q25) + 1e-12`|**同一**|
|Gate 1座標 `Z_ref_g1`|`(X-clean_mu)/clean_sd`|**同一**|
|死チャネル判定|`raw_sd <= 1e-8`、`safe_sd = where(dead,1,clean_sd)`|**同一**|
|Gate 2座標 `Z_ref_g2`|`(X-clean_mu)/safe_sd`|**同一**|
|レジームID|`gmm.predict(Z_ref_g1).astype(int32)`|**同一**|
|共分散スケール補正|`covs * (scale_fix⊗scale_fix)`、`means * scale_fix`|**同一**|
|モーメント|`reg_lambda=1e-3`|**同一**|
|空間診断|`min_reference_windows=30`、`z_threshold=4.0`、`E_regime_ring_multiresolution`、`base=32`、`long=max(64,2d)`、`ring_saddle_frames=2`|**同一**|
|CUSUM|ブロック長 2000|**同一**|
|履歴|`gate1_lookback_norm=Z_ref_g1[-512:]`、`cusum_lookback_X=Z_ref_g2[-64:]`、`ring_lookback_X=Z_ref_g2[-512:]`|**等価**（`gate2_history=Z_ref_g2[-512:]` の `[-64:]` は `Z_ref_g2[-64:]` に一致）|
|スコアラ|`poly3_fast_scorer_factories` → `SCORER_NAMES` 順 = jump, gradual, drift, **recon, kernel**, struct|`public_scorer_factories` のリスト順が**同順**。各スコアラの引数も同一|
|運用設定|`wakeup_mode="E_adaptive_allocator"`、`extra_silent_audit_budget=0.02`、`enable_retrospective_v51_triage=True`|`create_engine` は渡さずエンジン既定値を使用。既定値は `E_adaptive_allocator`／`0.02`／`True` で**明示値と一致**|

相違は2点のみで、いずれも**公開APIを厳格化する方向**である。

1. **欠測行の扱い**：凍結ビルダーは非有限行を黙って除去する（`X_clean = X_clean[finite_mask]`）。公開ビルダーは `ValueError` で拒否する（「隣接性を捏造しない」）。受理される入力に対しては両者の演算は同一であり、公開側が異なる参照を生成することはない。
2. **スコアラ生成子の型**：`lambda` → `functools.partial`。pickle 可能化のためで、構成引数は同一。

`fit_context_reference` は既存 `fit_context_conditioned_bundle` をそのまま呼び、適合後に `det.scorer_factories` のみを pickle 可能な `partial` に差し替える。この差し替えが無害であることを独立に確認した。

- `scorer_factories` は `RegimeAwareDetector.fit_predict` の工程4（`self.scorers = [f() for f in self.scorer_factories]`）でのみ消費される。適合後の推論経路は `self.scorers`（校正済み実体）を使う。
- 凍結エンジン自身も `save_checkpoint` で `det_snap.scorer_factories = []` と空にしている（`streaming_engine.py:4235`）。適合後の生成子リストが挙動に無関係であることは製品側の既存前提である。

### 2.2 著者の非回帰試験が空虚でないことの確認

著者の `test_frozen_path_exact_nonregression` は `support.BASE` を正式タグのコミットへ差し替えて凍結コードを独立ロードし、指紋とライブ出力を比較する。この試験が本当に差異を捕まえるか、公開ビルダーを変異させて測定した。

|変異|結果|
|---|---|
|未変異|通過（正常）|
|V1 `reg_lambda` 1e-3 → 1.1e-3|**検知**|
|V2 スコアラ順序 recon↔kernel 入替|**検知**|
|V3 `ll_clean_iqr` の ε 1e-12 → 1e-11|**検知**|
|V4 CUSUMブロック 2000 → 1000|**検知されず**（下記）|
|V5 Gate 1履歴 `-512:` → `-256:`|**検知**|
|V6 空間診断 `z_threshold` 4.0 → 4.1|**検知**|
|V7 `percentile` 既定 99.0 → 98.9|**検知**|

V4 は参照が600行であるため `range(0,600,2000)` と `range(0,600,1000)` がともに単一ブロックとなり、**変異自体が無効**である。この定数が生きていることを別途確認した。

```
n_ref=2500 → blocks_at_2000=2, blocks_at_1000=3, fingerprints_identical=false
```

すなわち定数は実効的で、著者の試験は参照長が足りないために到達していない。定数値そのものは §2.1 の逐行照合で凍結版と一致を確認済みであり、実際の乖離はない。**所見F2**として後述する。

### 2.3 既存試験による非回帰

PR #50 先端・Standard でローカル実行：

```
python -m pytest -q tests/gate2 tests/numerical_contract
376 passed, 2 skipped in 588.86s
```

GitHub CI（PR #50 先端）では `gate2-full`／`canonical-single-row`／`v52-streaming-regression`／`v521-f10-f11`／`phase2-context`／`phase2-embedded`／`causal-invariants`／`guards`／`mutation`／`acceptance`／`qualify (1..3)` のすべてが success である。

実Optimized適格ホスト2台（AMD EPYC 9V74、qualify ジョブ 148235897763／148235897264）で単行数値契約が Standard・Optimized とも 12 passed、かつ V5.2.3 の形式検証ハーネスの出力ダイジェストが PR #63 監査時の値と完全一致した。

```
Optimized cold 4 59b9d22f5ec9eb8b5816131f04dfe4276bab2fa1276c176710afc51df9ea8b14 8
Optimized warm 1 ca76c2e5bbd9f1b94126c3c3c2d9a0cd36af9a534af68cd523757b4a608626e8 9
Optimized warm 4 ca76c2e5bbd9f1b94126c3c3c2d9a0cd36af9a534af68cd523757b4a608626e8 9
Optimized warm 8 ca76c2e5bbd9f1b94126c3c3c2d9a0cd36af9a534af68cd523757b4a608626e8 9
```

新規2モジュールが存在しても、OpenMP数値不活性と冷間子プロセス復元の性質は正式凍結版と同一である。

## 3. Standard／実Optimized双方の公開API

`tests/public_api` を**どのCIワークフローも実行していない**ことを確認した（`git grep public_api -- .github` が空、`regression.yml` の7ジョブに該当なし）。実経路での独立確認ができないため、監査専用ワークフローを設置して実機を引いた。

|経路|ホスト|結果|
|---|---|---|
|Standard|ローカル Intel Xeon|**41 passed**|
|Standard|AMD EPYC 9V74（監査CI runner 1）|**41 passed**|
|**実Optimized**|AMD EPYC 9V74、Python 3.13.18、NumPy 2.5.5（監査CI runner 1）|**41 passed**|

同一ホストで併せて `tests/freeze_guards` 66 passed・3 skipped、修正済み legacy ガード 5 passed を確認した。経路測定は製品の `validation/optimized_gate1/wheel.py --probe` を使用し、Optimized 実選択時のみ Optimized 側を実行する条件付けとした（偽陽性の余地なし）。

著者の試験は各エンジン生成時に `engine.execution_info["path"] == os.environ["NSAD_GATE1_PATH"]` を主張し、隔離消費側は `("lambda3_detector.gate2._optimized_gate1" in sys.modules) == (route == "Optimized")` も主張する。経路を取り違えたまま通過する空虚化は構造的に防がれている。

## 4. wheel単独環境での前処理・エンジン同期復元

`tests/public_api/test_distribution.py` と `distribution_consumer.py` を読み、非空虚性を評価した。上記 41 件に含まれ、Standard・実Optimized の両経路で成功している。

担保されている性質：

- sdist を生成し、そこから wheel を構築する（両成果物を検査）。METADATA の必須依存が8件に厳密一致（`numpy`／`numba`／`scipy`／`scikit-learn`／`pandas`／`PyWavelets`／`joblib`／`threadpoolctl`）。wheel に `tests/`・`experiments/` が含まれないことを主張。
- 新規venvへ**wheelのみ**を導入し `pip check`。消費側は `python -I` で実行し、`lambda3_detector`・`context_conditioned_nsad` の `__file__` が `sys.prefix` 配下であることを主張（チェックアウトからの読み込みを排除）。
- QA import を `sys.meta_path` のフックで禁止し、pickle 読み出しも `tests`／`experiments`／`independent_verification` を拒否する `Unpickler` で検査する。
- 前処理状態とエンジン v3 チェックポイント（モデルあり／なしの2通り）を保存し、**別プロセス**で復元。復元後の出力・台帳・レコード・`flush()` を、中断しない連続参照と `encode()`（配列バイト列と float の16進表現）でビット比較する。
- 復元後に列順を置換した電文を投入し、モデル座標へ整列したうえで一致を要求する。カウンタリセット、非有限生値、時刻・ID跳躍を同一ストリームに含む。

私自身の独立実験でも、モデルなしv3の別プロセス相当復元を159分割すべてで検証した（§5）。

## 5. 通信途絶イベントの重複・欠落防止

著者の試験は分割点1点（97）での検証である。独立に全分割点と明示通知経路を検証した。

### 5.1 全分割点での保存則

160行のストリームに時刻ギャップ2箇所・ID ギャップ1箇所・カウンタリセット・非有限生値・非有限時刻を混在させ、分割点 1〜159 のすべてで「前処理状態の転送＋エンジンのチェックポイント保存・復元」を行い、同一チャンクスケジュールの無中断対照とビット比較した。

```json
{
  "preprocessing_events": 3, "engine_comm_loss_events": 3,
  "reasons": ["input_gap"], "event_frame_ids": [40, 89, 129],
  "duplicate_frame_ids": [], "injected_outages": 3,
  "splits_tested": 159,
  "output_mismatch_splits": [], "event_mismatch_splits": []
}
```

**159/159分割でビット完全一致。** 注入した途絶3件に対しイベント3件、重複フレームIDなし、全分割でイベント列が同一。

### 5.2 明示通知 `notify_comm_loss()` 経路

通知を分割点にまたがらせ、通知回数（1回／2回連続）と「装置時刻にもギャップが現れるか否か」を組み合わせて48ケースを測定した。

|性質|結果|
|---|---|
|途絶1件あたりの復旧イベント|**常に1件**（通知2回連続でも1件。重複しない）|
|通知で説明済みの途絶に対する余分な `input_gap`|**0件**（理由が `recovery_after_notification` になり二重計上しない）|
|エンジン層のイベント|装置時刻にギャップがある場合のみ1件、時刻連続なら0件|
|両層の対応|エンジンの `before_frame_id` が前処理の復旧イベントの `frame_id` と一致|
|出力・イベント列|全48ケースで無中断対照とビット一致|
|通知ペイロード|保存・復元を挟んでも同一|

**48ケース・失敗0件。** 受信側タイムアウト（装置時刻は連続）と装置側欠測（時刻にギャップ）は異なる事実であり、両層が別個に報告して二重計上しないことを確認した。欠落も重複もない。

## 6. ガード修正が既存ファイルの保護能力を弱めていないこと

修正は、旧 `git diff` 比較を既存ヘルパ `_baseline_diff.survey` へ置換し、`modified`／`missing` のみを違反とする（`added` は違反としない）ものである。到達範囲を旧ガードと**同一の変異集合**で直接測定した。

PR #50 のツリー上では旧ガードが未変異でも失敗する（追加2モジュールを差分として拒否）ため対照にならない。そこで両ガードを `origin/main` のクリーンツリーに置いて比較した。

|変異|旧ガード|新ガード|判定|
|---|---|---|---|
|未変異|PASS|PASS|同等|
|既存 `lambda3_detector/**.py` を改変|**FAIL**|**FAIL**|**同等**|
|既存 `lambda3_detector/**.py` を削除|**FAIL**|**FAIL**|**同等**|
|既存 `.py` をリネーム|**FAIL**|**FAIL**|**同等**|
|追跡下 `phase2_embedded/**.py` を改変|**FAIL**|**FAIL**|**同等**|
|追跡下 `phase2_embedded/**.py` を削除|**FAIL**|**FAIL**|**同等**|
|除外対象 `streaming_engine.py` のトップレベル定義を改変|**FAIL**|**FAIL**|**同等**（AST比較が担保）|
|除外対象の先頭にコメント追加のみ|PASS|PASS|同等（AST不変）|
|`lambda3_detector/README.md`（非.py）を改変|PASS|PASS|同等|
|新規 `.py` を追加（git add 済み）|FAIL|**PASS**|意図した変更|
|既存 `.py` のファイルモード変更（chmod +x）|**FAIL**|**PASS**|**唯一の到達範囲低下**|

**改変・削除・リネームの検知能力は完全に同等である。** 低下は「既存 `.py` のファイルモード変更」1点のみで、数学的意味を持たない（**所見F3**）。

追加を許容する点は3つのガードで補償されている。

1. `test_additions_under_a_frozen_prefix_are_reported` — 追加は `.py` に限られ、`added_modules` として記録される（黙って通らない）。
2. `test_frozen_tree_rejects_a_shadowing_addition` — 追加モジュールが凍結モジュールの import 名を奪うことを禁止する。
3. `test_every_package_init_on_the_frozen_path_is_byte_frozen` — 凍結経路の全 `__init__.py` をバイト凍結する。追加モジュールが凍結挙動を変えうる唯一の経路は import されることであり、`__init__.py` が凍結されている限りパッケージ公開面へ入り込めない。

PR #50 は `__init__.py` を変更していない（§1）ため、この論証は実際に成立している。

突然変異検知における寄与も不変である。統合状態での M1〜M8 の検知者集合に、修正済み `legacy_frozen_core` は M1・M2・M3・M4・M5・M7 で引き続き名を連ねる（PR #63 監査時と同一）。

## 7. #65と#50の統合状態

`origin/pr50head` に `5ecb0ee`（#65）を併合した（**競合なし**、ortストラテジで3ファイル）。

|検査|結果|
|---|---|
|`tests/freeze_guards`|**66 passed, 3 skipped**|
|タグ不動性関連（`pinned_tags`／`v523`／`ordered`）|**5 passed**|
|突然変異 M1〜M8|**8/8検知**。未変異ツリーで5ガード緑、事前失敗0|
|実Optimizedホスト上での同検査|`tests/freeze_guards` 66 passed・3 skipped、修正済み legacy ガード 5 passed|

```
OK  M1  detected_by=freeze_guards,legacy_frozen_core,v52_digest_pin,v521_digest_pin
OK  M2  detected_by=freeze_guards,legacy_frozen_core,v52_digest_pin,v521_digest_pin
OK  M3  detected_by=freeze_guards,legacy_frozen_core,v52_digest_pin,v521_digest_pin
OK  M4  detected_by=freeze_guards,legacy_frozen_core,legacy_p1b_baseline,v52_digest_pin,v521_digest_pin
OK  M5  detected_by=freeze_guards,legacy_frozen_core,legacy_p1b_baseline
OK  M6  detected_by=freeze_guards
OK  M7  detected_by=freeze_guards,legacy_frozen_core,legacy_p1b_baseline,v52_digest_pin,v521_digest_pin
OK  M8  detected_by=freeze_guards
guards already failing: []
mutations: 8  failed: 0
```

**統合状態でも正式タグ不動性ガードとM1〜M8はともに有効である。**

## 8. 所見（いずれも非阻害）

### F1　`tests/public_api` がCIに存在しない

新規の製品向けモジュール2件とその受入試験41件（wheel構築・隔離別プロセス復元を含む）を実行するCIジョブがない。回帰が自動検知されず、実Optimizedでの結果も再現手段がない。本監査では専用ワークフローを設置して実機で確認したが、それは監査ブランチ上の資産であり製品のCIではない。**`regression.yml` のマトリクスに `python -m pytest tests/public_api -q` を追加することを推奨する。** 実Optimizedでの実行は Gate 1 適格性ワークフロー側に条件付きで置くのが自然である。

### F2　非回帰試験の参照長がCUSUMブロック定数に到達していない

参照600行では `2000` と `1000` が同一の単一ブロックとなり、定数の差異が検知されない（§2.2 V4）。定数が実効的であることは2500行で確認済み（指紋が相違）。**参照2000行超のケースを1件追加することを推奨する。** 定数値自体は凍結版と一致しており、現時点で乖離はない。

### F3　ファイルモード変更が検知対象外になった

既存の凍結 `.py` に対する `chmod` は、比較したガード群のいずれも検知しない（§6）。数学的影響はないが、旧ガードにはあった性質である。`survey` が内容ダイジェストのみを比較することに由来する。

### F4　非有限時刻の行に付くイベントが厳格JSONで表現できない

ID ギャップが非有限時刻の行で成立すると、イベントの `timestamp` が `nan` になる。再現：

```
event: {'status': 'COMM_LOSS_GAP', 'frame_id': 9, 'timestamp': nan,
        'previous_frame_id': 0, 'previous_timestamp': 0.0,
        'reason': 'input_gap', 'source': 'rate_preprocessor'}
json.dumps(event, allow_nan=False) -> ValueError: Out of range float values are not JSON compliant: nan
```

docstring はイベントを「エンジン投入前に永続化せよ」と指示しており、厳格JSONのイベントシンクでは書き込みが失敗しうる。`previous_timestamp` に最終有効時刻が入っているため情報は失われないが、`None` 等での表現を検討する余地がある。

なお、イベントは**無効化された行ごと**に発行される（途絶ごとではない）。ひとつの途絶に非有限時刻の行が続く場合、連続する2行に対し2件のイベントが出る。これは同一事実の重複ではなく、各行が実際に無効化された記録である。欠落はない。

## 9. 判定

|#|条件|結果|
|---|---|---|
|既定|P1-B受入（公開API・配布・復元）|充足。Standard・実Optimizedとも41 passed|
|1|正式凍結版からの参照・校正・数学的非回帰|充足。製品実装のバイト変更0件、演算構成は正式タグの凍結ビルダーと逐行一致、非回帰試験の非空虚性を変異6件で確認、`tests/gate2`＋`tests/numerical_contract` 376 passed|
|2|Standard／実Optimized双方の公開API|充足。実 AMD EPYC 9V74／NumPy 2.5.5 上で41 passed（監査専用CIで実機を確保）|
|3|wheel単独環境での前処理・エンジン同期復元|充足。両経路で成功。隔離はQA import禁止・pickle許可リスト・`sys.prefix` 検査で担保|
|4|通信途絶イベントの重複・欠落防止|充足。159分割ビット一致＋通知48ケース、途絶1件あたり復旧イベント1件、重複0・欠落0|
|5|ガード修正が既存ファイル保護を弱めていないこと|充足。改変・削除・リネーム・phase2・除外対象AST比較のすべてで旧ガードと同等。低下はファイルモードのみ、追加許容は3ガードで補償|
|6|#65+#50統合でのタグ不動性とM1〜M8|充足。66 passed・3 skipped、タグ関連5 passed、M1〜M8 8/8（実Optimizedホストでも確認）|

### **GO**

PR #50 は正式凍結版の製品バイトを一切変更せず、凍結された演算をそのまま呼び出す公開構築APIを追加している。参照・校正の数学的同一性は正式タグのコードを独立ロードした比較で確認され、その比較が空虚でないことも変異試験で確認した。通信途絶イベントの保存則、wheel単独環境での別プロセス同期復元、両経路の公開APIは実機で成立する。凍結ガードの修正は追加モジュールを受け入れるための最小限であり、既存ファイルの保護能力はファイルモードを除いて同等、追加の許容は3つの補償ガードで閉じている。

所見F1〜F4はいずれも承認を妨げない。F1（CI未収録）は次PRでの対応を推奨する。

**マージは所有者の判断に委ねる。本監査では実施しない。既知のソルバー予算問題は対象外として一切変更していない。**

## 10. 本監査で実施しなかったこと

- 製品コードの変更・試験条件の緩和：なし。
- mainへのマージ：禁止事項。未実施。
- 既知のソルバー予算問題（`test_stage3_solver_budget`）：依頼により対象外。閾値・ソルバー設定・試験条件を変更していない。
- ローカルでのOptimized経路の偽装：行わない（CPU名を含む適格条件の偽装は製品挙動の偽装にあたる）。実経路は監査専用CIで実機を確保した。
