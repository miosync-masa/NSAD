# NSAD 通信途絶処理パッチ 独立最終品質保証報告

本報告は Carbon による実装・試験から独立した品質保証である。既存試験の追認ではなく、
独立に記述したハーネスによる反例試験・突然変異試験・旧実装との差分比較の実測結果を記す。
**監査中に製品コード・既定値・守衛テスト・凍結タグはいずれも変更していない。**

---

## 0. 監査対象の固定と総合判定

### 0.1 監査対象（監査開始時に固定）

| 項目 | 値 |
|---|---|
| Repository | `miosync-masa/NSAD` |
| 監査対象（最新 main のフル SHA） | `ae1edc16d8b7238677fcf6f7ea28aaeb8de83288` |
| パッチ実装コミット | `cbbd2000f0d3c0d3ca80ea41d14b496f061e14b5` |
| パッチの PR | #46（`fix/comm-loss-gap-before-nonfinite`、マージコミット `d0ee62b`、`merged_at` 2026-12-08T16:36:40Z） |
| 比較基準（旧実装） | `e5015a8`（PR #46 直前の main） |
| 凍結タグ | `v5.2.1` → 注釈タグ `ede4d020fb44c54fc92c55c5d9cb0cb496b5226e` → commit `24d47b395d2add8e4791f4c248a885f44d0684e7` |

PR #46 は単一コミット `cbbd200` のみで構成され、変更ファイルは 8 件（製品コード 2 件、試験・fixture 6 件）である。

### 0.2 最終判定：**CONDITIONAL GO**

**パッチ自体に欠陥は見つからなかった。** 独立反例試験 83 件、数学的非回帰 42 件、仕様整合 11 件がすべて合格し、
通信途絶イベント以外の数学的出力は旧実装と **ビット完全一致**、別プロセスでのチェックポイント復元も **ビット完全一致** である。

一方、**V5.2.2 として凍結するための保護機構に 3 件の欠落**がある。パッチは `context_conditioned_nsad/engine.py` も
変更しているが、同ファイルを守るガードは存在せず（F2）、凍結ガードの 1 本は正規リポジトリで常に失敗する
死んだガードであり（F1）、真の `v5.2.1` ダイジェストはどのテストからもアサートされていない（F3）。
凍結とは「このバイト列を今後変えない」という保証であり、その保証機構が対象の一部を覆っていない状態で
正式凍結を承認することはできない。したがって **CONDITIONAL GO** とし、残存条件を §9.2 に明記する。

### 0.3 支持された事項（実測）

| # | 事項 | 根拠 |
|---|---|---|
| P1 | 凍結タグ `v5.2.1` は不動 | §2.1 |
| P2 | タグ時点の凍結 Python モジュール 79 本のうち変更は `streaming_engine.py` のみ、消失なし | §2.2 |
| P3 | `streaming_engine.py` 内の変更は `NSADStreamingEngine.process_chunk` **1メソッドのみ**（AST 全定義比較） | §2.3 |
| P4 | Gate 1 観測器・Gate 2・CUSUM・EWMA・Scout・空間モーメント診断・閾値校正・正常参照・累積逸脱台帳・エピソード判定の全ファイルが `v5.2.1` とバイト同一 | §2.4 |
| P5 | 通信途絶処理の独立反例試験 G01〜G12、全 83 件合格。イベント消失・二重発火・NaN の正常計上・無効入力によるウォーターマーク前進はいずれも観測されず | §3 |
| P6 | 6 種のチャンク分割すべてで離散出力・イベント列・運用カウンタがビット同一 | §4.1 |
| P7 | 途絶直前および NaN 復旧行直後のチェックポイントを**別プロセス**で復元し、無中断実行とビット完全一致（4 箇所すべて） | §4.2 |
| P8 | 途絶・NaN を含まない系列では旧実装と**完全に同一**（イベント 0→0、全出力ビット一致） | §5 |
| P9 | 途絶・NaN を含む系列では通信途絶イベントのみ **2 → 4** に増加し、それ以外の全数学出力がビット完全一致（core/phase2 × K=1/auto の 4 腕すべて） | §5 |
| P10 | 既存試験 491 件合格（V5.2 回帰 17、V5.2.1 F10/F11 43、Gate 2 全 366、Phase 2 文脈 28、Phase 2 embedded 16、独立因果不変性 21） | §6 |
| P11 | 仕様の 6 運用規約すべてについて、実装済み機能と導入側責任の区分を実測で確定 | §7 |

### 0.4 発見事項（すべて維持。監査中に修正は行っていない）

| # | 重大度 | 内容 | 節 |
|---|---|---|---|
| F1 | 重要 | **P1b 凍結ガードは正規リポジトリで常に失敗する死んだガード。** パッチが同ガードに追加した除外指定は到達せず無効 | §2.5・§6 |
| F2 | 重要 | **`context_conditioned_nsad/engine.py` を守るガードが存在しない。** 同ファイル `process_chunk` への意図的改変は生きたガード 3 本すべてに検知されなかった | §2.6 |
| F3 | 中 | **真の `v5.2.1` ダイジェストはどのテストもアサートしていない。** `assert_v521_pinned` は現在パッチ後のバイトを「V5.2.1」として証明している | §2.5 |
| F4 | 中（運用） | **1 つの物理途絶が 2 件として計上される。** `notify_comm_loss` はウォーターマークを進めないため、NaN 復旧では旧 1 件 → 新 2 件。エンジン側に重複排除手段はない | §3.12・§5.3 |
| F5 | 軽 | `op_counts['COMM_LOSS_GAP']` はフレーム分割ではなくイベント計数で、`op_counts` の総和はフレーム数にならない。パッチにより 1 行が 2 カテゴリに同時計上される場合が増える | §3.13 |
| F6 | 軽（既存） | `phase2_embedded/tests/test_core.py` は `PYTHONPATH` 指定なしで収集エラー（パッチ前後で同一） | §6 |
| F7 | 観察 | Phase 2 エンジンには `notify_comm_loss` / チェックポイント / `operational_summary` / `step_frame` が存在しない（仕様も未実装と明記） | §4.3・§7 |

F1・F3・F6 はパッチ前（`e5015a8`）でも同一に再現する**既存**事象であり、パッチが原因ではない。
F2 はパッチが `engine.py` を変更対象に加えたことで新たに意味を持つ欠落である。

---

## 1. 独立性と範囲

独立ハーネスは `independent_verification/comm_loss/` に新規記述した。`tests/` 配下、
`context_conditioned_nsad/experiments/` 配下、およびコミット済み fixture を**一切 import していない**。
被検対象は `lambda3_detector.gate2.streaming_engine` と `context_conditioned_nsad.engine` の公開面のみである。

期待値は Carbon のテストからではなく、`NSADStreamingEngine` クラス自身の運用契約 docstring
（非有限／次元不一致 → `UNOBSERVABLE_MISSING_VALUE`、時刻差または ID 欠番 → `COMM_LOSS_GAP`、
重複 → `REJECTED_DUPLICATE_INPUT`、逆順 → `REJECTED_OUT_OF_ORDER`、参照不足 → `REFERENCE_INSUFFICIENT_HOLD`、
「**いかなる観測不能・保留状態も正常判定に変換しない**」）および製品技術仕様書から導出した。

全試験は `expected_sampling_interval = 10.0`、`comm_loss_gap_multiplier = 3.5`
（したがって閾値 **35.0 秒**、ID 欠番は `id_gap > 4` で発火）、4 チャネル、`random_state = 0` で実施した。

---

## 2. 変更境界の監査

成果物：`results/independent_verification/comm_loss_boundary_audit.json`（検査 37 件、不合格 2 件＝ F2・F3）。

### 2.1 凍結タグの不変性

`v5.2.1` は注釈タグ `ede4d02` であり、`v5.2.1^{commit}` は `24d47b395d2add8e4791f4c248a885f44d0684e7`。
依頼文の凍結コミットと一致し、**タグは動いていない**。

### 2.2 凍結ツリーのバイト同一性

`v5.2.1` 時点の `lambda3_detector/` と `phase2_embedded/` に含まれる Python モジュール **79 本**について
SHA256 を独立に再計算した。

| 項目 | 結果 |
|---|---|
| 変更されたモジュール | `lambda3_detector/gate2/streaming_engine.py` **1 本のみ** |
| 消失したモジュール | **なし** |
| `streaming_engine.py` ダイジェスト（`v5.2.1`） | `bb128468f909ccb8` |
| `streaming_engine.py` ダイジェスト（現 main） | `43c954344de063f6` |

### 2.3 変更の AST 上の範囲

`v5.2.1` 版と現 main 版の `streaming_engine.py` を独自に AST 解析し、最上位定義とクラスメソッドの
ソース区間を逐語比較した。

* 最上位定義の集合は不変（追加・削除・改名なし）。
* 逐語差分のある最上位定義は **`NSADStreamingEngine` のみ**。
* `NSADStreamingEngine` 内で逐語差分のあるメソッドは **`process_chunk` のみ**。
* `StatefulGate1Engine` / `StatefulTwoStageCUSUM` / `StatefulEpisodeLifecycleManager` /
  `StreamingEngineChunkResult` / `StreamingObserverChunkResult` / `RetrospectiveSpanUpdate` /
  `_SerializedGate1Model` / `CheckpointIdentityError` はいずれも**バイト同一**。

実装変更の実体は、`COMM_LOSS_GAP` 判定を非有限／次元不一致分岐の**前**へ移し、ウォーターマーク更新
（`_last_frame_id` / `_last_timestamp`）を `UNOBSERVABLE_MISSING_VALUE` 分岐より前へ移したことに限られる
（core 8 insertions / 9 deletions、Phase 2 8 insertions / 7 deletions）。

### 2.4 名前付き数学コンポーネントの同一性

| コンポーネント | ファイル数 | 結果 |
|---|---|---|
| Gate 1 観測器（`lambda3_detector/scorers`） | 11 | バイト同一 |
| Gate 1 ストリーミング観測器（`lambda3_detector/streaming`） | 10 | バイト同一 |
| Gate 1 レジームモデル・閾値校正（`lambda3_detector/regime`） | 3 | バイト同一 |
| Gate 2 直交 CUSUM / EWMA / Scout（`gate2/ortho_cusum.py`） | 1 | バイト同一 |
| Gate 2 combined / arms / quadrants / power / direct structural | 5 | バイト同一 |
| 空間モーメント診断（`gate2/spatial_moment.py`） | 1 | バイト同一 |
| 正常参照ヘルス（`gate2/reference_health.py`） | 1 | バイト同一 |
| エピソード判定（`gate2/episode_triage.py`） | 1 | バイト同一 |
| コア数値（`core` / `analysis`） | 15 | バイト同一 |
| Phase 2 embedded（`phase2_embedded/phase2`） | 8 | バイト同一 |

累積逸脱台帳（`frozen_cumulative_ledger`）は `StatefulTwoStageCUSUM` が保持し、同クラスは §2.3 のとおり
バイト同一である。EWMA と Scout を含むファイルも上表の確認済みファイル内にのみ存在する。

### 2.5 特別監査：凍結ガードと fixture

パッチが変更した 4 ファイルについて、何が弱くなり、何が残ったかを個別に確認した。

| ファイル | パッチによる変更 | 監査結果 |
|---|---|---|
| `context_conditioned_nsad/tests/test_stage0_causal_schema.py` | 第1判定から `streaming_engine.py` を除外し、AST 比較で `NSADStreamingEngine.process_chunk` のみ本文相違を許容。第2判定から `lambda3_detector` を外し `results/independent_verification` を除外 | `process_chunk` の改変を**検知しなくなった**（§2.6 M3）。それ以外の改変は従来どおり検知 |
| `context_conditioned_nsad/tests/test_p1b_tag_swap.py` | 比較対象から `streaming_engine.py` を除外（1 行追加） | **この追加行は無効。** ガードは先頭の `git rev-parse exp/carbon-context-conditioned-nsad` で終了コード 128 となり、除外指定に到達しない。`origin` に同ブランチは存在せず（`exp/carbon-v4/v5/v5.1/v5.2-frozen` のみ）、パッチ前 `e5015a8` でも同一に失敗する → **F1** |
| `tests/gate2/experiments/_v52_fixture.py` | `PINNED['...streaming_engine.py']` を `bb128468f909ccb8` → `43c954344de063f6` に更新し、旧値を `V521_FROZEN_STREAMING_DIGEST` として保持 | ピンは**全ファイルの SHA256** なので、`process_chunk` 内部の追加改変も検知する（§2.6 M3）。保護は失われておらず移動した |
| `tests/gate2/experiments/_v521_fixture.py` | `V521_STREAMING_DIGEST` を同様に更新し、旧値を `V521_FROZEN_STREAMING_DIGEST` として保持 | 同上 |

**F3**：旧値 `bb128468f909ccb8` は両 fixture に定数として残るが、**どのテストもこれをアサートしていない**
（独立に全 `*.py` を走査して確認）。`assert_v521_pinned()` の docstring は「バイトが pinned bytes でなければ
V5.2.1 と呼ばない」と述べるが、現在 pinned されているのはパッチ後のバイトであり、
**この関数は現在パッチ後のファイルを「V5.2.1」として証明している**。来歴の追跡性が失われている。

### 2.6 既存ガードとは独立した突然変異試験

使い捨ての git worktree（スクラッチ領域）を作り、意図的な 1 箇所改変を注入して各ガードの検知能力を測った。
**監査対象のチェックアウトは一切変更していない。** 生きたガード（未改変状態で緑）は 3 本：
`frozen_core_guard`（`test_stage0_causal_schema.py`）、`v52_digest_pin`（`assert_pinned()`）、
`v521_digest_pin`（`assert_v521_pinned()`）。P1b ガードは F1 により未改変状態で既に赤なので検知能力の
評価対象から除外した。

| ID | 注入した改変 | 検知したガード | 検知しなかったガード |
|---|---|---|---|
| M1 | `StatefulGate1Engine` 内の数値定数（`ll_clean_iqr` の `1e-12` → `1e-11`） | 3 本すべて | — |
| M2 | `NSADStreamingEngine.operational_summary`（`round(..., 6)` → `5`）＝ `process_chunk` 以外のメソッド | 3 本すべて | — |
| M3 | 除外された `NSADStreamingEngine.process_chunk` 内の途絶判定（`>` → `>=`） | `v52_digest_pin`・`v521_digest_pin` | **`frozen_core_guard`** |
| M4 | 別の凍結 Gate 2 モジュール（`ortho_cusum.py` の `subslack_k` 0.25 → 0.30） | 3 本すべて | — |
| M5 | `phase2_embedded/phase2/baseline.py` の `SCALE_FLOOR_RATIO` 0.05 → 0.06 | `frozen_core_guard` | ダイジェストピン 2 本（対象外） |
| M6 | `context_conditioned_nsad/engine.py` の `ContextConditionedNSADEngine.process_chunk` 内の途絶判定（`>` → `>=`） | **なし** | 3 本すべて |

**結論**：意図的に数学クラスや観測器を変更した場合は従来どおり検知される（M1・M2・M4・M5）。
`process_chunk` 内部の改変も全ファイルダイジェストピン 2 本が依然として捕捉する（M3）ため、
`streaming_engine.py` の保護は**実質的には弱体化していない**（検知主体が AST ガードからダイジェストピンへ移った）。
ただし **F2**：`context_conditioned_nsad/engine.py` はパッチの変更対象であるにもかかわらず、
バイトピンも AST ガードも存在せず、**意図的改変がどのガードにも検知されない**。

---

## 3. 通信途絶処理の独立反例試験（G01〜G12）

成果物：`results/independent_verification/comm_loss_g_tests.json`（検査 **83 件、不合格 0 件**）。
G01〜G08・G11 は `NSADStreamingEngine` と `ContextConditionedNSADEngine` の**双方**で実施。

| ID | 条件 | 結果 |
|---|---|---|
| G01 | `0s → 100s（NaN）→ 110s（有限値）` | 両エンジンでイベント **1 件**、`gap_duration = 100.0`、帰属は NaN 復旧行（`before_frame_id = 1`）。NaN 行は `UNOBSERVABLE_MISSING_VALUE` で `observable_mask = False`・`normal_confirmed_mask = False`。復旧後の有限行は観測可能 |
| G02 | 復旧後に NaN・NaN・Inf が連続 | 1 つの途絶に対しイベント **1 件のみ**（行ごとの重複発火なし）。3 行すべて `UNOBSERVABLE`、いずれも正常確認されず。ウォーターマークは最後の受理行（130.0）へ前進 |
| G03 | 時刻差のみで成立（ID 連続） | イベント 1 件、`dropped_frames_estimate ≥ 1` |
| G04 | ID 欠番のみで成立（`dt = 10 ≤ 35`） | イベント 1 件、`dropped_frames_estimate = 4`（`id_gap − 1`） |
| G05 | 時刻差と ID 欠番が同時成立 | イベント **1 件**（二重計上なし） |
| G06 | 非有限タイムスタンプ（NaN・Inf） | 両行 `UNOBSERVABLE`、イベント **0 件**、ウォーターマークは**前進しない**（最終 20.0 / ID 3） |
| G07 | 重複 ID・重複時刻・逆順 | それぞれ `REJECTED_DUPLICATE_INPUT` / `REJECTED_DUPLICATE_INPUT` / `REJECTED_OUT_OF_ORDER`。いずれも観測不可・正常確認なし・**ウォーターマーク不前進**（ID 2 / 20.0）・イベント 0 件 |
| G08 | 閾値の直前・一致・直後（34.9 / 35.0 / 35.1） | 0 / 0 / 1 件。判定は厳密不等号 `dt > threshold` であり、**一致では発火しない**ことを確認 |
| G09 | 参照不足 HOLD と途絶の混在 | 退化参照で `reference_sufficient = False`。**参照保留中でも途絶イベントは記録される**（1 件）。有限行は `REFERENCE_INSUFFICIENT_HOLD` で観測不可、正常確認は 1 行もなし。NaN 行は HOLD ではなく `UNOBSERVABLE` のまま。なお Phase 2 は同じ退化参照に対しバンドル当てはめ自体が `ValueError` で拒否する |
| G10 | 指令タグ切替と途絶の同時発生（Phase 2） | イベント 1 件、切替行は `UNOBSERVABLE`・正常確認なし、`n_context_switches = 1`（切替も二重計上なし） |
| G11 | 独立した途絶の連続発生（3 回） | イベント **3 件**、帰属行 1 / 3 / 5 の順、`gap_duration = 100 / 290 / 490`、`n_comm_loss_events = 3` |
| G12 | 明示的途絶通知と復旧時イベントの関係（`notify_comm_loss` を持つ core のみ） | §3.12 参照。Phase 2 に同 API は存在しない（**F7**） |

### 3.12 G12 の結果と F4

`notify_comm_loss(100.0)` は `op_counts['COMM_LOSS_GAP']` と `n_comm_loss_events` を増やすが、
`_last_timestamp` / `_last_frame_id` を**進めない**。このため直後の復旧行が再び途絶条件を満たし、
1 つの物理途絶が 2 件として計上される。

| 復旧行 | 明示通知 | 復旧行由来 | 合計（現 main） | 合計（旧実装 `e5015a8`） |
|---|---|---|---|---|
| 有限値 | 1 | 1 | **2** | **2**（変化なし） |
| 非有限（NaN） | 1 | 1 | **2** | **1** |

返り値は `is_observable = False`・`normal_confirmed = False` を明示しており、正常判定の捏造はない。
二重計上は `notify_comm_loss` の既存設計に由来し、有限復旧では**パッチ前から存在**していた。
パッチは NaN 復旧をこれと同じ挙動に揃えた結果、二重計上の発生範囲を広げている。
製品技術仕様書は「明示イベントと復旧時イベントが同じ物理途絶を指しうるので、イベント数をそのまま
事故件数としない」と既に規定しており（§7 S2）、**仕様と実装は矛盾していない**。ただしエンジン側に
重複排除手段はなく、相関のための ID も返されないため、導入側の実装責任として残る → **F4**。

### 3.13 観測母数の意味（F5）

`COMM_LOSS_GAP` は行のラベルではなく運用イベントであり、`statuses[i]` には現れない。
したがって `sum(op_counts.values())` は処理フレーム数に一致しない。パッチ後は NaN 復旧行が
`COMM_LOSS_GAP` と `UNOBSERVABLE_MISSING_VALUE` の双方に計上されるため、この非分割性に触れる行が増える。
仕様はこの区別を明記しているが（「行の観測ラベルとは別の運用イベント」）、`op_counts` が
フレーム計数とイベント計数を同一辞書に同居させている構造自体は誤用を招きやすい → **F5**。
なお `observable_mask` の母数（`frames_in_period`）と `observable_frames` は本パッチで変化しない（§5）。

---

## 4. 分割・復元不変性

成果物：`results/independent_verification/comm_loss_split_restore.json`。

試験系列は 1,200 フレームの混合ストリームで、**同一行に途絶ジャンプと非有限特徴量を併せ持つ行**
（インデックス 200・800）、有限復旧の途絶（400・1000）、復旧後の連続 NaN 行（401・402）、
非有限タイムスタンプ（600）、重複 ID（601）、逆順（602）、指令タグ切替（150 フレーム周期）、
および 900 フレーム目以降の持続逸脱を含む。この系列で全 4 腕がエピソード・ライフサイクル判定・
通知・過去再解析をいずれも実際に発火する（例：Phase 2 K=1 でエピソード 8 件・通知 7 件・
過去再解析更新 38 件・Gate 2 発火 339 件）。

### 4.1 チャンク分割不変性

| 分割 | 離散出力 | イベント列 | 運用カウンタ | 連続値ビット一致率 | 最大 ULP 差 |
|---|---|---|---|---|---|
| 一括（基準） | — | — | — | — | — |
| 1 フレーム単位（core） | 一致 | 一致 | 一致 | 0.984808 | 4 |
| 固定 64（core） | 一致 | 一致 | 一致 | 1.000000 | 0 |
| 固定 7（core） | 一致 | 一致 | 一致 | 1.000000 | 0 |
| 不規則（core） | 一致 | 一致 | 一致 | 0.999872 | 2 |
| 境界切り（core）※ | 一致 | 一致 | 一致 | 1.000000 | 0 |
| 1 フレーム単位（Phase 2） | 一致 | 一致 | 一致 | 0.991795 | 2 |
| 固定 64 / 固定 7 / 不規則 / 境界切り（Phase 2） | 一致 | 一致 | 一致 | 1.000000 | 0 |

※ 境界切りは途絶直前および NaN 復旧行直後（200 / 201 / 202 / 400 / 401 / 403 / 800 / 801 / 802 / 1000）に
チャンク境界を置いた分割である。

離散出力（`operational_status`・`observable_mask`・`hold_mask`・`normal_confirmed_mask`・Gate 1 二値・
未知マスク・レジーム・状態・Gate 2 発火各種・安定レジーム・支配センサ・符号・エピソードマスク）、
通信途絶イベント列、エピソード／通知／過去再解析の全リスト、および運用カウンタは、
**全分割でビット同一**である。

残差は `gate1_severity_margin` 等の浮動小数点加算順序差（最大相対 5.073e-16、最大 4 ULP）に限られる。
同一試験をパッチ前 `e5015a8` の worktree で実行したところ、**全分割で ULP 値・相対差が完全に一致**した
（`chunking_float_noise_is_pre_existing.all_figures_identical_across_trees = true`）。
したがってこの残差はベクトル化実装と逐次実装の既存性質であり、**パッチは導入も悪化もさせていない**。

### 4.2 凍結コアのチェックポイント復元（別プロセス）

途絶直前と NaN 復旧行直後の 4 箇所でチェックポイントを保存し、**別の Python プロセス**で
`NSADStreamingEngine.load_checkpoint` により復元して残りを処理し、無中断実行と比較した。

| 切断位置 | フレーム | 復元 | 無中断実行との一致 |
|---|---|---|---|
| 途絶直前 | 200 | 成功 | **ビット完全一致**（連続値含む、差分なし） |
| NaN 復旧行直後 | 202 | 成功 | **ビット完全一致** |
| 第2途絶直前 | 800 | 成功 | **ビット完全一致** |
| 第2 NaN 行直後 | 802 | 成功 | **ビット完全一致** |

`get_state_dict()` が `last_frame_id` / `last_timestamp` / `auto_seq_counter` / `op_counts` /
`n_comm_loss_events` を含むことを独立に確認した。途絶またぎの復元でウォーターマークも
イベント計数も失われない。

### 4.3 Phase 2 の復旧契約（未提供機能は試験済みとして扱わない）

`ContextConditionedNSADEngine` の公開面は `process_chunk` / `flush` / `dynamic_state_memory_bytes` /
`RETRO_MATURATION_LAG` のみである。以下はいずれも**存在しない**ことを実測で確認した：
`save_checkpoint`・`load_checkpoint`・`get_state_dict`・`load_state_dict`・`notify_comm_loss`・
`step_frame`・`operational_summary`（**F7**）。したがってチェックポイント復元は Phase 2 については
**未実施ではなく実施不能**であり、試験済みとして扱わない。

現行実装が提供する復旧契約の範囲で確認した結果：

* **方式A（完全リプレイ）**：新規エンジンに同一入力を全件再生すると、累積逸脱台帳を含め
  **ビット完全一致**で再現する（分割を変えても一致）。
* **方式B（部分リプレイ）**：先頭 202 フレームを飛ばして再生すると、`frozen_cumulative_ledger` は
  完全実行の対応区間と**一致しない**。すなわち透過的継続ではなく新規エポックであり、仕様の規定どおりである。

---

## 5. 数学的非回帰（旧実装との比較）

成果物：`results/independent_verification/comm_loss_nonregression.json`（検査 **42 件、不合格 0 件**）。

同一の正常参照（`random_state = 0`、900 フレーム、2 タグ）・同一設定・同一入力を、
`e5015a8`（旧）と `ae1edc1`（新）の 2 つの worktree で実行し、全観測フィールドを比較した。
意図された差分面を `comm_loss_events`・`n_comm_loss_events`・`op_counts['COMM_LOSS_GAP']` と定義し、
それ以外は**ビット完全一致**を要求した。

### 5.1 有限入力のみの系列（途絶・NaN・プロトコル違反なし、1,200 フレーム）

| 腕 | 通信途絶イベント | それ以外の全出力 |
|---|---|---|
| core K=1 | 0 → 0 | **完全一致**（離散・連続・イベント列・カウンタ・`operational_summary`） |
| core K='auto' | 0 → 0 | **完全一致** |
| Phase 2 K=1 | 0 → 0 | **完全一致** |
| Phase 2 K='auto' | 0 → 0 | **完全一致** |

**途絶も欠損もない系列では、パッチは完全に無作用である。**

### 5.2 途絶・NaN を含む系列（1,200 フレーム、§4 の混合ストリーム）

| 腕 | 通信途絶イベント | 離散出力 | 連続値 | エピソード／通知／過去再解析 | カウンタ（途絶系を除く） |
|---|---|---|---|---|---|
| core K=1 | **2 → 4** | 一致 | ビット一致率 1.0 | 一致 | 一致 |
| core K='auto' | **2 → 4** | 一致 | 1.0 | 一致 | 一致 |
| Phase 2 K=1 | **2 → 4** | 一致 | 1.0 | 一致 | 一致 |
| Phase 2 K='auto' | **2 → 4** | 一致 | 1.0 | 一致 | 一致 |

旧実装では、復旧行自身が非有限である 2 つの途絶（インデックス 200・800）が**完全に記録されず**、
有限復旧の 2 つ（400・1000）のみが記録されていた。パッチ後は 4 つすべてが記録される。
これがパッチの意図した効果であり、**それ以外の数学的出力・運用状態は 1 ビットも変化していない**。
`operational_summary` も通信途絶フィールド以外に差分がない。

### 5.3 明示的途絶通知を含む場合

| 復旧行 | 合計イベント（旧 → 新） | フレーム状態（旧 → 新） |
|---|---|---|
| 有限値 | 2 → 2 | `['OBSERVED_NORMAL', 'OBSERVED_NORMAL']` → 同一 |
| 非有限 | **1 → 2** | `['UNOBSERVABLE_MISSING_VALUE', 'OBSERVED_NORMAL']` → 同一 |

フレーム状態はいずれも不変である。差は計数のみ（**F4**）。

### 5.4 差分の分離（要求事項への回答）

* **意図された差分**：`comm_loss_events` の件数と内容、`n_comm_loss_events`、`op_counts['COMM_LOSS_GAP']`。
  有限復旧では不変、非有限復旧では 0 → 1 件増（明示通知併用時は 1 → 2 件）。
* **予期しない差分**：**0 件**。4 腕 × 2 系列 = 8 通りすべてで、離散・連続・イベント列・カウンタ・
  サマリに差分は検出されなかった。

---

## 6. 既存検証の再実行

成果物：`results/independent_verification/comm_loss_existing_suites.json`。

| 試験 | 対象 | 結果 | 所要 |
|---|---|---|---|
| V5.2 ストリーミング回帰 | `tests/gate2/test_v52_stateful_streaming.py` | **17 passed** | 101 s |
| V5.2.1 F10/F11 回帰・独立検証 | `test_v521_f10_f11_independent.py` ＋ `test_v521_f10_f11_regressions.py` | **43 passed** | 163 s |
| Gate 2 全テスト | `tests/gate2` | **366 passed** | 454 s |
| Phase 2（文脈条件付け） | `context_conditioned_nsad/tests` | **28 passed / 1 failed** | 12 s |
| Phase 2（embedded） | `phase2_embedded/tests` | 既定起動では**収集エラー**／`PYTHONPATH=phase2_embedded` 指定時 **16 passed** | — |
| 独立因果不変性試験 | `independent_verification/test_causal_invariants.py` | **21 passed** | 15 s |
| （参考）パッチ自身の試験 | `test_comm_loss_before_nonfinite.py` 2 本 | **19 passed** | 8 s |

**合計 491 件合格。ただし全件 PASS ではない。** 以下 2 件を混同せずに明記する。

1. **失敗 1 件（既存）**：`context_conditioned_nsad/tests/test_p1b_tag_swap.py::
   test_verification_targets_and_existing_p1_are_completely_untouched`。
   `git rev-parse --short=7 exp/carbon-context-conditioned-nsad` が終了コード 128 を返す。
   同ブランチは `origin` に存在しない。パッチ前 `e5015a8` でも同一に失敗する → **F1**。
2. **収集エラー 1 件（既存・環境依存）**：`phase2_embedded/tests/test_core.py` が
   `from phase2.baseline import ...` を行うため、`PYTHONPATH` に `phase2_embedded` を加えないと
   `ModuleNotFoundError: No module named 'phase2'` で収集に失敗する。パッチ前でも同一 → **F6**。

また、V5.2 回帰と V5.2.1 F10/F11 が緑であることは、両者がアサートする全ファイルダイジェストピンが
パッチによって**パッチ後のバイトへ付け替えられた**結果である点を明記する（§2.5）。旧ピンのままでは
これらの試験はパッチ後のファイルに対して実行を拒否する設計であった。

本リポジトリには GitHub Actions のワークフローおよびチェック実行が 0 件であり、上記の既存失敗を
自動的に検出する仕組みは存在しない。

---

## 7. 製品技術仕様書との整合性

成果物：`results/independent_verification/comm_loss_spec_consistency.json`（検査 **11 件、不合格 0 件**）。
対象は `doc/technical/product_specification_ja.md`（PR #45 で追加、PR #49 で更新）。

| 規約 | 仕様の規定 | 実装の到達範囲（実測） | 責任区分 |
|---|---|---|---|
| S1 途絶復旧行の NaN 変換と外部監査ログ | §10.6 第4項。復旧行を NaN 化して渡す前にアダプター側で時刻差・ID 欠番を検知し、独立した途絶イベントを外部監査ログへ永続化すること。「運用イベント順序の修正パッチ適用環境では同一行で `COMM_LOSS_GAP` と `UNOBSERVABLE_MISSING_VALUE` の双方が記録されうる」と**本パッチを明示的に想定済み** | 両エンジンが非有限復旧行で `COMM_LOSS_GAP` を記録（混合系列で 4 件）。外部監査ログへの永続化機能はエンジンに存在しない | エンジン：イベント生成／**導入側**：永続化とアダプター側事前検知 |
| S2 パッチ適用後のイベント重複集計防止 | §4.2「イベント数をそのまま事故件数としない」 | 1 物理途絶が 2 件計上される（明示通知 1 ＋ 復旧行 1）。`notify_comm_loss` はウォーターマークを進めず、重複排除機能も相関 ID もない | **導入側**（仕様と実装は矛盾しないが、手段はエンジン外） |
| S3 完全リプレイによる同一エポック復元 | §10.7 方式A | 新規エンジンへの全件再生で累積逸脱台帳含め**ビット完全一致**を実測 | エンジン：再現性確認済み／導入側：入力ログ保全 |
| S4 部分リプレイによる新規エポック開始 | §10.7 方式B | 新規インスタンスで `_frozen_cum_ledger = 0.0`・`_next_valid_t = 0` を実測確認。部分再生の台帳は完全実行と一致しない（新規エポック） | エンジン：初期化挙動確認済み／**導入側**：`epoch_id` 管理と主キー分離 |
| S5 旧台帳値の外部保全 | §10.7 方式B 第2項 | 台帳のセッターは存在せず、書き戻し経路は `load_state_dict`（core のみ）に限られる。Phase 2 には状態復元 API が一切ない | **導入側**（エンジンが書き戻しを提供しないため仕様どおり外部保全が必須） |
| S6 ウォームアップ中の通知配送抑止 | §10.7 方式B 第3項 | ウォームアップ再生区間（先頭 600 フレーム）でも通知が **7 件**出力される。抑止・配送制御の API は両エンジンに存在しない | **導入側**（エンジンは再生フレームでも通知を出すため、配送抑止は外側で実装する必要がある） |

仕様自身が Phase 2 の永続化を「未実装」と明記していること（§10.7）も確認した。
**実装済み機能と導入側責任の境界について、仕様と実装の間に矛盾は検出されなかった。**

ただし仕様 §10.6 第4項・§11 の制約表は現在も「基準コミット（`v5.2.1` / `5a09063`）では非有限特徴量行の
処理が `COMM_LOSS_GAP` 判定より先に位置する」と基準コミットを主語に記述している。記述自体は正確だが、
**現 main がこのパッチを取り込んだ事実は仕様本文に反映されていない**。V5.2.2 として凍結するなら、
どちらの挙動が出荷版かを仕様側で一意に示すことが望ましい（修正提案 §9.3 R5）。

---

## 8. 反例の有無

**通信途絶処理のロジックそのものに反例は見つからなかった。** G01〜G12 の 83 件、
分割・復元不変性、旧実装との数学的非回帰、仕様整合のいずれにおいても、
以下の要求事項違反は 1 件も観測されていない。

* 通信途絶イベントの消失：なし（旧実装にあった非有限復旧時の消失はパッチで解消）
* 同一入力に対する不要な二重発火：なし（G02・G05・G10・G11）
* NaN 行の正常観測計上：なし（全試験で `observable_mask = False`・`normal_confirmed_mask = False`）
* 無効な時刻・重複・逆順入力によるウォーターマーク前進：なし（G06・G07）
* 有効観測連番・累積逸脱台帳・観測母数の意味の破壊：なし（§5 で全腕ビット一致）

発見事項 F1〜F7 はいずれも**パッチのロジックの誤りではなく**、凍結保護機構の欠落（F1〜F3）、
運用時の計数解釈（F4・F5）、既存の環境依存（F6）、未実装 API の範囲（F7）である。

---

## 9. 判定と修正提案

### 9.1 判定：**CONDITIONAL GO**

パッチ自体は V5.2.2 の実装として妥当である。数学的出力は旧実装とビット完全一致であり、
修正対象であった非有限復旧時のイベント消失は解消し、新たな副作用は検出されなかった。

正式凍結候補としての承認は、凍結保護機構の欠落（F1・F2・F3）が解消されるまで条件付きとする。

### 9.2 残存条件（V5.2.2 正式凍結の前提）

| 条件 | 対応する発見 | 内容 |
|---|---|---|
| C1 | F2 | `context_conditioned_nsad/engine.py` に対する保護を設ける。同ファイルは本パッチの変更対象であるにもかかわらず、意図的改変がどのガードにも検知されない。全ファイルダイジェストピンの追加、または凍結ガードへの AST 比較の追加のいずれかで足りる |
| C2 | F1 | `test_p1b_tag_swap.py` の凍結ガードを復旧または撤去する。現状は正規リポジトリで常に失敗し、パッチが追加した除外指定にも到達しないため、守衛として機能していない |
| C3 | F3 | 真の `v5.2.1` ダイジェスト `bb128468f909ccb8` をアサートするテストを設け、来歴を検証可能にする。併せて現行ピン `43c954344de063f6` を V5.2.2 のピンとして改名し、`assert_v521_pinned` がパッチ後バイトを「V5.2.1」と証明する状態を解消する |
| C4 | F4・F5 | 途絶イベントの重複集計について、導入側が実装すべき内容を PoC 受入条件として確定する（相関キー、事故件数の算出規則、`op_counts` をフレーム母数として用いない旨） |

### 9.3 修正提案（監査中には実施していない）

| # | 対象 | 提案 |
|---|---|---|
| R1 | `context_conditioned_nsad/engine.py` | `tests/gate2/experiments/_v521_fixture.py` の pinned 集合に同ファイルを追加する。C1 を最小の変更で満たす |
| R2 | `context_conditioned_nsad/tests/test_p1b_tag_swap.py` | ブランチ名 `exp/carbon-context-conditioned-nsad` への依存を固定コミット SHA `5a09063` への依存に置き換える（同コミットはタグ・リモート参照なしでも到達可能か確認のうえ）。到達不能なら当該ガードを撤去し、代替を `test_stage0_causal_schema.py` に統合する |
| R3 | `tests/gate2/experiments/_v521_fixture.py` | `V521_FROZEN_STREAMING_DIGEST` を照合する独立テストを追加。定数名を実態に合わせ、現行ピンは `V522_STREAMING_DIGEST` へ改名 |
| R4 | `lambda3_detector/gate2/streaming_engine.py`（凍結対象のため将来版） | `notify_comm_loss` に相関 ID（例：単調増加の `outage_seq`）を返させ、同一物理途絶に対する復旧行イベントと突き合わせ可能にする。または `advance_watermark: bool = False` オプションを追加し、呼び出し側が二重計上を抑止できるようにする。**凍結規範に従い本監査では変更していない** |
| R5 | `doc/technical/product_specification_ja.md` | 出荷版の挙動を一意に示す（基準コミットの挙動とパッチ後の挙動のどちらが V5.2.2 か）。§10.6 第4項・§11 の制約表を更新 |
| R6 | `op_counts` | イベント計数（`COMM_LOSS_GAP`）をフレーム計数の辞書から分離し、母数誤用を構造的に防ぐ（将来版） |
| R7 | CI | 本リポジトリにはワークフローとチェック実行が 0 件である。凍結ガード 3 本と V5.2/V5.2.1 回帰を自動実行しない限り、F1 のような死んだガードは再発する |

---

## 10. 成果物・再現手順・実行環境

### 10.1 再現コード（本 PR で追加、製品コードではない）

| ファイル | 役割 |
|---|---|
| `independent_verification/comm_loss/_common.py` | エンジン構築、全フィールドの無損失 JSON 化（float は hex 表記）、離散／連続／イベント列の分離比較、ULP 差測定 |
| `independent_verification/comm_loss/streams.py` | 決定論的な混合ストリーム生成（同一行の途絶＋非有限、連続 NaN、非有限時刻、重複、逆順、タグ切替、持続逸脱）と分割スケジュール |
| `independent_verification/comm_loss/g_tests.py` | G01〜G12 反例試験 |
| `independent_verification/comm_loss/split_restore.py` | 分割不変性、別プロセス復元、Phase 2 復旧契約 |
| `independent_verification/comm_loss/_child_restore.py` | 別プロセス側のチェックポイント復元ランナー |
| `independent_verification/comm_loss/nonregression_dump.py` | 旧／新の両 worktree で実行する全出力ダンプ |
| `independent_verification/comm_loss/nonregression_compare.py` | 意図された差分と予期しない差分の分離比較 |
| `independent_verification/comm_loss/boundary_audit.py` | 変更境界監査、ガード差分監査、突然変異試験 |
| `independent_verification/comm_loss/spec_consistency.py` | 仕様 6 規約の整合性確認 |

### 10.2 機械可読な試験結果

| ファイル | 検査件数 | 不合格 |
|---|---|---|
| `results/independent_verification/comm_loss_boundary_audit.json` | 37 | 2（F2・F3） |
| `results/independent_verification/comm_loss_g_tests.json` | 83 | 0 |
| `results/independent_verification/comm_loss_split_restore.json` | 57 | 3（いずれも自前の 1 ULP 判定閾値による。実測最大 4 ULP でパッチ前と同値） |
| `results/independent_verification/comm_loss_nonregression.json` | 42 | 0 |
| `results/independent_verification/comm_loss_existing_suites.json` | — | 既存失敗 1・既存収集エラー 1 を明記 |
| `results/independent_verification/comm_loss_spec_consistency.json` | 11 | 0 |

### 10.3 再現手順

```bash
python independent_verification/comm_loss/boundary_audit.py <scratch-dir>
python independent_verification/comm_loss/g_tests.py
python independent_verification/comm_loss/split_restore.py
python independent_verification/comm_loss/spec_consistency.py
```

旧実装との比較は 2 つの worktree で同一ダンプを取り、比較する。

```bash
git worktree add <scratch-dir>/pre46 e5015a8
cp -r independent_verification/comm_loss <scratch-dir>/pre46/independent_verification/
python independent_verification/comm_loss/nonregression_dump.py <scratch-dir>/nr_new.json
(cd <scratch-dir>/pre46 && python independent_verification/comm_loss/nonregression_dump.py <scratch-dir>/nr_old.json)
python independent_verification/comm_loss/nonregression_compare.py <scratch-dir>/nr_old.json <scratch-dir>/nr_new.json e5015a8 ae1edc1
```

### 10.4 実行環境

| 項目 | 値 |
|---|---|
| Python | 3.13.18 |
| NumPy | 2.3.5 |
| scikit-learn | 1.7.2 |
| pytest | 9.1.1 |
| OS | Linux 6.18.44（x86_64、コンテナ） |

### 10.5 ガバナンス遵守

* 製品コード・既定値・NSAD の数学的定義：**一切変更していない**。
* 凍結タグ・凍結コミット：**変更していない**。
* 守衛テスト：**緩和も強化もしていない**（突然変異は使い捨て worktree 内のみ。監査対象のチェックアウトは無変更）。
* 既存の実験結果ファイル：**上書きしていない**（監査成果物は `results/independent_verification/comm_loss_*.json` として分離）。
* 不具合（F1〜F7）：**監査中に修正していない**。反例・計測値・修正提案の報告にとどめている。
* 本 PR は監査成果物（報告書・再現コード・試験結果 JSON）のみを含む。
