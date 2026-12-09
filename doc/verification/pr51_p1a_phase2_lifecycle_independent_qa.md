# PR #51（P1-A）独立最終QA — Phase 2 運用ライフサイクルと V5.2.3 数値・保存復元契約

- **対象 HEAD**: `7488de579fedbf010197177f6051329190a045d0`
- **基準 main**: `2bffc2461311a6d3118e29f1924e83c05e9267a5`（merge-base と一致。PR #51 は現 main の直系子孫、単一コミット）
- **正式凍結版**: `v5.2.3` = 注釈タグ `128758fcd738018c5a89aa7782f26a946f0109ac` → `e00697c0b26bf0e66d32d7fd9341b113a2f557b3`
- **承認済み製品コミット**: `669699cd8a62ba0c2e7c37ad3ccafad13ca68013`
- **監査環境**: Python 3.13.18 / NumPy 2.5.3 / SciPy 1.18.1 / scikit-learn 1.9.1 / Numba 0.68.1 / llvmlite 0.50.0、Intel Xeon @2.10GHz 4コア（Optimized 不適格）。実 Optimized は専用監査ワークフローで取得。
- **監査方針**: 製品コード・既存試験・凍結タグは一切変更していない。凍結基準更新案は使い捨てワークツリー内のローカル専用コミットでのみ適用して検証した（push していない）。

## 0. 判定

| 区分 | 判定 |
|---|---|
| **A. 数学的非回帰と変更境界** | **GO** |
| **B. Phase 2 運用契約** | **GO** |
| **C. P1-A／P1-B 統合** | **GO** |
| **D. 凍結基準更新案** | **承認（必要最小限に限定）** |
| **E. 残存問題の分類** | 既知欠陥 1、意図したガード検知 2（＋派生 1）、環境起因 1、**新規欠陥 1（G1）** |
| **総合** | **条件付き GO** |

**条件は 1 件のみ**：新規欠陥 **G1**（`test_wheel_only_separate_process_context_engine_restore` の wheel ビルド代替経路が `pip wheel --outdir` という存在しないオプションを渡すため、`build` 未導入の CI では常に失敗する）を研究開発部門で修正すること。製品実装の欠陥ではなく、当該能力自体は本QAが独立に実証済み（§3.3）。この 1 点を除き、A〜D のすべての受入条件を満たす。

---

## 1. A. 数学的非回帰と変更境界

### 1.1 コア・Phase 2 Embedded・既存公開 API の不変性

git に格納されたバイト列で直接照合した。

| パス | `669699cd` | `e00697c0` | `2bffc246` | `7488de57` |
|---|---|---|---|---|
| `phase2_embedded` | `9ffbfbae0245` | `9ffbfbae0245` | `9ffbfbae0245` | `9ffbfbae0245` |
| `lambda3_detector` | `d91c1001e6a4` | `d91c1001e6a4` | `582ca2380853` | `582ca2380853` |

- **`phase2_embedded/` は 4 コミットすべてでツリー SHA が同一** — 0 バイト変更。
- `lambda3_detector/` は `669699cd` に対し **追加 2 件のみ**（`preprocessing.py`, `model_builder.py` — PR #50 で main に入ったもの）、**変更 0 件・削除 0 件**。`2bffc246` → `7488de57` では **0 バイト変更**。
- コアエンジン `lambda3_detector/gate2/streaming_engine.py` の SHA-256 先頭16桁は `f4af106cecb02f4d` で **正式凍結版と一致**。AST セグメント比較でも **153 / 153 セグメント無変更・モジュールレベル文の喪失 0**。
- `pyproject.toml` は `2bffc246` → `7488de57` で無変更。
- 既存公開 API：`context_conditioned_nsad/__init__.py` の変更は **純粋追加のみ**（9 シンボルの再エクスポートと `__all__` の新設）。既存行の削除・改名はない。

### 1.2 Phase 2 凍結 102 セグメント中 99 セグメント無変更（独立確認）

`tests/freeze_guards/_segments.py` の比較器を基準 `669699cd` に対して独立に実行した。

```
n_frozen_segments          : 102
modified_frozen_segments   : ['ContextConditionedNSADEngine',
                              'ContextConditionedNSADEngine.__init__',
                              'ContextConditionedNSADEngine.process_chunk']
removed_frozen_segments    : []
module_level_statements_lost: []
added_segments             : 21
unchanged                  : 99
```

**99 / 102 無変更、削除・改名 0、既存モジュールレベル文の喪失 0** — 申告どおり。追加 21 セグメントは `_SerializedCarrierGate1Ref`（+ クラス本体文 5）、`_snapshot_detector_without_factories`、`_make_picklable_bundle_snapshot`、`_feed_detector_structure`、およびライフサイクル 12 メソッド。

### 1.3 残る 3 セグメントが運用ライフサイクル追加に限定されること

`ContextConditionedNSADEngine`（クラス全体スライス）が「変更」と報告されるのは、クラススライスが追加メソッドを含むための**機械的帰結**であり、クラス本体の既存文は `module_level_statements_lost: []`／`ContextConditionedNSADEngine::stmt[*]` 無変更で保証される。実質的な変更は 2 メソッドのみ。

**`process_chunk`：削除行 0、追加 2 行のみ。**

```python
+        self._last_supported_context_tag = str(valid_tags[-1])
+        self._last_composite_regime = int(comp_regimes[-1])
```

- 位置は Pass 1〜4 の全演算・全判定の**後**、`return` の直前。`Z_g1/Z_g2` 構成、`eval_gmm`、6スコアラ、閾値 `thr_matrix / thr_valid / combined_tau`、`StatefulTwoStageCUSUM`、`SpatialMomentDiagnosis`、通信途絶述語、台帳、エピソード・ライフサイクルは **1 文字も変更されていない**。
- 返却値に影響しない（`StreamingEngineChunkResult` の構築は後続行で、この 2 行は `self` にのみ書く）。
- `valid_tags[-1]` / `comp_regimes[-1]` は空列参照になり得ない：上流に `if not valid_rows: return ...` の早期返却があり、到達時点で `len(valid_rows) >= 1` が保証される。長さ 0 チャンクは `tests/numerical_contract` の `[0, n, 0]` スケジュールで実際に試験されており、早期返却側を通る。

**`__init__`：削除 3 行（すべて等価な強化に置換）、追加 60 行。**

| 追加内容 | 性質 |
|---|---|
| `RETRO_MATURATION_LAG` の範囲検証 | 入口検証（例外） |
| `_init_kwargs` の保持 | チェックポイント同一性のための記録 |
| `n_features = int(len(...))` | 同値（`int()` キャストのみ） |
| `feature_names` のタプル化・長さ・重複検査 | 入口検証 |
| `g1_clean_sd` / `g2_safe_sd` 形状検証 | 入口検証 |
| CUSUM / Spatial / per-context の次元交差検証 | 入口検証 |
| `ctx_ok` を `reference_sufficient` に合成 | **運用 HOLD 判定の強化**（下記） |
| `reference_hold_reason` | 運用説明文（新規属性） |
| `_last_supported_context_tag` / `_last_composite_regime` 初期化 | 新規動的状態 |

**閾値・定数・数式・正準単行演算の変更は 1 件もない。** `ctx_ok` が参照するのは `bundle.min_context_ref_frames`、`cm.n_ref_frames`、`cm.ll_floor`、`cm.ll_clean_iqr` の **既存バンドル項目** であり、新しい閾値は導入されていない。`ctx_ok` は `reference_sufficient` を**狭める**方向にのみ働くため、正常に構築された参照（`fit_context_conditioned_bundle` が返すもの）では値が変わらず、縮退した参照に対してのみ `REFERENCE_INSUFFICIENT_HOLD` を追加する。これを実測で確認した（§2.5 の HOLD アーム：正常参照で `reference_sufficient=True` / `reference_hold_reason=""`、`min_context_ref_frames` を支持数より上に引き上げたバンドルで `False` と専用理由文）。

### 1.4 M2・M3・単一タグの数値契約

- `tests/numerical_contract/test_canonical_row.py` を独立実行：**42 passed / 1 skipped**（`tests/gate2/test_v521_f10_f11_regressions.py` と `independent_verification/test_causal_invariants.py` を含む同一ランの合計）。唯一のスキップは `Exploratory SMD machine-1-4 dataset not present locally` — 生データ非追跡方針による**データ不在**であり、欠陥ではない。
- `test_context_calibration_hold_switch_and_partitions` は `arm_name="M2"`（K=1）と `arm_name="M3"`（K="auto"）を `d=12, 38` で網羅し、バンドル全体を `assert_numeric_tree` でオラクル（`ae1edc16`）と比較したうえで、`[1]*n`／16／128／全体／`[0,n,0]`／ランダム 2 種のチャンク分割すべてでスナップショット一致を要求する。`CONTEXT_UNSEEN_OR_THIN_HOLD` が参照スナップショットに含まれることも試験が明示的に確認している。
- 単一タグ（`ALL`）は `test_mathematical_non_regression_against_origin_main` の `single_ctx=True` アームが担い、`operational_status`、`comm_loss_events`、全配列フィールド、全スコアラ、エピソード・通知・過去再解析まで**浮動小数点ビット一致**で比較する。
- このオラクルは本日時点で正式凍結版そのものである：`2bffc246:context_conditioned_nsad/engine.py` のダイジェストは `46049b6544f81b34` で、`e00697c0`（`v5.2.3` タグ対象）と**一致**する。よって「正式凍結版からの参照・校正・数学的非回帰」は現時点で実際に測られている。ただし参照が移動参照であることは新規所見 **G2** として返却する。
- CI 側では `canonical-single-row`、`v52-streaming-regression`、`v521-f10-f11`、`causal-invariants`、`phase2-embedded` が PR #51 と本監査ブランチの双方で全グリーン。

---

## 2. B. Phase 2 運用契約

### 2.1 8 領域同一性指紋

`get_identity_fingerprint()` の出力から領域キーを独立に列挙した。

`context_schema_sha256`, `context_models_sha256`, `gate1_model_sha256`, `cusum_model_sha256`, `spatial_model_sha256`, `calibration_state_sha256`, `observation_config_sha256`, `feature_order_sha256` の **8 領域 ＋ `composite_sha256`**（合計 9 ダイジェスト）。スキーマは `nsad_phase2_context_identity_v1`。

### 2.2 全動的状態の網羅性（著者の列挙に依拠しない独立測定）

方法：構築直後のエンジンの**全属性**（プライベート含む）のダイジェストを取り、タグ切替・未学習タグ HOLD・異常帯・NaN 行・重複行・2 回の時刻ギャップ・明示通知を含むストリームを流したうえで、**変化した属性**を機械的に抽出し、チェックポイント復元後のエンジンと全属性を深層比較した。

```
n_attributes                   : 30
n_changed                      : 14
changed_attribute_mismatches   : []     ← 変化した 14 属性すべて一致
all_attribute_mismatches       : []     ← bundle を除く全属性が一致
continued_output_first_difference: null ← 続き 160 行がビット完全一致
retro_queue_len_at_cut         : 56     ← 熟成待ちキューも復元
ledger_bits_equal              : true
```

変化した 14 属性：`_last_frame_id`, `_last_timestamp`, `_last_context_tag`, `_last_supported_context_tag`, `_last_composite_regime`, `n_context_switches`, `n_comm_loss_events`, `op_counts`, `unseen_tag_counts`, `gate1_scorers`, `cusum`, `lifecycle_realtime`, `lifecycle_retro_v51`, `_retro_maturation_queue` — **すべて `get_state_dict()` のキーに対応**。`_auto_seq_counter` も state dict に含まれる（本ランでは `frame_ids` を明示したため不変）。**網羅性の取りこぼしは 0 件**。

### 2.3 相互読込拒否と同一性拒否行列

全 19 ケース。拒否はすべて**状態更新前**であることを、試行前後の全状態ダイジェスト一致で確認した。

| ケース | 結果 | 状態不変 |
|---|---|---|
| コア `nsad_stateful_streaming_v3` チェックポイント → Phase 2 ローダ | `ValueError` | — |
| Phase 2 `v2` チェックポイント → コア `NSADStreamingEngine.load_checkpoint` | `ValueError` | — |
| 旧 `nsad_v5.2.1_phase2_context_streaming_v1` ラベル | `ValueError` | ✓ |
| state dict に コア `v3` の `format_version` | `ValueError` | ✓ |
| 8 領域 ＋ `composite_sha256` の各々を改竄（9 件） | `CheckpointIdentityError`（領域名を明示） | ✓（9/9） |
| `identity_fingerprint.schema_version` 改竄 | `CheckpointIdentityError` | ✓ |
| `execution_info.path` を `Optimized` に偽装 | `CheckpointIdentityError` | ✓ |
| エンベロープ `sha256` 改竄 | `ValueError`（ダイジェスト不一致） | — |
| **正当な再読込（陽性対照）** | **受理** | ✓ |

`execution_info.numerical_identity` を削除したケースのみ受理されるが、これは**設計どおり**で穴ではない：照合に用いる値は保存された `environment` から `numerical_identity()` で**再計算**され、現在値と比較される。キャッシュされた写しは改竄検出のための冗長項目にすぎない（観察 **O1** として記録）。

### 2.4 E1・E3・E12 非回帰（10 / 10）

`numerical_identity()` の構造を実測で確定した。

- **OpenMP プールは同一性から完全に除外される**（E12）。
- **`Standard` 経路では BLAS プールの `num_threads` が落とされる**（E3）。
- **`Optimized` 経路では `num_threads` が保持される**。

| 変化 | 期待 | エンジン | Standard 同一性 | Optimized 同一性 | 判定 |
|---|---|---|---|---|---|
| Numba 遅延初期化で OpenMP プールが出現 | 受理 | 受理 | 不変 | 不変 | OK |
| コールド子プロセスで OpenMP プール不在 | 受理 | 受理 | 不変 | 不変 | OK |
| OpenMP プールのスレッド数変化 | 受理 | 受理 | 不変 | 不変 | OK |
| **BLAS プールのスレッド数変化** | Standard 受理／Optimized 拒否 | 受理 | **不変** | **変化** | OK |
| BLAS プール消失 | 拒否 | 拒否 | 変化 | 変化 | OK |
| numpy 版 / scipy 版 / CPU / Python 版 / `array_api_dispatch` | 拒否 | 拒否（4/4） | 変化 | 変化 | OK |
| 経路宣言 `Standard` → `Optimized` | 拒否 | `CheckpointIdentityError` | — | — | OK |

**冷間子プロセス復元は実測で二重に確認した**（§3.3）：wheel 単独 venv の NumPy が 2.5.5（親は 2.5.3）のとき `CheckpointIdentityError` で**正しく拒否**され、依存版を親に揃えた venv では**ビット完全一致で復元**した。数値環境不一致拒否が机上ではなく実環境で機能している。

### 2.5 Standard／実 Optimized 双方での保存復元

専用監査ワークフロー（`.github/workflows/reqa-p1a.yml`、PR #51 の製品ツリーに**ワークフロー 1 ファイルのみ**追加、監査ブランチ `claude/reqa-p1a-51` / PR #68、HEAD `5eb5a66`）を 6 ホストで実行。

| ランナー | 経路解決 | Phase 2 ライフサイクル | 公開API＋数値契約 |
|---|---|---|---|
| 1, 2, 3, 4, 6 | Standard | **57 passed** | **53 passed** |
| **5** | **Optimized（実機）** | **57 passed（Standard）＋ 57 passed（実 Optimized）** | **53 passed（Standard）＋ 53 passed（実 Optimized）** |

`53 = tests/public_api 41 + tests/numerical_contract 12`。
さらに `acceptance` ジョブ（Gate 1 資格審査）は**本監査ブランチで成功**し、資格ホスト 1 台で `Standard` ダイジェスト == `Optimized` ダイジェスト（`86267cd49caa2f8d7d1cddc60004e96de574bd309abd6af4e338afaedc0ed439`）が確認された。PR #51 側の `acceptance` 失敗は同一製品コードで再現しないため**ホスト抽選に起因**する（§5）。

### 2.6 HOLD・タグ切替・通信途絶・未熟成キュー・台帳・通知のビット一致

**掃引 1（通信途絶ストリーム、120 行、全 119 切断位置）** — 対照と分割は**同一チャンクスケジュール**を用い、違いは保存・復元のみ。

```
cuts_tested          : 119
output_mismatches    : []     ← 全 29 フィールド・全行がビット一致
event_mismatches     : []
incident_mismatches  : []
```

**掃引 2（HOLD ストリーム、150 行、全 149 切断位置 × 2 アーム）**

| アーム | `reference_sufficient` | 出現した運用ステータス | 不一致 |
|---|---|---|---|
| 正常参照 | `True` | `OBSERVED_NORMAL`, `OBSERVED_ALARM`, `CONTEXT_UNSEEN_OR_THIN_HOLD`, `UNOBSERVABLE_MISSING_VALUE` | **0 / 149** |
| 参照不足 | `False`（理由文あり） | `REFERENCE_INSUFFICIENT_HOLD`, `UNOBSERVABLE_MISSING_VALUE` | **0 / 149** |

両アームで `op_counts`・`unseen_tag_counts`・`n_context_switches`・`n_comm_loss_events` の復元一致も確認。未熟成キューは §2.2 で 56 件の深さごと復元を確認、`frozen_cumulative_ledger` はすべてビット一致、通知（`emitted_notifications`）も一致した。

### 2.7 長時間運転（Carbon 未完了項目に対する本QAの実測）

**105 万フレームを実測した。**

| 項目 | 実測値 |
|---|---|
| フレーム数 | **1,050,000**（チャンク 500、d=4、合成ストリーム） |
| 所要 | 727.4 s（**1,443.5 frames/s**） |
| 保存・復元サイクル | **100 回**、**全 100 回で続きがビット完全一致**（台帳・`gate1_score`・運用ステータス・途絶イベント） |
| 動的状態 | 307,420 → 309,655 バイト、**傾き −0.0041 バイト/フレーム**（増加なし） |
| プロセス RSS | 257,052 → 259,228 KB（平坦） |
| 熟成待ちキュー | 全区間 56 で一定 |
| 計上 | 途絶 190、タグ切替 5,249、警報 240,137、未知レジーム 3,520、順序違反拒否 2,755、重複拒否 95、観測不能 61 |

**この測定の射程を明示する。** これは V5.2（PR #33）の 105 万フレーム試験の再現ではない。データ・次元・エンジンが異なり、単一プロセス内で 100 回の保存・復元を挟んでおり、実設備の稼働保証でもない。主張できるのは「本コンテナ・本ストリームにおいて、P1-A の Phase 2 エンジンが 105 万フレームにわたり動的状態とプロセス常駐量を増加させず、100 箇所の保存・復元で続きがビット完全一致した」ことのみである。既存文書（`doc/technical/mathematical_architecture_ja.md`, `doc/technical/product_specification_ja.md`）が V5.2 の 105 万フレーム試験の射程を既に限定しており、その限定は本結果でも緩めない。

---

## 3. C. P1-A／P1-B 統合

### 3.1 T1〜T4 統合プローブ 30 / 30 の独立再現

`independent_verification/integration/probe.py`（PR #51 で無変更、`13c3494` 由来）を実行。

- **CI 6 ホストすべてで `checks=30 failed=0`** — 申告 30/30 を完全再現。
- 監査コンテナ単体では **29 / 30**。唯一の失敗は `T4.cross_process_restore_from_the_wheel_alone_is_bit_identical` で、原因は wheel venv が PyPI から NumPy 2.5.5 を取得し親環境の 2.5.3 と食い違ったことによる `CheckpointIdentityError` — **ガードの正しい作動**であり欠陥ではない（§2.4）。依存版を親に揃えた venv で同じ経路を別途実証した（§3.3）。

### 3.2 公開参照構築 API から Phase 2 実時間推論までの一貫運用と前処理・エンジンの同期保存・復元

プローブ内訳はすべて PASS：
- **T1**（6 件）: `fit_frozen_reference` / `fit_context_reference` のディスク往復、特徴契約不一致の拒否、同一参照の再フィットがビット一致、別プロセスでの保存参照 == ライブフィット。
- **T2**（8 件）: レート層での途絶検出、カウンタリセット検出、4 種のチャンク分割不変性、前置値が後続行に依存しないこと、**別プロセスでの `CausalRateTransformer` 状態復元がビット一致で再合流**。
- **T3**（7 件）: 途絶直前・NaN 復旧行直後（カット 200/201/400/401）の**別プロセス復元がビット一致**、`get_state_dict` 往復ビット一致、他参照のチェックポイント拒否、同一性指紋が 8 領域以上を覆うこと。
- **T4**（9 件）: wheel ビルド、依存メタデータのみでのインストール、プロジェクトパッケージの venv 内存在、venv にリポジトリへの経路がないこと、リポジトリ外での import 解決、**wheel 単独での復元ビット一致**、復元プロセスがリポジトリを見ていないこと、**wheel 単独での公開参照ロードと実行**。

### 3.3 wheel 単独環境での別プロセス継続（独立実証）

G1 により当該試験は CI で常に失敗するため、能力自体を独立に実証した。

1. PR #51 ツリーから `python -m build --wheel` で wheel を生成（`lambda3_detector-0.1.1-py3-none-any.whl`、`lambda3_detector` と `context_conditioned_nsad` を収録）。
2. 隔離 venv を作成し、**親環境と完全に同一の数値スタック**（numpy 2.5.3 / scipy 1.18.1 / scikit-learn 1.9.1 / numba 0.68.1 / llvmlite 0.50.0 / pandas 3.0.5 / PyWavelets 1.8.0 / joblib 1.6.0 / threadpoolctl 3.8.0）を固定導入し、`--no-deps` で wheel を導入。
3. 子プロセスは `PYTHONPATH` をサンドボックス 1 ディレクトリのみに制限して起動。解決結果は `…/venv/lib/python3.13/site-packages/context_conditioned_nsad/engine.py`、**sys.path にリポジトリ経路は 0 件**。

結果：

```
child_returncode                              : 0
child_sees_repository                         : []
tail_first_difference                         : null   (子の 399 行)
rejoined_vs_uninterrupted_first_difference    : null   (親 201 行 + 子 399 行 == 無中断 600 行)
ledger_last_local / ledger_last_child         : 0x1.2c7ffb9958e13p+5 (一致)
head/tail comm_loss_events                    : 1 / 1  (ストリームの 2 途絶、重複も欠落もなし)
```

**wheel 単独環境での別プロセス継続はビット完全一致で成立する。**

### 3.4 通信途絶イベントの重複・欠落防止

- 掃引 1（§2.6）: 全 119 切断位置で、分割実行の途絶イベント数・事象数・エンジン内計数が無中断実行と**完全一致**。
- **保存・復元を跨ぐ明示通知**（通知 → 保存 → 復元 → 復旧行）：

| 復旧行 | 生イベント | 事象 | 二重計上検出 | 復元後の計数 | 事象ソース |
|---|---|---|---|---|---|
| 有限値 | 2 | **1** | 1 | 2 | `notify` + `recovery_row` |
| 非有限値 | 2 | **1** | 1 | 2 | `notify` + `recovery_row` |

明示通知はチェックポイントを越えて保存・復元され、復旧行と**1 事象に統合**される。重複計上も欠落も発生しない。

---

## 4. D. 凍結基準更新案の審査

### 4.1 新ダイジェストの独立照合 — 一致

```
git show 7488de57:context_conditioned_nsad/engine.py | sha256sum
b942354ab664bdd86b4d9fc669b413c79d897b96c4cff62b4f8dfc844bb28c01
```

先頭 16 桁 **`b942354ab664bdd8`** — 申告と一致。ワークツリーのファイル実体でも同値。

### 4.2 更新案の妥当性 — 承認（必要最小限）

承認する変更は **2 ファイル ＋ 契約文書 1 節**のみ。

**(1) `tests/freeze_guards/_freeze_manifest.py`**

```python
PHASE2_LIFECYCLE_APPROVED_COMMIT = "7488de579fedbf010197177f6051329190a045d0"

SEGMENT_FROZEN: Dict[str, Tuple[str, Tuple[str, ...]]] = {
    CORE_ENGINE: (ACTIVE_TREE_BASELINE, ()),
    CONTEXT_ENGINE: (PHASE2_LIFECYCLE_APPROVED_COMMIT, ()),
}
```

据え置きを確認した項目：`ACTIVE_TREE_BASELINE`（= `V523_APPROVED_PRODUCT_COMMIT` = `669699cd`）、`SEGMENT_FROZEN[CORE_ENGINE]`、`ACTIVE_TREE_PREFIXES`、`PINNED_TAGS`（`v5.2-frozen` / `v5.2.1` / `v5.2.3`）、`RELEASES` 全行、`V523_ANNOTATED_TAG`、`V51_FROZEN_MODULES` / `V51_FROZEN_COMMIT`、`V521_TREE_*`、`P1B_*`、`COMM_LOSS_PREDICATE`、`LEGACY_FIXTURE_PINS`。**V5.2.3 の歴史的タグ・台帳・コア凍結基準はすべて維持される。**

**(2) carve-out 拡大なし — 確認**

両ファイルで `allowed = ()`。`test_declared_carve_outs_are_not_wider_than_necessary` が未使用 carve-out を失敗として扱うため、拡大は構造的に不可能。再凍結は「除外を許す」のではなく「新しいバイト列で全体を凍結し直す」方向であり、凍結セグメント数は **102 → 123** に増える。

**(3) 通信途絶契約 §5 と番兵試験の更新**

契約 §5 自身が「これらの API を追加する変更（P1-A 等）が入る場合、本節と `test_phase2_has_no_explicit_notification_api` を**同時に**更新しなければならない」と規定しており、当該試験の失敗は**契約が要求した検知**である。本QAが最小パッチを作成・検証した：

- §5 を「P1-A 以降 Phase 2 は 7 API をすべて提供する。条項 2 の相関はコアと同一に適用される。R-1〜R-6 はコアと同一。`notify_comm_loss` の計数はチェックポイントを越えて保存・復元され、二重計上も欠落も生じない」に改訂。
- `test_phase2_has_no_explicit_notification_api` → `test_phase2_exposes_the_whole_lifecycle_api`（**鏡像の番兵**：7 API のいずれかが削除・改名された時点で失敗する）。
- `test_repeated_heartbeat_notifications_during_one_outage_are_one_incident` に `arm ∈ {core, phase2}` を追加（R-1 を Phase 2 にも適用）。

### 4.3 暫定統合環境での検証

PR #51 の HEAD に上記 3 点のみを適用した使い捨てワークツリー（ローカル専用コミット、push なし）で実行した。

| 検証 | 結果 |
|---|---|
| `pytest tests/freeze_guards` | **70 passed / 0 failed / 0 skipped**（更新前は 67 passed / 2 failed） |
| `mutation_suite.py` の M1〜M8 | **8 / 8 検知、`failed: 0`** |
| 無変更ツリー上のガード状態 | **`guards already failing: []`**（5 ガードすべてグリーン） |

さらに、再凍結が**保護能力を弱めていないこと**を自作ミューテーション 7 件で実測した（更新後の基準に対して）。

| ID | 注入内容 | 検知 |
|---|---|---|
| P1 | Phase 2 途絶述語 `>` → `>=` | ✓ |
| P2 | 新規凍結対象 `notify_comm_loss` の計数ロジック | ✓ |
| P3 | `CONTEXT_CHECKPOINT_FORMAT_VERSION` 定数 | ✓ |
| P4 | 新規凍結メソッド `state_memory_bytes` の改名（＝削除） | ✓ |
| P5 | 本PRが追加した `ctx_ok` HOLD 述語 | ✓ |
| P6 | 同一性指紋 `feature_order` 領域の feed | ✓ |
| P7 | コアエンジン定数（対照） | ✓（4 ガードで検知） |

**7 / 7 検知。** 再凍結後も、Phase 2 の数学・運用判定・同一性指紋・ライフサイクル API はすべて単一のガード点で保護され、コアエンジンの保護は無変化。

---

## 5. E. 残存問題の分類

PR #51 HEAD `7488de57` の CI 失敗は 5 ジョブ。

| ジョブ | 内容 | 分類 |
|---|---|---|
| `gate2-full`（2 本中 1 本） | `tests/gate2/test_stage3_solver_budget.py::test_raising_the_budget_converges_and_improves_the_objective` | **既知欠陥** |
| `guards`（2 本） | `test_frozen_segments[context_conditioned_nsad/engine.py]`、`test_comm_loss_accounting::test_phase2_has_no_explicit_notification_api` | **意図したガード検知** |
| `mutation` | M1〜M8 は **8/8 検知**。`guards already failing: ['freeze_guards']` という前提違反で exit 1 | **意図したガード検知の派生** |
| `phase2-context`（2 本） | `test_wheel_only_separate_process_context_engine_restore` | **新規欠陥 G1** |
| `acceptance` | `No verified Optimized runner completed the contracts` | **環境起因** |

**既知欠陥（修正対象外）** — `test_stage3_solver_budget` は `maxfun`（300000）のみを引き上げ `maxiter=1000` を据え置くため、BLAS 軌道によって反復上限が先に拘束される（`status=1`, `njev: 1049`）。PR #51 では 2 本中 1 本が失敗・1 本が成功。本監査ブランチ（同一製品ツリー）でも同じ分かれ方で、**PR #51 に起因しない**。ご指示どおり修正対象外として扱う。

**環境起因** — `acceptance` は Optimized 資格ホストに当たらなかったため「資格ホスト 0 台」で失敗した。同一製品ツリーの本監査ブランチでは `acceptance` が**成功**し、資格ホスト 1 台で Standard／Optimized ダイジェスト一致を確認した。製品側の問題ではない。

### 新規欠陥 G1（研究開発部門へ返却）

`context_conditioned_nsad/tests/test_context_engine_lifecycle.py:1916` の wheel ビルド代替経路：

```python
subprocess.run([sys.executable, "-m", "pip", "wheel", ".", "--no-deps",
                "--outdir", str(dist)], ...)   # ← pip は --outdir を解釈しない
```

`--outdir` は `python -m build` のオプションで、`pip wheel` は `-w/--wheel-dir` のみを受ける。CI ログの実証：`no such option: --outdir` → 終了コード 2。`regression.yml` の導入手順は `pip install -e . pytest` のみで `build` を導入しないため、CI では**常に代替経路が走り常に失敗する**。

- **これは製品実装の欠陥ではない**（試験ハーネスの欠陥）。
- 二重の裏付け：`build` を明示導入した本監査ワークフローの同一ツリーでは `context_conditioned_nsad/tests` が **57 passed**。監査コンテナ（`build` あり）でも **57 passed**。
- 影響：**wheel 単独別プロセス復元の主張が CI では未検証のまま**になる。本QAが §3.3 で独立に実証したため能力自体は確認済み。
- 修正の方向（研究開発部門の判断）：代替経路を `-w` に直すか、`build` を `regression.yml` の導入手順に加えるか、`build` 不在時は `pytest.skip` とするか。**本QAでは試験を変更していない。**

### 新規所見 G2（返却）

`test_mathematical_non_regression_against_origin_main` は `git show origin/main:context_conditioned_nsad/engine.py` という**移動参照**をオラクルにしている。本日時点では `origin/main` = `2bffc246` の Phase 2 エンジンが正式凍結版 `46049b6544f81b34` と一致するため正しく機能しているが、**PR #51 がマージされた瞬間にオラクルが被検対象自身になり、試験が恒久的に空虚化する**。`e00697c0`（または `refs/tags/v5.2.3`）への固定ピンを推奨する。

### 新規所見 G3（F1 の継承・拡大）

製品ワークフローが実行する対象は `tests/gate2`、`tests/numerical_contract`、`tests/freeze_guards`、`context_conditioned_nsad/tests`、`phase2_embedded/tests`、`independent_verification/test_causal_invariants.py`、ミューテーションスイート。**`tests/public_api`（41 件）と `independent_verification/integration/probe.py`（T1〜T4 30 件）はどの製品ワークフローにも含まれていない。** P1-A／P1-B 統合の根幹証拠が CI で回っていない。

### 観察（欠陥ではない／記録のみ）

- **O1**: `execution_info["numerical_identity"]` の削除は受理される。照合値は保存 `environment` から再計算されるため穴ではない（§2.3）。
- **O2（既存挙動、P1-A では無変更）**: `CONTEXT_UNSEEN_OR_THIN_HOLD` 行は `frozen_cumulative_ledger` にウォーターマークを載せるが、`REFERENCE_INSUFFICIENT_HOLD` 行と `UNOBSERVABLE_MISSING_VALUE` 行は `NaN` を残す。保存・復元間では完全に一致するため非回帰上の問題はないが、`frozen_cumulative_ledger` を直接消費する統合側は `NaN` 行を想定する必要がある。
- **O3**: PR #51 に対する唯一の外部自動レビュー（Codex、所見なし）は `ee807e3` に対して行われており、このコミットは現 HEAD `7488de57` の祖先ではない（ブランチが作り直されている）。現 HEAD はこのレビューの対象外。

### #66 所見 F1〜F4 の P1 最終QAへの引継ぎ

| 所見 | PR #51 HEAD での状態 |
|---|---|
| **F1**: `tests/public_api` がどの CI ワークフローにも含まれない | **未解消**。PR #51 はワークフローを変更していない。**G3 として対象を拡大して継承**（T1〜T4 プローブも CI 外） |
| **F2**: 600 行参照では CUSUM ブロック定数（2000）が未行使 | **未解消**。`tests/numerical_contract/support.py` および各フィクスチャは PR #51 で無変更 |
| **F3**: 凍結 `.py` のファイルモード変更が検知されない | **未解消**。`tests/freeze_guards/_baseline_diff.py` は PR #51 で無変更（内容のみのダイジェスト） |
| **F4**: 非有限タイムスタンプ行のイベントが `timestamp: nan` を運び厳格 JSON に拒否される | **未解消（レート層のみ）**。Phase 2 エンジンでは新規事例が増えないことを実測で確認：非有限タイムスタンプ行は `UNOBSERVABLE_MISSING_VALUE` となりイベントを生成せず、次の有限行が生成するイベントは `prev_timestamp=10.0 / resumed_timestamp=500.0 / gap_duration=490.0` と有限で、`json.dumps(..., allow_nan=False)` を通る |

**4 件すべて P1 最終QAへ引き継ぎ**。P1-A はいずれも悪化させていない。

---

## 6. 総合判定

**条件付き GO。**

A（数学的非回帰と変更境界）、B（Phase 2 運用契約）、C（P1-A／P1-B 統合）はすべて独立実証で受入条件を満たす。D の凍結基準更新案は、carve-out を一切広げず、コア凍結基準・歴史的タグ・台帳を一切動かさず、更新後に全ガード 70 passed・M1〜M8 8/8・自作 P1〜P7 7/7 を達成することを暫定統合環境で確認したため、**§4.2 の 3 点に限定して承認**する。

**条件**：新規欠陥 **G1** の修正（試験ハーネス）。加えて **G2**（オラクルの固定ピン）はマージ前の対応を強く推奨する — マージ後は自動的に空虚化し、以後の数学的非回帰の網が 1 枚失われる。**G3** と **F1〜F4** は P1 最終QAへの引継ぎ事項とする。

製品実装の修正、既存試験の緩和、正式タグの変更、`main` へのマージはいずれも行っていない。

---

## 付録: 再現手順

```bash
# A. 変更境界
git show 7488de57:context_conditioned_nsad/engine.py | sha256sum   # b942354ab664bdd8...
python -c "import sys;sys.path.insert(0,'.');from tests.freeze_guards import _segments,_git;\
import subprocess;b=subprocess.run(['git','show','669699cd8a62ba0c2e7c37ad3ccafad13ca68013:context_conditioned_nsad/engine.py'],capture_output=True,text=True).stdout;\
print(_segments.compare(b,open('context_conditioned_nsad/engine.py').read()))"

# B/C. 本QAのハーネス（監査用、製品外）
python state_exhaustive.py <repo> out.json <scratch>        # 全動的状態の網羅性
python reject_matrix.py    <repo> out.json <scratch>        # 相互読込・同一性拒否行列
python e1_e3_e12.py        <repo> out.json                  # E1/E3/E12
python commloss_split.py   <repo> out.json <scratch>        # 119 切断の途絶ビット一致
python hold_sweep.py       <repo> out.json <scratch>        # 149 切断 × 2 アームの HOLD
python wheel_restore.py    <repo> <venv-python> <scratch> out.json <reference.pkl>
python endurance.py        <repo> out.json <scratch> 1050000 500

# C. 製品同梱のプローブ
python independent_verification/integration/probe.py <scratch> out.json   # 30/30

# D. 暫定統合環境
pytest tests/freeze_guards -q                               # 70 passed
python tests/freeze_guards/mutation_suite.py <scratch> out.json   # M1-M8 8/8
```

---

# 追記: 最終提出 HEAD `f9dd2dad` の差分限定独立再QA — 正式 GO

- **前回承認対象**: `7488de579fedbf010197177f6051329190a045d0`
- **最終提出 HEAD**: `f9dd2dad27f8f2be40e5c17197e4bf133f3f6adb`（`7488de57` の直系子孫、追加コミット 1 本）
- **再QA日**: 2026-12-09
- **方針**: 製品コードがバイト同一であることを確認したうえで、前回の実 Optimized 独立検証・105 万フレーム耐久試験・100 回保存復元の証拠を継承する。全面再監査は行わない。

## A0. 判定

| 承認条件 | 判定 |
|---|---|
| 1. 製品コード差分ゼロ／Phase 2 ダイジェスト維持 | **充足** |
| 2. G1：`build` 未導入環境での wheel 単独復元試験の成功 | **充足** |
| 3. G2：`e00697c0` へのオラクル固定と非回帰試験の非空虚性 | **充足** |
| 4. Phase 2 の 123 セグメント再凍結／carve-out なし／コア基準・歴史的タグ・台帳の維持 | **充足** |
| 5. 通信途絶契約 §5 と番兵試験の整合性 | **充足** |
| 6. 全ガード 70/70、M1〜M8 8/8、P1〜P7 7/7 | **充足** |
| 7. 最新 CI の失敗が適格 CPU 割当問題または既知欠陥に限定 | **充足** |
| **総合** | **正式 GO** |

## A1. 条件 1 — 製品コード差分ゼロ

追加コミットは 1 本、変更は **4 ファイル・74 行追加 40 行削除**のみで、その全てが試験または文書である。

```
M  context_conditioned_nsad/tests/test_context_engine_lifecycle.py   (G1, G2)
M  tests/freeze_guards/_freeze_manifest.py                           (凍結基準)
M  tests/freeze_guards/test_comm_loss_accounting.py                  (番兵試験)
M  doc/operations/comm_loss_incident_accounting_contract_ja.md        (契約 §5)
```

製品ツリーの blob SHA をパッケージ単位・ファイル単位で照合した。

| 対象 | `7488de57` | `f9dd2dad` | 判定 |
|---|---|---|---|
| `lambda3_detector/` | `582ca2380853` | `582ca2380853` | **同一** |
| `phase2_embedded/` | `9ffbfbae0245` | `9ffbfbae0245` | **同一** |
| `validation/` | `1c1339e34856` | `1c1339e34856` | **同一** |
| `pyproject.toml` | `e41e2242edce` | `e41e2242edce` | **同一** |
| `context_conditioned_nsad/engine.py` | `327ddedbe727` | `327ddedbe727` | **同一** |
| `context_conditioned_nsad/__init__.py` | `1619923a83dc` | `1619923a83dc` | **同一** |
| `alibaba_adapter.py` / `causal_schema.py` / `metrics.py` / `response_analysis.py` / `experiments/` / `README.md` | — | — | **全て同一** |
| `context_conditioned_nsad/tests/` | `3efc84cefb2c` | `28abbb2178d1` | 差分あり（試験のみ） |

`context_conditioned_nsad/` 配下で差分があるのは `tests/` だけであり、**製品モジュールは 1 バイトも変わっていない**。

```
Phase 2 engine digest : b942354ab664bdd86b4d9fc669b413c79d897b96c4cff62b4f8dfc844bb28c01
                        = b942354ab664bdd8  (申告どおり維持)
Core  engine digest   : f4af106cecb02f4d   (v5.2.3 凍結値を維持)
```

したがって、前回の **実 Optimized 独立検証（ランナー 5、Standard／Optimized 両経路で 57 passed・53 passed、ダイジェスト一致）**、**105 万フレーム耐久試験（1443.5 f/s、状態傾き −0.0041 B/frame）**、**100 回保存復元の全ビット一致**は、同一製品バイト列に対する測定として**そのまま継承する**。

## A2. 条件 2 — G1 の解消（`build` 未導入環境での実証）

修正内容は `--outdir` → `-w`（`pip wheel` が解釈する正しいオプション）に加え、`pip wheel` が残す `build/` ディレクトリの後片付けが `try/finally` で追加されている。

本QAは**製品 CI の `phase2-context` 環境を再現して実証した**。すなわち `python -m venv` に `python -m pip install -e . pytest` のみを導入し、`build` を**入れない**。

```
python             : 3.13.18 x86_64
find_spec('build') : None          <- フォールバック経路を強制
numpy / scipy      : 2.5.5 / 1.18.1
scikit-learn       : 1.9.1
numba / llvmlite   : 0.68.1 / 0.50.0

test_wheel_only_separate_process_context_engine_restore
  -> 1 passed in 23.90s        (G1_TEST_RC=0)

build/ ディレクトリ : 実行前 absent -> 実行後 absent   (後片付け機能を確認)
```

`build` が存在しない環境で当該試験が**成功**することを独立に確認した。G1 は解消である。

## A3. 条件 3 — G2 の解消とオラクルの非空虚性

### 固定の正しさ

```
pinned oracle commit        : e00697c0b26bf0e66d32d7fd9341b113a2f557b3
v5.2.3 タグの解決先          : e00697c0b26bf0e66d32d7fd9341b113a2f557b3   (一致)
oracle engine digest16      : 46049b6544f81b34   (69,188 bytes)
subject engine digest16     : b942354ab664bdd8   (119,063 bytes)
```

さらに試験自体が `V523_FROZEN_CONTEXT_ENGINE_DIGEST16` を**assert している**ため、固定先が将来差し替えられた場合は試験が失敗する。固定の改竄を独立に試行した：

```
V523_FROZEN_ORACLE_COMMIT を被検 HEAD に差し替え -> 3 arms FAILED   (digest assertion が発火)
```

### 非空虚性（旧実装との対比）

旧オラクル `git show origin/main:...` が生き残った場合に何が起きたかを実測した。

| オラクル | マージ後に返すダイジェスト | 被検対象 | 結果 |
|---|---|---|---|
| 旧 `origin/main` | `b942354ab664bdd8` | `b942354ab664bdd8` | **自分自身との比較＝空虚** |
| 新 `e00697c0` 固定 | `46049b6544f81b34` | `b942354ab664bdd8` | **実質的な比較** |

### 能動的な非空虚性証明

被検エンジンにミューテーションを注入し、試験が実際に差を捉えることを確認した。

| ID | 注入内容 | 相対変化 | 結果 |
|---|---|---|---|
| D0 | なし（基準） | — | 3 passed |
| **D1** | 行内スコアラ除数 `/ sd` → `/ (sd * 1.000001)` | 1e-6 | **3 arms 全て FAILED** |
| **D2** | GMM 対数尤度定数 `0.5` → `0.5000001` | 1e-7 | **3 arms 全て FAILED** |
| D3 | `poly3_fast_scorer_factories` の既定 `percentile` 99.0 → 98.9 | — | 検知せず（下記 O4） |
| D5 | 復元（基準） | — | 3 passed |

**浮動小数点ビット一致比較が 1e-7 相対の算術ドリフトを 3 アーム全てで捉える**ことを実証した。試験は空虚ではない。D3 は当該既定値が `fit_context_conditioned_bundle` 経由では到達不能（死んだ既定値）であることを示すもので、試験の欠陥ではない（観察 O4）。

## A4. 条件 4 — 123 セグメント再凍結と据え置き項目

```python
PHASE2_LIFECYCLE_APPROVED_COMMIT = "7488de579fedbf010197177f6051329190a045d0"

SEGMENT_FROZEN = {
    CORE_ENGINE:    (ACTIVE_TREE_BASELINE,             ()),   # 据え置き
    CONTEXT_ENGINE: (PHASE2_LIFECYCLE_APPROVED_COMMIT, ()),   # 再凍結
}
```

凍結基準は**承認が下りた製品コミット `7488de57` を指しており**、再QA 対象 `f9dd2dad` ではない。両コミットで engine.py のバイト列が同一であるため照合は成立し、かつ「承認の所在」が基準として明示される点でより厳密である。

| 対象 | 凍結セグメント数 | modified | removed | module-level 喪失 | added | ライブ digest16 |
|---|---|---|---|---|---|---|
| コアエンジン | 153 | 0 | 0 | 0 | 0 | `f4af106cecb02f4d` |
| **Phase 2 エンジン** | **123** | **0** | **0** | **0** | **0** | **`b942354ab664bdd8`** |

**carve-out は両ファイルで `()`**。102 → 123 セグメントへの増加は、新しいバイト列で全体を凍結し直したことの帰結である。

据え置きを独立確認した項目：

```
ACTIVE_TREE_BASELINE         = 669699cd8a62ba0c2e7c37ad3ccafad13ca68013   (= V523_APPROVED_PRODUCT_COMMIT)
V523_ANNOTATED_TAG           = 128758fcd738018c5a89aa7782f26a946f0109ac
PINNED_TAGS                  = {'v5.2-frozen': '44ad3bfb…', 'v5.2.1': '24d47b39…', 'v5.2.3': 'e00697c0…'}
ACTIVE_TREE_PREFIXES         = ('lambda3_detector', 'phase2_embedded')
V51_FROZEN_COMMIT            = 23565560c13d93a836f803e616cac51e12c644ab
V521_TREE_CARVE_OUTS         = ('lambda3_detector/gate2/streaming_engine.py',)   (従来どおり)
P1B_BASELINE_COMMIT          = 5a09063bd9e329dfe5decdfc31455202e160e850
COMM_LOSS_PREDICATE          = 無変更
```

**V5.2.3 の歴史的タグ・台帳・コア凍結基準はすべて維持されている。**

## A5. 条件 5 — 契約 §5 と番兵試験の整合性

| 検査 | 結果 |
|---|---|
| 番兵試験 `PHASE2_LIFECYCLE_APIS` の API 数 | 7 |
| 契約 §5 が列挙する API | 同一の 7 件（差分なし） |
| 契約 §4 の試験一覧表が参照する試験名 | 新名称 `test_phase2_exposes_the_whole_lifecycle_api` |
| 契約中に旧試験名が残存 | **なし** |
| §5 の「いずれも提供しない」記述 | **削除済み** |
| §5 の「R-1・R-3・R-4・R-5 は適用対象外」記述 | **削除済み**、`R-1〜R-6` のコア同等適用に差し替え |

番兵が実際に発火することを独立に実証した。

| 注入内容 | 結果 |
|---|---|
| 7 API を 1 件ずつ改名（削除相当）× 7 | **7/7 発火**、失敗メッセージが欠落 API 名を明示 |
| `notify_comm_loss` を非呼び出し可能な整数で遮蔽 | **発火** |
| **合計** | **8/8** |

`hasattr` から `callable(getattr(...))` への強化により、**メソッドが非呼び出し可能な属性に差し替えられた場合も検知される**。旧実装では見逃していた事例である。

## A6. 条件 6 — ガードとミューテーション検知

```
pytest tests/freeze_guards        ->  70 passed / 0 failed / 0 skipped
```

**製品ミューテーションスイート**

```
OK  M1  detected_by=freeze_guards,legacy_frozen_core,v52_digest_pin,v521_digest_pin
OK  M2  detected_by=freeze_guards,legacy_frozen_core,v52_digest_pin,v521_digest_pin
OK  M3  detected_by=freeze_guards,legacy_frozen_core,v52_digest_pin,v521_digest_pin
OK  M4  detected_by=freeze_guards,legacy_frozen_core,legacy_p1b_baseline,v52_digest_pin,v521_digest_pin
OK  M5  detected_by=freeze_guards,legacy_frozen_core,legacy_p1b_baseline
OK  M6  detected_by=freeze_guards
OK  M7  detected_by=freeze_guards,legacy_frozen_core,legacy_p1b_baseline,v52_digest_pin,v521_digest_pin
OK  M8  detected_by=freeze_guards

guards green on unmutated tree: ['freeze_guards','legacy_frozen_core','legacy_p1b_baseline','v52_digest_pin','v521_digest_pin']
guards already failing:         []
mutations: 8  failed: 0   all_detected: True
```

**監査独自ミューテーション（更新後の基準に対して）**

| ID | 注入内容 | 検知 | 発火したガード |
|---|---|---|---|
| P1 | Phase 2 途絶述語 `>` → `>=` | ✓ | `test_no_frozen_segment_was_modified`、`test_outage_predicate_is_the_frozen_decision`、**`test_threshold_comparison_stays_strict[exactly_at-phase2]`** |
| P2 | `notify_comm_loss` の計数 | ✓ | `test_no_frozen_segment_was_modified`、**`test_event_counts_are_not_a_frame_denominator[phase2]`** |
| P3 | `CONTEXT_CHECKPOINT_FORMAT_VERSION` 定数 | ✓ | `test_no_module_level_statement_was_lost` |
| P4 | 新規凍結メソッド `state_memory_bytes` の改名 | ✓ | `test_no_frozen_segment_was_removed_or_renamed` 他 2 件 |
| P5 | 本PRが追加した `ctx_ok` HOLD 述語 | ✓ | `test_no_frozen_segment_was_modified` |
| P6 | 同一性指紋 `feature_order` の feed | ✓ | `test_no_frozen_segment_was_modified` |
| P7 | コアエンジン定数（対照） | ✓ | `test_no_frozen_file_was_modified_or_deleted[v5.2.3-product]` 他 3 件 |

**7 / 7 検知。** P1 と P2 が `[phase2]` アームでも捕まる点が重要である — 契約 §5 更新で追加されたパラメータ化は名称変更にとどまらず、**実際に検知能力を増やしている**。

## A7. 条件 7 — 最新 CI の失敗分類

`f9dd2dad` 上の 21 チェック中 **19 成功 / 2 失敗**。前回失敗していた 5 ジョブのうち **4 ジョブが成功に転じた**。

| ジョブ | `7488de57` | `f9dd2dad` |
|---|---|---|
| `guards` ×2 | failure ×2 | **success ×2** |
| `mutation` | failure | **success** |
| `phase2-context` ×2 | failure ×2 | **success ×2** |
| `gate2-full` | 1 failure / 1 success | 1 failure / 1 success |
| `acceptance` | failure | failure |

**残る 2 失敗の分類**

1. **`gate2-full` = 既知欠陥**（修正対象外）

```
FAILED tests/gate2/test_stage3_solver_budget.py::test_raising_the_budget_converges_and_improves_the_objective
message: STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT
status: 1   njev: 1049   nfev: 252809
```

同一 HEAD 上のもう一方の `gate2-full` は **364 passed** で成功している。試験が `maxfun` を 20 倍にしながら `maxiter: 1000` を据え置いたまま `success is True` を要求するため、どちらの上限が先に拘束するかがホストの BLAS 軌道で決まる（ここでは `njev: 1049`）。製品側の非決定性ではない。

2. **`acceptance` = 適格 CPU 割当問題**

```
AssertionError: No verified Optimized runner completed the contracts
```

`qualify` ジョブは **3/3 すべて成功**し成果物を提出したが、引かれた 3 ホストはいずれも `NSAD_GATE1_PATH: Standard` に解決した。

| ランナー | CPU | 経路解決 |
|---|---|---|
| gate1-host-1 | Intel Xeon 6975P-C | Standard |
| gate1-host-2 | Intel Xeon 6973P-C | Standard |
| gate1-host-3 | AMD EPYC 7763 | Standard |

適格ホストが 1 台も引かれなかったことによる失敗であり、製品コードは関与しない。同一製品バイト列に対して本QAの監査ブランチでは適格ホストが引かれ、`acceptance` が**成功**し Standard／Optimized ダイジェスト一致（`86267cd49caa2f8d…`）が確認されている。

**失敗 2 件はいずれも既知欠陥または適格 CPU 割当問題に限定される。新規回帰は 0 件。**

## A8. 観察（欠陥ではない／記録のみ）

- **O4（新規）**: `poly3_fast_scorer_factories(percentile: float = 99.0)` の既定値は `fit_context_conditioned_bundle` 経由では到達せず、非回帰試験のデータでは行使されない（D3 が検知されない理由）。F2（CUSUM ブロック定数 2000 の未行使）と同種の到達不能パラメータであり、P1 最終QAの整備項目に加えることを推奨する。
- **O5（新規）**: 旧試験名 `test_phase2_has_no_explicit_notification_api` が `doc/verification/v522_audit_basis_repair_and_integration_audit.md` の 2 箇所に残る。これは V5.2.2 当時の状態を記述した**過去の監査記録**であり、当時の事実として正しい。書き換えは履歴の改変になるため、**そのまま維持すべき**と判断する。ライブの契約文書・試験一覧表には旧名称は残っていない。
- **O1〜O3** は前段の報告のまま有効。

## A9. 引継ぎ事項（P1 最終QA前の整備案件として維持）

| 所見 | 状態 |
|---|---|
| **G3** | 未解消。`tests/public_api`（41 件）と T1〜T4 統合プローブ（30 件）はどの製品ワークフローにも含まれていない。本PRはワークフローを変更していない |
| **F1** | 未解消（G3 に包含） |
| **F2** | 未解消。`tests/numerical_contract/support.py` とフィクスチャは本PRで無変更。**O4 を同種事例として追加** |
| **F3** | 未解消。`tests/freeze_guards/_baseline_diff.py` は本PRで無変更 |
| **F4** | 未解消（レート層のみ）。Phase 2 では新規事例が増えないことを前段で実測済み |

## A10. 結論

**正式 GO。**

承認条件 1〜7 のすべてを独立に確認した。製品コードは前回承認対象とバイト同一であり、Phase 2 ダイジェスト `b942354ab664bdd8` とコアダイジェスト `f4af106cecb02f4d` が維持されている。G1 は `build` 未導入環境での実証をもって解消、G2 は `v5.2.3` タグ対象コミットへの固定・ダイジェスト assert・1e-7 相対のミューテーション検知をもって解消。凍結基準は Phase 2 を 123 セグメントで carve-out なしに再凍結し、コア基準・歴史的タグ・台帳を一切動かしていない。契約 §5 と番兵試験は 7 API で整合し、番兵は 8/8 発火する。ガード 70/70、M1〜M8 8/8、P1〜P7 7/7。最新 CI の失敗 2 件は既知欠陥と適格 CPU 割当問題に限定され、新規回帰はない。

G3 および F1〜F4（O4 を F2 の同種事例として追加）は P1 最終QA前の整備案件として維持する。

**本独立監査をここで終了する。** 最終承認は人間の判断に委ねる。製品コードの修正、既存試験の緩和、正式タグの変更、`main` へのマージはいずれも行っていない。

### 再現手順（追記分）

```bash
# 条件 1
git diff --name-status 7488de57 f9dd2dad
for p in lambda3_detector phase2_embedded validation pyproject.toml; do
  echo "$p $(git rev-parse 7488de57:$p) $(git rev-parse f9dd2dad:$p)"; done
git show f9dd2dad:context_conditioned_nsad/engine.py | sha256sum   # b942354ab664bdd8...

# 条件 2 (build を入れない venv で)
python3 -m venv v && v/bin/pip install -e . pytest      # `build` は入れない
v/bin/python -c "import importlib.util;assert importlib.util.find_spec('build') is None"
v/bin/python -m pytest \
 context_conditioned_nsad/tests/test_context_engine_lifecycle.py::test_wheel_only_separate_process_context_engine_restore -q

# 条件 3
pytest context_conditioned_nsad/tests/test_context_engine_lifecycle.py::test_mathematical_non_regression_against_v523_frozen_commit -q

# 条件 4・6
pytest tests/freeze_guards -q                                   # 70 passed
python tests/freeze_guards/mutation_suite.py <scratch> out.json  # M1-M8 8/8
```
