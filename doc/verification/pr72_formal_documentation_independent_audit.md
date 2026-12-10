# PR #72 正式技術文書 独立記述整合性監査報告書

| 項目 | 値 |
|---|---|
| 監査対象 | PR #72 head [`a66e3ce`](https://github.com/miosync-masa/NSAD/commit/a66e3ce89c2ad951a5752b62312c6491f6b6fdf2) |
| 基準 main | [`cc89287`](https://github.com/miosync-masa/NSAD/commit/cc892877e63a3080b7bddf575c0b965f155cbbb3) |
| 対象文書 | `doc/technical/mathematical_architecture_ja.md`・`doc/technical/product_specification_ja.md`・`doc/technical/public_model_builder.md`・`lambda3_detector/README.md` |
| 監査区分 | 記述整合性監査（製品の全面再QA・耐久試験・既承認の数学的非回帰試験の再実行は依頼により対象外） |
| 最終判定 | **条件付きGO**（F1・F2 の修正を条件とする。いずれも対象4文書内の本文修正のみで足り、製品コード・正式タグ・main への変更を要しない） |
| 監査環境 | 単一クラウドコンテナ、Python 3.13.18（wheel検証用 venv）、Node v22.23.5＋KaTeX（数式構文検証）、markdown-it-py＋table（GFM表構造検証） |

本監査は製品コードを変更していない。正式タグの作成・移動、main へのマージも行っていない。

---

## 0. 判定サマリ

| 依頼条件 | 結果 | 根拠の所在 |
|---|---|---|
| A. 数学的記述整合性 | **適合** | §1 |
| B. 製品仕様・API整合性 | **適合** | §2 |
| C. 実測値と主張の整合性 | **適合**（F2 を除く） | §3 |
| D. 文書としての完成度 | **不適合 3行**（F1） | §4 |
| E. 変更境界 | **適合** | §5 |

要修正: **F1**（重要度 中）・**F2**（重要度 低）。情報提供: **F3**・**F4**・**F5**。

---

## 1. 条件A — 数学的記述整合性

### 1.1 14章・21本の独立数式の維持 — バイト一致で確認

`mathematical_architecture_ja.md` は head で `## 1.`〜`## 14.` の14章・`###` 24節・`$$` 表示数式21本を持つ。基準 main も14章・21本であり、**両者から抽出した数式本体は md5 `89dd4d0324cba927e16abfeaef42ab41` でバイト一致**（`diff` 出力なし）。本PRは数式を一切改変していない。

表示数式の開始行（head）: 89, 99, 108, 118, 126, 134, 138, 146, 156, 168, 196, 205, 213, 221, 241, 283, 292, 329, 347, 352, 370。インライン数式は約361箇所。

### 1.2 数式・記号・次元・定数・演算順序と現行実装の一致

実装から直接読み出して照合した。すべて文書記述と一致する。

| 文書の記述 | 実装の実値 | 実装位置 |
|---|---|---|
| Jump 窓 5/20/50/200 | `window_sizes=(5,20,50,200)` | `streaming/jump_streaming.py` |
| Gradual 窓 50/200/500 | `(50,200,500)` | `streaming/gradual_streaming.py` |
| Drift 局所窓200・最小20 | `local_window=200, min_window=20`（未満はスコア0） | `streaming/drift_streaming.py` |
| 遅延幅20・再構成上限5、`r=max(1,min(5,q-1))` | `n_components=5, delay_window=20`、`k=max(1,min(self._n_components,Vt.shape[0]-1))` | `streaming/reconstruction_streaming.py` |
| 三次カーネル・係数1、`(vᵀy+c)³` | `degree=3, coef0=1.0`、`(inner+coef0)**degree` | `streaming/kernel_streaming.py` |
| 熟成ラグ56・リング容量128 | `RETRO_MATURATION_LAG=56`（`NSADStreamingEngine` クラス属性、`ContextConditionedNSADEngine` が継承）、`RETRO_CAP=128` | `gate2/streaming_engine.py:3274`, `:896` |
| `max(2W_l+W_s,128)` | `_buf_limit=max(2*long_capacity+short_capacity,128)`、`long_capacity=max(64,2*n_features)` | `gate2/streaming_engine.py` |
| CUSUM参照ブロック2,000行・履歴512/64行・最低120行 | `Z_ref_g2[i:i+2000]`、`Z_ref_g1[-512:]`/`Z_ref_g2[-512:]`/`ref_regimes[-512:]`/`gate2_history[-64:]`、`len(X)<120` で `ValueError` | `model_builder.py` |
| 相関クリップ0.995、z閾値4.0（ピークは+2.0）、1e-6下限（不活性座標は1.0 ⇒ `log η_j = 0`）、`max(W-n_3,1)`、同一レジーム3組以上 | `_RHO_CLIP=0.995`、`z_threshold=4.0` と `coupling_pair_peak > z_threshold+2.0`、`cnt>=3`、`dof=max(W-sum(counts>=3),1)`、`n_adj>=3`、`cand_ks=list(range(K)) if K<=12 else …` | `gate2/spatial_moment.py` |
| 参照スケッチ64点・履歴最大192件・`q*=max(0,1-min(1,1.25r))`・予備`H=2L`（`r>=0.35`で0）・ランク分岐 0.97/0.72/0.08/0.88 | `np.linspace(0.1,1.5,64)`、`deque(maxlen=192)`、`q_target=max(0.0,1.0-min(1.0,1.25*self.rate))`、`emerg_reserve=0.0 if self.rate>=0.35 else 2.0*block_len`、tier0/1/2 の各条件式 | `gate2/ortho_cusum.py` |
| `auto_suppressed` は構造上 `False` 固定、`True` で例外 | `auto_suppressed: bool = False` ＋ `if self.auto_suppressed: raise` | `gate2/episode_triage.py` |
| 途絶はID差が `max(3, round(multiplier))` 超過 | `id_gap > max(3, int(round(self.comm_loss_dt_threshold/self.expected_dt)))` | `gate2/streaming_engine.py:3588` |

### 1.3 Gate 1／Gate 2／Phase 2 の観測原理と責任分界

第2章の段階表（Gate 1=正常構造からの逸脱の多面観測／Gate 2=観測盲点の補完と構造分解／適応配分／エピソード管理）と第3.1節（Phase 2 は外部指令タグで条件付き正常参照を与える層）は、実装の責任分界と一致する。第6章が零空間と直交射影で両者の関係を定式化しており、「Gate 1 の一部が捨てる対向的変化を Gate 2 が拾う」という記述は `ortho_cusum.py` の Helmert 補空間実装に対応する。

### 1.4 数学的同一性と数値実装上の同一性の区別

第11.1節が明示的に分離している。「第4章の多項式カーネルとGMMの数学的定義は共通」「浮動小数点では同じ式でも一括行列演算と単行評価で丸め順序が変わり得る」「閾値反例を含む比較では凍結された単行の評価値を基準にする」「異なるCPU・依存版間のビット一致は保証範囲外」。`_optimized_gate1.py` は成分ごとの重み付き対数尤度を一度計算し `argmax`（レジーム）と `resp`（確信度）に共用しており、同節の記述および README の "reuses per-row GMM likelihoods" はいずれも正確である。

### 1.5 正準単行演算・二つの座標系・因果性・観測不能性

* **正準単行演算**（第11.1節）: V5.2.3 で Gate 1 のカーネル・GMM 実行時評価を1行単位に統一、参照の適合・校正は元のバッチ評価を使用。受入オラクルは単行 Standard。実装と一致。
* **二つの座標系**（第5.1節）: A経路は $y^A_t=W_k(z_t-\mu_k)$（白色化）、B経路は軸別正規化 $y^B_{t,j}$。「フル共分散での白色化が元のセンサ軸を混ぜる」ため両経路を持つという説明、および $W_k\tilde\Sigma_kW_k^\top=I$ が有限標本の実測共分散を厳密に $I$ にする意味ではない旨の留保は、`spatial_moment.py` の実装と整合する。
* **因果性**（第9章・9.1節）: 「ランク計算の**後**に今回値を履歴へ入れる」は `recent_prios` の更新順序と一致。オンライン因果性の定義（同一初期状態・参照・設定で時点 $t$ までの入力が一致する系列に対し、その時点までのリアルタイム観測が未来の違いに依存しない）が「物理原因の推定でも即時通知の保証でもない」と明記されている。
* **観測不能性**（第13章）: 不発火は不在の証拠にならないこと、56が受理観測の個数であり秒数でないこと、累積カウンタを瞬時状態量として扱わないこと、整合タグ＝無発火ではないことが列挙されている。

**条件A: 適合。**

---

## 2. 条件B — 製品仕様・API整合性

### 2.1 版の識別

| 識別子 | head の記述 | 実測・確認結果 |
|---|---|---|
| 正式凍結版 | `v5.2.3` → commit `e00697c0b26bf0e66d32d7fd9341b113a2f557b3`、annotated tag object `128758fcd738018c5a89aa7782f26a946f0109ac` | 一致 |
| P1承認済み実装 | `cc892877e63a3080b7bddf575c0b965f155cbbb3`（PR #70／#71 マージ済み） | 一致 |
| wheel 配布名 | `lambda3-detector 0.1.1` | ビルド実測で `lambda3_detector-0.1.1-py3-none-any.whl`（307,374 B）、`pip show` が Version 0.1.1 |

4文書間で `v5.2.3`・`e00697c0`・`cc892877` の記述は完全に一致する（出現数 math 2/1/1、spec 1/1/1、public_model_builder 1/1/1、README 1/1/1）。

### 2.2 checkpoint 指紋領域数 — wheel 実行で実測

インストール済み wheel から指紋を実測した。

* **コア checkpoint v3**: 返却キー10個のうち領域ダイジェストは**ちょうど6個** — `gate1_model_sha256`・`cusum_model_sha256`・`spatial_model_sha256`・`calibration_state_sha256`・`observation_config_sha256`・`feature_order_sha256`（他は `composite_sha256`・`schema_version`・`n_features`・`feature_names`）。
* **Phase 2 checkpoint v2**: 返却キー15個のうち領域ダイジェストは**ちょうど8個** — 上記6個＋`context_schema_sha256`・`context_models_sha256`（他は composite とメタ情報 `min_context_ref_frames`・`supported_context_tags`・`total_composite_regimes`）。

仕様書§6.1の6領域一覧（順序含む）、§10.7の①〜⑧、`public_model_builder.md` の「6領域/8領域指紋」、README の "six / eight" はすべてこの実測と一致する。形式文字列 `nsad_stateful_streaming_v3`・`nsad_v5.2.1_identity_v1`・`nsad_phase2_context_streaming_v2`・`nsad_phase2_context_identity_v1` も一致。

### 2.3 Standard／Optimized の適格条件

`gate2/execution_path.py` と仕様書§11.1が項目単位で一致する: `numpy 2.5.5`・`scipy 1.18.1`・`scikit-learn 1.9.1`・`numba 0.68.1`・`llvmlite 0.50.0`、BLAS `{"0.3.34.237.2","0.3.31.dev"}`、Python `{"3.12.14","3.13.18"}`、Linux/x86_64、CPU `AMD EPYC 9V74 80-Core Processor`、`array_api_dispatch` 無効、全プール1スレッド、`internal_api=="openblas"`、`architecture=="SkylakeX"`、`threading_layer=="pthreads"`、`det.gmm`／`det.floor_gmm` が full 共分散 float64 の `GaussianMixture`、`floor_pca` が `None` または `PCA` 型 — 充足時に `_optimized_gate1.likelihood` を読み込み `reason="validated"`。

### 2.4 公開APIシグネチャ・既定値・制約・コード例

* **シグネチャ**（実測と文書が完全一致）: `fit_frozen_reference(X_ref, *, feature_names, config=None)`、`fit_context_reference(X_ref, tags_ref, *, feature_names, config=None, min_context_ref_frames=200, scale_floor_ratio=0.05)`、`save_reference(bundle, path)`、`load_reference(path, *, expected_feature_names)`、`create_engine(self, *, seed_lookback=True, **settings)`、`CausalRateTransformer(*, feature_kinds, expected_sampling_interval, comm_loss_gap_multiplier=3.5, rate_time_unit=1.0)`、前処理 `notify_comm_loss(..., *, reason="receiver_timeout")`、Phase 2 `notify_comm_loss(current_timestamp, reason="heartbeat_timeout")`、`process_chunk`／`step_frame` 各2種、`save_checkpoint`／`load_checkpoint` 各2種（Phase 2 の `expected_supported_contexts` を含む）。
* **既定値**: `ReferenceFitConfig` の `K=1`・`percentile=99.0`・`unknown_ll_percentile=0.5`・`min_frames_per_regime=50`・`floor_holdout_fraction=0.25`・`random_state=0`、およびコンストラクタ既定値を含め**文書記載の22件すべてが実測値と一致**（コア `expected_sampling_interval=1.0`／Phase 2 `=10.0`、`wakeup_mode='E_adaptive_allocator'`、`extra_silent_audit_budget=0.02`、`target_total_budget=None`、`comm_loss_gap_multiplier=3.5`、`nonfire_exclude_gate1_binary=True`、`pass_unknown_to_cusum=True`、`enable_retrospective_v51_triage=True`、`saddle_frames=3`、`spike_hold_frames=2`、`echo_hold_frames=8`）。
* **状態ラベル**: コア8種＋`CONTEXT_UNSEEN_OR_THIN_HOLD` の計9種すべてが実際に出力される文字列として存在。内部名 `OP_REJECTED_DUPLICATE`・`OP_UNOBSERVABLE_MISSING` も確認。
* **コード例**: §4で wheel 単独環境により独立実行（実行結果は§4.3）。

### 2.5 解消済み課題が未実装項目として残っていないこと

§10.11 の区分は現状と一致する。

* **受入済み**行に移動済み: 公開参照構築、因果レート前処理、wheel単独・別プロセス復元、Phase 2ライフサイクルと専用 checkpoint v2、P1受入CI、nullable イベント時刻 — PR #66／#69／#71 で解消された項目が未実装側に残留していない。
* **未実装機能**の2項目は現コードで不在を再確認: 指令タグのデバウンス・最小滞留時間フィルタは `lambda3_detector/`・`context_conditioned_nsad/` の製品コードに該当実装なし（`stage0_cohort_join_and_context_audit.py` の dwell 集計は実験ハーネス側、`spatial_moment.py` の "short-dwell plants" は docstring の一般記述）。`QPS` 指令タグは製品コードに grep 一致0件。切替直後の発火上昇「約 `3.13倍`」は `central_hypothesis_probe.json` の `elevation_ratio_mean = 3.1333` と一致。
* **運用・評価上の制約**の誤報率 `M0: 21.1% → M2: 27.9% → M3: 44.6%` は一次記録の Strict Dev FAR `21.05%`／`27.87%`／`44.64%` と一致。

**条件B: 適合。**

---

## 3. 条件C — 実測値と主張の整合性

### 3.1 PR #64・#66・#69・#71 の独立監査報告およびJSONとの照合

| 文書の主張 | 一次記録 | 結果 |
|---|---|---|
| #64: Standard／実Optimized の数値契約各12件、OpenMP 1/4/8、M1〜M8 | `v523_freeze_preparation_approval.json`: `mutation_suite_local {detected 8, total 8, failed 0}`、`openmp_thread_counts_exercised [1,4,8]`。各12契約は `validation/optimized_gate1/reqa/README.md` L8（E2）が裏付け | 一致 |
| #66: 参照構築・校正、静的参照pickle、因果前処理、コアv3と配備を独立検証 | `pr65_pr50_independent_qa.json`: `verdicts {pr65: GO, pr50: GO}`、`change_scope`／`mathematical_nonregression`／`public_api_both_routes`／`wheel_only_restore`／`comm_loss_conservation`／`guard_reach_comparison`／`integrated_state_65_plus_50` を収録 | 一致（当該環境は `optimized_eligible=False`。文書は#66に Optimized 実測を帰属させていない） |
| #69 §2.7: 1,050,000フレーム／727.4秒／1,443.5 fps／4次元／500行チャンク／100回復元ビット一致 | `pr51_p1a_independent_qa.json` `B.endurance`: `frames 1050000`・`chunk 500`・`dimensions 4`・`seconds 727.4`・`frames_per_second 1443.5`・`save_restore_cycles 100`・`bit_identical_restores 100` | 一致 |
| #69 同測定の動的状態 307,420→309,655 B、傾き −0.0041 B/フレーム、RSS 257,052→259,228 KB、熟成キュー56 | 同JSON: `state_bytes_start 307420`・`state_bytes_end 309655`・`state_slope_bytes_per_frame -0.0041`・`rss_kb_start 257052`・`rss_kb_end 259228`・`retro_queue_depth_constant 56` | 一致 |
| #71: 公開API各46/46、統合プローブ各30/30、受入ダイジェスト一致、CI 21/21、変異検知20/20 | `pr70_p1_integrated_qa.json`: Standard・Optimized_real 各 `public_api_passed 46`・`probe_checks 30`・`probe_failed 0`・`accepted true`、digest `86267cd4…`、`ci_on_head {total 21, success 21, failure 0}`、`mutation {n_mutations 20, n_failed 0, all_detected true}` | 一致 |
| #71 C-2: 2,600行参照（DAY/NIGHT）・240行入力・239/239切断で不一致0・終端 `flush()` 後の診断/判定/通知 各1件 | 同JSON: `reference_rows 2600`・contexts `["DAY","NIGHT"]`・`rows 240`・`cuts_tested 239`（フィールド不一致0・イベント失敗0・診断連鎖失敗0）、`stage5_diagnosis {episodes 1, decisions 1, notifications 1, retro_episodes 1, primary_causes ["regime_disagreement_chimera"]}` | 一致 |

### 3.2 105万フレーム耐久試験・100回復元と239/239統合切断試験の測定条件の区別

両者は文書上で明確に分離されている。§7.3は耐久（#69・Phase 2・4次元・500行チャンク・105万フレーム・100回保存復元）と統合切断（#71・2,600行参照・240行入力・239切断）を別行に置き、直後に「受入と性能の根拠は別の測定である」と明記。数学的アーキテクチャ第12章末尾も「105万フレーム・100回復元の別測定と現場PoCの条件は製品仕様第7・8章を参照」として区別している。**混同はない。**

### 3.3 性能数値の測定環境・次元・対象経路・適用範囲

* **V5.2.1 §7.1**: 引用元（`v5.2.1` タグの `doc/explorations/v521_release_qa.md` §8.1）と行単位で一致 — 24.84 s／7.39 s、4,026／3,381 fps、単フレーム中央値 0.324／0.353 ms、p95 0.748／0.838、p99 1.97／3.49、観測最大 6.08／12.40、動的状態 537.5／1,627.9 KB、熟成キュー 56／56。測定条件の記述（独立検証コンテナ・単一プロセス・設定箇所でOMP/OpenBLAS/MKL各1スレッド・Eモード・追加監査率0.02・チャンク64・単フレームは最初の20,000フレームを `step_frame()`・両者は別計測）も引用元と一致する。「msはエンジン処理であり採取・待ち行列・通知整定・ネットワーク・外部配信の合算ではない」という範囲限定も適切。
* **F8**: 「長時間観測器 `0.4859`、統合試験 `0.4301`」は `tests/gate2/experiments/v52_longrun_1m.json` の `observer_only` 最終値 `0.4859` および `end_to_end_mixed/operational_summary/cumulative_equivalent_od2_fraction = 0.430075` に一致。「40%は設計目標でありCPU利用率の測定ではない」という限定も正しい。
* **SMD 2.53–4.38 MB**: `doc/explorations/v52_final_qa.md` L931 と一致。合成試験と入力・構成が異なり固定上限ではない旨の留保も適切。
* **PR #57 比較値**: 1,319→1,574（12次元）・1,573→2,265（38次元）は引用元 `validation/optimized_gate1/reqa/README.md` の該当行（`|12|64|1|1319|1574|…|`、`|38|64|1|1573|2265|…|`）と一致。測定条件（Python 3.13.18・BLAS各1スレッド・K=2・単一エンジンに64行・3反復の中央値）も引用元の記述どおり。**EPYC 9V74 の帰属も確定**: 同一 reqa 実行の `results/{Optimized,Standard}.json` が `AMD EPYC 9V74 80-Core Processor`／Python 3.13.18 を記録しており、かつ Optimized 列は適格判定がこのCPU文字列を厳密一致で要求するため、他CPUでは原理的に存在し得ない。なお `results/independent_verification/pr5657_throughput.json`（Intel Xeon コンテナ・12次元・chunk 64・3反復、中央値 main 2364.8／pr56 1134.2／pr57 1333.1）は**別測定**であり、その数値は4文書のいずれにも出現しない（混用なし）。
* **Phase 2 §10.9**: `engineering_profile.json`（`18c415c`）と一致 — チャンク別 1,251.4／2,439.6／2,563.6／2,597.8／2,711.4 fps（各24,000フレーム）、単フレーム 中央値 0.4349→`0.435`・平均 0.7343→`0.734`・p99 6.8425→`6.84`・p99.9 13.4094→`13.41`・最大 27.7074→`27.71` ms（2,950フレーム）、最終／初回比 0.996383→`0.996`、熟成キュー全プローブで56、200台の 435,908 B／台・合計 87,181,600 B→`87.18 MB`・エンジンヒープ 86,403,560→`86.40 MB`・ピーク 130,136,432→`130.14 MB`・集約 `160.3 fps`、静的バンドル 2,092,662 B→`2.09 MB`。KB/MB は一貫して十進表記。「収容台数の見積りに単一エンジンの frames/s を使ってはならない」という適用範囲の限定も引用元の結論どおり。
* **P1b**（数学的アーキテクチャ第12章）: 固定参照 `338cf6e` の報告書と全数一致 — `[s-256, s+60)` 全316フレーム有効、36台中適格33台、高負荷99窓（5,940フレーム対）・低負荷97窓（5,820フレーム対）・計11,760フレーム対、`M0`/`M1` は `max |diff| = 0`・$P(0,1)=P(1,0)=0$、`Raw-5D` 整合タグ発火率 100.00%／99.60% と持続窓 0.00%・台帳優越率 5.05%／3.09%、`Rate-5D` 整合タグ 26.13%／6.94%・持続窓 39.39%（39/99、逆 0/99）／14.43%（14/97、逆 1/97）、クリーン初期状態 14.93%。窓数×60＝フレーム対数の内部整合も成立。

### 3.4 数学的保証・実験的確認・実設備PoC未検証事項の区別

第12章の不変条件表が各行に適用範囲を明記している（例: 平均観測器の零空間は「生スコアの不変性。レジーム割当・レジーム別閾値・最終判定の不変性ではない」、追加監査の接頭辞予算は「全診断・CPUの予算ではない」、チャンク境界・復元は「独立検証の固定条件で確認。すべての実機入力を網羅したわけではない」）。仕様書§10.11（未実装／未検証）・§10.11.1（D1〜D6 の現場確定項目）・第13章（観測可能性と適用範囲）が未検証事項を独立に列挙している。**三者の区別は維持されている。**

### 3.5 技術的成果の記述水準

過大記述・過小記述のいずれも認められない。V5.2 の105万フレーム試験について「全105万フレームを非中断実行とビット比較した証拠ではない」、P1b の McNemar 検定について「対の非対称性を表す記述指標にとどまり独立標本に基づく確証とは扱わない」、Phase 2 スループットについて「Carbon の 3,380.9 frames/s と同じ桁だがこれは再現ではない」、P1b について「条件付き正常性の記述能力を示す命題であり実障害に対する優越性とは別の命題」といった留保が、いずれも一次記録の自己限定と一致している。

**条件C: F2 を除き適合。**

---

## 4. 条件D — 文書としての完成度

### 4.1 4文書間の横断整合性

用語・版・仕様・数値の横断照合で矛盾は検出されなかった。`v5.2.3`／`v5.2.1`／`e00697c0`／`128758fc`／`cc892877`／`lambda3-detector 0.1.1`／`nsad_stateful_streaming_v3`／`nsad_phase2_context_streaming_v2`／`nsad_v5.2.1_identity_v1`／`nsad_phase2_context_identity_v1`／6領域・8領域／`CONTEXT_UNSEEN_OR_THIN_HOLD`／`RETRO_MATURATION_LAG=56`／1,443.5 fps／105万フレーム／239／2,600行／46・30／1,319・1,574・1,573・2,265／EPYC 9V74／依存版5件 — すべて出現する文書間で同一の値・同一の意味で用いられている。README（英語）は "six / eight regions" と対応する。

### 4.2 相対リンク・アンカー・固定Git参照

* 4文書の**ローカルリンク・アンカー104件を解決し、破損0件**。
* **固定Git参照31件すべてが解決し、参照先パスが当該コミットに存在**（`18c415c7`・`338cf6e0`・`3a727768`・`4c3d375f`・`5a09063b`・`b34a08f4`・`f25802cc`・`v5.2.1`→`24d47b395d2a`）。
* 外部 http リンク52件（うちGitHub固定42件）。PR #35／#41／#43 のリンクは解決しいずれもマージ済み。

### 4.3 READMEと公開APIの掲載例 — wheel単独環境で独立確認

PR head から `python -m build` で sdist→wheel を生成し（`lambda3_detector-0.1.1-py3-none-any.whl` 307,374 B、`lambda3_detector-0.1.1.tar.gz`）、リポジトリ外のディレクトリに作った新規 venv へ文書記載のコマンドをそのまま適用した。

* `pip install ./lambda3_detector-0.1.1-py3-none-any.whl` → 成功。`pip check` 終了コード0。`pip show` が Version 0.1.1。
* `lambda3_detector`・`context_conditioned_nsad` は site-packages から import。`tests` および `tests.smd` は `ModuleNotFoundError`（wheel単独であることの確認）。
* `public_model_builder.md` の `p1_quickstart.py`: `NSAD_GATE1_PATH=Standard … -I p1_quickstart.py save demo-state` → `Standard Standard`、終了コード0。`resume` も `Standard Standard`、終了コード0。スクリプト内の全 assert が成立（`phase_out.operational_status[90-CUT] == "CONTEXT_UNSEEN_OR_THIN_HOLD"`、`chunk.comm_loss_events[0]["timestamp"] is None` を含む）。生成物 `core-reference.pkl`・`core.ckpt`・`phase2-reference.pkl`・`phase2.ckpt`・`rates.pkl`・`input-events.jsonl`。
* イベントログは厳格JSON 3行で、中央行は `{"status": "COMM_LOSS_GAP", "frame_id": 88, "timestamp": null, "previous_frame_id": 79, "previous_timestamp": 79.0, "reason": "recovery_after_notification", "source": "rate_preprocessor"}` — 文書記載の `timestamp: null` 契約が実際に再現された。
* README クイックスタート → `Standard 32`、終了コード0。

**両例とも文書記載どおりに動作する。**

### 4.4 外部文献 — 到達不能と文献不存在の区別

本セッションのネットワークポリシーは `projecteuclid.org`・`academic.oup.com`・`linkinghub.elsevier.com`・`pubmed.ncbi.nlm.nih.gov` へのトンネルを拒否する（agent proxy 403 connect_rejected）。したがって HTTP 403／000 は**到達不能**であり、文献の不存在ではない。これを次の方法で決定的に分離した。

リダイレクトを追わずに `doi.org` へ問い合わせると、3件すべてが **HTTP 302** を返し（故意に作った存在しないDOIは 404）、`Location` ヘッダが正しい書誌を指す。

| DOI | 302 Location | 判定 |
|---|---|---|
| `10.1214/aos/1176344136` | `…/annals-of-statistics/volume-6/issue-2/Estimating-the-Dimension-of-a-Model/…` | Schwarz (1978) と表題一致・**登録あり** |
| `10.1093/biomet/41.1-2.100` | `academic.oup.com/biomet/article-lookup/doi/10.1093/biomet/41.1-2.100` | Biometrika, Page (1954)・**登録あり** |
| `10.1016/S0047-259X(03)00096-4` | `linkinghub.elsevier.com/retrieve/pii/S0047259X03000964` | JMVA, Ledoit–Wolf (2004)・**登録あり** |

第4文献は PubMed 経由で独立確認した（PMID 16646851 = Schäfer & Strimmer (2005), *Stat Appl Genet Mol Biol* 4:Article32, DOI `10.2202/1544-6115.1175`）。文書の記載と一致する。**3件の403は到達性の問題のみで、文献は実在し正しく引用されている。**

### 4.5 GitHub上での数式レンダリング・Markdown構造・表の可読性

* **数式構文**: 4文書から抽出した**399式（表示21・インライン378）すべてが KaTeX で構文エラーなく解析**された。表示数式は21本すべてが独立行の `$$` で開閉され、行内に混在する `$$` はない。インライン数式に空白で囲まれた区切り子（GitHub が数式と認識しない形）はない。
* **コードフェンス**: 4文書すべてで対応が取れている。
* **表構造**: ヘッダ列数と各行のセル数を全表で照合した結果、**3行で不一致**（F1）。他の表はすべて整合。
* **表示数式の前の空行**: 21本のうち18本は直前が本文行（空行なし）。これは main と同一の様式であり本PRによる変更ではない。GitHub 実レンダラでの確認は、本セッションで `POST /markdown` が拒否されるため未実施（§6参照）。

**条件D: F1 の3行で不適合。それ以外は適合。**

---

## 5. 条件E — 変更境界

### 5.1 指定4文書以外の変更ゼロ

`git diff --name-status cc892877 a66e3ce` は次の4件のみを返す。

```
M doc/technical/mathematical_architecture_ja.md    45+ /  24-
M doc/technical/product_specification_ja.md        59+ / 163-
M doc/technical/public_model_builder.md           171+ / 167-
M lambda3_detector/README.md                       87+ / 626-
```

製品コード・試験・ワークフロー・結果ファイル・事前登録・歴史的監査記録のいずれも変更されていない。**適合。**

### 5.2 歴史的監査記録・正式タグ・製品コード・試験条件の不変性

* 正式タグは凍結マニフェストの値に解決する: `v5.2-frozen`→`44ad3bfb4120e32b92b086f3521504468e12f8dc`、`v5.2.1`→commit `24d47b395d2add8e4791f4c248a885f44d0684e7`／annotated `ede4d020fb44c54fc92c55c5d9cb0cb496b5226e`、`v5.2.3`→commit `e00697c0b26bf0e66d32d7fd9341b113a2f557b3`／annotated `128758fcd738018c5a89aa7782f26a946f0109ac`。**移動なし。**
* `doc/verification/`・`doc/preregistrations/`・`results/`・`tests/`・`validation/` に変更はない（5.1の差分が4件のみであることから従う）。
* 製品コードのダイジェストは不変: コア `gate2/streaming_engine.py` = `f4af106cecb02f4d`、Phase 2 `context_conditioned_nsad/engine.py` = `b942354ab664bdd8`、`preprocessing.py` = `3d16888fdb127680`。

**条件E: 適合。**

---

## 6. 指摘事項

### F1 — GFM表内の未エスケープ `|` により表セルの内容が描画時に消失（重要度: **中** / 要修正）

**対象箇所（3行）** — 生のMarkdownを表セルに置くと同じ問題を再現するため、コードブロックで示す。

```text
[1] doc/technical/mathematical_architecture_ja.md:409
    記述 : | 単一文脈の凍結コア帰着（Phase 2外部層） | $|\mathcal C_{\mathrm{sup}}|=1$ かつ未支持フレームがない … |
    描画 : 第2セルが「$」のみ。単一文脈凍結コア帰着の不変条件の説明全文が消失。

[2] doc/technical/mathematical_architecture_ja.md:410
    記述 : | 無条件方式の指令タグ不変性（Phase 2負の対照） | … 厳密に不変（`max |diff| = 0`） |
    描画 : 「… 厳密に不変（`max」で切断。max |diff| = 0 の主張が消失し、閉じないバッククォートが残る。

[3] doc/technical/product_specification_ja.md:293
    記述 : | 負の対照（`M0`・`M1`） | 全 `11,760` フレーム対・両特徴空間でタグ変更に対し完全不変（`max |diff| = 0.0`、選択的発火率 `0.00%`） |
    描画 : 「… 完全不変（`max」で切断。max |diff| = 0.0 と選択的発火率 0.00% が消失。
```

**実装根拠** — GitHub Flavored Markdown 仕様 §4.10（Tables, extension）は、セル内容にパイプを含める場合 `\|` によるエスケープを必須とし、**これはコードスパン内でも適用される**（パイプの分割はインライン解析より先に行われる）。ヘッダ列数を超えたセルは破棄される。準拠実装（markdown-it + table 拡張）で再現確認: 上記3行はいずれもヘッダ2列に対し**4セル**に分割され、第3・4セルが破棄された。

**修正案**（同実装で正しい描画を確認済み）

* `mathematical_architecture_ja.md:409`: `$|\mathcal C_{\mathrm{sup}}|=1$` → `$\lvert\mathcal C_{\mathrm{sup}}\rvert=1$`
* `mathematical_architecture_ja.md:410`: `` `max |diff| = 0` `` → `` `max \|diff\| = 0` ``
* `product_specification_ja.md:293`: `` `max |diff| = 0.0` `` → `` `max \|diff\| = 0.0` ``

**備考** — 3行はいずれも基準 main と同一内容であり本PRによる新規混入ではないが、`:409` の行は本PRで再出力されている。正式技術文書として確定する前の修正が妥当。なお本PRが新規に追加した `M3` 行（第3.1節）は数式内で `\mid` を用いており、この問題を回避している。

### F2 — `M3` のモデルサイズ膨張値が一次記録と矛盾（重要度: **低** / 要修正）

**対象箇所** — `doc/technical/product_specification_ja.md:243`

> `M3`（`K_per_context='auto'`）は、補助実障害データでのクリーン別個体発火率悪化（`44.6%`）とモデルサイズ膨張（`7.84 MB → 19.44 MB`）が確認されたため本番適用対象外（NO-GO）とする。

**実測根拠** — 一次記録（`doc/explorations/alibaba_context_conditioned_nsad_results.md` §3.3、ロック済み `C5_phase_x_batch_tier`・独立確認36台）の「凍結モデルサイズ（平均 KB）」は `M0` 5,921.4／`M1` 5,943.4／**`M2` 7,836.0**／**`M3` 7,906.4**。すなわち `7.84 MB`（文書の前段値と一致）に対する `M3` は `7.91 MB`、差は **+0.9%** である。補助コホートの機械可読記録でも `M2` 平均 7.91／8.01 MB に対し `M3` 平均 7.97／8.07 MB（`new36_evaluation.json`／`existing36_reevaluation.json`、各72件）。**リポジトリ内の全 `model_footprint_bytes` 記録の最大値は 13.5 MB であり、`19.44 MB` に相当する記録は存在しない。** 一次記録が挙げる `M3` NO-GO の根拠は、複合レジーム過剰細分化（平均 `15.33` 個）、v2017 無故障ピア誤報率 `44.64%`、遷移エコー `2,287` 件であり、モデルサイズは根拠に含まれていない。

**修正案**

> `M3`（`K_per_context='auto'`）は、補助実障害データでのクリーン別個体発火率悪化（`44.6%`）と複合レジームの過剰細分化（平均 `15.33` 個・遷移エコー `2,287` 件）が確認されたため本番適用対象外（NO-GO）とする。なおモデルサイズ自体はほぼ変わらない（`7,836.0 KB → 7,906.4 KB`）。

**備考** — 本PRの変更範囲外の既存文。`M3` NO-GO の結論自体は他の根拠で十分に成立しており、製品判断・契約・性能主張への影響はない。

### F3 — 引用先報告書の参照フレーム数が機械記録と不一致（重要度: **情報** / 文書側は修正不要）

§10.9 の「参照 `4,800` フレーム」は**正しい**。`engineering_profile.json` の `measurement_conditions.reference_frames = 4800` は `int(len(ref.X))` として出力され、ハーネスは `reference_stream(seed=20261208, per_tag=1600)` を3運転条件（`BATCH`／`IDLE`／`ONLINE`）に対して構成するため 3×1,600=4,800 となる。一方、同節が引用する Phase 2 独立検証報告書 §8（`18c415c`）の本文は「参照 6,400 フレーム」と記述している。

文書側の修正は不要。歴史的監査記録は不変条件により変更しないため、**報告書本文の誤記を新規欠陥として研究開発部門へ返す**。読者の混乱を避けるため、§10.9 に「機械可読記録の `reference_frames` に従う」旨の一句を加えることは任意。

### F4 — 動的状態範囲の下限（重要度: **情報** / 修正不要）

§10.9 の `452.1–472.8 KB` は引用元報告書 §8.3 の `452,088〜472,781 B` の十進KB換算として厳密に一致する。ただし `engineering_profile.json` の12プローブ中の実測最小は `451,945 B`（451.9 KB）で、報告書は最終プローブ値を下限に採っている（差 0.03%）。有界性の結論には影響しない。

### F5 — `§10.11.1` の表ヘッダ（重要度: **情報** / 修正不要）

`| #71 | 現場で確定する項目 |` はPR番号が列見出しとして描画される。内容は正しいが、`| # | 現場で確定する項目（#71） |` 等のほうが表として読みやすい。

---

## 7. 最終判定

**条件付きGO。**

正式技術文書として、数学的記述（条件A）・製品仕様とAPI（条件B）・実測値の裏付け（条件C）・変更境界（条件E）はいずれも適合する。数式21本はバイト一致で維持され、6領域／8領域の指紋・22件の既定値・8件のシグネチャ・Optimized 適格条件は実測値と一致し、引用された性能数値はすべて一次記録に遡って確認できた。外部文献3件の403は到達不能であって文献不存在ではないことを `doi.org` の 302 で分離確認し、掲載コード例2件は wheel 単独環境で独立に実行成功した。

承認の条件は次の2点である。いずれも対象4文書内の本文修正のみで足り、製品コードの変更・正式タグの変更・main へのマージを要しない。

1. **F1**: 3行の表セル内パイプをエスケープする（内容が描画時に消失するため）。
2. **F2**: `M3` のモデルサイズ膨張値を一次記録に合わせる（`19.44 MB` を裏付ける記録が存在しないため）。

F3 は報告書側の誤記として研究開発部門へ返す。F4・F5 は情報提供で修正を要しない。

## 8. 本監査で未実施の事項

* 製品の全面再QA・耐久試験・既承認の数学的非回帰試験の再実行（依頼により対象外）。
* **GitHub 実レンダラによる確認**: 本セッションは `POST /markdown` がリポジトリスコープ外として拒否されるため、GitHub 自身のレンダラを呼び出せない。表構造と数式構文は GFM 仕様および準拠実装（markdown-it + table、KaTeX）で検証した。F1 は GFM 仕様が定める挙動であり実装依存ではない。表示数式21本中18本が直前に空行を持たない様式については、main と同一であることを確認したうえで実レンダリング確認を**未実施**として残す。
* 外部文献本文の取得（`projecteuclid.org`・`academic.oup.com`・`linkinghub.elsevier.com`・`pubmed.ncbi.nlm.nih.gov` が本セッションのネットワークポリシーで到達不能）。登録の実在と書誌の一致は `doi.org` の 302 および PubMed で確認済み。

---

# 追補 — PR #72 修正差分の独立最終再監査

| 項目 | 値 |
|---|---|
| 前回監査 head | [`a66e3ce`](https://github.com/miosync-masa/NSAD/commit/a66e3ce89c2ad951a5752b62312c6491f6b6fdf2) |
| 再監査 head | [`3535a49`](https://github.com/miosync-masa/NSAD/commit/3535a49739503c68ed450fe7b136244e8e7df0a8) |
| 基準 main | [`cc89287`](https://github.com/miosync-masa/NSAD/commit/cc892877e63a3080b7bddf575c0b965f155cbbb3) |
| 最終判定 | **正式GO** |

既承認かつ本差分で変更されていない範囲（数学記述・API・性能記述・掲載コード例）の監査証拠は上記本文から継承する。全面再監査は実施していない。

## R.0 判定サマリ

| 承認条件 | 結果 |
|---|---|
| 1. F1：GFM表3箇所の全セル内容が欠落なく表示される | **適合** |
| 2. F2：M3モデルサイズ訂正値が一次記録と一致する | **適合** |
| 3. F3：参照4,800フレームの訂正注記が正確で、歴史的報告書が未改変 | **適合** |
| 4. `lambda3_detector/README.md` が基準mainとバイト一致 | **適合** |
| 5. `package_reference.md` への移設に内容欠落・リンク破損がない | **適合** |
| 6. 直下READMEから現行版と歴史版が明確に識別できる | **適合** |
| 7. 製品コード・凍結ガード・マニフェスト・正式タグが不変 | **適合** |
| ガード・試験（P1b／全凍結ガード／Phase 2） | **全件成功** |

## R.1 修正差分の範囲

`a66e3ce` → `3535a49` の変更は5ファイル。基準 main からの全体差分も同じ5ファイルで、いずれも文書である。

```
M  README.md                                      +5 / -0
M  doc/technical/mathematical_architecture_ja.md
A  doc/technical/package_reference.md             +118
M  doc/technical/product_specification_ja.md
M  lambda3_detector/README.md                     （main へ復元）
```

数学文書と仕様書に対する実質的な変更は次の4点のみで、巻き込み変更はない。

1. `mathematical_architecture_ja.md:409` — `$|\mathcal C_{\mathrm{sup}}|=1$` → `$\lvert\mathcal C_{\mathrm{sup}}\rvert=1$`（F1）
2. `mathematical_architecture_ja.md:410` — コードスパン内のパイプを `\|` にエスケープ（F1）
3. `product_specification_ja.md:293` — 同様にエスケープ（F1）
4. `product_specification_ja.md:243` — M3 NO-GO 根拠の記述を一次記録に合わせて改訂（F2）、および §10.9 への参照フレーム数訂正注記の追加（F3）

## R.2 条件1 — F1：表セルの欠落解消

3箇所を GFM 準拠実装（markdown-it + table 拡張）で描画し、ヘッダ2列に対していずれも**2セルが完全な内容で描画**されることを確認した。

```text
mathematical_architecture_ja.md:409 → 2 cells
  [2] $\lvert\mathcal C_{\mathrm{sup}}\rvert=1$ かつ未支持フレームがない single_passthrough 条件では …（全文表示）
mathematical_architecture_ja.md:410 → 2 cells
  [2] … 任意のタグ置換で全スコア・判定・台帳が厳密に不変（<code>max |diff| = 0</code>）
product_specification_ja.md:293     → 2 cells
  [2] 全 11,760 フレーム対・両特徴空間で完全不変（<code>max |diff| = 0.0</code>、選択的発火率 0.00%）
```

`\|` はコードスパン内でパイプとして正しく表示され、`\lvert`／`\rvert` は数式として正しく解釈される。

さらに対象6文書（上記5件＋`public_model_builder.md`）の全表を走査し、**データ行248行すべてでヘッダ列数とセル数が一致**（不一致0）することを確認した。前回監査で検出した3行以外に同種の欠落は存在しない。

## R.3 条件2 — F2：M3モデルサイズ訂正値

修正後の記述（`product_specification_ja.md:243`）は次のとおり。

> `M3`（`K_per_context='auto'`）は、補助実障害データでのクリーン別個体発火率（`44.6%`）と、複合レジームの過剰細分化（平均 `15.33` 個、遷移エコー `2,287` 件）の観測に基づき本番適用対象外（NO-GO）とする。凍結モデルサイズの平均は `M2` の **7,836.0 KB** から `M3` の **7,906.4 KB** へ約 **0.9%** 増加した。

一次記録 `doc/explorations/alibaba_context_conditioned_nsad_results.md` との照合結果。

| 記述値 | 一次記録 | 所在 | 判定 |
|---|---|---|---|
| `M2` 7,836.0 KB | `266.6 / 7,836.0` | §3.3 凍結モデルサイズ行 | 一致 |
| `M3` 7,906.4 KB | `349.8 / 7,906.4` | §3.3 同行 | 一致 |
| 約 +0.9% | 7,906.4 ÷ 7,836.0 = 1.00899 | 算出 | 一致 |
| 複合レジーム平均 `15.33` 個 | 平均総レジーム数 `15.33` | §3.3 | 一致 |
| 遷移エコー `2,287` 件 | `transition_echo` エピソード数（8台計）`2,287` | §3.4 | 一致 |
| クリーン別個体発火率 `44.6%` | Strict Dev FAR `44.64%` | §3.2 相当表 | 一致 |

誤りであった `19.44 MB` は対象6文書から完全に消えている（全文走査で出現0）。NO-GO 根拠は一次記録自身が挙げる根拠に置き換わり、引用先として §3.3–3.4 を指すリンクが追加され、解決する。モデルサイズの記述は根拠から事実の補足へ位置づけが変わっており、`§10.9` の静的バンドル `7.84 MB`（= 7,836.0 KB、`M2`）とも整合する。

## R.4 条件3 — F3：参照フレーム数の訂正注記

追加された注記（`product_specification_ja.md:304`）は次のとおり。

> **参照フレーム数の訂正注記（F3）**　引用先の独立検証報告書 §8 にある「6,400フレーム」は誤記。測定時の一次記録 `measurement_conditions.reference_frames` は **4,800フレーム**（BATCH・IDLE・ONLINEの各1,600フレーム）であり、本節はこの値を採用する。

注記の各要素を検証した。

* `engineering_profile.json`（`18c415c`）の `measurement_conditions.reference_frames` は **4800**。
* 同ハーネスは `reference_stream(seed=20261208, per_tag=1600)` を構成し、`measurement_conditions.operating_conditions` は `["BATCH","IDLE","ONLINE"]` の3条件。3 × 1,600 = 4,800 であり、注記の「各1,600フレーム」も正確。
* 出力値は `int(len(ref.X))` として記録されるため、一次記録が適合に用いた実フレーム数である。

**歴史的報告書の不変性**: `doc/verification/` 配下は本差分で一切変更されていない（R.6 のファイル一覧より）。引用先報告書 `nsad_v521_phase2_independent_verification_report.md` は固定コミット `18c415c` 参照のままであり、改変されていない。誤記は文書側の注記で正しく打ち消され、歴史的記録は原形を保っている。

## R.5 条件4・5・6 — 凍結パッケージREADMEの保全と移設

### 条件4 — バイト一致

| 対象 | md5 |
|---|---|
| `3535a49:lambda3_detector/README.md` | `bd53c505f2fe4ca5d912f8d9e5286bf8` |
| `cc892877:lambda3_detector/README.md`（基準main） | `bd53c505f2fe4ca5d912f8d9e5286bf8` |
| `e00697c0:lambda3_detector/README.md`（v5.2.3タグ時点） | `bd53c505f2fe4ca5d912f8d9e5286bf8` |
| `a66e3ce:lambda3_detector/README.md`（前回監査時の改稿版） | `d6123b8d2db2ab43334768399b718b96` |

基準 main とバイト一致し、かつ正式凍結版 `v5.2.3` 時点とも一致する。`git diff` も空。**適合。**

### 条件5 — 移設の内容欠落とリンク破損

`a66e3ce:lambda3_detector/README.md`（118行）と `3535a49:doc/technical/package_reference.md`（118行）を比較した。

* **リンク先URLのみを伏せた本文は完全一致**（機械判定）。移設による文章・表・数値・コード例の欠落はゼロ。
* リンク本数は双方 **37件**、リンクテキストも完全一致。
* 差分は相対パスの付け替えのみ（`../doc/technical/` → 同階層、`../doc/verification/` → `../verification/`、`model_builder.py` → `../../lambda3_detector/model_builder.py` 等）。
* 移設後の **37件のローカルリンクすべてがパス解決**（破損0）。

**適合。**

### 条件6 — 現行版と歴史版の識別

直下 `README.md` に次の節が追加された。

> **Package documentation**
> - P1-approved implementation based on the V5.2.3 freeze, with public APIs, deployment and recovery. [Current package reference](doc/technical/package_reference.md)
> - V5.2.1 package reference for historical reproduction. [Historical package README](lambda3_detector/README.md)

2件のリンクはいずれも解決する。版の識別は各文書自身の冒頭でも二重に担保されている。

| 文書 | 自己識別 | 版の識別子 |
|---|---|---|
| `doc/technical/package_reference.md` | 「Lambda³ NSAD package reference」 | `v5.2.3` / `e00697c0…` / 注釈タグ `128758fc…` / P1承認源 `cc892877…` / wheel `0.1.1` |
| `lambda3_detector/README.md` | 「`lambda3_detector` — NSAD V5.2.1 Package Reference」 | `v5.2.1` / `24d47b3…` / 実装 `5870e9f…`（`v5.2.1-preprod`）/ 数学コア `v5.1-frozen` |

横断走査でも、歴史版には `v5.2.3`・`e00697c0`・`cc892877` が出現せず（`v5.2.1` が10箇所）、現行版のみが P1 承認版の識別子を持つ。混同の余地はない。**適合。**

## R.6 条件7 — 不変性

基準 main からの変更ファイルは次の5件のみで、すべて文書である。

```
M  README.md
M  doc/technical/mathematical_architecture_ja.md
A  doc/technical/package_reference.md
M  doc/technical/product_specification_ja.md
M  doc/technical/public_model_builder.md
```

`lambda3_detector/`（READMEを除く）・`context_conditioned_nsad/`・`tests/`・`validation/`・`results/`・`.github/`・`doc/verification/`・`doc/preregistrations/`・`pyproject.toml` は**いずれも変更なし**。

### 正式タグ

| タグ | commit | タグオブジェクト |
|---|---|---|
| `v5.1-frozen` | `23565560c13d93a836f803e616cac51e12c644ab` | `32a30bcf57e7e2fb931a39dd20097e2adab51ea4` |
| `v5.2-frozen` | `44ad3bfb4120e32b92b086f3521504468e12f8dc` | （軽量タグ） |
| `v5.2.1` | `24d47b395d2add8e4791f4c248a885f44d0684e7` | `ede4d020fb44c54fc92c55c5d9cb0cb496b5226e` |
| `v5.2.1-preprod` | `5870e9f6f4031df3565b5abad7d7fa749802dbda` | `e077a5f898f0bcf3fc0d80e565452067c5d832b8` |
| `v5.2.3` | `e00697c0b26bf0e66d32d7fd9341b113a2f557b3` | `128758fcd738018c5a89aa7782f26a946f0109ac` |

すべて凍結マニフェストの値に解決し、移動していない。

### 製品コードのダイジェスト（SHA-256 先頭16桁）

| ファイル | ダイジェスト |
|---|---|
| `lambda3_detector/gate2/streaming_engine.py` | `f4af106cecb02f4d` |
| `context_conditioned_nsad/engine.py` | `b942354ab664bdd8` |
| `lambda3_detector/preprocessing.py` | `3d16888fdb127680` |
| `lambda3_detector/model_builder.py` | `8fa5f70c292b2145` |
| `lambda3_detector/gate2/execution_path.py` | `cda6561154e08e1c` |

**適合。**

## R.7 ガードと試験の実行結果

再監査 head `3535a49` のワークツリーで実行した。

| 対象 | 結果 |
|---|---|
| 全凍結ガード `tests/freeze_guards/` | **72 passed** |
| ├ `test_p1b_baseline.py`（P1b関連ガード） | **6 passed** |
| ├ `test_frozen_segments.py` | 12 passed |
| ├ `test_frozen_tree.py` | 7 passed |
| ├ `test_release_provenance.py` | 20 passed |
| ├ `test_comm_loss_invariants.py` | 14 passed |
| └ `test_comm_loss_accounting.py` | 13 passed |
| Phase 2 `context_conditioned_nsad/tests`（CI `phase2-context` 定義） | **57 passed** |
| Phase 2 `phase2_embedded/tests`（CI `phase2-embedded` 定義） | **16 passed** |
| `independent_verification/test_causal_invariants.py`（CI `causal-invariants`） | **21 passed** |
| `tests/probes/test_contextual_mechanism.py`・`tests/public_api/`・`tests/numerical_contract/` | **62 passed** |

`phase2_embedded/tests` は独立パッケージであり、`PYTHONPATH` に `phase2_embedded` を含めない起動では `ModuleNotFoundError: No module named 'phase2'` で収集に失敗する。これは監査側の起動方法の問題であり、基準 main でも同一に再現し、正しい起動では head・基準 main とも 16 passed である。差分とは無関係。

## R.8 継承した監査証拠と再確認した不変量

`public_model_builder.md` は `a66e3ce` から変更されていないため、wheel単独環境での掲載コード例2件の独立実行成功（終了コード0、`timestamp: null` 契約の再現を含む）をそのまま継承する。API・既定値・指紋領域数・性能記述の照合結果も同様に継承する。

変更された文書については次を再確認した。

* **数式の維持**: 数学文書の章数14・表示数式21本は不変で、数式本体は基準 main・前回監査head・再監査head の三者で**バイト一致**（本監査の抽出器による md5 `14a05350c8c378185457fcc405a28a5e`）。節数は21→24に増えており、これは本PRが追加した解説節による。
* **数式構文**: 対象6文書から抽出した **553式（表示21・インライン532）すべてが KaTeX で構文エラーなく解析**。`\lvert`／`\rvert` を含む。
* **構造**: 6文書すべてでコードフェンスと `$$` の対応が取れ、インライン数式の区切り子が奇数個になる行はない。
* **リンク・アンカー**: 6文書のローカルリンク・アンカー **152件中149件が解決**。
* **横断整合**: `v5.2.3`・`e00697c0`・`128758fc`・`cc892877`・`0.1.1`・checkpoint形式名・6領域／8領域・`1,443.5`・`239`・`EPYC 9V74` は出現する文書間で同一の値・同一の意味で用いられている。

## R.9 残る情報提供事項（本PRの範囲外・修正不要）

直下 `README.md` のローカルリンク3件が解決しない。

```text
doc/paper/paper_v2_outline.md
doc/paper/abstract.md
doc/paper/paper_draft.md
```

`doc/paper/` 配下には `claim_evidence_map.md` と `scoreboard.md` のみが存在する。3件はいずれも**基準 main に同一の形で存在**し（本PRの `README.md` 変更は Package documentation 節の5行追加のみ）、`package_reference.md` への移設とも無関係である。条件5の範囲外として情報提供にとどめる。

前回監査の F4（動的状態範囲の下限が最終プローブ値であること）および F5（`§10.11.1` の表ヘッダ）は、いずれも修正不要の情報提供として据え置く。

## R.10 最終判定

**正式GO。**

承認条件7件すべてが適合し、P1b関連ガード・全凍結ガード・Phase 2試験はいずれも成功した。前回監査の要修正指摘 F1・F2 は解消され、F3 は文書側の訂正注記として正確に処理され、歴史的報告書は改変されていない。凍結パッケージREADMEは正式凍結版 `v5.2.3` 時点とバイト一致する形で保全され、その内容は欠落なく `doc/technical/package_reference.md` へ移設され、現行版と歴史版は直下READMEおよび各文書の冒頭で明確に識別できる。製品コード・凍結ガード・マニフェスト・正式タグはいずれも不変である。

対象4文書（および移設先と直下README）は、正式技術文書として承認可能である。本監査を終了する。
