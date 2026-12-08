# Stage 0 データ適格性監査レポート — Alibaba Cluster Trace v2018 / v2017 × NSAD V5.2.1

- **対象ブランチ**: `exp/carbon-context-conditioned-nsad`
- **基準凍結コア**: `v5.2.1` (`24d47b3`) — [`lambda3_detector/`](file:///home/antigravity/miosync-masa/NSAD/lambda3_detector) / [`phase2_embedded/`](file:///home/antigravity/miosync-masa/NSAD/phase2_embedded) 変更ゼロ
- **監査結果マニフェスト**: [stage0_qualification_summary.json](file:///home/antigravity/miosync-masa/NSAD/results/alibaba_stage0/stage0_qualification_summary.json), [v2018_cohort_manifest.json](file:///home/antigravity/miosync-masa/NSAD/results/alibaba_stage0/v2018_cohort_manifest.json)
- **監査原則**: NSAD V5.2.1 の異常スコア算出・モデル適合を一切実行する前に、チェックサム・結合整合性・欠損構造・因果許容列・ラベル有無・文脈サンプル数を監査し、探索コホート（12台）と独立確認コホート（36台）をハッシュ事前登録で固定する。

---

## 1. 取得アーカイブ・公式SHA256照合・利用条件・ディスク管理

### 1.1 利用条件とリポジトリ隔離方針
- **提供元**: Alibaba Open Cluster Trace Program (`github.com/alibaba/clusterdata`)
- **利用許諾**: 研究・学習目的での自由利用（*"You may use trace however you want as long as it is for research or study purpose"*）を確認。
- **Git管理方針**: 生CSVおよび圧縮アーカイブは `.gitignore` 対象の `ALIBABA/` 配下にのみ保持し、Gitリポジトリには一切コミットしない（追跡対象は集計済みJSON・図表・再現コードのみ）。

### 1.2 チェックサムおよび全量走査結果

| データセット | ファイル名 | 圧縮サイズ (Bytes) | 公式SHA256 | 実測SHA256 | 照合結果 / 取得方式 |
| :--- | :--- | ---: | :--- | :--- | :--- |
| **v2018 (主対象)** | `machine_meta.tar.gz` | `92,432` | `b5b1b786...c8f6d55` | `b5b1b786...c8f6d55` | **PASS**（全17,592行監査） |
| **v2018 (主対象)** | `container_meta.tar.gz` | `2,491,220` | `febd75e6...fa2053f` | `febd75e6...fa2053f` | **PASS**（全370,540行監査） |
| **v2018 (主対象)** | `batch_task.tar.gz` | `130,310,549` | `7c4b3236...bf978c6` | `7c4b3236...bf978c6` | **PASS**（全14,295,731行監査） |
| **v2018 (主対象)** | `machine_usage.tar.gz` | `1,774,523,160` | `3e6ee87f...0753a7a` | `3e6ee87f...0753a7a` | **PASS**（全246,934,820行C99走査） |
| **v2018 (主対象)** | `batch_instance.tar.gz` | `21,204,654,955` | `e73e5a93...4e2450c6` | `e73e5a93...4e2450c6` | **PASS**（全1,351,255,775行C99単一パス監査＋コホート抽出後アーカイブ解放） |
| **v2018 (任意)** | `container_usage.tar.gz` | `29,208,338,602` | `b4bd3b1b...50531` | （HTTP HEAD確認のみ） | 任意（コンテナ単位の実消費値であり、ホスト異常検知では事後応答側に属するため未取得） |
| **v2017 (補助)** | `alibaba-trace-2017.tar.gz` | `243,321,159` | （2023再梱包版） | `b7efe9dc...` | **PASS**（全5テーブル展開・監査完了） |

---

## 2. テーブル結合性・サンプリング間隔・欠損および異常番兵値

### 2.1 `machine_meta.csv` × `machine_usage.csv`（v2018）
- **ハードウェア同質性**: 全 `4,034` 台（`17,592` 行）が完全に同一仕様 `(cpu_num=96, mem_size=100)` であり、期間中のスペック変更は `0` 台。
- **ホスト状態と故障ラベル不在の証明**: `17,592` 行中 `17,587` 行が `'USING'`、残り `5` 行は `m_2739`（最初から最後まで `'IMPORT_INSTALLING'`）のみであり、**稼働中の故障遷移（`status` 変化）は全クラスタで `0` 件**。したがって **v2018 上の発火率は「ラベルなし実運用データにおける発火率（Unlabeled Production Firing Rate）」としてのみ報告し、誤報率（False Alarm Rate）とは絶対に呼ばない**。
- **結合整合性と未ソート出力の発見**:
  - `machine_usage.csv` 全 `246,934,820` 行（`4,023` 台）において、`machine_meta` に存在しない孤立 `machine_id` は **`0` 行**。
  - **重要知見1（未ソートCSV出力）**: 生の `machine_usage.csv` はタイムスタンプ昇順で格納されておらず、抽出コホート `48/48` 台すべてでファイル順の時刻逆転が存在する。`(machine_id, time_stamp)` でソートすると重複タイムスタンプは **`0` 行** であり、サンプリング間隔は **`dt = 10 s` が `99.48%`（`2,928,635 / 2,943,858` 区間）**、`dt = 20 s` が `0.39%`（単発欠落）となる。
- **重要知見2（`mem_gps` / `mkpi` の79.34%欠損と番兵値 `-1`, `101`）**:

| 観測チャネル (`machine_usage.csv`) | 空欄行数 | `-1` 番兵行数 | `101` 番兵行数 | 有効範囲 `[min, max]` | 有効率 (%) | Stage 1 採用区分 |
| :--- | ---: | ---: | ---: | :--- | ---: | :--- |
| `cpu_util_percent` | `6` | `0` | `0` | `[0.0, 100.0]` | **99.999998%** | **Core 5D 採用** |
| `mem_util_percent` | `0` | `0` | `0` | `[0.0, 98.0]` | **100.000000%** | **Core 5D 採用** |
| `mem_gps` | **`195,912,868`** | `0` | `0` | `[0.0, 100.0]` | **20.6621%** | 除外（全4,023台で79.3%欠損） |
| `mkpi` | **`195,912,868`** | `0` | `0` | `[0.0, 18.0]` | **20.6621%** | 除外（全4,023台で79.3%欠損） |
| `net_in` | `0` | `0` | `0` | `[0.0, 100.0]` | **100.000000%** | **Core 5D 採用** |
| `net_out` | `0` | `0` | `0` | `[0.0, 100.0]` | **100.000000%** | **Core 5D 採用** |
| `disk_io_percent` | `0` | **`37,238`** | **`260,330`** | `[0.0, 100.0]` | **99.8795%** | **Core 5D 採用**（`-1`/`101` → `NaN`） |

  - NSAD V5.2.1 はフレーム内に1チャネルでも `NaN` が含まれると誠実に `UNOBSERVABLE_MISSING` へ遷移する設計であるため、全マシンで `79.34%` 欠損している PMU カウンタ `mem_gps`, `mkpi` をそのまま含めると稼働フレームの約8割が観測不能となる。したがって主評価空間を **Core 5D (`cpu_util_percent`, `mem_util_percent`, `net_in`, `net_out`, `disk_io_percent`)** に事前固定し、`disk_io_percent` の範囲外番兵値（`-1`, `101`、全体の `0.1205%`）は [`sanitize_v2018_telemetry_row`](file:///home/antigravity/miosync-masa/NSAD/context_conditioned_nsad/causal_schema.py#L140-L163) で `NaN` に変換して凍結 V5.2.1 の `OP_UNOBSERVABLE_MISSING` で処理する。

### 2.2 `container_meta.csv`・`batch_task.csv`・`batch_instance.csv` の結合性と未終了レコード問題
- **オンラインコンテナ配置 (`container_meta.csv`)**:
  - 全 `370,540` 行、ユニークコンテナ `71,476` 個、`4,005` 台に配置（孤立 `machine_id` `0` 件、マシン間マイグレーション `0` 件）。
  - `2,062` 台（`51.1%`）で `t > 0` の動的配置変更が発生。ホスト物理容量 `96` コア（`= 9600` 単位）に対し、ピーク要求 `cpu_request` の中央値は `9,600`（`100%`）、`p90 = 12,800`（`133%` オーバーコミット）、最大 `17,600`（`183%`）。
- **バッチタスク・インスタンス結合 (`batch_instance.csv` → `batch_task.csv`)**:
  - `batch_instance.csv` 全 **`1,351,255,775` 行**において、不正フォーマット `0` 行、孤立 `machine_id` `0` 行（`3,867` 台にバッチ割当あり）。
  - 48台コホートの全 `16,116,637` インスタンス（ユニーク `(job_name, task_name)` キー `1,897,208` 個）を `batch_task.csv`（全 `14,295,731` 行、重複キー `0` 件）へ結合した結果、**結合成功率は `100.000000%`（`16,116,637 / 16,116,637` 行）**、`task_type` 不一致 `0` 行、`plan_cpu`/`plan_mem` 空欄はわずか `4,951` 行（`0.0307%`）。
  - 計画値に対する実消費比 `cpu_avg / plan_cpu` の分位点は **`p10 = 0.21`, `p50 = 0.72`, `p90 = 1.70`, `p99 = 2.38`** であり、リソース要求値はサーボ目標値ではなく条件付き正常分布 $p_N(\mathbf{x}_t \mid c_t)$ のパラメータとして扱うべきことが実証された。
- **重要知見3（`end_time <= 0` 未終了レコードによるゾンビ蓄積と因果リース解決）**:
  - 全クラスタで `3,118,461` 行（48台コホートで `36,736` 行：`Running: 27,904`, `Failed: 7,557`, `Interrupted: 1,207` 等）において、トレース収集器が終了イベントを記録せず `end_time = 0` のまま残存している（例：`t = 231,824` 開始で `end_time = 0`）。一方、正常記録されたインスタンスの実行時間分位点は **`p50 = 9 s`, `p90 = 98 s`, `p99 = 611 s`, `p99.9 = 2,224 s`** である。
  - `end_time <= 0` を無限大（永続稼働）として扱うと、1台あたり平均 `765` 個の未終了レコードが8日間にわたり単調蓄積し、`active_batch_plan_cpu` と実CPU使用率の相関が `r = 0.046` まで崩壊する。
  - **因果的解決策**: [`build_causal_machine_stream`](file:///home/antigravity/miosync-masa/NSAD/context_conditioned_nsad/alibaba_adapter.py#L114-L398) において、**Reference期間 `[0, 259200)` 内に開始・完了とも観測済みのインスタンスのみ**から `p99.9` 実行時間（`[900 s, 7200 s]` にクリップ、48台中央値 **`2,027 s`**）を最大有効リース時間 $\tau_{\mathrm{lease}}^{\mathrm{ref}}$ として凍結校正し、完了通知が $\tau_{\mathrm{lease}}^{\mathrm{ref}}$ 以内に届かない未更新スロットを合成完了エッジなしで静かに解放する。
  - この因果リース規則は未来の `end_time`（あるいは `end_time == 0` か否か）を一切参照せず（[`test_unclosed_end_time_expires_via_reference_calibrated_lease_without_zombie_accumulation`](file:///home/antigravity/miosync-masa/NSAD/context_conditioned_nsad/tests/test_alibaba_adapter_causality.py#L76-L114) で厳密証明）、適用後の事前計画CPU合計 `active_batch_plan_cpu` と実ホスト `cpu_util_percent` のピアソン相関は **`p10 = 0.5539`, `p50 = 0.6130`, `p90 = 0.6639`** へと劇的に回復した。

---

## 3. 因果許容列と事後リーク禁止列の形式分離

[`V2018_COLUMN_REGISTRY`](file:///home/antigravity/miosync-masa/NSAD/context_conditioned_nsad/causal_schema.py#L43-L119) により全列を形式分類し、事後列へのアクセスを実行時例外で遮断した。

| テーブル.列名 | 分類 | 因果的根拠・監査証跡 |
| :--- | :--- | :--- |
| `container_meta.{status, cpu_request, cpu_limit, mem_size}` | `CAUSAL_COMMAND_AT_T` | `time_stamp <= t` の最新イベントをLOCFで保持することで時刻 $t$ の配置予約量を因果的に再構成可能。 |
| `batch_task.{task_name, task_type, instance_num, plan_cpu, plan_mem}` | `CAUSAL_COMMAND_AT_T` | ジョブ投入時に確定するDAGステージ種別（`M*`/`R*`/`J*`/`task_*`）および計画資源量。 |
| `batch_instance.{start_time, seq_no}` | `CAUSAL_COMMAND_AT_T` | `start_time <= t` で起動済みの試行番号 `seq_no` は起動時点で既知。 |
| `batch_instance.end_time` | `CAUSAL_COMPLETION_EDGE_AT_T` | **`0 < end_time <= t` が成立した後のみ観測可能**。`end_time > t` の間は数値も残余時間も一切参照禁止。 |
| `batch_instance.total_seq_no` | **`EX_POST_FORBIDDEN`** | 全クラスタで **`1,409,067` 行**が `total_seq_no > seq_no` を持ち、**未来に発生する再試行回数**をリークするため厳禁。 |
| `batch_instance.status`, `batch_task.status` | **`EX_POST_FORBIDDEN`** | インスタンス／タスク全体の最終成否（`Terminated`/`Failed` 等）であり実行中は未知のため厳禁。 |
| `batch_instance.{cpu_avg, cpu_max, mem_avg, mem_max}` | **`EX_POST_FORBIDDEN`** | 完了後に集計される事後応答統計量であり、指令側特徴量への混入を物理的に排除。 |

---

## 4. 補助データセット Alibaba Cluster Trace v2017 の実故障ラベル適格性監査

- **実故障レコード (`server_event.csv`)**: 全 `1,352` 行（`1,313` 台）中に **`39` 件の `softerror` 実故障イベント**（`agent_check: 19`, `machine_fail: 15`, `daemon_check: 3`, `disk_full: 1`, `nc_diskless: 1`）が `7` 台に記録されており、うち **`6` 台（`372`, `401`, `618`, `689`, `731`, `1075`）** が `server_usage.csv` に存在する。全6台がクラスタ主力仕様 `("64", "0.69", "1.00")`（`1,298` 台）に属する。
- **単一マシン故障前履歴の不足証明**: `server_usage.csv` は `dt = 300 s`（5分周期）、観測区間 `[39600, 82500]`（12時間＝最大 `144` フレーム/台）に限られ、故障6台の初回故障前フレーム数は **`0〜51` フレーム**しかない。これは凍結 NSAD V5.2.1 の単一マシン正常参照最小要件（Gate 1 `RegimeAwareDetector` の `100` フレーム、Gate 2 `SpatialMomentDiagnosis` `W=32` 30窓の `61` フレーム）を厳密に下回る。したがって単一マシン学習では V5.2.1 は未校正判定を拒否し、**同一仕様・無故障ピア群（32台＝4,608フレーム）による参照構築と、別個の無故障ピア群（36台＝5,184フレーム）による真の誤報率（Verified Peer FAR）評価**が科学的に唯一正当なプロトコルとなる。
- **v2017 指令結合上の制約**: `batch_instance -> batch_task` 結合率は `75.20%`（未一致 `24.80%` は既定1コア `100.0` 補完）、`container_event.csv` は `'Create'` のみ（`11,102` 行、削除イベントなし）という構造的制約を確認した。

---

## 5. 事前登録コホート設計（探索12台／独立確認36台）と文脈タグ候補のカバレッジ監査

### 5.1 層化ハッシュ事前登録コホート
全 `4,034` 台から完全8日間稼働・`'USING'`・密度85%以上の適格機 **`3,547` 台**を抽出し、`(コンテナオーバーコミット有無) × (t>0 動的コンテナ変更有無)` の4層（`S1..S4`）に層化した上で、決定論的SHA256キー `SHA256("NSAD-V5.2.1-Stage0-Cohort:" + machine_id)` により **探索用 12台（各層3台）** と **独立確認用 36台（各層9台、重複ゼロ）** を事前固定した（[v2018_cohort_manifest.json](file:///home/antigravity/miosync-masa/NSAD/results/alibaba_stage0/v2018_cohort_manifest.json)）。

### 5.2 時系列3分割と候補因果タグスキーマのサンプル十分性（48台・2,943,906フレーム）
- **時系列分割**:
  - **Reference** `[0, 259200)`（Day 1–3, 72h, 約21,600フレーム/台）: 正常参照モデルおよび資源量分位点・因果リース時間の学習のみに使用。
  - **Calibration** `[259200, 345600)`（Day 4, 24h, 約7,200フレーム/台）: 参照安定性およびウォームアップ確認。
  - **Evaluation** `[345600, 691200]`（Day 5–8, 96h, 約34,400フレーム/台）: 凍結オンラインストリーミング評価。

| 候補スキーマ | 因果定義 | Ref平均タグ数 | Eval平均タグ数 | Eval支持率 (`N_ref >= 200`) | Eval `HOLD` 率 (`N_ref < 200`) | Eval平均切替回数/台 | Eval滞在長 `p50 / p90` (frames) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `C1_batch_presence` | バッチ稼働有無（2値） | `1.96` | `1.25` | **100.000%** | `0.000%` | `1.8` | `129 / 34,350` |
| `C2_batch_plan_tier` | 因果計画CPU 3段階（Idle / Std / High） | `2.92` | `2.19` | **100.000%** | `0.000%` | `2,409.3` | `2 / 21` |
| `C3_dag_stage_family` | Idle / Map(`M*`) / Reduce-Join(`R*/J*`) / Indep(`task_*`) | `3.85` | `3.12` | **100.000%** | `0.000%` | `2,546.5` | `2 / 21` |
| `C4_container_x_batch_tier` | コンテナ予約帯 × バッチ計画CPU 3段階 | `3.65` | `2.42` | `82.091%` | **`17.909%`** | `2,409.4` | `2 / 21` |
| `C5_phase_x_batch_tier` | 因果位相（Onset `<=30s` / Steady / Settling `<=60s` / Idle）× バッチ階層 | `5.71` | `4.06` | **99.914%** | `0.086%` | `2,620.7` | `2 / 23` |

- **Stage 0 監査からの構造的示唆**:
  1. `C4_container_x_batch_tier` が `17.91%` の未見タグ `HOLD` 率を示したのは、動的コンテナ配置層（`S2`, `S4`）において Day 4 以降に Day 1–3 Reference で未経験のコンテナ予約帯（`cont_elevated` / `cont_reduced`）へシフトするマシンが存在するためであり、未見運転条件を `CONTEXT_UNSEEN_OR_THIN_HOLD` として明示分離する設計の必要性を裏付ける。
  2. Stage 1 では **探索コホート12台のみ** を用いて `HOLD <= 3%`（支持率 `>= 97%`）制約下で `M2` の分散削減率（VRR）を最大化する主スキーマを1つロックし、その後 **独立確認コホート36台** に対して閾値・設計変更なしで1回限りの検証を実施する。
