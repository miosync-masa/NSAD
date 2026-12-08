# NSAD V5.2.1 × Phase 2 — 指令条件付き正常構造のサーバー実稼働データ実証レポート（Stages 1–3）

- **実験ブランチ**: `exp/carbon-context-conditioned-nsad`
- **凍結ベースライン**: NSAD `v5.2.1` (`24d47b3`) — [`lambda3_detector/`](file:///home/antigravity/miosync-masa/NSAD/lambda3_detector) および [`phase2_embedded/`](file:///home/antigravity/miosync-masa/NSAD/phase2_embedded) の実装・閾値・既存評価結果は **1バイトも変更なし**
- **Stage 0 適格性監査レポート**: [alibaba_stage0_data_qualification.md](file:///home/antigravity/miosync-masa/NSAD/doc/explorations/alibaba_stage0_data_qualification.md)（Commit 1: `2bae14c`）
- **Stage 1 探索パイロット記録**: [v2018_exploratory_pilot.json](file:///home/antigravity/miosync-masa/NSAD/results/alibaba_context/v2018_exploratory_pilot.json)（Commit 2: `6c06b22` — 独立確認36台に触れる前に主スキーマ `C5_phase_x_batch_tier` をロック）
- **Stage 1–3 独立確認・検証成果物**:
  - 独立確認36台（Raw 5D）: [v2018_confirmation_summary.json](file:///home/antigravity/miosync-masa/NSAD/results/alibaba_context/v2018_confirmation_summary.json)
  - Stage 2 制御摂動プローブ (`P1..P4`): [stage2_response_probes.json](file:///home/antigravity/miosync-masa/NSAD/results/alibaba_context/stage2_response_probes.json)
  - 補助 v2017 実故障・無故障ピア誤報率評価: [v2017_fault_evaluation.json](file:///home/antigravity/miosync-masa/NSAD/results/alibaba_context/v2017_fault_evaluation.json)
  - 事後物理検証（累積通信カウンタ→因果変化率空間）: [v2018_rate_space_diagnostic.json](file:///home/antigravity/miosync-masa/NSAD/results/alibaba_context/v2018_rate_space_diagnostic.json)

---

## 1. 中心仮説と外部コンテキスト条件付けアーキテクチャ

### 1.1 中心仮説と実証結論の要約
> **中心仮説**: *既知の運転条件（スケジューリング・配置指令）を観測結果から教師なし推定し直す必要はない。既知の因果指令タグ $c_t$ で正常構造を条件付けることで、通常の運転変動と構造的逸脱をより明確に分離できるか？*

**実証結論（条件付きGO / 限定領域GO）**:
1. **分散削減効果と教師なしGMMに対する優位性**: 独立確認36台（約124万評価フレーム）において、非条件付き教師なしGMM（`M1`）の評価期間トレース分散削減率（VRR）がわずか **`2.92%`**（CPU単体 `2.43%`、RMS標準偏差削減率 SDR `1.49%`）に留まったのに対し、既知の因果指令タグ条件付け（`M2`: `C5_phase_x_batch_tier`）は **`24.22%` トレースVRR**（CPU単体 **`30.34%` VRR**、トレースSDR **`13.07%`** / CPU SDR **`16.74%`**）を達成し、**教師なしGMMの `8.3倍`（CPUで `12.5倍`）の分散削減**をサンプル外（Day 5–8）で実証した。
2. **レジーム乗っ取り（Regime Hijack）の完全阻止**: Stage 2 制御プローブ `P1`（同一サーバーの実際の正常高負荷バッチ波形を、アイドル／低負荷指令区間へノイズ付加なしで再生）において、教師なしGMM `M1` は **10/10台すべてで高負荷クラスタへのレジーム乗っ取りを起こし Unknown 検出率が `0.0%` に崩壊**した。一方、指令条件付き `M2` は **Unknown 検出率 `90.0%`・Gate 2 累積台帳増加量 `4.55倍`（`32.58 → 148.11`）**を達成した。
3. **実サーバーテレメトリ固有の物理的落とし穴の発見（累積カウンタ罠）**: Alibaba v2018 の `net_in`, `net_out` は瞬時帯域率ではなく、全48台・294万フレームの **100.0000% のステップで単調非減少（$\Delta x \ge 0$）となるOS累積通信量カウンタ**であることを発見した。生の累積カウンタを凍結正常参照モデルへ直接入力すると Day 4 以降に全アーム（`M0..M3`）が参照サポート外（Unknown `84.9%〜98.6%`）へ単調逸脱するが、因果後退差分で瞬時通信変化率へ変換した事後物理検証（[v2018_rate_space_diagnostic.json](file:///home/antigravity/miosync-masa/NSAD/results/alibaba_context/v2018_rate_space_diagnostic.json)）では、**閾値無変更のまま Day 5–8 の Unknown 率が `0.30%〜0.56%` へ低下し、正常確認率（`normal_confirmed_rate`）が `0.03% → 90.33%`（中央値 `91.90%`）へ回復**した。
4. **組み込み機器（Ferrara 歯車 `VRR = 95.48%`）との本質的差異**: サーバー環境では `batch_task.plan_cpu` がスケジューラ申告枠であり、さらに `container_meta` にはオンラインマイクロサービスのリアルタイムリクエスト流量（`QPS_t`）が含まれないため、指令タグ単独で除去できる分散は約3割（`VRR ≈ 24〜36%`）が物理的上限となる。また、`Tag × K='auto'`（`M3`）は複合レジーム数を平均 `15.3` 個へ過剰細分化し、変化率空間での Gate 2 直交CUSUM発火率を `19.05%`、補助 v2017 無故障ピア誤報率を `44.64%` へ悪化させるため **`M3` は不採用（NO-GO）、文脈あたり単一参照の `M2`（`Tag + K=1`）を推奨構成とする**。

![Stage 0 データ完全性と因果コンテキスト支持率](../figures/alibaba_context/fig1_stage0_completeness_and_coverage.png)

---

## 2. Phase 2（`phase2_embedded/`）から Context-Conditioned NSAD V5.2.1 への設計対応

外部レイヤ [`ContextConditionedNSADEngine`](file:///home/antigravity/miosync-masa/NSAD/context_conditioned_nsad/engine.py#L1044-L1640) は、凍結 [`NSADStreamingEngine`](file:///home/antigravity/miosync-masa/NSAD/lambda3_detector/gate2/streaming_engine.py) の公開コンポーネントのみを合成し、[`phase2_embedded/`](file:///home/antigravity/miosync-masa/NSAD/phase2_embedded) の7原則をサーバーストリーミング監視へ忠実に写像している。

| Phase 2 設計原則 (`phase2_embedded/`) | 組み込み実装 (NIST UR5 / Ferrara 遊星歯車) | サーバー実証レイヤ (`context_conditioned_nsad` × V5.2.1) |
| :--- | :--- | :--- |
| **1. 既知指令による直接参照選択** ([`tags.py`](file:///home/antigravity/miosync-masa/NSAD/phase2_embedded/phase2/tags.py)) | `Tag(WP, speed, payload)` を辞書キーとし、指令値をセンサGMMに混ぜない | 因果指令タグ $c_t$ で [`PerContextNormalModel`](file:///home/antigravity/miosync-masa/NSAD/context_conditioned_nsad/engine.py#L506-L610) を直接選択し、指令列を観測ベクトル $\mathbf{x}_t$ に混入させない |
| **2. 複数運転因子の同時考慮** ([`tags.py`](file:///home/antigravity/miosync-masa/NSAD/phase2_embedded/phase2/tags.py)) | 位置×速度×負荷の直積（電流は負荷、追従誤差は速度に依存） | 計画バッチCPU階層 × 因果ライフサイクル位相（`C5`）またはコンテナ予約帯 × バッチ階層（`C4`） |
| **3. 相対スケールフロア** ([`baseline.py`](file:///home/antigravity/miosync-masa/NSAD/phase2_embedded/phase2/baseline.py) `SCALE_FLOOR_RATIO=0.05`) | 定値温度チャネルの `MAD=0` による `z=2.5e11` 爆発を全体スケールの5%下限で防止 | 標準化空間 $\mathbf{z}_t$ における文脈内標準偏差を $\tilde{\sigma}_{c,j} = \max(\sigma_{c,j}, 0.05)$ で下限保護 |
| **4. 未見・希少条件の判定保留 (`HOLD`)** ([`baseline.py`](file:///home/antigravity/miosync-masa/NSAD/phase2_embedded/phase2/baseline.py) `min_samples`) | サンプル不足タグは `None`（`skipped=True`）を返し、正常とも異常とも断定しない | $N_{\mathrm{ref}}(c_t) < 200$ のタグは [`OP_CONTEXT_UNSEEN_OR_THIN_HOLD`](file:///home/antigravity/miosync-masa/NSAD/context_conditioned_nsad/engine.py#L80) を出力（`hold_mask=True`, `normal_confirmed_mask=False`） |
| **5. 非サーボ応答の条件付き分布評価** ([`series.py`](file:///home/antigravity/miosync-masa/NSAD/phase2_embedded/phase2/series.py)) | 速度は `act - cmd`、電流・振動は単純差分ではなく $p_N(x \mid \text{tag})$ で評価 | `plan_cpu` はサーボ目標値ではない（実消費比 `p10=0.21..p99=2.38`）ため、単純減算を排し $p_N(\mathbf{x}_t \mid c_t)$ と遷移応答包絡線で評価 |
| **6. 非統合の観測器別帰属** ([`series.py`](file:///home/antigravity/miosync-masa/NSAD/phase2_embedded/phase2/series.py)) | 電流・制御電流・速度差・位置差を統合せず故障メカニズムを識別 | Gate 1 の6観測器・`unknown_mask`・Gate 2 `SpatialMomentDiagnosis`（位置・分散・結合・時間相関）・`TwoStageOrthoCUSUM`（$\mathbf{1}^\perp$）を分離保持 |
| **7. 文脈切替時の履歴非消去と連続継承** ([`detect.py`](file:///home/antigravity/miosync-masa/NSAD/phase2_embedded/phase2/detect.py) + V5.2.1 Core) | 境界単発ノイズを $k$ 連続持続条件で抑制 | 文脈切替 $c_{t-1} \to c_t$ および `HOLD` 区間を跨いでも Gate 1 リング・CUSUM・`frozen_cumulative_ledger`・開エピソードを一切リセットせず単調継承（[`test_chunk_invariance_and_non_erasure_across_context_switches_and_holds`](file:///home/antigravity/miosync-masa/NSAD/context_conditioned_nsad/tests/test_context_engine_invariants.py#L89-L157) で検証） |

---

## 3. 分散削減率（VRR）と標準偏差削減率（SDR）の厳密分離、および Stage 1 比較実験

### 3.1 Ferrara Phase 2 参照値の数理定義監査
[`phase2_embedded/experiments/run_planetary.py`](file:///home/antigravity/miosync-masa/NSAD/phase2_embedded/experiments/run_planetary.py#L128) L128 の `var_reduction = 1.0 - cond_stds.mean() / uncond_std`（報告値 `78.8%`）は、代数定義上は **標準偏差削減率（SDR）** であり、対応する **分散削減率（VRR）** は次式で与えられる（[`compute_conditioning_dispersion_metrics`](file:///home/antigravity/miosync-masa/NSAD/context_conditioned_nsad/metrics.py#L22-L103) で両者を常に同時算出）：

$$\mathrm{VRR} = 1 - \frac{s_{\mathrm{within}}^2}{s_{\mathrm{total}}^2}, \qquad \mathrm{SDR} = 1 - \frac{s_{\mathrm{within}}}{s_{\mathrm{total}}} = 1 - \sqrt{1 - \mathrm{VRR}}$$

Ferrara 遊星歯車（`uncond_std = 0.5977`, `RMS cond_std = 0.1270`）では **$\mathrm{SDR} = 78.75\%$、$\mathrm{VRR} = 95.48\%$** である。本レポートでは全ての表・図で `VRR` と `SDR` を分離併記する。

### 3.2 Stage 1 探索パイロット（探索用12台のみ・Commit 2 で確定）
独立確認36台を一切参照せず、探索用12台（各層3台）のみで5つの厳密因果タグスキーマを比較した結果（[v2018_exploratory_pilot.json](file:///home/antigravity/miosync-masa/NSAD/results/alibaba_context/v2018_exploratory_pilot.json)）：

| 探索スキーマ（12台） | 支持率 (`1 - HOLD`) | `M2` 評価 Trace VRR | `M2` 評価 Trace SDR | `M2` 評価 CPU VRR | `M2` 評価 CPU SDR | `M2` 96h総通知数 | 事前登録採否 (`cov >= 0.97`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `C1_batch_presence` | `100.00%` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `8` | 棄却（常時稼働で分離力ゼロ） |
| `C2_batch_plan_tier` | `100.00%` | `27.97%` | `15.18%` | `34.76%` | `19.30%` | `1` | 適格（次点） |
| `C3_dag_stage_family` | `100.00%` | `1.94%` | `0.98%` | `2.18%` | `1.10%` | `10` | 棄却（資源量情報なしでは分離不可） |
| `C4_container_x_batch_tier` | `82.78%` | `28.43%` | `15.44%` | `35.12%` | `19.53%` | `0` | `HOLD 17.22% > 3%` により主スキーマ除外 |
| **`C5_phase_x_batch_tier`** | **`99.94%`** | **`28.05%`** | **`15.22%`** | **`34.86%`** | **`19.37%`** | **`0`** | **主スキーマとしてロック（Commit 2）** |

### 3.3 独立確認コホート（36台・1回限り評価）における `M0` vs `M1` vs `M2` vs `M3`
ロック済み `C5_phase_x_batch_tier` を用いた独立確認36台（Day 1–3 Reference 学習 → Day 4 Calibration → Day 5–8 Evaluation 96h 連続ストリーミング）の確定結果（[v2018_confirmation_summary.json](file:///home/antigravity/miosync-masa/NSAD/results/alibaba_context/v2018_confirmation_summary.json)）：

| 評価指標（独立確認36台・Raw 5D、ラベルなし実運用データ） | `M0` (`K=1` 非条件) | `M1` (`K=auto` 非条件GMM) | `M2` (`Tag + K=1`) | `M3` (`Tag + K=auto`) |
| :--- | ---: | ---: | ---: | ---: |
| 平均総レジーム数 | `1.00` | `4.94` | `3.69` | `15.33` |
| **評価期間 Trace VRR / Trace SDR** | `0.00% / 0.00%` | `2.92% / 1.49%` | **`24.22% / 13.07%`** | **`26.52% / 14.43%`** |
| **評価期間 CPU VRR / CPU SDR** | `0.00% / 0.00%` | `2.43% / 1.24%` | **`30.34% / 16.74%`** | **`31.51% / 17.46%`** |
| コンテキスト支持率 / 未見・希少 `HOLD` 率 | `100.0% / 0.00%` | `100.0% / 0.00%` | **`99.91% / 0.09%`** | **`99.91% / 0.09%`** |
| Gate 1 Binary 発火率（平均）※誤報率ではない | `94.23%` | `84.01%` | `98.08%` | `95.50%` |
| Gate 2 直交CUSUM（$\mathbf{1}^\perp$）発火率（平均） | `95.27%` | `98.86%` | `97.84%` | `99.64%` |
| Unknown レジーム率（平均） | `84.89%` | `97.41%` | `94.04%` | `98.55%` |
| Day 4 Cal → Day 5–8 Eval アラームドリフト | `54.22%` | `15.06%` | `36.80%` | `8.68%` |
| 96h 総診断エピソード数 / 総通知発報数（36台計） | `443 / 261` | `0 / 0`（※連続開状態） | **`36 / 24`**（34/36台で0件） | `0 / 0`（※連続開状態） |
| 動的状態メモリ / 凍結モデルサイズ（平均 KB） | `208.3 / 5,921.4` | `276.4 / 5,943.4` | **`266.6 / 7,836.0`** | `349.8 / 7,906.4` |
| 実測スループット（平均 frames/s・単スレッド） | `3,336.6 fr/s` | `3,303.5 fr/s` | **`3,380.9 fr/s`** | `3,361.0 fr/s` |

![Stage 1/3 分散削減率（VRR vs SDR）および確認36台比較](../figures/alibaba_context/fig2_stage1_vrr_sdr_and_confirmation_arms.png)

### 3.4 事後物理検証：`net_in` / `net_out` 累積カウンタの因果変化率変換（層化確認8台）
上の表で Raw 5D の全アーム（`M0..M3`）が Day 5–8 に Unknown 率 `84.9%〜98.6%` を示した物理原因を監査した結果、Alibaba v2018 の `net_in`, `net_out` は全48台・全ステップの **`100.0000%` で $\Delta x_t \ge 0$ となる単調累積通信量カウンタ**（8日間の中央値上昇量 `+13.88`, `+11.14`）であることが判明した。
そこで `net_in`, `net_out` の2列のみを厳密因果的な10秒あたり変化率 $\dot{n}_t = (n_t - n_{t-1}) / (\Delta t / 10)$ へ変換し、凍結閾値・凍結 `C5_phase_x_batch_tier` のまま層化確認8台（各層2台）を評価した結果（[v2018_rate_space_diagnostic.json](file:///home/antigravity/miosync-masa/NSAD/results/alibaba_context/v2018_rate_space_diagnostic.json)）：

| 評価指標（因果通信変化率空間・層化確認8台・ラベルなし実運用） | `M0` (`K=1`) | `M1` (`K=auto` GMM) | `M2` (`Tag + K=1`) | `M3` (`Tag + K=auto`) |
| :--- | ---: | ---: | ---: | ---: |
| **正常確認率 `normal_confirmed_rate`（平均 / 中央値）** | **`91.20% / 92.39%`** | `83.22% / 85.97%` | **`90.33% / 91.90%`** | `78.30% / 83.42%` |
| **Unknown レジーム率（平均 / Cal→Eval ドリフト）** | **`0.30% / 0.08%`** | **`0.28% / 0.08%`** | **`0.51% / 0.14%`** | `0.56% / 0.19%` |
| **Gate 1 Binary 発火率（平均）** | **`4.66%`** | `4.46%` | **`4.78%`** | `6.42%` |
| **Gate 2 直交CUSUM（$\mathbf{1}^\perp$）発火率（平均）** | **`5.12%`** | `14.58%`（`2.85倍`膨張） | **`5.43%`** | `19.05%`（`3.72倍`膨張） |
| コンテキスト `HOLD` 率（平均） | `0.00%` | `0.00%` | **`0.16%`** | `0.16%` |
| `transition_echo` エピソード数（8台計） | `0` | **`1,572`** | `476` | **`2,287`** |

> **工学的教訓**: 凍結正常参照型の異常検知器（NSAD V5.2.1）をサーバー／OSメトリクスへ適用する際、Prometheus / `/proc` 等の **`COUNTER` 型単調累積指標は必ず入力アダプタ層で因果変化率（`GAUGE`）へ微分してから入力しなければならない**。また変化率空間において、教師なしGMM（`M1`, `M3`）は多数の擬似サブレジーム間を高速チャタリングして `transition_echo`（`1,572〜2,287`件）と Gate 2 直交CUSUM発火（`14.6%〜19.1%`）を激増させるのに対し、`M2`（`Tag + K=1`）は `90.3%` の正常確認率と `5.43%` の安定した Gate 2 発火率を維持する（動的コンテナ変更機 `m_1510` では `M0` の正常確認率 `71.7%` を `M2` が `87.1%` へ `+15.4pt` 改善、オーバーコミット機 `m_3975` では通知数を `351 → 265` へ `24.5%` 削減）。

---

## 4. Stage 2 — 指令に対する応答構造・結合行列シフト・制御摂動プローブ

### 4.1 バッチ開始ステップ応答・終了後整定応答と文脈内結合行列 $\Delta \mathbf{R}$
独立確認36台におけるバッチ起動エッジ（$t=0$）前後の平均応答軌道と、アイドル文脈対高負荷バッチ文脈の $5 \times 5$ 相関行列差 $\Delta \mathbf{R} = \mathbf{R}_{\text{high}} - \mathbf{R}_{\text{idle}}$（[v2018_confirmation_summary.json](file:///home/antigravity/miosync-masa/NSAD/results/alibaba_context/v2018_confirmation_summary.json)）：
- **開始ステップ応答**: Evaluation 期間においてバッチ起動直前 `[-30, 0)s` の平均 CPU `16.49%` から、起動直後 `[0, +10]s` で **`19.29%`（`+2.80pt` の即時立ち上がり）**へ遷移し、終了後整定軌道では終了直後 `[0, +10]s` の `16.61%` から `[10, 30]s` で `11.54%`、`[30, 60]s` で **`8.92%`** へと指数的に減衰・整定する一方、メモリ使用率（`84.2% → 82.5%`）はページキャッシュ保持により緩慢にしか減衰しない非対称時定数を持つ。
- **文脈内結合構造シフト $\Delta \mathbf{R}$**: アイドル時から高負荷バッチ稼働時へ遷移すると、`CPU <-> NET_IN` 相関が **`-0.173 → +0.129`（$\Delta r = +0.302$）**、`CPU <-> NET_OUT` 相関が **`-0.185 → +0.100`（$\Delta r = +0.284$）**、`DISK_IO <-> NET_IN` 相関が **`-0.047 → +0.131`（$\Delta r = +0.178$）** へと正結合へ反転する。これは空間結合診断（Gate 2 `SpatialMomentDiagnosis`）の参照共分散を指令文脈ごとに分離保持する [`CausalRegimeRingBuffer`](file:///home/antigravity/miosync-masa/NSAD/lambda3_detector/gate2/spatial_moment.py) の数学的妥当性を裏付ける。

![Stage 2 バッチ開始ステップ応答軌道と結合構造シフト ΔR](../figures/alibaba_context/fig3_stage2_response_and_coupling.png)

### 4.2 明示ラベル付き制御摂動プローブ（`P1..P4`）における感度と観測器帰属
確認コホート実機ストリーム上に明示的に注入した4種類の制御構造摂動（各60フレーム＝10分間、[stage2_response_probes.json](file:///home/antigravity/miosync-masa/NSAD/results/alibaba_context/stage2_response_probes.json)）：

| 制御プローブ（確認実機ストリーム上の60フレーム摂動） | 指標 | `M0` (`K=1`) | `M1` (`K=auto`) | `M2` (`Tag+K=1`) | `M3` (`Tag+K=auto`) | 構造的解釈 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`P1`: 実機高負荷波形の低負荷／アイドル指令区間への再生**（10窓、合成ノイズゼロ） | Unknown窓検出率<br>フラグフレーム率<br>累積台帳増加 $\Delta L$ | `30.0%`<br>`58.8%`<br>`73.7` | **`0.0%`（乗っ取り）**<br>`98.3%`<br>`32.6` | **`90.0%`**<br>**`89.5%`**<br>**`148.1`** | `80.0%`<br>`100.0%`<br>`138.9` | **`M1` は10/10窓で高負荷クラスタへ誤吸収され Unknown が完全沈黙**。`M2` は指令矛盾を即座に Unknown＋`4.55倍` の台帳証拠で捕捉。 |
| **`P2`: ジョブ終了後の未整定残留**（メモリ・Disk I/O `+14%` 滞留、12窓） | 窓検出率<br>Gate 2 $\mathbf{1}^\perp$ 検出率<br>累積台帳増加 $\Delta L$ | `100.0%`<br>`83.3%`<br>`205.7` | `100.0%`<br>`100.0%`<br>`394.4` | **`100.0%`**<br>**`91.7%`**<br>**`251.8`** | `100.0%`<br>`100.0%`<br>`432.4` | Gate 1 全6観測器と Gate 2 `sensor_variance_or_shift` / `coupling_change` が協調発火。 |
| **`P3`: 稼働中の差動デカップリング**（CPU `+12%`, Net Out `-12%`, 共通モード和 `= 0`、10窓） | 窓検出率<br>Gate 2 $\mathbf{1}^\perp$ 検出率<br>累積台帳増加 $\Delta L$ | `100.0%`<br>`100.0%`<br>`447.4` | `100.0%`<br>`100.0%`<br>`818.3` | **`100.0%`**<br>**`100.0%`**<br>**`667.6`** | `100.0%`<br>`100.0%`<br>`830.6` | 1次元平均投影が相殺するゼロサム異常を Gate 2 `TwoStageOrthoCUSUM`（$\mathbf{1}^\perp$）が `100%` 捕捉。 |
| **`P4`: 全体変動幅に埋もれる文脈内効率劣化**（標準バッチ中 `+2.2 σ_within`、10窓） | フラグフレーム率<br>Unknown窓検出率<br>Gate 2 $\mathbf{1}^\perp$ 検出率 | `69.7%`<br>`50.0%`<br>`30.0%` | `100.0%`<br>`100.0%`<br>`100.0%` | **`95.3%`**<br>**`100.0%`**<br>**`50.0%`** | `100.0%`<br>`100.0%`<br>`100.0%` | 非条件 `M0` では高負荷帯の広い分散に埋もれて約3割のフレームを取り逃すが、`M2` は `95.3%` のフレーム・`100%` の Unknown 窓で捕捉。 |

---

## 5. Stage 3 補助評価 — Alibaba v2017 実故障（`server_event.csv`）検出率・先行時間・ピア誤報率

実故障ラベルが存在する Alibaba v2017（`server_event.csv` `softerror` 6台 vs 同一仕様 `(64, 0.69, 1.00)` 無故障ピア参照32台・独立評価ピア36台、`dt = 300s`、[v2017_fault_evaluation.json](file:///home/antigravity/miosync-masa/NSAD/results/alibaba_context/v2017_fault_evaluation.json)）：

| 評価指標（v2017 同一仕様ピア参照プロトコル） | `M0` (`K=1`) | `M1` (`K=auto`) | `M2` (`Tag + K=1`) | `M3` (`Tag + K=auto`) |
| :--- | ---: | ---: | ---: | ---: |
| 単一マシン故障前履歴（6台: `0, 0, 33, 34, 36, 51` frames） | 全6台で V5.2.1 最小参照要件（Gate 1 `100` / Spatial `61` frames）未満 → 単一マシン学習は `REFERENCE_INSUFFICIENT_HOLD` で正当に判定拒否 | | | |
| **実故障マシン検出率（全体 / 故障時刻 `±1h` 以内）** | **`6/6 (100%) / 6/6 (100%)`** | **`6/6 (100%) / 6/6 (100%)`** | **`6/6 (100%) / 6/6 (100%)`** | **`6/6 (100%) / 6/6 (100%)`** |
| **故障前先行時間（Lead Time 中央値）** | `6,236.5 s` (`1.73 h`) | `6,823.0 s` (`1.90 h`) | **`7,001.0 s` (`1.94 h`)** | `6,722.5 s` (`1.87 h`) |
| **独立無故障ピア36台における真の誤報率（Strict Dev FAR）** | **`21.05%`** | `23.63%` | `27.87%` | **`44.64%`（過分割破綻）** |
| 無故障ピア36台の総発報通知数 | `54` | `62` | `75` | `77` |

![Stage 3 v2017 実故障検出対ピア誤報率および計算・メモリフットプリント](../figures/alibaba_context/fig4_stage3_v2017_faults_and_footprint.png)

**v2017 補助評価からの重要な適用限界の知見**:
- `M2` は `machine_fail` 機 `618` の先行時間を `M0`/`M1` の `1,680 s`（28分）から **`7,080 s`（118分）**へと4.2倍延長し、全アーム中最長の中央値先行時間 `7,001 s` を達成した。
- 一方で、単一マシン履歴が不足するため **別サーバー32台のプール参照を他サーバー36台へ横展開すると、同一ハードウェア仕様であっても無故障ピア FAR が `21.05%〜27.87%`（`M3` では `44.64%`）発生する**。これは各ホストに常駐するオンラインサービス種別（`app_du`）の固有ベースライン差、ならびに v2017 トレースの `batch_task` 未結合（`24.8%`）およびコンテナ削除イベント欠落に起因する。したがって **NSAD V5.2.1 は原則として「単一ホストごとの個別コミッショニング（`>= 200` フレーム/文脈）」を必須とする**。

---

## 6. 適用可能条件・失敗モード・最終 GO / NO-GO 判定

### 6.1 明確に特定された3つの失敗モード（NO-GO 領域）
1. **単調累積カウンタ（OS `COUNTER` 列）の直接入力【NO-GO】**: `net_in`, `net_out` のような累積値をそのまま凍結参照へ入れると数日で確実にサポート外（Unknown `>90%`）へ逸脱する。必ず因果変化率（$\Delta C_t / \Delta t$）へ変換すること。
2. **文脈内教師なしGMM細分化 `M3` (`Tag × K='auto'`)【NO-GO】**: 複合レジーム過分割（平均 `15.3` 個）により遷移エコー（`2,287` 件）と無故障ピア誤報率（`44.64%`）を増幅させるため採用しない。
3. **個別コミッショニングなしの異ホスト間プール参照・未観測QPS環境での秒単位タグ高速切替【NO-GO】**: ホスト固有の常駐アプリ差がある状態での他機参照流用（FAR `21〜28%`）、およびオンラインRPC流量（`QPS_t`）が未計測のまま20秒周期でタグが切り替わる環境での無調整通知発報は過剰通知を招く。

### 6.2 サーバー運用展開への最終判定：**条件付き GO（Conditional GO — `M2: Tag + K=1` 外部レイヤ方式）**
凍結 NSAD V5.2.1 コアを変更せず、外部コンテキスト管理レイヤ [`ContextConditionedNSADEngine`](file:///home/antigravity/miosync-masa/NSAD/context_conditioned_nsad/engine.py)（構成 **`M2`: 因果指令タグ $c_t$ + 単一参照 $K=1$**）として適用する方式は、以下の **4つの運用条件** を満たすサーバー監視PoCに対して **GO** と判定する：
1. **物理ゲージ化（Counter-to-Rate 変換）**: 全ての `COUNTER` 型メトリクス（ネットワーク送受信バイト数、累積ディスクI/O回数等）を入力アダプタで厳密因果変化率へ変換すること。
2. **ホスト個別コミッショニングと `HOLD` ガバナンス**: 各サーバー個体で文脈あたり `N_ref(c) >= 200` フレームの正常参照を取得し、動的コンテナ再配置等で未経験文脈に入ったフレームは [`CONTEXT_UNSEEN_OR_THIN_HOLD`](file:///home/antigravity/miosync-masa/NSAD/context_conditioned_nsad/engine.py#L80) として判定保留（再コミッショニング対象）とすること。
3. **オンライン負荷共変量の併用（混在クラスタの場合）**: バッチジョブとオンラインサービスが同居するサーバーでは、スケジューラ計画値（`plan_cpu`）に加えてオンライン側の因果外部負荷指標（Ingress `QPS_t` またはアクティブ接続数階層）を指令タグ $c_t$ に含め、未観測負荷変動を分離すること。
4. **最小滞在時間デバウンス**: 秒単位でバッチが発着する環境では、文脈タグ遷移直後の境界チャタリングが `transition_plus_deviation` へ昇格するのを防ぐため、`30〜60秒` 以上の持続指令階層（またはコンテナ配置変更単位）を主タグとすること。

---

## 7. 再現手順

```bash
# 1. 全単体・因果不変量・凍結コア無変更回帰テスト（17件 + V5.2.1独立検証33件）
PYTHONPATH=. pytest context_conditioned_nsad/tests/ tests/gate2/test_v521_f10_f11_independent.py -v

# 2. Stage 0 監査集計・コホートマニフェスト再生成（ALIBABA/ データ配置時）
PYTHONPATH=. python3 context_conditioned_nsad/experiments/stage0_cohort_join_and_context_audit.py
PYTHONPATH=. python3 context_conditioned_nsad/experiments/stage0_build_dataset_manifest.py

# 3. Stage 1 探索パイロット（12台）→ 独立確認（36台）→ Stage 2 プローブ → v2017 実故障評価 → 図表生成
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  python3 context_conditioned_nsad/experiments/run_exploratory_schema_selection.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  python3 context_conditioned_nsad/experiments/run_comparative_evaluation.py \
  --cohort confirmation --tag-schema C5_phase_x_batch_tier \
  --out-json results/alibaba_context/v2018_confirmation_summary.json
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  python3 context_conditioned_nsad/experiments/run_stage2_response_sensitivity.py \
  --tag-schema C5_phase_x_batch_tier
PYTHONPATH=. python3 context_conditioned_nsad/experiments/run_v2017_fault_evaluation.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  python3 context_conditioned_nsad/experiments/run_rate_space_diagnostic.py
PYTHONPATH=. python3 context_conditioned_nsad/experiments/generate_figures.py
```
