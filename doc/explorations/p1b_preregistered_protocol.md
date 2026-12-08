# Stage 2 追加実験 P1b 事前登録プロトコル — 未使用連続観測波形に対する反事実的指令タグ置換検証

## 1. 目的とガバナンス（凍結・隔離規約）

### 1.1 実験目的
既存の Stage 2 `P1`（`P1_real_highload_replay_during_idle`）では、同一サーバーの Reference 区間から取得した高負荷実測波形を Evaluation 区間の低負荷窓へ接合（リプレイ）したため、接合境界のステップ不連続により全方式（`M0..M3`）の総合窓検出率が `100%` となり（`Unknown` 窓捕捉率のみ `M1: 0.0%` → `M2: 90.0%`）、さらに再生元波形が Reference 区間由来であった。

本追加実験 **`P1b`（Counterfactual Command-Tag Swap on Untouched Out-of-Sample Continuous Waveforms）** は、**総合検出率の優越性ではなく、「学習・校正に一切未使用の同一連続観測波形に対し、観測波形そのものは1ビットも変更せず指令タグのみを置換したとき、正常性判定が指令条件によって適切に変化すること」** を直接実証する。

### 1.2 厳守される不変性制約
- `main`（`24d47b3` / `v5.2.1`）および黒子による独立検証対象ブランチ `exp/carbon-context-conditioned-nsad`（`5a09063`）は **一切変更しない**。
- 凍結コア `lambda3_detector/`、`phase2_embedded/`、既存の `P1..P4` 実装（[`run_stage2_response_sensitivity.py`](../../context_conditioned_nsad/experiments/run_stage2_response_sensitivity.py)）および既存結果（[`stage2_response_probes.json`](../../results/alibaba_context/stage2_response_probes.json)）は **一切変更しない**。
- 本実験は新規隔離ブランチ `exp/carbon-p1b-command-tag-swap` 上で、本事前登録プロトコルを先にコミットした後に確認用コホートへワンショット実行する。

---

## 2. 対象データ・時間分割・窓抽出規則（テレメトリ非参照の決定的選択）

### 2.1 対象コホートと学習/評価の完全分離
- **対象サーバー**：Stage 0 で事前登録済みの **独立確認用 36 台全数**（[`v2018_cohort_manifest.json`](../../results/alibaba_stage0/v2018_cohort_manifest.json) の `confirmation_machines`、4層 `S1..S4` × 各9台）。
- **モデル学習・分位点校正区間（Reference）**：`t < 259,200 s`（Days 1–3, 72時間；内部 `floor_holdout_fraction = 0.25` もすべて `[0, 259,200)` 内で完結）。
- **緩衝区間（Day 4）**：`259,200 s <= t < 345,600 s`（`P1b` の学習にも評価窓抽出にも不使用）。
- **`P1b` 連続観測波形抽出区間（Evaluation）**：`t >= 345,600 s`（Days 5–8, 96時間）。**学習・閾値校正に1フレームも使用されていない完全未知区間**のみを使用する。

### 2.2 連続窓長・ウォームアップ長・有効性条件
- **評価窓長**：`L = 60` 連続フレーム（`600 s = 10 min`）。
- **先行因果ウォームアップ長**：評価窓直前の `W_warm = 256` 連続フレーム（`2,560 s = 42.7 min`、すべて `t >= 345,600 s` 内）。
- **観測有効性条件**：区間 `[s - W_warm, s + L)` の全 `316` フレームにおいて、生カウンタ空間（`Raw-5D`）および因果レート変換空間（`Rate-5D`）の双方で全5チャネルが有限値（欠損センチネルなし、かつサンプリング間隔 `0 < dt <= 35 s` で通信途絶ギャップなし）であること。これにより **`Raw-5D` と `Rate-5D` は完全に同一のサーバー・同一の時刻区間 `[s, s + L)` を1対1で評価**する。

### 2.3 観測値 `X` を一切見ない決定的因果タグ窓選択（各方向 最大 `K = 3` 非重複窓/台）
ロック済みスキーマ `C5_phase_x_batch_tier` において、テレメトリ `X` や検出器出力を一切参照せず、時刻順（先頭から決定的貪欲法）で各サーバー最大 `K = 3` 個の非重複 `60` フレーム連続窓を抽出する。

1. **主評価（`Distinct-Tier`：明確に異なる計画リソース指令帯の対）**
   - **方向 A（`High-Obs`：高負荷連続観測波形）**
     - 抽出条件：`[s, s + 60)` の全フレームで `tag == "tier2_high_batch|onset_0_30s"` かつ因果計画バッチCPU `active_batch_plan_cpu >= ref_active_pcpu_p85`（Reference 区間のみで凍結された85パーセンタイル以上）。
     - **整合タグ（Matched）**：`c_match = "tier2_high_batch|onset_0_30s"`（本来の実タグ系列）
     - **主不整合タグ（Mismatched-Low）**：`c_swap_low = "tier1_std_batch|onset_0_30s"`（低負荷稼働タグ）
     - **副不整合タグ（Mismatched-Idle）**：`c_swap_idle = "tier0_idle|settled_idle"`（バッチアイドルタグ）
   - **方向 B（`Low-Obs`：低負荷連続観測波形）**
     - 抽出条件：`[s, s + 60)` の全フレームで `tag == "tier1_std_batch|onset_0_30s"` かつ因果計画バッチCPU `active_batch_plan_cpu <= 0.6 * ref_active_pcpu_p50`（Reference 区間のみで凍結された中央値の60%以下）。
     - **整合タグ（Matched）**：`c_match = "tier1_std_batch|onset_0_30s"`（本来の実タグ系列）
     - **主不整合タグ（Mismatched-High）**：`c_swap_high = "tier2_high_batch|onset_0_30s"`（高負荷稼働タグ）

2. **感度確認（`Unfiltered-C5`：中央値 `p50` 境界近傍を含む無フィルタ `C5` タグ連続窓）**
   - `active_batch_plan_cpu` のマージン条件を課さず、`tag == "tier2_high_batch|onset_0_30s"`（方向A）および `tag == "tier1_std_batch|onset_0_30s"`（方向B）のみで先頭 `K = 3` 個の非重複 `60` フレーム連続窓を抽出し、境界近傍（`p50 ± ε`）を含めた場合の減衰度合いも隠さず併記する。

---

## 3. ウォームアップ・初期状態・波形不変性の統制プロトコル

1. **観測波形の完全同一性保証**：
   評価区間 `[s, s + 60)` の入力行列 `X_eval`（形状 `(60, 5)`）、`timestamps`、`frame_ids` は整合タグ評価と不整合タグ評価の間で **1ビットも変更しない**（実行時に `np.array_equal` アサーションで強制）。
2. **主初期状態統制（`Causal-Warmup-Fork`, `W_warm = 256`）**：
   同一モデルバンドルから生成した2つの独立エンジンインスタンスに対し、先行ウォームアップ区間 `[s - 256, s)` で **同一の実観測波形 `X_warm` と同一の実因果タグ系列 `tags_true_warm`** を入力する。評価開始直前 `s - 1` 時点で両エンジンの内部状態（累積逸脱台帳 `frozen_cumulative_ledger`、CUSUM 状態、Gate 1 リングバッファ）が完全一致していることをアサートした上で、`[s, s + 60)` のタグ配列のみを `[c_match] * 60` と `[c_swap] * 60` に分岐させる。
   さらに、`s` 時点での単一タグ切替過渡（V5.2.1 `echo_hold_frames = 10`）の影響を分離するため、安定内部区間 `[s + 10, s + 60)`（後半50フレーム）での集計も併記する。
3. **副初期状態統制（`Clean-Reference-Init`, `W_warm = 0`：タグ切替境界ゼロ対照）**：
   Reference 標準化残差で初期化されたクリーン初期状態（`_last_context_tag = None`, `n_context_switches == 0`）から `[s, s + 60)` を直接入力し、タグ切替エッジが一切存在しない定常タグ条件下でも同一の選択的発火が成立することを確認する。

---

## 4. 評価量・個別集計チャネル・負の対照・特徴空間比較

### 4.1 主要評価量（対比較による選択的整合率）
同一観測ペア `(Matched, Mismatched)` に対し、2×2 対分割表 `((0,0), (0,1), (1,0), (1,1))` を構成し、**「正しいタグでは非発火（`0`）、不整合タグでは発火（`1`）となる対の割合」**：

$$P_{\mathrm{sel}} = P(\text{Matched} = 0,\ \text{Mismatched} = 1)$$

を主要評価量とする。あわせて純方向選択度 $\Delta P = P(0,1) - P(1,0)$ および正確二項 McNemar 検定 $p$ 値を算出する。粒度は以下の3段階を事前登録して並列報告する：
1. **フレーム単位対比較（`Frame-Paired`）**：全評価フレーム対 `N_windows × 60` における同一時刻 $t$ の `(y_match(t), y_mismatch(t))`。
2. **窓単位対比較・持続発火基準（`Window-Sustained`、窓単位主基準）**：凍結 NSAD V5.2.1 の単発スパイク抑制幅 `spike_hold_frames = 3`（および99パーセンタイル校正の期待背景率 `5% = 3/60`）に整合させ、60フレーム中 **`>= 4` フレーム発火（`> 3` フレーム）** を窓発火と定義。
3. **窓単位対比較・厳密ゼロ基準（`Window-StrictZero`、窓単位副基準）**：60フレーム中 **`>= 1` フレーム発火**（単一フレームの背景揺らぎも発火に含める最厳格基準）。

### 4.2 個別集計する5つの観測チャネル
1. **`Unknown`**：`gate1_unknown_mask`（参照対数尤度フロア `ll < ll_floor` 逸脱）
2. **`Gate 1`**：`gate1_binary > 0`（6観測器の複合閾値超過、および6観測器別の発火内訳）
3. **`Gate 2`**：`realtime_flagged`（直交補空間 $1^\perp$ 二段階 CUSUM 発火）
4. **`Combined Firing`（総合発火）**：`unknown | gate1_binary | realtime_flagged`
5. **`Fixed-Reference Cumulative Deviation Ledger`（固定参照累積逸脱台帳）**：評価窓内の台帳増分 $\Delta L = L(s + 59) - L(s - 1)$ について、Matched / Mismatched の平均・中央値、対差分 $\Delta L_{\mathrm{mis}} - \Delta L_{\mathrm{mat}}$、および不整合タグ優越率 $P(\Delta L_{\mathrm{mis}} > \Delta L_{\mathrm{mat}})$。

### 4.3 負の対照（`M0`・`M1` のタグ不変性検証）
- `M0`（無条件 `K=1`）および `M1`（無条件 `K='auto'` GMM）にも同一のペア評価パイプラインを適用し、全フレーム・全チャネル・累積台帳においてタグ変更に対する差が **厳密にゼロ（`max |diff| == 0.0`, $P_{\mathrm{sel}} = 0.0000$）** となることを負の対照として実証する。
- これに対し、`M2`（`Tag + K=1`）および `M3`（`Tag + K='auto'`）における選択的発火率を定量比較する。

### 4.4 生カウンタ空間（`Raw-5D`）と因果レート変換空間（`Rate-5D`）の分離評価
- **`Raw-5D`**：`cpu_util_percent, mem_util_percent, net_in, net_out, disk_io_percent`（単調累積カウンタのまま）。Days 5–8 における累積カウンタドリフトが `Matched=1, Mismatched=1`（常時 `Unknown` 飽和）を引き起こし、タグ条件付け効果をマスクする構造を確認する。
- **`Rate-5D`**：`(net_in, net_out)` のみを因果的後退差分 $\Delta x_t / (\Delta t_t / 10)$ に変換した空間。同一時刻窓上で、累積カウンタ飽和が解消された状態での純粋な指令条件付き正常性判定の変化を定量化する。
