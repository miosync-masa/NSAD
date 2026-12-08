# NSAD V5.2.1 数学的アーキテクチャ解説書 — 最終記述整合性監査記録

**監査対象文書**：`doc/technical/mathematical_architecture_ja.md`（入力：第3稿）
**監査基準**：正式タグ `v5.2.1` / リリースコミット `24d47b3` / 数学コア V5.1凍結版 / 独立検証 PR #33・PR #35
**監査範囲**：全14章（数式と実装の一致、記号・添字・次元・演算順序、作用素と観測対象の対応、校正・閾値・窓幅・初期化、Gate 1とGate 2の関係と観測盲点、因果的資源配分と予算、リアルタイム経路と過去再解析経路、不変条件と実験的確認の区別、実装ファイル・関数名・参照リンク）
**変更禁止事項の遵守**：数学コア・実装コード・閾値・凍結タグは変更していない。新規実験は行っていない。F8・F9 は再審議していない。文書の基本思想と14章構成は維持している。

---

## 0. 監査基盤の確認

| 項目 | 確認結果 |
|---|---|
| タグ解決 | 注釈付きタグ `v5.2.1`（タグオブジェクト `ede4d02`）→ コミット `24d47b3` |
| ツリー一致 | `v5.2.1^{tree}` = `24d47b3^{tree}` = `59be2fd0…`（完全一致） |
| `origin/main` との差 | `lambda3_detector/README.md` のみ。実装ツリーは同一 |
| 文書ヘッダのリンク | `tree/24d47b395d…` を指しており**正しい**（修正不要） |
| 第14章の参照パス | 11件すべて `v5.2.1` 時点に存在することを `git cat-file -e` で確認 |

**軽微な申し送り**：依頼本文は添付を `..._rev2.md` と呼んでいるが、受領ファイルおよびその文書版表記は第3稿（`rev3`）である。監査は受領した第3稿に対して実施した。

---

## 1. 数学的誤りの有無

**第3稿に数学的な誤りは発見されなかった。** 全14章の数式を凍結実装と逐一照合し、以下はいずれも実装と**厳密に一致**していた（抜粋）。

| 記述 | 実装根拠 |
|---|---|
| Jump の $J_{t,w}$（直前窓に当該フレームを含まない／母標準偏差） | `streaming/jump_streaming.py` `_raw_at`：`seg = sig[s:t]`、`np.std(seg)` |
| Gradual の係数を**逆順にしない**こと（古い順データに添字順のまま掛ける） | `gradual_streaming.py` `_causal_gaussian_weights`（$x=0..w-1$）と `_trend_at`（`seg` は古い順）、$\sigma=w/3$ |
| Gradual の寄与採用条件 $t_{\rm rel}\ge\lfloor w/2\rfloor$ | `gate2/streaming_engine.py` L579 `_step_grad_incremental` |
| Reconstruction の $V_r$ を**行**に置く／$\Pi_r=V_r^\top V_r$／遅延ベクトルは古い順 | `reconstruction_streaming.py` `_delay_vec`・`_residual`・`Vt[:k]` |
| Kernel 三次の積率縮約恒等式 | `StatefulGate1Engine._eval_kernel_batch` L639（`c**3 + 3c²t1 + 3c·t2 + t3`） |
| Structural が**SVD射影を伴わない**こと | `structural_streaming.py` `_step_distance`（遅延ベクトルの差のノルムのみ） |
| BIC のパラメータ数 $p^{\rm dim}=(K'-1)+K'd+K'd(d+1)/2$ | `regime_detector.py` `_fit_gmm_adaptive`（`covariance_type='full'`） |
| 合成判定 $R_t=\max_j s_{j,t}/(\theta_{k_t,j}+\varepsilon)$、$S_t=R_t/\tau_{k_t}$、無効閾値の比は0 | `StatefulGate1Engine.process_chunk`（`np.where(val_rows, raw/(thr+1e-12), 0.0)`） |
| 非飽和マージン $M_t=(\ell_{\min}-\ell_t)/q_\ell$（飽和させない・負にもなる） | L636 `margin = (ll_floor - ll)/ll_clean_iqr` |
| 未知判定の領域 $\mathcal A=\{z:\log p_{\rm floor}(Tz)\ge\ell_{\min}\}$、$T$ は恒等または PCA | `fit_predict`（`_floor_proj`、`floor_pca`） |
| KL型レジーム照合 $L_k(S)=\log\det\tilde\Sigma_k+\operatorname{tr}(\tilde\Sigma_k^{-1}S)$ と「$S^{-1}$ を要さない」 | `match_covariance_regime`（`logdet[k] + np.sum(precision[k]*S)`） |
| 参照分散を一律に1とは置かないこと | `RegimeMoments.from_means_covs`：`ref_corr` の対角は $\Sigma_{jj}/(\Sigma_{jj}+\lambda)<1$ |
| $s_{\min}$ の具体値（分散 $0.25\sqrt{2/\max(W_{\rm med}-1,3)}$、結合 $0.25/\sqrt{\max(W_{\rm med}-3,2)}$） | `SpatialMomentDiagnosis.fit`：`se_var_floor`・`se_fish_floor` |
| 再校正ピーク $P_V,P_F$ と `z_threshold` を**超えた**ときの判定 | `_score_raw_dict`：`_peak_var_*`・`_peak_pair_*`、比較は `> thr`（厳密不等号） |
| Helmert 第 $m$ 列の成分（先頭 $m$ 個が $1/\sqrt{m(m+1)}$、第 $m+1$ が $-m/\sqrt{m(m+1)}$） | `ortho_cusum.py` `helmert_basis` |
| $A_k=QV_k\operatorname{diag}(\max(\nu_i,v_{\min})^{-1/2})V_k^\top Q^\top$／Stage 1 $e^{(1)}=D_k^{-1}P(z-\mu_k)$／別モード $PW_k$ | `_prepare_operators`（`project_then_whiten`・`sensor_aligned`・`whiten_then_project`） |
| 減衰付き両側CUSUM $g^\pm=\max(0,\lambda g^\pm_{t-1}\pm e-\kappa)$ | `streaming_engine.py` L1306–1307 など |
| 固定参照台帳 $L_t=L_{t-1}+\max\{0,\|e^{(1)}_t\|_\infty-(1+\kappa_0)\}$、$\kappa_0=$`ts.slack_k` | L1322 |
| リングバッファ作業幅 $\max(2W_l+W_s,128)$、長窓既定 $\max(64,2d)$ | `CausalRegimeRingBuffer.__init__` |
| Scout の $u_B,b_B,q_B,\rho_B,g_B,p_B$ と $\alpha_B=\min(0.25,\alpha L)$、5連続超過規則 | `_evaluate_accumulated_block`（Eモード）＋ `_step_ewma_vec`（`release_run=5`、`sc=max(1,1.2533·mad)`） |
| Dモードの優先度 $\|\bar q_B\|_2/\sqrt d+\tfrac12\|\bar q_B\|_\infty$（Eと重みが逆） | 同関数 Dモード分岐（`mean_disp + 0.5*max_coord`） |
| 予算 $B'=\min(B_{\max},\max(0,B+rm-D))$、64点スケッチ、192件履歴、$f,q_*,H=2L$ と (i)(ii)(iii) 分岐、ランク計算**後**に履歴へ追加 | `_CausalExtraAuditTokenBucket.step` |
| `RETRO_MATURATION_LAG = 56`、`RETRO_CAP = 128` | `streaming_engine.py` L3236・L858 |
| PR #35 の実測値（合成38条件／SMD 24台×3＝72ラン／同一性11条件／Gate 2テスト356件） | 本監査者が PR #35 で自ら測定した値と一致 |

したがって本監査の修正はすべて、**誤りの訂正ではなく、参照の確定と記述の精密化**である。

---

## 2. 修正一覧（指摘箇所 / 実装根拠 / 修正前後 / 修正理由）

### 2.1 実装参照の確定（必須）

| # | 指摘箇所 | 実装根拠 | 修正前 | 修正後 | 理由 |
|---|---|---|---|---|---|
| A-1 | §4.3 末尾 | `_step_grad_incremental` は `gate2/streaming_engine.py` L579 の `StatefulGate1Engine` のメソッド。`streaming/gradual_streaming.py` には存在しない | 「実装：[Gradual](…/gradual_streaming.py)、`_step_grad_incremental`。」 | 「…。ストリーミングの増分経路は [`gate2/streaming_engine.py`](…) の `StatefulGate1Engine._step_grad_incremental`。」 | 関数名が隣接リンクのファイルに属すると読めてしまい、読者が追跡できない |
| A-2 | §4.6 末尾 | `_eval_kernel_batch` は同 L639 の `StatefulGate1Engine` のメソッド | 「実装：[Kernel](…/kernel_streaming.py)、`_eval_kernel_batch`。」 | 「…。三次の縮約評価は [`gate2/streaming_engine.py`](…) の `StatefulGate1Engine._eval_kernel_batch`。」 | 同上。恒等式の実体は縮約を持つエンジン側にある |
| A-3 | §5.4 末尾のリンク行番号 | `fit` は L1122 開始、`_score_raw_dict` は L1308–L1430。旧範囲 `#L1197-L1420` は両方の先頭と末尾を外す | `spatial_moment.py#L1197-L1420` | `spatial_moment.py#L1122-L1430` | リンク先が参照対象の関数を包含していなかった |
| A-4 | §8.2 末尾 | 同関数は `gate2/streaming_engine.py` にある | 関数名のみ（リンクなし） | ファイルへのリンクを付与 | 他章と参照形式を揃える |

### 2.2 定数・初期化条件の補完

| # | 指摘箇所 | 実装根拠 | 修正内容 | 理由 |
|---|---|---|---|---|
| B-1 | §3・§4.1 | `_fit_gmm_adaptive`：`K_physical_max = max(1, n_clean // min_frames_per_regime)`、固定指定でも `max(1, min(int(K), K_physical_max))` | 「K固定の設定もある」に $K'=\max(1,\min(K,\lfloor|\mathcal R|/n_{\min}\rfloor))$ と標本数で縮むことを追記 | 固定指定なら指定値がそのまま使われると誤読できた |
| B-2 | §4.3 | `_grad_lookbacks[w] = max(2, w//4)` の `deque(maxlen=…)` は起動直後は満たない | 「直近の**最大** $\max(2,\lfloor w/4\rfloor)$ 個」へ変更し、起動直後は件数が少ない平均になることを追記 | 常にその件数の平均と読めた |
| B-3 | §4.4 | `drift_streaming.py`：`min_window=20`、`len(seg) < 20` で `0.0` | 「最低幅は20で、20に満たない時点はスコアを0とする（比較の無効化であり正常の確認ではない）」 | 最低幅の値が無く、0 の意味も曖昧だった |
| B-4 | §4.5 | `k = max(1, min(n_components, Vt.shape[0]-1))`、`n_components=5` | 標準 $r=5$ と上限 $r=\max(1,\min(5,\operatorname{rank}-1))$ を追記 | $r$ の値が無く、残差が恒等的に0にならない理由も示されていなかった |

### 2.3 Gate 2 四診断軸の補強（依頼の補強点 B）

| # | 指摘箇所 | 実装根拠 | 修正内容 | 理由 |
|---|---|---|---|---|
| C-1 | §5.3 | `_raw_for_regime_seq`：分母は `np.maximum(raw_diag_V, 1e-6)`（**縮小前**の中心化第二モーメント対角）。`active_b = raw_diag_V > 1e-6` が偽の座標は `eta=1.0` | 分母が $\hat S_{jj}$ で $10^{-6}$ 下限であること、不活性座標は $\eta_j=1$ すなわち $\log\eta_j=0$ となり時間軸の逸脱が出ないことを明記 | 粗さの分母が縮小後か縮小前か、死んだチャネルがどう扱われるかが不明だった |
| C-2 | §5.3 | `if n_adj >= 3:` の `else` 分岐で `log_eta_a`・`log_eta_b`・`skew_lag1` をすべて零に置く | 「隣接組が3組未満の窓では $\log\eta_j$ とラグ1行列をすべて0として返す」 | 第5.4節の表は「判定に使わない」と書いていたが、実装は量そのものを0にしている |
| C-3 | §5.3 | `C1 = (V_curr.T @ V_prev)/outer(denom_curr, denom_prev)`（各切片を再中心化）、`if use_shrinkage: C1 = (1-alpha_b)*C1`、`active_pair` で不活性対を0 | ラグ1行列の中心化手順、縮小時の $(1-\alpha_b)C_1$、不活性対の零化を追記 | $C_1$ の「変換・クリップ等」が具体化されておらず、再実装できなかった |
| C-4 | §5.4 位置行 | `cm_ratio = float(np.clip(cm_ratio, 0.0, 1.0))` | 共通モード比率を $[0,1]$ に切ること、判定量ではないことを明記 | 判定に入ると誤読される余地があった |
| C-5 | §5.4 Path A 段落 | `path_a` のキーは `location_norm`・`variance_frob`・`variance_max`・`coupling_frob`・`coupling_max`（＋`temporal_frob`・`temporal_peak`）。`location_max` と `cm_ratio` と成分別ピークは**存在しない** | Path A の観測量を $C_A$ の定義とともに列挙し、Path A に位置の最大絶対値・共通モード比率・再校正ピーク・ラグ1反対称が無いことを明記。非対称が意図であることと、白色化がセンサ軸を混ぜるという理由を併記 | 「位置・分散・結合に対応させる」だけでは Path A と Path B の観測量が同じと読めた。依頼の「Path AとPath Bの違いを維持」に直接対応 |
| C-6 | §5.4 | `path_b` には `coupling_cov_frob` があるが、`dev_b` の結合判定は `coupling_fisher_frob`・`coupling_fisher_max`・`coupling_pair_peak` のみを見る | 共分散差の RMS は記録されるが結合軸の判定量には入らないこと、分散変化の二重計上を避けるためであることを追記 | 記録量と判定量の区別が付かなかった |
| C-7 | §5.4 判定段落 | 比較は `z_a.get(key, 0.0) > thr` 等。`Z` は符号付きで、各集約量の生値は非負の大きさ | 符号付き $Z$ の比較であり「正常窓より大きい」側だけが軸を立てることを明記。軸×経路×判定量の対応表を追加 | 「軸に属する集約量の最大」だけでは、どの量がどの軸に入るか追跡できなかった。依頼の「診断閾値との対応を補強」に直接対応 |
| C-8 | §5.4 | `diagnose`：D/Eモードは `_long_coupling_diag`（`estimator_mode='B_shrinkage'`、`enable_temporal_lag1=False`、`base_window_size=w_long`）で結合だけを差し替え、`z_b['coupling_pair_peak'] > z_threshold + 2.0` のときは短窓側を保持。`recommended_window_sizes`：Cモードは短長同一幅 | 結合軸だけが長窓に置き換わること、長窓診断器の設定、短窓急峻ピークの例外、Cモードには差し替えが無いことを追記 | 依頼の「現行Eモードと選択可能な他の推定モードを混同しないこと」に直接対応 |
| C-9 | §5.4 | `diagnose`：`cand_ks = list(range(K)) if K <= 12 else {dom_gmm_k, k_cov, prev_stable_regime}`、`RegimeDisagreement` に四型（`location_hijack`／`cross_regime_covariance_mutation`／`chimera_mismatch`／`transition_mixed`） | 候補レジームの集合規則と不一致の四型を明記 | 第5章冒頭に「別々に記録」とあるのみで、候補の作り方と型が示されていなかった |

### 2.4 零空間の適用範囲の補強（依頼の補強点 A）

| # | 指摘箇所 | 実装根拠 | 修正内容 | 理由 |
|---|---|---|---|---|
| D-1 | §6 冒頭 | `_to_1d(events) = events.mean(axis=1)` を使うのは Jump・Gradual・Drift のみ。`fit_predict` の GMM 適合・割当・`score_samples` はいずれも $(n,d)$ の `events_used` に対して行う（`regime_detector.py`） | 平均写像 $a$ の零空間 $\ker a$（次元 $d-1$）を明示し、不変なのは三観測器の**生スコア**だけであることを述べた上で、(1) 後半三観測器は平均を取らない、(2) レジーム層は $d$ 成分すべてを見るので $k_t$ と $\ell_t$ が変わりうる、(3) ゆえに $\theta_{k_t,j}$・$\tau_{k_t}$ が変わり $R_t$・$S_t$・$\mathrm{binary}_t$・$\mathrm{state}_t$ が変わりうる、の三点に分けて記述。割当も尤度も動かない場合に限り判定まで不変であることも明記 | 第3稿も同じ趣旨を一文で述べていたが、**なぜ**レジーム層が零空間の外にあるのか（GMM が $d$ 成分すべてを見るため）という根拠が無く、生スコアの不変と最終判定の不変の境界が追跡できなかった。依頼の「この区別を明記すること」に直接対応 |
| D-2 | §12 不変条件表 | 同上。および `_sub_op` の構成から $A_k\mathbf1=0$ | 「平均観測器の零空間」の行を追加し、$\ker a$ の不変性が生スコアに限ることを表側にも記載。既存の「共通モードの消去」行に $A_k\mathbf1=0$ を併記 | 不変条件の一覧から零空間の射程が読み取れるようにした |

### 2.5 その他の精密化

| # | 指摘箇所 | 実装根拠 | 修正内容 | 理由 |
|---|---|---|---|---|
| E-1 | §5 冒頭表 | Path A の参照共分散は構成上 $I$ | 結合行を「ZCA白色化後の共分散の非対角（参照は構成上 $I$）」へ | 「共分散差」と書くと参照行列を別に引くと読め、§5.4 の記述と齟齬が出る |
| E-2 | §6 | `_stabilize_regimes`：`unknown_mask` が真の間は直前の支持内レジームを保持 | 未知フレームでは直前の支持内レジームで作用素を選ぶこと、正常扱いではないことを追記 | 未知フレームでの作用素選択が未記述だった |
| E-3 | §7 | `query`：抑制条件は `moments.n_regimes > 1 and len(act_X) >= 12 and match_covariance_regime(act_X[-w_s:]) != k`。抑制時も短窓は8点まで背景で補い、長窓純化は `len(act_l_X) >= 16` | 12点・16点・8点の条件を追記 | 「抑える」の発動条件と例外が不明だった |
| E-4 | §8.2 | 同関数：基本枠は `dyn_thr = 1.25 - 0.45*fill`、`base_bucket >= 0.65*base_cost` | Eモードの基本枠と第9章の追加監査枠が別の残高であることを追記 | 第9章の予算式が唯一の予算と読めた |
| E-5 | §10 | `EpisodeDiagnosisRecord.__post_init__` は `auto_suppressed` が真なら例外を投げる（`episode_triage.py` L96–101） | 「構造上 `False` に固定され、`True` を与えると生成時に例外になる」へ | 実装はより強い保証を持っており、記述が実装より弱かった |
| E-6 | §10 | `notification_frame`：`causal frame t >= start_frame when notification emits`、`notification_delay_frames = notification_frame - start_frame` | 「(1) と同じ内部指数系で、通知を出した時点のサンプル指数（開始指数以上、差は `notification_delay_frames`）」へ | 「(1) の内部指数」はエピソード帰属指数そのものと読め、両者の差が消えていた |
| E-7 | 文書ヘッダ | — | 文書版を「完成版（第3稿に対し、実装参照の確定と第5–11章の定量化を反映。v5.2.1 に対する記述整合性監査済み）」へ | 完成版として確定するため |

---

## 3. 実装側の不整合

監査時点では、依頼の「実装上の不整合を新たに発見した場合は報告に留め、無断修正しないこと」に従い報告のみとし、コードは変更しなかった。いずれも**実行される計算には影響しない注釈の誤り**であり、解説書の記述のほうが実装の挙動を正しく述べている。

**その後、依頼者の明示的な指示により注釈側のみを修正した（2026-12-08）。** 修正は docstring とコメントに限り、実行される文は一行も変更していない。検証として、docstring を除去した抽象構文木が修正前後で同一であることを確認している（コメントは構文木に現れない）。閾値・窓幅・係数・判定は不変である。

### 報告 R-1：`streaming/gradual_streaming.py` のガウス係数に関する注釈が実装と逆

- 該当：モジュール冒頭 docstring、`_causal_gaussian_weights` 内のコメント、同モジュールの窓幅説明
- 注釈の主張：「重み = exp(-x^2/(2σ^2)) を x=-(w-1)..0 で評価」「新しい frame ほど重い」「過去 w/2 フレーム」
- 実装の挙動：`x = np.arange(window)`（$0..w-1$）で評価した係数列を、`seg`（**古い順**）に添字順のまま適用する。したがって**最も古い標本に最大の重み**が載る。また寄与の平均件数は `max(2, w//4)` であり `w/2` ではない（`w//2` は寄与の採用開始条件の側に現れる）
- 影響：計算結果への影響なし。注釈だけが誤っている。ただし注釈を信じて再実装すると係数が逆順になり、挙動が変わる
- 解説書側の扱い：第4.3節は「凍結実装は係数を逆順にしない」と明記しており正しい。平均件数も `max(2, ⌊w/4⌋)` と正しい
- **対応**：注釈を実装に合わせて修正済み。`_causal_gaussian_weights` の docstring に「添字 $j=0$ が窓内の最古、$j=w-1$ が現在フレームに対応し、最も古いフレームが最大の重みを持つ。重みを逆順にしてはならない」と明記。モジュール docstring の平均件数を `max(2, w//4)` に訂正。$w=10,\sigma=10/3$ で `weights[0]=0.2146`（最大）、`weights[-1]=0.0056`（現在フレーム）を実測して確認

### 報告 R-2：`streaming/reconstruction_streaming.py` の遅延ベクトル順序の注釈が実装と逆

- 該当：`StreamingReconstructionScorer` クラス docstring
- 注釈の主張：`z_t = [ events[t], events[t-1], ..., events[t-W+1] ]`（新しい順）
- 実装の挙動：`_delay_vec` は `seg = X[t-W+1 : t+1]` を `reshape(-1)` するので**古い順**
- 影響：残差ノルムは座標の並べ替えに不変なのでスコアは変わらない。ただし成分の対応付けや再実装時に誤りを招く
- 解説書側の扱い：第4.5節は $u_t=(z_{t-W+1}^\top,\ldots,z_t^\top)^\top$ と古い順で正しく書いている
- **対応**：クラス docstring の並びを `z_t = [ events[t-W+1], ..., events[t-1], events[t] ]` に訂正済み

---

## 4. 最終監査判定

**判定：適合（PASS）。本書を V5.2.1 の完成版として確定できる。**

| 監査項目 | 判定 |
|---|---|
| 数式と実装上の計算式の一致 | 適合（第3稿に数学的誤りなし） |
| 記号・添字・行列次元・演算順序 | 適合 |
| 数学的作用素と観測対象の対応 | 適合 |
| 校正方法・閾値・窓幅・初期化条件 | 適合（定数4件を補完：B-1〜B-4） |
| Gate 1 と Gate 2 の関係および観測盲点 | 適合（補強点A を D-1・D-2 で反映） |
| 因果的資源配分と予算制約 | 適合（残高の二重構造を E-4 で補完） |
| リアルタイム経路と過去再解析経路の区別 | 適合 |
| 数学的不変条件と実験的確認結果の区別 | 適合（§12 の表に零空間の射程を追記） |
| 実装ファイル・関数名・参照リンク | 適合（4件修正：A-1〜A-4。第14章の11パスは全て実在） |
| 補強点A（平均観測器の零空間） | 反映済み（D-1・D-2） |
| 補強点B（Gate 2 四診断軸） | 反映済み（C-1〜C-9） |
| 変更禁止事項 | 遵守（数学コア・実装・閾値・凍結タグ・14章構成は不変、F8・F9 未再審議、新規実験なし） |

**保留事項**：なし。第3節の R-1・R-2 は、依頼者の明示的な指示により注釈側のみを修正して解消した。実行される計算は不変である（構文木の同一性で確認）。

**監査の性質**：本記録は記述と凍結実装の対応を確認したものであり、検出性能・物理的な故障診断・因果関係・運用上の適合性を評価したものではない。
