# Lambda³ NSAD V5.2.3 日本語製品技術仕様書

| 項目 | 内容 |
|---|---|
| 正式凍結版 | Gitタグ `v5.2.3` → `e00697c0b26bf0e66d32d7fd9341b113a2f557b3` |
| 注釈タグオブジェクト | `128758fcd738018c5a89aa7782f26a946f0109ac` |
| P1統合最終承認後の基準 | `cc892877e63a3080b7bddf575c0b965f155cbbb3`（PR #70・#71マージ済み） |
| 現行の配布名・メタデータ版 | `lambda3-detector 0.1.2` |
| 対象読者 | 設備・データ基盤の技術者、導入・運用担当者 |

本書は正式タグの凍結数学と、P1-A（Phase 2ライフサイクル）・P1-B（公開参照構築と前処理）を統合した現行製品の契約を扱う。正式タグとP1承認済みコミットの識別は配備記録に残す。第7章の旧版測定は測定時の識別子を付して保持する。製品受入は独立QAで完了し、実設備PoCでは第8章と第10.10節の現地条件を確認する。[数学的アーキテクチャ解説書](mathematical_architecture_ja.md)・[正式タグの照合](../verification/pr65_v523_release_pins_independent_qa.md)・[P1最終独立QA](../verification/pr70_p1_integrated_independent_qa.md)

## 1. 製品の役割と責任分界

NSADは設備センサの時系列を、事前に校正した正常構造と比較し、逸脱の信号、観測可能性、エピソード単位の診断と通知判断を返すPythonエンジンである。既存監視の横に配置し、最初は記録のみで評価する。計測の取得、設備ID管理、通知配送、設備への制御指令はエンジンの外側に置く。

~~~text
設備・既存監視・ヒストリアン
    ↓ 採取時刻・行ID・設備ID・単位・列順を整える
取込アダプター → NSADStreamingEngine ← 凍結済みの正常参照
    ↓               ├─ リアルタイム観測・通知判断
時刻対応表           └─ 過去再解析・診断（別経路）
    └────────────────→ 監査ログ／監視画面・通知先（導入側）
~~~

| エンジンが行う | 導入側が行う |
|---|---|
| 入力行の受理・拒否、正常参照との比較 | PLC・ヒストリアン等からの取込、単位・配線・時刻の検証 |
| フレーム観測・エピソード化・通知判断 | 通知配送、受領確認、再送・重複排除、既存アラームの維持 |
| 内部状態の保存・復元時の整合性照合 | 設備ごとの保存先、アクセス権、入力位置と監査ログの保全 |
| 保存された正常モデルによる推論 | 正常参照を選ぶ・適合する・再校正を承認する |

## 2. 実行環境と配布識別

- Python **3.10以上**。主要依存は NumPy、SciPy、scikit-learn 等。下限一覧は [現行の依存宣言](../../pyproject.toml)。本書の性能値はCPU経路であり、GPUを前提としない。実機のOS・Python・BLAS・使用スレッド数・依存バージョンを実測記録に残す。
- 対象コミットからsdistを作成し、そのsdistからwheelをビルドする。配備先はwheelと宣言依存を新規venvへ導入する。wheelには `lambda3_detector` と `context_conditioned_nsad` が入り、リポジトリのQA・実験用フィットヘルパーは配備に含めない。
- wheelのSHA-256、フルコミット、Python・数値ライブラリの版、CPUと選択経路を設備マニフェストに記録する。Optimizedの適格条件は第11章。公開クラスで作成した参照と状態を、リポジトリ外の別プロセスで復元して配備を確認する。[公開API・wheel手順](public_model_builder.md)

## 3. 動作前提と正常参照の準備

1. **観測単位を固定する。** 1設備・1観測ストリームを1エンジンで処理する構成を基本とする。センサ名・順序・単位・採取周期・時間軸を設備マニフェストに固定する。動作中にモデル、列順、単位を入れ替えない。
2. **正常期間を選ぶ。** 設備の正常履歴から想定負荷・運転レジームをカバーする区間を選ぶ。既知の故障・保守過程や通信異常を正常参照へ混ぜない。適合と評価は時系列で分離し、適合に使わない正常区間も持つ。
3. **公開ビルダーで三つの適合済みモデルをそろえる。** `fit_frozen_reference` が Gate 1 正常レジーム・観測器、`TwoStageOrthoCUSUM`、`SpatialMomentDiagnosis` を構築する。Gate 2を適合したときの標準化 `gate2_mu` / `gate2_sd`、レジームID、履歴の有無を揃える。学習末尾の履歴を入れる構成では Gate 1 用正規化履歴、CUSUM・リング用の Gate 2 座標の履歴と対応するレジーム列を別々に与える。コンストラクタが学習を行うわけではない。
4. **起動点検を通す。** 次元・列順・単位の突合後、`operational_summary()` の `reference_sufficient` と `reference_hold_reason` を確認する。Gate 1は適合済みスコアラー、クリーン標本数、有限な尤度下限など、空間診断はモーメントと最小参照窓数を確認する。これは内部の最低条件で、設備の正常範囲を十分にカバーしたという認証ではない。未適合・構造の不整合は起動時に例外になる場合がある。

| 主なコンストラクタ設定 | 凍結コードの既定値／取扱い |
|---|---|
| `wakeup_mode`、`extra_silent_audit_budget` | `E_adaptive_allocator`、`0.02`。予算は追加監査に関するもので、CPU利用率2%の意味ではない |
| `target_total_budget` | `None`。設定の有無を運転プロファイルに記録し、目標と実測を区別 |
| `feature_names` | APIでは省略可、PoCでは順序付き・重複なしで指定 |
| `expected_sampling_interval`、`comm_loss_gap_multiplier` | `1.0`、`3.5`。設備側の時刻単位に合わせて明示 |
| `nonfire_exclude_gate1_binary`、`pass_unknown_to_cusum` | ともに `True` |
| `enable_retrospective_v51_triage` | `True`。無効にすると熟成済みエピソード診断の別経路を作らない。Stage 2の区間更新 `retrospective_updates` と区別する |
| `saddle_frames`、`spike_hold_frames`、`echo_hold_frames` | `3`、`2`、`8`。参照・診断側のパラメータと混同しない |

上記既定値とQAの固定条件は同義でない。置き換えられた正常参照や設定を運用中に自動学習する機能は本版の対象外。

## 4. 入力契約と観測状態

### 4.1 Python APIと入力

| API | 入力／戻り値 |
|---|---|
| `process_chunk(X_raw, *, frame_ids=None, timestamps=None)` | `(m,d)` の生特徴量。各メタデータは長さ `m` の一次元列。戻り値は `StreamingEngineChunkResult` |
| `step_frame(x_raw, *, frame_id=None, timestamp=None)` | `(d,)` を1行として処理し、同じ型の長さ1の結果を返す |
| `notify_comm_loss(current_timestamp, reason=…)` | 受信監視から呼ぶ明示的な途絶記録。イベント辞書を返す。観測行を作らず状態を正常にしない |
| `flush()` | 有限リプレイの終端処理。未完了ブロック・最後の候補を処理し、別形式の辞書を返す。連続運用のチャンク境界や通常の再起動に用いない |
| `operational_summary()`、`state_memory_bytes()` | 観測数・状態カウンタ・監査率等の集計と、動的状態サイズ。外部監視基盤への自動送信はしない |

`X_raw` は内部で `float64` へ変換する。送信前に数値・形状・単位を検査し、エンジンのための再標準化を外で重ねない。`frame_ids` は整数へ変換するため、小数値の切り捨てに頼らず発番元で整数を保証する。`timestamps` は同一時間軸・単位の有限数値。実機では生の採取時刻と連番を明示し、**両方をストリームごとに厳密単調増加**にする。同時刻に取得した複数のセンサ値は一つの観測ベクトルに整列する。

IDを省略すると内部の自動連番を使い、時刻を省略すると `frame_id × expected_sampling_interval` で算出する。実時刻の代用にはしない。自動連番は明示IDの呼出しでは進まないため、同じストリームで途中切替しない。再起動後も同じID・時刻規約を保つ。

### 4.2 状態ラベル

| 出力値 | 条件・解釈 |
|---|---|
| `OBSERVED_NORMAL` | 受理済みで、逸脱フラグ・未知フラグがともに立たなかった行。設備の健全性を証明する値ではない |
| `OBSERVED_ALARM` | Gate 1 のバイナリまたは補空間のリアルタイム反応あり。未知も同時に立ちうる。オペレーターへの通知済みとは限らない |
| `OBSERVED_UNKNOWN_REGIME` | 受理済みで、上記アラーム優先条件を満たさず、未知フラグあり |
| `REFERENCE_INSUFFICIENT_HOLD` | 内部の正常参照条件を満たさず観測しない。正常件数・観測母数に加えない |
| `UNOBSERVABLE_MISSING_VALUE` | 非有限な時刻・行の値、入力次元不一致等。ゼロ値として扱わない |
| `REJECTED_DUPLICATE_INPUT` | 直前の処理位置と同一ID **または** 同一タイムスタンプ。異なるIDでも同時刻なら拒否 |
| `REJECTED_OUT_OF_ORDER` | 重複に該当せず、直前の処理位置よりIDまたは時刻が戻った入力。エンジン内で並べ替えない |
| `COMM_LOSS_GAP` | 行の観測ラベルとは別の運用イベント。欠測区間の正常判定を生成せず、復旧後の行には通常の行ラベルが付く |

時刻差が `expected_sampling_interval × multiplier` を超えるか、ID差が `max(3, round(multiplier))` を超えた場合に復旧入力でギャップを報告する。予め受信監視側から `notify_comm_loss` を呼べば、無入力の間も外側の監査ログへ記録できる。明示イベントと復旧時イベントが同じ物理途絶を指しうるので、イベント数をそのまま事故件数としない。有限時刻で欠損した行、または参照保留の行でも、該当する経路では処理位置（ID・時刻）は進む。すでに通過した欠損行を同じIDで後から挿し直さず、補完が必要なら別のオフライン再生として扱う。

## 5. 出力契約と三つの時計

| 出力のまとまり | 主なフィールドと読み方 |
|---|---|
| 入力対応・稼働状態 | `frame_ids`, `timestamps`, `operational_status`, `observable_mask`, `hold_mask`, `normal_confirmed_mask`, `comm_loss_events` |
| Gate 1 | `gate1_score`, `gate1_binary`, `gate1_unknown_mask`, `gate1_regimes`, `gate1_state`, `gate1_severity_margin`, `gate1_per_scorer`。未知・観測不能・未通知を混同しない |
| Gate 2・リアルタイム観測 | `stage1_ratio`, `realtime_stage2_ratio`, `realtime_ratio`, `realtime_flagged`, `realtime_stage2_flagged`, `realtime_audit_flagged`, `frozen_cumulative_ledger`, `stabilized_regimes`, `dominant_sensor`, `dominant_sign` |
| エピソード・通知 | `in_candidate_episode_mask`, `in_notification_hold_mask`, `diagnosed_episodes`, `lifecycle_decisions`, `emitted_notifications`。配送対象は導入方針に従いこの通知判断から選ぶ |
| 過去再解析 | `retrospective_updates`（`start_valid_index`, `end_valid_index`, `decision_valid_index` と区間配列）、`retrospective_v51_episodes`, `retrospective_v51_decisions`。既に発したリアルタイム通知と混ぜない |

行配列は入力順・入力件数に揃う。観測不能行はNaN・0・False・−1などの初期値を含むため、表示・集計・JSON化ではマスクを先に適用する。正常率の分子は `normal_confirmed_mask`、観測率は `observable_mask` から計算し、参照保留や欠損を正常側へ補わない。`hold_mask` は参照不足の行状態、`in_notification_hold_mask` は観測後の通知管理であり別の信号である。

| 時計 | 用途 |
|---|---|
| 設備・採取時計 | 元の入力ID、センサを採取した時刻、設備側の既報警報・保守記録 |
| エンジン内部の有効観測時計 | 受理行だけを数える。エピソードの `start_frame` / `end_frame` / `notification_frame` や区間更新はこの連番で、元の行IDではない |
| API返却・受信時計 | 呼出しから結果が返った時刻と、別途配送した場合の受信時刻。両方を必要に応じて記録する |

取込アダプターは `observable_mask` を使って**ストリームID＋内部指数 → 元ID・採取時刻**を永続化または入力ログから復元できるようにする。例えば受理したIDが 100、101、103、104 なら、初回起動時の内部連番は 0、1、2、3。内部指数2を設備ID102と結合すると先行時間を誤る。再起動をまたいで、入力位置・対応表・エンジン状態の整合をとる。

リアルタイム観測は将来フレームで同じ時点の値を書き換えない。通知判断の帰属フレームはこれと別に読み、実際のAPI出力にはエピソード終了・整定待ちがある。保持中の異常に一律の最大通知遅延は定義しない。過去再解析の熟成は受理観測 **56フレーム**（リング容量128）。通常運転では時点 $i$ の素材を $i+56$ で再解析用ライフサイクルに渡し、実際のエピソード返却には区間終了・整定と呼出し境界も関わる。これは56秒やオペレーターへの配送期限ではない。有限リプレイの `flush()` は末尾の未熟成データをその時点までの証拠で排出する例外である。

## 6. 状態管理、復元と運用耐障害性

### 6.1 状態と保全単位

チャンク間で、観測窓、レジーム別リング、CUSUM/EWMA、監査予算と優先度履歴、未完スカウト、エピソード・通知判断、過去再解析待ちを継承する。ID・時刻の処理位置と集計も保存対象。入力総履歴を再読み込みする方式ではない。動的状態、静的な適合済みモデル、チャンクの一時配列、外部の入力・監査ログは別に容量を見積もる。**単一ストリームを同時に複数の呼出しで更新しない**運用とし、処理・保存・切替を直列化する。

| API・識別情報 | 仕様 |
|---|---|
| `save_checkpoint(path, *, include_fitted_models=True)` | 状態、同一性指紋、設定次第で適合済みモデルを保存。隣接する一時ファイルへ書いて置換。SHA-256文字列を返す |
| `load_checkpoint(path, *, fitted_models=None, expected_config=None, expected_feature_names=None)` | 版、破損チェック、指紋スキーマ、次元、モデル等との整合を検査。モデルなし保存では適合済み3モデルを渡す |
| `get_identity_fingerprint()` | Gate 1、CUSUM、空間診断、校正状態、観測設定、特徴量順序の6領域と合成指紋。領域名は調査の手掛かりで、故障箇所の断定ではない |
| 現行コア形式 | `nsad_stateful_streaming_v3`。6領域の指紋スキーマ `nsad_v5.2.1_identity_v1` と数値同一性を照合する。旧コアv2の移行は第11.3節、Phase 2の専用v2は第10.7節 |

PoCでは設備・ストリームIDで保存先と配備構成を結び、復元時の `fitted_models`、`expected_config`、`expected_feature_names` は**保存ファイルとは独立の配備情報**から与える。期待設定は未指定項目が保存値に戻るため、照合すべき項目をマニフェストに列挙する。何も与えずに埋込みモデルから復元できても、別設備の整合した保存状態を拒否できるとは限らない。センサの物理配線・単位は、復元とは別に点検する。

保存形式はPythonのpickle。検査は**信頼できないファイルを安全に開く機能ではない**。サービスアカウントだけが書ける領域に置き、外部から入手したチェックポイントをロードしない。非鍵付きSHA-256は真正性保証ではない。一時ファイルからの置換は、電源断後の永続化、監査ログや外部配送まで含めたトランザクションを保証しない。

### 6.2 復旧手順と異常時の扱い

1. **保存**：処理呼出しが返ったところで、設備ID・版・確定した入力位置と出力ログを記録して状態を保存。チェックポイントと外部ログの対応を残す。保存周期は許容する再処理量から決める。
2. **同版再起動**：同じ設備、同じ版、同じ参照・列順の状態を復元。復元できた入力位置の直後から、同じ採取時刻とIDで再開。停止を終端 `flush()` と同一視しない。再処理が生じた場合は外側のログと照合する。
3. **形式の更新**：コア旧v2からは第11.3節の照合付きリプレイで移行する。Phase 2は専用形式と配備条件を用い、保存データが欠損した場合は第10.7節の復旧境界を選ぶ。
4. **破損・版不一致・同一性不一致**：復元を停止。`CheckpointIdentityError`、`ValueError`、読込失敗などを保存し、設備ID・モデル版・列順・直近の保存記録を突合する。確認なしに初期状態へ戻して「正常」として再開しない。
5. **途絶・欠損**：設備側の既存警報を維持。無観測時間は集計上も無観測。復旧入力で観測は再開するが有効観測時計は空白を詰めるため、同一エピソードが途絶をまたぎうる。途絶中も異常または正常が継続したと推定しない。
6. **リング退避ガードなど途中例外**：処理を停止し、直前の整合した保存状態、入力・設定・例外を保全して調査へ回す。同じ可変インスタンスへ盲目的に再投入しない。過去再解析で消えた値をゼロにして続行しない。

**導入確認：パッケージとQA用モデルの互換性。** 固定コミットの非editableインストールをチェックアウト外で使用し、公開クラスだけで作った6次元の合成モデルを別プロセスで復元した。継続95フレームの観測マスク、Gate 1・リアルタイム比、出力通知の帰属フレームは連続実行と一致。一方、独立QAのフィットヘルパーで作ったモデル込みチェックポイントは、同じ固定ソースのチェックアウト内では復元後65フレームが一致したが、インストール環境だけでは `ModuleNotFoundError: No module named 'tests.smd'` で拒否された。公開モデルだけのスモーク試験は配布経路の確認であり、SMD試験の再現を意味しない。導入時は**実際に使う参照モデルと保存ファイルを、実際の配備環境・別プロセスで**事前に復元試験する。

通知の外部配送はエンジン状態の外側である。監視先へ接続する場合は、ストリームで名前空間を分けた安定なイベントID、永続化した未配送記録、配送先の重複排除を設計し、配送前および配送先受理直後・応答記録前の再起動を別途試す。**エンジンの再起動等価性は、外部配送の exactly-once 保証ではない。**

## 7. 性能・独立検証の実測

### 7.1 V5.2.1の独立性能測定

[最終独立検証 §8.1](https://github.com/miosync-masa/NSAD/blob/v5.2.1/doc/explorations/v521_release_qa.md#L434-L466)。独立検証のコンテナで単一プロセス、設定箇所ではOMP/OpenBLAS/MKL各1スレッド。Eモード、追加監査率0.02。チャンク速度は64フレーム入力、単フレーム遅延は最初の20,000フレームを `step_frame()` で計測。チャンク速度と単フレーム遅延は別計測。msはエンジン処理であり、採取・待ち行列・通知整定・ネットワーク・外部配信を合算した値ではない。

| 合成入力 | 12次元・100,000フレーム | 38次元・25,000フレーム |
|---|---:|---:|
| チャンク64の時間／処理速度 | 24.84 s／4,026 frames/s | 7.39 s／3,381 frames/s |
| 単フレーム処理 中央値／p95 | 0.324／0.748 ms | 0.353／0.838 ms |
| 同 p99／観測最大 | 1.97／6.08 ms | 3.49／12.40 ms |
| 動的状態サイズ（終了時、報告値） | 537.5 KB | 1,627.9 KB |
| 熟成キュー最大件数 | 56 | 56 |

SMD実データ24台（38次元）の動的状態は **2.53–4.38 MB**。合成試験と入力・構成が異なり、いずれもRSSや設備ごとの固定上限ではない。V5.2での105万フレーム試験は長時間運転の別の根拠であり、V5.2.1の全件等価性や新設備の稼働保証には使わない。

容量計画は上記fpsの割り算だけで行わず、設備台数・周期、同時バースト、欠損、キュー、診断・配送負荷を再現し、現地の処理p95/p99、最大観測値、RSSを計測する。採取からAPI返却・受領までの遅延も別に計測する。F8の40%は等価密演算率の設計目標で、既報V5.2の長時間観測器0.4859、統合試験0.4301では未達。これはCPU利用率の測定ではない。

### 7.2 検証の範囲と結果

| 項目 | V5.2.1時点の独立検証 |
|---|---|
| 過去再解析の分割非依存 | 合成38条件（観測された最大チャンク900）。SMD 24台×3入力分割の72ランで参照実装と等価 |
| 熟成処理と耐障害 | 早期確定なし、検証中の退避ガード例外なし。熟成窓内の異常入力16ケース・別OSプロセス復元3ケースを確認 |
| 復元の同一性と非回帰 | 不一致11条件を拒否。試した設定でV5.2リアルタイム18配列と通知結果を維持。Gate 2全356テスト合格 |
| SMDでの通知件数 | 24台合計でリアルタイム経路2,780件、バッチ比較2,590件。+7.3%は処理中のリアルタイム通知とオフライン比較の件数差。終端や判断経路が異なるので、ゼロホライズン単独の効果・捕捉改善・誤報増加率とは解釈しない |

検証は実装等価性と運用特性が対象。3,381 frames/sや3.49 msを他の環境のSLAに転用しない。観測されていない設備の捕捉率、誤報率、リードタイムはPoCで別に測る。

### 7.3 V5.2.3とP1の独立受入

| 証拠 | 測定条件と結果 |
|---|---|
| V5.2.3凍結準備の実測と#64の照合 | EPYC 9V74適格環境。Standard／実Optimizedの数値契約各12件、OpenMP 1/4/8、未初期化の子プロセスでの復元、wheel別プロセス試験、M1〜M8を確認 |
| P1-B（#66） | 参照構築・校正、静的参照pickle、因果前処理、コアv3と配備を独立検証 |
| P1-Aの耐久（#69 §2.7） | Phase 2・4次元合成ストリーム、500行チャンク、単一プロセスのコンテナ実行。1,050,000フレームを727.4秒（1,443.5 frames/s）で処理。100回の保存復元で台帳・Gate 1スコア・状態ラベル・途絶イベントが連続実行とビット一致 |
| P1-Aの動的状態（同測定） | 307,420→309,655バイト、推定傾き −0.0041バイト/フレーム。RSS 257,052→259,228 KB、熟成待ちキュー56件。動的状態とRSSは別の測定量 |
| P1最終QA（#71） | Standard／実Optimizedで公開API各46/46、統合プローブ各30/30、受入ダイジェスト一致、CI 21/21、変異検知20/20 |
| P1統合切断（#71 C-2） | 2,600行の参照（DAY/NIGHT）と240行の合成入力。途絶2回、非有限復帰時刻、カウンタリセット、HOLDを含む。239/239切断で `gate1_score`・状態ラベル・累積台帳が一致し、途絶イベント保存則と診断・判定・通知・遡及件数に違反0。終端 `flush()` 後の診断・判定・通知は各1件 |

受入と性能の根拠は別の測定である。V5.2のPR #33による長時間コア試験、上表のPhase 2耐久、P1最終QAの240行切断スイープは対象と測定条件が異なる。比較用のPR #57ではEPYC 9V74・Python 3.13.18・BLAS各1スレッド・K=2で、単一エンジンに64行を投入した3反復の中央値が、12次元で1,319→1,574行/秒、38次元で1,573→2,265行/秒（Standard→Optimized）。設備の周期・同時負荷・外部配送を含めた予算は現地で測る。[PR #57の性能測定](../../validation/optimized_gate1/reqa/README.md)

監査報告と機械可読記録。[#64報告](../verification/v523_freeze_preparation_independent_approval.md)・[#64 JSON](../../results/independent_verification/v523_freeze_preparation_approval.json)・[#66報告](../verification/pr50_p1b_public_api_independent_qa.md)・[#66 JSON](../../results/independent_verification/pr65_pr50_independent_qa.json)・[#69報告](../verification/pr51_p1a_phase2_lifecycle_independent_qa.md)・[#69 JSON](../../results/independent_verification/pr51_p1a_independent_qa.json)・[#71報告](../verification/pr70_p1_integrated_independent_qa.md)・[#71 JSON](../../results/independent_verification/pr70_p1_integrated_qa.json)

## 8. 適用範囲とPoCの受入確認

**使える条件**は、観測したい変化が選定したセンサ・特徴・採取間隔に表れ、対応する正常レジームの参照が用意できること。未知の運転を検出しても、それだけで物理故障を同定しない。F9の微弱変化・自己相関での感度は評価条件に依存し、既報の振幅を他設備の一律最小検出限界としない。自動制御、故障原因の確定、残寿命推定は本仕様の対象外。

| 受入項目 | 合格の見方 |
|---|---|
| 設備・列の対応 | 設備ID、センサ名、列順、単位、採取周期を現場表と突合。符号・桁・既知の運転切替を点検 |
| 同じ実測列での分割・復元 | 1行・固定・不規則チャンクで同じ入力を再生し、観測・診断・通知の対応を比較。別プロセスで途中復元し、版や設備・モデル不一致を拒否 |
| 途絶・時刻対応 | 非ゼロ開始ID・1行の欠落・同一時刻の別ID・保留中の再起動を含む短い再生で、正常誤計上なし、内部指数と実時刻の照合を確認 |
| 正常区間での無音観測 | 設備・シフト・レジーム別の観測可能時間、未知／保留率、通知件数を記録。件数だけで誤報とせず、通常変動かを現場担当と確認 |
| 調査済み事象の再生 | 既存警報・保守記録と採取時計を揃える。例：ファン回転数、温度、電力、負荷、初回警報・交換時刻。正常の負荷切替も対照に置き、観測上の先行と通知先で実際に使える先行を分ける |
| 容量・運用 | 現地の処理p99、RSS、欠測、通知負担を測り、運用許容値を満たす。接続する場合のみ、外部配送の停止・再送・受領試験を行う |

先行時間は `既存監視の基準時刻 − NSAD側の比較時刻`。どの基準（初回警報・診断確定・保守介入）かを事前に決め、NSAD側の採取時刻、API返却時刻、受領時刻をそれぞれ使った値を区別する。オフライン再生の壁時計は現場の通知リードタイムではない。「未観測」と「観測されたが反応なし」はレポートを分ける。既存監視の置換、通知の自動連携、実機制御への利用は、この受入とは別の決定とする。

## 9. API接続例と出典

公開APIだけで構築・保存・別プロセス復元するコアとPhase 2の実行例を公開APIリファレンスに掲載する。どちらも配備と同じwheelで試し、設備マニフェストから特徴順・採取周期と、Phase 2では支持タグを指定する。[公開APIリファレンス](public_model_builder.md)

- [V5.2.1 最終独立検証](https://github.com/miosync-masa/NSAD/blob/v5.2.1/doc/explorations/v521_release_qa.md) と [PR #35](https://github.com/miosync-masa/NSAD/pull/35)
- [V5.2の先行検証・長時間運転と遅延の測定](https://github.com/miosync-masa/NSAD/blob/v5.2.1/doc/explorations/v52_final_qa.md)
- [公開エンジン実装](https://github.com/miosync-masa/NSAD/blob/v5.2.1/lambda3_detector/gate2/streaming_engine.py) と [エピソード・通知型](https://github.com/miosync-masa/NSAD/blob/v5.2.1/lambda3_detector/gate2/episode_triage.py)

## 10. Phase 2 — 指令条件付き正常参照拡張

本章は、第1〜9章の凍結コア（`lambda3_detector/` @ `v5.2.1`）を変更せずに、外部の運転指令・スケジューリング条件 $c_t$ に応じて正常参照を切り替える Phase 2 外部拡張パッケージ（`context_conditioned_nsad/`、基準コミット [`5a09063`](https://github.com/miosync-masa/NSAD/tree/5a09063bd9e329dfe5decdfc31455202e160e850/context_conditioned_nsad)）の運用仕様・API契約・独立検証実測・PoC受入条件を定める。条件付き正常参照 $p_N(z\mid c_t)$ の数理構造、文脈残差、複合レジーム指数、および観測経路の相補性の定義は [数学的アーキテクチャ解説書 第3.1節・第6.2節・第8.1節・第12〜14章](./mathematical_architecture_ja.md) を参照し、本章では重複しない。

### 10.1 ContextConditionedNSADEngineの責任範囲と公開API

`ContextConditionedNSADEngine` は、各フレームの観測特徴ベクトルと同時刻の離散指令タグを受け取り、支持済みタグに対応する参照モデルと閾値行を選択してV5.2.3の観測サブシステム（`StatefulGate1Engine`、`StatefulTwoStageCUSUM`、`StatefulEpisodeLifecycleManager`）へ橋渡しする外部オーケストレータである。指令タグの取得・時刻整列・事後情報の排除・累積カウンタのレート変換は取込アダプター側の責任とする。

~~~text
PLC・スケジューラ・ジョブ管理         設備センサ・テレメトリ
    ↓ オンライン因果タグ c_t              ↓ 瞬時量＋因果レート変換後 X_raw
取込アダプター（時刻整列・列順検査・カウンタ前処理）
    ↓ (X_raw, context_tags, frame_ids, timestamps)
ContextConditionedNSADEngine ← ContextConditionedFitBundle（個体別・タグ別凍結参照）
    ├─ 支持済みタグ：条件付き参照比較 → StreamingEngineChunkResult（第5章と同型）
    └─ 未知・参照不足タグ：CONTEXT_UNSEEN_OR_THIN_HOLD（正常・異常のいずれも主張せず保留）
~~~

| 公開関数・メソッド・属性 | 入力／戻り値・現行仕様 |
|---|---|
| `fit_context_reference(X_ref, tags_ref, *, feature_names, config=None, min_context_ref_frames=200, scale_floor_ratio=0.05)` / `save_reference(bundle, path)` / `load_reference(path, *, expected_feature_names)` | `lambda3_detector.model_builder` の公開参照構築・信頼済み永続化API。`ContextReferenceBundle`（`ContextConditionedFitBundle` サブクラス）を返し、QA用モジュールに依存せず wheel 単独環境で保存・復元可能（下位互換の `fit_context_conditioned_bundle` も維持）。実運用推奨は `ReferenceFitConfig(K=1)`（方式 `M2`） |
| `CausalRateTransformer(*, feature_kinds, expected_sampling_interval, comm_loss_gap_multiplier=3.5, rate_time_unit=1.0)` | `lambda3_detector.preprocessing` の公開因果レート前処理器。名前照合で累積カウンタを後退差分レートへ変換し、途絶・負差分・先頭行を `NaN` 化。`get_state()` / `set_state()` / `notify_comm_loss()` を備える |
| `ContextConditionedNSADEngine(bundle, *, wakeup_mode='E_adaptive_allocator', extra_silent_audit_budget=0.02, target_total_budget=None, nonfire_exclude_gate1_binary=True, pass_unknown_to_cusum=True, enable_retrospective_v51_triage=True, expected_sampling_interval=10.0, comm_loss_gap_multiplier=3.5, saddle_frames=3, spike_hold_frames=2, echo_hold_frames=8)` | 構築済み `bundle` からストリーミングエンジンを初期化。**`expected_sampling_interval` の既定値は `10.0`**（第3章の `1.0` と異なるため設備周期を必ず明示指定する）。列数・特徴名重複・モデル次元不整合は起動時に例外送出 |
| `process_chunk(X_raw, context_tags, *, frame_ids=None, timestamps=None)` | `(m, d)`（または1行 `(d,)`）と長さ `m` の `context_tags` を処理し、第5章と同型の `StreamingEngineChunkResult` を返す。同じ数値環境・参照・設定・入力順で単行観測とチャンク観測の数値を照合する |
| `step_frame(x_raw, context_tag, *, frame_id=None, timestamp=None)` | 単フレーム `(d,)` と同時刻タグ `context_tag` を1行として処理し、長さ1の `StreamingEngineChunkResult` を返す（`process_chunk` とビット完全一致） |
| `notify_comm_loss(current_timestamp, reason='heartbeat_timeout')` | 受信監視からの明示的通信途絶記録。観測ウォーターマークや有効観測時計を進めず、直近タグ情報を添えたイベント辞書を返す |
| `operational_summary()`、`state_memory_bytes()`（および `dynamic_state_memory_bytes()`） | `reference_sufficient`、`reference_hold_reason`、実選択経路 `execution_path`、支持タグ集合、切替・`HOLD`・途絶集計、累積台帳、熟成キュー深さ、監査率、動的状態メモリを返す |
| `save_checkpoint(path, *, include_fitted_models=True)` / `load_checkpoint(path, *, bundle=None, expected_config=None, expected_feature_names=None, expected_supported_contexts=None)` | Phase 2 専用形式 `nsad_phase2_context_streaming_v2` による原子的保存・復元。外周 SHA-256、`execution_info.numerical_identity`、8領域 `get_identity_fingerprint()` を状態更新前に照合 |
| `get_identity_fingerprint()`、`execution_info`、`get_state_dict()`、`load_state_dict(state)` | 8領域 SHA-256 同一性指紋辞書、V5.2.3 演算経路・環境情報（第11章）、および全動的状態の辞書入出力 |
| `flush()` | 有限リプレイ終端の未確定エピソード排出。第4.1節と同様に連続運用のチャンク境界や再起動には用いない |

**長時間運転時のメモリ計測**

`dynamic_state_memory_bytes()` とその別名 `state_memory_bytes()` は、Gate 1、CUSUM、ライフサイクル、遡及処理キューの動的状態を見積もる。未知・薄支持タグの累積辞書 `unseen_tag_counts` は対象外であり、動的状態の推定値が一定でも辞書は増え得る。更新と重ならないチャンク間などで、必要な時だけ次の関数を呼ぶ。

```python
from context_conditioned_nsad.diagnostics import unseen_tag_memory

report = unseen_tag_memory(eng)
```

- `tag_count` 件を走査し、`sys.getsizeof` で辞書本体（空でも計上）・文字列キー・整数値を測る。`total_bytes = dict_bytes + key_bytes + value_bytes`。
- 値は同じオブジェクトを1回だけ数える。`unique_value_objects` は実体数、`repeated_value_refs` と `repeated_value_bytes` は合計から除いた重複参照の件数とバイト数。等しい値でも別の実体なら両方を数える。
- 集計範囲はこの辞書内に限る。外部との共有やアロケータの影響があるため、専有量やRSS増分を表さない。計測にはタグ種類数に比例する時間と整数値の実体数に比例する作業領域を使う。タグ名は返さず、サマリーの全件コピーも作らない。
- 工学プロファイルの測定点では `unseen_tag_memory` とプロセス全体の `process_rss_bytes`（Linuxで取得できない場合を含め、未取得は `null`）を別に記録する。`bounded` の判定対象は従来の `dynamic_state_bytes` のみ。

### 10.2 指令コンテキストの入力契約・タグ生成・参照選択

- **入力契約**：`context_tags` は各入力行に対応する離散文字列列（内部で `str(tag)` に正規化）とし、観測特徴量 `X_raw` の列には追加しない。指令値を数値特徴として `X_raw` に混入させる構成は禁止する（[数学的アーキテクチャ解説書 第3.1節](./mathematical_architecture_ja.md#31-指令条件付き正常参照phase-2)）。
- **タグ生成のオンライン因果契約**：時刻 $t$ のタグ $c_t$ は、時刻 $t$ までに確定している操作指令・開始イベント（`start_time <= t`）・既経過の完了エッジ（`end_time <= t`）および参照期間のみで凍結した分位点・リース上限だけから生成する。ジョブ完了後の最終ステータス、将来の再試行総数（`total_seq_no`）、事後集計された平均負荷などの事後列を参照してはならない（リポジトリの [`causal_schema.py`](https://github.com/miosync-masa/NSAD/blob/5a09063bd9e329dfe5decdfc31455202e160e850/context_conditioned_nsad/causal_schema.py) では `EX_POST_FORBIDDEN` 列の参照時に `PermissionError` を送出する）。なお、終了イベント欠落に対するリース上限 `tau_lease_ref` を参照期間一括で推定する場合、評価期間のタグ生成は厳密にオンライン因果となるが、参照期間内のタグ生成はバッチ推定値を用いる点に留意する。
- **参照選択方式**：実設備 PoC で採用する方式は **タグごとに単峰参照を持つ `M2`（`K_per_context=1`）** とする。タグ内でさらに混合成分を自動選択する `M3`（`K_per_context='auto'`）は、補助実障害データでのクリーン別個体発火率（`44.6%`）と、複合レジームの過剰細分化（平均 `15.33` 個、遷移エコー `2,287` 件）の観測に基づき本番適用対象外（NO-GO）とする。凍結モデルサイズの平均は `M2` の **7,836.0 KB** から `M3` の **7,906.4 KB** へ約 **0.9%** 増加した。[一次記録 §3.3–3.4](../explorations/alibaba_context_conditioned_nsad_results.md)

### 10.3 個体別・タグ別の正常参照構築

1. **個体別コミッショニングの原則**：同構成の設備・サーバーであっても個体間の定常負荷やベースラインが異なるため、原則として**設備個体ごとに参照期間を取得して `fit_context_reference` により参照バンドルを構築**する。別個体群を束ねたプール参照は、新設直後で単一機の正常履歴が最低点数（100フレーム）に満たない場合の暫定措置にとどめ、個体履歴が蓄積し次第個体別参照へ切り替える。
2. **タグ別最小標本数**：有限値行のうち `min_context_ref_frames`（既定 `200` フレーム）以上を満たすタグのみが `bundle.supported_contexts` に登録される。1つも `200` フレームに達するタグがない場合、または全体の有限参照行が `max(min_context_ref_frames, 120)` 未満の場合は適合時に `ValueError` となる。起動時は `eng.operational_summary()["reference_sufficient"]` が `True` であることを確認する。
3. **タグ設計の分離可能性確認**：連続的な指令量を中央値などの境界で機械的に細分化しても、境界近傍で実際の正常分布が重なっていれば条件付けの効果は得られない（[数学的アーキテクチャ解説書 第3.1節 `Unfiltered-C5` 感度確認](./mathematical_architecture_ja.md#31-指令条件付き正常参照phase-2)）。タグスキーマは探索用データまたは事前コミッショニング期間で固定し、評価開始後に閾値やタグ定義を調整してはならない。

### 10.4 未知タグ・参照不足時のHOLD

第4.2節の状態ラベルに加え、Phase 2 外部エンジンは以下の行状態を返す。

| 追加出力値 | 条件・解釈 |
|---|---|
| `CONTEXT_UNSEEN_OR_THIN_HOLD` | 入力行の時刻・特徴量は有限で順序も有効だが、`context_tags[i]` が `bundle.supported_contexts` に存在しない（参照期間で未出現、または参照標本数 `< min_context_ref_frames`）。`hold_mask=True`、`observable_mask=False`、`normal_confirmed_mask=False` |

`CONTEXT_UNSEEN_OR_THIN_HOLD` の行では、別タグの参照モデルで代用判定せず、正常とも異常とも扱わない。処理位置（`_last_frame_id`・`_last_timestamp`）および `op_counts`・`unseen_tag_counts[tag]` は更新されるが、エンジン内部の有効観測時計（Gate 1 残差リングおよび CUSUM の受理連番）は進めない。運用監視では `unseen_tag_counts` の急増を「未学習運転パターンの出現またはタグ生成異常」として別枠で監視し、正常確認率の分子・分母に混入させない。なお、長い `HOLD` 区間の直後に支持済みタグへ戻ると、有効観測時計上では `HOLD` 前後の受理行が隣接するため、時間窓スコアラーの解釈時は採取時刻の空白を併せて確認する。

### 10.5 タグ切替時の状態継承と累積逸脱台帳

- **内部状態の連続継承**：支持済みタグ間で `c_{t-1} != c_t` の切替が発生しても、エンジン内部の Gate 1 観測履歴リング、Gate 2 の CUSUM/EWMA 状態、監査トークンバケット、優先度履歴、エピソード管理状態はリセットせず継承し、`n_context_switches` を加算する。
- **固定参照累積逸脱台帳の水位保持**：`frozen_cumulative_ledger` はタグ切替をまたいで単調非減少のまま積算を継続する。チャンク内に `CONTEXT_UNSEEN_OR_THIN_HOLD` 行が挟まった場合も、出力配列の当該行には直前の台帳水位が前方充填され、台帳系列が `NaN` や `0` に落ちない契約となっている（ただし `observable_mask` は `False` のまま維持される）。

### 10.6 累積カウンタ等の前処理要件

固定された正常参照モデルに単調増加する累積カウンタ（OSの累積送受信バイト数、累積I/O回数、積算電力量など）をそのまま入力すると、参照期間の最大値を超えた時点から恒常的に支持外（`OBSERVED_UNKNOWN_REGIME` 飽和・正常確認率ほぼ0）へ退化する。取込アダプターは以下の前処理契約（公開実装 `lambda3_detector.preprocessing.CausalRateTransformer`）を必須とする。

1. **導入前のチャネル性質監査**：公式ドキュメントや列名の名目仕様だけで瞬時値と仮定せず、実測データ上で**非減少ステップ率（$\Delta x_t \ge 0$）と厳密正ステップ率（$\Delta x_t > 0$、定数・死活チャネルとの区別）を両方算出**して累積カウンタ型チャネルを特定する。
2. **名前指定による因果レート変換**：累積カウンタと判定された列は、列番号のハードコードではなく**特徴量名の明示照合**により、厳密に因果的な後退差分レート $\Delta x_t / (\Delta t_t / \Delta t_{\mathrm{unit}})$ へ変換してから参照適合および `process_chunk` に渡す。
3. **境界・異常差分の欠損化**：ストリーム先頭行（$t_0$）、通信途絶閾値を超える時刻ギャップ（$\Delta t_t > \text{comm\_loss\_gap\_multiplier} \times \text{expected\_sampling\_interval}$）、明示的 `notify_comm_loss` 直後の復帰行、および負の差分（カウンタリセット・ラップアラウンド $\Delta x_t < 0$）は `0` で埋めず必ず `NaN` に変換し、エンジンの `UNOBSERVABLE_MISSING_VALUE` 経路で処理させる。
4. **通信途絶復帰行と明示途絶通知の事故件数相関**：現行実装（PR #46 統合済みの V5.2.3 コアおよび `ContextConditionedNSADEngine`）では、`COMM_LOSS_GAP` 判定が非有限特徴量行の分岐より先に実行されるため、有限時刻を持つ途絶復帰行がレート前処理で `NaN` 化されていても同一行で `COMM_LOSS_GAP` イベントと `UNOBSERVABLE_MISSING_VALUE` 行状態の両方が記録される。また、無入力中に `notify_comm_loss()` を呼んだ場合は観測ウォーターマークが進まないため、その後の復帰行到着時と合わせて 1 回の物理途絶につき生イベントが 2 件発生する。導入側アダプターは [通信途絶イベント事故件数算定受入契約](../operations/comm_loss_incident_accounting_contract_ja.md) に従い、同一ウォーターマーク（`last_valid_timestamp == prev_timestamp`）を共有するイベントを 1 事故に相関させ、`op_counts` の総和をフレーム母数に用いないこと（なお `v5.2.1` / `5a09063` 以前の未パッチ版を再生する場合は `NaN` 行で `COMM_LOSS_GAP` が抑制されるためアダプター側事前記録が必要となる）。

5. **厳格JSONと欠損時刻**　前処理イベントの `timestamp` は有限数または `None`（JSON `null`）。非有限時刻の行にIDギャップや保留中の途絶通知が重なったときも、時刻を補わず、行ID・直前の有限時刻・順序・理由を保つ。欠損で観測不能となった行と、永続化する生イベントおよび相関後のインシデントを別に記録する。前処理結果の行配列とエンジンの診断配列にはNaNがあり得るため、イベントの厳格JSON契約と区別する。

### 10.7 Phase 2固有の保存・復元契約と検証状況

- **専用チェックポイント形式と相互読込拒否**：`ContextConditionedNSADEngine` は Phase 2 専用保存形式 **`nsad_phase2_context_streaming_v2`** および8領域同一性指紋スキーマ **`nsad_phase2_context_identity_v1`** を使用する。凍結コア `NSADStreamingEngine` の `nsad_stateful_streaming_v3`（および旧 `v2`・Phase 2 試作 `v1`）とは意図的に非互換とし、相互の `load_checkpoint` は状態変更前に `ValueError` で拒否する。第6.1節と同様に保存形式は信頼済み領域上の Python `pickle` を前提とし、一時ファイル書込＋`os.replace` と外周 SHA-256 により途中破損を検知する。
- **V5.2.3 演算同一性（`numerical_identity`）と運用環境情報の分離**：`get_state_dict()` / `save_checkpoint()` は第11章と同一の `execution_path` 契約に基づき、保存時点の全スレッドプール観測値を `execution_info.environment`（運用記録）に、演算結果を決定する不変条件のみを `execution_info.numerical_identity`（照合対象）に記録する。
  - 両経路（`Standard` / `Optimized`）とも、後から Numba 等が遅延初期化しうる OpenMP プール（`internal_api == "openmp"`）の有無・スレッド数は運用情報として記録し、`numerical_identity` の照合および経路選択から除外する（**E1・E12 非回帰**）。
  - `Standard` 経路では BLAS プールの `num_threads` も運用情報として扱い、保存・復元間の BLAS スレッド数変更を許容しつつ正準単行演算によりビット一致を維持する（**E3 非回帰**）。一方、`Optimized` 経路では構築・保存・復元の全時点で各 BLAS プール `1` スレッドと同一数値環境を要求し、経路不一致・BLAS スレッド変化・CPU／Python／数値ライブラリ版／`array_api_dispatch` 不一致を状態更新前に `CheckpointIdentityError` で拒否する。
- **8領域同一性指紋と全動的状態の保存・復元**：`get_identity_fingerprint()` は ①コンテキストスキーマ（支持タグ集合・複合レジーム対応・`min_context_ref_frames`・`arm_name`・`k_mode`）、②タグ別条件付き正規モデル（GMM/floor-GMM/floor-PCA・文脈位置尺度）、③共有 Gate 1 6スコアラー構造、④Gate 2 `TwoStageOrthoCUSUM` 射影構造、⑤`SpatialMomentDiagnosis` 構造、⑥全層の経験校正閾値・支持下限、⑦実行時観測・ライフサイクル設定、⑧特徴数・特徴名順序と座標整列の 8 領域＋合成 SHA-256 を算出し、不一致を `CheckpointIdentityError` で拒否する。復元時は入力ウォーターマーク、直近タグ／支持済みタグ／複合レジーム、切替・`HOLD`・途絶集計、Gate 1 残差リング、CUSUM/EWMA・未完スカウト・監査バケット、`frozen_cumulative_ledger`（IEEE-754 ビット完全一致）、リアルタイム／過去再解析エピソード管理、および 56 フレーム熟成待ちキューを完全に復元する。
- **前処理状態との同期保存**：累積カウンタを含むストリームでは、`CausalRateTransformer.get_state()` と `ContextConditionedNSADEngine.save_checkpoint()` を同一チャンク境界（外部の同一処理済み入力位置。非有限行では各層の内部ウォーターマークが異なり得る）で対として保存・復元する。`include_fitted_models=False` で軽量保存した場合は、復元時に `load_reference(ref_path, expected_feature_names=...)` で読み込んだ参照バンドルを `bundle=` に与え、`expected_feature_names`・`expected_supported_contexts`・`expected_config` を配備マニフェストから独立指定する。
- **チェックポイント欠損時の再起動境界（方式A／方式B）**：保存状態ファイルを利用せず入力ログから再起動する場合は、**方式A（完全リプレイ：現在エポック先頭からの全件再生による同一 `epoch_id` 継続、既処理区間の外部通知抑止）**と、**方式B（部分リプレイ：直近 `256〜512` 受理フレームのみのウォームアップ再生による新規 `epoch_id` 開始）**を明確に区別する。方式Bでは ①`(stream_id, epoch_id, internal_valid_index)` の名前空間分離、②旧エポック最終 `frozen_cumulative_ledger` の外部監査確定と新エポック `0.0` 起点分離（内部属性への強制書き戻し禁止）、③ウォームアップ区間での通知配送抑止、④境界上の未確定エピソード／56フレーム熟成待ちの区切り記録を必須とする。

### 10.8 P1bによる指令条件付き正常性の実証

Carbon による追加実証 P1b（事前登録 [`3a72776`](https://github.com/miosync-masa/NSAD/commit/3a7277681809ba7672eb273e6312bb83dc8a089d)、評価実装ロック [`4c3d375`](https://github.com/miosync-masa/NSAD/commit/4c3d375fe444d5d3df8b55a8613033c185f82a84)、結果 [`338cf6e`](https://github.com/miosync-masa/NSAD/commit/338cf6e0b5e70a61dbf9297294138753a9bd5842)）では、Alibaba v2018 確認コホート36台（連続無欠損条件を満たした適格33台）の学習・校正未使用区間（Days 5–8）から高負荷99窓（`5,940` フレーム対）・低負荷97窓（`5,820` フレーム対）を抽出し、**観測波形・タイムスタンプ・256フレーム因果ウォームアップ直後の内部状態を完全一致させたまま指令タグのみを置換**して `M0`〜`M3` を比較した（数理的解釈と制約は [数学的アーキテクチャ解説書 第6.2節・第8.1節・第12章](./mathematical_architecture_ja.md#12-数学的不変条件と独立検証) 参照）。

| 評価項目（`Distinct-Tier`、`W_warm=256`） | 実測結果の要点 |
|---|---|
| 負の対照（`M0`・`M1`） | 全 `11,760` フレーム対・両特徴空間でタグ変更に対し完全不変（`max \|diff\| = 0.0`、選択的発火率 `0.00%`） |
| `Rate-5D` における `M2` 持続窓（`>=4/60`）選択的発火率 $P(0,1)$ | `High → Low`：**`39.39%`（`39/99` 窓、逆転 `0/99`）**、`High → Idle`：**`30.30%`（`30/99` 窓、逆転 `5/99`）**、`Low → High`：**`14.43%`（`14/97` 窓、逆転 `1/97`）** |
| `Rate-5D` における `M2` 累積逸脱台帳の不整合側優越率 | `High → Low`：**`91.92%`（`91/99`）**、`High → Idle`：**`93.94%`（`93/99`）**、`Low → High`：**`92.78%`（`90/97`）** |
| `Raw-5D`（生累積カウンタ入力）での退化 | 整合タグ時点で `M2` 総合発火率が `100.00%`（高負荷）・`99.60%`（低負荷）に飽和し、持続窓 $P(0,1)$ は **`0.00%`** に消失 |

本結果は「同一観測に対する正常性判定が指令条件とレート前処理によって適切に切り替わる」という正常性記述能力の実証であり、実障害検出率や誤報率の優越性を保証するものではない。また、P1b は既存確認コホート36台に対する Carbon の追加実証であり、黒子が [PR #41](https://github.com/miosync-masa/NSAD/pull/41)・[PR #43](https://github.com/miosync-masa/NSAD/pull/43)（コミット [`b34a08f`](https://github.com/miosync-masa/NSAD/commit/b34a08f485441c36a4f54955379945cb803db606)）で抽出規則を固定した**新規36台コホート（各層順位 `[12:21]`）での独立確認評価は現時点で未完了**である（完了後に追補する）。

### 10.9 複数設備同時保持時の独立性能測定

黒子による [Phase 2 最終独立検証 §8](https://github.com/miosync-masa/NSAD/blob/18c415c7ec2170d7d7f1604197e545d8b9a5b7e0/doc/verification/nsad_v521_phase2_independent_verification_report.md#L370-L422)（結果記録 [`engineering_profile.json`](https://github.com/miosync-masa/NSAD/blob/18c415c7ec2170d7d7f1604197e545d8b9a5b7e0/results/independent_verification/engineering_profile.json)）。単一クラウドコンテナ・単一プロセス・単一スレッド、5チャネル・支持コンテキスト3種（複合レジーム3）・参照 `4,800` フレームの `M2` 構成における合成ストリーム実測値は次の通りである。

**参照フレーム数の訂正注記（F3）**　引用先の独立検証報告書 §8 にある「6,400フレーム」は誤記。測定時の一次記録 `measurement_conditions.reference_frames` は **4,800フレーム**（BATCH・IDLE・ONLINEの各1,600フレーム）であり、本節はこの値を採用する。[測定時の機械可読記録](https://github.com/miosync-masa/NSAD/blob/18c415c7ec2170d7d7f1604197e545d8b9a5b7e0/results/independent_verification/engineering_profile.json)

| 測定項目 | 独立検証の実測値 |
|---|---|
| 単一エンジン チャンク別処理速度（`24,000` フレーム） | チャンク `1`: `1,251.4 frames/s`／`16`: `2,439.6`／`64`: `2,563.6`／`256`: `2,597.8`／`1,024`: `2,711.4 frames/s` |
| 単一エンジン 単フレーム遅延（`2,950` フレーム） | 中央値 `0.435 ms`、平均 `0.734 ms`、p99 `6.84 ms`、p99.9 `13.41 ms`、観測最大 `27.71 ms` |
| 長時間運転の状態有界性（`60,333` フレーム連続投入） | 動的状態 `452.1–472.8 KB`（最終／初回比 `0.996` で有界）、熟成キュー上限 `56` 件、静的バンドル `2.09 MB`（v2018 6タグ構成では約 `7.84 MB`） |
| **200台同時保持・1フレーム巡回更新**（各360回＝計 `72,000` フレーム、共有バンドル1個） | 1台あたり平均動的状態 **`435,908 B`（約 `436 KB`/台）**、200台動的状態合計 **`87.18 MB`**（エンジンヒープ `86.40 MB`、ピークヒープ `130.14 MB`）、**集約スループット `160.3 frames/s`** |

**複数設備収容時の容量計画上の注意。** 単一エンジンの連続呼出しでは `1,251.4 frames/s` が出るが、200台分の動的状態（約 `87 MB`）を同時に保持して1フレームずつ巡回更新すると、CPUキャッシュ競合により1フレームあたりの実効コストが約8倍に増加し、集約スループットは **`160.3 frames/s`** となる。したがって収容台数の見積りに単一エンジンの `frames/s` を使ってはならない。10秒周期の配備でも、個体別バンドル・動的状態の常駐量とキャッシュ局所性を考慮して目標台数を定める。現地配備では必ず目標台数を同時保持した状態で p99 遅延と RSS を実測する。

### 10.10 Phase 2固有のPoC受入条件

第8章の共通受入項目に加え、Phase 2（`M2`）を導入する PoC では以下の合格条件を追加で適用する。

| 追加受入項目 | 合格の見方 |
|---|---|
| 指令タグのオンライン因果性・時刻同期 | タグ生成経路に事後列が含まれないこと、指令イベント時刻とセンサ採取時刻の時計ずれ・順序逆転がないことを実ログで確認 |
| カウンタ監査・レート前処理と途絶事故相関 | 全入力列について非減少率（$\Delta x\ge 0$）と厳密正ステップ率（$\Delta x>0$）を監査し、`CausalRateTransformer` 等により累積量が名前照合で因果レート変換され、`notify_comm_loss` と `NaN` 復帰行の `COMM_LOSS_GAP` がウォーターマーク相関規則で1事故に集約されることを確認 |
| 別プロセス同期復元と不一致拒否 | wheel のみを導入した隔離環境・別プロセスで `CausalRateTransformer` 状態と `nsad_phase2_context_streaming_v2` チェックポイントを同期復元し、タグ切替・`HOLD`・途絶・56フレーム熟成待ち・累積台帳が連続実行とビット一致すること、およびコア `v3` 形式・経路／環境・特徴順・支持タグ不一致を状態変更前に拒否することを確認 |
| チェックポイント欠損時の `epoch_id` 管理 | 状態ファイルを使わず再起動する運用経路について、完全リプレイ（方式A）または部分リプレイ＋新規 `epoch_id`（方式B）を固定し、方式Bでは `(stream_id, epoch_id, internal_valid_index)` 分離、旧台帳値の外部監査保全、ウォームアップ再生中の通知抑止が機能することを確認 |
| 個体別・タグ別参照支持と `HOLD` 分離 | 主要運転タグが個体ごとに採用設定の支持下限（既定200参照フレーム）を満たすこと。評価レポートで `CONTEXT_UNSEEN_OR_THIN_HOLD` 率と `unseen_tag_counts` を正常率から分離して集計 |
| タグ切替境界の過渡反応監視 | 現実装にはデバウンスがないため、タグ切替直後（例：30〜60秒以内）の発火・通知を定常区間と分けて集計し、切替過渡が運用許容内かを確認（アダプター側で滞留フィルタを入れる場合はその有無を対照比較） |
| 正常確認率・未知率・誤報許容枠の同時監視 | 通知件数の減少だけで合格とせず、`normal_confirmed_rate` と `unknown_regime_rate` を必ず併記する（`Unknown` 飽和による通知0件退化の排除）。条件付けに伴う発火率増加の許容上限を事前に合意する |
| 目標台数同時保持での負荷試験 | 予定収容台数のエンジン（および個体別バンドル）を同一プロセス／ワーカー上に同時保持して巡回入力し、集約スループット・p99遅延・ピークRSSが周期内に収まることを確認 |

### 10.11 未実装・未検証の機能と運用上の制約

| 区分 | 項目と現状の扱い |
|---|---|
| **受入済み** | 公開参照構築、因果レート前処理、wheel単独・別プロセス復元、Phase 2ライフサイクルと専用checkpoint v2、P1受入CI、nullableイベント時刻。詳細は第7.3節 |
| **未実装機能** | 1. 指令タグ切替時のデバウンス・最小滞留時間フィルタ（30〜60秒デバウンスは設計提案でありコード未実装。`process_chunk` は次フレームから新タグを即時適用し、独立検証では切替直後に約 `3.13倍` の発火上昇が測定されている）。<br>2. オンラインサービス混載機向けの `QPS` 指令コンテキストタグ（設計提案のみ、実装・実測ともになし）。 |
| **未検証項目** | 1. **新規36台独立確認コホート（`b34a08f` で固定済みの各層順位 `[12:21]`）におけるレート空間 `M0`〜`M3` 独立評価（未完了・完了後追補）**。<br>2. 実設備フィールドデータにおいてタグあたり `200` フレームの参照履歴で十分な校正精度が得られるかの実機検証（`200` は8日間トレース再生での支持下限）。 |
| **運用・評価上の制約** | 1. 条件細分化は誤報コストを伴い（v2017 別個体クリーン機で `M0: 21.1% → M2: 27.9% → M3: 44.6%`）、`M3` は不採用とする。<br>2. `HOLD` 区間は内部有効時計を進めないため、復帰直後のスライディング窓が実時間上の空白をまたぐ。<br>3. `notify_comm_loss()` と復帰行 `COMM_LOSS_GAP` は同一ウォーターマーク上で並存するため、事故件数算定では第10.6節第4項の相関規則を適用する。<br>4. 実験評価スクリプト群に残る既知の技術負債（[PR #41 独立検証 §9.1](https://github.com/miosync-masa/NSAD/blob/18c415c7ec2170d7d7f1604197e545d8b9a5b7e0/doc/verification/nsad_v521_phase2_independent_verification_report.md#L461-L473)：分散指標集計時のマスク非統一、診断スクリプト側の列番号固定レート変換、実験ランナー内の絶対パス記述）は実験ハーネス側の課題であり、本番アダプターへ流用してはならない。 |

### 10.11.1 実設備PoCで確認する項目

| #71 | 現場で確定する項目 |
|---|---|
| D1 | 有限区間の終端・エポック境界で開いたエピソードを確定する手順と通知の遅延。通常のチャンク境界では状態を継承する |
| D2 | 設備のサンプリング間隔と欠測分布に基づく途絶倍率、受信監視、イベント相関 |
| D3 | 季節・負荷・保守を含む参照の十分性、タグの時刻整合、参照不足・未知時のHOLDの監視 |
| D4 | 調査済み異常での診断タグの妥当性、既存監視との先行時間・通知量の比較 |
| D5 | 配備CPUの実選択経路、p95/p99、同時バースト、処理・配送を含む遅延 |
| D6 | 長期実設備運転でのRSS・動的状態・台帳、再起動と監査ログの継続性 |

[#71の実設備PoC条件](../verification/pr70_p1_integrated_independent_qa.md)

### 10.12 製品配布・パッケージングの整備状況と運用課題

PR #50（公開参照構築API・`CausalRateTransformer`・`pyproject.toml` への `context_conditioned_nsad` 同梱）および P1-A（PR #51：`ContextConditionedNSADEngine` の `nsad_phase2_context_streaming_v2` 保存・復元と V5.2.3 `numerical_identity` 統合）により、以下が整備された。

1. **公開参照構築・前処理・状態保存の一貫提供**：`lambda3_detector.model_builder`（`fit_frozen_reference` / `fit_context_reference` / `save_reference` / `load_reference`）、`lambda3_detector.preprocessing.CausalRateTransformer`、および `ContextConditionedNSADEngine` の `save_checkpoint` / `load_checkpoint` により、`tests/` や実験用モジュールに一切依存しない公開クラス群のみで適合・前処理・推論・別プロセス復元が完結する。
2. **wheel 単独環境での別プロセス同期復元確認**：sdist → wheel をビルドし、リポジトリの `PYTHONPATH` を持たない新規仮想環境（`python -I`、QA モジュール import 禁止）において、公開参照と `CausalRateTransformer` 状態および `nsad_phase2_context_streaming_v2` チェックポイントの別プロセス復元・コア `v3` 形式との相互読込拒否を自動試験で検証する。
3. **継続管理事項**：P1承認時の `lambda3-detector 0.1.1` の検証記録とハッシュは当時の配布物に対応する。現行版の `lambda3_detector-0.1.2-py3-none-any.whl` を配備する際も、第2章の通り必ず Git タグ／フルコミット SHA・wheel の SHA-256・`execution_info` を配備台帳に記録する。公開API全46件とT1〜T4の30件は製品CIに常設済み。Standardと実Optimizedで実行し、結果をJUnit XMLとJSONで保存する。

### 10.13 Phase 2 接続例

特徴量順とタグ列を確定し、通常状態から `fit_context_reference` で参照を作成する。前処理・エンジン・外部ログを同じ処理位置で保全し、別プロセスで復元してから次の入力を投入する。接続例にはタイムスタンプ欠損の途絶と厳格JSONを含む。[wheel単独の実行例](public_model_builder.md)

## 11. V5.2.3 の演算経路と保存契約

### 11.1 選択と適格条件

起動前に `NSAD_GATE1_PATH` を設定する。既定のStandardはPR #56の単行評価とsklearn公開APIを使用する。Optimized要求時、各エンジンは構築時に一度、次の条件をすべて検査する。不適格な環境・モデルではStandardを選択する。未知の設定値は構築エラーとなる。`engine.execution_info` の `path`、`reason`、`environment` で実経路・理由・実行環境を確認できる。稼働中の暗黙の切替は行わない。

| 検査 | Optimizedの条件 |
|---|---|
| 実行環境 | Linux x86_64、CPU名 `AMD EPYC 9V74 80-Core Processor`、Python 3.12.14 または 3.13.18 |
| 数値ライブラリ | NumPy 2.5.5、SciPy 1.18.1、scikit-learn 1.9.1、Numba 0.68.1、llvmlite 0.50.0。array API dispatch無効、専用sklearn演算をロード可能 |
| BLAS | OpenBLASの版集合が0.3.34.237.2と0.3.31.dev。各プールがSkylakeX・pthreads・1スレッド。稼働中も維持する |
| モデル | レジーム用・floor用とも厳密にGaussianMixture型、full covariance。平均・精度Cholesky因子・重みがfloat64のNumPy配列。floor PCAは未使用または厳密にPCA型 |

OpenMPプールは後からNumbaが初期化できる。両経路でその存在とスレッド数は運用記録に残し、数値同一性とOptimized適格判定から除く。`NUMBA_NUM_THREADS` の固定は適格条件に含まれない。検証環境の起動例は `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`。

### 11.2 正準単行演算と判定の再現性

同じ数値環境・モデル・設定・入力順で、Gate 1のカーネルとGMMの実行時評価は既存単行値を正準値とする。Optimizedは作業配列を事前確保し、適格なコアGMMで重み付き対数尤度をregimeとconfidenceに共有する。独立floor GMMとPCA、条件別GMMの単行評価、正常参照の適合と校正はそれぞれ元の演算を使う。

両経路の受入基準はPR #56単行オラクルとのビット完全一致である。入力のチャンク分割を変えても、18出力フィールド、発火、レジーム、累積逸脱台帳、診断・通知レコードが一致する。チャンク終端でのAPI返却時刻は分割に従う。契約12件はK=1/K>1、M2/M3、HOLD、タグ切替、閾値反例、正常参照・校正値を含む。CPUや数値環境をまたぐビット一致は保証対象外である。

### 11.3 コアのcheckpoint v3と旧v2の移行

`NSADStreamingEngine` の保存形式は `nsad_stateful_streaming_v3`。モデル・校正・特徴順・構成の指紋は `nsad_v5.2.1_identity_v1` を継承する。保存・復元時に実経路と演算環境を再取得し、CPU・OS・アーキテクチャ、Python版、依存版、array API、BLASの実装・版・構成を照合する。StandardではBLASスレッド数を運用情報として扱い、Optimizedでは各1を要求する。復元は状態更新に先立って不一致を拒否する。保存時の環境全体は `execution_info.environment`、照合対象は `execution_info.numerical_identity`。旧v3に後者がない場合は前者から導出する。第6章の信頼済み保存領域の条件を適用する。Phase 2の条件付きエンジンの状態管理は第10.7節による。

1. 旧v2ストリームは保存元のエンジン・wheel・依存版で継続する。旧状態、モデル・設定、最終入力ID、配送済み通知と入力ログを保管する。
2. 新規ストリームはv3で開始する。稼働中に移す場合は、同じ適合済み参照と設定を使い、既知の初期境界から完全な入力履歴をv3 Standardへ順序どおり再生する。ID・時刻・欠測・通信途絶・flush境界を含め、照合中の通知は保存だけ行う。
3. 最終入力IDまで全18フィールド、台帳・エピソード・通知を照合し、v3を保存して別プロセスで復元する。次の未処理IDから配送を引き継ぐ。履歴が不完全なら旧エンジンで正規の終了境界まで継続する。切り戻しは保存したv2とその後の入力を使用する。

**既知問題**　ソルバー反復予算試験 `test_raising_the_budget_converges_and_improves_the_objective` は、旧mainからCPU・BLAS依存の失敗が報告されている。探索軌道によって `maxiter=1000` が評価回数上限より先に効く既知の問題として扱う。PoCで診断ソルバーの収束と処理時間を設備プロファイルごとに記録する。[独立再QA報告](../verification/pr56_pr57_independent_requalification.md)
