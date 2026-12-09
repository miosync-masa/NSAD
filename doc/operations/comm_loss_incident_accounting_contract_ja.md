# 通信途絶イベント 事故件数算定 受入契約（PoC 受入条件）

本契約は **導入側アダプターが満たすべき条件**を定める。製品コード（`lambda3_detector`,
`context_conditioned_nsad`）の変更を要求するものではなく、エンジンが「イベント」を報告し
「事故件数」の確定を導入側に委ねているという設計境界を、検証可能な形に書き下したものである。

| 項目 | 値 |
|---|---|
| 対象実装 | V5.2.2 凍結候補（`ae1edc16d8b7238677fcf6f7ea28aaeb8de83288`） |
| 参照実装 | `tests/freeze_guards/comm_loss_accounting.py`（監査基盤。製品コードではない） |
| 適合試験 | `tests/freeze_guards/test_comm_loss_accounting.py` |
| 起因 | 独立品質保証報告 F4・F5（`doc/verification/nsad_comm_loss_patch_independent_verification.md`） |

---

## 1. 背景：なぜ契約が必要か

`notify_comm_loss()` は**観測ウォーターマークを前進させない**。その結果、1 つの物理的な
通信途絶に対してイベントが 2 件計上される。

| 復旧行 | 明示通知 | 復旧行由来 | 生イベント数 |
|---|---|---|---|
| 有限値 | 1 | 1 | **2**（V5.2.2 以前も同じ） |
| 非有限（NaN） | 1 | 1 | **2**（V5.2.2 以前は 1） |

エンジンは重複排除手段も相関 ID も提供しない。したがって**生イベント数を事故件数として
扱った導入系は、V5.2.2 パッチ適用の前後で、現実が何も変わらないまま事故率が変化する。**
本契約はこの一点を塞ぐためにある。

---

## 2. 相関規則（規範）

> **2 つの通信途絶イベントは、同一の観測ウォーターマークに対して発生したとき、
> かつそのときに限り、同一の物理的途絶に属する。**

ウォーターマークとは「最後に受理された観測の時刻」であり、イベントの報告形ごとに次の
フィールドが運ぶ。

| 報告形 | 取得元 | ウォーターマーク | 再開時刻 | 継続時間 |
|---|---|---|---|---|
| 復旧行由来 | `StreamingEngineChunkResult.comm_loss_events[i]` | `prev_timestamp` | `resumed_timestamp` | `gap_duration` |
| 明示通知 | `notify_comm_loss()` の**戻り値** | `last_valid_timestamp` | `current_timestamp` | `outage_duration` |

この規則が正しく働く理由は、ウォーターマークの前進条件そのものにある。

* 行が**受理**されたときにのみ前進する。したがって途絶中に発生した全イベントは同一の起点を共有する。
* 途絶後に最初に受理された行で前進する。したがって次の途絶は必ず異なる起点を持つ。
* **拒否された行**（重複・逆順）と**利用不能なタイムスタンプ**は前進させず、イベントも生成しない。
  したがって事故を分割も結合もしない。

壁時計やタイムアウト閾値を用いた近似を**禁止する**。上記は実装の不変条件から導かれるため、
チューニングの対象ではない。

---

## 3. 導入側の必須要件

### R-1 明示通知の戻り値を保全すること
`notify_comm_loss()` は辞書を**返す**だけで、`comm_loss_events` には**追加しない**。
チャンク結果のみを読むアダプターはこのイベントを完全に取り落とす。戻り値の保全は導入側責任。

### R-2 事故件数は相関後の件数を用いること
事故件数 = 相関後の `incident_count`。`n_comm_loss_events`、`op_counts['COMM_LOSS_GAP']`、
`len(comm_loss_events)` はいずれも**生イベント数**であり、事故件数ではない。

### R-3 継続時間は同一事故内の最大報告値を採ること
ハートビート通知は途絶中に複数回発生しうるが、いずれも過小報告にしかならない。復旧行が
到着すれば、それが継続時間の権威である。

### R-4 復旧確認を区別すること
`confirmed_resumed` は「復旧行由来のイベントが存在する」ことと同義である。明示通知のみの
事故は**まだ復旧が確認されていない**。未確認の事故を復旧済みとして報告してはならない。

### R-5 観測母数に `op_counts` を用いないこと
`operational_status_counts` は**フレーム単位の状態計数**と**イベント計数**を同一辞書に
同居させている。したがって、

* `sum(operational_status_counts.values())` は行数ではない（行数 + 途絶イベント数になる）。
* `operational_status_counts['COMM_LOSS_GAP']` は分母ではない。

有効観測の母数は `cumulative_valid_frames` を用いる。生の行数はエンジンが報告しないため、
アダプター側で数えること。

### R-6 欠損フレーム数は復旧行の推定値を優先すること
`dropped_frames_estimate` は復旧行由来のイベントのみが持つ。明示通知しかない事故では
継続時間と `expected_sampling_interval` から推定するほかなく、その値は推定である旨を
明示して報告すること。

---

## 4. 受入試験（適合判定）

`tests/freeze_guards/test_comm_loss_accounting.py` の全件合格を PoC 受入条件とする。
各試験は本契約の 1 条項に対応し、固定値ではなく**実エンジンの出力**に対して判定する。

| 試験 | 対応条項 | 判定内容 |
|---|---|---|
| `test_notification_plus_recovery_row_is_one_incident` | 2・R-2 | 有限復旧・非有限復旧の双方で、生 2 件が 1 事故に収束すること |
| `test_independent_outages_stay_separate_incidents` | 2 | 3 つの独立した途絶が 3 事故として保たれること（過剰結合の否定） |
| `test_repeated_heartbeat_notifications_during_one_outage_are_one_incident` | 2・R-3・R-4 | 3 回のハートビート通知が 1 事故、継続時間は最大値、復旧未確認 |
| `test_rejected_and_unusable_rows_cannot_split_or_merge_an_incident` | 2 | 重複・逆順・非有限時刻が事故件数と継続時間に影響しないこと |
| `test_event_counts_are_not_a_frame_denominator` | R-5 | `op_counts` の総和が行数を途絶イベント数だけ超過すること |
| `test_phase2_has_no_explicit_notification_api` | 5 | Phase 2 の API 欠落が契約の記述と一致すること |

---

## 5. Phase 2（`ContextConditionedNSADEngine`）の適用範囲

> **この節は統合ブランチ（P1-A 統合時）の版である。** V5.2.2 凍結候補
> `ae1edc16d8b72386` 時点の版は「Phase 2 は明示通知 API を提供しない」であり、
> 正式凍結判定にはそちらを用いる。本節は P1-A（PR #51）を受け入れた場合に
> 契約がどうなるかを確定させるためのものであり、`main` には統合判定が承認される
> までマージしない。

P1-A は Phase 2 エンジンに `notify_comm_loss` / `operational_summary` /
`step_frame` / `save_checkpoint` / `load_checkpoint` / `get_state_dict` /
`load_state_dict` を追加する。したがって Phase 2 は本契約の**全条項の適用対象**と
なる。独立確認の結果として、以下を契約として確定する。

* **署名の同一性**：`notify_comm_loss(current_timestamp, reason='heartbeat_timeout')`
  はコアエンジンと引数名・順序・既定値まで一致する。観測ウォーターマークは
  呼び出し側が与えるのではなくエンジン内部の `_last_timestamp` から読まれるため、
  導入側が母数を捏造する余地はない。
* **台帳効果の同一性**：1 回の明示通知は `n_comm_loss_events` を 1、
  `op_counts[COMM_LOSS_GAP]` を 1 だけ増やす。コアエンジンと同一であり、
  §2 の相関規則と §3 の算術はそのまま Phase 2 に適用できる。
* **戻り値の差分**：Phase 2 の戻り値はコアの 7 キーに
  `last_context_tag` / `last_supported_context_tag` の 2 キーを**加えた** 9 キーである。
  追加は情報提供のみで、相関キー（`last_valid_timestamp`）は共通である。
  R-1 は「戻り値を保全すること」であり、この 2 キーも保全対象に含める。
* **適用条項**：R-1〜R-6 のすべてが Phase 2 に適用される。V5.2.2 候補時点で
  「適用対象外」としていた R-1・R-3・R-4・R-5 の除外は、P1-A 受け入れと同時に
  失効する。
* **試験の対応**：`test_phase2_has_no_explicit_notification_api` は
  `test_phase2_now_exposes_the_notification_api_the_contract_describes` に置き換わり、
  候補時点で `pytest.skip` となっていた 3 件の条項試験
  （条項 1 の phase2 アーム 2 件、条項 2 の phase2 アーム 1 件）が実行される。
  統合ツリーでの実測は 64 passed / 0 skipped（候補ツリーでは 61 passed / 3 skipped）。

---

## 6. 本契約が要求しないこと

* 製品コードの変更。相関はアダプター側で完結する。
* 閾値・既定値の調整。
* 既存の凍結実装・凍結タグ・実験結果への変更。

独立品質保証報告の修正提案 R4（`notify_comm_loss` への相関 ID 付与、または
`advance_watermark` オプションの追加）は**将来版の提案**であり、本契約の前提ではない。
本契約は現行の凍結実装のままで成立する。
