# V5.2.2 監査基盤修復 ／ PR #50・#51・修復PR 独立監査報告

* 報告日: 2026-12-09
* 対象: C1 Phase 2 凍結保護 ／ C2 P1b ガード復旧 ／ C3 ダイジェスト検証分離 ／
  C4 通信途絶重複集計の受入契約 ／ R7 GitHub Actions 自動化
* 本報告は **個別判定** と **統合判定** を分けて記す（依頼事項 6）。
* `main` へのマージ・凍結タグの作成・製品コードの修正は**行っていない**。
  最終承認はご主人さま。

---

## 0. 判定要旨

| 対象 | HEAD | 判定 | 根拠の所在 |
|---|---|---|---|
| **V5.2.2 通信途絶パッチ（P1-A／P1-B を含まない）** | `ae1edc16` | **GO（凍結可）** ただし本修復PRの受け入れを条件とする | §3, §5 |
| **修復PR #53（監査基盤・CI・運用仕様）** | `642cfed` | **GO（マージ承認）** F10 は条件に含めない | §2, §3, §10 |
| **PR #50（P1-B 公開参照構築・因果前処理）** | `554a6664` | **CONDITIONAL GO**（差し戻し 2 件、凍結面への影響なし） | §4.1 |
| **PR #51（P1-A Phase 2 ライフサイクル）** | `ee807e3f` | **機能は GO／凍結基準の再宣言が必要（HOLD）** | §4.2 |
| **統合（P1-B + P1-A + 修復）** | `fd034cba` | **再凍結宣言を伴えば GO。宣言なしでは監査基盤が劣化するため NO-GO** | §6 |

**統合判定の核心**：三者は競合なく統合でき、保存・復元は wheel 単独環境の別プロセスまで
ビットレベルで一致した。しかし P1-A は Phase 2 エンジンの凍結セグメントを意図的に
書き換えるため、統合ツリーでは Phase 2 凍結ガードが「宣言済みの理由で赤」になる。
赤いガードは**宣言済みの改変と未宣言の改変を区別できない**。その結果、統合ツリーでは
突然変異 M6（Phase 2 通信途絶判定式の改変）と M8（凍結モジュール名の遮蔽）を検知する
ガードが消滅する。再凍結を明示的に宣言すれば完全に回復する（§6.3 で実測）。

---

## 1. 固定したコミット（依頼事項 1）

| 役割 | コミット |
|---|---|
| V5.2.1 正式凍結（注釈タグ `v5.2.1` = `ede4d020`） | `24d47b395d2add8e4791f4c248a885f44d0684e7` |
| V5.2.2 監査対象（通信途絶パッチ） | `ae1edc16d8b7238677fcf6f7ea28aaeb8de83288` |
| `v5.2-frozen` | `44ad3bfb4120e32b92b086f3521504468e12f8dc` |
| `v5.1-frozen` | `23565560c13d93a836f803e616cac51e12c644ab` |
| P1b 試験ベースライン（削除済みブランチの代替） | `5a09063bd9e329dfe5decdfc31455202e160e850` |
| PR #50 head | `554a6664b7f7b10842a7e0cd54379e2b5c4b54e7` |
| PR #51 head | `ee807e3f476e2eb89ef899b0e0aedefc8be2ce86` |
| 修復PR head（突然変異試験の実測点 `889e22c8`） | `13c3494` |
| 一時統合ブランチ（三者マージ） | `fd034cba7a5569badd2673801eb09da9c82b6a3d` |
| 統合ブランチ 再凍結宣言コミット（**マージ禁止**） | `70e568ba` |

突然変異試験は `889e22c8` 時点で実測した。`889e22c8 → 13c3494` の `tests/` 差分は
`mutation_suite.py` の期待値のみ（12 行追加／6 行削除）であり、**ガード本体は同一**である。

### エンジンダイジェスト（git オブジェクトから算出、作業ツリー非依存）

| リリース | `lambda3_detector/gate2/streaming_engine.py` |
|---|---|
| v5.2 | `8e0d1b51f7434a15` |
| v5.2.1 | `bb128468f909ccb8` |
| V5.2.2 候補 | `43c954344de063f6` |

Phase 2 エンジン（`context_conditioned_nsad/engine.py`）は `ae1edc16` 時点で
`67503ad32ead72f9`。同ファイルは **v5.2.1 時点に存在しない**（`context_conditioned_nsad/`
配下の `.py` は 0 件）ため、Phase 2 の凍結基準は v5.2.1 ではなく `ae1edc16` である。
これが C1 と C3 を分離しなければならない構造的理由である。

---

## 2. 修復の内容

### C1 — Phase 2 エンジンの凍結保護（閉）

`context_conditioned_nsad/engine.py` に三層の保護を追加した。

1. **セグメント単位のバイト凍結**（`tests/freeze_guards/test_frozen_segments.py`）
   `ae1edc16` の AST セグメント 101 件と逐一比較する。**追加は許し、改変と削除は落とす。**
   モジュール直下の文は多重集合として比較するため、`import` の追加は通るが
   定数の書き換えは落ちる。
2. **構造不変量 I1／I2**（`test_comm_loss_invariants.py`）
   通信途絶判定式を `ast.unparse` した文字列が両エンジンで一致すること、
   および pass-1 ループ内の文の順序鎖（非有限時刻ガード → 重複・順序逆転 →
   通信途絶 → ウォーターマーク → 非有限特徴の早期復帰）が保たれること。
3. **振る舞い不変量 I3**
   実エンジンを動かし、閾値 34.9／35.0／35.1 で事象数が 0／0／1 になること、
   NaN 復旧行が二つの状態を記録し `COMM_LOSS_GAP` がフレーム状態になりえないこと、
   非有限時刻が判定も発火させずウォーターマークも進めないことを実測する。

**効果**：Phase 2 判定式の `>` → `>=` 改変（M6）は、本PR以前は**どのガードにも
検知されなかった**。現在は検知される（§3）。

### C2 — P1b ガードの復旧（閉）

`context_conditioned_nsad/tests/test_p1b_tag_swap.py` の
`test_verification_targets_and_existing_p1_are_completely_untouched` は、削除済みブランチ
`exp/carbon-context-conditioned-nsad` を `git rev-parse --short=7` で引いていた。
`check=True` のため同コマンドは終了コード 128 を返し、**試験はアサーションに到達する前に
例外で落ちていた**。すなわち PR #46 が追加した除外指定は一度も実行されていない。

復旧は、ベースラインを**コミットID `5a09063b` で固定**し（main の 30 コミット前の祖先で
あることを検証済み）、`_baseline_diff.survey()` に委譲した。到達不能時のエラーは
`fetch-depth: 0` を原因として名指しし、「ベースラインを失ったら黙って飛ばすのではなく
意図的に再固定せよ」と述べる。本ガードは**今回初めて緑になった**。

### C3 — V5.2.1 と V5.2.2 のダイジェスト検証分離（閉）

`test_release_provenance.py` が三つのリリースのダイジェストを**git オブジェクトから**
算出し、三者が相異なることを対で要求する。既存の固定定数の意味も固定した。
とくに `_v521_fixture.V521_STREAMING_DIGEST` は**名称が誤っており中身は V5.2.2 の値**で
あることをマニフェストに明記した。これにより `bb128468f909ccb8` が初めて主張される。

### C4 — 通信途絶の重複集計に関する PoC 受入契約（閉）

`doc/operations/comm_loss_incident_accounting_contract_ja.md`（131 行）を確定した。

* **相関規則（規範）**：二つの事象が同一の物理的途絶に属するのは、
  **同一の観測ウォーターマークに対して発生したとき、かつそのときに限る**。
  復旧行由来の事象では `prev_timestamp`、明示通知の戻り値では `last_valid_timestamp`。
* 必須要件 R-1〜R-6（戻り値の保全、件数は相関後、継続時間は同一事故内の最大報告値、
  復旧確認の区別、観測母数に `op_counts` を使わないこと、欠損フレーム数は復旧行優先）。
* 参照実装 `tests/freeze_guards/comm_loss_accounting.py` と適合試験 9 件。
  試験は固定データではなく**実エンジンの出力**に対して測る。

背景の数値関係（契約が解消する曖昧さ）:

| 復旧行 | パッチ前の生事象数 | パッチ後の生事象数 | 契約上の事故件数 |
|---|---|---|---|
| 有限値 | 2 | 2 | **1** |
| 非有限値（NaN） | 1 | 2 | **1** |

パッチ前後で生事象数が変わるのは非有限復旧の場合のみであり、生事象数を件数として
使っていた導入側は、**現実が何も変わっていないのに事故率が変わった**ように見える。
契約はこれを相関後の件数で吸収する。

### R7 — GitHub Actions による自動化（閉）

| ワークフロー | 内容 |
|---|---|
| `.github/workflows/freeze-guards.yml` | `fetch-depth: 0` の上で固定ベースラインの到達性を明示的に確認（タグ・main の取得、`git cat-file -e` による `5a09063b`／`ae1edc16` の存在確認）してから 5 ガードを実行 |
| `.github/workflows/regression.yml` | 6 ジョブ行列（gate2 全体／v5.2 ストリーミング回帰／v5.2.1 F10・F11／Phase 2 文脈／Phase 2 埋め込み／因果不変量）、`fail-fast: false` |
| `.github/workflows/guard-self-test.yml` | 突然変異試験 M1〜M8 を週次（月曜）＋ガード／固定値／エンジン該当パスの PR で実行し `guard_self_test.json` を保存 |

`phase2_embedded` の収集失敗は、**凍結配下にファイルを追加せず** CI 側の `PYTHONPATH`
指定で解決した（凍結配下への追加はそれ自体が凍結ガードを壊す）。

---

## 3. 突然変異試験（依頼事項 5 の前提）

修復PR（`889e22c8`）上で実測。5 ガードすべてが**無改変ツリーで緑**、
突然変異 8 件すべて検知、失敗 0。
結果: `results/independent_verification/freeze_guard_mutation_repair_branch.json`

| ID | 改変内容 | 検知したガード |
|---|---|---|
| M1 | コアエンジン通信途絶判定式の閾値比較を反転 | freeze_guards, legacy_frozen_core, v52_digest_pin, v521_digest_pin |
| M2 | コアエンジン pass-1 の文順序を入れ替え | freeze_guards, legacy_frozen_core, v52_digest_pin, v521_digest_pin |
| M3 | `process_chunk` 内の途絶処理を削除 | freeze_guards, v52_digest_pin, v521_digest_pin |
| M4 | v5.1 凍結オラクルモジュールを改変 | 5 ガード全部 |
| M5 | `phase2_embedded` 配下を改変 | freeze_guards, legacy_frozen_core, legacy_p1b_baseline |
| M6 | **Phase 2** 判定式の `>` → `>=` | **freeze_guards のみ** |
| M7 | `lambda3_detector/gate2/spatial_moment.py` を削除 | 5 ガード全部 |
| M8 | 凍結モジュール名を遮蔽する新規モジュールの追加 | **freeze_guards のみ** |

M3 を `legacy_frozen_core` が検知しないのは正当である（同ガードは `process_chunk` の
本体差分を除外指定しているため、その内部は設計上その射程外）。同様に M1〜M3 を
`legacy_p1b_baseline` が検知しないのは `streaming_engine.py` 全体が除外指定だからであり、
これはガードの欠陥ではない。**M6 と M8 は本修復なしでは誰にも検知されない。**

---

## 4. 個別判定（依頼事項 1・6）

### 4.1 PR #50（P1-B）— `554a6664`

**凍結面への影響**：V5.2.2 凍結ツリー 79 ファイルに対し、**改変 0／欠落 0／追加 2**
（`lambda3_detector/model_builder.py`, `lambda3_detector/preprocessing.py`）。
Phase 2 エンジンのセグメントダイジェストは不変（`67503ad32ead72f9`）。**純粋に加法的。**

**新ガードは通る**：`tests/freeze_guards` 61 passed / 3 skipped（skip 3 件は
Phase 2 に明示通知 API が無いことに起因する原理的 skip）。

**既存の凍結コアガードは落ちる**。原因は**追加された 2 モジュールのみ**であり、
これはご主人さまが警告された「新機能追加と凍結対象の混同」そのものである。
本修復が必要だった直接の証拠として記録する。

**試験結果**

| 試験群 | 結果 |
|---|---|
| gate2 全体 | 364 passed / 2 skipped |
| Phase 2 文脈 | 2 failed / 27 passed（失敗 2 件はいずれも旧ガード） |
| Phase 2 埋め込み | 16 passed |
| 因果不変量 | 21 passed |
| `tests/public_api` | **1 failed** / 36 passed |

**差し戻し 2 件（研究開発部門へ）**

1. `tests/public_api/test_distribution.py::test_sdist_wheel_only_install_and_separate_process_restore`
   は `python -m build` の不在で**ハード失敗する**。`build>=1.0.0` は `dev` extra に
   しか宣言されていない。自前の道具が無いときは skip すべきであり、環境差で赤くなる
   試験は「赤を無視する」習慣を作る。当方で `build 1.6.1` を導入した上で再実行し、
   以後は通過することを確認した。
2. `feature_kinds` は全特徴について `'counter'` または `'instantaneous'` を
   明示しなければならず既定値が無い。これは良い設計だが、公開APIドキュメントに
   その旨の明記がない。

### 4.2 PR #51（P1-A）— `ee807e3f`

**凍結面への影響**：凍結ツリーのファイル集合は不変。ただし Phase 2 エンジンの
**凍結セグメント 3 件が改変**されている。

| 種別 | 内容 |
|---|---|
| 改変 | `ContextConditionedNSADEngine`, `.__init__`, `.process_chunk` |
| 喪失 | モジュール直下 `import` 文 1 件（書き換えによる） |
| 追加 | セグメント 20 件 |

`tests/freeze_guards` は 3 failed / 61 passed。失敗の内訳は
`test_no_frozen_segment_was_modified[context_conditioned_nsad/engine.py]`、
`test_no_module_level_statement_was_lost[同]`、
`test_phase2_has_no_explicit_notification_api` の 3 件のみであり、**いずれも設計通りの
発火**である（最後の 1 件は P1-A が `notify_comm_loss` を追加したことを捉え、C4 契約
第 5 節と試験の同時更新を強制する仕掛け）。

**個別に検証した 2 点**

* **`process_chunk`**：追加は末尾の状態代入 2 行のみ。通信途絶の順序鎖は無改変で、
  I1／I2／I3 不変量はすべて通る。
* **`__init__`**：`reference_sufficient` の判定に `ctx_ok` 項が加わる。A/B 実測の結果、
  **正常な参照束では base と P1-A は完全に同一**（状態ヒストグラム、normal-confirmed
  件数、事象件数、台帳値がビット一致）。相違は P1-A が `reference_hold_reason` を
  埋める点のみ（base は空文字列）。
  **劣化させた参照束**（ある文脈の `n_ref_frames` を 5 に下げた場合）では
  base は受理（`True`）、P1-A は拒否（`False`, "Context bundle has no sufficiently
  supported normal context reference (HOLD)"）。
  → **不正入力経路のみの厳格化**であり、正常経路への影響はない。改善ではあるが、
  凍結された運用判定の変更であることは変わらず、**明示的な再凍結判断を要する**。

**試験結果**：gate2 364 passed / 2 skipped、P1-A 自前のライフサイクル試験 17 passed、
Phase 2 文脈 1 failed / 45 passed（失敗は死んだ p1b ガードのみ）、
Phase 2 埋め込み 16 passed、因果不変量 21 passed。

### 4.3 修復PR — `13c3494`

凍結面への変更は**ゼロ**。製品コード・数学的観測器・既存実験結果・凍結タグは
一切変更していない。変更は `tests/freeze_guards/`（新規）、
`context_conditioned_nsad/tests/test_p1b_tag_swap.py` の死んだガード 1 件の復旧、
`doc/operations/`、`.github/workflows/`、`independent_verification/integration/`、
`results/` のみ。5 ガード緑、突然変異 8/8 検知（§3）。

P1b の科学的試験 `test_p1b_bidirectional_tag_swap_and_negative_control_invariance` は
**手を触れていない**。

---

## 5. V5.2.2 正式凍結判定（P1-A／P1-B を含まない状態、依頼事項 2）

対象 `ae1edc16` の**製品コードは一切変更していない**。本修復は監査基盤のみを触る。
したがって凍結対象の内容は PR #52 の最終品質保証報告の時点から変わっていない。

PR #52 が CONDITIONAL GO の条件として挙げた C1〜C4・R7 は本PRで**すべて閉じた**。
加えて、PR #52 の時点では存在すら主張されていなかった事実が二つ判明した。

* P1b ガードは PR #46 以降**一度も実行されていなかった**（C2）。
* Phase 2 判定式の改変（M6）は**どのガードにも検知されなかった**（C1）。

**判定: GO（凍結可）。** 条件は本修復PRの受け入れのみ。
ただし最終承認はご主人さまであり、凍結タグの作成は行っていない。

---

## 6. 統合判定（依頼事項 3・4・5・6）

### 6.1 統合の成立

`ae1edc16` から P1-B → P1-A → 修復 の順にマージし、**三者すべて競合なし**。
統合ヘッド `fd034cba`。

### 6.2 結合試験（依頼事項 4）— 30 検査／失敗 0

ハーネス: `independent_verification/integration/`
結果: `results/independent_verification/integration_probe.json`

| 段 | 対象 | 検査 | 結果 |
|---|---|---|---|
| T1 | **公開参照構築** | 固定参照・文脈参照の往復、特徴契約不一致の拒否、再適合のビット一致、別プロセスでの保存参照読み込み | 6/6 |
| T2 | **因果前処理状態** | 途絶検知、カウンタ巻き戻し検知、4 通りの分割不変性、前方因果性、別プロセス状態復元のビット一致 | 8/8 |
| T3 | **Phase 2 エンジン状態** | 切断点 200／201／400／401 での別プロセス復元、状態辞書往復、他参照の拒否、同一性指紋の 8 領域被覆 | 7/7 |
| T4 | **wheel 単独環境** | wheel 構築、宣言依存関係を伴う清浄 venv への導入、リポジトリへ戻る経路が無いことの確認、別プロセス復元のビット一致、wheel のみでの公開参照読み込み | 9/9 |

とくに T3 の切断点 **200（途絶の直前）と 401（NaN 復旧行の直後）** での復元が
ビット一致したことは、通信途絶処理の状態がチェックポイントに完全に含まれることを
意味する。T4 は本リポジトリが editable 導入されている環境で行ったため、
venv に `.pth` 経由でリポジトリへ戻る経路が無いことを**明示的に主張**している
（さもなければ wheel 単独の結果が偽であるのに真と読めてしまう）。

### 6.3 凍結ガードが無効化されないことの確認（依頼事項 5）

これが統合判定の分岐点である。

**(a) 再凍結を宣言しない統合ツリー `fd034cba`**

突然変異試験の基準測定で、**無改変ツリーの段階で既に 2 ガードが赤**であった。

* `freeze_guards` — P1-A が Phase 2 の凍結セグメント 3 件を改変するため（§4.2）
* `legacy_frozen_core` — P1-B が 2 モジュールを追加するため（§4.1）

赤いガードは追加の改変を区別できない。したがって統合ツリーでは、
**M6（Phase 2 判定式の改変）と M8（凍結モジュール名の遮蔽）を検知する緑のガードが
存在しない**。ガードのコードが消えたわけではないが、**信号が消費されている**。
これは「統合によって凍結ガードが無効化される」に実質的に該当する。

**(b) 再凍結を宣言した統合ツリー `70e568ba`（統合ブランチのみ、マージ禁止）**

P1-A を受け入れる場合に所有部門が明示的に行うべき 2 動作を適用した。

1. `SEGMENT_FROZEN[context_conditioned_nsad/engine.py]` のベースラインを
   `ae1edc16` から統合マージ `fd034cba` へ**再固定**する（これが再凍結宣言そのもの）。
2. C4 契約第 5 節と、その番犬試験
   `test_phase2_has_no_explicit_notification_api` を**同時に**差し替える。

結果、`tests/freeze_guards` は **64 passed / 0 skipped**（候補ツリーでは
61 passed / 3 skipped）。候補時点で skip されていた 3 条項が P1-A の実 API に対して
実行されるようになった。実測した事実:

* `notify_comm_loss(current_timestamp, reason='heartbeat_timeout')` は
  **コアエンジンと引数名・順序・既定値まで一致**する。観測ウォーターマークは
  呼び出し側ではなくエンジン内部の `_last_timestamp` から読まれるため、
  導入側が母数を捏造できない。
* 台帳効果も同一（`n_comm_loss_events` を 1、`op_counts[COMM_LOSS_GAP]` を 1）。
  よって契約第 2・3 節の算術がそのまま Phase 2 に適用できる。
* 戻り値はコアの 7 キーに `last_context_tag` / `last_supported_context_tag` を
  **加えた** 9 キー。相関キー `last_valid_timestamp` は共通。

再凍結後の統合ツリーで突然変異試験を再実行した結果:
**無改変ツリーで緑 4 ガード**（`freeze_guards`, `legacy_p1b_baseline`,
`v52_digest_pin`, `v521_digest_pin`）、**突然変異 8 件すべて検知、失敗 0**。
とくに **M6 と M8 は緑の `freeze_guards` によって検知された**ので、
(a) で消滅していた検知能力は完全に回復している。
結果: `results/independent_verification/freeze_guard_mutation_integration_refrozen.json`
（再凍結前の実測は同 `_before_refreeze.log`）

`legacy_frozen_core` は再凍結後も赤のままである。原因は P1-B の 2 モジュール追加で
あり、同ガードは所有部門の試験であって C1〜C4・R7 の対象外のため**本PRでは触れて
いない**。統合を受け入れる場合は同ガードの再基準化が必要である（§8）。

### 6.4 統合判定

**再凍結宣言を伴えば GO。宣言なしでは NO-GO。**

統合そのものに技術的欠陥は見つかっていない（30 検査／失敗 0）。
拒否理由は機能ではなく**監査可能性**である。P1-A は凍結された運用判定
（`reference_sufficient`）と凍結セグメントを変更するため、
「V5.2.2 の凍結対象」と「P1-A 後の凍結対象」は別物であり、
前者の凍結基準を後者に流用した瞬間にガードは意味を失う。

---

## 7. 環境と限界

### 7.1 PR #52 記録時点からの環境差分（要注意）

| パッケージ | PR #52 記録 | 本検証 |
|---|---|---|
| numpy | 2.3.5 | **2.5.3** |
| scikit-learn | 1.7.2 | **1.9.1** |
| scipy | — | 1.18.1 |
| pandas | — | 3.0.5 |
| numba | — | 0.68.1 |
| pytest | — | 9.1.1 |
| Python | — | 3.13.18 |

数値結果はこの環境で再測しており、PR #52 の記録値との一致を主張していない。
ビット一致の主張はすべて**同一環境内の別プロセス間**の一致である。

### 7.2 データ不在による skip 2 件

gate2 全体試験の skip 2 件はいずれも生データ不在によるものであり、欠陥ではない。

* `test_v521_f10_f11_regressions.py:260` — 探索用 SMD machine-1-4 データセットが
  ローカルに無い
* `test_harness_audit_items.py:117` — Rack 30 キャッシュがこのチェックアウトに無い

生データを gitignore する方針と整合する。PR #52 時点では同試験群は 366 passed で
あった（差は上記 2 件）。

---

## 7.3 F10 チャンク不変性の機械依存（CI で発見、#53 とは無関係）

#53 の CI で `tests/gate2/test_v521_f10_f11_independent.py::test_f10_realtime_channel_is_chunk_invariant`
が落ちた。**これは #53 の変更が原因ではない。** 以下はその証明と、関連 PR との関係。

### 7.3.1 run 間の比較は機械の比較になる

同一コミット `642cfed` で:

| run | event | 結果 |
|---|---|---|
| 48213539811 | pull_request | **全ジョブ green** |
| 48213533241 | push | `gate2-full` と `v521-f10-f11` が failure |

runner が別。したがって二つの run を比べることは**エンジンを比べることではなく機械を
比べること**である。以後の測定はすべて 1 ジョブ内で行う。

### 7.3.2 同一機械・同一 wheel での旧版／候補 A/B

`.github/workflows/f10-ab-probe.yml`（probe commit `acccd81`、ブランチ
`claude/ci-baseline-probe`）で、V5.2.1 `24d47b39` と V5.2.2 候補 `ae1edc16` を
**同一ジョブ内で交互に 3 ラウンド**、replicate 4 本。F10 試験ファイルは両コミットで
バイト同一（blob `6b013b32`）なので変数はエンジンのみ。依存は V5.2.2 ツリーから一度
だけ導入し、各ラウンドは自ツリーの `lambda3_detector` を sys.path 先頭に置く。

| job | CPU | AVX-512 | v5.2.1 | V5.2.2 候補 |
|---|---|---|---|---|
| ab-1 | AMD EPYC 9V74 | あり | **3/3 失敗** | **3/3 失敗** |
| ab-2 | Intel Xeon 6975P-C | あり | 3/3 通過 | 3/3 通過 |
| ab-3 | AMD EPYC 7763 | **なし** | 3/3 通過 | 3/3 通過 |
| ab-4 | AMD EPYC 9V74 | あり | **3/3 失敗** | **3/3 失敗** |

結果: `results/independent_verification/f10_engine_ab_same_machine.json`

1. **機械内では完全に再現的**（3/3 一致）。flaky ではない。
2. **機械間で分かれる。** AVX-512 の有無では分かれない（6975P-C はありで通過、
   9V74 はありで失敗）。分離軸は CPU モデル、すなわちそれに対して選ばれる BLAS
   カーネルであり、PR #55 が報告する `DGEMV`／`DGEMM` の dispatch 差と整合する。
3. **24 回すべてで旧版と候補が同一挙動。** 通信途絶パッチは本現象を導入しても除去
   してもいない。**同一実行環境で旧版にも同じ差が出る。**
4. 失敗環境が特定できた: **AMD EPYC 9V74**。PR #55 は失敗 runner の CPU 構成を
   未確認としていた。

### 7.3.3 本測定自体の欠陥と訂正

上記ワークフローは `code=$?` をパイプライン（末尾 `tail`）の後で取得していたため
**pytest ではなく `tail` の終了コードを読んでいた**。そのため全ラウンドが PASS と
ラベルされ、当初 24/24 PASS として報告した。**そのラベルは誤りである。**
pytest 自身の要約行はジョブログに出力されていたので、上表はログから復元した値で
あり、ワークフローの verdict 列ではない。`acccd81` の verdict 列は使用してはならない。

### 7.3.4 他 PR との関係

* **PR #55**（調査、DO NOT MERGE）: Numba 無効化でも不一致が再現し、原因を Gate 1 の
  GMM 射影とカーネル行列積における単行 `DGEMV` ／複数行 `DGEMM` の dispatch 差
  （およびカーネル 3 次項の括弧付け差）まで特定。フレーム 209 で最大 1 ULP。
  **閾値反例あり**: score `0.9999999999999998` 対 `1.0` で `gate1_binary` が 0 対 1 に
  反転する。したがって「微小誤差だから判定に影響しない」とは言えない。
  V5.2.1 にも同一問題が存在することを独立に確認している。本節 7.3.2 はそれを
  runner 側で裏づける。
* **PR #56**（案 A 実装、DO NOT MERGE）: Gate 1 を既存単行経路へ統一。性能低下
  12 次元 2892→1299 frames/s、38 次元 4323→1558 frames/s（約 55%／64%）。
  独立最終 QA は未実施。
* **#53 との関係**: #53 は製品コードを変更しない監査基盤 PR であり、F10 の原因
  （Gate 1 の数値演算経路）に一切触れない。**F10 の解決は #53 のマージ条件ではない。**

### 7.3.5 #53 をマージすると CI は赤になる

#53 が持ち込む回帰ワークフローは、マージ後 `main` でも走る。F10 は AMD EPYC 9V74
系の runner で確定的に落ちるため、**#56 相当の製品修正が受け入れられるまで CI は
その runner に当たったときだけ赤になる。** これは監査基盤が機能している証拠であって
回帰ではない。試験の除外・許容誤差の緩和・xfail 化は**行わない**（行えば、まさに
この欠陥を見えなくする）。

---

## 8. 研究開発部門への差し戻し事項

| # | 内容 | 所在 |
|---|---|---|
| D1 | P1b ガードは PR #46 以降一度も実行されていなかった（`git rev-parse` が 128 で落ち、アサーション到達前に例外） | §2 C2 |
| D2 | Phase 2 判定式の改変はどのガードにも検知されなかった | §2 C1, §3 M6 |
| D3 | `_v521_fixture.V521_STREAMING_DIGEST` は名称が誤りで中身は V5.2.2 の値 | §2 C3 |
| D4 | `test_sdist_wheel_only_install_and_separate_process_restore` は `build` 不在でハード失敗する（skip すべき） | §4.1 |
| D5 | `feature_kinds` に既定値が無いことが公開APIドキュメントに明記されていない | §4.1 |
| D6 | P1-A は `reference_sufficient` を不正入力経路で厳格化する。正常経路への影響はないが凍結運用判定の変更である | §4.2 |
| D7 | 統合を受け入れる場合、所有部門の `legacy_frozen_core` ガードを P1-B の 2 モジュール追加に対して再基準化する必要がある | §6.3 |
| D8 | 統合を受け入れる場合、Phase 2 エンジンの凍結基準を明示的に再宣言する必要がある（`ae1edc16` → 統合マージ） | §6.3 |
| D9 | F10 のビット厳密なチャンク不変性は**機械依存**であり、AMD EPYC 9V74 では旧版・候補ともに確定的に失敗する。原因は Gate 1 の BLAS dispatch 差（PR #55）。閾値反例が存在するため表現誤差として放置できない | §7.3 |
| D10 | 本件は V5.2.1 にも存在する。したがって V5.2.1 の正式凍結時点でも同じ欠陥が凍結されていた | §7.3.2 |

---

## 9. 変更していないもの

* 製品コード（`lambda3_detector/`, `context_conditioned_nsad/engine.py`,
  `phase2_embedded/` の実装）
* 数学的観測器の定義
* 既存の実験結果（`results/` 配下の既存ファイル）
* 凍結タグ（`v5.1-frozen`, `v5.2-frozen`, `v5.2.1`）
* 本番既定値
* P1b の科学的試験
* `main`（マージしていない）

統合ブランチ `70e568ba` の再凍結宣言は**統合ブランチ上のみ**に存在し、
修復PRには含まれない。

---

## 10. PR #53 最終承認判定

**判定: GO。マージを承認する。**

依頼により、**#53 の監査基盤修復としてのマージ可否**と、**F10 の製品実装上の欠陥の
解決判定**は分離して扱う。F10 の解決は #53 のマージ条件としない。

### 10.1 変更範囲が監査基盤に限られていることの確認

| 対象 | 変更 |
|---|---|
| 製品コード（`lambda3_detector/`, `context_conditioned_nsad/engine.py`, `phase2_embedded/` の実装） | **なし** |
| 数学的観測器の定義 | **なし** |
| 閾値・本番既定値 | **なし** |
| 既存の実験結果 | **なし**（追加のみ） |
| 凍結タグ | **なし** |
| P1b の科学的試験 | **なし** |
| 変更したもの | `tests/freeze_guards/`（新規）、死んだ P1b ガード 1 件の復旧、`doc/operations/`、`doc/verification/`、`.github/workflows/`、`independent_verification/integration/`、`results/` への追加 |

`ae1edc16..642cfed` の差分は 29 ファイル／+5350／−36 で、製品パスへの変更行は 0。

### 10.2 ガードが実際に効くことの確認

* 無改変ツリーで **5 ガードすべて緑**（`legacy_p1b_baseline` は本 PR で初めて緑）。
* 突然変異 **M1〜M8 の 8 件すべて検知、失敗 0**。M6（Phase 2 判定式）と M8（凍結
  モジュール名の遮蔽）は**本 PR 以前はどのガードにも検知されなかった**。
* CI の `mutation` ジョブも **success**。

### 10.3 試験結果

ローカル（`642cfed`）:

| 対象 | 結果 |
|---|---|
| `tests/freeze_guards` | 61 passed / 3 skipped |
| `tests/gate2` | **366 passed** |
| `context_conditioned_nsad/tests` | 29 passed |
| `phase2_embedded/tests` | 16 passed |
| `independent_verification/test_causal_invariants.py` | 21 passed |
| F10/F11 独立試験 | 43 passed |

CI（`642cfed`）: `guards` / `phase2-context` / `phase2-embedded` /
`causal-invariants` / `v52-streaming-regression` / `mutation` すべて success。
`gate2-full` は 1 failed / 363 passed / 2 skipped で、失敗は F10 のみ。

### 10.4 F10 を条件から外す根拠

1. 凍結候補 `ae1edc16` にワークフロー 1 枚だけを足したブランチ（`783a4cb`、製品
   コード・ガード・試験ゼロ）の `gate2-full` が **1 failed / 363 passed / 2 skipped**、
   #53 と同一の失敗・同一の件数。**ベースで赤。**
2. 同一ジョブ内 A/B で、V5.2.1 と V5.2.2 候補が **24 回すべて同一挙動**（§7.3.2）。
3. #53 は Gate 1 の数値演算経路に触れない。原因は PR #55 が特定した BLAS dispatch 差。

したがって F10 は #53 の回帰ではなく、**#53 より前から凍結されていた製品実装上の
欠陥**である。解決は PR #56（案 A）系統の独立 QA に属する。

### 10.5 マージ時に承知しておくべきこと

* #53 の回帰ワークフローはマージ後 `main` でも走るため、**AMD EPYC 9V74 系の runner に
  当たったときだけ CI が赤になる**。製品修正が入るまでこれは続く。これは監査基盤が
  機能している証拠であり、回帰ではない（§7.3.5）。
* 試験の除外・許容誤差の緩和・xfail 化は行っていない。行えば欠陥を隠すことになる。
* `push` と `pull_request` の両方で発火するため全ジョブが二重に走る。CI 費用の無駄だが、
  **同一コミットで結果が割れる**という §7.3.1 の事実はこの二重実行が暴いた。整理は
  F10 の決着後に別途提案する。
* 統合（#50 / #51）および凍結タグの作成は本判定に**含まれない**。

### 10.6 残課題（#53 のマージ条件ではない）

* F10: PR #55 の再現ハーネスを失敗 runner（AMD EPYC 9V74）上で実行し、**CI 固有の
  追加原因の有無**を切り分ける。実施中。
* numba スレッド数の寄与: `.github/workflows/f10-thread-probe.yml` で測定中。
  PR #55 が Numba 無効化でも再現を確認しているため、寄与は小さいと予想されるが
  未確定。
