# 公開APIリファレンス（P1-A／P1-B）

本書は正式タグ `v5.2.3`（`e00697c0b26bf0e66d32d7fd9341b113a2f557b3`）を継承するP1承認済み実装 `cc892877e63a3080b7bddf575c0b965f155cbbb3` を対象とする。当時の検証記録は `lambda3-detector 0.1.1` に対応する。以下の導入手順では現行の `lambda3-detector 0.1.2` を用いる。配備記録にはビルド元のフルコミットとwheelのSHA-256を残す。[製品技術仕様書](product_specification_ja.md)・[P1最終独立QA](../verification/pr70_p1_integrated_independent_qa.md)

## 正常参照と推論

| 公開API | 契約 |
|---|---|
| `ReferenceFitConfig(K=1, percentile=99.0, unknown_ll_percentile=0.5, min_frames_per_regime=50, floor_holdout_fraction=0.25, random_state=0)` | 参照適合条件。正の整数Kまたは `"auto"` を指定できる |
| `fit_frozen_reference(X_ref, *, feature_names, config=None)` | Gate 1、二段CUSUM、空間モーメント診断を適合し、`FrozenReferenceBundle` を返す。コア用の連続正常区間の適合経路 |
| `FrozenReferenceBundle.create_engine(*, seed_lookback=True, **settings)` | コア `NSADStreamingEngine` の初期化。特徴順・モデル座標・履歴配列はバンドルから渡る |
| `fit_context_reference(X_ref, tags_ref, *, feature_names, config=None, min_context_ref_frames=200, scale_floor_ratio=0.05)` | タグ別参照と共有Gate 2座標を適合し、`ContextReferenceBundle` を返す。現行 `ContextConditionedNSADEngine(bundle, ...)` に渡す |
| `save_reference(bundle, path)`／`load_reference(path, *, expected_feature_names)` | 適合済み参照の永続化。ロード時に配備側が別に管理する特徴名と順序を照合する |

正常参照は同じ物理単位・列順の有限な連続区間（最低120行）を使う。条件付き参照では各行に同時刻の非空タグ文字列を付ける。データの形から時間の連続性を判定できないため、欠測行を除いて両側を連結すると誤った隣接関係ができる。累積カウンタを使う設備では正常区間にも監視時と同じレート変換を適用する。構築後は `operational_summary()["reference_sufficient"]` を確認する。タグ別標本数200は既定の支持下限で、現地校正の十分性は設備ごとに確認する。[参照構築の実装](../../lambda3_detector/model_builder.py)

コアは `process_chunk(X_raw, *, frame_ids=None, timestamps=None)`、Phase 2は `process_chunk(X_raw, context_tags, *, frame_ids=None, timestamps=None)` を使う。両エンジンに `step_frame`、`notify_comm_loss`、`flush`、`operational_summary`、`state_memory_bytes` がある。Phase 2では未支持タグをHOLDとし、支持済みタグ間の切替で観測履歴・台帳・未完診断を継承する。 `flush()` は有限ストリーム終端の診断確定に用いる。

## 因果レート変換とイベント

`CausalRateTransformer(*, feature_kinds, expected_sampling_interval, comm_loss_gap_multiplier=3.5, rate_time_unit=1.0)` の `feature_kinds` は全列を名前で `counter` または `instantaneous` に分類する。 `process_chunk(X, *, feature_names, timestamps, frame_ids=None)` は入力列順を保った `RateChunk` を返す。エンジン投入前に参照モデル順に揃える。時刻は同一時間軸、IDは非負整数で、有限時刻と行IDをそれぞれ厳密に増加させる。非有限時刻の行も前処理の行IDを消費する。明示IDで設備の欠番を保存する。

レートは直前のカウンタとの差分を経過時間で割る。分母は `Δt / rate_time_unit`。先頭、カウンタリセット、非有限なカウンタ端点は該当レートを欠損化する。時刻の非有限、時刻・IDギャップ、明示途絶通知後の先頭行では全列を欠損化する。有限な復帰サンプルは次行の差分基準になる。 `notify_comm_loss(current_timestamp, *, reason="receiver_timeout")` は有限の通知時刻を取り、即時イベントを返す。

`RateChunk.comm_loss_events` の `timestamp` は有限数または `None`（JSON `null`）。IDギャップや保留中の通知により時刻不明の行でイベントが生じた場合、`frame_id`、最後の有限時刻である `previous_timestamp`（未取得なら `None`）、`reason`、順序を保つ。 `json.dumps(events, allow_nan=False)` で生イベントを永続化できる。行配列には観測不能を表すNaNが残る。

導入側は前処理の明示通知の戻り値とチャンクのイベントを永続化し、エンジン側の明示通知やギャップ記録はその発生元と入力位置付きで別に保持する。1回の物理途絶に即時通知・復帰・複数層の記録が伴い得る。インシデントは観測ウォーターマークと出所を照合して相関し、時刻不明のレコードを `null` 同士の一致だけで併合しない。フレーム母数は観測マスクや行集計を使う。[通信途絶の事故件数算定契約](../operations/comm_loss_incident_accounting_contract_ja.md)

## 保存・復元と公開コード例

| 状態 | 保存・復元 |
|---|---|
| コア動的状態 | `NSADStreamingEngine.save_checkpoint`／`load_checkpoint`。形式 `nsad_stateful_streaming_v3`、6領域指紋。モデル省略時は `fitted_models=(ref.gate1, ref.cusum_model, ref.spatial_diag)` |
| Phase 2動的状態 | `ContextConditionedNSADEngine.save_checkpoint`／`load_checkpoint`。形式 `nsad_phase2_context_streaming_v2`、8領域指紋。モデル省略時は `bundle=ref`。配備マニフェストから `expected_feature_names`、`expected_supported_contexts`、必要な `expected_config` を指定 |
| 前処理 | `get_state()`／同一構成の変換器の `set_state(state)`。途中状態は直前サンプル・時刻・行ID・途絶保留を保持する |

両エンジンとも既定のcheckpointはモデルを含み、専用形式・指紋・実経路・数値環境を照合する。 `pickle` は信頼済み保存領域で扱う。運用側は前処理・checkpoint・外部ログの保存単位を同じ処理済み入力位置にひも付け、同じストリームとエポックから復元する。非有限時刻の行で各層の内部ウォーターマークが異なる場合も、外部の処理済み位置で対応付ける。外部記録・配送の確定は導入側が管理する。[製品技術仕様書](product_specification_ja.md)

下記を `p1_quickstart.py` として保存する。合成の正常区間から二つの参照を構築し、前半で保存、別プロセスで後半を復元する。後半は非有限時刻を伴うIDギャップを含む。例では前処理の生イベントをJSON Linesで保持する。現場では第6章と第10.7節に従い、状態ファイルと外部ログの確定位置を管理する。実設備では合成データを、同じ配備契約で取得したデータとタグに置き換える。

```python
import json
import pickle
import sys
from pathlib import Path

import numpy as np

from context_conditioned_nsad.engine import ContextConditionedNSADEngine
from lambda3_detector.gate2 import NSADStreamingEngine
from lambda3_detector.model_builder import (
    ReferenceFitConfig,
    fit_context_reference,
    fit_frozen_reference,
    load_reference,
    save_reference,
)
from lambda3_detector.preprocessing import CausalRateTransformer

NAMES = ("flow", "pressure", "temperature", "volume_counter")
DT = 1.0
CUT = 80


def make_rates():
    return CausalRateTransformer(
        feature_kinds={
            "flow": "instantaneous",
            "pressure": "instantaneous",
            "temperature": "instantaneous",
            "volume_counter": "counter",
        },
        expected_sampling_interval=DT,
    )


def telemetry(n, seed):
    rng = np.random.default_rng(seed)
    gauges = rng.normal(size=(n, 3))
    gauges[n // 2:] += 3.0
    counter = np.cumsum(rng.uniform(1.0, 3.0, n))
    tags = ["DAY"] * (n // 2) + ["NIGHT"] * (n - n // 2)
    return np.column_stack((gauges, counter)), tags


def append_events(path, events):
    with path.open("a", encoding="utf-8") as stream:
        for event in events:
            stream.write(json.dumps(event, allow_nan=False) + "\n")


def ingest(rates, core, phase2, raw, tags, ids, times, root):
    chunk = rates.process_chunk(raw, feature_names=NAMES, timestamps=times, frame_ids=ids)
    append_events(root / "input-events.jsonl", chunk.comm_loss_events)
    coordinates = dict(frame_ids=chunk.frame_ids, timestamps=chunk.timestamps)
    return (
        chunk,
        core.process_chunk(chunk.values, **coordinates),
        phase2.process_chunk(chunk.values, tags, **coordinates),
    )


def main(action, root):
    raw, tags = telemetry(160, 22)
    ids = np.arange(len(raw))
    ids[CUT:] += 8
    times = np.arange(len(raw), dtype=float)
    times[CUT:] += 8
    times[CUT] = np.nan
    tags[90] = "UNSEEN"
    rates = make_rates()
    if action == "save":
        root.mkdir(parents=True)
        normal, normal_tags = telemetry(1202, 21)
        ref_rows = make_rates().process_chunk(
            normal, feature_names=NAMES, timestamps=np.arange(len(normal), dtype=float)
        )
        reference = ref_rows.values[1:]
        assert np.isfinite(reference).all()
        config = ReferenceFitConfig()
        core_ref = fit_frozen_reference(reference, feature_names=NAMES, config=config)
        phase_ref = fit_context_reference(
            reference, normal_tags[1:], feature_names=NAMES, config=config
        )
        save_reference(core_ref, root / "core-reference.pkl")
        save_reference(phase_ref, root / "phase2-reference.pkl")
        core = core_ref.create_engine(expected_sampling_interval=DT)
        phase2 = ContextConditionedNSADEngine(phase_ref, expected_sampling_interval=DT)
        for engine in (core, phase2):
            assert engine.operational_summary()["reference_sufficient"]
        ingest(rates, core, phase2, raw[:CUT], tags[:CUT], ids[:CUT], times[:CUT], root)
        notification = rates.notify_comm_loss(times[CUT - 1] + 4)
        append_events(root / "input-events.jsonl", [notification])
        core.save_checkpoint(root / "core.ckpt", include_fitted_models=False)
        phase2.save_checkpoint(root / "phase2.ckpt", include_fitted_models=False)
        (root / "rates.pkl").write_bytes(pickle.dumps((int(ids[CUT - 1]), rates.get_state())))
    elif action == "resume":
        last_id, state = pickle.loads((root / "rates.pkl").read_bytes())
        assert last_id == ids[CUT - 1]
        rates.set_state(state)
        core_ref = load_reference(root / "core-reference.pkl", expected_feature_names=NAMES)
        phase_ref = load_reference(root / "phase2-reference.pkl", expected_feature_names=NAMES)
        core = NSADStreamingEngine.load_checkpoint(
            root / "core.ckpt",
            fitted_models=(core_ref.gate1, core_ref.cusum_model, core_ref.spatial_diag),
            expected_feature_names=NAMES,
        )
        phase2 = ContextConditionedNSADEngine.load_checkpoint(
            root / "phase2.ckpt", bundle=phase_ref, expected_feature_names=NAMES,
            expected_supported_contexts=("DAY", "NIGHT"),
            expected_config={"expected_sampling_interval": DT},
        )
        for engine in (core, phase2):
            saved_state = engine.get_state_dict()
            assert saved_state["last_frame_id"] == last_id
            assert saved_state["last_timestamp"] == times[CUT - 1]
        chunk, core_out, phase_out = ingest(
            rates, core, phase2, raw[CUT:], tags[CUT:], ids[CUT:], times[CUT:], root
        )
        assert core_out.frame_ids[0] == ids[CUT]
        assert phase_out.operational_status[90 - CUT] == "CONTEXT_UNSEEN_OR_THIN_HOLD"
        assert chunk.comm_loss_events[0]["timestamp"] is None
        core.flush()
        phase2.flush()
    else:
        raise SystemExit("use save or resume")
    print(core.execution_info["path"], phase2.execution_info["path"])


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
```

ビルド元クローンで `python -m build` を実行すると、sdistからwheelを構築できる。クローン外で、上記スクリプトとビルド済みwheelを現在のディレクトリに置いて実行する。

```sh
python -m venv .venv
.venv/bin/python -m pip install ./lambda3_detector-0.1.2-py3-none-any.whl
.venv/bin/python -m pip check
NSAD_GATE1_PATH=Standard .venv/bin/python -I p1_quickstart.py save demo-state
NSAD_GATE1_PATH=Standard .venv/bin/python -I p1_quickstart.py resume demo-state
```

既定経路はStandard。Optimizedを要求する場合は先に適格条件を満たし、両プロセスで `execution_info["path"]` がOptimizedであることを確認する。保存と復元で同じ実選択経路を使う。[適格条件とチェックポイント契約](product_specification_ja.md#11-v523-の演算経路と保存契約)
