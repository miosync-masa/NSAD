"""Run with -I outside the checkout with the wheel as the only NSAD install."""

import dataclasses
import importlib.abc
from pathlib import Path
import pickle
import sys

import numpy as np


def qa_module(name):
    return any(
        part in {"tests", "experiments", "independent_verification"}
        for part in name.split(".")
    )


class NoQA(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if qa_module(fullname):
            raise ImportError(f"QA import forbidden: {fullname}")


class PublicOnly(pickle.Unpickler):
    def find_class(self, module, name):
        assert not qa_module(module), module
        return super().find_class(module, name)


sys.meta_path.insert(0, NoQA())

import context_conditioned_nsad
import lambda3_detector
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

NAMES = ("counter", "gauge", "other")
ORDER = [2, 0, 1]
SPLIT = 97


def encode(value):
    if isinstance(value, np.ndarray):
        return [value.dtype.str, list(value.shape), value.tobytes().hex()]
    if dataclasses.is_dataclass(value):
        return {
            f.name: encode(getattr(value, f.name)) for f in dataclasses.fields(value)
        }
    if isinstance(value, dict):
        return {key: encode(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value).hex()
    if isinstance(value, np.generic):
        return value.item()
    return value


def transformer():
    return CausalRateTransformer(
        feature_kinds=dict(
            counter="counter", gauge="instantaneous", other="instantaneous"
        ),
        expected_sampling_interval=1,
    )


def consume(engine, rates, raw, times, ids, *, tail=False):
    # Send a permuted telemetry schema after the save, then align to the model.
    order = ORDER if tail else list(range(len(NAMES)))
    chunk = rates.process_chunk(
        raw[:, order],
        feature_names=tuple(NAMES[i] for i in order),
        timestamps=times,
        frame_ids=ids,
    )
    values = chunk.values[:, np.argsort(order)]
    result = engine.process_chunk(
        values, frame_ids=chunk.frame_ids, timestamps=chunk.timestamps
    )
    np.testing.assert_array_equal(chunk.observable_mask, result.observable_mask)
    if tail:
        assert np.isnan(values[0]).all() and not result.observable_mask[0]
        assert chunk.comm_loss_events[0]["reason"] == "recovery_after_notification"
        assert (
            chunk.comm_loss_events[0]["frame_id"]
            == result.comm_loss_events[0]["before_frame_id"]
        )
        assert (
            chunk.counter_reset_mask[4, order.index(0)]
            and not result.observable_mask[4]
        )
        assert not result.observable_mask[8:10].any() and result.observable_mask[10]
    return [encode(chunk), encode(result)]


def assert_route(engine, route):
    assert engine.execution_info["path"] == route, engine.execution_info
    assert ("lambda3_detector.gate2._optimized_gate1" in sys.modules) == (
        route == "Optimized"
    )


def run(action, root, route):
    for module in (lambda3_detector, context_conditioned_nsad):
        assert Path(module.__file__).is_relative_to(Path(sys.prefix))

    rng = np.random.default_rng(12)
    x = rng.normal(size=(1000, 3))
    x[:, 0] = np.abs(x[:, 0]) + 1
    x[500:, 1:] += 5
    times = np.cumsum(np.resize([1.0, 1.5, 0.75], 240))
    times[SPLIT:] += 10
    ids = np.arange(len(times))
    ids[SPLIT:] += 6
    raw = np.column_stack((np.cumsum(np.resize(x[:, 0], len(times))), x[:240, 1:]))
    raw[SPLIT + 4 :, 0] -= raw[SPLIT + 4, 0]
    raw[SPLIT + 8, 0] = np.nan
    head = (raw[:SPLIT], times[:SPLIT], ids[:SPLIT])
    tail = (raw[SPLIT:], times[SPLIT:], ids[SPLIT:])

    if action == "build":
        bundle = fit_frozen_reference(
            x, feature_names=NAMES, config=ReferenceFitConfig(K=2)
        )
        ctx = fit_context_reference(x, ["A"] * 500 + ["B"] * 500, feature_names=NAMES)
        for name, model in (("core", bundle), ("context", ctx)):
            save_reference(model, root / f"{name}.pkl")

        writer, uninterrupted = bundle.create_engine(), bundle.create_engine()
        assert_route(writer, route)
        rates, continuous_rates = transformer(), transformer()
        assert consume(writer, rates, *head) == consume(
            uninterrupted, continuous_rates, *head
        )
        event = rates.notify_comm_loss(times[SPLIT - 1] + 5)
        assert event == continuous_rates.notify_comm_loss(times[SPLIT - 1] + 5)
        state = rates.get_state()
        engine_state = writer.get_state_dict()
        assert engine_state["format_version"] == "nsad_stateful_streaming_v3"
        assert state["last_id"] == engine_state["last_frame_id"] == ids[SPLIT - 1]
        assert (
            state["previous_time"] == engine_state["last_timestamp"] == times[SPLIT - 1]
        )
        with (root / "preprocessing.pkl").open("wb") as f:
            pickle.dump((state, event), f)
        writer.save_checkpoint(root / "engine.pkl")
        writer.save_checkpoint(
            root / "engine-without-models.pkl", include_fitted_models=False
        )

        expected = consume(uninterrupted, continuous_rates, *tail, tail=True)
        expected.append(encode(uninterrupted.flush()))
        (root / "expected.pkl").write_bytes(pickle.dumps(expected))
        ctx_tags = (
            ["A"] * 45
            + ["B"] * (SPLIT - 45)
            + ["B"] * 20
            + ["UNSEEN"] * 15
            + ["A"] * (len(times) - SPLIT - 35)
        )
        ctx_writer = ContextConditionedNSADEngine(
            ctx, expected_sampling_interval=1.0
        )
        ctx_uninterrupted = ContextConditionedNSADEngine(
            ctx, expected_sampling_interval=1.0
        )
        assert_route(ctx_writer, route)
        ctx_rates, ctx_cont_rates = transformer(), transformer()
        ch_w = ctx_rates.process_chunk(
            head[0], feature_names=NAMES, timestamps=head[1], frame_ids=head[2]
        )
        ch_u = ctx_cont_rates.process_chunk(
            head[0], feature_names=NAMES, timestamps=head[1], frame_ids=head[2]
        )
        r_w = ctx_writer.process_chunk(
            ch_w.values,
            ctx_tags[:SPLIT],
            frame_ids=ch_w.frame_ids,
            timestamps=ch_w.timestamps,
        )
        r_u = ctx_uninterrupted.process_chunk(
            ch_u.values,
            ctx_tags[:SPLIT],
            frame_ids=ch_u.frame_ids,
            timestamps=ch_u.timestamps,
        )
        assert encode(r_w) == encode(r_u)
        ctx_rates.notify_comm_loss(times[SPLIT - 1] + 5)
        ctx_cont_rates.notify_comm_loss(times[SPLIT - 1] + 5)
        assert ctx_writer.notify_comm_loss(times[SPLIT - 1] + 5) == (
            ctx_uninterrupted.notify_comm_loss(times[SPLIT - 1] + 5)
        )
        assert (
            ctx_writer.get_state_dict()["format_version"]
            == "nsad_phase2_context_streaming_v2"
        )
        ctx_writer.save_checkpoint(root / "context-engine.pkl")
        ctx_writer.save_checkpoint(
            root / "context-engine-without-models.pkl", include_fitted_models=False
        )
        ct_u = ctx_cont_rates.process_chunk(
            tail[0][:, ORDER],
            feature_names=tuple(NAMES[i] for i in ORDER),
            timestamps=tail[1],
            frame_ids=tail[2],
        )
        rt_u = ctx_uninterrupted.process_chunk(
            ct_u.values[:, np.argsort(ORDER)],
            ctx_tags[SPLIT:],
            frame_ids=ct_u.frame_ids,
            timestamps=ct_u.timestamps,
        )
        assert (
            rt_u.hold_mask[20:35].all()
            and not rt_u.normal_confirmed_mask[20:35].any()
        )
        ctx_expected = [
            encode(ct_u),
            encode(rt_u),
            encode(
                {
                    k: v
                    for k, v in ctx_uninterrupted.operational_summary().items()
                    if k not in {"model_footprint_bytes", "state_memory_bytes"}
                }
            ),
            encode(ctx_uninterrupted.flush()),
        ]
        (root / "context-expected.pkl").write_bytes(pickle.dumps(ctx_expected))
    else:
        for key in ("core", "context", "context-engine", "context-engine-without-models"):
            with (root / f"{key}.pkl").open("rb") as f:
                loaded_obj = PublicOnly(f).load()
            if isinstance(loaded_obj, dict) and "payload_bytes" in loaded_obj:
                import io

                PublicOnly(io.BytesIO(loaded_obj["payload_bytes"])).load()
        bundle = load_reference(root / "core.pkl", expected_feature_names=NAMES)
        ctx = load_reference(root / "context.pkl", expected_feature_names=NAMES)
        assert_route(bundle.create_engine(), route)
        with (root / "preprocessing.pkl").open("rb") as f:
            state, event = PublicOnly(f).load()
        assert event["previous_frame_id"] == state["last_id"] == ids[SPLIT - 1]
        for path, kwargs in (
            ("engine.pkl", {}),
            (
                "engine-without-models.pkl",
                {
                    "fitted_models": (
                        bundle.gate1,
                        bundle.cusum_model,
                        bundle.spatial_diag,
                    )
                },
            ),
        ):
            engine = NSADStreamingEngine.load_checkpoint(
                root / path, expected_feature_names=NAMES, **kwargs
            )
            assert_route(engine, route)
            assert engine.get_state_dict()["last_frame_id"] == state["last_id"]
            assert engine.get_state_dict()["last_timestamp"] == state["previous_time"]
            rates = transformer()
            rates.set_state(state)
            actual = consume(engine, rates, *tail, tail=True)
            actual.append(encode(engine.flush()))
            with (root / "expected.pkl").open("rb") as f:
                assert actual == PublicOnly(f).load()

        ctx_tags = (
            ["A"] * 45
            + ["B"] * (SPLIT - 45)
            + ["B"] * 20
            + ["UNSEEN"] * 15
            + ["A"] * (len(times) - SPLIT - 35)
        )
        for bad_path, loader in (
            ("engine.pkl", ContextConditionedNSADEngine.load_checkpoint),
            ("context-engine.pkl", NSADStreamingEngine.load_checkpoint),
        ):
            try:
                loader(root / bad_path)
            except ValueError:
                pass
            else:
                raise AssertionError(f"{loader} accepted cross-format {bad_path}")

        for path, kwargs in (
            ("context-engine.pkl", {}),
            ("context-engine-without-models.pkl", {"bundle": ctx}),
        ):
            ctx_engine = ContextConditionedNSADEngine.load_checkpoint(
                root / path,
                expected_feature_names=NAMES,
                expected_supported_contexts=("A", "B"),
                **kwargs,
            )
            assert_route(ctx_engine, route)
            assert ctx_engine.get_state_dict()["last_frame_id"] == state["last_id"]
            assert (
                ctx_engine.get_state_dict()["last_timestamp"]
                == state["previous_time"]
            )
            rates = transformer()
            rates.set_state(state)
            ct = rates.process_chunk(
                tail[0][:, ORDER],
                feature_names=tuple(NAMES[i] for i in ORDER),
                timestamps=tail[1],
                frame_ids=tail[2],
            )
            rt = ctx_engine.process_chunk(
                ct.values[:, np.argsort(ORDER)],
                ctx_tags[SPLIT:],
                frame_ids=ct.frame_ids,
                timestamps=ct.timestamps,
            )
            ctx_actual = [
                encode(ct),
                encode(rt),
                encode(
                    {
                        k: v
                        for k, v in ctx_engine.operational_summary().items()
                        if k not in {"model_footprint_bytes", "state_memory_bytes"}
                    }
                ),
                encode(ctx_engine.flush()),
            ]
            with (root / "context-expected.pkl").open("rb") as f:
                assert ctx_actual == PublicOnly(f).load()
        try:
            load_reference(root / "core.pkl", expected_feature_names=NAMES[::-1])
        except ValueError:
            pass
        else:
            raise AssertionError("feature-order mismatch was accepted")
    print("isolated distribution acceptance:", action, route, "passed")


if __name__ == "__main__":
    run(sys.argv[1], Path(sys.argv[2]), sys.argv[3])
