import pickle
import numpy as np
import pytest
from lambda3_detector.preprocessing import CausalRateTransformer

NAMES = ("bytes", "temperature", "requests")
KINDS = dict(bytes="counter", temperature="instantaneous", requests="counter")


def transformer(**kw):
    return CausalRateTransformer(
        feature_kinds=KINDS, expected_sampling_interval=2, **kw
    )


def fixture():
    x = np.array(
        [
            [10, 30, 20],
            [14, 31, 26],
            [20, 32, 35],
            [2, 33, 40],
            [6, np.nan, 46],
            [10, 35, np.inf],
            [14, 36, 60],
            [18, 37, 66],
            [22, 38, 72],
            [26, 39, 78],
        ],
        float,
    )
    return x, np.array([0, 2, 5, 7, 9, 11, 13, 30, 32, 34.0]), np.arange(10)


def test_expected_rates_reset_nonfinite_and_gap_events():
    x, ts, ids = fixture()
    out = transformer().process_chunk(
        x, feature_names=NAMES, timestamps=ts, frame_ids=ids
    )
    np.testing.assert_allclose(
        out.values[:3], [[np.nan, 30, np.nan], [2, 31, 3], [2, 32, 3]], equal_nan=True
    )
    assert out.counter_reset_mask[3, 0] and np.isnan(out.values[3, 0])
    assert out.values[4, 0] == 2 and not out.observable_mask[4]
    assert np.isnan(out.values[5:7, 2]).all()
    assert np.isnan(out.values[7]).all()
    assert out.values[8, 0] == 2
    assert len(out.comm_loss_events) == 1
    assert out.comm_loss_events[0]["frame_id"] == 7


@pytest.mark.parametrize("cut", range(11))
def test_all_splits_and_state_transfer_are_exact(cut):
    x, ts, ids = fixture()
    full = transformer().process_chunk(
        x, feature_names=NAMES, timestamps=ts, frame_ids=ids
    )
    a = transformer()
    head = a.process_chunk(
        x[:cut], feature_names=NAMES, timestamps=ts[:cut], frame_ids=ids[:cut]
    )
    b = transformer()
    b.set_state(pickle.loads(pickle.dumps(a.get_state())))
    tail = b.process_chunk(
        x[cut:], feature_names=NAMES, timestamps=ts[cut:], frame_ids=ids[cut:]
    )
    np.testing.assert_array_equal(np.vstack([head.values, tail.values]), full.values)
    np.testing.assert_array_equal(
        np.vstack([head.counter_reset_mask, tail.counter_reset_mask]),
        full.counter_reset_mask,
    )
    assert head.comm_loss_events + tail.comm_loss_events == full.comm_loss_events


def test_name_permutation_even_across_chunks():
    x, ts, ids = fixture()
    ref = transformer().process_chunk(x, feature_names=NAMES, timestamps=ts)
    a = transformer()
    head = a.process_chunk(x[:4], feature_names=NAMES, timestamps=ts[:4])
    order = [2, 0, 1]
    tail = a.process_chunk(
        x[4:, order], feature_names=tuple(NAMES[i] for i in order), timestamps=ts[4:]
    )
    np.testing.assert_array_equal(
        np.vstack([head.values, tail.values[:, np.argsort(order)]]), ref.values
    )


def test_causality():
    x, ts, ids = fixture()
    for cut in range(1, len(x)):
        changed = x.copy()
        changed[cut:] = 9999
        base = transformer().process_chunk(x, feature_names=NAMES, timestamps=ts)
        out = transformer().process_chunk(changed, feature_names=NAMES, timestamps=ts)
        np.testing.assert_array_equal(out.values[:cut], base.values[:cut])


def test_nonfinite_timestamp_does_not_erase_gap():
    out = transformer().process_chunk(
        np.ones((4, 3)), feature_names=NAMES, timestamps=[0, np.nan, 100, 102]
    )
    assert np.isnan(out.values[1:3]).all()
    assert out.comm_loss_events[0]["frame_id"] == 2
    assert out.observable_mask[3]


def test_id_only_gap_and_explicit_loss_with_gauges():
    a = CausalRateTransformer(
        feature_kinds={"g": "instantaneous"}, expected_sampling_interval=10
    )
    out = a.process_chunk(
        [[1], [2]], feature_names=["g"], timestamps=[0, 10], frame_ids=[0, 10]
    )
    assert np.isnan(out.values[1]).all() and len(out.comm_loss_events) == 1
    event = a.notify_comm_loss(11)
    assert event["status"] == "COMM_LOSS_GAP"
    recovered = a.process_chunk([[3], [4]], feature_names=["g"], timestamps=[20, 30])
    assert not recovered.observable_mask[0] and recovered.observable_mask[1]
    assert len(recovered.comm_loss_events) == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(feature_names=["bytes", "bytes", "requests"], timestamps=[0, 1]),
        dict(feature_names=NAMES, timestamps=[0, 0]),
        dict(feature_names=NAMES, timestamps=[0, 1], frame_ids=[0.0, 1.0]),
        dict(feature_names=NAMES, timestamps=[2, 1]),
        dict(feature_names=NAMES, timestamps=[0, 1], frame_ids=[0, 0]),
    ],
)
def test_invalid_chunks_do_not_change_state(kwargs):
    a = transformer()
    before = pickle.dumps(a.get_state())
    with pytest.raises(ValueError):
        a.process_chunk(np.ones((2, 3)), **kwargs)
    assert pickle.dumps(a.get_state()) == before


def test_configuration_contract_and_rate_units():
    a = transformer(rate_time_unit=60)
    out = a.process_chunk(
        [[0, 10, 0], [4, 12, 6]], feature_names=NAMES, timestamps=[0, 2]
    )
    np.testing.assert_array_equal(out.values[1], [120, 12, 180])
    with pytest.raises(ValueError):
        transformer().set_state(a.get_state())
    with pytest.raises(ValueError):
        CausalRateTransformer(feature_kinds={"a": "auto"}, expected_sampling_interval=1)


@pytest.mark.parametrize("missing_time", [float("nan"), float("inf"), -float("inf")])
def test_unknown_event_timestamps_are_strict_json_after_state_transfer(missing_time):
    import json

    rates = transformer()
    rates.process_chunk(
        [[10, 30, 20], [14, 31, 26]],
        feature_names=NAMES,
        timestamps=[0, 2],
        frame_ids=[0, 1],
    )
    notification = rates.notify_comm_loss(3)
    state = pickle.loads(pickle.dumps(rates.get_state()))
    resumed = transformer()
    resumed.set_state(state)

    inputs = dict(
        feature_names=NAMES,
        timestamps=[missing_time] * 4 + [4, 6],
        frame_ids=[10, 11, 12, 20, 21, 22],
    )
    rows = np.tile([20, 32, 36], (6, 1))
    uninterrupted = rates.process_chunk(rows, **inputs)
    out = resumed.process_chunk(rows, **inputs)
    np.testing.assert_array_equal(out.values, uninterrupted.values)
    assert out.observable_mask.tolist() == [False, False, False, False, False, True]
    assert (
        out.comm_loss_events
        == uninterrupted.comm_loss_events
        == [
            dict(
                status="COMM_LOSS_GAP",
                frame_id=10,
                timestamp=None,
                previous_frame_id=1,
                previous_timestamp=2.0,
                reason="recovery_after_notification",
                source="rate_preprocessor",
            ),
            dict(
                status="COMM_LOSS_GAP",
                frame_id=20,
                timestamp=None,
                previous_frame_id=12,
                previous_timestamp=2.0,
                reason="input_gap",
                source="rate_preprocessor",
            ),
        ]
    )
    # Intermediate missing rows remain unobservable and do not create events.
    # These are raw records, including the timeout and its recovery.
    encoded = json.dumps([notification, *out.comm_loss_events], allow_nan=False)
    assert [event["timestamp"] for event in json.loads(encoded)] == [3.0, None, None]
