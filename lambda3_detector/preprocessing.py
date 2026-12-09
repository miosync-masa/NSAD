"""Causal, name-based counter-to-rate conversion, independent of detector state."""

from dataclasses import dataclass
import copy
import numpy as np


def validate_feature_names(names):
    if isinstance(names, str):
        raise ValueError("feature_names must be a sequence, not a string")
    names = tuple(names)
    if not names or any(not isinstance(n, str) or not n for n in names):
        raise ValueError("feature_names must contain nonempty strings")
    if len(set(names)) != len(names):
        raise ValueError("feature_names must be unique")
    return names


@dataclass
class RateChunk:
    """Aligned rows and independent events; persist events before engine ingestion."""

    values: np.ndarray
    feature_names: tuple
    frame_ids: np.ndarray
    timestamps: np.ndarray
    observable_mask: np.ndarray
    counter_reset_mask: np.ndarray
    comm_loss_events: list


class CausalRateTransformer:
    """Explicitly classify every column as 'counter' or 'instantaneous'.

    Rates are delta / (elapsed_time / rate_time_unit). No sorting, interpolation,
    clipping or future samples are used. Negative deltas invalidate that counter
    for one row; nonfinite counter values invalidate both adjacent differences.
    A time/ID gap invalidates the entire recovery row, including gauge-only input.
    Reuse this instance across chunks, or transfer get_state()/set_state().
    """

    def __init__(
        self,
        *,
        feature_kinds,
        expected_sampling_interval,
        comm_loss_gap_multiplier=3.5,
        rate_time_unit=1.0,
    ):
        self.feature_names = validate_feature_names(feature_kinds)
        if any(v not in ("counter", "instantaneous") for v in feature_kinds.values()):
            raise ValueError(
                "Every feature must be explicitly 'counter' or 'instantaneous'"
            )
        self.feature_kinds = dict(feature_kinds)
        for value in (
            expected_sampling_interval,
            comm_loss_gap_multiplier,
            rate_time_unit,
        ):
            if not np.isfinite(value) or value <= 0:
                raise ValueError("Timing parameters must be finite and positive")
        self.expected_sampling_interval = float(expected_sampling_interval)
        self.comm_loss_gap_multiplier = float(comm_loss_gap_multiplier)
        self.rate_time_unit = float(rate_time_unit)
        self._previous = None
        self._previous_time = None
        self._last_finite_time = None
        self._last_id = None
        self._pending_loss = False

    def _config(self):
        return (
            tuple(self.feature_kinds.items()),
            self.expected_sampling_interval,
            self.comm_loss_gap_multiplier,
            self.rate_time_unit,
        )

    def get_state(self):
        """Detached bounded state; contains no historical input stream."""
        return copy.deepcopy(
            dict(
                version=1,
                config=self._config(),
                previous=self._previous,
                previous_time=self._previous_time,
                last_finite_time=self._last_finite_time,
                last_id=self._last_id,
                pending_loss=self._pending_loss,
            )
        )

    def set_state(self, state):
        """Restore only state produced by an identically configured transformer."""
        state = copy.deepcopy(state)
        if state.get("version") != 1 or state.get("config") != self._config():
            raise ValueError("Preprocessing state/configuration mismatch")
        previous = state["previous"]
        if previous is not None and np.asarray(previous).shape != (
            len(self.feature_names),
        ):
            raise ValueError("Invalid previous feature vector")
        for key in ("previous_time", "last_finite_time"):
            if state[key] is not None and not np.isfinite(state[key]):
                raise ValueError("Invalid state timestamp")
        if state["last_id"] is not None and type(state["last_id"]) is not int:
            raise ValueError("Invalid state frame ID")
        if type(state["pending_loss"]) is not bool:
            raise ValueError("Invalid pending loss state")
        self._previous = previous
        self._previous_time = state["previous_time"]
        self._last_finite_time = state["last_finite_time"]
        self._last_id = state["last_id"]
        self._pending_loss = state["pending_loss"]

    def notify_comm_loss(self, current_timestamp, *, reason="receiver_timeout"):
        """Return an event for immediate persistence; invalidate the next received row."""
        if not np.isfinite(current_timestamp):
            raise ValueError("Loss event timestamp must be finite")
        if (
            self._last_finite_time is not None
            and current_timestamp < self._last_finite_time
        ):
            raise ValueError("Loss event precedes received input")
        self._pending_loss = True
        return dict(
            status="COMM_LOSS_GAP",
            timestamp=float(current_timestamp),
            previous_timestamp=self._last_finite_time,
            previous_frame_id=self._last_id,
            reason=str(reason),
            source="rate_preprocessor",
        )

    def process_chunk(self, X, *, feature_names, timestamps, frame_ids=None):
        """Return values in the supplied column order. Validation is transactional.

        Timestamps must increase strictly when finite. A nonfinite timestamp
        consumes its row ID, emits NaN and breaks the rate baseline, while the
        last finite timestamp remains available for later gap detection.
        """
        names = validate_feature_names(feature_names)
        if set(names) != set(self.feature_names):
            raise ValueError("Feature names must match the declared schema exactly")
        X = np.array(X, dtype=np.float64, copy=True)
        times = np.asarray(timestamps, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != len(names) or times.shape != (len(X),):
            raise ValueError("Expected X=(N,D) and timestamps=(N,)")
        n = len(X)
        if frame_ids is None:
            start = 0 if self._last_id is None else self._last_id + 1
            ids = np.arange(start, start + n, dtype=np.int64)
        else:
            ids = np.asarray(frame_ids)
            if ids.shape != (n,) or (n and ids.dtype.kind not in "iu"):
                raise ValueError("frame_ids must be a one-dimensional integer array")
            if n and (np.any(ids > np.iinfo(np.int64).max) or np.any(ids < 0)):
                raise ValueError("frame_ids must be nonnegative int64 values")
            ids = ids.astype(np.int64)
        last_id, last_time = self._last_id, self._last_finite_time
        for fid, ts in zip(ids, times):
            if last_id is not None and int(fid) <= last_id:
                raise ValueError("frame_ids must increase strictly")
            if np.isfinite(ts):
                if last_time is not None and ts <= last_time:
                    raise ValueError("finite timestamps must increase strictly")
                last_time = ts
            last_id = int(fid)
        canonical = [names.index(name) for name in self.feature_names]
        counter = np.array([self.feature_kinds[name] == "counter" for name in names])
        output, resets, events = X.copy(), np.zeros(X.shape, dtype=bool), []
        for i, (fid, ts) in enumerate(zip(ids, times)):
            gap_time = (
                np.isfinite(ts)
                and self._last_finite_time is not None
                and ts - self._last_finite_time
                > self.expected_sampling_interval * self.comm_loss_gap_multiplier
            )
            gap_id = self._last_id is not None and int(fid) - self._last_id > max(
                3, round(self.comm_loss_gap_multiplier)
            )
            gap = gap_time or gap_id or self._pending_loss
            if gap:
                events.append(
                    dict(
                        status="COMM_LOSS_GAP",
                        frame_id=int(fid),
                        timestamp=float(ts) if np.isfinite(ts) else None,
                        previous_frame_id=self._last_id,
                        previous_timestamp=self._last_finite_time,
                        reason=(
                            "recovery_after_notification"
                            if self._pending_loss
                            else "input_gap"
                        ),
                        source="rate_preprocessor",
                    )
                )
            if (
                self._previous is None
                or self._previous_time is None
                or not np.isfinite(ts)
            ):
                output[i, counter] = np.nan
            else:
                prev = np.array(
                    [self._previous[self.feature_names.index(name)] for name in names]
                )
                with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
                    delta = X[i] - prev
                    rate = delta / ((ts - self._previous_time) / self.rate_time_unit)
                resets[i] = counter & (delta < 0) & np.isfinite(delta)
                rate[(delta < 0) | ~np.isfinite(rate) | ~np.isfinite(prev)] = np.nan
                output[i, counter] = rate[counter]
            if gap or not np.isfinite(ts):
                output[i] = np.nan
            output[i, ~np.isfinite(output[i])] = np.nan
            self._previous = X[i, canonical].copy() if np.isfinite(ts) else None
            self._previous_time = float(ts) if np.isfinite(ts) else None
            if np.isfinite(ts):
                self._last_finite_time = float(ts)
            self._last_id = int(fid)
            self._pending_loss = False
        return RateChunk(
            output,
            names,
            ids.copy(),
            times.copy(),
            np.isfinite(output).all(axis=1),
            resets,
            events,
        )
