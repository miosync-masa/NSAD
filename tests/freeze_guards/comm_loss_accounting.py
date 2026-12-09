"""C4: reference incident accounting for communication-outage events.

This is adapter-side audit infrastructure, not product code and not a proposed
change to either engine. It exists because the engines deliberately report
*events* and leave *incident counting* to the integrator, and because that
division of labour has one sharp edge:

    `notify_comm_loss()` does not advance the observation watermark.

So an explicit outage notification followed by the recovery row produces TWO
events for ONE physical outage. Before PR #46 that happened only when the
recovery row carried finite features; since PR #46 it happens for a non-finite
recovery row too, because the recovery row now records its outage as well.
Neither engine de-duplicates, and neither returns a correlation id.

The rule used here needs no engine change and no wall-clock heuristic:

    Two outage events belong to the same physical outage when they were raised
    against the same observation watermark.

The watermark is the last accepted observation time, carried as
`prev_timestamp` on a recovery-row event and as `last_valid_timestamp` on a
notification. It only advances when a row is accepted, so every event raised
before the stream resumes shares one origin, and the first accepted row after
the outage moves it -- which makes the next outage a different origin. Rejected
rows (duplicate, out of order) and unusable timestamps do not advance it and do
not raise events, so they cannot split or merge an incident.

One more consequence, recorded here because it is easy to get wrong:
`op_counts` mixes per-frame status counts with this event count, so
`sum(op_counts.values())` is not a frame total and `op_counts['COMM_LOSS_GAP']`
is not a denominator. Use `frames_in_period` / `observable_frames`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

NOTIFY = "notify"
RECOVERY_ROW = "recovery_row"


@dataclass(frozen=True)
class OutageEvent:
    """One engine-reported event, normalised across its two report shapes."""

    source: str
    watermark: Optional[float]
    resumed_at: Optional[float]
    duration: Optional[float]
    dropped_frames_estimate: Optional[int]
    reason: Optional[str] = None
    before_frame_id: Optional[int] = None


@dataclass
class Incident:
    """One physical outage, after correlation."""

    watermark: Optional[float]
    events: List[OutageEvent] = field(default_factory=list)

    @property
    def n_events(self) -> int:
        return len(self.events)

    @property
    def sources(self) -> Tuple[str, ...]:
        return tuple(sorted({e.source for e in self.events}))

    @property
    def duration(self) -> Optional[float]:
        """Longest reported duration: the recovery row is the authority once it
        arrives, and a heartbeat notification can only under-report."""
        seen = [e.duration for e in self.events if e.duration is not None and math.isfinite(e.duration)]
        return max(seen) if seen else None

    @property
    def resumed_at(self) -> Optional[float]:
        seen = [e.resumed_at for e in self.events if e.resumed_at is not None and math.isfinite(e.resumed_at)]
        return max(seen) if seen else None

    @property
    def confirmed_resumed(self) -> bool:
        """An outage is only known to have ended once a row was accepted."""
        return RECOVERY_ROW in self.sources

    def dropped_frames(self, expected_dt: Optional[float] = None) -> Optional[int]:
        """Frames lost. The recovery row's own estimate wins when present."""
        for event in self.events:
            if event.source == RECOVERY_ROW and event.dropped_frames_estimate is not None:
                return int(event.dropped_frames_estimate)
        duration = self.duration
        if duration is None or not expected_dt:
            return None
        return max(1, int(round(duration / float(expected_dt))) - 1)


def normalise_recovery_row_event(event: Dict[str, object]) -> OutageEvent:
    """Normalise one entry of `StreamingEngineChunkResult.comm_loss_events`."""
    prev = event.get("prev_timestamp")
    return OutageEvent(
        source=RECOVERY_ROW,
        watermark=None if prev is None else float(prev),
        resumed_at=None if event.get("resumed_timestamp") is None else float(event["resumed_timestamp"]),
        duration=None if event.get("gap_duration") is None else float(event["gap_duration"]),
        dropped_frames_estimate=(
            None
            if event.get("dropped_frames_estimate") is None
            else int(event["dropped_frames_estimate"])
        ),
        before_frame_id=None if event.get("before_frame_id") is None else int(event["before_frame_id"]),
    )


def normalise_notification(event: Dict[str, object]) -> OutageEvent:
    """Normalise the dict returned by `notify_comm_loss`.

    The engine RETURNS this dict and does not append it to `comm_loss_events`,
    so an adapter that only reads chunk results will miss it entirely. Capturing
    the return value is the integrator's responsibility.
    """
    last_valid = event.get("last_valid_timestamp")
    duration = event.get("outage_duration")
    return OutageEvent(
        source=NOTIFY,
        watermark=None if last_valid is None else float(last_valid),
        resumed_at=None if event.get("current_timestamp") is None else float(event["current_timestamp"]),
        duration=(
            None
            if duration is None or not math.isfinite(float(duration))
            else float(duration)
        ),
        dropped_frames_estimate=None,
        reason=None if event.get("reason") is None else str(event["reason"]),
    )


def correlate(events: Sequence[OutageEvent]) -> List[Incident]:
    """Group normalised events into physical outages, preserving arrival order."""
    incidents: List[Incident] = []
    index: Dict[object, Incident] = {}
    for event in events:
        key = "no_observation_yet" if event.watermark is None else round(event.watermark, 9)
        incident = index.get(key)
        if incident is None:
            incident = Incident(watermark=event.watermark)
            index[key] = incident
            incidents.append(incident)
        incident.events.append(event)
    return incidents


def account(
    chunk_event_lists: Iterable[Sequence[Dict[str, object]]],
    notifications: Sequence[Dict[str, object]] = (),
    *,
    expected_dt: Optional[float] = None,
) -> Dict[str, object]:
    """Full accounting for one observation period.

    `chunk_event_lists` is each chunk's `comm_loss_events`, in order.
    `notifications` is every dict `notify_comm_loss` returned, in order.
    """
    normalised: List[OutageEvent] = []
    raw_event_count = 0
    for chunk_events in chunk_event_lists:
        for event in chunk_events:
            normalised.append(normalise_recovery_row_event(event))
            raw_event_count += 1
    for notification in notifications:
        normalised.append(normalise_notification(notification))
        raw_event_count += 1
    normalised.sort(key=lambda e: (float("-inf") if e.watermark is None else e.watermark,))
    incidents = correlate(normalised)
    return {
        "raw_event_count": raw_event_count,
        "incident_count": len(incidents),
        "double_counted_events": raw_event_count - len(incidents),
        "incidents": [
            {
                "watermark": incident.watermark,
                "n_events": incident.n_events,
                "sources": list(incident.sources),
                "duration": incident.duration,
                "resumed_at": incident.resumed_at,
                "confirmed_resumed": incident.confirmed_resumed,
                "dropped_frames": incident.dropped_frames(expected_dt),
            }
            for incident in incidents
        ],
    }


def observation_denominator(
    summary: Dict[str, object], *, rows_ingested: Optional[int] = None
) -> Dict[str, object]:
    """Which reported quantity is a denominator, and which is not.

    `operational_summary()` reports `cumulative_valid_frames` -- the count of
    accepted observations -- and `operational_status_counts`. It does NOT report
    a raw row total, so an adapter that needs one must count the rows it fed in;
    pass that as `rows_ingested`.

    `operational_status_counts['COMM_LOSS_GAP']` counts events, not frames, and
    shares its dict with per-frame status counts. Dividing by it, or by the sum
    of that dict, produces a ratio with no meaning.
    """
    op_counts = dict(summary.get("operational_status_counts", {}) or {})
    frame_statuses = {k: int(v) for k, v in op_counts.items() if k != "COMM_LOSS_GAP"}
    return {
        "valid_observation_denominator": summary.get("cumulative_valid_frames"),
        "rows_ingested": rows_ingested,
        "frame_status_total": sum(frame_statuses.values()),
        "comm_loss_events_is_not_a_denominator": int(op_counts.get("COMM_LOSS_GAP", 0)),
        "op_counts_sum_is_not_a_frame_total": sum(int(v) for v in op_counts.values()),
        "n_comm_loss_events": summary.get("n_comm_loss_events"),
    }
