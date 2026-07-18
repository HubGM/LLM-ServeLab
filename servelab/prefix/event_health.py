from __future__ import annotations

import time
from collections import deque
from dataclasses import asdict, dataclass
from enum import Enum


class EventHealthState(str, Enum):
    STARTING = "STARTING"
    HEALTHY = "HEALTHY"
    STALE = "STALE"
    UNHEALTHY = "UNHEALTHY"
    STOPPED = "STOPPED"


class SequenceDisposition(str, Enum):
    ACCEPTED = "ACCEPTED"
    DUPLICATE = "DUPLICATE"
    OUT_OF_ORDER = "OUT_OF_ORDER"
    GAP = "GAP"


@dataclass(frozen=True, slots=True)
class EventHealthSnapshot:
    worker_id: str
    state: EventHealthState
    generation: int
    last_sequence: int | None
    last_event_time: float | None
    last_publisher_timestamp: float | None
    last_receive_timestamp: float | None
    last_receive_monotonic: float | None
    last_block_stored_receive_monotonic: float | None
    last_snapshot_publish_monotonic: float | None
    last_request_completion_monotonic: float | None
    last_visibility_publisher_timestamp: float | None
    last_visibility_receive_monotonic: float | None
    last_visibility_snapshot_publish_monotonic: float | None
    last_visibility_request_completion_monotonic: float | None
    sequence_gap_count: int
    duplicate_count: int
    out_of_order_count: int
    reconnect_count: int
    malformed_count: int
    oversized_count: int
    unknown_event_count: int
    consumer_error_count: int
    publisher_restart_count: int
    worker_restart_count: int
    event_lag_seconds: float | None
    runtime_block_size: int | None
    block_size_verified: bool
    unresolved_sequence_gap: bool
    event_visibility_delay_count: int
    event_visibility_delay_p50_seconds: float | None
    event_visibility_delay_p95_seconds: float | None
    event_visibility_delay_p99_seconds: float | None

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["state"] = self.state.value
        return data


class EventHealthTracker:
    def __init__(self, worker_id: str, *, generation: int = 0) -> None:
        self.worker_id = worker_id
        self.generation = generation
        self.state = EventHealthState.STOPPED
        self.last_sequence: int | None = None
        self.last_event_time: float | None = None
        self.last_publisher_timestamp: float | None = None
        self.last_receive_timestamp: float | None = None
        self.last_receive_monotonic: float | None = None
        self.last_block_stored_receive_monotonic: float | None = None
        self.last_snapshot_publish_monotonic: float | None = None
        self.last_request_completion_monotonic: float | None = None
        self.last_visibility_publisher_timestamp: float | None = None
        self.last_visibility_receive_monotonic: float | None = None
        self.last_visibility_snapshot_publish_monotonic: float | None = None
        self.last_visibility_request_completion_monotonic: float | None = None
        self.sequence_gap_count = 0
        self.duplicate_count = 0
        self.out_of_order_count = 0
        self.reconnect_count = 0
        self.malformed_count = 0
        self.oversized_count = 0
        self.unknown_event_count = 0
        self.consumer_error_count = 0
        self.publisher_restart_count = 0
        self.worker_restart_count = 0
        self.event_lag_seconds: float | None = None
        self.runtime_block_size: int | None = None
        self.block_size_verified = False
        self.unresolved_sequence_gap = False
        self._pending_completions: deque[float] = deque(maxlen=1024)
        self._visibility_delays: deque[float] = deque(maxlen=4096)

    def mark_started(self) -> None:
        self.state = EventHealthState.STARTING

    def mark_stopped(self) -> None:
        self.state = EventHealthState.STOPPED

    def observe_batch(
        self,
        sequence: int,
        publisher_timestamp: float,
        *,
        now_unix: float | None = None,
        now_monotonic: float | None = None,
    ) -> SequenceDisposition:
        now = time.time() if now_unix is None else now_unix
        monotonic_now = (
            time.monotonic() if now_monotonic is None else now_monotonic
        )
        self.last_event_time = now
        self.last_publisher_timestamp = publisher_timestamp
        self.last_receive_timestamp = now
        self.last_receive_monotonic = monotonic_now
        self.event_lag_seconds = max(0.0, now - publisher_timestamp)
        if self.last_sequence is None:
            self.last_sequence = sequence
            if not self.unresolved_sequence_gap:
                self.state = EventHealthState.HEALTHY
            return SequenceDisposition.ACCEPTED
        if sequence == self.last_sequence:
            self.duplicate_count += 1
            return SequenceDisposition.DUPLICATE
        if sequence < self.last_sequence:
            self.out_of_order_count += 1
            return SequenceDisposition.OUT_OF_ORDER
        if sequence > self.last_sequence + 1:
            self.sequence_gap_count += 1
            self.unresolved_sequence_gap = True
            self.last_sequence = sequence
            self.state = EventHealthState.STALE
            return SequenceDisposition.GAP
        self.last_sequence = sequence
        if not self.unresolved_sequence_gap:
            self.state = EventHealthState.HEALTHY
        return SequenceDisposition.ACCEPTED

    def observe_block_size(self, block_size: int) -> bool:
        if block_size <= 0:
            self.state = EventHealthState.STALE
            return False
        if self.runtime_block_size is None:
            self.runtime_block_size = block_size
            self.block_size_verified = True
            return True
        if self.runtime_block_size != block_size:
            self.block_size_verified = False
            self.state = EventHealthState.STALE
            return False
        return True

    def observe_block_stored(
        self, *, receive_monotonic: float | None = None
    ) -> None:
        received = (
            time.monotonic()
            if receive_monotonic is None
            else receive_monotonic
        )
        self.last_block_stored_receive_monotonic = received

    def observe_snapshot_published(
        self,
        *,
        publish_monotonic: float | None = None,
        correlate_completion: bool = False,
    ) -> None:
        published = (
            time.monotonic()
            if publish_monotonic is None
            else publish_monotonic
        )
        self.last_snapshot_publish_monotonic = published
        if not correlate_completion:
            return
        while self._pending_completions:
            completed = self._pending_completions.popleft()
            if completed <= published:
                self._record_visibility(
                    request_completion=completed,
                    snapshot_publish=published,
                )
                break

    def record_request_completion(
        self,
        *,
        request_started_monotonic: float,
        request_completed_monotonic: float,
    ) -> None:
        if request_completed_monotonic < request_started_monotonic:
            raise ValueError("request completion must not precede request start")
        self.last_request_completion_monotonic = request_completed_monotonic
        published = self.last_snapshot_publish_monotonic
        if (
            published is not None
            and request_started_monotonic
            <= published
            <= request_completed_monotonic
        ):
            self._record_visibility(
                request_completion=request_completed_monotonic,
                snapshot_publish=published,
            )
            return
        self._pending_completions.append(request_completed_monotonic)

    def mark_rebuilt(self) -> None:
        self.unresolved_sequence_gap = False
        if self.state is not EventHealthState.STOPPED:
            self.state = EventHealthState.HEALTHY

    def mark_reconnect(self) -> None:
        self.reconnect_count += 1
        if self.state is not EventHealthState.STOPPED:
            self.state = EventHealthState.STALE

    def mark_publisher_restart(self) -> None:
        self.publisher_restart_count += 1
        self._advance_generation()

    def mark_worker_restart(self) -> None:
        self.worker_restart_count += 1
        self._advance_generation()

    def mark_runtime_reconfigured(self, block_size: int) -> None:
        self._advance_generation()
        self.runtime_block_size = block_size
        self.block_size_verified = block_size > 0

    def mark_delivery_loss(self) -> None:
        self.sequence_gap_count += 1
        self.unresolved_sequence_gap = True
        self.state = EventHealthState.STALE

    def record_decode_error(self, kind: str) -> None:
        if kind == "malformed":
            self.malformed_count += 1
        elif kind == "oversized":
            self.oversized_count += 1
        elif kind == "unknown":
            self.unknown_event_count += 1
        else:
            raise ValueError(f"unknown decode error kind: {kind}")
        self.unresolved_sequence_gap = True
        self.state = EventHealthState.STALE

    def record_consumer_error(self) -> None:
        self.consumer_error_count += 1
        self.state = EventHealthState.UNHEALTHY

    def exact_usable(self, *, max_event_lag_seconds: float = 5.0) -> bool:
        return (
            self.state is EventHealthState.HEALTHY
            and self.block_size_verified
            and not self.unresolved_sequence_gap
            and self.event_lag_seconds is not None
            and self.event_lag_seconds <= max_event_lag_seconds
        )

    def snapshot(self) -> EventHealthSnapshot:
        visibility = tuple(self._visibility_delays)
        return EventHealthSnapshot(
            worker_id=self.worker_id,
            state=self.state,
            generation=self.generation,
            last_sequence=self.last_sequence,
            last_event_time=self.last_event_time,
            last_publisher_timestamp=self.last_publisher_timestamp,
            last_receive_timestamp=self.last_receive_timestamp,
            last_receive_monotonic=self.last_receive_monotonic,
            last_block_stored_receive_monotonic=(
                self.last_block_stored_receive_monotonic
            ),
            last_snapshot_publish_monotonic=(
                self.last_snapshot_publish_monotonic
            ),
            last_request_completion_monotonic=(
                self.last_request_completion_monotonic
            ),
            last_visibility_publisher_timestamp=(
                self.last_visibility_publisher_timestamp
            ),
            last_visibility_receive_monotonic=(
                self.last_visibility_receive_monotonic
            ),
            last_visibility_snapshot_publish_monotonic=(
                self.last_visibility_snapshot_publish_monotonic
            ),
            last_visibility_request_completion_monotonic=(
                self.last_visibility_request_completion_monotonic
            ),
            sequence_gap_count=self.sequence_gap_count,
            duplicate_count=self.duplicate_count,
            out_of_order_count=self.out_of_order_count,
            reconnect_count=self.reconnect_count,
            malformed_count=self.malformed_count,
            oversized_count=self.oversized_count,
            unknown_event_count=self.unknown_event_count,
            consumer_error_count=self.consumer_error_count,
            publisher_restart_count=self.publisher_restart_count,
            worker_restart_count=self.worker_restart_count,
            event_lag_seconds=self.event_lag_seconds,
            runtime_block_size=self.runtime_block_size,
            block_size_verified=self.block_size_verified,
            unresolved_sequence_gap=self.unresolved_sequence_gap,
            event_visibility_delay_count=len(visibility),
            event_visibility_delay_p50_seconds=_percentile(visibility, 0.50),
            event_visibility_delay_p95_seconds=_percentile(visibility, 0.95),
            event_visibility_delay_p99_seconds=_percentile(visibility, 0.99),
        )

    def _advance_generation(self) -> None:
        self.generation += 1
        self.last_sequence = None
        self.last_event_time = None
        self.last_publisher_timestamp = None
        self.last_receive_timestamp = None
        self.last_receive_monotonic = None
        self.last_block_stored_receive_monotonic = None
        self.last_snapshot_publish_monotonic = None
        self.last_request_completion_monotonic = None
        self.last_visibility_publisher_timestamp = None
        self.last_visibility_receive_monotonic = None
        self.last_visibility_snapshot_publish_monotonic = None
        self.last_visibility_request_completion_monotonic = None
        self.event_lag_seconds = None
        self.unresolved_sequence_gap = False
        self._pending_completions.clear()
        self.state = EventHealthState.STARTING

    def _record_visibility(
        self,
        *,
        request_completion: float,
        snapshot_publish: float,
    ) -> None:
        self._visibility_delays.append(
            max(0.0, snapshot_publish - request_completion)
        )
        self.last_visibility_publisher_timestamp = (
            self.last_publisher_timestamp
        )
        self.last_visibility_receive_monotonic = (
            self.last_block_stored_receive_monotonic
        )
        self.last_visibility_snapshot_publish_monotonic = snapshot_publish
        self.last_visibility_request_completion_monotonic = request_completion


def _percentile(values: tuple[float, ...], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight
