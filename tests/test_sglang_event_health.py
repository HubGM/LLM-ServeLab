from __future__ import annotations

import pytest

from servelab.prefix.event_health import (
    EventHealthState,
    EventHealthTracker,
    SequenceDisposition,
)


def healthy_tracker() -> EventHealthTracker:
    tracker = EventHealthTracker("worker-a")
    tracker.mark_started()
    tracker.observe_batch(4, 99.0, now_unix=100.0)
    tracker.observe_block_size(16)
    return tracker


def test_event_health_start_and_stop() -> None:
    tracker = EventHealthTracker("worker-a")
    tracker.mark_started()
    assert tracker.state is EventHealthState.STARTING
    tracker.mark_stopped()
    assert tracker.state is EventHealthState.STOPPED


def test_first_sequence_becomes_healthy() -> None:
    tracker = EventHealthTracker("worker-a")
    tracker.mark_started()
    assert tracker.observe_batch(7, 10, now_unix=11) is SequenceDisposition.ACCEPTED
    assert tracker.state is EventHealthState.HEALTHY


def test_duplicate_sequence_is_counted() -> None:
    tracker = healthy_tracker()
    assert tracker.observe_batch(4, 100, now_unix=101) is SequenceDisposition.DUPLICATE
    assert tracker.duplicate_count == 1


def test_out_of_order_sequence_is_counted() -> None:
    tracker = healthy_tracker()
    assert tracker.observe_batch(3, 100, now_unix=101) is SequenceDisposition.OUT_OF_ORDER
    assert tracker.out_of_order_count == 1


def test_sequence_gap_marks_source_stale() -> None:
    tracker = healthy_tracker()
    assert tracker.observe_batch(8, 100, now_unix=101) is SequenceDisposition.GAP
    assert tracker.sequence_gap_count == 1
    assert tracker.state is EventHealthState.STALE
    assert not tracker.exact_usable()


def test_sequence_gap_requires_explicit_rebuild() -> None:
    tracker = healthy_tracker()
    tracker.observe_batch(8, 100, now_unix=101)
    tracker.observe_batch(9, 101, now_unix=102)
    assert tracker.state is EventHealthState.STALE
    tracker.mark_rebuilt()
    assert tracker.state is EventHealthState.HEALTHY


def test_runtime_block_size_is_verified() -> None:
    tracker = healthy_tracker()
    assert tracker.runtime_block_size == 16
    assert tracker.block_size_verified


def test_runtime_block_size_mismatch_is_stale() -> None:
    tracker = healthy_tracker()
    assert not tracker.observe_block_size(32)
    assert tracker.state is EventHealthState.STALE


@pytest.mark.parametrize("restart_kind", ["worker", "publisher"])
def test_restart_advances_generation(restart_kind: str) -> None:
    tracker = healthy_tracker()
    if restart_kind == "worker":
        tracker.mark_worker_restart()
    else:
        tracker.mark_publisher_restart()
    assert tracker.generation == 1
    assert tracker.last_sequence is None
    assert tracker.state is EventHealthState.STARTING


def test_runtime_reconfiguration_advances_generation() -> None:
    tracker = healthy_tracker()
    tracker.mark_runtime_reconfigured(32)
    assert tracker.generation == 1
    assert tracker.runtime_block_size == 32
    assert tracker.block_size_verified


def test_reconnect_is_counted() -> None:
    tracker = healthy_tracker()
    tracker.mark_reconnect()
    assert tracker.reconnect_count == 1
    assert tracker.state is EventHealthState.STALE


@pytest.mark.parametrize("kind,field", [("malformed", "malformed_count"), ("oversized", "oversized_count"), ("unknown", "unknown_event_count")])
def test_decode_errors_are_counted(kind: str, field: str) -> None:
    tracker = healthy_tracker()
    tracker.record_decode_error(kind)
    assert getattr(tracker, field) == 1
    assert tracker.state is EventHealthState.STALE
    tracker.observe_batch(5, 100, now_unix=101)
    assert tracker.state is EventHealthState.STALE
    assert not tracker.exact_usable()


def test_consumer_error_marks_source_unhealthy() -> None:
    tracker = healthy_tracker()
    tracker.record_consumer_error()
    assert tracker.consumer_error_count == 1
    assert tracker.state is EventHealthState.UNHEALTHY
    assert not tracker.exact_usable()


def test_delivery_loss_downgrades_exact_source() -> None:
    tracker = healthy_tracker()
    tracker.mark_delivery_loss()
    assert tracker.unresolved_sequence_gap
    assert not tracker.exact_usable()


def test_exact_source_requires_low_event_lag() -> None:
    tracker = healthy_tracker()
    assert tracker.exact_usable(max_event_lag_seconds=2)
    assert not tracker.exact_usable(max_event_lag_seconds=0.5)


def test_health_snapshot_contains_no_sensitive_data() -> None:
    snapshot = healthy_tracker().snapshot().to_dict()
    assert snapshot["worker_id"] == "worker-a"
    assert "token_ids" not in snapshot
    assert "block_hash" not in snapshot
