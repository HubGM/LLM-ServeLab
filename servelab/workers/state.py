from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from enum import Enum


class HealthStatus(str, Enum):
    UNKNOWN = "UNKNOWN"
    STARTING = "STARTING"
    HEALTHY = "HEALTHY"
    DEGRADED = "DEGRADED"
    UNHEALTHY = "UNHEALTHY"
    DRAINING = "DRAINING"


class CircuitState(str, Enum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"


@dataclass(slots=True)
class WorkerState:
    worker_id: str
    backend: str
    model: str
    base_url: str
    gpu_id: int | None
    generation: int = 0
    health_status: HealthStatus = HealthStatus.STARTING
    readiness_status: HealthStatus = HealthStatus.STARTING
    active_requests: int = 0
    active_requests_peak: int = 0
    request_count: int = 0
    completed_requests: int = 0
    failed_requests: int = 0
    completed_input_tokens: int = 0
    completed_output_tokens: int = 0
    failover_count: int = 0
    upstream_timeout_count: int = 0
    first_request_time: float | None = None
    last_request_time: float | None = None
    health_transitions: list[dict[str, float | str]] = field(default_factory=list)
    recent_latency_ewma: float | None = None
    consecutive_health_failures: int = 0
    consecutive_health_successes: int = 0
    last_health_check: float | None = None
    last_success: float | None = None
    circuit_state: CircuitState = CircuitState.CLOSED
    active_requests_area: float = 0.0
    active_measurement_started: float = field(default_factory=time.monotonic)
    active_last_update: float = field(default_factory=time.monotonic)

    @property
    def is_healthy(self) -> bool:
        return (
            self.health_status == HealthStatus.HEALTHY
            and self.readiness_status == HealthStatus.HEALTHY
            and self.circuit_state == CircuitState.CLOSED
        )

    def snapshot(self) -> WorkerState:
        self._update_active_area(time.monotonic())
        return replace(self, health_transitions=list(self.health_transitions))

    @property
    def average_active_requests(self) -> float:
        elapsed = self.active_last_update - self.active_measurement_started
        return self.active_requests_area / elapsed if elapsed > 0 else 0.0

    def apply_health_check(
        self,
        *,
        health_ok: bool,
        readiness_ok: bool,
        failure_threshold: int,
        recovery_threshold: int,
        now: float | None = None,
    ) -> None:
        timestamp = time.monotonic() if now is None else now
        self.last_health_check = timestamp
        previous = (self.health_status, self.readiness_status, self.circuit_state)
        if health_ok and readiness_ok:
            if previous[0] in {HealthStatus.UNHEALTHY, HealthStatus.DEGRADED}:
                self.generation += 1
            self.consecutive_health_failures = 0
            self.consecutive_health_successes += 1
            self.last_success = timestamp
            if self.consecutive_health_successes >= recovery_threshold:
                self.health_status = HealthStatus.HEALTHY
                self.readiness_status = HealthStatus.HEALTHY
                self.circuit_state = CircuitState.CLOSED
            else:
                self.health_status = HealthStatus.STARTING
                self.readiness_status = HealthStatus.STARTING
            self._record_health_transition(previous, timestamp)
            return

        self.consecutive_health_successes = 0
        self.consecutive_health_failures += 1
        if self.consecutive_health_failures >= failure_threshold:
            self.health_status = HealthStatus.UNHEALTHY
            self.readiness_status = HealthStatus.UNHEALTHY
            self.circuit_state = CircuitState.OPEN
        else:
            self.health_status = HealthStatus.DEGRADED
            self.readiness_status = HealthStatus.DEGRADED
        self._record_health_transition(previous, timestamp)

    def start_request(self) -> None:
        self._update_active_area(time.monotonic())
        self.active_requests += 1
        self.active_requests_peak = max(self.active_requests_peak, self.active_requests)
        self.request_count += 1
        now = time.monotonic()
        if self.first_request_time is None:
            self.first_request_time = now
        self.last_request_time = now

    def finish_request(
        self,
        *,
        succeeded: bool,
        latency_seconds: float | None,
        input_tokens: int = 0,
        output_tokens: int = 0,
        timed_out: bool = False,
    ) -> None:
        self._update_active_area(time.monotonic())
        self.active_requests = max(0, self.active_requests - 1)
        if succeeded:
            self.completed_requests += 1
            self.completed_input_tokens += max(0, input_tokens)
            self.completed_output_tokens += max(0, output_tokens)
        else:
            self.failed_requests += 1
        if timed_out:
            self.upstream_timeout_count += 1
        self.last_request_time = time.monotonic()
        if latency_seconds is not None:
            if self.recent_latency_ewma is None:
                self.recent_latency_ewma = latency_seconds
            else:
                self.recent_latency_ewma = 0.2 * latency_seconds + 0.8 * self.recent_latency_ewma

    def reset_run_metrics(self) -> None:
        """Reset per-run counters without changing live health or active work."""
        now = time.monotonic()
        self._update_active_area(now)
        self.active_requests_area = 0.0
        self.active_measurement_started = now
        self.active_last_update = now
        self.active_requests_peak = self.active_requests
        self.request_count = 0
        self.completed_requests = 0
        self.failed_requests = 0
        self.completed_input_tokens = 0
        self.completed_output_tokens = 0
        self.failover_count = 0
        self.upstream_timeout_count = 0
        self.first_request_time = None
        self.last_request_time = None
        self.health_transitions.clear()

    def record_failover(self) -> None:
        self.failover_count += 1

    def _update_active_area(self, now: float) -> None:
        elapsed = max(0.0, now - self.active_last_update)
        self.active_requests_area += self.active_requests * elapsed
        self.active_last_update = now

    def _record_health_transition(
        self,
        previous: tuple[HealthStatus, HealthStatus, CircuitState],
        timestamp: float,
    ) -> None:
        current = (self.health_status, self.readiness_status, self.circuit_state)
        if current == previous:
            return
        self.health_transitions.append(
            {
                "timestamp_monotonic": timestamp,
                "health_status": self.health_status.value,
                "readiness_status": self.readiness_status.value,
                "circuit_state": self.circuit_state.value,
            }
        )
