from __future__ import annotations

import time
from dataclasses import dataclass, replace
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
    health_status: HealthStatus = HealthStatus.STARTING
    readiness_status: HealthStatus = HealthStatus.STARTING
    active_requests: int = 0
    completed_requests: int = 0
    failed_requests: int = 0
    recent_latency_ewma: float | None = None
    consecutive_health_failures: int = 0
    consecutive_health_successes: int = 0
    last_health_check: float | None = None
    last_success: float | None = None
    circuit_state: CircuitState = CircuitState.CLOSED

    @property
    def is_healthy(self) -> bool:
        return (
            self.health_status == HealthStatus.HEALTHY
            and self.readiness_status == HealthStatus.HEALTHY
            and self.circuit_state == CircuitState.CLOSED
        )

    def snapshot(self) -> WorkerState:
        return replace(self)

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
        if health_ok and readiness_ok:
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

    def start_request(self) -> None:
        self.active_requests += 1

    def finish_request(self, *, succeeded: bool, latency_seconds: float | None) -> None:
        self.active_requests = max(0, self.active_requests - 1)
        if succeeded:
            self.completed_requests += 1
        else:
            self.failed_requests += 1
        if latency_seconds is not None:
            if self.recent_latency_ewma is None:
                self.recent_latency_ewma = latency_seconds
            else:
                self.recent_latency_ewma = 0.2 * latency_seconds + 0.8 * self.recent_latency_ewma
