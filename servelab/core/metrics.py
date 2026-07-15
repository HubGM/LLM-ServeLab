from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram


REQUESTS_TOTAL = Counter(
    "servelab_requests_total",
    "Total number of generation requests processed by llm-servelab.",
    ["mode", "status"],
)

REQUEST_LATENCY_SECONDS = Histogram(
    "servelab_request_latency_seconds",
    "End-to-end generation latency in seconds.",
    ["mode"],
)

GENERATED_TOKENS_TOTAL = Counter(
    "servelab_generated_tokens_total",
    "Total number of generated tokens.",
    ["mode"],
)

QUEUE_SIZE = Gauge(
    "servelab_queue_size",
    "Number of requests waiting in the scheduler queue.",
)

INFLIGHT_REQUESTS = Gauge(
    "servelab_inflight_requests",
    "Number of requests currently being processed by the engine.",
)

GATEWAY_UPSTREAM_REQUESTS_TOTAL = Counter(
    "gateway_upstream_requests_total",
    "Total requests sent from the ServeLab gateway to an upstream worker.",
    ["worker_id", "mode", "status"],
)

GATEWAY_UPSTREAM_ERRORS_TOTAL = Counter(
    "gateway_upstream_errors_total",
    "Total upstream worker errors observed by the ServeLab gateway.",
    ["worker_id", "error_type"],
)

GATEWAY_UPSTREAM_LATENCY_SECONDS = Histogram(
    "gateway_upstream_latency_seconds",
    "Gateway-observed upstream request lifetime in seconds.",
    ["worker_id", "mode"],
)

GATEWAY_OVERHEAD_SECONDS = Histogram(
    "gateway_overhead_seconds",
    "Gateway upstream dispatch and response-header setup time in seconds.",
    ["worker_id", "mode"],
)

GATEWAY_ACTIVE_UPSTREAM_REQUESTS = Gauge(
    "gateway_active_upstream_requests",
    "Number of active upstream worker requests owned by the gateway.",
    ["worker_id"],
)

WORKER_HEALTH = Gauge(
    "worker_health",
    "Latest worker health observed by the ServeLab gateway (1 healthy, 0 unhealthy).",
    ["worker_id"],
)

ROUTING_DECISIONS_TOTAL = Counter(
    "servelab_routing_decisions_total",
    "Worker-routing decisions made by the ServeLab gateway.",
    ["policy", "worker_id", "outcome"],
)

FLEET_WORKER_ACTIVE_REQUESTS = Gauge(
    "servelab_worker_active_requests",
    "Active gateway-owned requests per fleet worker.",
    ["worker_id"],
)

FLEET_WORKER_ACTIVE_REQUESTS_PEAK = Gauge(
    "servelab_worker_active_requests_peak",
    "Per-run high-water mark of active gateway-owned requests per fleet worker.",
    ["worker_id"],
)

FLEET_WORKER_HEALTH = Gauge(
    "servelab_worker_health",
    "Fleet worker health state (1 healthy, 0 otherwise).",
    ["worker_id"],
)

FLEET_WORKER_REQUEST_LATENCY_SECONDS = Histogram(
    "servelab_worker_request_latency_seconds",
    "Gateway-observed request lifetime per fleet worker.",
    ["worker_id"],
)

FLEET_WORKER_REQUESTS_TOTAL = Counter(
    "servelab_worker_requests_total",
    "Completed gateway-owned worker requests.",
    ["worker_id", "status"],
)

FLEET_WORKER_FAILOVERS_TOTAL = Counter(
    "servelab_worker_failovers_total",
    "Pre-output failovers between healthy fleet workers.",
    ["from_worker", "to_worker", "reason"],
)

NO_HEALTHY_WORKER_TOTAL = Counter(
    "servelab_no_healthy_worker_total",
    "Requests rejected because no fleet worker was healthy.",
)

GATEWAY_INFLIGHT_REQUESTS = Gauge(
    "servelab_gateway_inflight_requests",
    "Fleet Gateway requests currently holding a concurrency slot.",
)


class Metrics:
    def set_queue_size(self, size: int) -> None:
        QUEUE_SIZE.set(size)

    def inc_inflight(self) -> None:
        INFLIGHT_REQUESTS.inc()

    def dec_inflight(self) -> None:
        INFLIGHT_REQUESTS.dec()

    def inc_tokens(self, mode: str, count: int = 1) -> None:
        GENERATED_TOKENS_TOTAL.labels(mode=mode).inc(count)

    def observe_latency(self, mode: str, value: float) -> None:
        REQUEST_LATENCY_SECONDS.labels(mode=mode).observe(value)

    def inc_request(self, mode: str, status: str) -> None:
        REQUESTS_TOTAL.labels(mode=mode, status=status).inc()

    def set_worker_health(self, worker_id: str, healthy: bool) -> None:
        WORKER_HEALTH.labels(worker_id=worker_id).set(1 if healthy else 0)

    def start_upstream(self, worker_id: str) -> None:
        GATEWAY_ACTIVE_UPSTREAM_REQUESTS.labels(worker_id=worker_id).inc()

    def finish_upstream(
        self,
        worker_id: str,
        mode: str,
        status: str,
        latency_seconds: float,
    ) -> None:
        GATEWAY_ACTIVE_UPSTREAM_REQUESTS.labels(worker_id=worker_id).dec()
        GATEWAY_UPSTREAM_REQUESTS_TOTAL.labels(
            worker_id=worker_id, mode=mode, status=status
        ).inc()
        GATEWAY_UPSTREAM_LATENCY_SECONDS.labels(
            worker_id=worker_id, mode=mode
        ).observe(latency_seconds)

    def observe_gateway_overhead(
        self, worker_id: str, mode: str, seconds: float
    ) -> None:
        GATEWAY_OVERHEAD_SECONDS.labels(worker_id=worker_id, mode=mode).observe(seconds)

    def inc_upstream_error(self, worker_id: str, error_type: str) -> None:
        GATEWAY_UPSTREAM_ERRORS_TOTAL.labels(
            worker_id=worker_id, error_type=error_type
        ).inc()

    def observe_routing_decision(
        self, policy: str, worker_id: str, outcome: str
    ) -> None:
        ROUTING_DECISIONS_TOTAL.labels(
            policy=policy, worker_id=worker_id, outcome=outcome
        ).inc()

    def observe_fleet_worker_state(
        self, worker_id: str, healthy: bool, active_requests: int, active_peak: int = 0
    ) -> None:
        FLEET_WORKER_HEALTH.labels(worker_id=worker_id).set(1 if healthy else 0)
        FLEET_WORKER_ACTIVE_REQUESTS.labels(worker_id=worker_id).set(active_requests)
        FLEET_WORKER_ACTIVE_REQUESTS_PEAK.labels(worker_id=worker_id).set(active_peak)

    def observe_fleet_worker_completion(
        self, worker_id: str, status: str, latency_seconds: float
    ) -> None:
        FLEET_WORKER_REQUESTS_TOTAL.labels(worker_id=worker_id, status=status).inc()
        FLEET_WORKER_REQUEST_LATENCY_SECONDS.labels(worker_id=worker_id).observe(
            latency_seconds
        )

    def inc_fleet_failover(
        self, from_worker: str, to_worker: str, reason: str
    ) -> None:
        FLEET_WORKER_FAILOVERS_TOTAL.labels(
            from_worker=from_worker,
            to_worker=to_worker,
            reason=reason,
        ).inc()

    def inc_no_healthy_worker(self) -> None:
        NO_HEALTHY_WORKER_TOTAL.inc()

    def inc_gateway_inflight(self) -> None:
        GATEWAY_INFLIGHT_REQUESTS.inc()

    def dec_gateway_inflight(self) -> None:
        GATEWAY_INFLIGHT_REQUESTS.dec()
