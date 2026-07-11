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
