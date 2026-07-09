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

