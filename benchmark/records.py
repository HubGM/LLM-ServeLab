from __future__ import annotations

import hashlib
import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Literal


TokenTimestampPolicy = Literal["none", "sampled", "full"]


_SECRET_VALUE = re.compile(
    r"(hf_[A-Za-z0-9]+|sk-[A-Za-z0-9_-]+|ghp_[A-Za-z0-9]+)", re.IGNORECASE
)
_SECRET_ASSIGNMENT = re.compile(
    r"(?i)(api[-_]?key|authorization|password|secret|token)\s*[=:]\s*[^\s,;]+"
)


def safe_error_summary(error: BaseException | str | None, limit: int = 240) -> str | None:
    if error is None:
        return None
    text = str(error).replace("\n", " ").replace("\r", " ")
    text = _SECRET_VALUE.sub("<redacted>", text)
    text = _SECRET_ASSIGNMENT.sub(r"\1=<redacted>", text)
    return text[:limit]


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(slots=True)
class WorkloadItem:
    request_id: str
    workload: str
    messages: list[dict[str, str]]
    input_tokens: int
    expected_output_tokens: int
    prompt_hash: str
    shared_prefix_id: str | None = None
    expected_shared_prefix_tokens: int | None = None
    session_id: str | None = None
    turn_id: int | None = None
    request_index: int | None = None


@dataclass(slots=True)
class RequestRecord:
    request_id: str
    workload: str
    mode: str
    stream: bool
    scheduled_time: float
    actual_send_time: float | None = None
    response_header_time: float | None = None
    first_token_time: float | None = None
    final_content_time: float | None = None
    done_event_time: float | None = None
    end_time: float | None = None
    cancellation_time: float | None = None
    partial_duration: float | None = None
    token_timestamps: list[float] = field(default_factory=list)
    client_queue_delay: float | None = None
    response_header_latency: float | None = None
    http_status: int | None = None
    error_type: str | None = None
    error_message: str | None = None
    timed_out: bool = False
    cancelled: bool = False
    client_dropped: bool = False
    drain_timed_out: bool = False
    response_completed: bool = False
    input_tokens: int = 0
    expected_output_tokens: int = 0
    actual_output_tokens: int = 0
    ttft: float | None = None
    tpot: float | None = None
    itl_summary: dict[str, float | int | None] = field(default_factory=dict)
    e2e: float | None = None
    shared_prefix_id: str | None = None
    expected_shared_prefix_tokens: int | None = None
    session_id: str | None = None
    turn_id: int | None = None
    malformed_sse_count: int = 0
    prompt_hash: str | None = None
    output_hash: str | None = None
    worker_id: str | None = None
    request_index: int | None = None
    routing_policy: str | None = None
    routing_reason_code: str | None = None
    router_decision_us: float | None = None
    live_shadow_worker_id: str | None = None
    predicted_matched_tokens: int | None = None
    actual_worker_predicted_matched_tokens: int | None = None
    live_exact_usable: bool | None = None
    reported_cached_tokens: int | None = None
    selection_timestamp_monotonic: float | None = None
    selection_timestamp_unix: float | None = None
    worker_active_at_selection: int | None = None
    worker_active_peak_at_selection: int | None = None
    worker_request_ordinal: int | None = None
    last_health_check_monotonic: float | None = None
    connection_reused: bool | None = None
    prediction_mode: str | None = None
    predictor_type: str | None = None
    predictor_version: str | None = None
    prediction_confidence: str | None = None
    predicted_best_worker_id: str | None = None
    prediction_agreement: bool | None = None
    predicted_ttft_ms: float | None = None
    predicted_e2e_ms: float | None = None
    predicted_slo_probability: float | None = None
    prediction_decision_us: float | None = None
    prediction_candidate_count: int | None = None
    prediction_fallback_reason: str | None = None
    _itl_values: list[float] = field(default_factory=list, repr=False)

    @property
    def successful(self) -> bool:
        return (
            self.http_status is not None
            and 200 <= self.http_status < 300
            and self.error_type is None
            and not self.timed_out
            and not self.cancelled
            and not self.client_dropped
            and not self.drain_timed_out
            and self.response_completed
        )

    @property
    def accepted(self) -> bool:
        return self.response_header_time is not None and self.http_status is not None

    @property
    def completed(self) -> bool:
        return self.response_completed and self.end_time is not None

    def finalize(self) -> None:
        if self.actual_send_time is not None:
            self.client_queue_delay = max(
                0.0, self.actual_send_time - self.scheduled_time
            )
            if self.response_header_time is not None:
                self.response_header_latency = max(
                    0.0, self.response_header_time - self.actual_send_time
                )
            if self.completed:
                self.e2e = max(0.0, self.end_time - self.actual_send_time)
            elif self.end_time is not None:
                self.partial_duration = max(0.0, self.end_time - self.actual_send_time)

        if self.stream and self.actual_send_time is not None:
            if self.first_token_time is not None:
                self.ttft = max(0.0, self.first_token_time - self.actual_send_time)
            if (
                self.actual_output_tokens > 1
                and self.first_token_time is not None
                and self.completed
            ):
                self.tpot = max(
                    0.0,
                    (self.end_time - self.first_token_time)
                    / (self.actual_output_tokens - 1),
                )
        else:
            self.ttft = None
            self.tpot = None

        if self.stream and len(self.token_timestamps) > 1:
            self._itl_values = [
                max(0.0, current - previous)
                for previous, current in zip(
                    self.token_timestamps, self.token_timestamps[1:]
                )
            ]
        else:
            self._itl_values = []
        self.itl_summary = _series_summary(self._itl_values)
        self.error_message = safe_error_summary(self.error_message)

    def to_dict(
        self,
        token_timestamp_policy: TokenTimestampPolicy = "sampled",
        max_sampled_timestamps: int = 64,
    ) -> dict[str, Any]:
        data = asdict(self)
        data.pop("_itl_values", None)
        data["token_timestamps"] = select_token_timestamps(
            self.token_timestamps,
            token_timestamp_policy,
            max_points=max_sampled_timestamps,
        )
        data["token_timestamp_policy"] = token_timestamp_policy
        data["successful"] = self.successful
        data["accepted"] = self.accepted
        data["completed"] = self.completed
        return data


def select_token_timestamps(
    timestamps: list[float],
    policy: TokenTimestampPolicy,
    max_points: int = 64,
) -> list[float]:
    if policy == "none" or not timestamps:
        return []
    if policy == "full" or len(timestamps) <= max_points:
        return list(timestamps)
    if policy != "sampled":
        raise ValueError(f"Unsupported token timestamp policy: {policy}")

    edge = min(16, max_points // 4)
    middle_budget = max_points - (2 * edge)
    middle_start = edge
    middle_end = len(timestamps) - edge
    indices = list(range(edge))
    if middle_budget > 0 and middle_end > middle_start:
        span = middle_end - middle_start
        for index in range(middle_budget):
            offset = math.floor(index * span / middle_budget)
            indices.append(middle_start + offset)
    indices.extend(range(len(timestamps) - edge, len(timestamps)))
    return [timestamps[index] for index in sorted(set(indices))]


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * percentile / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def _series_summary(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0,
            "mean_seconds": None,
            "p50_seconds": None,
            "p90_seconds": None,
            "p95_seconds": None,
            "p99_seconds": None,
        }
    return {
        "count": len(values),
        "mean_seconds": sum(values) / len(values),
        "p50_seconds": _percentile(values, 50),
        "p90_seconds": _percentile(values, 90),
        "p95_seconds": _percentile(values, 95),
        "p99_seconds": _percentile(values, 99),
    }
