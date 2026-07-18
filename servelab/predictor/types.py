from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


FEATURE_SCHEMA_VERSION = "servelab-predictor-features-v1"
MODEL_SCHEMA_VERSION = "servelab-online-linear-model-v1"
PREDICTOR_VERSION = "servelab-shadow-predictor-v1"

PredictionConfidence = Literal["HIGH", "MEDIUM", "LOW", "UNAVAILABLE"]


@dataclass(frozen=True, slots=True)
class RequestFeatures:
    """Tenant-independent request features available before dispatch."""

    input_tokens: int
    requested_output_tokens: int
    stream: bool
    exact_matched_prefix_tokens: int
    uncached_input_tokens: int
    workload_class: str | None
    arrival_timestamp_monotonic: float
    safe_request_class: str
    prefix_features_healthy: bool
    request_context_available: bool = True
    feature_version: str = FEATURE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.input_tokens < 0 or self.requested_output_tokens < 0:
            raise ValueError("request token counts must be non-negative")
        if not 0 <= self.exact_matched_prefix_tokens <= self.input_tokens:
            raise ValueError("matched prefix tokens must be within the prompt")
        expected_uncached = self.input_tokens - self.exact_matched_prefix_tokens
        if self.uncached_input_tokens != expected_uncached:
            raise ValueError("uncached input token count is inconsistent")
        if self.arrival_timestamp_monotonic < 0:
            raise ValueError("arrival timestamp must be non-negative")


@dataclass(frozen=True, slots=True)
class WorkerFeatures:
    """Immutable, unit-bearing Worker snapshot read by the request path."""

    worker_id: str
    active_requests: int
    average_active_requests_recent: float | None
    waiting_requests: int | None
    recent_completed_rps: float | None
    recent_prefill_tokens_per_second: float | None
    recent_decode_tokens_per_second: float | None
    recent_ttft_ewma_ms: float | None
    recent_tpot_ewma_ms: float | None
    recent_e2e_ewma_ms: float | None
    recent_error_rate: float | None
    recent_timeout_rate: float | None
    circuit_state: str
    event_source_health: str | None
    exact_prefix_confidence: float
    gpu_utilization_ratio: float | None
    gpu_memory_utilization_ratio: float | None
    feature_timestamp_monotonic: float
    feature_age_ms: float
    feature_version: str = FEATURE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not self.worker_id:
            raise ValueError("worker_id is required")
        if self.active_requests < 0:
            raise ValueError("active requests must be non-negative")
        if self.waiting_requests is not None and self.waiting_requests < 0:
            raise ValueError("waiting requests must be non-negative")
        if self.feature_timestamp_monotonic < 0 or self.feature_age_ms < 0:
            raise ValueError("feature timestamps and age must be non-negative")
        for value, name in (
            (self.exact_prefix_confidence, "exact prefix confidence"),
            (self.gpu_utilization_ratio, "GPU utilization"),
            (self.gpu_memory_utilization_ratio, "GPU memory utilization"),
            (self.recent_error_rate, "error rate"),
            (self.recent_timeout_rate, "timeout rate"),
        ):
            if value is not None and not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between zero and one")


@dataclass(frozen=True, slots=True)
class PredictionResult:
    worker_id: str
    predicted_ttft_ms: float
    predicted_e2e_ms: float
    predicted_slo_probability: float
    prediction_confidence: PredictionConfidence
    predictor_type: str
    predictor_version: str
    feature_version: str
    fallback_reason: str | None
    decision_cost_us: float

    def __post_init__(self) -> None:
        if self.predicted_ttft_ms < 0 or self.predicted_e2e_ms < 0:
            raise ValueError("predicted latency must be non-negative")
        if self.predicted_e2e_ms < self.predicted_ttft_ms:
            raise ValueError("predicted E2E cannot precede TTFT")
        if not 0.0 <= self.predicted_slo_probability <= 1.0:
            raise ValueError("SLO probability must be between zero and one")
        if self.decision_cost_us < 0:
            raise ValueError("decision cost must be non-negative")


@dataclass(frozen=True, slots=True)
class CompletedPredictionSample:
    """A label for the selected Worker only, added after completion."""

    completion_timestamp_monotonic: float
    request: RequestFeatures
    worker: WorkerFeatures
    analytical_ttft_ms: float
    analytical_e2e_ms: float
    actual_ttft_ms: float
    actual_e2e_ms: float
    predicted_ttft_ms: float
    predicted_e2e_ms: float

    def __post_init__(self) -> None:
        if self.completion_timestamp_monotonic < self.request.arrival_timestamp_monotonic:
            raise ValueError("completion cannot precede request arrival")
        if min(
            self.analytical_ttft_ms,
            self.analytical_e2e_ms,
            self.actual_ttft_ms,
            self.actual_e2e_ms,
            self.predicted_ttft_ms,
            self.predicted_e2e_ms,
        ) < 0:
            raise ValueError("latency samples must be non-negative")


@dataclass(frozen=True, slots=True)
class ShadowPrediction:
    actual_worker_id: str
    predicted_best_worker_id: str
    actual_worker_prediction: PredictionResult
    candidate_predictions: tuple[PredictionResult, ...]
    agreement: bool
    decision_cost_us: float
    candidate_count: int
    request_features: RequestFeatures
    actual_worker_features: WorkerFeatures
