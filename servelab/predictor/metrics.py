from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

from servelab.predictor.types import PredictionResult


PREDICTION_REQUESTS_TOTAL = Counter(
    "servelab_prediction_requests_total",
    "Shadow prediction requests by bounded predictor and outcome.",
    ["predictor", "outcome"],
)
PREDICTION_LATENCY_SECONDS = Histogram(
    "servelab_prediction_latency_seconds",
    "End-to-end shadow prediction decision latency.",
    ["predictor"],
    buckets=(0.00001, 0.000025, 0.00005, 0.0001, 0.00025, 0.0005, 0.001, 0.002, 0.005),
)
PREDICTED_TTFT_SECONDS = Histogram(
    "servelab_predicted_ttft_seconds",
    "Predicted TTFT for the actually selected Worker.",
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10),
)
PREDICTED_E2E_SECONDS = Histogram(
    "servelab_predicted_e2e_seconds",
    "Predicted E2E latency for the actually selected Worker.",
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60),
)
PREDICTION_ABSOLUTE_ERROR_SECONDS = Histogram(
    "servelab_prediction_absolute_error_seconds",
    "Absolute error for selected-Worker shadow predictions.",
    ["target", "predictor"],
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5),
)
PREDICTION_SLO_CLASSIFICATION_TOTAL = Counter(
    "servelab_prediction_slo_classification_total",
    "Selected-Worker SLO prediction classifications.",
    ["predictor", "result"],
)
PREDICTION_MODEL_SAMPLES = Gauge(
    "servelab_prediction_model_samples",
    "Completed selected-Worker samples in the online model window.",
    ["predictor"],
)
PREDICTION_FALLBACK_TOTAL = Counter(
    "servelab_prediction_fallback_total",
    "Shadow predictor fallbacks by bounded reason.",
    ["reason"],
)


_PREDICTORS = {"analytical", "online_linear", "hybrid", "unknown"}
_OUTCOMES = {"success", "fallback", "error"}
_FALLBACKS = {
    "cost_model_unavailable",
    "uncached_tokens_out_of_range",
    "worker_features_stale",
    "prefix_features_unavailable",
    "request_features_unavailable",
    "online_cold_start",
    "online_features_out_of_range",
    "model_not_found",
    "invalid_model",
    "predictor_exception",
    "unknown",
}


class PredictionMetrics:
    label_names = {
        "requests": ("predictor", "outcome"),
        "latency": ("predictor",),
        "absolute_error": ("target", "predictor"),
        "classification": ("predictor", "result"),
        "samples": ("predictor",),
        "fallback": ("reason",),
    }

    def observe_prediction(
        self, result: PredictionResult, *, total_decision_seconds: float
    ) -> None:
        predictor = _bounded(result.predictor_type, _PREDICTORS)
        outcome = "fallback" if result.fallback_reason else "success"
        PREDICTION_REQUESTS_TOTAL.labels(
            predictor=predictor, outcome=_bounded(outcome, _OUTCOMES)
        ).inc()
        PREDICTION_LATENCY_SECONDS.labels(predictor=predictor).observe(
            max(0.0, total_decision_seconds)
        )
        PREDICTED_TTFT_SECONDS.observe(result.predicted_ttft_ms / 1_000.0)
        PREDICTED_E2E_SECONDS.observe(result.predicted_e2e_ms / 1_000.0)
        if result.fallback_reason:
            PREDICTION_FALLBACK_TOTAL.labels(
                reason=_bounded(result.fallback_reason, _FALLBACKS)
            ).inc()

    def observe_exception(self) -> None:
        PREDICTION_REQUESTS_TOTAL.labels(
            predictor="unknown", outcome="error"
        ).inc()
        PREDICTION_FALLBACK_TOTAL.labels(reason="predictor_exception").inc()

    def observe_label(
        self,
        result: PredictionResult,
        *,
        actual_ttft_ms: float,
        actual_e2e_ms: float,
        slo_ttft_ms: float,
        slo_e2e_ms: float,
    ) -> None:
        predictor = _bounded(result.predictor_type, _PREDICTORS)
        PREDICTION_ABSOLUTE_ERROR_SECONDS.labels(
            target="ttft", predictor=predictor
        ).observe(abs(result.predicted_ttft_ms - actual_ttft_ms) / 1_000.0)
        PREDICTION_ABSOLUTE_ERROR_SECONDS.labels(
            target="e2e", predictor=predictor
        ).observe(abs(result.predicted_e2e_ms - actual_e2e_ms) / 1_000.0)
        predicted = result.predicted_slo_probability >= 0.5
        actual = actual_ttft_ms <= slo_ttft_ms and actual_e2e_ms <= slo_e2e_ms
        classification = {
            (True, True): "true_positive",
            (True, False): "false_positive",
            (False, True): "false_negative",
            (False, False): "true_negative",
        }[(predicted, actual)]
        PREDICTION_SLO_CLASSIFICATION_TOTAL.labels(
            predictor=predictor, result=classification
        ).inc()

    def set_model_samples(self, predictor: str, count: int) -> None:
        PREDICTION_MODEL_SAMPLES.labels(
            predictor=_bounded(predictor, _PREDICTORS)
        ).set(max(0, count))


def _bounded(value: str, allowed: set[str]) -> str:
    return value if value in allowed else "unknown"
