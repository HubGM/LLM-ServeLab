from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from servelab.predictor.calibration import ResidualCalibrator
from servelab.predictor.types import (
    PREDICTOR_VERSION,
    PredictionConfidence,
    PredictionResult,
    RequestFeatures,
    WorkerFeatures,
)


@dataclass(frozen=True, slots=True)
class AnalyticalModel:
    intercept_ms: float
    prefill_ms_per_token: float
    default_decode_ms_per_token: float
    fixed_gateway_overhead_ms: float
    calibration_min_uncached_tokens: int
    calibration_max_uncached_tokens: int
    model_version: str

    @classmethod
    def from_kv_artifact(
        cls,
        path: str | Path,
        *,
        default_decode_tokens_per_second: float = 34.0,
        fixed_gateway_overhead_ms: float = 0.05,
    ) -> AnalyticalModel:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("schema_version") != "servelab-kv-cost-model-v1":
            raise ValueError("incompatible KV cost model schema")
        fit = payload["fit"]
        valid_range = payload["valid_input_range"]["uncached_tokens"]
        return cls(
            intercept_ms=float(fit["intercept_ms"]),
            prefill_ms_per_token=float(fit["ms_per_uncached_token"]),
            default_decode_ms_per_token=(
                1_000.0 / float(default_decode_tokens_per_second)
            ),
            fixed_gateway_overhead_ms=float(fixed_gateway_overhead_ms),
            calibration_min_uncached_tokens=int(valid_range[0]),
            calibration_max_uncached_tokens=int(valid_range[1]),
            model_version=str(
                payload.get("model_version", "kv-cost-model-unknown")
            ),
        )


@dataclass(frozen=True, slots=True)
class AnalyticalBreakdown:
    prefill_ms: float
    decode_ms: float
    queue_ms: float
    gateway_ms: float


class AnalyticalLatencyPredictor:
    predictor_type = "analytical"

    def __init__(
        self,
        model: AnalyticalModel | None,
        *,
        slo_ttft_ms: float,
        slo_e2e_ms: float,
        feature_stale_after_ms: float = 1_500.0,
        calibrator: ResidualCalibrator | None = None,
    ) -> None:
        if slo_ttft_ms <= 0 or slo_e2e_ms <= 0:
            raise ValueError("SLO thresholds must be positive")
        if feature_stale_after_ms <= 0:
            raise ValueError("feature stale threshold must be positive")
        self.model = model
        self.slo_ttft_ms = slo_ttft_ms
        self.slo_e2e_ms = slo_e2e_ms
        self.feature_stale_after_ms = feature_stale_after_ms
        self.calibrator = calibrator or ResidualCalibrator()

    def predict(
        self,
        request: RequestFeatures,
        worker: WorkerFeatures,
    ) -> PredictionResult:
        started = time.perf_counter_ns()
        fallback_reason: str | None = None
        confidence: PredictionConfidence = "HIGH"
        if self.model is None:
            fallback_reason = "cost_model_unavailable"
            confidence = "LOW"
            ttft_ms = worker.recent_ttft_ewma_ms
            e2e_ms = worker.recent_e2e_ewma_ms
            if ttft_ms is None:
                ttft_ms = max(0.0, worker.recent_e2e_ewma_ms or 0.0)
            if e2e_ms is None:
                e2e_ms = max(ttft_ms, ttft_ms + self._decode_ms(request, worker))
        else:
            breakdown = self.breakdown(request, worker)
            ttft_ms = (
                breakdown.queue_ms
                + breakdown.prefill_ms
                + breakdown.gateway_ms
            )
            e2e_ms = ttft_ms + breakdown.decode_ms
            if not (
                self.model.calibration_min_uncached_tokens
                <= request.uncached_input_tokens
                <= self.model.calibration_max_uncached_tokens
            ):
                confidence = "LOW"
                fallback_reason = "uncached_tokens_out_of_range"
        if worker.feature_age_ms > self.feature_stale_after_ms:
            confidence = "LOW"
            fallback_reason = fallback_reason or "worker_features_stale"
        elif not request.prefix_features_healthy:
            confidence = "MEDIUM" if confidence == "HIGH" else confidence
            fallback_reason = fallback_reason or "prefix_features_unavailable"
        probability = self.calibrator.probability(
            predicted_ttft_ms=ttft_ms,
            predicted_e2e_ms=e2e_ms,
            slo_ttft_ms=self.slo_ttft_ms,
            slo_e2e_ms=self.slo_e2e_ms,
        )
        return PredictionResult(
            worker_id=worker.worker_id,
            predicted_ttft_ms=max(0.0, ttft_ms),
            predicted_e2e_ms=max(ttft_ms, e2e_ms),
            predicted_slo_probability=probability,
            prediction_confidence=confidence,
            predictor_type=self.predictor_type,
            predictor_version=(
                self.model.model_version if self.model else PREDICTOR_VERSION
            ),
            feature_version=request.feature_version,
            fallback_reason=fallback_reason,
            decision_cost_us=(time.perf_counter_ns() - started) / 1_000,
        )

    def breakdown(
        self,
        request: RequestFeatures,
        worker: WorkerFeatures,
    ) -> AnalyticalBreakdown:
        if self.model is None:
            raise RuntimeError("analytical cost model is unavailable")
        prefill_ms = (
            self.model.intercept_ms
            + request.uncached_input_tokens * self.model.prefill_ms_per_token
        )
        decode_ms = self._decode_ms(request, worker)
        service_ms = (
            worker.recent_e2e_ewma_ms
            if worker.recent_e2e_ewma_ms is not None
            else prefill_ms + decode_ms
        )
        waiting = worker.waiting_requests or 0
        observed_queue_ms = max(
            0.0,
            (worker.recent_ttft_ewma_ms or 0.0)
            - prefill_ms
            - self.model.fixed_gateway_overhead_ms,
        )
        # Continuous batching overlaps active decode work. Only explicitly
        # waiting requests add serialized service time; active count supplies
        # the currently sharing cohort for that wait estimate.
        waiting_queue_ms = (
            waiting
            * max(0.0, service_ms)
            / max(1, worker.active_requests + 1)
        )
        queue_ms = observed_queue_ms + waiting_queue_ms
        return AnalyticalBreakdown(
            prefill_ms=max(0.0, prefill_ms),
            decode_ms=max(0.0, decode_ms),
            queue_ms=max(0.0, queue_ms),
            gateway_ms=self.model.fixed_gateway_overhead_ms,
        )

    def _decode_ms(
        self,
        request: RequestFeatures,
        worker: WorkerFeatures,
    ) -> float:
        if worker.recent_decode_tokens_per_second:
            per_token = 1_000.0 / worker.recent_decode_tokens_per_second
        elif worker.recent_tpot_ewma_ms is not None:
            per_token = worker.recent_tpot_ewma_ms
        elif self.model is not None:
            per_token = self.model.default_decode_ms_per_token
        else:
            per_token = 0.0
        return request.requested_output_tokens * max(0.0, per_token)


def confidence_weight(confidence: PredictionConfidence) -> float:
    return {
        "HIGH": 1.0,
        "MEDIUM": 0.75,
        "LOW": 0.4,
        "UNAVAILABLE": 0.0,
    }[confidence]
