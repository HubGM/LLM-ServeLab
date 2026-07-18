from __future__ import annotations

import time
from typing import Literal, Sequence

from servelab.predictor.analytical import AnalyticalLatencyPredictor
from servelab.predictor.online_linear import OnlineLinearPredictor
from servelab.predictor.types import (
    PredictionResult,
    RequestFeatures,
    ShadowPrediction,
    WorkerFeatures,
)


PredictorMode = Literal["analytical", "online", "hybrid"]


class PredictorRegistry:
    def __init__(
        self,
        analytical: AnalyticalLatencyPredictor,
        online: OnlineLinearPredictor | None = None,
        *,
        mode: PredictorMode = "hybrid",
    ) -> None:
        if mode not in {"analytical", "online", "hybrid"}:
            raise ValueError("unsupported predictor mode")
        self.analytical = analytical
        self.online = online
        self.mode = mode

    def predict_one(
        self, request: RequestFeatures, worker: WorkerFeatures
    ) -> PredictionResult:
        analytical = self.analytical.predict(request, worker)
        if not request.request_context_available:
            return PredictionResult(
                worker_id=worker.worker_id,
                predicted_ttft_ms=analytical.predicted_ttft_ms,
                predicted_e2e_ms=analytical.predicted_e2e_ms,
                predicted_slo_probability=analytical.predicted_slo_probability,
                prediction_confidence="LOW",
                predictor_type=analytical.predictor_type,
                predictor_version=analytical.predictor_version,
                feature_version=analytical.feature_version,
                fallback_reason="request_features_unavailable",
                decision_cost_us=analytical.decision_cost_us,
            )
        if self.mode == "analytical" or self.online is None:
            return analytical
        result = self.online.predict(request, worker, analytical)
        if self.mode == "hybrid" and result.predictor_type == "online_linear":
            return PredictionResult(
                worker_id=result.worker_id,
                predicted_ttft_ms=result.predicted_ttft_ms,
                predicted_e2e_ms=result.predicted_e2e_ms,
                predicted_slo_probability=result.predicted_slo_probability,
                prediction_confidence=result.prediction_confidence,
                predictor_type="hybrid",
                predictor_version=result.predictor_version,
                feature_version=result.feature_version,
                fallback_reason=result.fallback_reason,
                decision_cost_us=result.decision_cost_us,
            )
        return result

    def predict_candidates(
        self,
        request: RequestFeatures,
        workers: Sequence[WorkerFeatures],
        *,
        actual_worker_id: str,
    ) -> ShadowPrediction:
        started = time.perf_counter_ns()
        predictions = tuple(self.predict_one(request, worker) for worker in workers)
        if not predictions:
            raise ValueError("shadow prediction requires candidates")
        by_worker = {prediction.worker_id: prediction for prediction in predictions}
        if actual_worker_id not in by_worker:
            raise ValueError("actual Worker is not a prediction candidate")
        best = min(
            predictions,
            key=lambda result: (
                -result.predicted_slo_probability,
                result.predicted_e2e_ms,
                result.predicted_ttft_ms,
                result.worker_id,
            ),
        )
        worker_by_id = {worker.worker_id: worker for worker in workers}
        total_cost_us = (time.perf_counter_ns() - started) / 1_000.0
        return ShadowPrediction(
            actual_worker_id=actual_worker_id,
            predicted_best_worker_id=best.worker_id,
            actual_worker_prediction=by_worker[actual_worker_id],
            candidate_predictions=predictions,
            agreement=best.worker_id == actual_worker_id,
            decision_cost_us=total_cost_us,
            candidate_count=len(predictions),
            request_features=request,
            actual_worker_features=worker_by_id[actual_worker_id],
        )
