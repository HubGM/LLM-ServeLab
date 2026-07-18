from __future__ import annotations

import asyncio
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from servelab.predictor.analytical import AnalyticalLatencyPredictor
from servelab.predictor.features import WorkerFeatureStore
from servelab.predictor.metrics import PredictionMetrics
from servelab.predictor.online_linear import OnlineLinearPredictor
from servelab.predictor.persistence import PredictorModelStore
from servelab.predictor.registry import PredictorRegistry
from servelab.predictor.security import assert_safe_persistence
from servelab.predictor.types import (
    CompletedPredictionSample,
    RequestFeatures,
    ShadowPrediction,
)
from servelab.workers.state import WorkerState


@dataclass(frozen=True, slots=True)
class PredictionTicket:
    prediction: ShadowPrediction


class AsyncPredictionDiagnosticRecorder:
    """Bounded selected-label diagnostics with no request or content identifiers."""

    def __init__(
        self,
        *,
        output_path: Path | None,
        sample_rate: float = 1.0,
        queue_capacity: int = 1024,
    ) -> None:
        if not 0 <= sample_rate <= 1 or queue_capacity <= 0:
            raise ValueError("invalid predictor diagnostics settings")
        self.output_path = output_path
        self.sample_rate = sample_rate
        self._queue: asyncio.Queue[dict[str, object] | None] = asyncio.Queue(
            maxsize=queue_capacity
        )
        self._task: asyncio.Task[None] | None = None
        self._executor: ThreadPoolExecutor | None = None
        self._counter = 0
        self.enqueued = 0
        self.dropped = 0
        self.written = 0

    async def start(self) -> None:
        if self._task is None:
            if self.output_path is not None and self._executor is None:
                self._executor = ThreadPoolExecutor(
                    max_workers=1,
                    thread_name_prefix="servelab-predictor-diagnostics",
                )
            self._task = asyncio.create_task(
                self._writer_loop(), name="predictor-diagnostic-writer"
            )

    async def stop(self) -> None:
        if self._task is None:
            return
        await self._queue.put(None)
        await self._task
        self._task = None
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None

    def enqueue_nowait(self, payload: dict[str, object]) -> None:
        self._counter += 1
        if self.sample_rate <= 0:
            return
        if self.sample_rate < 1:
            interval = max(1, round(1.0 / self.sample_rate))
            if self._counter % interval:
                return
        assert_safe_persistence(payload)
        try:
            self._queue.put_nowait(payload)
            self.enqueued += 1
        except asyncio.QueueFull:
            self.dropped += 1

    def snapshot(self) -> dict[str, int | float]:
        return {
            "sample_rate": self.sample_rate,
            "queued": self._queue.qsize(),
            "enqueued": self.enqueued,
            "dropped": self.dropped,
            "written": self.written,
        }

    async def _writer_loop(self) -> None:
        while True:
            item = await self._queue.get()
            if item is None:
                return
            if self.output_path is not None:
                line = json.dumps(item, sort_keys=True, separators=(",", ":")) + "\n"
                assert self._executor is not None
                future = self._executor.submit(self._append, line)
                while not future.done():
                    await asyncio.sleep(0.001)
                future.result()
            self.written += 1

    def _append(self, line: str) -> None:
        assert self.output_path is not None
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with self.output_path.open("a", encoding="utf-8") as handle:
            handle.write(line)


class ShadowPredictorRuntime:
    """Prediction sidecar; it has no authority to select or acquire a Worker."""

    def __init__(
        self,
        *,
        registry: PredictorRegistry,
        feature_store: WorkerFeatureStore,
        analytical: AnalyticalLatencyPredictor,
        online: OnlineLinearPredictor | None,
        metrics: PredictionMetrics | None = None,
        diagnostics: AsyncPredictionDiagnosticRecorder | None = None,
        model_store: PredictorModelStore | None = None,
    ) -> None:
        self.registry = registry
        self.feature_store = feature_store
        self.analytical = analytical
        self.online = online
        self.metrics = metrics or PredictionMetrics()
        self.diagnostics = diagnostics or AsyncPredictionDiagnosticRecorder(
            output_path=None, sample_rate=0
        )
        self.model_store = model_store

    async def start(self) -> None:
        if self.model_store is not None and self.online is not None:
            model = await _run_blocking(self.model_store.load)
            if model is not None:
                try:
                    self.online.install_model(model)
                except ValueError:
                    pass
        await self.feature_store.start()
        await self.diagnostics.start()
        if self.online is not None:
            await self.online.start()

    async def stop(self) -> None:
        if self.online is not None:
            await self.online.stop()
            if self.model_store is not None and self.online.model is not None:
                await _run_blocking(self.model_store.save, self.online.model)
        await self.diagnostics.stop()
        await self.feature_store.stop()

    def predict(
        self,
        request: RequestFeatures,
        candidates: tuple[WorkerState, ...],
        *,
        actual_worker_id: str,
    ) -> PredictionTicket | None:
        started = time.perf_counter_ns()
        try:
            features = self.feature_store.read_candidates(candidates)
            prediction = self.registry.predict_candidates(
                request, features, actual_worker_id=actual_worker_id
            )
        except Exception:
            self.metrics.observe_exception()
            return None
        elapsed_seconds = (time.perf_counter_ns() - started) / 1_000_000_000.0
        self.metrics.observe_prediction(
            prediction.actual_worker_prediction,
            total_decision_seconds=elapsed_seconds,
        )
        self.diagnostics.enqueue_nowait(
            {
                "record_type": "prediction",
                "timestamp_monotonic": time.monotonic(),
                "actual_worker": prediction.actual_worker_id,
                "predicted_best_worker": prediction.predicted_best_worker_id,
                "predicted_ttft_ms": prediction.actual_worker_prediction.predicted_ttft_ms,
                "predicted_e2e_ms": prediction.actual_worker_prediction.predicted_e2e_ms,
                "predicted_slo_probability": (
                    prediction.actual_worker_prediction.predicted_slo_probability
                ),
                "prediction_confidence": (
                    prediction.actual_worker_prediction.prediction_confidence
                ),
                "predictor_type": prediction.actual_worker_prediction.predictor_type,
                "fallback_reason": (
                    prediction.actual_worker_prediction.fallback_reason
                ),
                "agreement": prediction.agreement,
                "candidate_count": prediction.candidate_count,
                "decision_cost_us": prediction.decision_cost_us,
                "safe_request_class": request.safe_request_class,
            }
        )
        return PredictionTicket(prediction=prediction)

    def observe_completion(
        self,
        ticket: PredictionTicket | None,
        *,
        selected_worker_id: str,
        actual_ttft_ms: float | None,
        actual_e2e_ms: float,
        output_tokens: int,
        succeeded: bool,
    ) -> None:
        if (
            ticket is None
            or not succeeded
            or actual_ttft_ms is None
            or selected_worker_id != ticket.prediction.actual_worker_id
        ):
            return
        shadow = ticket.prediction
        result = shadow.actual_worker_prediction
        analytical = self.analytical.predict(
            shadow.request_features, shadow.actual_worker_features
        )
        sample = CompletedPredictionSample(
            completion_timestamp_monotonic=time.monotonic(),
            request=shadow.request_features,
            worker=shadow.actual_worker_features,
            analytical_ttft_ms=analytical.predicted_ttft_ms,
            analytical_e2e_ms=analytical.predicted_e2e_ms,
            actual_ttft_ms=actual_ttft_ms,
            actual_e2e_ms=actual_e2e_ms,
            predicted_ttft_ms=result.predicted_ttft_ms,
            predicted_e2e_ms=result.predicted_e2e_ms,
        )
        self.analytical.calibrator.add(
            predicted_ttft_ms=analytical.predicted_ttft_ms,
            actual_ttft_ms=actual_ttft_ms,
            predicted_e2e_ms=analytical.predicted_e2e_ms,
            actual_e2e_ms=actual_e2e_ms,
        )
        if self.online is not None:
            self.online.add_sample(sample)
            self.metrics.set_model_samples(
                self.online.predictor_type, self.online.sample_count
            )
        self.feature_store.record_completion(
            selected_worker_id,
            ttft_ms=actual_ttft_ms,
            e2e_ms=actual_e2e_ms,
            output_tokens=output_tokens,
        )
        self.metrics.observe_label(
            result,
            actual_ttft_ms=actual_ttft_ms,
            actual_e2e_ms=actual_e2e_ms,
            slo_ttft_ms=self.analytical.slo_ttft_ms,
            slo_e2e_ms=self.analytical.slo_e2e_ms,
        )
        self.diagnostics.enqueue_nowait(
            {
                "record_type": "selected_worker_label",
                "timestamp_monotonic": time.monotonic(),
                "worker_id": selected_worker_id,
                "predictor_type": result.predictor_type,
                "predicted_ttft_ms": result.predicted_ttft_ms,
                "actual_ttft_ms": actual_ttft_ms,
                "predicted_e2e_ms": result.predicted_e2e_ms,
                "actual_e2e_ms": actual_e2e_ms,
                "predicted_slo_probability": result.predicted_slo_probability,
                "actual_slo_met": (
                    actual_ttft_ms <= self.analytical.slo_ttft_ms
                    and actual_e2e_ms <= self.analytical.slo_e2e_ms
                ),
                "agreement": shadow.agreement,
                "candidate_count": shadow.candidate_count,
                "safe_request_class": shadow.request_features.safe_request_class,
            }
        )

    def status(self) -> dict[str, object]:
        return {
            "enabled": True,
            "mode": "shadow",
            "actual_routing_unchanged": True,
            "predictor_mode": self.registry.mode,
            "online_samples": self.online.sample_count if self.online else 0,
            "online_model_version": (
                self.online.model.model_version
                if self.online and self.online.model
                else None
            ),
            "diagnostics": self.diagnostics.snapshot(),
            "model_load_error": (
                self.model_store.last_load_error if self.model_store else None
            ),
        }


async def _run_blocking(function: object, *args: object) -> object:
    executor = ThreadPoolExecutor(
        max_workers=1, thread_name_prefix="servelab-predictor-io"
    )
    try:
        future = executor.submit(function, *args)  # type: ignore[arg-type]
        while not future.done():
            await asyncio.sleep(0.001)
        return future.result()
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
