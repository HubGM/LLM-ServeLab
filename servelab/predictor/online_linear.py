from __future__ import annotations

import asyncio
import math
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Literal, Sequence, TypeVar

from servelab.predictor.calibration import ResidualCalibrator
from servelab.predictor.types import (
    FEATURE_SCHEMA_VERSION,
    MODEL_SCHEMA_VERSION,
    CompletedPredictionSample,
    PredictionResult,
    RequestFeatures,
    WorkerFeatures,
)


OnlineMode = Literal["direct", "residual"]
FEATURE_NAMES = (
    "log1p_input_tokens",
    "input_tokens",
    "requested_output_tokens",
    "uncached_input_tokens",
    "stream",
    "active_requests",
    "active_requests_squared",
    "active_uncached_tokens",
    "active_requested_output_tokens",
    "active_bucket_idle",
    "active_bucket_1_4",
    "active_bucket_5_8",
    "active_bucket_9_12",
    "active_bucket_13_16",
    "active_bucket_17_plus",
    "waiting_requests",
    "recent_ttft_ewma_ms",
    "recent_tpot_ewma_ms",
    "recent_e2e_ewma_ms",
    "active_recent_e2e_ewma_ms",
    "recent_prefill_tps",
    "recent_decode_tps",
    "gpu_utilization_ratio",
    "gpu_memory_utilization_ratio",
    "feature_age_ms",
    "analytical_ttft_ms",
    "analytical_e2e_ms",
    "workload_no_shared_prefix",
    "workload_shared_prefix",
    "workload_mixed",
    "workload_multi_turn",
    "workload_synthetic",
)
TARGET_FEATURE_NAMES = frozenset(
    {"actual_ttft_ms", "actual_e2e_ms", "completion_timestamp_monotonic"}
)


@dataclass(frozen=True, slots=True)
class LinearTargetModel:
    intercept: float
    coefficients: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class OnlineModel:
    schema_version: str
    feature_version: str
    model_version: str
    mode: OnlineMode
    feature_names: tuple[str, ...]
    means: tuple[float, ...]
    scales: tuple[float, ...]
    ttft: LinearTargetModel
    e2e: LinearTargetModel
    sample_count: int
    training_start_monotonic: float
    training_end_monotonic: float
    valid_feature_min: tuple[float, ...]
    valid_feature_max: tuple[float, ...]
    ttft_mae_ms: float
    e2e_mae_ms: float
    ttft_p90_error_ms: float
    e2e_p90_error_ms: float

    def predict(self, values: Sequence[float]) -> tuple[float, float]:
        if len(values) != len(self.feature_names):
            raise ValueError("online predictor feature width mismatch")
        scaled = tuple(
            (float(value) - mean) / scale
            for value, mean, scale in zip(values, self.means, self.scales, strict=True)
        )
        ttft = self.ttft.intercept + _dot(self.ttft.coefficients, scaled)
        e2e = self.e2e.intercept + _dot(self.e2e.coefficients, scaled)
        return ttft, e2e

    def in_range(self, values: Sequence[float]) -> bool:
        return all(
            lower <= value <= upper
            for value, lower, upper in zip(
                values,
                self.valid_feature_min,
                self.valid_feature_max,
                strict=True,
            )
        )


class OnlineLinearPredictor:
    predictor_type = "online_linear"

    def __init__(
        self,
        *,
        mode: OnlineMode = "residual",
        window_size: int = 4096,
        min_samples: int = 64,
        l2_regularization: float = 1.0,
        refit_interval_seconds: float = 5.0,
        slo_ttft_ms: float,
        slo_e2e_ms: float,
        feature_stale_after_ms: float = 1_500.0,
        calibrator: ResidualCalibrator | None = None,
    ) -> None:
        if mode not in {"direct", "residual"}:
            raise ValueError("online predictor mode must be direct or residual")
        if window_size <= 0 or min_samples <= 0 or min_samples > window_size:
            raise ValueError("invalid online predictor sample window")
        if l2_regularization < 0 or refit_interval_seconds <= 0:
            raise ValueError("invalid online predictor fit settings")
        self.mode = mode
        self.window_size = window_size
        self.min_samples = min_samples
        self.l2_regularization = l2_regularization
        self.refit_interval_seconds = refit_interval_seconds
        self.slo_ttft_ms = slo_ttft_ms
        self.slo_e2e_ms = slo_e2e_ms
        self.feature_stale_after_ms = feature_stale_after_ms
        self.calibrator = calibrator or ResidualCalibrator(max_samples=window_size)
        self._samples: deque[CompletedPredictionSample] = deque(maxlen=window_size)
        self._model: OnlineModel | None = None
        self._task: asyncio.Task[None] | None = None
        self._stopping = asyncio.Event()
        self.fit_count = 0
        self.fit_errors = 0

    @property
    def model(self) -> OnlineModel | None:
        return self._model

    @property
    def sample_count(self) -> int:
        return len(self._samples)

    def install_model(self, model: OnlineModel) -> None:
        if model.schema_version != MODEL_SCHEMA_VERSION:
            raise ValueError("incompatible online model schema")
        if model.feature_version != FEATURE_SCHEMA_VERSION:
            raise ValueError("incompatible online feature schema")
        if model.feature_names != FEATURE_NAMES:
            raise ValueError("incompatible online feature order")
        self._model = model

    def add_sample(self, sample: CompletedPredictionSample) -> None:
        self._samples.append(sample)
        self.calibrator.add(
            predicted_ttft_ms=sample.predicted_ttft_ms,
            actual_ttft_ms=sample.actual_ttft_ms,
            predicted_e2e_ms=sample.predicted_e2e_ms,
            actual_e2e_ms=sample.actual_e2e_ms,
        )

    async def start(self) -> None:
        if self._task is not None:
            return
        self._stopping.clear()
        self._task = asyncio.create_task(
            self._fit_loop(), name="predictor-online-linear-fit"
        )

    async def stop(self) -> None:
        if self._task is None:
            return
        self._stopping.set()
        await self._task
        self._task = None
        if len(self._samples) >= self.min_samples:
            await self.fit_now()

    async def fit_now(self) -> OnlineModel | None:
        snapshot = tuple(self._samples)
        if len(snapshot) < self.min_samples:
            return None
        try:
            executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="servelab-predictor-fit"
            )
            try:
                future = executor.submit(
                    fit_online_model,
                    snapshot,
                    mode=self.mode,
                    l2_regularization=self.l2_regularization,
                )
                while not future.done():
                    await asyncio.sleep(0.001)
                model = future.result()
            finally:
                executor.shutdown(wait=True, cancel_futures=True)
        except Exception:
            self.fit_errors += 1
            return None
        self._model = model
        self.fit_count += 1
        return model

    def predict(
        self,
        request: RequestFeatures,
        worker: WorkerFeatures,
        analytical: PredictionResult,
    ) -> PredictionResult:
        started = time.perf_counter_ns()
        model = self._model
        if model is None:
            return PredictionResult(
                worker_id=worker.worker_id,
                predicted_ttft_ms=analytical.predicted_ttft_ms,
                predicted_e2e_ms=analytical.predicted_e2e_ms,
                predicted_slo_probability=analytical.predicted_slo_probability,
                prediction_confidence=analytical.prediction_confidence,
                predictor_type=analytical.predictor_type,
                predictor_version=analytical.predictor_version,
                feature_version=analytical.feature_version,
                fallback_reason="online_cold_start",
                decision_cost_us=(time.perf_counter_ns() - started) / 1_000,
            )
        values = feature_vector(request, worker, analytical)
        predicted_ttft, predicted_e2e = model.predict(values)
        if model.mode == "residual":
            predicted_ttft += analytical.predicted_ttft_ms
            predicted_e2e += analytical.predicted_e2e_ms
        predicted_ttft = max(0.0, predicted_ttft)
        predicted_e2e = max(predicted_ttft, predicted_e2e)
        fallback_reason = None
        confidence = "HIGH"
        if worker.feature_age_ms > self.feature_stale_after_ms:
            confidence = "LOW"
            fallback_reason = "worker_features_stale"
        elif not model.in_range(values):
            confidence = "MEDIUM"
            fallback_reason = "online_features_out_of_range"
        probability = self.calibrator.probability(
            predicted_ttft_ms=predicted_ttft,
            predicted_e2e_ms=predicted_e2e,
            slo_ttft_ms=self.slo_ttft_ms,
            slo_e2e_ms=self.slo_e2e_ms,
        )
        return PredictionResult(
            worker_id=worker.worker_id,
            predicted_ttft_ms=predicted_ttft,
            predicted_e2e_ms=predicted_e2e,
            predicted_slo_probability=probability,
            prediction_confidence=confidence,
            predictor_type=self.predictor_type,
            predictor_version=model.model_version,
            feature_version=model.feature_version,
            fallback_reason=fallback_reason,
            decision_cost_us=(time.perf_counter_ns() - started) / 1_000,
        )

    async def _fit_loop(self) -> None:
        while not self._stopping.is_set():
            try:
                await asyncio.wait_for(
                    self._stopping.wait(), timeout=self.refit_interval_seconds
                )
            except asyncio.TimeoutError:
                await self.fit_now()


T = TypeVar("T")


def chronological_split(
    samples: Sequence[T],
    *,
    train_fraction: float = 0.6,
    validation_fraction: float = 0.2,
) -> tuple[tuple[T, ...], tuple[T, ...], tuple[T, ...]]:
    if not 0 < train_fraction < 1 or not 0 <= validation_fraction < 1:
        raise ValueError("invalid chronological split fractions")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("chronological split must leave a holdout")
    train_end = int(len(samples) * train_fraction)
    validation_end = train_end + int(len(samples) * validation_fraction)
    return (
        tuple(samples[:train_end]),
        tuple(samples[train_end:validation_end]),
        tuple(samples[validation_end:]),
    )


def feature_vector(
    request: RequestFeatures,
    worker: WorkerFeatures,
    analytical: PredictionResult,
) -> tuple[float, ...]:
    active = float(worker.active_requests)
    e2e_ewma = float(worker.recent_e2e_ewma_ms or 0.0)
    workload = request.workload_class or "unknown"
    return (
        math.log1p(request.input_tokens),
        float(request.input_tokens),
        float(request.requested_output_tokens),
        float(request.uncached_input_tokens),
        1.0 if request.stream else 0.0,
        active,
        active * active,
        active * request.uncached_input_tokens,
        active * request.requested_output_tokens,
        1.0 if active == 0 else 0.0,
        1.0 if 1 <= active <= 4 else 0.0,
        1.0 if 5 <= active <= 8 else 0.0,
        1.0 if 9 <= active <= 12 else 0.0,
        1.0 if 13 <= active <= 16 else 0.0,
        1.0 if active >= 17 else 0.0,
        float(worker.waiting_requests or 0),
        float(worker.recent_ttft_ewma_ms or 0.0),
        float(worker.recent_tpot_ewma_ms or 0.0),
        e2e_ewma,
        active * e2e_ewma,
        float(worker.recent_prefill_tokens_per_second or 0.0),
        float(worker.recent_decode_tokens_per_second or 0.0),
        float(worker.gpu_utilization_ratio or 0.0),
        float(worker.gpu_memory_utilization_ratio or 0.0),
        float(worker.feature_age_ms),
        float(analytical.predicted_ttft_ms),
        float(analytical.predicted_e2e_ms),
        1.0 if workload == "no_shared_prefix" else 0.0,
        1.0 if workload == "shared_prefix" else 0.0,
        1.0 if workload.startswith("mixed") else 0.0,
        1.0 if workload == "multi_turn" else 0.0,
        1.0 if workload == "synthetic" else 0.0,
    )


def fit_online_model(
    samples: Sequence[CompletedPredictionSample],
    *,
    mode: OnlineMode,
    l2_regularization: float,
) -> OnlineModel:
    if not samples:
        raise ValueError("online fit requires samples")
    ordered = sorted(samples, key=lambda sample: sample.completion_timestamp_monotonic)
    rows = []
    ttft_targets = []
    e2e_targets = []
    for sample in ordered:
        analytical = PredictionResult(
            worker_id=sample.worker.worker_id,
            predicted_ttft_ms=sample.analytical_ttft_ms,
            predicted_e2e_ms=sample.analytical_e2e_ms,
            predicted_slo_probability=0.5,
            prediction_confidence="MEDIUM",
            predictor_type="analytical",
            predictor_version="offline-fit",
            feature_version=sample.request.feature_version,
            fallback_reason=None,
            decision_cost_us=0.0,
        )
        rows.append(feature_vector(sample.request, sample.worker, analytical))
        if mode == "residual":
            ttft_targets.append(sample.actual_ttft_ms - sample.analytical_ttft_ms)
            e2e_targets.append(sample.actual_e2e_ms - sample.analytical_e2e_ms)
        else:
            ttft_targets.append(sample.actual_ttft_ms)
            e2e_targets.append(sample.actual_e2e_ms)
    means, scales, normalized = _standardize(rows)
    ttft_model = _ridge_fit(normalized, ttft_targets, l2_regularization)
    e2e_model = _ridge_fit(normalized, e2e_targets, l2_regularization)
    ttft_predictions = []
    e2e_predictions = []
    for sample, row in zip(ordered, rows, strict=True):
        scaled = tuple(
            (value - mean) / scale
            for value, mean, scale in zip(row, means, scales, strict=True)
        )
        predicted_ttft = ttft_model.intercept + _dot(ttft_model.coefficients, scaled)
        predicted_e2e = e2e_model.intercept + _dot(e2e_model.coefficients, scaled)
        if mode == "residual":
            predicted_ttft += sample.analytical_ttft_ms
            predicted_e2e += sample.analytical_e2e_ms
        ttft_predictions.append(predicted_ttft)
        e2e_predictions.append(predicted_e2e)
    ttft_errors = [
        abs(predicted - sample.actual_ttft_ms)
        for predicted, sample in zip(ttft_predictions, ordered, strict=True)
    ]
    e2e_errors = [
        abs(predicted - sample.actual_e2e_ms)
        for predicted, sample in zip(e2e_predictions, ordered, strict=True)
    ]
    timestamp = time.time_ns()
    return OnlineModel(
        schema_version=MODEL_SCHEMA_VERSION,
        feature_version=FEATURE_SCHEMA_VERSION,
        model_version=f"online-linear-{mode}-{timestamp}",
        mode=mode,
        feature_names=FEATURE_NAMES,
        means=means,
        scales=scales,
        ttft=ttft_model,
        e2e=e2e_model,
        sample_count=len(ordered),
        training_start_monotonic=ordered[0].completion_timestamp_monotonic,
        training_end_monotonic=ordered[-1].completion_timestamp_monotonic,
        valid_feature_min=tuple(min(row[index] for row in rows) for index in range(len(FEATURE_NAMES))),
        valid_feature_max=tuple(max(row[index] for row in rows) for index in range(len(FEATURE_NAMES))),
        ttft_mae_ms=sum(ttft_errors) / len(ttft_errors),
        e2e_mae_ms=sum(e2e_errors) / len(e2e_errors),
        ttft_p90_error_ms=_percentile(ttft_errors, 90),
        e2e_p90_error_ms=_percentile(e2e_errors, 90),
    )


def _standardize(
    rows: Sequence[Sequence[float]],
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[tuple[float, ...], ...]]:
    width = len(rows[0])
    means = tuple(sum(row[index] for row in rows) / len(rows) for index in range(width))
    scales = []
    for index, mean in enumerate(means):
        variance = sum((row[index] - mean) ** 2 for row in rows) / len(rows)
        scales.append(max(math.sqrt(variance), 1e-9))
    typed_scales = tuple(scales)
    normalized = tuple(
        tuple(
            (value - mean) / scale
            for value, mean, scale in zip(row, means, typed_scales, strict=True)
        )
        for row in rows
    )
    return means, typed_scales, normalized


def _ridge_fit(
    rows: Sequence[Sequence[float]],
    targets: Sequence[float],
    regularization: float,
) -> LinearTargetModel:
    weights = [1.0] * len(rows)
    model = _weighted_ridge_fit(rows, targets, weights, regularization)
    for _ in range(4):
        residuals = [
            target
            - (
                model.intercept
                + _dot(model.coefficients, row)
            )
            for row, target in zip(rows, targets, strict=True)
        ]
        center = _median(residuals)
        absolute_deviations = [
            abs(residual - center) for residual in residuals
        ]
        robust_scale = max(1e-6, 1.4826 * _median(absolute_deviations))
        huber_delta = 1.345 * robust_scale
        weights = [
            min(1.0, huber_delta / max(1e-12, abs(residual - center)))
            for residual in residuals
        ]
        model = _weighted_ridge_fit(
            rows, targets, weights, regularization
        )
    return model


def _weighted_ridge_fit(
    rows: Sequence[Sequence[float]],
    targets: Sequence[float],
    weights: Sequence[float],
    regularization: float,
) -> LinearTargetModel:
    width = len(rows[0])
    augmented = [(1.0, *row) for row in rows]
    matrix = [[0.0 for _ in range(width + 1)] for _ in range(width + 1)]
    vector = [0.0 for _ in range(width + 1)]
    for row, target, weight in zip(
        augmented, targets, weights, strict=True
    ):
        for left in range(width + 1):
            vector[left] += weight * row[left] * target
            for right in range(width + 1):
                matrix[left][right] += weight * row[left] * row[right]
    for index in range(1, width + 1):
        matrix[index][index] += regularization
    coefficients = _solve_linear_system(matrix, vector)
    return LinearTargetModel(
        intercept=coefficients[0],
        coefficients=tuple(coefficients[1:]),
    )


def _solve_linear_system(matrix: list[list[float]], vector: list[float]) -> list[float]:
    size = len(vector)
    augmented = [row[:] + [value] for row, value in zip(matrix, vector, strict=True)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot][column]) < 1e-12:
            augmented[pivot][column] = 1e-9
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        divisor = augmented[column][column]
        augmented[column] = [value / divisor for value in augmented[column]]
        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column]
            if factor == 0:
                continue
            augmented[row] = [
                value - factor * pivot_value
                for value, pivot_value in zip(
                    augmented[row], augmented[column], strict=True
                )
            ]
    return [augmented[index][-1] for index in range(size)]


def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


def _median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _percentile(values: Sequence[float], quantile: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * quantile / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction
