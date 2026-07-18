from __future__ import annotations

import argparse
import gzip
import json
import math
import time
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable

from benchmark.metrics import percentile
from servelab.predictor.analytical import (
    AnalyticalLatencyPredictor,
    AnalyticalModel,
)
from servelab.predictor.calibration import (
    ResidualCalibrator,
    brier_score,
    classification_metrics,
    expected_calibration_error,
)
from servelab.predictor.features import RequestFeatureBuilder
from servelab.predictor.online_linear import (
    OnlineLinearPredictor,
    chronological_split,
    fit_online_model,
)
from servelab.predictor.registry import PredictorRegistry
from servelab.predictor.security import normalize_safe_class
from servelab.predictor.types import (
    CompletedPredictionSample,
    PredictionResult,
    RequestFeatures,
    WorkerFeatures,
)


SLO_TTFT_MS = 750.0
SLO_E2E_MS = 2_500.0


@dataclass(frozen=True, slots=True)
class ReplayObservation:
    sequence: int
    workload_class: str
    request: RequestFeatures
    worker: WorkerFeatures
    actual_ttft_ms: float
    actual_e2e_ms: float


@dataclass(slots=True)
class _EWMAState:
    ttft_ms: float | None = None
    tpot_ms: float | None = None
    e2e_ms: float | None = None

    def update(
        self, *, ttft_ms: float, e2e_ms: float, output_tokens: int
    ) -> None:
        self.ttft_ms = _ewma(self.ttft_ms, ttft_ms)
        self.e2e_ms = _ewma(self.e2e_ms, e2e_ms)
        if output_tokens > 1:
            self.tpot_ms = _ewma(
                self.tpot_ms,
                max(0.0, e2e_ms - ttft_ms) / (output_tokens - 1),
            )


@dataclass(frozen=True, slots=True)
class _Prediction:
    ttft_ms: float
    e2e_ms: float
    slo_probability: float


def load_valid_observations(results_root: str | Path) -> tuple[ReplayObservation, ...]:
    root = Path(results_root)
    observations: list[ReplayObservation] = []
    sequence = 0
    builder = RequestFeatureBuilder()
    for request_path in sorted(root.glob("*/requests.jsonl.gz")):
        summary_path = request_path.parent / "summary.json"
        if not summary_path.is_file():
            continue
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        if _validity_status(summary) != "VALID":
            continue
        rows = []
        try:
            with gzip.open(request_path, "rt", encoding="utf-8") as handle:
                for line in handle:
                    payload = json.loads(line)
                    if not _eligible_record(payload):
                        continue
                    rows.append(
                        {
                            "completion": float(payload["end_time"]),
                            "workload": normalize_safe_class(
                                str(payload.get("workload") or "unknown").replace(
                                    ":", "_"
                                )
                            ),
                            "input_tokens": int(payload["input_tokens"]),
                            "output_tokens": int(
                                payload["expected_output_tokens"]
                            ),
                            "actual_output_tokens": int(
                                payload.get("actual_output_tokens") or 0
                            ),
                            "ttft_ms": float(payload["ttft"]) * 1_000.0,
                            "e2e_ms": float(payload["e2e"]) * 1_000.0,
                            "worker_id": normalize_safe_class(
                                payload.get("worker_id"), default="unknown-worker"
                            ),
                            "active": max(
                                0,
                                int(
                                    payload.get(
                                        "worker_active_at_selection", 0
                                    )
                                    or 0
                                ),
                            ),
                        }
                    )
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            continue
        histories: dict[str, _EWMAState] = defaultdict(_EWMAState)
        for row in sorted(rows, key=lambda item: item["completion"]):
            history = histories[row["worker_id"]]
            request = builder.build(
                input_tokens=row["input_tokens"],
                requested_output_tokens=row["output_tokens"],
                stream=True,
                workload_class=row["workload"],
                prefix_features_healthy=False,
                request_context_available=True,
                now=float(sequence),
            )
            worker = WorkerFeatures(
                worker_id=row["worker_id"],
                active_requests=row["active"],
                average_active_requests_recent=float(row["active"]),
                waiting_requests=0,
                recent_completed_rps=None,
                recent_prefill_tokens_per_second=None,
                recent_decode_tokens_per_second=(
                    1_000.0 / history.tpot_ms
                    if history.tpot_ms and history.tpot_ms > 0
                    else None
                ),
                recent_ttft_ewma_ms=history.ttft_ms,
                recent_tpot_ewma_ms=history.tpot_ms,
                recent_e2e_ewma_ms=history.e2e_ms,
                recent_error_rate=0.0,
                recent_timeout_rate=0.0,
                circuit_state="CLOSED",
                event_source_health=None,
                exact_prefix_confidence=0.0,
                gpu_utilization_ratio=None,
                gpu_memory_utilization_ratio=None,
                feature_timestamp_monotonic=float(sequence),
                feature_age_ms=0.0,
            )
            observations.append(
                ReplayObservation(
                    sequence=sequence,
                    workload_class=row["workload"],
                    request=request,
                    worker=worker,
                    actual_ttft_ms=row["ttft_ms"],
                    actual_e2e_ms=row["e2e_ms"],
                )
            )
            history.update(
                ttft_ms=row["ttft_ms"],
                e2e_ms=row["e2e_ms"],
                output_tokens=row["actual_output_tokens"],
            )
            sequence += 1
    return tuple(observations)


def run_offline_replay(
    observations: tuple[ReplayObservation, ...],
    *,
    cost_model_path: str | Path,
) -> dict[str, Any]:
    if len(observations) < 100:
        raise ValueError("offline replay requires at least 100 observations")
    train, validation, holdout = chronological_split(observations)
    cost_model = AnalyticalModel.from_kv_artifact(cost_model_path)
    analytical = AnalyticalLatencyPredictor(
        cost_model,
        slo_ttft_ms=SLO_TTFT_MS,
        slo_e2e_ms=SLO_E2E_MS,
    )
    training_samples = tuple(
        _completed_sample(observation, analytical)
        for observation in train
    )
    direct_model = fit_online_model(
        training_samples, mode="direct", l2_regularization=1.0
    )
    residual_model = fit_online_model(
        training_samples, mode="residual", l2_regularization=1.0
    )
    direct = OnlineLinearPredictor(
        mode="direct",
        window_size=max(100, len(train)),
        min_samples=1,
        slo_ttft_ms=SLO_TTFT_MS,
        slo_e2e_ms=SLO_E2E_MS,
    )
    residual = OnlineLinearPredictor(
        mode="residual",
        window_size=max(100, len(train)),
        min_samples=1,
        slo_ttft_ms=SLO_TTFT_MS,
        slo_e2e_ms=SLO_E2E_MS,
    )
    direct.install_model(direct_model)
    residual.install_model(residual_model)
    calibrators = {
        name: ResidualCalibrator(max_samples=max(100, len(train)))
        for name in ("naive_ewma", "analytical", "online_linear", "hybrid")
    }
    for observation in train:
        predictions = _predict_all(
            observation,
            analytical=analytical,
            direct=direct,
            residual=residual,
            calibrators=None,
        )
        for name, prediction in predictions.items():
            calibrators[name].add(
                predicted_ttft_ms=prediction.ttft_ms,
                actual_ttft_ms=observation.actual_ttft_ms,
                predicted_e2e_ms=prediction.e2e_ms,
                actual_e2e_ms=observation.actual_e2e_ms,
            )
    validation_results = _evaluate_partition(
        validation,
        analytical=analytical,
        direct=direct,
        residual=residual,
        calibrators=calibrators,
    )
    holdout_results = _evaluate_partition(
        holdout,
        analytical=analytical,
        direct=direct,
        residual=residual,
        calibrators=calibrators,
    )
    naive = holdout_results["predictors"]["naive_ewma"]
    hybrid = holdout_results["predictors"]["hybrid"]
    improvements = {
        "ttft_mae_percent": _improvement(
            naive["ttft"]["mae_ms"], hybrid["ttft"]["mae_ms"]
        ),
        "ttft_p90_absolute_error_percent": _improvement(
            naive["ttft"]["p90_absolute_error_ms"],
            hybrid["ttft"]["p90_absolute_error_ms"],
        ),
        "e2e_mae_percent": _improvement(
            naive["e2e"]["mae_ms"], hybrid["e2e"]["mae_ms"]
        ),
    }
    gate = {
        "ttft_quality": (
            improvements["ttft_mae_percent"] >= 15.0
            or improvements["ttft_p90_absolute_error_percent"] >= 15.0
        ),
        "e2e_quality": improvements["e2e_mae_percent"] >= 10.0,
        "slo_f1": hybrid["slo"]["f1"] >= 0.85,
        "false_accept_rate_reasonable": (
            hybrid["slo"]["false_accept_rate"] <= 0.20
        ),
    }
    gate["status"] = "PASS" if all(gate.values()) else "FAIL"
    return {
        "schema_version": "servelab-predictor-offline-replay-v1",
        "split": {
            "method": "chronological_60_20_20",
            "shuffled": False,
            "train_samples": len(train),
            "validation_samples": len(validation),
            "holdout_samples": len(holdout),
        },
        "slo_thresholds_ms": {
            "ttft": SLO_TTFT_MS,
            "e2e": SLO_E2E_MS,
        },
        "model": {
            "direct_sample_count": direct_model.sample_count,
            "residual_sample_count": residual_model.sample_count,
            "feature_version": direct_model.feature_version,
            "cost_model_version": cost_model.model_version,
        },
        "validation": validation_results,
        "holdout": holdout_results,
        "holdout_hybrid_improvement_vs_naive_percent": improvements,
        "holdout_cpu_decision_overhead_us": _decision_overhead(
            holdout,
            analytical=analytical,
            residual=residual,
        ),
        "offline_quality_gate": gate,
        "privacy": {
            "contains_prompt": False,
            "contains_token_ids": False,
            "contains_request_or_session_ids": False,
            "contains_hashes_or_salts": False,
        },
    }


def _evaluate_partition(
    observations: Iterable[ReplayObservation],
    *,
    analytical: AnalyticalLatencyPredictor,
    direct: OnlineLinearPredictor,
    residual: OnlineLinearPredictor,
    calibrators: dict[str, ResidualCalibrator],
) -> dict[str, Any]:
    observations = tuple(observations)
    grouped: dict[str, list[tuple[ReplayObservation, _Prediction]]] = defaultdict(list)
    workload_grouped: dict[
        str, dict[str, list[tuple[ReplayObservation, _Prediction]]]
    ] = defaultdict(lambda: defaultdict(list))
    for observation in observations:
        predictions = _predict_all(
            observation,
            analytical=analytical,
            direct=direct,
            residual=residual,
            calibrators=calibrators,
        )
        for name, prediction in predictions.items():
            pair = (observation, prediction)
            grouped[name].append(pair)
            workload_grouped[observation.workload_class][name].append(pair)
    return {
        "sample_count": len(observations),
        "coverage": {
            "prediction_rate": 1.0 if observations else 0.0,
            "cold_start_feature_rate": (
                sum(
                    observation.worker.recent_ttft_ewma_ms is None
                    for observation in observations
                )
                / len(observations)
                if observations
                else 0.0
            ),
            "stale_feature_rate": (
                sum(
                    observation.worker.feature_age_ms > 1_500.0
                    for observation in observations
                )
                / len(observations)
                if observations
                else 0.0
            ),
        },
        "predictors": {
            name: _prediction_metrics(values) for name, values in grouped.items()
        },
        "workload_breakdown": {
            workload: {
                name: _prediction_metrics(values)
                for name, values in predictors.items()
            }
            for workload, predictors in sorted(workload_grouped.items())
        },
    }


def _predict_all(
    observation: ReplayObservation,
    *,
    analytical: AnalyticalLatencyPredictor,
    direct: OnlineLinearPredictor,
    residual: OnlineLinearPredictor,
    calibrators: dict[str, ResidualCalibrator] | None,
) -> dict[str, _Prediction]:
    request = observation.request
    worker = observation.worker
    analytical_result = analytical.predict(request, worker)
    direct_result = direct.predict(request, worker, analytical_result)
    residual_result = residual.predict(request, worker, analytical_result)
    naive_ttft = worker.recent_ttft_ewma_ms or 100.0
    naive_e2e = worker.recent_e2e_ewma_ms or max(
        naive_ttft,
        naive_ttft
        + (worker.recent_tpot_ewma_ms or 25.0)
        * max(0, request.requested_output_tokens - 1),
    )
    points = {
        "naive_ewma": (naive_ttft, naive_e2e),
        "analytical": (
            analytical_result.predicted_ttft_ms,
            analytical_result.predicted_e2e_ms,
        ),
        "online_linear": (
            direct_result.predicted_ttft_ms,
            direct_result.predicted_e2e_ms,
        ),
        "hybrid": (
            residual_result.predicted_ttft_ms,
            residual_result.predicted_e2e_ms,
        ),
    }
    predictions = {}
    for name, (ttft_ms, e2e_ms) in points.items():
        probability = (
            calibrators[name].probability(
                predicted_ttft_ms=ttft_ms,
                predicted_e2e_ms=e2e_ms,
                slo_ttft_ms=SLO_TTFT_MS,
                slo_e2e_ms=SLO_E2E_MS,
            )
            if calibrators is not None
            else 0.5
        )
        predictions[name] = _Prediction(
            ttft_ms=max(0.0, ttft_ms),
            e2e_ms=max(ttft_ms, e2e_ms),
            slo_probability=probability,
        )
    return predictions


def _completed_sample(
    observation: ReplayObservation,
    analytical: AnalyticalLatencyPredictor,
) -> CompletedPredictionSample:
    prediction = analytical.predict(observation.request, observation.worker)
    return CompletedPredictionSample(
        completion_timestamp_monotonic=float(observation.sequence) + 0.5,
        request=observation.request,
        worker=observation.worker,
        analytical_ttft_ms=prediction.predicted_ttft_ms,
        analytical_e2e_ms=prediction.predicted_e2e_ms,
        actual_ttft_ms=observation.actual_ttft_ms,
        actual_e2e_ms=observation.actual_e2e_ms,
        predicted_ttft_ms=prediction.predicted_ttft_ms,
        predicted_e2e_ms=prediction.predicted_e2e_ms,
    )


def _prediction_metrics(
    pairs: list[tuple[ReplayObservation, _Prediction]],
) -> dict[str, Any]:
    ttft_actual = [observation.actual_ttft_ms for observation, _ in pairs]
    e2e_actual = [observation.actual_e2e_ms for observation, _ in pairs]
    ttft_predictions = [prediction.ttft_ms for _, prediction in pairs]
    e2e_predictions = [prediction.e2e_ms for _, prediction in pairs]
    probabilities = [prediction.slo_probability for _, prediction in pairs]
    outcomes = [
        observation.actual_ttft_ms <= SLO_TTFT_MS
        and observation.actual_e2e_ms <= SLO_E2E_MS
        for observation, _ in pairs
    ]
    classification = classification_metrics(probabilities, outcomes)
    return {
        "sample_count": len(pairs),
        "ttft": _regression_metrics(ttft_actual, ttft_predictions),
        "e2e": _regression_metrics(e2e_actual, e2e_predictions),
        "slo": {
            "brier_score": brier_score(probabilities, outcomes),
            "calibration_error": expected_calibration_error(
                probabilities, outcomes
            ),
            "precision": classification.precision,
            "recall": classification.recall,
            "f1": classification.f1,
            "false_accept_rate": classification.false_accept_rate,
            "false_reject_rate": classification.false_reject_rate,
            "actual_attainment": sum(outcomes) / len(outcomes) if outcomes else 0,
            "actual_slo_miss_count": sum(not outcome for outcome in outcomes),
        },
    }


def _decision_overhead(
    observations: Iterable[ReplayObservation],
    *,
    analytical: AnalyticalLatencyPredictor,
    residual: OnlineLinearPredictor,
) -> dict[str, float | int | None]:
    registry = PredictorRegistry(analytical, residual, mode="hybrid")
    values = []
    for observation in observations:
        peer = replace(
            observation.worker,
            worker_id=f"{observation.worker.worker_id}-peer",
            active_requests=observation.worker.active_requests + 1,
        )
        started = time.perf_counter_ns()
        registry.predict_candidates(
            observation.request,
            (observation.worker, peer),
            actual_worker_id=observation.worker.worker_id,
        )
        values.append((time.perf_counter_ns() - started) / 1_000.0)
    return {
        "count": len(values),
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "p99": percentile(values, 99),
        "unit": "microseconds",
    }


def _regression_metrics(
    actual: list[float], predicted: list[float]
) -> dict[str, float | int | None]:
    absolute_errors = [
        abs(observed - estimate)
        for observed, estimate in zip(actual, predicted, strict=True)
    ]
    squared_errors = [
        (observed - estimate) ** 2
        for observed, estimate in zip(actual, predicted, strict=True)
    ]
    reasonable = [
        abs(observed - estimate) / observed
        for observed, estimate in zip(actual, predicted, strict=True)
        if observed >= 1.0
    ]
    mean_actual = sum(actual) / len(actual) if actual else 0.0
    total_variance = sum((value - mean_actual) ** 2 for value in actual)
    return {
        "count": len(actual),
        "mae_ms": (
            sum(absolute_errors) / len(absolute_errors)
            if absolute_errors
            else None
        ),
        "p90_absolute_error_ms": percentile(absolute_errors, 90),
        "mape": sum(reasonable) / len(reasonable) if reasonable else None,
        "r_squared": (
            1.0 - sum(squared_errors) / total_variance
            if total_variance > 0
            else None
        ),
    }


def _validity_status(summary: dict[str, Any]) -> str | None:
    validity = summary.get("validity")
    return validity.get("status") if isinstance(validity, dict) else None


def _eligible_record(payload: dict[str, Any]) -> bool:
    return (
        payload.get("successful") is True
        and payload.get("stream") is True
        and payload.get("ttft") is not None
        and payload.get("e2e") is not None
        and payload.get("end_time") is not None
        and isinstance(payload.get("input_tokens"), int)
        and isinstance(payload.get("expected_output_tokens"), int)
        and payload.get("input_tokens", 0) >= 0
        and payload.get("expected_output_tokens", 0) >= 0
    )


def _ewma(current: float | None, value: float, alpha: float = 0.2) -> float:
    return value if current is None else alpha * value + (1.0 - alpha) * current


def _improvement(baseline: float, candidate: float) -> float:
    return (baseline - candidate) / baseline * 100.0 if baseline > 0 else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chronological, privacy-safe predictor replay."
    )
    parser.add_argument(
        "--results-root", default="benchmark/results", type=Path
    )
    parser.add_argument(
        "--cost-model",
        default=Path("configs/prefix/kv_cost_model_4co.json"),
        type=Path,
    )
    parser.add_argument(
        "--output",
        default=Path("benchmark/examples/predictor_offline_summary.json"),
        type=Path,
    )
    args = parser.parse_args()
    observations = load_valid_observations(args.results_root)
    summary = run_offline_replay(
        observations, cost_model_path=args.cost_model
    )
    no_shared = tuple(
        observation
        for observation in observations
        if observation.workload_class == "no_shared_prefix"
    )
    if len(no_shared) >= 100:
        sensitivity = run_offline_replay(
            no_shared, cost_model_path=args.cost_model
        )
        summary["environment_consistent_no_shared_sensitivity"] = {
            "split": sensitivity["split"],
            "holdout": sensitivity["holdout"],
            "holdout_hybrid_improvement_vs_naive_percent": sensitivity[
                "holdout_hybrid_improvement_vs_naive_percent"
            ],
            "offline_quality_gate": sensitivity["offline_quality_gate"],
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(args.output)
    print(
        json.dumps(
            {
                "samples": len(observations),
                "split": summary["split"],
                "gate": summary["offline_quality_gate"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
