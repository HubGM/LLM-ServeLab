from __future__ import annotations

import bisect
import math
from collections import deque
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True, slots=True)
class ReliabilityBucket:
    lower: float
    upper: float
    count: int
    mean_probability: float | None
    observed_rate: float | None


@dataclass(frozen=True, slots=True)
class ClassificationMetrics:
    precision: float
    recall: float
    f1: float
    false_accept_rate: float
    false_reject_rate: float


class ResidualCalibrator:
    def __init__(self, *, max_samples: int = 4096) -> None:
        if max_samples <= 0:
            raise ValueError("max_samples must be positive")
        self._ttft: deque[float] = deque(maxlen=max_samples)
        self._e2e: deque[float] = deque(maxlen=max_samples)
        self._sorted_ttft: list[float] | None = None
        self._sorted_e2e: list[float] | None = None

    @property
    def sample_count(self) -> int:
        return min(len(self._ttft), len(self._e2e))

    def add(
        self,
        *,
        predicted_ttft_ms: float,
        actual_ttft_ms: float,
        predicted_e2e_ms: float,
        actual_e2e_ms: float,
    ) -> None:
        self._ttft.append(actual_ttft_ms - predicted_ttft_ms)
        self._e2e.append(actual_e2e_ms - predicted_e2e_ms)
        self._sorted_ttft = None
        self._sorted_e2e = None

    def probability(
        self,
        *,
        predicted_ttft_ms: float,
        predicted_e2e_ms: float,
        slo_ttft_ms: float,
        slo_e2e_ms: float,
    ) -> float:
        if not self._ttft or not self._e2e:
            ttft_margin = (slo_ttft_ms - predicted_ttft_ms) / max(
                1.0, slo_ttft_ms * 0.1
            )
            e2e_margin = (slo_e2e_ms - predicted_e2e_ms) / max(
                1.0, slo_e2e_ms * 0.1
            )
            return min(_logistic(ttft_margin), _logistic(e2e_margin))
        ttft_probability = _empirical_cdf_ordered(
            self._ordered("ttft"), slo_ttft_ms - predicted_ttft_ms
        )
        e2e_probability = _empirical_cdf_ordered(
            self._ordered("e2e"), slo_e2e_ms - predicted_e2e_ms
        )
        return min(ttft_probability, e2e_probability)

    def uncertainty_ms(self, target: str) -> float | None:
        ordered = self._ordered(target)
        if not ordered:
            return None
        absolute = sorted(abs(value) for value in ordered)
        return _percentile(absolute, 90)

    def _ordered(self, target: str) -> list[float]:
        if target == "ttft":
            if self._sorted_ttft is None:
                self._sorted_ttft = sorted(self._ttft)
            return self._sorted_ttft
        if target == "e2e":
            if self._sorted_e2e is None:
                self._sorted_e2e = sorted(self._e2e)
            return self._sorted_e2e
        raise ValueError("residual target must be ttft or e2e")


def brier_score(probabilities: Iterable[float], outcomes: Iterable[bool]) -> float:
    pairs = list(zip(probabilities, outcomes, strict=True))
    if not pairs:
        return 0.0
    return sum((float(probability) - int(outcome)) ** 2 for probability, outcome in pairs) / len(pairs)


def reliability_buckets(
    probabilities: Iterable[float],
    outcomes: Iterable[bool],
    *,
    bucket_count: int = 10,
) -> tuple[ReliabilityBucket, ...]:
    if bucket_count <= 0:
        raise ValueError("bucket_count must be positive")
    grouped: list[list[tuple[float, bool]]] = [[] for _ in range(bucket_count)]
    for probability, outcome in zip(probabilities, outcomes, strict=True):
        bounded = min(1.0, max(0.0, float(probability)))
        index = min(bucket_count - 1, int(bounded * bucket_count))
        grouped[index].append((bounded, bool(outcome)))
    result = []
    for index, values in enumerate(grouped):
        lower = index / bucket_count
        upper = (index + 1) / bucket_count
        result.append(
            ReliabilityBucket(
                lower=lower,
                upper=upper,
                count=len(values),
                mean_probability=(
                    sum(value[0] for value in values) / len(values)
                    if values
                    else None
                ),
                observed_rate=(
                    sum(value[1] for value in values) / len(values)
                    if values
                    else None
                ),
            )
        )
    return tuple(result)


def expected_calibration_error(
    probabilities: Iterable[float],
    outcomes: Iterable[bool],
    *,
    bucket_count: int = 10,
) -> float:
    buckets = reliability_buckets(
        probabilities, outcomes, bucket_count=bucket_count
    )
    total = sum(bucket.count for bucket in buckets)
    if total == 0:
        return 0.0
    return sum(
        bucket.count
        / total
        * abs(float(bucket.mean_probability) - float(bucket.observed_rate))
        for bucket in buckets
        if bucket.count
    )


def classification_metrics(
    probabilities: Iterable[float],
    outcomes: Iterable[bool],
    *,
    threshold: float = 0.5,
) -> ClassificationMetrics:
    pairs = list(zip(probabilities, outcomes, strict=True))
    tp = sum(probability >= threshold and outcome for probability, outcome in pairs)
    fp = sum(probability >= threshold and not outcome for probability, outcome in pairs)
    fn = sum(probability < threshold and outcome for probability, outcome in pairs)
    tn = sum(probability < threshold and not outcome for probability, outcome in pairs)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return ClassificationMetrics(
        precision=precision,
        recall=recall,
        f1=f1,
        false_accept_rate=fp / (fp + tn) if fp + tn else 0.0,
        false_reject_rate=fn / (fn + tp) if fn + tp else 0.0,
    )


def _empirical_cdf_ordered(ordered: list[float], threshold: float) -> float:
    count = bisect.bisect_right(ordered, threshold)
    return (count + 1.0) / (len(ordered) + 2.0)


def _logistic(value: float) -> float:
    if value >= 0:
        term = math.exp(-min(value, 60.0))
        return 1.0 / (1.0 + term)
    term = math.exp(max(value, -60.0))
    return term / (1.0 + term)


def _percentile(ordered: list[float], quantile: float) -> float:
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * quantile / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction
