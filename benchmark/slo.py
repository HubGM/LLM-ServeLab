from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from benchmark.records import RequestRecord


@dataclass(frozen=True, slots=True)
class SLOConfig:
    ttft_seconds: float | None = None
    tpot_seconds: float | None = None
    e2e_seconds: float | None = None

    @property
    def configured(self) -> bool:
        return any(
            value is not None
            for value in (self.ttft_seconds, self.tpot_seconds, self.e2e_seconds)
        )


@dataclass(frozen=True, slots=True)
class SLOEvaluation:
    good: bool
    violations: tuple[str, ...]
    unevaluable: tuple[str, ...]


def evaluate_slo(record: RequestRecord, config: SLOConfig) -> SLOEvaluation:
    if not record.successful:
        return SLOEvaluation(
            good=False,
            violations=("request_failure",),
            unevaluable=(),
        )

    violations: list[str] = []
    unevaluable: list[str] = []
    for name, value, threshold in (
        ("ttft", record.ttft, config.ttft_seconds),
        ("tpot", record.tpot, config.tpot_seconds),
        ("e2e", record.e2e, config.e2e_seconds),
    ):
        if threshold is None:
            continue
        if value is None:
            unevaluable.append(name)
        elif value > threshold:
            violations.append(name)
    return SLOEvaluation(
        good=not violations and not unevaluable,
        violations=tuple(violations),
        unevaluable=tuple(unevaluable),
    )


def summarize_slo(
    records: list[RequestRecord],
    config: SLOConfig,
    duration_seconds: float | None,
) -> dict[str, Any]:
    evaluations = [evaluate_slo(record, config) for record in records]
    good_requests = sum(evaluation.good for evaluation in evaluations)
    sent_requests = sum(not record.client_dropped for record in records)

    def count_issue(name: str) -> int:
        return sum(
            name in evaluation.violations or name in evaluation.unevaluable
            for evaluation in evaluations
        )

    multiple = sum(
        len(evaluation.violations) + len(evaluation.unevaluable) > 1
        for evaluation in evaluations
    )
    request_failures = sum(
        "request_failure" in evaluation.violations for evaluation in evaluations
    )
    unevaluable = sum(bool(evaluation.unevaluable) for evaluation in evaluations)
    return {
        "configured": config.configured,
        "thresholds_seconds": {
            "ttft": config.ttft_seconds,
            "tpot": config.tpot_seconds,
            "e2e": config.e2e_seconds,
        },
        "good_requests": good_requests,
        "goodput_rps": (
            good_requests / duration_seconds
            if duration_seconds is not None and duration_seconds > 0
            else None
        ),
        "slo_attainment_rate": (
            good_requests / sent_requests if sent_requests > 0 else None
        ),
        "ttft_slo_violations": count_issue("ttft"),
        "tpot_slo_violations": count_issue("tpot"),
        "e2e_slo_violations": count_issue("e2e"),
        "multiple_violations": multiple,
        "request_failure_violations": request_failures,
        "unevaluable_requests": unevaluable,
    }
