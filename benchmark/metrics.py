from __future__ import annotations

import math
from collections import Counter
from typing import Any

from benchmark.records import RequestRecord
from benchmark.slo import SLOConfig, summarize_slo


PERCENTILES = (50, 90, 95, 99)


def percentile(values: list[float], percentile_value: float) -> float | None:
    if not values:
        return None
    if not 0 <= percentile_value <= 100:
        raise ValueError("percentile must be between 0 and 100")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * percentile_value / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * weight


def distribution(values: list[float], unit: str) -> dict[str, Any]:
    finite = [value for value in values if math.isfinite(value)]
    return {
        "unit": unit,
        "count": len(finite),
        "mean": sum(finite) / len(finite) if finite else None,
        "min": min(finite) if finite else None,
        "max": max(finite) if finite else None,
        **{f"p{value}": percentile(finite, value) for value in PERCENTILES},
    }


def summarize_records(
    records: list[RequestRecord],
    *,
    duration_seconds: float | None,
    offered_duration_seconds: float | None = None,
    slo_config: SLOConfig | None = None,
) -> dict[str, Any]:
    offered = len(records)
    sent = [record for record in records if record.actual_send_time is not None]
    accepted = [record for record in records if record.accepted]
    completed = [record for record in records if record.completed]
    successful = [record for record in records if record.successful]
    denominator = duration_seconds if duration_seconds and duration_seconds > 0 else None
    offered_denominator = (
        offered_duration_seconds
        if offered_duration_seconds and offered_duration_seconds > 0
        else denominator
    )

    input_tokens = sum(record.input_tokens for record in successful)
    output_tokens = sum(record.actual_output_tokens for record in successful)
    errors = Counter(
        record.error_type or f"http_{record.http_status}"
        for record in records
        if record.error_type or (record.http_status is not None and record.http_status >= 400)
    )
    http_errors = sum(
        record.http_status is not None and record.http_status >= 400
        for record in records
    )
    timeouts = sum(record.timed_out for record in records)
    cancellations = sum(record.cancelled for record in records)
    drops = sum(record.client_dropped for record in records)
    malformed_sse = sum(record.malformed_sse_count for record in records)

    summary = {
        "units": {
            "latency": "seconds",
            "throughput": "tokens/second",
            "request_rate": "requests/second",
        },
        "measurement_duration_seconds": duration_seconds,
        "traffic": {
            "offered_requests": offered,
            "scheduled_requests": offered,
            "sent_requests": len(sent),
            "accepted_requests": len(accepted),
            "completed_requests": len(completed),
            "successful_requests": len(successful),
            "offered_rps": (
                offered / offered_denominator if offered_denominator else None
            ),
            "sent_rps": len(sent) / denominator if denominator else None,
            "achieved_send_rps": len(sent) / denominator if denominator else None,
            "completed_rps": len(completed) / denominator if denominator else None,
            "successful_rps": len(successful) / denominator if denominator else None,
        },
        "throughput": {
            "input_tokens_per_second": (
                input_tokens / denominator if denominator else None
            ),
            "output_tokens_per_second": (
                output_tokens / denominator if denominator else None
            ),
            "total_tokens_per_second": (
                (input_tokens + output_tokens) / denominator if denominator else None
            ),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        },
        "latency": {
            "client_queue_delay": distribution(
                [
                    record.client_queue_delay
                    for record in sent
                    if record.client_queue_delay is not None
                ],
                "seconds",
            ),
            "response_header": distribution(
                [
                    record.response_header_latency
                    for record in sent
                    if record.response_header_latency is not None
                ],
                "seconds",
            ),
            "router_decision": distribution(
                [
                    record.router_decision_us / 1_000_000
                    for record in sent
                    if record.router_decision_us is not None
                ],
                "seconds",
            ),
            "ttft": distribution(
                [record.ttft for record in successful if record.ttft is not None],
                "seconds",
            ),
            "tpot": distribution(
                [record.tpot for record in successful if record.tpot is not None],
                "seconds",
            ),
            "itl": distribution(
                [value for record in successful for value in record._itl_values],
                "seconds",
            ),
            "e2e": distribution(
                [record.e2e for record in completed if record.e2e is not None],
                "seconds",
            ),
        },
        "reliability": {
            "success_rate": len(successful) / len(sent) if sent else None,
            "http_error_rate": http_errors / len(sent) if sent else None,
            "timeout_rate": timeouts / len(sent) if sent else None,
            "cancellation_rate": cancellations / len(sent) if sent else None,
            "client_drop_rate": drops / offered if offered else None,
            "drain_timeout_requests": sum(record.drain_timed_out for record in records),
            "malformed_sse_count": malformed_sse,
        },
        "token_lengths": {
            "input": distribution(
                [float(record.input_tokens) for record in sent], "tokens"
            ),
            "expected_output": distribution(
                [float(record.expected_output_tokens) for record in sent], "tokens"
            ),
            "actual_output": distribution(
                [float(record.actual_output_tokens) for record in successful], "tokens"
            ),
        },
        "errors": dict(sorted(errors.items())),
        "workers": summarize_workers(records),
    }
    summary["slo"] = summarize_slo(
        records, slo_config or SLOConfig(), duration_seconds
    )
    return summary


def summarize_workers(records: list[RequestRecord]) -> dict[str, dict[str, Any]]:
    """Aggregate benchmark-observed worker attribution without retaining prompts."""
    grouped: dict[str, list[RequestRecord]] = {}
    for record in records:
        if record.worker_id:
            grouped.setdefault(record.worker_id, []).append(record)
    summary: dict[str, dict[str, Any]] = {}
    for worker_id, assigned in sorted(grouped.items()):
        successful = [record for record in assigned if record.successful]
        summary[worker_id] = {
            "request_count": len(assigned),
            "successful_request_count": len(successful),
            "failed_request_count": len(assigned) - len(successful),
            "completed_input_tokens": sum(record.input_tokens for record in successful),
            "completed_output_tokens": sum(
                record.actual_output_tokens for record in successful
            ),
            "request_latency": distribution(
                [record.e2e for record in assigned if record.e2e is not None],
                "seconds",
            ),
            "ttft": distribution(
                [record.ttft for record in assigned if record.ttft is not None],
                "seconds",
            ),
            "active_at_selection": distribution(
                [
                    float(record.worker_active_at_selection)
                    for record in assigned
                    if record.worker_active_at_selection is not None
                ],
                "requests",
            ),
            "connection_reused_requests": sum(
                record.connection_reused is True for record in assigned
            ),
            "connection_new_requests": sum(
                record.connection_reused is False for record in assigned
            ),
        }
    return summary
