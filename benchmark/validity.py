from __future__ import annotations

from typing import Any


def evaluate_validity(summary: dict[str, Any], *, closed_loop_concurrency: int | None = None) -> dict[str, Any]:
    traffic = summary["traffic"]
    reliability = summary["reliability"]
    slo = summary["slo"]
    issues: list[str] = []
    warnings: list[str] = []
    sent = traffic["sent_requests"]
    completed = traffic["completed_requests"]
    successful = traffic["successful_requests"]
    good = slo["good_requests"]
    if completed == 0:
        issues.append("no_completed_requests")
    if completed > sent or successful > completed or good > successful:
        issues.append("request_count_ordering")
    if reliability["drain_timeout_requests"]:
        warnings.append("drain_timeout")
    e2e = summary["latency"]["e2e"]
    rps = traffic["completed_rps"]
    estimated = rps * e2e["mean"] if rps is not None and e2e["mean"] is not None else None
    if closed_loop_concurrency and estimated is not None:
        relative_error = abs(estimated - closed_loop_concurrency) / closed_loop_concurrency
        if relative_error > 0.3:
            warnings.append("METRIC_INCONSISTENCY_WARNING")
    status = "INVALID" if issues else "WARNING" if warnings else "VALID"
    return {
        "status": status,
        "issues": issues,
        "warnings": warnings,
        "estimated_average_concurrency": estimated,
    }
