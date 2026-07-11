from __future__ import annotations

from typing import Any


def build_warnings(
    manifest: dict[str, Any], summary: dict[str, Any]
) -> list[str]:
    warnings: list[str] = []
    tokenizer = manifest.get("tokenizer") or {}
    arguments = manifest.get("arguments") or {}
    traffic = summary.get("traffic") or {}
    reliability = summary.get("reliability") or {}
    queue = (summary.get("latency") or {}).get("client_queue_delay") or {}

    if tokenizer.get("is_dummy"):
        warnings.append(
            "DummyTokenizer was used. Token counts are suitable only for tests and MockBackend smoke runs."
        )
    if str(manifest.get("backend_name", "")).lower() == "mock":
        warnings.append(
            "MockBackend was used. These results are not evidence of real-model serving performance."
        )
    if not arguments.get("stream", False):
        warnings.append("Non-streaming responses cannot measure TTFT, TPOT, or ITL.")

    offered_rps = traffic.get("offered_rps")
    achieved_rps = traffic.get("achieved_send_rps")
    if offered_rps and achieved_rps is not None and achieved_rps < offered_rps * 0.9:
        warnings.append(
            "Achieved send RPS is below 90% of offered RPS; the client may be saturated or backpressured."
        )
    if queue.get("p95") is not None and queue["p95"] > 0.1:
        warnings.append("Client queue delay p95 exceeds 100 ms.")
    if traffic.get("sent_requests", 0) < 30:
        warnings.append("Fewer than 30 requests were sent; tail percentiles are unstable.")
    success_rate = reliability.get("success_rate")
    if success_rate is not None and success_rate < 0.99:
        warnings.append("Success rate is below 99%; inspect error classification before comparing latency.")
    if reliability.get("client_drop_rate", 0) and reliability["client_drop_rate"] > 0:
        warnings.append("Client-side drops occurred; the load generator reached its concurrency safety limit.")
    return warnings


def render_markdown_report(
    manifest: dict[str, Any], summary: dict[str, Any]
) -> str:
    warnings = build_warnings(manifest, summary)
    traffic = summary["traffic"]
    throughput = summary["throughput"]
    latency = summary["latency"]
    slo = summary["slo"]
    reliability = summary["reliability"]
    token_lengths = summary["token_lengths"]

    lines = [
        "# LLM-ServeLab Benchmark Report",
        "",
        f"Run ID: `{manifest['run_id']}`",
        "",
        "## Experiment Configuration",
        "",
        f"- URL: `{manifest.get('url')}`",
        f"- Backend: `{manifest.get('backend_name')}`",
        f"- Model: `{manifest.get('model_name')}`",
        f"- Mode: `{manifest.get('arguments', {}).get('mode')}`",
        f"- Workload: `{manifest.get('workload')}`",
        f"- Stream: `{manifest.get('arguments', {}).get('stream')}`",
        "",
        "## Environment",
        "",
        f"- Host: `{manifest.get('hostname')}`",
        f"- Python: `{manifest.get('python_version', '').splitlines()[0]}`",
        f"- Git commit: `{manifest.get('git_commit')}`",
        f"- Git dirty: `{manifest.get('git_dirty')}`",
        f"- Tokenizer: `{manifest.get('tokenizer', {}).get('name')}`",
        "",
        "## Traffic",
        "",
        _mapping_table(traffic),
        "",
        "## Throughput",
        "",
        _mapping_table(throughput),
        "",
        "## Latency",
        "",
        _latency_table(latency),
        "",
        "## SLO Goodput",
        "",
        _mapping_table(slo),
        "",
        "## Reliability",
        "",
        _mapping_table(reliability),
        "",
        "## Token Length Distribution",
        "",
        _distribution_table(token_lengths, convert_ms=False),
        "",
        "## Error Classification",
        "",
        _mapping_table(summary.get("errors") or {"none": 0}),
        "",
        "## Result Validity Warnings",
        "",
    ]
    if warnings:
        lines.extend(f"- {warning}" for warning in warnings)
    else:
        lines.append("- No automatic validity warnings were triggered.")
    lines.append("")
    return "\n".join(lines)


def _mapping_table(mapping: dict[str, Any]) -> str:
    lines = ["| Metric | Value |", "| --- | ---: |"]
    for key, value in mapping.items():
        if isinstance(value, dict):
            continue
        lines.append(f"| `{key}` | {_format_value(value)} |")
    return "\n".join(lines)


def _latency_table(latency: dict[str, dict[str, Any]]) -> str:
    lines = [
        "| Metric | Count | Mean (ms) | p50 (ms) | p90 (ms) | p95 (ms) | p99 (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, values in latency.items():
        lines.append(
            "| `{}` | {} | {} | {} | {} | {} | {} |".format(
                name,
                values.get("count", 0),
                _milliseconds(values.get("mean")),
                _milliseconds(values.get("p50")),
                _milliseconds(values.get("p90")),
                _milliseconds(values.get("p95")),
                _milliseconds(values.get("p99")),
            )
        )
    return "\n".join(lines)


def _distribution_table(
    distributions: dict[str, dict[str, Any]], convert_ms: bool
) -> str:
    lines = [
        "| Metric | Count | Mean | p50 | p90 | p95 | p99 | Unit |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for name, values in distributions.items():
        formatter = _milliseconds if convert_ms else _format_value
        lines.append(
            "| `{}` | {} | {} | {} | {} | {} | {} | {} |".format(
                name,
                values.get("count", 0),
                formatter(values.get("mean")),
                formatter(values.get("p50")),
                formatter(values.get("p90")),
                formatter(values.get("p95")),
                formatter(values.get("p99")),
                values.get("unit", ""),
            )
        )
    return "\n".join(lines)


def _milliseconds(value: Any) -> str:
    if value is None:
        return "null"
    return f"{float(value) * 1000:.3f}"


def _format_value(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)
