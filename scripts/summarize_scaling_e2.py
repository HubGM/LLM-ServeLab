#!/usr/bin/env python3
"""Aggregate E1/E2 repeated scaling runs and emit redacted RR-L2 tails."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark.repeated_stats import coefficient_of_variation, describe


PATHS = (
    "single-direct",
    "single-gateway",
    "dual-round-robin",
    "dual-least-active",
)
LOAD_LABELS = {8: "L1", 12: "L2", 20: "L3"}
SEEDS = {1: 3001, 2: 3202, 3: 3203}
RESULTS = ROOT / "benchmark" / "results"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--e1-summary",
        type=Path,
        default=ROOT / "benchmark" / "examples" / "scaling_e1_summary.json",
    )
    parser.add_argument(
        "--e2-manifest",
        type=Path,
        default=ROOT / "runtime" / "manifests" / "3cr-e2-matrix.json",
    )
    parser.add_argument("--summary-out", type=Path, required=True)
    parser.add_argument("--diagnostics-out", type=Path, required=True)
    return parser


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_records(run_id: str) -> list[dict[str, Any]]:
    with gzip.open(RESULTS / run_id / "requests.jsonl.gz", "rt") as handle:
        return [json.loads(line) for line in handle]


def load_observations(run_id: str) -> dict[str, Any]:
    with gzip.open(
        RESULTS / run_id / "gpu_gateway_samples.json.gz", "rt"
    ) as handle:
        return json.load(handle)


def collect_run_references(
    e1_summary: dict[str, Any], e2_manifest: dict[str, Any]
) -> list[dict[str, Any]]:
    references = [
        {
            "repeat": 1,
            "seed": SEEDS[1],
            "path": row["path"],
            "load_rps": next(
                load for load, label in LOAD_LABELS.items() if label == row["load"]
            ),
            "run_id": row["run_id"],
        }
        for row in e1_summary["results"]
    ]
    references.extend(
        {
            "repeat": row["repeat"],
            "seed": row["seed"],
            "path": row["path"],
            "load_rps": row["load_rps"],
            "run_id": row["result_directory"],
        }
        for row in e2_manifest["runs"]
        if row.get("status") == "COMPLETED" and row.get("validity") == "VALID"
    )
    return sorted(
        references,
        key=lambda row: (PATHS.index(row["path"]), row["load_rps"], row["repeat"]),
    )


def summarize_run(reference: dict[str, Any]) -> dict[str, Any]:
    summary = load_json(RESULTS / reference["run_id"] / "summary.json")
    observations = load_observations(reference["run_id"])
    workers = summary["workers"]
    worker_values = [workers[key] for key in sorted(workers)]
    request_counts = [worker["request_count"] for worker in worker_values]
    input_tokens = [worker["completed_input_tokens"] for worker in worker_values]
    output_tokens = [worker["completed_output_tokens"] for worker in worker_values]
    total_tokens = [left + right for left, right in zip(input_tokens, output_tokens)]
    observed_workers = summary["observability"]["workers"].get("workers", [])
    observed_by_id = {worker["worker_id"]: worker for worker in observed_workers}
    gpu_by_id: dict[int, list[dict[str, Any]]] = {}
    for sample in observations.get("gpu_samples", []):
        gpu_by_id.setdefault(sample["gpu_id"], []).append(sample)
    records = load_records(reference["run_id"])
    routing_reasons = Counter(
        record["routing_reason_code"]
        for record in records
        if record.get("routing_reason_code")
    )
    connection_known = [
        record["connection_reused"]
        for record in records
        if record.get("connection_reused") is not None
    ]
    return {
        **reference,
        "load": LOAD_LABELS[reference["load_rps"]],
        "validity": summary["validity"]["status"],
        "offered_rps": summary["traffic"]["offered_rps"],
        "sent_rps": summary["traffic"]["sent_rps"],
        "completed_rps": summary["traffic"]["completed_rps"],
        "successful_rps": summary["traffic"]["successful_rps"],
        "goodput_rps": summary["slo"]["goodput_rps"],
        "slo_attainment": summary["slo"]["slo_attainment_rate"],
        "latency_ms": {
            metric: {
                percentile: summary["latency"][metric][percentile] * 1000
                for percentile in ("p50", "p95", "p99")
            }
            for metric in ("ttft", "tpot", "e2e", "client_queue_delay")
        },
        "event_loop_lag_ms": {
            key: (value * 1000 if isinstance(value, float) else value)
            for key, value in summary["observability"].get(
                "event_loop_lag", {"count": 0}
            ).items()
            if key != "unit"
        },
        "drain_timeout_requests": summary["reliability"]["drain_timeout_requests"],
        "timeout_rate": summary["reliability"]["timeout_rate"],
        "errors": summary["errors"],
        "worker_distribution": [
            {
                "worker_id": worker_id,
                "request_count": workers[worker_id]["request_count"],
                "input_tokens": workers[worker_id]["completed_input_tokens"],
                "output_tokens": workers[worker_id]["completed_output_tokens"],
                "request_latency_p99_ms": workers[worker_id]["request_latency"]["p99"]
                * 1000,
                "ttft_p99_ms": workers[worker_id].get("ttft", {}).get("p99")
                * 1000
                if workers[worker_id].get("ttft", {}).get("p99") is not None
                else None,
                "active_peak": observed_by_id.get(worker_id, {}).get(
                    "active_requests_peak"
                ),
                "average_active": observed_by_id.get(worker_id, {}).get(
                    "average_active_requests"
                ),
                "health_transitions": observed_by_id.get(worker_id, {}).get(
                    "health_transitions", []
                ),
            }
            for worker_id in sorted(workers)
        ],
        "imbalance_cv": {
            "requests": coefficient_of_variation(request_counts)
            if len(request_counts) == 2
            else None,
            "input_tokens": coefficient_of_variation(input_tokens)
            if len(input_tokens) == 2
            else None,
            "output_tokens": coefficient_of_variation(output_tokens)
            if len(output_tokens) == 2
            else None,
            "total_tokens": coefficient_of_variation(total_tokens)
            if len(total_tokens) == 2
            else None,
        },
        "routing_reason_counts": dict(sorted(routing_reasons.items())),
        "connection_reuse_rate": (
            sum(connection_known) / len(connection_known) if connection_known else None
        ),
        "gpu": {
            str(gpu_id): {
                "sample_count": len(samples),
                "utilization_mean_percent": statistics.mean(
                    sample["utilization_gpu_percent"] for sample in samples
                ),
                "utilization_max_percent": max(
                    sample["utilization_gpu_percent"] for sample in samples
                ),
                "memory_max_mib": max(sample["memory_used_mib"] for sample in samples),
                "power_max_watts": max(sample["power_draw_watts"] for sample in samples),
                "temperature_max_celsius": max(
                    sample["temperature_celsius"] for sample in samples
                ),
            }
            for gpu_id, samples in sorted(gpu_by_id.items())
            if samples
        },
        "gateway": gateway_resources(observations.get("gateway_samples", [])),
    }


def gateway_resources(samples: list[dict[str, Any]]) -> dict[str, float | None]:
    if len(samples) < 2:
        return {"cpu_percent_one_core": None, "rss_max_mib": None}
    elapsed = samples[-1]["timestamp_monotonic"] - samples[0]["timestamp_monotonic"]
    cpu = samples[-1]["process_cpu_seconds"] - samples[0]["process_cpu_seconds"]
    return {
        "cpu_percent_one_core": cpu / elapsed * 100 if elapsed > 0 else None,
        "rss_max_mib": max(sample["rss_bytes"] for sample in samples) / 2**20,
    }


def aggregate_conditions(runs: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = {
        "completed_rps": lambda row: row["completed_rps"],
        "goodput_rps": lambda row: row["goodput_rps"],
        "slo_attainment": lambda row: row["slo_attainment"],
        "ttft_p95_ms": lambda row: row["latency_ms"]["ttft"]["p95"],
        "ttft_p99_ms": lambda row: row["latency_ms"]["ttft"]["p99"],
        "tpot_p95_ms": lambda row: row["latency_ms"]["tpot"]["p95"],
        "tpot_p99_ms": lambda row: row["latency_ms"]["tpot"]["p99"],
        "e2e_p95_ms": lambda row: row["latency_ms"]["e2e"]["p95"],
        "e2e_p99_ms": lambda row: row["latency_ms"]["e2e"]["p99"],
    }
    output: dict[str, Any] = {}
    for path in PATHS:
        for load in sorted(LOAD_LABELS):
            selected = [
                row for row in runs if row["path"] == path and row["load_rps"] == load
            ]
            key = f"{path}|{LOAD_LABELS[load]}"
            output[key] = {
                "repeat_count": len(selected),
                "repeats": [row["repeat"] for row in selected],
                "metrics": {
                    metric: describe(
                        [extract(row) for row in selected],
                        seed=7000 + PATHS.index(path) * 100 + load,
                    )
                    for metric, extract in metrics.items()
                },
            }
            for imbalance in ("requests", "input_tokens", "output_tokens", "total_tokens"):
                values = [
                    row["imbalance_cv"][imbalance]
                    for row in selected
                    if row["imbalance_cv"][imbalance] is not None
                ]
                output[key]["metrics"][f"{imbalance}_imbalance_cv"] = (
                    describe(values, seed=8000 + load) if values else None
                )
    return output


def paired_summaries(runs: list[dict[str, Any]]) -> dict[str, Any]:
    indexed = {
        (row["path"], row["load_rps"], row["repeat"]): row for row in runs
    }
    gateway: dict[str, Any] = {}
    efficiency: dict[str, Any] = {}
    policy_delta: dict[str, Any] = {}
    for load, label in LOAD_LABELS.items():
        gateway_deltas = {
            "ttft_p95_ms": [],
            "ttft_p99_ms": [],
            "e2e_p95_ms": [],
            "e2e_p99_ms": [],
        }
        for repeat in (1, 2, 3):
            direct = indexed[("single-direct", load, repeat)]
            proxied = indexed[("single-gateway", load, repeat)]
            for metric in gateway_deltas:
                latency, percentile, _ = metric.split("_")
                gateway_deltas[metric].append(
                    proxied["latency_ms"][latency][percentile]
                    - direct["latency_ms"][latency][percentile]
                )
        gateway[label] = {
            metric: describe(values, seed=9000 + load)
            for metric, values in gateway_deltas.items()
        }
        for policy in ("dual-round-robin", "dual-least-active"):
            throughput = []
            goodput = []
            for repeat in (1, 2, 3):
                dual = indexed[(policy, load, repeat)]
                direct = indexed[("single-direct", load, repeat)]
                throughput.append(dual["completed_rps"] / (2 * 12.0))
                goodput.append(dual["goodput_rps"] / (2 * direct["goodput_rps"]))
            efficiency[f"{policy}|{label}"] = {
                "throughput": describe(throughput, seed=10_000 + load),
                "goodput": describe(goodput, seed=11_000 + load),
                "throughput_denominator": "2 * 12 RPS operational single saturation",
                "goodput_denominator": "2 * same-repeat single-direct goodput at the same offered load",
            }
        deltas: dict[str, list[float]] = {
            "goodput_rps_least_minus_rr": [],
            "ttft_p99_ms_least_minus_rr": [],
            "e2e_p99_ms_least_minus_rr": [],
        }
        for repeat in (1, 2, 3):
            rr = indexed[("dual-round-robin", load, repeat)]
            least = indexed[("dual-least-active", load, repeat)]
            deltas["goodput_rps_least_minus_rr"].append(
                least["goodput_rps"] - rr["goodput_rps"]
            )
            deltas["ttft_p99_ms_least_minus_rr"].append(
                least["latency_ms"]["ttft"]["p99"]
                - rr["latency_ms"]["ttft"]["p99"]
            )
            deltas["e2e_p99_ms_least_minus_rr"].append(
                least["latency_ms"]["e2e"]["p99"]
                - rr["latency_ms"]["e2e"]["p99"]
            )
        policy_delta[label] = {
            metric: describe(values, seed=12_000 + load)
            for metric, values in deltas.items()
        }
    return {
        "gateway_overhead": gateway,
        "scaling_efficiency": efficiency,
        "least_active_minus_round_robin": policy_delta,
    }


def clock_offset(observations: dict[str, Any]) -> float | None:
    samples = observations.get("gateway_samples", [])
    offsets = [
        sample["timestamp_unix"] - sample["timestamp_monotonic"]
        for sample in samples
        if "timestamp_monotonic" in sample
    ]
    return statistics.median(offsets) if offsets else None


def nearest_sample(
    samples: list[dict[str, Any]], timestamp_unix: float | None, gpu_id: int | None = None
) -> dict[str, Any] | None:
    if timestamp_unix is None:
        return None
    candidates = [
        sample for sample in samples if gpu_id is None or sample.get("gpu_id") == gpu_id
    ]
    return min(
        candidates,
        key=lambda sample: abs(sample["timestamp_unix"] - timestamp_unix),
        default=None,
    )


def sanitize_tail_record(
    record: dict[str, Any],
    *,
    worker_peak: int | None,
    gpu_id: int | None,
    observations: dict[str, Any],
) -> dict[str, Any]:
    offset = clock_offset(observations)
    event_unix = record.get("selection_timestamp_unix")
    if event_unix is None and offset is not None and record.get("actual_send_time"):
        event_unix = record["actual_send_time"] + offset
    gpu = nearest_sample(observations.get("gpu_samples", []), event_unix, gpu_id)
    health_delta = None
    if (
        record.get("selection_timestamp_monotonic") is not None
        and record.get("last_health_check_monotonic") is not None
    ):
        health_delta = (
            record["selection_timestamp_monotonic"]
            - record["last_health_check_monotonic"]
        ) * 1000
    return {
        "request_hash": hashlib.sha256(
            str(record.get("request_id", "")).encode("utf-8")
        ).hexdigest(),
        "prompt_hash": record.get("prompt_hash"),
        "request_index": record.get("request_index"),
        "input_tokens": record.get("input_tokens"),
        "expected_output_tokens": record.get("expected_output_tokens"),
        "actual_output_tokens": record.get("actual_output_tokens"),
        "selected_worker": record.get("worker_id"),
        "scheduled_time": record.get("scheduled_time"),
        "send_time": record.get("actual_send_time"),
        "header_time": record.get("response_header_time"),
        "first_token_time": record.get("first_token_time"),
        "end_time": record.get("end_time"),
        "client_queue_delay_ms": record.get("client_queue_delay") * 1000,
        "ttft_ms": record.get("ttft") * 1000,
        "e2e_ms": record.get("e2e") * 1000,
        "worker_active_at_selection": record.get("worker_active_at_selection"),
        "worker_active_peak": worker_peak,
        "worker_request_ordinal": record.get("worker_request_ordinal"),
        "connection_reused": record.get("connection_reused"),
        "routing_reason_code": record.get("routing_reason_code"),
        "health_check_delta_ms": health_delta,
        "health_check_within_50ms": abs(health_delta) <= 50 if health_delta is not None else None,
        "nearest_gpu_sample": gpu,
    }


def rr_l2_diagnostics(runs: list[dict[str, Any]]) -> dict[str, Any]:
    selected = [
        run
        for run in runs
        if run["path"] == "dual-round-robin" and run["load_rps"] == 12
    ]
    output = []
    for run in selected:
        records = [record for record in load_records(run["run_id"]) if record.get("successful")]
        summary = load_json(RESULTS / run["run_id"] / "summary.json")
        observations = load_observations(run["run_id"])
        observed = summary["observability"]["workers"].get("workers", [])
        peak_by_worker = {
            worker["worker_id"]: worker.get("active_requests_peak") for worker in observed
        }
        gpu_by_worker = {
            worker["worker_id"]: worker.get("gpu_id") for worker in observed
        }

        def sanitized(record: dict[str, Any]) -> dict[str, Any]:
            worker = record.get("worker_id")
            return sanitize_tail_record(
                record,
                worker_peak=peak_by_worker.get(worker),
                gpu_id=gpu_by_worker.get(worker),
                observations=observations,
            )

        output.append(
            {
                "repeat": run["repeat"],
                "seed": run["seed"],
                "run_id": run["run_id"],
                "ttft_p99_ms": run["latency_ms"]["ttft"]["p99"],
                "e2e_p99_ms": run["latency_ms"]["e2e"]["p99"],
                "top5_ttft": [
                    sanitized(record)
                    for record in sorted(
                        records, key=lambda record: record.get("ttft") or -1, reverse=True
                    )[:5]
                ],
                "top5_e2e": [
                    sanitized(record)
                    for record in sorted(
                        records, key=lambda record: record.get("e2e") or -1, reverse=True
                    )[:5]
                ],
            }
        )
    return {
        "classification": "REDACTED_TAIL_DIAGNOSTICS",
        "contains_prompts": False,
        "runs": output,
    }


def main() -> int:
    args = build_parser().parse_args()
    e1 = load_json(args.e1_summary)
    e2 = load_json(args.e2_manifest)
    references = collect_run_references(e1, e2)
    runs = [summarize_run(reference) for reference in references]
    validity = Counter(run["validity"] for run in runs)
    payload = {
        "schema_version": 1,
        "experiment": "prompt-3cr-e1-e2",
        "classification": "REPEATED_THREE_RUN_SUMMARY",
        "repeat_seeds": SEEDS,
        "loads_rps": LOAD_LABELS,
        "valid_runs": validity.get("VALID", 0),
        "total_runs": len(runs),
        "path_orders_e2": e2["orders"],
        "run_metrics": runs,
        "conditions": aggregate_conditions(runs),
        **paired_summaries(runs),
        "capacity_probe": {"executed": False, "reason": "shared-server occupancy minimized after formal matrix"},
    }
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    diagnostics = rr_l2_diagnostics(runs)
    args.diagnostics_out.parent.mkdir(parents=True, exist_ok=True)
    args.diagnostics_out.write_text(
        json.dumps(diagnostics, indent=2, sort_keys=True) + "\n"
    )
    print(args.summary_out)
    print(args.diagnostics_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
