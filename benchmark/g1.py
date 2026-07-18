from __future__ import annotations

import json
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from benchmark.metrics import percentile
from benchmark.repeated_stats import bootstrap_ci95, describe


POINT_STATUSES = {
    "PENDING",
    "RUNNING",
    "COMPLETED",
    "PARTIAL",
    "FAILED",
    "CANCELLED",
}
RETRYABLE_STATUSES = {"PARTIAL", "FAILED", "CANCELLED"}
PROFILE_STAGES = (
    "request_normalization_us",
    "chat_template_us",
    "tokenization_us",
    "tokenizer_cache_lookup_us",
    "block_hashing_us",
    "directory_lookup_us",
    "prefix_match_us",
    "load_feature_read_us",
    "cost_model_us",
    "diagnostic_record_us",
    "total_router_us",
)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def load_run_state(path: Path, *, schema_version: str) -> dict[str, Any]:
    if not path.exists():
        return {
            "schema_version": schema_version,
            "created_at_unix": time.time(),
            "updated_at_unix": time.time(),
            "points": {},
            "cleanup": {"status": "PENDING"},
        }
    payload = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(payload, dict)
        or payload.get("schema_version") != schema_version
        or not isinstance(payload.get("points"), dict)
    ):
        raise ValueError(f"incompatible state file: {path}")
    return payload


def recover_interrupted_points(state: dict[str, Any]) -> int:
    recovered = 0
    for point in state["points"].values():
        if point.get("status") == "RUNNING":
            point["status"] = "PARTIAL"
            point["error"] = "interrupted_before_terminal_checkpoint"
            point["finished_at_unix"] = time.time()
            recovered += 1
    return recovered


def should_run_point(
    point: dict[str, Any] | None,
    *,
    resume: bool,
    skip_completed: bool,
    rerun_failed: bool,
) -> bool:
    if point is None:
        return True
    status = point.get("status")
    if status not in POINT_STATUSES:
        raise ValueError(f"unknown point status: {status}")
    if status == "COMPLETED":
        return False
    if status in RETRYABLE_STATUSES:
        return rerun_failed
    if status == "RUNNING":
        return resume and rerun_failed
    return True


def checkpoint_point(
    state: dict[str, Any],
    path: Path,
    point_id: str,
    status: str,
    **fields: Any,
) -> None:
    if status not in POINT_STATUSES:
        raise ValueError(f"unknown point status: {status}")
    previous = state["points"].get(point_id, {})
    if previous.get("status") == "COMPLETED" and status != "COMPLETED":
        raise ValueError(f"refusing to overwrite completed point: {point_id}")
    point = dict(previous)
    point.update(fields)
    point["point_id"] = point_id
    point["status"] = status
    point["updated_at_unix"] = time.time()
    if status == "RUNNING":
        point["started_at_unix"] = time.time()
        point["attempt"] = int(previous.get("attempt", 0)) + 1
    if status in {"COMPLETED", "PARTIAL", "FAILED", "CANCELLED"}:
        point["finished_at_unix"] = time.time()
    state["points"][point_id] = point
    state["updated_at_unix"] = time.time()
    atomic_write_json(path, state)


def fit_kv_cost_model(
    samples: Iterable[dict[str, Any]],
    *,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    usable = [
        sample
        for sample in samples
        if sample.get("status") == "VALID"
        and _finite_nonnegative(sample.get("uncached_tokens"))
        and _finite_nonnegative(sample.get("ttft_seconds"))
    ]
    if len(usable) < 6:
        raise ValueError("at least six valid calibration samples are required")
    x = [float(sample["uncached_tokens"]) for sample in usable]
    y = [float(sample["ttft_seconds"]) for sample in usable]
    x_mean = statistics.mean(x)
    y_mean = statistics.mean(y)
    variance = sum((value - x_mean) ** 2 for value in x)
    raw_slope = (
        sum((left - x_mean) * (right - y_mean) for left, right in zip(x, y))
        / variance
        if variance > 0
        else 0.0
    )
    slope = max(raw_slope, 1e-9)
    intercept = max(0.0, y_mean - slope * x_mean)
    predicted = [intercept + slope * value for value in x]
    residuals = [actual - estimate for actual, estimate in zip(y, predicted)]
    absolute = [abs(value) for value in residuals]
    mae = statistics.mean(absolute)
    p90 = percentile(absolute, 90) or 0.0
    total_variance = sum((value - y_mean) ** 2 for value in y)
    r_squared = (
        1.0
        - sum(value * value for value in residuals) / total_variance
        if total_variance > 0
        else 0.0
    )
    by_state: dict[str, list[float]] = defaultdict(list)
    for sample, residual in zip(usable, residuals):
        by_state[str(sample.get("cache_state", "unknown"))].append(residual)
    confidence = (
        "HIGH"
        if len(usable) >= 54 and r_squared >= 0.7
        else "MEDIUM"
        if len(usable) >= 18 and r_squared >= 0.4
        else "LOW"
    )
    model_version = str(
        metadata.get("model_version", "qwen3-8b-sglang-4co-linear-v1")
    )
    return {
        "schema_version": "servelab-kv-cost-model-v1",
        "model_version": model_version,
        "calibration_timestamp": metadata["calibration_timestamp"],
        "image_id": metadata["image_id"],
        "model_fingerprint": metadata["model_fingerprint"],
        "tokenizer_fingerprint": metadata["tokenizer_fingerprint"],
        "sglang_version": metadata["sglang_version"],
        "runtime_block_size": int(metadata["runtime_block_size"]),
        "units": {
            "time": "seconds",
            "tokens": "tokens",
            "reported_human_time": "milliseconds",
        },
        "training_range": {
            "uncached_tokens_min": int(min(x)),
            "uncached_tokens_max": int(max(x)),
            "prompt_tokens_min": int(
                min(float(sample["prompt_tokens"]) for sample in usable)
            ),
            "prompt_tokens_max": int(
                max(float(sample["prompt_tokens"]) for sample in usable)
            ),
        },
        "fit": {
            "intercept_seconds": intercept,
            "seconds_per_uncached_token": slope,
            "intercept_ms": intercept * 1_000,
            "ms_per_uncached_token": slope * 1_000,
            "mae_seconds": mae,
            "mae_ms": mae * 1_000,
            "p90_absolute_error_seconds": p90,
            "p90_absolute_error_ms": p90 * 1_000,
            "r_squared": r_squared,
        },
        "residual_mean_seconds_by_cache_state": {
            key: statistics.mean(values)
            for key, values in sorted(by_state.items())
        },
        "train_sample_count": len(usable),
        "confidence": confidence,
        "out_of_range_behavior": "add_fit_mae_penalty_and_lower_confidence",
        "valid_input_range": {
            "uncached_tokens": [int(min(x)), int(max(x))]
        },
    }


def summarize_profiles(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    valid = [row for row in rows if isinstance(row, dict)]
    stages: dict[str, Any] = {}
    for stage in PROFILE_STAGES:
        values = [
            float(row[stage])
            for row in valid
            if _finite_nonnegative(row.get(stage))
        ]
        if values:
            stages[stage] = {
                "unit": "microseconds",
                "count": len(values),
                "p50": percentile(values, 50),
                "p95": percentile(values, 95),
                "p99": percentile(values, 99),
                "max": max(values),
            }
    return {
        "sample_count": len(valid),
        "stages": stages,
        "reason_counts": _counts(
            str(row.get("reason", "unknown")) for row in valid
        ),
        "tokenizer_cache_hit_rate": (
            sum(row.get("tokenizer_cache_hit") is True for row in valid)
            / len(valid)
            if valid
            else None
        ),
    }


def build_no_shared_summary(
    runs: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    all_runs = list(runs)
    valid = [
        run
        for run in all_runs
        if run.get("validity", {}).get("status") == "VALID"
        and run.get("status") == "COMPLETED"
    ]
    grouped: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for run in valid:
        grouped[(int(run["offered_rps"]), str(run["policy"]))].append(run)
    conditions: dict[str, Any] = {}
    for (load, policy), items in sorted(grouped.items()):
        metrics: dict[str, Any] = {}
        for metric in (
            "completed_rps",
            "goodput_rps",
            "slo_attainment",
            "ttft_p50",
            "ttft_p95",
            "ttft_p99",
            "tpot_p50",
            "tpot_p95",
            "tpot_p99",
            "e2e_p50",
            "e2e_p95",
            "e2e_p99",
            "router_p50",
            "router_p95",
            "router_p99",
        ):
            values = [
                float(item["metrics"][metric])
                for item in items
                if _finite_nonnegative(item.get("metrics", {}).get(metric))
            ]
            if values:
                metrics[metric] = describe(values, seed=4700 + load)
        conditions[f"L{load}|{policy}"] = {
            "repeat_count": len(items),
            "repeats": sorted(int(item["repeat"]) for item in items),
            "metrics": metrics,
            "false_prefix_matches": sum(
                int(item.get("false_prefix_matches", 0)) for item in items
            ),
            "stale_fallbacks": sum(
                int(item.get("stale_fallbacks", 0)) for item in items
            ),
            "event_errors": sum(
                int(item.get("event_error_count", 0)) for item in items
            ),
        }
    gates = {
        policy: evaluate_policy_gate(valid, policy=policy)
        for policy in ("prefix_affinity", "load_and_prefix")
    }
    return {
        "schema_version": "servelab-kv-routing-g1-summary-v1",
        "total_runs": len(all_runs),
        "valid_runs": len(valid),
        "conditions": conditions,
        "gates": gates,
        "allow_g2": any(
            result["status"] in {"PASS", "PASS_WITH_WARNING"}
            for result in gates.values()
        ),
        "default_policy": "least_active",
    }


def evaluate_policy_gate(
    runs: Iterable[dict[str, Any]],
    *,
    policy: str,
) -> dict[str, Any]:
    run_list = list(runs)
    failures: list[str] = []
    warnings: list[str] = []
    for load in (12, 20):
        baseline = _by_repeat(run_list, load=load, policy="least_active")
        candidate = _by_repeat(run_list, load=load, policy=policy)
        paired = sorted(set(baseline) & set(candidate))
        if len(paired) < 3:
            failures.append(f"L{load}:missing_three_valid_repeats")
            continue
        base_goodput = statistics.median(
            baseline[index]["metrics"]["goodput_rps"] for index in paired
        )
        candidate_goodput = statistics.median(
            candidate[index]["metrics"]["goodput_rps"] for index in paired
        )
        if candidate_goodput < base_goodput * 0.98:
            failures.append(f"L{load}:goodput_regression_over_2pct")
        base_ttft = statistics.median(
            baseline[index]["metrics"]["ttft_p95"] for index in paired
        )
        candidate_ttft = statistics.median(
            candidate[index]["metrics"]["ttft_p95"] for index in paired
        )
        if candidate_ttft - base_ttft > max(0.005, base_ttft * 0.03):
            failures.append(f"L{load}:ttft_p95_regression")
        e2e_differences = [
            candidate[index]["metrics"]["e2e_p95"]
            - baseline[index]["metrics"]["e2e_p95"]
            for index in paired
        ]
        _, e2e_high = bootstrap_ci95(
            e2e_differences,
            seed=4800 + load,
        )
        if min(e2e_differences) > 0 and e2e_high > 0.03:
            failures.append(f"L{load}:stable_e2e_p95_regression")
        router_p95 = statistics.median(
            candidate[index]["metrics"]["router_p95"] for index in paired
        )
        router_limit = min(0.005, base_ttft * 0.05)
        if router_p95 >= router_limit:
            failures.append(f"L{load}:router_p95_budget")
        if any(candidate[index].get("false_prefix_matches", 0) for index in paired):
            failures.append(f"L{load}:false_prefix_match")
        if any(candidate[index].get("stale_active_lookups", 0) for index in paired):
            failures.append(f"L{load}:stale_active_lookup")
        if any(candidate[index].get("event_error_count", 0) for index in paired):
            failures.append(f"L{load}:event_sequence_error")
        profile_cost_p95 = [
            candidate[index]
            .get("router_profile", {})
            .get("stages", {})
            .get("cost_model_us", {})
            .get("p95")
            for index in paired
        ]
        if any(
            value is not None and float(value) > 1.0
            for value in profile_cost_p95
        ):
            failures.append(f"L{load}:no_shared_entered_cost_model")
        if any(
            candidate[index].get("router_profile", {}).get("sample_count", 0)
            == 0
            for index in paired
        ):
            warnings.append(f"L{load}:no_sampled_stage_profile")
    status = "FAIL" if failures else "PASS_WITH_WARNING" if warnings else "PASS"
    return {
        "status": status,
        "failures": sorted(set(failures)),
        "warnings": sorted(set(warnings)),
    }


def _by_repeat(
    runs: Iterable[dict[str, Any]],
    *,
    load: int,
    policy: str,
) -> dict[int, dict[str, Any]]:
    return {
        int(run["repeat"]): run
        for run in runs
        if int(run.get("offered_rps", -1)) == load
        and run.get("policy") == policy
        and run.get("status") == "COMPLETED"
        and run.get("validity", {}).get("status") == "VALID"
    }


def _finite_nonnegative(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) >= 0
    )


def _counts(values: Iterable[str]) -> dict[str, int]:
    result: dict[str, int] = {}
    for value in values:
        result[value] = result.get(value, 0) + 1
    return dict(sorted(result.items()))
