from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import signal
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import httpx

from benchmark.repeated_stats import describe
from benchmark.runner import BenchmarkConfig, run_benchmark
from benchmark.slo import SLOConfig
from benchmark.storage import RESULTS_ROOT
from benchmark.tokenizer import create_tokenizer
from benchmark.workloads import WorkloadConfig


POLICIES = {
    "round_robin": "configs/server-sglang-4b-round-robin.yaml",
    "least_active": "configs/server-sglang-4b-least-active.yaml",
    "prefix_affinity": "configs/server-sglang-4b-prefix-affinity.yaml",
    "load_and_prefix": "configs/server-sglang-4b-load-and-prefix.yaml",
}
CONDITIONS = (
    ("multi_turn_interleaved", "multi_turn", 12),
    ("multi_turn_interleaved", "multi_turn", 20),
    ("stable_shared_prefix", "shared_prefix", 12),
    ("stable_shared_prefix", "shared_prefix", 20),
    ("no_shared_prefix", "synthetic", 12),
    ("prefix_churn", "shared_prefix", 12),
)
WORKER_URLS = ("http://127.0.0.1:18710", "http://127.0.0.1:18711")
GATEWAY_URL = "http://127.0.0.1:18781"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the bounded Prompt 4B matrix")
    parser.add_argument("--state", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--duration", type=float, default=8.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--corrected-no-shared-only", action="store_true")
    return parser.parse_args()


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {
            "schema_version": "servelab-prefix-routing-matrix-v1",
            "runs": {},
            "path_orders": {},
            "started_at_unix": time.time(),
        }
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != "servelab-prefix-routing-matrix-v1":
        raise ValueError("incompatible matrix state")
    return payload


async def wait_gateway(client: httpx.AsyncClient, timeout: float = 30) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            response = await client.get(f"{GATEWAY_URL}/health", timeout=2)
            if response.status_code == 200:
                return
        except httpx.HTTPError:
            pass
        await asyncio.sleep(0.5)
    raise TimeoutError("Gateway did not become healthy")


async def stop_gateway(process: asyncio.subprocess.Process | None) -> None:
    if process is None or process.returncode is not None:
        return
    process.send_signal(signal.SIGINT)
    try:
        await asyncio.wait_for(process.wait(), timeout=15)
    except TimeoutError:
        process.terminate()
        await asyncio.wait_for(process.wait(), timeout=5)


async def start_gateway(config: str) -> asyncio.subprocess.Process:
    env = dict(os.environ)
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "servelab.server.app",
        "--config",
        config,
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )
    async with httpx.AsyncClient() as client:
        try:
            await wait_gateway(client)
        except Exception:
            await stop_gateway(process)
            raise
    return process


async def flush_and_warm(client: httpx.AsyncClient, run_key: str, live: bool) -> dict[str, Any]:
    flush_status = []
    for worker_url in WORKER_URLS:
        response = await client.post(f"{worker_url}/flush_cache", timeout=30)
        flush_status.append(response.status_code)
    if flush_status != [200, 200]:
        raise RuntimeError(f"safe cache flush failed: {flush_status}")
    warm_content = " ".join(f"warm-{run_key}-{index % 8}" for index in range(64))
    for worker_url in WORKER_URLS:
        response = await client.post(
            f"{worker_url}/v1/chat/completions",
            json={
                "model": "/models/model",
                "messages": [
                    {"role": "system", "content": warm_content},
                    {"role": "user", "content": "warm"},
                ],
                "max_tokens": 2,
                "temperature": 0.0,
                "stream": False,
            },
            timeout=120,
        )
        response.raise_for_status()
    await asyncio.sleep(1)
    if not live:
        return {"flush_status": flush_status, "live_event_health": None}
    health = (await client.get(f"{GATEWAY_URL}/_servelab/prefix/health")).json()
    workers = health.get("workers", {})
    if not workers or not all(
        value.get("state") == "HEALTHY"
        and value.get("block_size_verified") is True
        and value.get("sequence_gap_count") == 0
        for value in workers.values()
    ):
        raise RuntimeError("live event source did not pass pre-run health gate")
    return {"flush_status": flush_status, "live_event_health": workers}


def external_gpu_interference() -> bool:
    expected: set[int] = set()
    for container in ("llm-servelab-sglang-4b-a", "llm-servelab-sglang-4b-b"):
        result = subprocess.run(
            [
                "docker",
                "container",
                "inspect",
                container,
                "--format",
                '{{.State.Pid}}|{{index .Config.Labels "com.llm-servelab.project"}}|{{index .Config.Labels "com.llm-servelab.owner"}}|{{index .Config.Labels "com.llm-servelab.stage"}}',
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        fields = result.split("|")
        if (
            len(fields) != 4
            or fields[1:] != ["LLM-ServeLab", "chyan", "prompt-4b"]
            or not fields[0].isdigit()
        ):
            raise RuntimeError("Prompt 4B container ownership/state check failed")
        expected.update(_process_tree(int(fields[0])))
    rows = subprocess.run(
        ["nvidia-smi", "pmon", "-i", "0,1", "-c", "1"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    observed = {
        int(parts[1])
        for line in rows
        if not line.startswith("#")
        and len(parts := line.split()) >= 2
        and parts[1].isdigit()
    }
    return bool(observed - expected)


def _process_tree(root_pid: int) -> set[int]:
    found: set[int] = set()
    pending = [root_pid]
    while pending:
        pid = pending.pop()
        if pid in found:
            continue
        found.add(pid)
        children_path = Path(f"/proc/{pid}/task/{pid}/children")
        try:
            pending.extend(
                int(value)
                for value in children_path.read_text(encoding="utf-8").split()
            )
        except (OSError, ValueError):
            continue
    return found


def workload_config(name: str, workload: str, seed: int) -> WorkloadConfig:
    return WorkloadConfig(
        workload=workload,  # type: ignore[arg-type]
        input_len=256,
        output_len=32,
        seed=seed,
        shared_prefix_len=192,
        prefix_groups=32 if workload == "multi_turn" else 4,
        prefix_churn_rate=0.5 if name == "prefix_churn" else 0.0,
    )


def cache_summary(records) -> dict[str, Any]:
    reported = [record.reported_cached_tokens for record in records if record.reported_cached_tokens is not None]
    predicted = [
        record.actual_worker_predicted_matched_tokens
        for record in records
        if record.actual_worker_predicted_matched_tokens is not None
    ]
    paired = [
        (record.actual_worker_predicted_matched_tokens, record.reported_cached_tokens)
        for record in records
        if record.actual_worker_predicted_matched_tokens is not None
        and record.reported_cached_tokens is not None
    ]
    return {
        "reported_cached_token_samples": len(reported),
        "mean_reported_cached_tokens": statistics.mean(reported) if reported else None,
        "predicted_matched_token_samples": len(predicted),
        "mean_predicted_matched_tokens": statistics.mean(predicted) if predicted else None,
        "paired_samples": len(paired),
        "mean_absolute_error_tokens": statistics.mean(abs(a - b) for a, b in paired) if paired else None,
        "overprediction_rate": sum(a > b for a, b in paired) / len(paired) if paired else None,
        "underprediction_rate": sum(a < b for a, b in paired) / len(paired) if paired else None,
        "exact_usable_rate": (
            sum(record.live_exact_usable is True for record in records if record.live_exact_usable is not None)
            / sum(record.live_exact_usable is not None for record in records)
            if any(record.live_exact_usable is not None for record in records)
            else None
        ),
    }


def compact_run(result, *, run_key: str, policy: str, workload_name: str, load: int, repeat: int, seed: int, warm: dict[str, Any], prefix_health: dict[str, Any] | None, trace_version: str = "v1") -> dict[str, Any]:
    summary = result.summary
    latency = summary["latency"]
    return {
        "run_key": run_key,
        "policy": policy,
        "workload": workload_name,
        "offered_rps": load,
        "repeat": repeat,
        "trace_seed": seed,
        "trace_version": trace_version,
        "analysis_classification": "VALID",
        "run_id": result.run_id,
        "validity": summary["validity"],
        "traffic": summary["traffic"],
        "slo": summary["slo"],
        "reliability": summary["reliability"],
        "latency": {
            "ttft": latency["ttft"],
            "tpot": latency["tpot"],
            "e2e": latency["e2e"],
        },
        "workers": summary["workers"],
        "routing_reason_counts": dict(Counter(record.routing_reason_code for record in result.records if record.routing_reason_code)),
        "routing_policy_counts": dict(Counter(record.routing_policy for record in result.records if record.routing_policy)),
        "cache": cache_summary(result.records),
        "warmup": warm,
        "prefix_health_after": prefix_health,
    }


def metric_value(run: dict[str, Any], metric: str) -> float | None:
    paths = {
        "completed_rps": ("traffic", "completed_rps"),
        "goodput_rps": ("slo", "goodput_rps"),
        "slo_attainment": ("slo", "slo_attainment_rate"),
        "ttft_p95": ("latency", "ttft", "p95"),
        "ttft_p99": ("latency", "ttft", "p99"),
        "tpot_p95": ("latency", "tpot", "p95"),
        "tpot_p99": ("latency", "tpot", "p99"),
        "e2e_p95": ("latency", "e2e", "p95"),
        "e2e_p99": ("latency", "e2e", "p99"),
        "mean_cached_tokens": ("cache", "mean_reported_cached_tokens"),
        "prediction_mae_tokens": ("cache", "mean_absolute_error_tokens"),
    }
    value: Any = run
    for key in paths[metric]:
        value = value.get(key) if isinstance(value, dict) else None
    return float(value) if isinstance(value, (int, float)) else None


def build_summary(state: dict[str, Any]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for run in state["runs"].values():
        if (
            run["validity"]["status"] == "VALID"
            and run.get("analysis_classification", "VALID") == "VALID"
        ):
            grouped[
                f"{run['workload']}|L{run['offered_rps']}|{run['policy']}"
            ].append(run)
    conditions: dict[str, Any] = {}
    metrics = (
        "completed_rps", "goodput_rps", "slo_attainment", "ttft_p95", "ttft_p99",
        "tpot_p95", "tpot_p99", "e2e_p95", "e2e_p99", "mean_cached_tokens",
        "prediction_mae_tokens",
    )
    for key, runs in sorted(grouped.items()):
        described = {}
        for metric in metrics:
            values = [value for run in runs if (value := metric_value(run, metric)) is not None]
            if values:
                described[metric] = describe(values, seed=4401)
        conditions[key] = {
            "repeat_count": len(runs),
            "repeats": sorted(run["repeat"] for run in runs),
            "metrics": described,
        }
    return {
        "schema_version": "servelab-prefix-routing-summary-v1",
        "classification": "PRIORITIZED_4B_MATRIX_THREE_REPEATS",
        "total_runs": len(state["runs"]),
        "valid_runs": sum(run["validity"]["status"] == "VALID" for run in state["runs"].values()),
        "invalid_runs": sum(run["validity"]["status"] != "VALID" for run in state["runs"].values()),
        "analysis_valid_runs": sum(
            run["validity"]["status"] == "VALID"
            and run.get("analysis_classification", "VALID") == "VALID"
            for run in state["runs"].values()
        ),
        "semantic_exclusion_runs": sum(
            run.get("analysis_classification")
            == "INVALID_WORKLOAD_SEMANTICS_REPETITIVE_SYNTHETIC"
            for run in state["runs"].values()
        ),
        "measurement_duration_seconds": state.get("measurement_duration_seconds"),
        "path_orders": state["path_orders"],
        "conditions": conditions,
        "omitted_by_bounded_priority": ["all L1 points", "no_shared_prefix L3", "prefix_churn L3"],
    }


async def main() -> int:
    args = parse_args()
    if args.repeats <= 0 or args.duration <= 0:
        raise ValueError("repeats and duration must be positive")
    state_path = Path(args.state)
    summary_path = Path(args.summary)
    state = load_state(state_path) if args.resume else load_state(Path("/nonexistent"))
    for run in state["runs"].values():
        if run.get("workload") == "no_shared_prefix" and run.get("trace_version") is None:
            run["trace_version"] = "repetitive-synthetic-v1"
            run["analysis_classification"] = (
                "INVALID_WORKLOAD_SEMANTICS_REPETITIVE_SYNTHETIC"
            )
    state["measurement_duration_seconds"] = args.duration
    tokenizer = create_tokenizer("/lfs1/users/chyan/models/Qwen3-8B")
    gateway: asyncio.subprocess.Process | None = None
    try:
        selected_conditions = (
            (("no_shared_prefix", "no_shared_prefix", 12, "independent-v2"),)
            if args.corrected_no_shared_only
            else tuple(
                (name, workload, load, "v1")
                for name, workload, load in CONDITIONS
            )
        )
        for repeat in range(1, args.repeats + 1):
            for condition_index, (workload_name, workload, load, trace_version) in enumerate(selected_conditions):
                seed = 4400 + repeat * 100 + condition_index
                order = list(POLICIES)
                random.Random(seed * 7919 + load).shuffle(order)
                order_key = f"{workload_name}|L{load}|R{repeat}|{trace_version}"
                state["path_orders"][order_key] = order
                atomic_json(state_path, state)
                for policy in order:
                    run_key = (
                        f"{workload_name}|L{load}|R{repeat}|{policy}|{trace_version}"
                    )
                    existing = state["runs"].get(run_key)
                    if args.resume and existing and existing.get("validity", {}).get("status") == "VALID":
                        continue
                    if external_gpu_interference():
                        raise RuntimeError("INVALID_EXTERNAL_INTERFERENCE on GPU 0/1")
                    gateway = await start_gateway(POLICIES[policy])
                    live = policy in {"prefix_affinity", "load_and_prefix"}
                    async with httpx.AsyncClient(timeout=120) as client:
                        warm = await flush_and_warm(client, run_key, live)
                    benchmark_config = BenchmarkConfig(
                        url=f"{GATEWAY_URL}/v1/chat/completions",
                        mode="open_loop",
                        model_name="/models/model",
                        backend_name=f"sglang-4b-{policy}",
                        stream=True,
                        temperature=0.0,
                        workload=workload_config(workload_name, workload, seed),
                        concurrency=1,
                        max_concurrency=128,
                        duration=args.duration,
                        request_rate=float(load),
                        arrival_distribution="constant",
                        timeout_seconds=120,
                        drain_timeout_seconds=60,
                        token_timestamps="sampled",
                        max_result_size_mb=64,
                        slo=SLOConfig(ttft_seconds=0.2, tpot_seconds=0.05, e2e_seconds=1.2),
                        server_config=Path(POLICIES[policy]),
                        results_root=RESULTS_ROOT,
                        observe_gpu_ids=(0, 1),
                        observation_interval_seconds=1,
                    )
                    result = await run_benchmark(benchmark_config, tokenizer)
                    prefix_health = None
                    if live:
                        async with httpx.AsyncClient(timeout=10) as client:
                            prefix_health = (
                                await client.get(f"{GATEWAY_URL}/_servelab/prefix/health")
                            ).json()
                    state["runs"][run_key] = compact_run(
                        result,
                        run_key=run_key,
                        policy=policy,
                        workload_name=workload_name,
                        load=load,
                        repeat=repeat,
                        seed=seed,
                        warm=warm,
                        prefix_health=prefix_health,
                        trace_version=trace_version,
                    )
                    atomic_json(state_path, state)
                    await stop_gateway(gateway)
                    gateway = None
                    await asyncio.sleep(1)
        state["completed_at_unix"] = time.time()
        atomic_json(state_path, state)
        summary = build_summary(state)
        atomic_json(summary_path, summary)
        print(json.dumps({
            "total_runs": summary["total_runs"],
            "valid_runs": summary["valid_runs"],
            "invalid_runs": summary["invalid_runs"],
            "conditions": len(summary["conditions"]),
        }, sort_keys=True))
        return 0 if summary["invalid_runs"] == 0 else 2
    finally:
        await stop_gateway(gateway)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
