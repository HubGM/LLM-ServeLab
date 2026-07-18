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
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark.g1 import (
    atomic_write_json,
    build_no_shared_summary,
    checkpoint_point,
    load_run_state,
    recover_interrupted_points,
    should_run_point,
    summarize_profiles,
)
from benchmark.runner import BenchmarkConfig, run_benchmark
from benchmark.slo import SLOConfig
from benchmark.storage import RESULTS_ROOT
from benchmark.tokenizer import create_tokenizer
from benchmark.workloads import WorkloadConfig


STATE_SCHEMA = "servelab-kv-noshared-gate-state-v1"
GATEWAY_URL = "http://127.0.0.1:18881"
WORKER_URLS = ("http://127.0.0.1:18810", "http://127.0.0.1:18811")
PROFILE_PATH = ROOT / "benchmark/results/kv_router_4co_profile.jsonl"
POLICIES = {
    "least_active": "configs/server-sglang-4co-least-active.yaml",
    "prefix_affinity": "configs/server-sglang-4co-prefix-affinity.yaml",
    "load_and_prefix": "configs/server-sglang-4co-load-and-prefix.yaml",
}
CONTAINERS = {
    "llm-servelab-sglang-4co-a": "sglang-4co-a",
    "llm-servelab-sglang-4co-b": "sglang-4co-b",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the resumable Prompt 4C-O no-shared G1 gate"
    )
    parser.add_argument(
        "--state",
        default="runtime/4co/state/kv_noshared_gate.json",
    )
    parser.add_argument(
        "--summary",
        default="benchmark/examples/kv_routing_g1_summary.json",
    )
    parser.add_argument("--duration", type=float, default=8.0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-completed", action="store_true")
    parser.add_argument("--rerun-failed", action="store_true")
    return parser.parse_args()


async def wait_gateway(timeout: float = 60) -> None:
    deadline = time.monotonic() + timeout
    async with httpx.AsyncClient(timeout=3) as client:
        while time.monotonic() < deadline:
            try:
                response = await client.get(f"{GATEWAY_URL}/health")
                if response.status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.25)
    raise TimeoutError("4CO Gateway did not become ready")


async def start_gateway(
    config_path: str,
    log_path: Path,
) -> tuple[asyncio.subprocess.Process, Any]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = log_path.open("ab")
    env = dict(os.environ)
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "servelab.server.app",
        "--config",
        config_path,
        cwd=ROOT,
        env=env,
        stdout=handle,
        stderr=handle,
    )
    try:
        await wait_gateway()
    except Exception:
        await stop_gateway(process, handle)
        raise
    return process, handle


async def stop_gateway(
    process: asyncio.subprocess.Process | None,
    handle: Any | None,
) -> None:
    try:
        if process is not None and process.returncode is None:
            process.send_signal(signal.SIGINT)
            try:
                await asyncio.wait_for(process.wait(), timeout=20)
            except TimeoutError:
                process.terminate()
                await asyncio.wait_for(process.wait(), timeout=10)
    finally:
        if handle is not None:
            handle.close()


async def event_health() -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=5) as client:
        response = await client.get(f"{GATEWAY_URL}/_servelab/prefix/health")
        response.raise_for_status()
        return response.json()


async def wait_exact_health(timeout: float = 30) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        payload = await event_health()
        workers = payload.get("workers", {})
        if len(workers) == 2 and all(
            item.get("state") == "HEALTHY"
            and item.get("runtime_block_size") == 16
            and item.get("block_size_verified") is True
            and item.get("sequence_gap_count") == 0
            and item.get("duplicate_count") == 0
            and item.get("out_of_order_count") == 0
            for item in workers.values()
        ):
            return payload
        await asyncio.sleep(0.2)
    raise TimeoutError("exact KV event health gate did not pass")


async def flush_and_warm(run_key: str, *, live: bool) -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=120) as client:
        reset = await client.post(f"{GATEWAY_URL}/_servelab/benchmark/reset")
        reset.raise_for_status()
        flush_status: list[int] = []
        for worker_url in WORKER_URLS:
            response = await client.post(f"{worker_url}/flush_cache")
            response.raise_for_status()
            flush_status.append(response.status_code)
        for index, worker_url in enumerate(WORKER_URLS):
            response = await client.post(
                f"{worker_url}/v1/chat/completions",
                json={
                    "model": "/models/model",
                    "messages": [
                        {
                            "role": "user",
                            "content": " ".join(
                                f"g1warm{index}_{run_key}_{offset}"
                                for offset in range(64)
                            ),
                        }
                    ],
                    "max_tokens": 2,
                    "temperature": 0.0,
                    "stream": False,
                },
            )
            response.raise_for_status()
    health = await wait_exact_health() if live else None
    return {
        "flush_status": flush_status,
        "equal_worker_warmup_requests": 1,
        "event_health": health,
    }


def exact_container_pids() -> set[int]:
    expected: set[int] = set()
    for name, worker in CONTAINERS.items():
        output = subprocess.run(
            [
                "docker",
                "container",
                "inspect",
                name,
                "--format",
                '{{.State.Status}}|{{.State.Pid}}|'
                '{{index .Config.Labels "com.llm-servelab.project"}}|'
                '{{index .Config.Labels "com.llm-servelab.owner"}}|'
                '{{index .Config.Labels "com.llm-servelab.stage"}}|'
                '{{index .Config.Labels "com.llm-servelab.worker-id"}}',
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        fields = output.split("|")
        if (
            len(fields) != 6
            or fields[0] != "running"
            or not fields[1].isdigit()
            or fields[2:]
            != ["LLM-ServeLab", "chyan", "prompt-4co", worker]
        ):
            raise RuntimeError(f"4CO ownership/state check failed: {name}")
        expected.update(process_tree(int(fields[1])))
    return expected


def process_tree(root_pid: int) -> set[int]:
    result: set[int] = set()
    pending = [root_pid]
    while pending:
        pid = pending.pop()
        if pid in result:
            continue
        result.add(pid)
        path = Path(f"/proc/{pid}/task/{pid}/children")
        try:
            pending.extend(
                int(value)
                for value in path.read_text(encoding="utf-8").split()
            )
        except (OSError, ValueError):
            pass
    return result


def external_gpu_interference() -> bool:
    expected = exact_container_pids()
    output = subprocess.run(
        ["nvidia-smi", "pmon", "-i", "0,1", "-c", "1"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    observed = {
        int(parts[1])
        for line in output
        if not line.startswith("#")
        and len(parts := line.split()) >= 2
        and parts[1].isdigit()
    }
    return bool(observed - expected)


async def monitor_interference() -> None:
    while True:
        if await asyncio.to_thread(external_gpu_interference):
            raise RuntimeError("INVALID_EXTERNAL_INTERFERENCE_GPU_0_1")
        await asyncio.sleep(0.5)


async def run_guarded_benchmark(config: BenchmarkConfig, tokenizer):
    benchmark_task = asyncio.create_task(run_benchmark(config, tokenizer))
    monitor_task = asyncio.create_task(monitor_interference())
    done, _ = await asyncio.wait(
        {benchmark_task, monitor_task},
        return_when=asyncio.FIRST_COMPLETED,
    )
    if monitor_task in done:
        benchmark_task.cancel()
        await asyncio.gather(benchmark_task, return_exceptions=True)
        await monitor_task
        raise RuntimeError("GPU interference monitor stopped unexpectedly")
    monitor_task.cancel()
    await asyncio.gather(monitor_task, return_exceptions=True)
    return await benchmark_task


def profile_offset() -> int:
    return PROFILE_PATH.stat().st_size if PROFILE_PATH.exists() else 0


def read_profiles(offset: int) -> list[dict[str, Any]]:
    if not PROFILE_PATH.exists():
        return []
    with PROFILE_PATH.open("rb") as handle:
        handle.seek(offset)
        data = handle.read().decode("utf-8")
    rows: list[dict[str, Any]] = []
    for line in data.splitlines():
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            rows.append(payload)
    return rows


def latency_metric(summary: dict[str, Any], name: str, percentile_name: str) -> float:
    value = summary["latency"][name][percentile_name]
    if not isinstance(value, (int, float)):
        raise ValueError(f"missing {name} {percentile_name}")
    return float(value)


def compact_run(
    result,
    *,
    policy: str,
    load: int,
    repeat: int,
    seed: int,
    warmup: dict[str, Any],
    health: dict[str, Any] | None,
    profiles: list[dict[str, Any]],
) -> dict[str, Any]:
    summary = result.summary
    records = result.records
    predicted_actual = [
        (
            record.predicted_matched_tokens,
            record.reported_cached_tokens,
        )
        for record in records
        if record.predicted_matched_tokens is not None
        and record.reported_cached_tokens is not None
    ]
    false_matches = sum(
        predicted > 0 and actual == 0
        for predicted, actual in predicted_actual
    )
    stale_active = sum(
        record.predicted_matched_tokens is not None
        and record.predicted_matched_tokens > 0
        and record.live_exact_usable is False
        for record in records
    )
    workers = (health or {}).get("workers", {})
    event_errors = sum(
        int(item.get("sequence_gap_count", 0))
        + int(item.get("duplicate_count", 0))
        + int(item.get("out_of_order_count", 0))
        for item in workers.values()
    )
    reliability = summary["reliability"]
    formal_valid = (
        summary["validity"]["status"] == "VALID"
        and reliability["timeout_rate"] == 0
        and reliability["http_error_rate"] == 0
        and reliability["drain_timeout_requests"] == 0
        and event_errors == 0
    )
    latency = summary["latency"]
    return {
        "status": "COMPLETED" if formal_valid else "PARTIAL",
        "validity": (
            summary["validity"]
            if formal_valid
            else {
                "status": "INVALID",
                "issues": ["g1_formal_validity_gate"],
                "warnings": summary["validity"].get("warnings", []),
            }
        ),
        "run_id": result.run_id,
        "policy": policy,
        "offered_rps": load,
        "repeat": repeat,
        "trace_seed": seed,
        "trace_version": "corrected-no-shared-independent-v2",
        "metrics": {
            "completed_rps": summary["traffic"]["completed_rps"],
            "goodput_rps": summary["slo"]["goodput_rps"],
            "slo_attainment": summary["slo"]["slo_attainment_rate"],
            **{
                f"{name}_{percentile_name}": latency_metric(
                    summary, name, percentile_name
                )
                for name in ("ttft", "tpot", "e2e")
                for percentile_name in ("p50", "p95", "p99")
            },
            "router_p50": latency["router_decision"]["p50"],
            "router_p95": latency["router_decision"]["p95"],
            "router_p99": latency["router_decision"]["p99"],
        },
        "reliability": reliability,
        "workers": summary["workers"],
        "observability": summary["observability"],
        "warmup": warmup,
        "router_profile": summarize_profiles(profiles),
        "routing_reason_counts": dict(
            Counter(
                record.routing_reason_code
                for record in records
                if record.routing_reason_code
            )
        ),
        "actual_cached_tokens": {
            "sample_count": sum(
                record.reported_cached_tokens is not None
                for record in records
            ),
            "mean": statistics.mean(
                [
                    record.reported_cached_tokens
                    for record in records
                    if record.reported_cached_tokens is not None
                ]
            )
            if any(
                record.reported_cached_tokens is not None
                for record in records
            )
            else None,
        },
        "false_prefix_matches": false_matches,
        "exact_overprediction_count": sum(
            predicted > actual for predicted, actual in predicted_actual
        ),
        "exact_prediction_mae_tokens": (
            statistics.mean(
                abs(predicted - actual)
                for predicted, actual in predicted_actual
            )
            if predicted_actual
            else None
        ),
        "stale_active_lookups": stale_active,
        "stale_fallbacks": sum(
            reason in {"event_source_unhealthy", "cost_model_unavailable"}
            for reason in (
                record.routing_reason_code for record in records
            )
        ),
        "event_error_count": event_errors,
        "event_health_after": health,
    }


async def post_run_health(live: bool) -> dict[str, Any] | None:
    if not live:
        return None
    return await event_health()


async def worker_metrics() -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=5) as client:
        response = await client.get(
            f"{GATEWAY_URL}/_servelab/benchmark/workers"
        )
        response.raise_for_status()
        return response.json()


async def main() -> int:
    args = parse_args()
    if args.duration <= 0 or args.repeats != 3:
        raise ValueError("G1 requires positive duration and exactly 3 repeats")
    state_path = ROOT / args.state
    state = (
        load_run_state(state_path, schema_version=STATE_SCHEMA)
        if args.resume
        else load_run_state(Path("/nonexistent"), schema_version=STATE_SCHEMA)
    )
    if args.resume:
        recover_interrupted_points(state)
    state.setdefault(
        "run_id",
        "4co-g1-noshared-"
        + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
    )
    state["duration_seconds"] = args.duration
    state["path_orders"] = state.get("path_orders", {})
    atomic_write_json(state_path, state)
    tokenizer = create_tokenizer("/lfs1/users/chyan/models/Qwen3-8B")
    gateway: asyncio.subprocess.Process | None = None
    log_handle: Any | None = None
    try:
        for repeat in range(1, args.repeats + 1):
            for load_index, load in enumerate((12, 20)):
                seed = 49_000 + repeat * 100 + load_index
                order = list(POLICIES)
                random.Random(seed * 7919 + load).shuffle(order)
                order_key = f"L{load}|R{repeat}"
                state["path_orders"][order_key] = order
                atomic_write_json(state_path, state)
                for policy in order:
                    identifier = f"L{load}|R{repeat}|{policy}"
                    existing = state["points"].get(identifier)
                    if not should_run_point(
                        existing,
                        resume=args.resume,
                        skip_completed=args.skip_completed,
                        rerun_failed=args.rerun_failed,
                    ):
                        continue
                    if await asyncio.to_thread(external_gpu_interference):
                        raise RuntimeError(
                            "INVALID_EXTERNAL_INTERFERENCE_GPU_0_1"
                        )
                    checkpoint_point(
                        state,
                        state_path,
                        identifier,
                        "RUNNING",
                        definition={
                            "policy": policy,
                            "offered_rps": load,
                            "repeat": repeat,
                            "trace_seed": seed,
                        },
                    )
                    profile_start = profile_offset()
                    live = policy != "least_active"
                    try:
                        gateway, log_handle = await start_gateway(
                            POLICIES[policy],
                            ROOT
                            / "runtime/4co/logs"
                            / f"gate-{identifier.replace('|', '-')}.log",
                        )
                        warmup = await flush_and_warm(
                            identifier,
                            live=live,
                        )
                        config = BenchmarkConfig(
                            url=f"{GATEWAY_URL}/v1/chat/completions",
                            mode="open_loop",
                            model_name="/models/model",
                            backend_name=f"sglang-4co-{policy}",
                            stream=True,
                            temperature=0.0,
                            workload=WorkloadConfig(
                                workload="no_shared_prefix",
                                input_len=256,
                                output_len=32,
                                seed=seed,
                            ),
                            concurrency=1,
                            max_concurrency=128,
                            duration=args.duration,
                            request_rate=float(load),
                            arrival_distribution="constant",
                            timeout_seconds=120,
                            drain_timeout_seconds=60,
                            token_timestamps="sampled",
                            max_result_size_mb=64,
                            slo=SLOConfig(
                                ttft_seconds=0.2,
                                tpot_seconds=0.05,
                                e2e_seconds=1.2,
                            ),
                            server_config=ROOT / POLICIES[policy],
                            results_root=RESULTS_ROOT,
                            observe_gpu_ids=(0, 1),
                            observation_interval_seconds=0.5,
                        )
                        result = await run_guarded_benchmark(
                            config,
                            tokenizer,
                        )
                        health = await post_run_health(live)
                        gateway_workers = await worker_metrics()
                        await stop_gateway(gateway, log_handle)
                        gateway = None
                        log_handle = None
                        profiles = read_profiles(profile_start)
                        compact = compact_run(
                            result,
                            policy=policy,
                            load=load,
                            repeat=repeat,
                            seed=seed,
                            warmup=warmup,
                            health=health,
                            profiles=profiles,
                        )
                        compact["gateway_workers"] = gateway_workers
                        terminal = compact["status"]
                        checkpoint_point(
                            state,
                            state_path,
                            identifier,
                            terminal,
                            result=compact,
                            error=(
                                None
                                if terminal == "COMPLETED"
                                else "formal_validity_gate_failed"
                            ),
                        )
                    except asyncio.CancelledError:
                        checkpoint_point(
                            state,
                            state_path,
                            identifier,
                            "CANCELLED",
                            error="cancelled",
                        )
                        raise
                    except Exception as exc:
                        if state["points"][identifier]["status"] == "RUNNING":
                            checkpoint_point(
                                state,
                                state_path,
                                identifier,
                                "FAILED",
                                error=f"{type(exc).__name__}: {exc}"[:300],
                            )
                        raise
                    finally:
                        await stop_gateway(gateway, log_handle)
                        gateway = None
                        log_handle = None
                    if await asyncio.to_thread(external_gpu_interference):
                        raise RuntimeError(
                            "INVALID_EXTERNAL_INTERFERENCE_GPU_0_1"
                        )
        runs = [
            point["result"]
            for point in state["points"].values()
            if isinstance(point.get("result"), dict)
        ]
        summary = build_no_shared_summary(runs)
        summary["run_id"] = state["run_id"]
        summary["path_orders"] = state["path_orders"]
        summary["measurement_duration_seconds"] = args.duration
        atomic_write_json(ROOT / args.summary, summary)
        state["summary"] = args.summary
        state["gate_status"] = {
            policy: gate["status"]
            for policy, gate in summary["gates"].items()
        }
        atomic_write_json(state_path, state)
        print(
            json.dumps(
                {
                    "run_id": state["run_id"],
                    "valid_runs": summary["valid_runs"],
                    "gates": state["gate_status"],
                    "allow_g2": summary["allow_g2"],
                },
                sort_keys=True,
            )
        )
        return 0 if summary["valid_runs"] == 18 else 2
    finally:
        await stop_gateway(gateway, log_handle)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
