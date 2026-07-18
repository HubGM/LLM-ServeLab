from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import statistics
import subprocess
import sys
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark.client import BenchmarkHTTPClient, HTTPClientConfig
from benchmark.g1 import (
    atomic_write_json,
    checkpoint_point,
    fit_kv_cost_model,
    load_run_state,
    recover_interrupted_points,
    should_run_point,
)
from benchmark.metrics import percentile
from benchmark.tokenizer import (
    BaseTokenizerAdapter,
    HuggingFaceTokenizerAdapter,
    create_tokenizer,
)
from benchmark.workloads import WorkloadConfig, build_workload_generator
from servelab.prefix.block_hasher import TokenBlockHasher
from servelab.prefix.tokenizer import TokenizerFingerprint


STATE_SCHEMA = "servelab-kv-calibration-state-v1"
IMAGE_ID = (
    "sha256:6e0b9f24bcf75cbe3ea72f22340eb9e85838220f3453a9044f419120e5ce79c6"
)
WORKERS = {
    "sglang-4co-a": ("http://127.0.0.1:18810", 0),
    "sglang-4co-b": ("http://127.0.0.1:18811", 1),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run resumable Prompt 4C-O KV cost calibration"
    )
    parser.add_argument(
        "--config",
        default="configs/benchmark/kv-cost-calibration-4co.yaml",
    )
    parser.add_argument(
        "--state",
        default="runtime/4co/state/kv_cost_calibration.json",
    )
    parser.add_argument(
        "--model-output",
        default="configs/prefix/kv_cost_model_4co.json",
    )
    parser.add_argument(
        "--phase",
        choices=("a", "b", "all"),
        default="all",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-completed", action="store_true")
    parser.add_argument("--rerun-failed", action="store_true")
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if (
        not isinstance(payload, dict)
        or payload.get("schema_version")
        != "servelab-kv-calibration-config-v1"
    ):
        raise ValueError("invalid G1 calibration config")
    return payload


def point_matrix(config: dict[str, Any], phase: str) -> list[dict[str, Any]]:
    combinations: list[tuple[str, int, int]] = []
    if phase in {"a", "all"}:
        for input_len in config["phase_a"]["input_lengths"]:
            for output_len in config["phase_a"]["output_lengths"]:
                combinations.append(("a", int(input_len), int(output_len)))
    if phase in {"b", "all"}:
        combinations.extend(
            ("b", int(item[0]), int(item[1]))
            for item in config["phase_b"]["combinations"]
        )
    return [
        {
            "phase": phase_name,
            "input_len": input_len,
            "output_len": output_len,
            "cache_state": cache_state,
            "repeat": repeat,
        }
        for phase_name, input_len, output_len in combinations
        for cache_state in config["cache_states"]
        for repeat in range(1, int(config["repeats"]) + 1)
    ]


def point_id(point: dict[str, Any]) -> str:
    return (
        f"phase-{point['phase']}|i{point['input_len']}|"
        f"o{point['output_len']}|{point['cache_state']}|r{point['repeat']}"
    )


async def start_gateway(config_path: str, log_path: Path) -> asyncio.subprocess.Process:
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
    setattr(process, "_servelab_log_handle", handle)
    try:
        await wait_gateway("http://127.0.0.1:18880", timeout=60)
    except Exception:
        await stop_gateway(process)
        raise
    return process


async def stop_gateway(process: asyncio.subprocess.Process | None) -> None:
    if process is None:
        return
    try:
        if process.returncode is None:
            process.send_signal(signal.SIGINT)
            try:
                await asyncio.wait_for(process.wait(), timeout=20)
            except TimeoutError:
                process.terminate()
                await asyncio.wait_for(process.wait(), timeout=10)
    finally:
        handle = getattr(process, "_servelab_log_handle", None)
        if handle is not None:
            handle.close()


async def wait_gateway(base_url: str, *, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    async with httpx.AsyncClient(timeout=3) as client:
        while time.monotonic() < deadline:
            try:
                response = await client.get(f"{base_url}/health")
                if response.status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.25)
    raise TimeoutError(f"Gateway not ready: {base_url}")


async def wait_event_health(
    gateway_url: str,
    *,
    timeout: float = 30,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    async with httpx.AsyncClient(timeout=3) as client:
        while time.monotonic() < deadline:
            payload = (
                await client.get(f"{gateway_url}/_servelab/prefix/health")
            ).json()
            workers = payload.get("workers", {})
            if len(workers) == 2 and all(
                item.get("state") == "HEALTHY"
                and item.get("block_size_verified") is True
                and item.get("runtime_block_size") == 16
                and item.get("sequence_gap_count") == 0
                and item.get("duplicate_count") == 0
                and item.get("out_of_order_count") == 0
                for item in workers.values()
            ):
                return payload
            await asyncio.sleep(0.25)
    raise TimeoutError("KV event consumers did not become exact-usable")


async def bootstrap_event_sources(config: dict[str, Any]) -> None:
    async with httpx.AsyncClient(
        timeout=float(config["timeout_seconds"])
    ) as client:
        for worker_index, (worker_id, (worker_url, _)) in enumerate(
            WORKERS.items()
        ):
            flushed = await client.post(f"{worker_url}/flush_cache")
            flushed.raise_for_status()
            response = await client.post(
                f"{worker_url}/v1/chat/completions",
                json={
                    "model": str(config["model_name"]),
                    "messages": [
                        {
                            "role": "user",
                            "content": " ".join(
                                f"g1_event_bootstrap_{worker_index}_{index}"
                                for index in range(64)
                            ),
                        }
                    ],
                    "max_tokens": 1,
                    "temperature": 0.0,
                    "stream": False,
                },
                headers={"X-Request-ID": f"g1-bootstrap-{worker_id}"},
            )
            response.raise_for_status()


async def prefix_health(gateway_url: str) -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=5) as client:
        response = await client.get(f"{gateway_url}/_servelab/prefix/health")
        response.raise_for_status()
        return response.json()


async def flush_worker(
    worker_url: str,
    *,
    attempts: int = 20,
    retry_delay_seconds: float = 0.25,
) -> None:
    async with httpx.AsyncClient(timeout=30) as client:
        response: httpx.Response | None = None
        for attempt in range(attempts):
            response = await client.post(f"{worker_url}/flush_cache")
            if response.is_success:
                return
            if response.status_code != 400 or attempt + 1 == attempts:
                response.raise_for_status()
            await asyncio.sleep(retry_delay_seconds)
        raise RuntimeError("cache flush retry loop exited unexpectedly")


async def flush_worker_and_wait(
    worker_url: str,
    gateway_url: str,
    worker_id: str,
    *,
    timeout: float,
) -> dict[str, Any]:
    before = await prefix_health(gateway_url)
    previous_publish = before.get("workers", {}).get(worker_id, {}).get(
        "last_snapshot_publish_monotonic"
    )
    await flush_worker(worker_url)
    cleared = await wait_for_snapshot(
        gateway_url,
        worker_id,
        previous_publish,
        timeout=timeout,
    )
    confirmed = cleared.get("event_confirmed_blocks", {}).get(worker_id)
    if confirmed != 0:
        raise RuntimeError(
            f"cache clear was not event-confirmed for {worker_id}: {confirmed}"
        )
    return cleared


def build_items(
    tokenizer: BaseTokenizerAdapter,
    point: dict[str, Any],
):
    seed = (
        47_000
        + point["input_len"] * 17
        + point["output_len"] * 31
        + point["repeat"] * 101
    )
    cache_state = point["cache_state"]
    if cache_state == "partially_cached_prefix":
        generator = build_workload_generator(
            WorkloadConfig(
                workload="shared_prefix",
                input_len=point["input_len"],
                output_len=point["output_len"],
                seed=seed,
                shared_prefix_len=max(16, point["input_len"] // 2),
                prefix_groups=1,
            ),
            tokenizer,
        )
        warm = generator.next_item(0)
        measured = generator.next_item(1)
        return replace(warm, expected_output_tokens=1), measured
    generator = build_workload_generator(
        WorkloadConfig(
            workload="no_shared_prefix",
            input_len=point["input_len"],
            output_len=point["output_len"],
            seed=seed,
        ),
        tokenizer,
    )
    measured = generator.next_item(0)
    warm = (
        replace(measured, expected_output_tokens=1)
        if cache_state == "fully_cached_prefix"
        else None
    )
    return warm, measured


async def sample_gpu(
    gpu_id: int,
    stop: asyncio.Event,
    interval: float,
) -> list[dict[str, float]]:
    samples: list[dict[str, float]] = []
    while not stop.is_set():
        try:
            output = await asyncio.to_thread(
                subprocess.run,
                [
                    "nvidia-smi",
                    f"--id={gpu_id}",
                    "--query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            values = [
                float(value.strip())
                for value in output.stdout.strip().split(",")
            ]
            if len(values) == 4:
                samples.append(
                    {
                        "utilization_percent": values[0],
                        "memory_used_mib": values[1],
                        "power_watts": values[2],
                        "temperature_c": values[3],
                    }
                )
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        try:
            await asyncio.wait_for(stop.wait(), timeout=interval)
        except TimeoutError:
            pass
    return samples


def gpu_summary(samples: list[dict[str, float]]) -> dict[str, Any]:
    result: dict[str, Any] = {"sample_count": len(samples)}
    for key in (
        "utilization_percent",
        "memory_used_mib",
        "power_watts",
        "temperature_c",
    ):
        values = [sample[key] for sample in samples]
        result[key] = {
            "mean": statistics.mean(values) if values else None,
            "max": max(values) if values else None,
        }
    return result


async def wait_for_snapshot(
    gateway_url: str,
    worker_id: str,
    previous_publish: float | None,
    *,
    timeout: float,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    latest: dict[str, Any] = {}
    while time.monotonic() < deadline:
        latest = await prefix_health(gateway_url)
        worker = latest.get("workers", {}).get(worker_id, {})
        published = worker.get("last_snapshot_publish_monotonic")
        if published is not None and (
            previous_publish is None or published > previous_publish
        ):
            return latest
        await asyncio.sleep(0.02)
    return latest


def validate_cache_state(
    cache_state: str,
    *,
    prompt_tokens: int,
    cached_tokens: int | None,
    block_size: int,
) -> tuple[str, str | None]:
    if cached_tokens is None:
        return "INVALID", "cached_tokens_missing"
    if cache_state == "cold" and cached_tokens >= block_size:
        return "INVALID", "cold_prefix_reported_cached"
    if cache_state == "fully_cached_prefix" and cached_tokens < block_size:
        return "INVALID", "fully_cached_prefix_not_verified"
    if cache_state == "partially_cached_prefix" and not (
        block_size <= cached_tokens < prompt_tokens
    ):
        return "INVALID", "partial_cached_prefix_not_verified"
    return "VALID", None


def resolve_cached_tokens(
    cache_state: str,
    reported_cached_tokens: int | None,
    *,
    cache_clear_verified: bool,
) -> tuple[int | None, str]:
    if reported_cached_tokens is not None:
        return reported_cached_tokens, "sglang_usage"
    if cache_state == "cold" and cache_clear_verified:
        # SGLang 0.5.6.post2 omits prompt_tokens_details when the value is zero.
        return 0, "verified_zero_after_flush"
    return None, "unavailable"


async def run_point(
    point: dict[str, Any],
    *,
    config: dict[str, Any],
    tokenizer: BaseTokenizerAdapter,
    client: BenchmarkHTTPClient,
) -> dict[str, Any]:
    worker_id = "sglang-4co-a"
    worker_url, gpu_id = WORKERS[worker_id]
    gateway_url = str(config["gateway_url"])
    before = await flush_worker_and_wait(
        worker_url,
        gateway_url,
        worker_id,
        timeout=float(config["event_visibility_poll_timeout_seconds"]),
    )
    before_worker = before["workers"][worker_id]
    warm, measured = build_items(tokenizer, point)
    if warm is not None:
        warm_record = await client.send(
            warm,
            mode="calibration_warmup",
            scheduled_time=time.monotonic(),
        )
        if not warm_record.successful:
            raise RuntimeError("cache-state warm-up request failed")
        warm_health = await wait_for_snapshot(
            gateway_url,
            worker_id,
            before_worker.get("last_snapshot_publish_monotonic"),
            timeout=float(config["event_visibility_poll_timeout_seconds"]),
        )
        before_worker = warm_health.get("workers", {}).get(
            worker_id, before_worker
        )
    stop = asyncio.Event()
    gpu_task = asyncio.create_task(
        sample_gpu(
            gpu_id,
            stop,
            float(config["gpu_sample_interval_seconds"]),
        )
    )
    try:
        record = await client.send(
            measured,
            mode="kv_cost_calibration",
            scheduled_time=time.monotonic(),
        )
    finally:
        stop.set()
        gpu_samples = await gpu_task
    if point["cache_state"] == "fully_cached_prefix":
        after = await prefix_health(gateway_url)
    else:
        after = await wait_for_snapshot(
            gateway_url,
            worker_id,
            before_worker.get("last_snapshot_publish_monotonic"),
            timeout=float(config["event_visibility_poll_timeout_seconds"]),
        )
    after_worker = after.get("workers", {}).get(worker_id, {})
    cache_clear_verified = (
        before.get("event_confirmed_blocks", {}).get(worker_id) == 0
    )
    cached_tokens, cached_tokens_source = resolve_cached_tokens(
        point["cache_state"],
        record.reported_cached_tokens,
        cache_clear_verified=cache_clear_verified,
    )
    status, invalid_reason = validate_cache_state(
        point["cache_state"],
        prompt_tokens=record.input_tokens,
        cached_tokens=cached_tokens,
        block_size=int(config["runtime_block_size"]),
    )
    if not record.successful:
        status = "INVALID"
        invalid_reason = record.error_type or "request_failed"
    snapshot_publish = after_worker.get("last_snapshot_publish_monotonic")
    completion = record.end_time
    visibility_delay = (
        max(0.0, float(snapshot_publish) - float(completion))
        if snapshot_publish is not None and completion is not None
        else None
    )
    return {
        **point,
        "sample_class": "cost_calibration",
        "status": status,
        "invalid_reason": invalid_reason,
        "worker_id": worker_id,
        "prompt_tokens": record.input_tokens,
        "cached_tokens": cached_tokens,
        "cached_tokens_source": cached_tokens_source,
        "cache_clear_verified": cache_clear_verified,
        "uncached_tokens": max(
            0, record.input_tokens - int(cached_tokens or 0)
        ),
        "expected_output_tokens": record.expected_output_tokens,
        "output_tokens": record.actual_output_tokens,
        "ttft_seconds": record.ttft,
        "e2e_seconds": record.e2e,
        "http_status": record.http_status,
        "event_confirmed_blocks": after.get(
            "event_confirmed_blocks", {}
        ).get(worker_id),
        "event_visibility": {
            "publisher_timestamp": after_worker.get(
                "last_publisher_timestamp"
            ),
            "subscriber_receive_monotonic": after_worker.get(
                "last_block_stored_receive_monotonic"
            ),
            "snapshot_publish_monotonic": snapshot_publish,
            "request_completion_monotonic": completion,
            "delay_seconds": visibility_delay,
        },
        "gpu": gpu_summary(gpu_samples),
    }


async def run_visibility_probe(
    *,
    worker_id: str,
    mode: str,
    repeat: int,
    config: dict[str, Any],
    tokenizer: BaseTokenizerAdapter,
) -> dict[str, Any]:
    worker_url, _ = WORKERS[worker_id]
    await flush_worker(worker_url)
    gateway_url = str(config["gateway_url"])
    before = await prefix_health(gateway_url)
    before_worker = before["workers"][worker_id]
    concurrency = 1 if mode == "sequential" else 2
    client = BenchmarkHTTPClient(
        HTTPClientConfig(
            url=f"{worker_url}/v1/chat/completions",
            model_name=str(config["model_name"]),
            stream=True,
            temperature=0.0,
            timeout_seconds=float(config["timeout_seconds"]),
            max_connections=concurrency,
            worker_id_hint=worker_id,
        ),
        tokenizer,
    )
    try:
        items = []
        for index in range(concurrency):
            point = {
                "input_len": 256,
                "output_len": 16,
                "cache_state": "cold",
                "repeat": 1_000 + repeat * 10 + index,
            }
            _, item = build_items(tokenizer, point)
            items.append(item)
        records = await asyncio.gather(
            *(
                client.send(
                    item,
                    mode=f"event_visibility_{mode}",
                    scheduled_time=time.monotonic(),
                )
                for item in items
            )
        )
    finally:
        await client.aclose()
    after = await wait_for_snapshot(
        gateway_url,
        worker_id,
        before_worker.get("last_snapshot_publish_monotonic"),
        timeout=float(config["event_visibility_poll_timeout_seconds"]),
    )
    after_worker = after.get("workers", {}).get(worker_id, {})
    published = after_worker.get("last_snapshot_publish_monotonic")
    completion_times = [
        float(record.end_time)
        for record in records
        if record.end_time is not None
    ]
    delays = (
        [max(0.0, float(published) - value) for value in completion_times]
        if published is not None
        else []
    )
    valid = (
        len(completion_times) == concurrency
        and all(record.successful for record in records)
        and published is not None
        and after_worker.get("sequence_gap_count") == 0
        and after_worker.get("duplicate_count") == 0
        and after_worker.get("out_of_order_count") == 0
    )
    return {
        "sample_class": "event_visibility",
        "status": "VALID" if valid else "INVALID",
        "worker_id": worker_id,
        "mode": mode,
        "repeat": repeat,
        "concurrency": concurrency,
        "request_completion_monotonic": completion_times,
        "publisher_timestamp": after_worker.get(
            "last_publisher_timestamp"
        ),
        "subscriber_receive_monotonic": after_worker.get(
            "last_block_stored_receive_monotonic"
        ),
        "snapshot_publish_monotonic": published,
        "event_visibility_delay_seconds": delays,
        "generation": after_worker.get("generation"),
        "runtime_block_size": after_worker.get("runtime_block_size"),
        "event_confirmed_blocks": after.get(
            "event_confirmed_blocks", {}
        ).get(worker_id),
        "sequence_gap_count": after_worker.get("sequence_gap_count"),
        "duplicate_count": after_worker.get("duplicate_count"),
        "out_of_order_count": after_worker.get("out_of_order_count"),
        "cache_clear_rebuild": True,
    }


async def run_visibility_matrix(
    *,
    state: dict[str, Any],
    state_path: Path,
    config: dict[str, Any],
    tokenizer: BaseTokenizerAdapter,
    args: argparse.Namespace,
) -> None:
    for worker_id in WORKERS:
        for mode in ("sequential", "concurrent_2"):
            normalized_mode = (
                "sequential" if mode == "sequential" else "concurrent"
            )
            for repeat in range(1, 4):
                identifier = (
                    f"visibility|{worker_id}|{normalized_mode}|r{repeat}"
                )
                existing = state["points"].get(identifier)
                if not should_run_point(
                    existing,
                    resume=args.resume,
                    skip_completed=args.skip_completed,
                    rerun_failed=args.rerun_failed,
                ):
                    continue
                checkpoint_point(
                    state,
                    state_path,
                    identifier,
                    "RUNNING",
                    definition={
                        "worker_id": worker_id,
                        "mode": normalized_mode,
                        "repeat": repeat,
                    },
                )
                try:
                    result = await run_visibility_probe(
                        worker_id=worker_id,
                        mode=normalized_mode,
                        repeat=repeat,
                        config=config,
                        tokenizer=tokenizer,
                    )
                    terminal = (
                        "COMPLETED"
                        if result["status"] == "VALID"
                        else "PARTIAL"
                    )
                    checkpoint_point(
                        state,
                        state_path,
                        identifier,
                        terminal,
                        result=result,
                        error=(
                            None
                            if terminal == "COMPLETED"
                            else "event_visibility_probe_invalid"
                        ),
                    )
                    if terminal != "COMPLETED":
                        raise RuntimeError(
                            f"event visibility probe invalid: {identifier}"
                        )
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


def write_samples(result_dir: Path, state: dict[str, Any]) -> None:
    samples = [
        point["result"]
        for point in state["points"].values()
        if point.get("status") == "COMPLETED"
        and isinstance(point.get("result"), dict)
        and point.get("result", {}).get("sample_class")
        == "cost_calibration"
    ]
    path = result_dir / "samples.jsonl"
    temporary = path.with_suffix(".jsonl.tmp")
    temporary.parent.mkdir(parents=True, exist_ok=True)
    temporary.write_text(
        "".join(
            json.dumps(sample, sort_keys=True, separators=(",", ":")) + "\n"
            for sample in sorted(
                samples,
                key=lambda item: (
                    item["phase"],
                    item["input_len"],
                    item["output_len"],
                    item["cache_state"],
                    item["repeat"],
                ),
            )
        ),
        encoding="utf-8",
    )
    temporary.replace(path)


def phase_a_ready(state: dict[str, Any]) -> bool:
    points = [
        point
        for point in state["points"].values()
        if point.get("result", {}).get("phase") == "a"
    ]
    return bool(points) and all(
        point.get("status") == "COMPLETED"
        and point.get("result", {}).get("status") == "VALID"
        for point in points
    )


def runtime_metadata(tokenizer: BaseTokenizerAdapter) -> dict[str, Any]:
    if not isinstance(tokenizer, HuggingFaceTokenizerAdapter):
        raise TypeError("real Hugging Face tokenizer is required")
    fingerprint = TokenizerFingerprint.from_tokenizer(
        tokenizer._tokenizer,
        tokenizer.name,
    )
    context = TokenBlockHasher(16).build_context(
        model_id=tokenizer.name,
        tokenizer_fingerprint=fingerprint,
        lora_id=None,
        tenant_cache_salt=None,
    )
    return {
        "calibration_timestamp": datetime.now(timezone.utc).isoformat(),
        "image_id": IMAGE_ID,
        "model_fingerprint": context.model_fingerprint,
        "tokenizer_fingerprint": fingerprint.digest,
        "sglang_version": read_sglang_version(),
        "runtime_block_size": 16,
    }


def read_sglang_version() -> str:
    name = "llm-servelab-sglang-4co-a"
    labels = subprocess.run(
        [
            "docker",
            "container",
            "inspect",
            name,
            "--format",
            '{{index .Config.Labels "com.llm-servelab.project"}}|'
            '{{index .Config.Labels "com.llm-servelab.owner"}}|'
            '{{index .Config.Labels "com.llm-servelab.stage"}}',
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if labels != "LLM-ServeLab|chyan|prompt-4co":
        raise RuntimeError("4CO container ownership labels do not match")
    return subprocess.run(
        [
            "docker",
            "exec",
            name,
            "python3",
            "-c",
            "import sglang; print(sglang.__version__)",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


async def main() -> int:
    args = parse_args()
    config = load_config(ROOT / args.config)
    state_path = ROOT / args.state
    state = (
        load_run_state(state_path, schema_version=STATE_SCHEMA)
        if args.resume
        else load_run_state(Path("/nonexistent"), schema_version=STATE_SCHEMA)
    )
    if args.resume:
        recover_interrupted_points(state)
    if "run_id" not in state:
        state["run_id"] = (
            "4co-g1-calibration-"
            + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        )
    state["config"] = args.config
    result_dir = ROOT / "benchmark/results" / state["run_id"]
    result_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(state_path, state)
    tokenizer = create_tokenizer(str(config["tokenizer"]))
    gateway: asyncio.subprocess.Process | None = None
    client: BenchmarkHTTPClient | None = None
    try:
        gateway = await start_gateway(
            "configs/server-sglang-4co-shadow.yaml",
            ROOT / "runtime/4co/logs/calibration-gateway.log",
        )
        await bootstrap_event_sources(config)
        initial_health = await wait_event_health(str(config["gateway_url"]))
        state["initial_event_health"] = initial_health
        atomic_write_json(state_path, state)
        client = BenchmarkHTTPClient(
            HTTPClientConfig(
                url=str(config["worker_url"])
                + "/v1/chat/completions",
                model_name=str(config["model_name"]),
                stream=bool(config["stream"]),
                temperature=float(config["temperature"]),
                timeout_seconds=float(config["timeout_seconds"]),
                max_connections=4,
                worker_id_hint="sglang-4co-a",
            ),
            tokenizer,
        )
        for point in point_matrix(config, args.phase):
            identifier = point_id(point)
            existing = state["points"].get(identifier)
            if not should_run_point(
                existing,
                resume=args.resume,
                skip_completed=args.skip_completed,
                rerun_failed=args.rerun_failed,
            ):
                continue
            if point["phase"] == "b" and not phase_a_ready(state):
                raise RuntimeError(
                    "phase B requires every phase A point to be VALID"
                )
            checkpoint_point(
                state,
                state_path,
                identifier,
                "RUNNING",
                definition=point,
            )
            try:
                result = await run_point(
                    point,
                    config=config,
                    tokenizer=tokenizer,
                    client=client,
                )
                terminal = (
                    "COMPLETED"
                    if result["status"] == "VALID"
                    else "PARTIAL"
                )
                checkpoint_point(
                    state,
                    state_path,
                    identifier,
                    terminal,
                    result=result,
                    error=result.get("invalid_reason"),
                )
                write_samples(result_dir, state)
                if terminal != "COMPLETED":
                    raise RuntimeError(
                        f"calibration validity failed: {identifier}: "
                        f"{result.get('invalid_reason')}"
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
        valid_samples = [
            point["result"]
            for point in state["points"].values()
            if point.get("status") == "COMPLETED"
            and point.get("result", {}).get("status") == "VALID"
            and point.get("result", {}).get("sample_class")
            == "cost_calibration"
        ]
        model = fit_kv_cost_model(
            valid_samples,
            metadata=runtime_metadata(tokenizer),
        )
        atomic_write_json(ROOT / args.model_output, model)
        await run_visibility_matrix(
            state=state,
            state_path=state_path,
            config=config,
            tokenizer=tokenizer,
            args=args,
        )
        visibility_results = [
            point["result"]
            for point in state["points"].values()
            if point.get("status") == "COMPLETED"
            and point.get("result", {}).get("sample_class")
            == "event_visibility"
        ]
        state["generation_reset_probe"] = (
            "UNIT_VERIFIED_ONLY_CONTAINER_RESTART_DISALLOWED_BY_G1_SAFETY"
        )
        state["model_output"] = args.model_output
        state["valid_sample_count"] = len(valid_samples)
        state["visibility_probe_count"] = len(visibility_results)
        state["fit"] = model["fit"]
        visibility_delays = [
            float(delay)
            for result in visibility_results
            for delay in result.get("event_visibility_delay_seconds", [])
        ]
        state["event_visibility"] = {
            "unit": "seconds",
            "sample_count": len(visibility_delays),
            "p50": percentile(visibility_delays, 50),
            "p90": percentile(visibility_delays, 90),
            "p95": percentile(visibility_delays, 95),
            "p99": percentile(visibility_delays, 99),
            "max": max(visibility_delays)
            if visibility_delays
            else None,
        }
        state["final_event_health"] = await prefix_health(
            str(config["gateway_url"])
        )
        atomic_write_json(state_path, state)
        atomic_write_json(
            result_dir / "summary.json",
            {
                "schema_version": STATE_SCHEMA,
                "run_id": state["run_id"],
                "valid_sample_count": len(valid_samples),
                "fit": model["fit"],
                "training_range": model["training_range"],
                "confidence": model["confidence"],
                "event_visibility": state["event_visibility"],
                "visibility_probe_count": len(visibility_results),
                "event_health": state["final_event_health"],
            },
        )
        print(
            json.dumps(
                {
                    "run_id": state["run_id"],
                    "valid_samples": len(valid_samples),
                    "mae_ms": model["fit"]["mae_ms"],
                    "p90_error_ms": model["fit"][
                        "p90_absolute_error_ms"
                    ],
                },
                sort_keys=True,
            )
        )
        return 0
    finally:
        if client is not None:
            await client.aclose()
        await stop_gateway(gateway)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
