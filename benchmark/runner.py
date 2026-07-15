from __future__ import annotations

import asyncio
import json
import signal
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import httpx

from benchmark.arrival import execute_closed_loop, generate_arrival_offsets
from benchmark.client import BenchmarkHTTPClient, HTTPClientConfig
from benchmark.manifest import build_manifest
from benchmark.metrics import summarize_records
from benchmark.observability import RunObserver, write_observation_samples
from benchmark.records import RequestRecord, TokenTimestampPolicy, WorkloadItem
from benchmark.report import render_markdown_report
from benchmark.slo import SLOConfig
from benchmark.storage import (
    RESULTS_ROOT,
    ResultStorage,
    create_run_id,
    disk_snapshot,
    validate_results_root,
)
from benchmark.tokenizer import BaseTokenizerAdapter, tokenizer_metadata
from benchmark.validity import evaluate_validity
from benchmark.workloads import WorkloadConfig, build_workload_generator


BenchmarkMode = Literal["closed_loop", "open_loop"]


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    url: str
    mode: BenchmarkMode
    model_name: str
    backend_name: str
    stream: bool
    workload: WorkloadConfig
    temperature: float | None = None
    concurrency: int = 1
    max_concurrency: int = 256
    num_requests: int | None = None
    duration: float | None = None
    request_rate: float | None = None
    arrival_distribution: str = "constant"
    warmup_requests: int = 0
    warmup_duration: float = 0.0
    stabilization_seconds: float = 0.2
    timeout_seconds: float = 60.0
    drain_timeout_seconds: float = 60.0
    token_timestamps: TokenTimestampPolicy = "sampled"
    max_result_size_mb: float = 256.0
    slo: SLOConfig = SLOConfig()
    server_config: Path | None = None
    results_root: Path = RESULTS_ROOT
    observe_gpu_ids: tuple[int, ...] = ()
    observation_interval_seconds: float = 1.0
    runtime_metadata_path: Path | None = None
    worker_id_hint: str | None = None

    def validate(self) -> None:
        if not self.url.startswith(("http://", "https://")):
            raise ValueError("url must start with http:// or https://")
        if self.num_requests is None and self.duration is None:
            raise ValueError("num_requests or duration must be specified")
        if self.num_requests is not None and self.num_requests <= 0:
            raise ValueError("num_requests must be greater than 0")
        if self.duration is not None and self.duration <= 0:
            raise ValueError("duration must be greater than 0")
        if self.mode == "closed_loop" and self.concurrency <= 0:
            raise ValueError("closed_loop concurrency must be greater than 0")
        if self.mode == "open_loop":
            if self.request_rate is None or self.request_rate <= 0:
                raise ValueError("open_loop requires request_rate greater than 0")
            if self.max_concurrency <= 0:
                raise ValueError("max_concurrency must be greater than 0")
        if self.warmup_requests < 0 or self.warmup_duration < 0:
            raise ValueError("warm-up values must be non-negative")
        if self.stabilization_seconds < 0:
            raise ValueError("stabilization_seconds must be non-negative")
        if self.token_timestamps not in ("none", "sampled", "full"):
            raise ValueError("invalid token timestamp policy")
        if self.arrival_distribution not in ("constant", "poisson", "burst"):
            raise ValueError("invalid arrival_distribution")
        if self.workload.input_len <= 0 or self.workload.output_len <= 0:
            raise ValueError("input_len and output_len must be greater than 0")
        if self.workload.prefix_groups <= 0:
            raise ValueError("prefix_groups must be greater than 0")
        if not 0 <= self.workload.prefix_churn_rate <= 1:
            raise ValueError("prefix_churn_rate must be between 0 and 1")
        if self.workload.workload == "jsonl_trace" and self.workload.trace_path is None:
            raise ValueError("jsonl_trace workload requires trace_path")
        if self.max_result_size_mb <= 0:
            raise ValueError("max_result_size_mb must be greater than 0")
        if self.observation_interval_seconds <= 0:
            raise ValueError("observation_interval_seconds must be greater than 0")
        if self.drain_timeout_seconds <= 0:
            raise ValueError("drain_timeout_seconds must be greater than 0")


@dataclass(frozen=True, slots=True)
class BenchmarkRunResult:
    run_id: str
    run_directory: Path
    summary: dict[str, Any]
    manifest: dict[str, Any]
    records: list[RequestRecord]


async def run_benchmark(
    config: BenchmarkConfig,
    tokenizer: BaseTokenizerAdapter,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> BenchmarkRunResult:
    config.validate()
    validate_results_root(config.results_root).mkdir(parents=True, exist_ok=True)
    disk_before = disk_snapshot(config.results_root)
    run_id = create_run_id()
    storage = ResultStorage(
        run_id=run_id,
        results_root=config.results_root,
        max_result_size_mb=config.max_result_size_mb,
    )
    arguments = _config_arguments(config)
    manifest = build_manifest(
        run_id=run_id,
        arguments=arguments,
        result_directory=storage.run_dir,
        tokenizer=tokenizer_metadata(tokenizer),
        backend_name=config.backend_name,
        model_name=config.model_name,
        server_config=config.server_config,
        disk_before=disk_before,
        runtime_metadata=_load_runtime_metadata(config.runtime_metadata_path),
    )
    client = BenchmarkHTTPClient(
        HTTPClientConfig(
            url=config.url,
            model_name=config.model_name,
            stream=config.stream,
            temperature=config.temperature,
            timeout_seconds=config.timeout_seconds,
            max_connections=max(config.concurrency, config.max_concurrency),
            worker_id_hint=config.worker_id_hint,
        ),
        tokenizer,
        transport=transport,
    )
    stop_event = asyncio.Event()
    restore_signals = _install_signal_handlers(stop_event)
    observer = RunObserver(
        config.url,
        gpu_ids=config.observe_gpu_ids,
        sample_interval_seconds=config.observation_interval_seconds,
    )
    try:
        warmup = await _run_warmup(config, tokenizer, client, stop_event)
        manifest["warmup_results"] = warmup
        if (config.warmup_requests or config.warmup_duration) and config.stabilization_seconds:
            await asyncio.sleep(config.stabilization_seconds)

        await observer.start()
        generator = build_workload_generator(config.workload, tokenizer)
        measurement_start = time.monotonic()
        if config.mode == "closed_loop":
            records = await _run_closed_loop(config, generator, client, stop_event)
            offered_duration = None
        else:
            records, offered_duration = await _run_open_loop(
                config, generator, client, stop_event
            )
        measurement_end = time.monotonic()
        duration = config.duration or max(0.0, measurement_end - measurement_start)

        for record in records:
            storage.request_writer.write(record, config.token_timestamps)
        storage.close()
        summary = summarize_records(
            records,
            duration_seconds=duration if duration > 0 else None,
            offered_duration_seconds=offered_duration,
            slo_config=config.slo,
        )
        summary["storage"] = {
            "requests_file": "requests.jsonl.gz",
            "written_records": storage.request_writer.written_records,
            "omitted_records": storage.request_writer.omitted_records,
            "detail_truncated": storage.request_writer.detail_truncated,
            "max_result_size_mb": config.max_result_size_mb,
        }
        summary["validity"] = evaluate_validity(
            summary,
            closed_loop_concurrency=config.concurrency if config.mode == "closed_loop" else None,
        )
        observation = await observer.stop()
        observation["gpu_samples_file"] = "gpu_gateway_samples.json.gz"
        summary["observability"] = observation
        write_observation_samples(
            storage.run_dir / "gpu_gateway_samples.json.gz",
            {
                "gpu_samples": observer.samples,
                "gateway_samples": observer.gateway_samples,
                "event_loop_lag_samples_seconds": observer.event_loop_lag_samples,
            },
        )
        manifest["disk_after"] = disk_snapshot(storage.run_dir)
        storage.write_json("manifest.json", manifest)
        storage.write_json("summary.json", summary)
        storage.write_text("report.md", render_markdown_report(manifest, summary))
        return BenchmarkRunResult(
            run_id=run_id,
            run_directory=storage.run_dir,
            summary=summary,
            manifest=manifest,
            records=records,
        )
    finally:
        restore_signals()
        storage.close()
        if observer._task is not None and not observer._task.done():
            await observer.stop()
        await client.aclose()


async def _run_warmup(
    config: BenchmarkConfig,
    tokenizer: BaseTokenizerAdapter,
    client: BenchmarkHTTPClient,
    stop_event: asyncio.Event,
) -> dict[str, Any]:
    if config.warmup_requests <= 0 and config.warmup_duration <= 0:
        return {"sent": 0, "successful": 0}
    generator = build_workload_generator(config.workload, tokenizer)
    limit = config.warmup_requests if config.warmup_requests > 0 else 1_000_000

    async def send(index: int) -> RequestRecord:
        scheduled = time.monotonic()
        return await client.send(
            generator.next_item(index), mode="warmup", scheduled_time=scheduled
        )

    result = await execute_closed_loop(
        num_requests=limit,
        concurrency=max(1, config.concurrency),
        request_fn=send,
        duration=config.warmup_duration if config.warmup_duration > 0 else None,
        stop_event=stop_event,
    )
    return {
        "sent": len(result.results),
        "successful": sum(record.successful for record in result.results),
    }


async def _run_closed_loop(
    config: BenchmarkConfig,
    generator: Any,
    client: BenchmarkHTTPClient,
    stop_event: asyncio.Event,
) -> list[RequestRecord]:
    limit = config.num_requests if config.num_requests is not None else 1_000_000_000

    async def send(index: int) -> RequestRecord:
        scheduled = time.monotonic()
        return await client.send(
            generator.next_item(index), mode=config.mode, scheduled_time=scheduled
        )

    result = await execute_closed_loop(
        num_requests=limit,
        concurrency=config.concurrency,
        request_fn=send,
        duration=config.duration,
        stop_event=stop_event,
    )
    return result.results


async def _run_open_loop(
    config: BenchmarkConfig,
    generator: Any,
    client: BenchmarkHTTPClient,
    stop_event: asyncio.Event,
) -> tuple[list[RequestRecord], float | None]:
    assert config.request_rate is not None
    offsets = generate_arrival_offsets(
        request_rate=config.request_rate,
        distribution=config.arrival_distribution,  # type: ignore[arg-type]
        seed=config.workload.seed,
        num_requests=config.num_requests,
        duration=config.duration,
    )
    start = time.monotonic()
    records: list[RequestRecord] = []
    active: dict[asyncio.Task[RequestRecord], WorkloadItem] = {}

    async def collect_finished() -> None:
        finished = {task for task in active if task.done()}
        for task in finished:
            active.pop(task)
            records.append(await task)

    for index, offset in enumerate(offsets):
        if stop_event.is_set():
            break
        target = start + offset
        delay = target - time.monotonic()
        if delay > 0:
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=delay)
                if stop_event.is_set():
                    break
            except asyncio.TimeoutError:
                pass
        await collect_finished()
        item = generator.next_item(index)
        if len(active) >= config.max_concurrency:
            dropped = _dropped_record(item, config.mode, target)
            records.append(dropped)
            continue
        task = asyncio.create_task(client.send(item, mode=config.mode, scheduled_time=target))
        active[task] = item
    if active:
        done, pending = await asyncio.wait(active, timeout=config.drain_timeout_seconds)
        for task in done:
            records.append(await task)
        for task in pending:
            task.cancel()
        if pending:
            cancelled = await asyncio.gather(*pending, return_exceptions=True)
            for item, value in zip((active[task] for task in pending), cancelled):
                if isinstance(value, RequestRecord):
                    value.drain_timed_out = True
                    value.error_type = "drain_timeout"
                    value.response_completed = False
                    value.finalize()
                    records.append(value)
                else:
                    records.append(_drain_timeout_record(item, config.mode, time.monotonic()))
    offered_duration = config.duration
    if offered_duration is None and offsets:
        offered_duration = max(offsets[-1], 1.0 / config.request_rate)
    return records, offered_duration


def _drain_timeout_record(item: WorkloadItem, mode: str, now: float) -> RequestRecord:
    record = _dropped_record(item, mode, now)
    record.client_dropped = False
    record.drain_timed_out = True
    record.cancelled = True
    record.cancellation_time = now
    record.error_type = "drain_timeout"
    record.error_message = "Request exceeded the per-run drain deadline"
    record.end_time = now
    record.finalize()
    return record


def _dropped_record(item: WorkloadItem, mode: str, scheduled: float) -> RequestRecord:
    record = RequestRecord(
        request_id=item.request_id,
        workload=item.workload,
        mode=mode,
        stream=False,
        scheduled_time=scheduled,
        client_dropped=True,
        error_type="client_backpressure_drop",
        error_message="Client max_concurrency reached at scheduled send time",
        input_tokens=item.input_tokens,
        expected_output_tokens=item.expected_output_tokens,
        shared_prefix_id=item.shared_prefix_id,
        expected_shared_prefix_tokens=item.expected_shared_prefix_tokens,
        session_id=item.session_id,
        turn_id=item.turn_id,
        prompt_hash=item.prompt_hash,
    )
    record.finalize()
    return record


def _install_signal_handlers(stop_event: asyncio.Event):
    loop = asyncio.get_running_loop()
    installed: list[signal.Signals] = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
            installed.append(sig)
        except (NotImplementedError, RuntimeError):
            pass

    def restore() -> None:
        for sig in installed:
            loop.remove_signal_handler(sig)

    return restore


def _config_arguments(config: BenchmarkConfig) -> dict[str, Any]:
    data = asdict(config)
    workload = data.pop("workload")
    slo = data.pop("slo")
    data.update(workload)
    data["slo_ttft_seconds"] = slo["ttft_seconds"]
    data["slo_tpot_seconds"] = slo["tpot_seconds"]
    data["slo_e2e_seconds"] = slo["e2e_seconds"]
    return data


def _load_runtime_metadata(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    if not path.is_file():
        raise ValueError(f"Runtime metadata file does not exist: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Runtime metadata must be a JSON object")
    return payload
