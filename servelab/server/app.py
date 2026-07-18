from __future__ import annotations

import argparse
import asyncio
import json
import os
import resource
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import ValidationError
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from servelab.backends.mock_backend import MockBackend
from servelab.core.engine import LLMEngine
from servelab.core.metrics import Metrics
from servelab.core.scheduler import FCFSScheduler
from servelab.prefix.block_hasher import TokenBlockHasher
from servelab.prefix.directory import PrefixDirectory
from servelab.prefix.metrics import PrefixMetrics
from servelab.prefix.shadow import ShadowPrefixAnalyzer
from servelab.prefix.sglang_event_source import (
    SGLangEventDirectoryBridge,
    SGLangKVEventSource,
)
from servelab.prefix.event_health import EventHealthTracker
from servelab.prefix.tokenizer import (
    HuggingFacePromptTokenizer,
    UnavailablePromptTokenizer,
)
from servelab.prefix.types import BlockSizeSource, DirectoryMode, ShadowDecision
from servelab.predictor.analytical import (
    AnalyticalLatencyPredictor,
    AnalyticalModel,
)
from servelab.predictor.features import (
    NvidiaSMISampleProvider,
    RequestFeatureBuilder,
    WorkerFeatureStore,
)
from servelab.predictor.metrics import PredictionMetrics
from servelab.predictor.online_linear import OnlineLinearPredictor
from servelab.predictor.persistence import PredictorModelStore
from servelab.predictor.registry import PredictorRegistry
from servelab.predictor.shadow import (
    AsyncPredictionDiagnosticRecorder,
    PredictionTicket,
    ShadowPredictorRuntime,
)
from servelab.predictor.types import RequestFeatures, ShadowPrediction
from servelab.router import Router
from servelab.router.canary import PrefixRoutingMode
from servelab.router.decisions import RoutingDecision
from servelab.router.diagnostics import AsyncRouterDiagnosticRecorder
from servelab.router.live_prefix import (
    LivePrefixRoutingRuntime,
    LiveRoutingResult,
    LiveShadowDecision,
)
from servelab.router.load_and_prefix import LoadAndPrefixCostModel, LoadAndPrefixRouter
from servelab.router.prefix_affinity import PrefixAffinityRouter
from servelab.server.schemas import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseMessage,
    ChatCompletionUsage,
)
from servelab.server.streaming import chat_completion_chunk, sse_done, sse_json
from servelab.utils.config import (
    AppConfig,
    PredictorConfig,
    WorkerFleetConfig,
    load_config,
)
from servelab.utils.logger import configure_logging
from servelab.workers.base import BaseWorkerClient, WorkerStream
from servelab.workers.errors import WorkerClientError
from servelab.workers.health_monitor import WorkerHealthMonitor
from servelab.workers.registry import WorkerRegistry
from servelab.workers.sglang_client import SGLangWorkerClient
from servelab.workers.state import WorkerState


@dataclass(slots=True)
class _FleetLimiter:
    maximum: int
    _active: int = 0
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def try_acquire(self) -> bool:
        async with self._lock:
            if self._active >= self.maximum:
                return False
            self._active += 1
            return True

    async def release(self) -> None:
        async with self._lock:
            self._active = max(0, self._active - 1)


@dataclass(slots=True)
class _FleetRuntime:
    registry: WorkerRegistry
    router: Router
    monitor: WorkerHealthMonitor
    limiter: _FleetLimiter
    shadow: ShadowPrefixAnalyzer | None = None
    live_prefix: LivePrefixRoutingRuntime | None = None
    predictor: ShadowPredictorRuntime | None = None
    request_feature_builder: RequestFeatureBuilder | None = None
    trusted_predictor_token_headers: bool = True


def create_app(
    config_path: str | Path | None = None,
    config: AppConfig | None = None,
    worker_client: BaseWorkerClient | None = None,
    fleet_clients: dict[str, BaseWorkerClient] | None = None,
    shadow_analyzer: ShadowPrefixAnalyzer | None = None,
) -> FastAPI:
    app_config = config or load_config(config_path)
    configure_logging(app_config.server.log_level)
    gateway_metrics = Metrics()
    engine, configured_worker, fleet = _build_runtime(
        app_config,
        gateway_metrics,
        worker_client=worker_client,
        fleet_clients=fleet_clients,
        shadow_analyzer=shadow_analyzer,
    )
    worker = configured_worker

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if fleet is not None:
            if fleet.live_prefix is not None:
                await fleet.live_prefix.start()
            await fleet.monitor.start()
            if fleet.predictor is not None:
                await fleet.predictor.start()
        yield
        if fleet is not None:
            if fleet.predictor is not None:
                await fleet.predictor.stop()
            await fleet.monitor.stop()
            if fleet.live_prefix is not None:
                await fleet.live_prefix.stop()
            await fleet.registry.aclose()
        if engine is not None:
            await engine.shutdown()
        if worker is not None:
            await worker.aclose()

    app = FastAPI(title="llm-servelab", version="0.1.0", lifespan=lifespan)
    app.state.config = app_config
    app.state.engine = engine
    app.state.worker = worker
    app.state.fleet = fleet
    app.state.shadow_prefix_analyzer = fleet.shadow if fleet is not None else None
    app.state.live_prefix_runtime = fleet.live_prefix if fleet is not None else None
    app.state.shadow_predictor_runtime = fleet.predictor if fleet is not None else None

    @app.get("/health")
    async def health() -> dict[str, str]:
        if fleet is not None:
            if not await fleet.registry.healthy_workers():
                gateway_metrics.inc_no_healthy_worker()
                raise HTTPException(status_code=503, detail="No healthy workers available")
        elif worker is not None:
            try:
                await worker.health()
            except WorkerClientError:
                gateway_metrics.set_worker_health(worker.worker_id, False)
                raise HTTPException(status_code=503, detail="Configured worker is unavailable")
            gateway_metrics.set_worker_health(worker.worker_id, True)
        return {"status": "ok"}

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/_servelab/benchmark/reset")
    async def reset_benchmark_observation() -> dict[str, object]:
        if fleet is None:
            return {"reset": False, "reason": "worker_fleet_not_configured"}
        states = await fleet.registry.reset_run_metrics()
        return {"reset": True, "workers": [_worker_state_payload(state) for state in states]}

    @app.get("/_servelab/benchmark/workers")
    async def benchmark_worker_observation() -> dict[str, object]:
        if fleet is None:
            return {"workers": []}
        states = await fleet.registry.snapshots()
        return {"workers": [_worker_state_payload(state) for state in states]}

    @app.get("/_servelab/benchmark/process")
    async def benchmark_process_observation() -> dict[str, float | int]:
        usage = resource.getrusage(resource.RUSAGE_SELF)
        return {
            "pid": os.getpid(),
            "process_cpu_seconds": usage.ru_utime + usage.ru_stime,
            "rss_bytes": _process_rss_bytes(),
            "timestamp_monotonic": time.monotonic(),
        }

    @app.get("/_servelab/prefix/health")
    async def prefix_health() -> dict[str, object]:
        if fleet is None or fleet.live_prefix is None:
            return {"enabled": False, "workers": {}}
        status = await fleet.live_prefix.status_snapshot()
        return {
            "enabled": True,
            "mode": fleet.live_prefix.mode.value,
            "policy": fleet.live_prefix.policy,
            "canary_enabled": fleet.live_prefix.guard.enabled,
            "canary_disable_reason": fleet.live_prefix.guard.disable_reason,
            **status,
        }

    @app.get("/_servelab/predictor/status")
    async def predictor_status() -> dict[str, object]:
        if fleet is None or fleet.predictor is None:
            return {"enabled": False}
        return fleet.predictor.status()

    @app.get("/v1/models")
    async def list_models() -> Response:
        if fleet is not None:
            workers = await fleet.registry.healthy_workers()
            if not workers:
                gateway_metrics.inc_no_healthy_worker()
                raise HTTPException(status_code=503, detail="No healthy workers available")
            selected = min(workers, key=lambda state: state.worker_id)
            try:
                payload = await fleet.registry.get(selected.worker_id).list_models()
            except WorkerClientError as exc:
                gateway_metrics.inc_upstream_error(selected.worker_id, exc.error_type)
                raise HTTPException(status_code=exc.status_code, detail=exc.error_type) from exc
            return JSONResponse(payload)
        if worker is None:
            return JSONResponse(
                {
                    "object": "list",
                    "data": [
                        {
                            "id": "mock-llm",
                            "object": "model",
                            "owned_by": "llm-servelab",
                        }
                    ],
                }
            )
        try:
            payload = await worker.list_models()
        except WorkerClientError as exc:
            gateway_metrics.set_worker_health(worker.worker_id, False)
            gateway_metrics.inc_upstream_error(worker.worker_id, exc.error_type)
            raise HTTPException(status_code=exc.status_code, detail=exc.error_type) from exc
        gateway_metrics.set_worker_health(worker.worker_id, True)
        return JSONResponse(payload)

    @app.post("/v1/chat/completions")
    async def chat_completions(http_request: Request):
        payload = await _validated_chat_payload(http_request)
        request = ChatCompletionRequest(**payload)
        if fleet is not None:
            request_features = (
                fleet.request_feature_builder.from_headers(
                    (
                        http_request.headers
                        if fleet.trusted_predictor_token_headers
                        else {}
                    ),
                    payload,
                    exact_matched_prefix_tokens=0,
                    prefix_features_healthy=False,
                )
                if fleet.request_feature_builder is not None
                else None
            )
            return await _proxy_fleet_completion(
                fleet=fleet,
                metrics=gateway_metrics,
                payload=payload,
                request_id=_request_id(http_request),
                request_features=request_features,
            )
        if worker is not None:
            return await _proxy_worker_completion(
                worker=worker,
                metrics=gateway_metrics,
                payload=payload,
                request_id=_request_id(http_request),
            )

        if engine is None:
            raise RuntimeError("No inference backend is configured")
        if request.stream:
            return StreamingResponse(
                _stream_chat(engine, request),
                media_type="text/event-stream",
            )

        output = await engine.complete(
            model=request.model,
            messages=request.message_dicts(),
            max_tokens=request.max_tokens,
        )
        return ChatCompletionResponse(
            id=output.request_id,
            created=output.created,
            model=output.model,
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=ChatCompletionResponseMessage(content=output.text),
                )
            ],
            usage=ChatCompletionUsage(
                prompt_tokens=output.prompt_tokens,
                completion_tokens=output.completion_tokens,
                total_tokens=output.total_tokens,
            ),
        )

    return app


def _build_runtime(
    config: AppConfig,
    metrics: Metrics,
    *,
    worker_client: BaseWorkerClient | None,
    fleet_clients: dict[str, BaseWorkerClient] | None,
    shadow_analyzer: ShadowPrefixAnalyzer | None,
) -> tuple[LLMEngine | None, BaseWorkerClient | None, _FleetRuntime | None]:
    if config.scheduler.type != "fcfs":
        raise ValueError(f"Unsupported scheduler type: {config.scheduler.type}")

    if config.backend.type == "sglang_worker":
        if config.worker is None:
            raise ValueError("sglang_worker backend requires a worker configuration")
        return None, worker_client or SGLangWorkerClient(config.worker), None
    if config.backend.type == "worker_fleet":
        if config.fleet is None:
            raise ValueError("worker_fleet backend requires a fleet configuration")
        return None, None, _build_fleet_runtime(
            config.fleet,
            metrics,
            fleet_clients,
            prefix_config=config.prefix,
            predictor_config=config.predictor,
            shadow_analyzer=shadow_analyzer,
        )
    if config.backend.type != "mock":
        raise ValueError(f"Unsupported backend type: {config.backend.type}")

    backend = MockBackend(token_delay_ms=config.backend.mock_token_delay_ms)
    scheduler = FCFSScheduler(max_batch_size=config.scheduler.max_batch_size)
    return LLMEngine(backend=backend, scheduler=scheduler, metrics=Metrics()), None, None


def _build_fleet_runtime(
    config: WorkerFleetConfig,
    metrics: Metrics,
    supplied_clients: dict[str, BaseWorkerClient] | None,
    *,
    prefix_config: object,
    predictor_config: PredictorConfig,
    shadow_analyzer: ShadowPrefixAnalyzer | None,
) -> _FleetRuntime:
    from servelab.utils.config import PrefixConfig

    assert isinstance(prefix_config, PrefixConfig)
    supplied_clients = supplied_clients or {}
    configured_ids = {worker.worker_id for worker in config.workers}
    unknown_ids = set(supplied_clients) - configured_ids
    if unknown_ids:
        raise ValueError(f"Fleet clients have unknown worker IDs: {sorted(unknown_ids)}")
    entries = [
        (
            worker_config,
            supplied_clients.get(worker_config.worker_id)
            or SGLangWorkerClient(worker_config),
        )
        for worker_config in config.workers
    ]
    registry = WorkerRegistry(
        entries,
        on_state_change=lambda state: metrics.observe_fleet_worker_state(
            state.worker_id,
            state.is_healthy,
            state.active_requests,
            state.active_requests_peak,
        ),
    )
    if shadow_analyzer is None and prefix_config.shadow_enabled:
        prefix_metrics = PrefixMetrics()
        mode = {
            "exact": DirectoryMode.EXACT,
            "trace_replay": DirectoryMode.TRACE_REPLAY,
        }.get(prefix_config.directory_mode, DirectoryMode.APPROXIMATE)
        block_source = (
            BlockSizeSource.BACKEND_VERIFIED
            if prefix_config.block_size_source == "backend_verified"
            else BlockSizeSource.ESTIMATED
        )
        shadow_analyzer = ShadowPrefixAnalyzer(
            directory=PrefixDirectory(
                max_blocks=prefix_config.max_blocks,
                default_ttl_seconds=prefix_config.directory_ttl_seconds,
                mode=mode,
                metrics=prefix_metrics,
            ),
            hasher=TokenBlockHasher(
                prefix_config.block_size,
                block_size_source=block_source,
            ),
            tokenizer=UnavailablePromptTokenizer(prefix_config.model_id),
            model_id=prefix_config.model_id,
            enabled=True,
            timeout_ms=prefix_config.shadow_timeout_ms,
            approximate_ttl_seconds=prefix_config.directory_ttl_seconds,
            metrics=prefix_metrics,
        )
    elif shadow_analyzer is not None:
        shadow_analyzer.enabled = prefix_config.shadow_enabled

    predictor = _build_predictor_runtime(
        registry,
        predictor_config,
    )
    return _FleetRuntime(
        registry=registry,
        router=Router(config.routing_policy),
        monitor=WorkerHealthMonitor(registry, config.health),
        limiter=_FleetLimiter(maximum=config.max_gateway_concurrency),
        shadow=shadow_analyzer,
        live_prefix=_build_live_prefix_runtime(
            config,
            prefix_config,
        ),
        predictor=predictor,
        request_feature_builder=(
            RequestFeatureBuilder() if predictor is not None else None
        ),
        trusted_predictor_token_headers=(
            predictor_config.trusted_token_headers
        ),
    )


def _build_predictor_runtime(
    worker_registry: WorkerRegistry,
    config: PredictorConfig,
) -> ShadowPredictorRuntime | None:
    if not config.enabled:
        return None
    try:
        analytical_model = AnalyticalModel.from_kv_artifact(
            config.cost_model_path
        )
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        analytical_model = None
    analytical = AnalyticalLatencyPredictor(
        analytical_model,
        slo_ttft_ms=config.slo_ttft_ms,
        slo_e2e_ms=config.slo_e2e_ms,
        feature_stale_after_ms=config.feature_stale_after_ms,
    )
    online = (
        OnlineLinearPredictor(
            mode="residual" if config.predictor_type == "hybrid" else "direct",
            window_size=config.online_window_size,
            min_samples=config.online_min_samples,
            l2_regularization=config.online_l2_regularization,
            refit_interval_seconds=config.online_refit_interval_seconds,
            slo_ttft_ms=config.slo_ttft_ms,
            slo_e2e_ms=config.slo_e2e_ms,
            feature_stale_after_ms=config.feature_stale_after_ms,
        )
        if config.predictor_type in {"online", "hybrid"}
        else None
    )
    feature_store = WorkerFeatureStore(
        worker_registry,
        refresh_interval_seconds=config.feature_refresh_interval_ms / 1_000.0,
        gpu_sample_interval_seconds=config.gpu_sample_interval_ms / 1_000.0,
        gpu_provider=(
            NvidiaSMISampleProvider() if config.gpu_sampling_enabled else None
        ),
    )
    return ShadowPredictorRuntime(
        registry=PredictorRegistry(
            analytical,
            online,
            mode=config.predictor_type,  # type: ignore[arg-type]
        ),
        feature_store=feature_store,
        analytical=analytical,
        online=online,
        metrics=PredictionMetrics(),
        diagnostics=AsyncPredictionDiagnosticRecorder(
            output_path=(
                Path(config.diagnostic_output_path)
                if config.diagnostic_output_path
                else None
            ),
            sample_rate=config.diagnostic_sample_rate,
            queue_capacity=config.diagnostic_queue_capacity,
        ),
        model_store=PredictorModelStore(config.model_path),
    )


def _build_live_prefix_runtime(
    fleet_config: WorkerFleetConfig,
    prefix_config: object,
) -> LivePrefixRoutingRuntime | None:
    from servelab.utils.config import PrefixConfig

    assert isinstance(prefix_config, PrefixConfig)
    if not prefix_config.live_event_enabled:
        return None
    if prefix_config.tokenizer_path is None:
        raise ValueError("prefix.tokenizer_path is required for live KV routing")
    missing_endpoints = [
        worker.worker_id
        for worker in fleet_config.workers
        if not worker.kv_event_endpoint
    ]
    if missing_endpoints:
        raise ValueError(
            f"live KV routing requires event endpoints for: {missing_endpoints}"
        )
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "transformers is required for live backend-compatible tokenization"
        ) from exc
    tokenizer_impl = AutoTokenizer.from_pretrained(
        prefix_config.tokenizer_path,
        local_files_only=True,
        trust_remote_code=True,
    )
    tokenizer = HuggingFacePromptTokenizer(
        tokenizer_impl,
        prefix_config.model_id,
        cache_capacity=prefix_config.tokenizer_cache_capacity,
        cache_ttl_seconds=prefix_config.tokenizer_cache_ttl_seconds,
    )
    prefix_metrics = PrefixMetrics()
    directory = PrefixDirectory(
        max_blocks=prefix_config.max_blocks,
        default_ttl_seconds=prefix_config.directory_ttl_seconds,
        mode=DirectoryMode.EXACT,
        metrics=prefix_metrics,
    )
    sources: dict[str, SGLangKVEventSource] = {}
    bridges: dict[str, SGLangEventDirectoryBridge] = {}
    health: dict[str, EventHealthTracker] = {}
    for worker in fleet_config.workers:
        tracker = EventHealthTracker(worker.worker_id)
        bridge = SGLangEventDirectoryBridge(
            worker_id=worker.worker_id,
            directory=directory,
            health=tracker,
            model_id=prefix_config.model_id,
            tokenizer_fingerprint=tokenizer.fingerprint,
            tenant_cache_salt=None,
            exact_ttl_seconds=prefix_config.directory_ttl_seconds,
        )
        health[worker.worker_id] = tracker
        bridges[worker.worker_id] = bridge
        assert worker.kv_event_endpoint is not None
        sources[worker.worker_id] = SGLangKVEventSource(
            endpoint=worker.kv_event_endpoint,
            topic=worker.kv_event_topic,
            bridge=bridge,
            health=tracker,
            metrics=prefix_metrics,
        )
    cost_model_available = True
    if prefix_config.cost_model_path:
        try:
            cost_model = LoadAndPrefixCostModel.from_artifact(
                prefix_config.cost_model_path,
                active_request_cost_seconds=(
                    prefix_config.active_request_cost_seconds
                ),
                queued_request_cost_seconds=(
                    prefix_config.queued_request_cost_seconds
                ),
            )
        except (OSError, TypeError, ValueError, KeyError):
            cost_model_available = False
            cost_model = LoadAndPrefixCostModel(
                active_request_cost_seconds=(
                    prefix_config.active_request_cost_seconds
                ),
                queued_request_cost_seconds=(
                    prefix_config.queued_request_cost_seconds
                ),
                stale_base_penalty_seconds=(
                    prefix_config.active_request_cost_seconds
                ),
                stale_age_penalty_seconds_per_second=0.01,
                low_confidence_penalty_seconds=(
                    prefix_config.active_request_cost_seconds
                ),
                error_penalty_seconds=(
                    2.0 * prefix_config.active_request_cost_seconds
                ),
            )
    else:
        cost_model = LoadAndPrefixCostModel(
            active_request_cost_seconds=(
                prefix_config.active_request_cost_seconds
            ),
            queued_request_cost_seconds=(
                prefix_config.queued_request_cost_seconds
            ),
            stale_base_penalty_seconds=(
                prefix_config.active_request_cost_seconds
            ),
            stale_age_penalty_seconds_per_second=0.01,
            low_confidence_penalty_seconds=(
                prefix_config.active_request_cost_seconds
            ),
            error_penalty_seconds=(
                2.0 * prefix_config.active_request_cost_seconds
            ),
        )
    return LivePrefixRoutingRuntime(
        directory=directory,
        tokenizer=tokenizer,
        model_id=prefix_config.model_id,
        sources=sources,
        bridges=bridges,
        health=health,
        mode=PrefixRoutingMode(prefix_config.routing_mode),
        policy=prefix_config.active_policy,
        prefix_router=PrefixAffinityRouter(),
        load_router=LoadAndPrefixRouter(cost_model),
        canary_fraction=prefix_config.canary_fraction,
        decision_timeout_seconds=prefix_config.router_decision_timeout_ms / 1000,
        prefill_tokens_per_second=prefix_config.prefill_tokens_per_second,
        decode_tokens_per_second=prefix_config.decode_tokens_per_second,
        canary_slo_seconds=prefix_config.canary_slo_seconds,
        min_matched_blocks=prefix_config.min_matched_blocks,
        min_matched_tokens=prefix_config.min_matched_tokens,
        min_estimated_prefill_saving_ms=(
            prefix_config.min_estimated_prefill_saving_ms
        ),
        cleanup_interval_seconds=(
            prefix_config.directory_cleanup_interval_seconds
        ),
        cost_model_available=cost_model_available,
        diagnostics=AsyncRouterDiagnosticRecorder(
            output_path=(
                Path(prefix_config.diagnostic_output_path)
                if prefix_config.diagnostic_output_path
                else None
            ),
            sample_rate=prefix_config.diagnostic_sample_rate,
            queue_capacity=prefix_config.diagnostic_queue_capacity,
        ),
        metrics=prefix_metrics,
    )


async def _validated_chat_payload(http_request: Request) -> dict[str, Any]:
    try:
        payload = await http_request.json()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Request body must be valid JSON") from exc
    if not isinstance(payload, dict):
        raise HTTPException(status_code=422, detail="Request body must be a JSON object")
    try:
        ChatCompletionRequest(**payload)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors()) from exc
    return payload


def _request_id(http_request: Request) -> str:
    supplied = http_request.headers.get("x-request-id")
    if supplied and len(supplied) <= 128:
        return supplied
    from uuid import uuid4

    return f"gateway-{uuid4().hex}"


async def _proxy_worker_completion(
    *,
    worker: BaseWorkerClient,
    metrics: Metrics,
    payload: dict[str, Any],
    request_id: str,
):
    stream = bool(payload.get("stream", False))
    mode = "stream" if stream else "non_stream"
    start = time.perf_counter()
    metrics.start_upstream(worker.worker_id)
    try:
        if stream:
            upstream_stream = await worker.generate_stream(payload, request_id)
            metrics.observe_gateway_overhead(
                worker.worker_id, mode, time.perf_counter() - start
            )
            return StreamingResponse(
                _forward_worker_stream(worker, metrics, upstream_stream, start, mode),
                media_type="text/event-stream",
                headers={
                    "X-Request-ID": upstream_stream.request_id,
                    "X-Servelab-Worker-ID": worker.worker_id,
                },
            )

        response = await worker.generate(payload, request_id)
        elapsed = time.perf_counter() - start
        metrics.observe_gateway_overhead(worker.worker_id, mode, elapsed)
        metrics.finish_upstream(worker.worker_id, mode, "success", elapsed)
        return JSONResponse(
            response.payload,
            headers={
                "X-Request-ID": response.request_id,
                "X-Servelab-Worker-ID": worker.worker_id,
            },
        )
    except WorkerClientError as exc:
        elapsed = time.perf_counter() - start
        metrics.finish_upstream(worker.worker_id, mode, "error", elapsed)
        metrics.inc_upstream_error(worker.worker_id, exc.error_type)
        raise HTTPException(status_code=exc.status_code, detail=exc.error_type) from exc


async def _forward_worker_stream(
    worker: BaseWorkerClient,
    metrics: Metrics,
    upstream_stream: WorkerStream,
    start: float,
    mode: str,
):
    status = "success"
    try:
        async for chunk in upstream_stream.iter_bytes():
            yield chunk
    except WorkerClientError as exc:
        status = "error"
        metrics.inc_upstream_error(worker.worker_id, exc.error_type)
        raise
    except Exception:
        status = "error"
        metrics.inc_upstream_error(worker.worker_id, "stream_interrupted")
        raise
    finally:
        await upstream_stream.aclose()
        metrics.finish_upstream(
            worker.worker_id, mode, status, time.perf_counter() - start
        )


async def _proxy_fleet_completion(
    *,
    fleet: _FleetRuntime,
    metrics: Metrics,
    payload: dict[str, Any],
    request_id: str,
    request_features: RequestFeatures | None = None,
):
    if not await fleet.limiter.try_acquire():
        raise HTTPException(status_code=429, detail="Gateway concurrency limit reached")
    metrics.inc_gateway_inflight()
    handed_to_stream = False
    stream = bool(payload.get("stream", False))
    mode = "stream" if stream else "non_stream"
    excluded: set[str] = set()
    previous_worker_id: str | None = None
    previous_reason: str | None = None
    try:
        for attempt in range(2):
            selection = await _acquire_fleet_worker(
                fleet,
                metrics,
                payload,
                excluded,
                stable_session_key=_stable_session_key(payload, request_id),
                request_features=request_features,
            )
            if selection is None:
                metrics.inc_no_healthy_worker()
                raise HTTPException(status_code=503, detail="No healthy workers available")
            (
                worker,
                worker_id,
                routing_headers,
                routing_policy,
                prediction_ticket,
            ) = selection
            if previous_worker_id is not None and previous_reason is not None:
                metrics.inc_fleet_failover(previous_worker_id, worker_id, previous_reason)
                await fleet.registry.record_failover(previous_worker_id)
            started = time.perf_counter()
            metrics.start_upstream(worker_id)
            try:
                if stream:
                    upstream_stream = await worker.generate_stream(payload, request_id)
                    metrics.observe_gateway_overhead(
                        worker_id, mode, time.perf_counter() - started
                    )
                    handed_to_stream = True
                    return StreamingResponse(
                        _forward_fleet_stream(
                            fleet,
                            metrics,
                            worker,
                            worker_id,
                            upstream_stream,
                            started,
                            mode,
                            payload,
                            routing_policy,
                            prediction_ticket,
                        ),
                        media_type="text/event-stream",
                        headers={
                            "X-Request-ID": upstream_stream.request_id,
                            "X-Servelab-Worker-ID": worker_id,
                            **routing_headers,
                        },
                    )

                response = await worker.generate(payload, request_id)
                elapsed = time.perf_counter() - started
                state = await _finish_fleet_attempt(
                    fleet,
                    metrics,
                    worker_id,
                    succeeded=True,
                    latency_seconds=elapsed,
                    mode=mode,
                    routing_policy=routing_policy,
                )
                await _observe_shadow_completion(
                    fleet,
                    payload,
                    worker_id=worker_id,
                    generation=state.generation,
                )
                _observe_prediction_completion(
                    fleet,
                    prediction_ticket,
                    worker_id=worker_id,
                    actual_ttft_ms=None,
                    actual_e2e_ms=elapsed * 1_000.0,
                    output_tokens=(
                        request_features.requested_output_tokens
                        if request_features is not None
                        else 0
                    ),
                    succeeded=True,
                )
                metrics.observe_gateway_overhead(worker_id, mode, elapsed)
                return JSONResponse(
                    response.payload,
                    headers={
                        "X-Request-ID": response.request_id,
                        "X-Servelab-Worker-ID": worker_id,
                        **routing_headers,
                    },
                )
            except WorkerClientError as exc:
                elapsed = time.perf_counter() - started
                await _finish_fleet_attempt(
                    fleet,
                    metrics,
                    worker_id,
                    succeeded=False,
                    latency_seconds=elapsed,
                    mode=mode,
                    timed_out=exc.error_type == "timeout",
                    routing_policy=routing_policy,
                )
                metrics.inc_upstream_error(worker_id, exc.error_type)
                excluded.add(worker_id)
                previous_worker_id = worker_id
                previous_reason = exc.error_type
                if attempt == 1:
                    raise HTTPException(status_code=exc.status_code, detail=exc.error_type) from exc
        raise HTTPException(status_code=503, detail="No healthy workers available")
    finally:
        if not handed_to_stream:
            await fleet.limiter.release()
            metrics.dec_gateway_inflight()


async def _acquire_fleet_worker(
    fleet: _FleetRuntime,
    metrics: Metrics,
    payload: dict[str, Any],
    excluded: set[str],
    *,
    stable_session_key: str,
    request_features: RequestFeatures | None = None,
) -> tuple[
    BaseWorkerClient,
    str,
    dict[str, str],
    str,
    PredictionTicket | None,
] | None:
    while True:
        candidates = await fleet.registry.healthy_workers(excluded)
        if not candidates:
            return None
        router_started = time.perf_counter_ns()
        decision = fleet.router.select_worker(payload, candidates)
        router_decision_us = (
            time.perf_counter_ns() - router_started
        ) / 1_000
        live_result: LiveRoutingResult | None = None
        if (
            fleet.live_prefix is not None
            and fleet.live_prefix.mode is not PrefixRoutingMode.SHADOW
        ):
            live_result = await fleet.live_prefix.route(
                payload=payload,
                workers=candidates,
                stable_session_key=stable_session_key,
            )
            prefix_decision = live_result.decision
            if prefix_decision.selected_worker_id:
                decision = RoutingDecision(
                    selected_worker_id=prefix_decision.selected_worker_id,
                    policy=prefix_decision.policy,
                    candidate_count=prefix_decision.candidate_count,
                    safe_reason_code=prefix_decision.safe_reason_code,
                )
        state = await fleet.registry.acquire(decision.selected_worker_id)
        if state is not None:
            metrics.observe_routing_decision(
                decision.policy, state.worker_id, "selected"
            )
            shadow_decision = await _analyze_shadow(
                fleet,
                payload,
                decision=decision,
                candidates=candidates,
            )
            headers = _routing_headers(
                decision,
                state,
                router_decision_us=router_decision_us,
            )
            prediction_ticket = _predict_shadow_latency(
                fleet,
                request_features,
                candidates,
                actual_worker_id=state.worker_id,
            )
            if prediction_ticket is not None:
                headers.update(
                    _prediction_headers(prediction_ticket.prediction)
                )
            if shadow_decision is not None:
                headers.update(_shadow_headers(shadow_decision))
            if live_result is not None:
                headers.update(_live_active_headers(live_result))
            elif (
                fleet.live_prefix is not None
                and fleet.live_prefix.mode is PrefixRoutingMode.SHADOW
            ):
                live_shadow = await _analyze_live_shadow(
                    fleet,
                    payload,
                    decision=decision,
                    candidates=candidates,
                )
                if live_shadow is not None:
                    headers.update(_live_shadow_headers(live_shadow))
            return (
                fleet.registry.get(state.worker_id),
                state.worker_id,
                headers,
                decision.policy,
                prediction_ticket,
            )
        excluded.add(decision.selected_worker_id)
        metrics.observe_routing_decision(
            decision.policy, decision.selected_worker_id, "acquire_race"
        )


def _routing_headers(
    decision: RoutingDecision,
    state: WorkerState,
    *,
    router_decision_us: float | None = None,
) -> dict[str, str]:
    headers = {
        "X-Servelab-Routing-Policy": decision.policy,
        "X-Servelab-Routing-Reason": decision.safe_reason_code,
        "X-Servelab-Selection-Time-Monotonic": str(decision.decision_timestamp),
        "X-Servelab-Selection-Time-Unix": str(decision.decision_timestamp_unix),
        "X-Servelab-Worker-Active-At-Selection": str(
            max(0, state.active_requests - 1)
        ),
        "X-Servelab-Worker-Active-Peak-At-Selection": str(
            state.active_requests_peak
        ),
        "X-Servelab-Worker-Request-Ordinal": str(state.request_count),
    }
    if router_decision_us is not None:
        headers["X-Servelab-Router-Decision-Us"] = str(
            max(0.0, router_decision_us)
        )
    if state.last_health_check is not None:
        headers["X-Servelab-Last-Health-Check-Monotonic"] = str(
            state.last_health_check
        )
    return headers


async def _finish_fleet_attempt(
    fleet: _FleetRuntime,
    metrics: Metrics,
    worker_id: str,
    *,
    succeeded: bool,
    latency_seconds: float,
    mode: str,
    input_tokens: int = 0,
    output_tokens: int = 0,
    timed_out: bool = False,
    routing_policy: str = "unknown",
) -> WorkerState:
    state = await fleet.registry.release(
        worker_id,
        succeeded=succeeded,
        latency_seconds=latency_seconds,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        timed_out=timed_out,
    )
    status = "success" if succeeded else "error"
    metrics.finish_upstream(worker_id, mode, status, latency_seconds)
    metrics.observe_fleet_worker_completion(worker_id, status, latency_seconds)
    metrics.observe_fleet_worker_state(
        state.worker_id,
        state.is_healthy,
        state.active_requests,
        state.active_requests_peak,
    )
    if fleet.live_prefix is not None:
        completed_monotonic = time.monotonic()
        if succeeded:
            fleet.live_prefix.record_request_completion(
                worker_id=worker_id,
                request_started_monotonic=max(
                    0.0, completed_monotonic - latency_seconds
                ),
                request_completed_monotonic=completed_monotonic,
            )
        fleet.live_prefix.record_outcome(
            routing_policy=routing_policy,
            succeeded=succeeded,
            latency_seconds=latency_seconds,
        )
    return state


async def _forward_fleet_stream(
    fleet: _FleetRuntime,
    metrics: Metrics,
    worker: BaseWorkerClient,
    worker_id: str,
    upstream_stream: WorkerStream,
    started: float,
    mode: str,
    payload: dict[str, Any],
    routing_policy: str,
    prediction_ticket: PredictionTicket | None = None,
):
    succeeded = True
    first_content_time: float | None = None
    content_probe = _SSEContentProbe()
    try:
        async for chunk in upstream_stream.iter_bytes():
            if first_content_time is None and content_probe.feed(chunk):
                first_content_time = time.perf_counter()
            yield chunk
    except WorkerClientError as exc:
        succeeded = False
        metrics.inc_upstream_error(worker_id, exc.error_type)
        raise
    except Exception:
        succeeded = False
        metrics.inc_upstream_error(worker_id, "stream_interrupted")
        raise
    finally:
        await upstream_stream.aclose()
        elapsed = time.perf_counter() - started
        state = await _finish_fleet_attempt(
            fleet,
            metrics,
            worker_id,
            succeeded=succeeded,
            latency_seconds=elapsed,
            mode=mode,
            routing_policy=routing_policy,
        )
        if succeeded:
            await _observe_shadow_completion(
                fleet,
                payload,
                worker_id=worker_id,
                generation=state.generation,
            )
        _observe_prediction_completion(
            fleet,
            prediction_ticket,
            worker_id=worker_id,
            actual_ttft_ms=(
                (first_content_time - started) * 1_000.0
                if first_content_time is not None
                else None
            ),
            actual_e2e_ms=elapsed * 1_000.0,
            output_tokens=(
                prediction_ticket.prediction.request_features.requested_output_tokens
                if prediction_ticket is not None
                else 0
            ),
            succeeded=succeeded,
        )
        await fleet.limiter.release()
        metrics.dec_gateway_inflight()


async def _analyze_shadow(
    fleet: _FleetRuntime,
    payload: dict[str, Any],
    *,
    decision: RoutingDecision,
    candidates: tuple[object, ...],
) -> ShadowDecision | None:
    if fleet.shadow is None:
        return None
    try:
        return await fleet.shadow.analyze_payload(
            payload,
            actual_worker_id=decision.selected_worker_id,
            actual_policy=decision.policy,
            healthy_workers=candidates,
        )
    except Exception:
        return None


async def _analyze_live_shadow(
    fleet: _FleetRuntime,
    payload: dict[str, Any],
    *,
    decision: RoutingDecision,
    candidates: tuple[WorkerState, ...],
) -> LiveShadowDecision | None:
    if fleet.live_prefix is None:
        return None
    try:
        return await fleet.live_prefix.shadow_decision(
            payload=payload,
            workers=candidates,
            actual_worker_id=decision.selected_worker_id,
        )
    except Exception:
        return None


async def _observe_shadow_completion(
    fleet: _FleetRuntime,
    payload: dict[str, Any],
    *,
    worker_id: str,
    generation: int,
) -> None:
    if fleet.shadow is None:
        return
    try:
        await fleet.shadow.observe_completion_payload(
            payload,
            worker_id=worker_id,
            generation=generation,
        )
    except Exception:
        return


def _predict_shadow_latency(
    fleet: _FleetRuntime,
    request_features: RequestFeatures | None,
    candidates: tuple[WorkerState, ...],
    *,
    actual_worker_id: str,
) -> PredictionTicket | None:
    if fleet.predictor is None or request_features is None:
        return None
    try:
        return fleet.predictor.predict(
            request_features,
            candidates,
            actual_worker_id=actual_worker_id,
        )
    except Exception:
        return None


def _observe_prediction_completion(
    fleet: _FleetRuntime,
    ticket: PredictionTicket | None,
    *,
    worker_id: str,
    actual_ttft_ms: float | None,
    actual_e2e_ms: float,
    output_tokens: int,
    succeeded: bool,
) -> None:
    if fleet.predictor is None:
        return
    try:
        fleet.predictor.observe_completion(
            ticket,
            selected_worker_id=worker_id,
            actual_ttft_ms=actual_ttft_ms,
            actual_e2e_ms=actual_e2e_ms,
            output_tokens=output_tokens,
            succeeded=succeeded,
        )
    except Exception:
        return


def _prediction_headers(prediction: ShadowPrediction) -> dict[str, str]:
    actual = prediction.actual_worker_prediction
    headers = {
        "X-Servelab-Prediction-Mode": "shadow",
        "X-Servelab-Prediction-Predictor": actual.predictor_type,
        "X-Servelab-Prediction-Version": actual.predictor_version,
        "X-Servelab-Prediction-Confidence": actual.prediction_confidence,
        "X-Servelab-Predicted-Best-Worker-ID": (
            prediction.predicted_best_worker_id
        ),
        "X-Servelab-Prediction-Agreement": (
            "true" if prediction.agreement else "false"
        ),
        "X-Servelab-Predicted-TTFT-Ms": f"{actual.predicted_ttft_ms:.6f}",
        "X-Servelab-Predicted-E2E-Ms": f"{actual.predicted_e2e_ms:.6f}",
        "X-Servelab-Predicted-SLO-Probability": (
            f"{actual.predicted_slo_probability:.8f}"
        ),
        "X-Servelab-Prediction-Decision-Us": (
            f"{prediction.decision_cost_us:.6f}"
        ),
        "X-Servelab-Prediction-Candidate-Count": str(
            prediction.candidate_count
        ),
    }
    if actual.fallback_reason is not None:
        headers["X-Servelab-Prediction-Fallback"] = actual.fallback_reason
    return headers


class _SSEContentProbe:
    """Find the first non-empty OpenAI delta without retaining the stream."""

    def __init__(self) -> None:
        self._buffer = bytearray()
        self._found = False

    def feed(self, chunk: bytes) -> bool:
        if self._found:
            return True
        self._buffer.extend(chunk)
        while b"\n\n" in self._buffer:
            raw_event, _, remainder = self._buffer.partition(b"\n\n")
            self._buffer = bytearray(remainder)
            for line in raw_event.splitlines():
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if not data or data == b"[DONE]":
                    continue
                try:
                    payload = json.loads(data)
                    content = payload["choices"][0]["delta"].get("content")
                except (json.JSONDecodeError, KeyError, IndexError, TypeError):
                    continue
                if isinstance(content, str) and content:
                    self._found = True
                    self._buffer.clear()
                    return True
        if len(self._buffer) > 65_536:
            del self._buffer[:-8_192]
        return False


def _shadow_headers(decision: ShadowDecision) -> dict[str, str]:
    headers = {
        "X-Servelab-Shadow-Directory-Mode": decision.directory_mode.value,
        "X-Servelab-Shadow-Actual-Matched-Tokens": str(
            decision.actual_worker_matched_tokens
        ),
        "X-Servelab-Shadow-Best-Matched-Tokens": str(
            decision.shadow_best_matched_tokens
        ),
        "X-Servelab-Shadow-Potential-Tokens": str(
            decision.potential_additional_matched_tokens
        ),
        "X-Servelab-Shadow-Agreement": (
            "true" if decision.decision_agreement else "false"
        ),
        "X-Servelab-Shadow-Reason": decision.safe_reason_code,
    }
    if decision.shadow_best_prefix_worker_id is not None:
        headers["X-Servelab-Shadow-Best-Worker-ID"] = (
            decision.shadow_best_prefix_worker_id
        )
    return headers


def _live_shadow_headers(decision: LiveShadowDecision) -> dict[str, str]:
    return {
        "X-Servelab-Live-Shadow-Worker-ID": decision.selected_worker_id,
        "X-Servelab-Live-Shadow-Matched-Tokens": str(
            decision.matched_prefix_tokens
        ),
        "X-Servelab-Live-Actual-Matched-Tokens": str(
            decision.actual_worker_matched_tokens
        ),
        "X-Servelab-Live-Exact-Usable": (
            "true" if decision.exact_usable else "false"
        ),
        "X-Servelab-Live-Shadow-Reason": decision.safe_reason_code,
    }


def _live_active_headers(result: LiveRoutingResult) -> dict[str, str]:
    decision = result.decision
    return {
        "X-Servelab-Live-Shadow-Worker-ID": decision.selected_worker_id,
        "X-Servelab-Live-Shadow-Matched-Tokens": str(
            decision.matched_prefix_tokens
        ),
        "X-Servelab-Live-Actual-Matched-Tokens": str(
            decision.matched_prefix_tokens
        ),
        "X-Servelab-Live-Exact-Usable": (
            "true" if result.exact_usable else "false"
        ),
        "X-Servelab-Live-Shadow-Reason": decision.safe_reason_code,
        "X-Servelab-Router-Decision-Us": str(
            max(0.0, result.profile.total_router_us)
        ),
    }


def _stable_session_key(payload: dict[str, Any], request_id: str) -> str:
    user = payload.get("user")
    if isinstance(user, str) and 0 < len(user) <= 128:
        return user
    return request_id


async def _stream_chat(engine: LLMEngine, request: ChatCompletionRequest):
    async for event in engine.stream(
        model=request.model,
        messages=request.message_dicts(),
        max_tokens=request.max_tokens,
    ):
        yield sse_json(chat_completion_chunk(event))
        if event.finish_reason is not None:
            yield sse_done()


def _worker_state_payload(state: object) -> dict[str, object]:
    from servelab.workers.state import WorkerState

    assert isinstance(state, WorkerState)
    return {
        "worker_id": state.worker_id,
        "gpu_id": state.gpu_id,
        "health_status": state.health_status.value,
        "readiness_status": state.readiness_status.value,
        "active_requests_current": state.active_requests,
        "active_requests_peak": state.active_requests_peak,
        "average_active_requests": state.average_active_requests,
        "request_count": state.request_count,
        "successful_request_count": state.completed_requests,
        "failed_request_count": state.failed_requests,
        "completed_input_tokens": state.completed_input_tokens,
        "completed_output_tokens": state.completed_output_tokens,
        "first_request_time": state.first_request_time,
        "last_request_time": state.last_request_time,
        "health_transitions": state.health_transitions,
        "failover_count": state.failover_count,
        "upstream_timeout_count": state.upstream_timeout_count,
        "recent_latency_ewma_seconds": state.recent_latency_ewma,
    }


def _process_rss_bytes() -> int:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Run llm-servelab server.")
    parser.add_argument(
        "--config",
        default=os.getenv("LLM_SERVELAB_CONFIG", "configs/server.yaml"),
        help="Path to the YAML server config.",
    )
    args = parser.parse_args()
    os.environ["LLM_SERVELAB_CONFIG"] = str(args.config)
    config = load_config(args.config)
    uvicorn.run(
        "servelab.server.app:create_app",
        factory=True,
        host=config.server.host,
        port=config.server.port,
        log_level=config.server.log_level,
    )


app = create_app()


if __name__ == "__main__":
    main()
