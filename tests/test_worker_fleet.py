from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import httpx
import pytest

from servelab.core.metrics import Metrics, ROUTING_DECISIONS_TOTAL
from servelab.prefix.block_hasher import TokenBlockHasher
from servelab.prefix.directory import PrefixDirectory
from servelab.prefix.shadow import ShadowPrefixAnalyzer
from servelab.prefix.tokenizer import TokenizerFingerprint
from servelab.prefix.types import DirectorySource
from servelab.router import Router
from servelab.server.app import _proxy_fleet_completion, create_app
from servelab.utils.config import (
    AppConfig,
    BackendConfig,
    HealthCheckConfig,
    PredictorConfig,
    PrefixConfig,
    SchedulerConfig,
    ServerConfig,
    WorkerConfig,
    WorkerFleetConfig,
)
from servelab.workers.base import BaseWorkerClient, WorkerJSONResponse, WorkerStream
from servelab.workers.errors import WorkerHTTPError, WorkerTimeoutError, WorkerUnavailableError
from servelab.workers.health_monitor import WorkerHealthMonitor
from servelab.workers.registry import WorkerRegistry
from servelab.workers.state import HealthStatus


class FakeStream(WorkerStream):
    def __init__(self, chunks: list[bytes], error: Exception | None = None) -> None:
        self.request_id = "fake-request"
        self.content_type = "text/event-stream"
        self._chunks = chunks
        self._error = error
        self.closed = False

    async def _iterate(self) -> AsyncIterator[bytes]:
        try:
            for chunk in self._chunks:
                yield chunk
            if self._error is not None:
                raise self._error
        finally:
            await self.aclose()

    def iter_bytes(self) -> AsyncIterator[bytes]:
        return self._iterate()

    async def aclose(self) -> None:
        self.closed = True


@dataclass
class FakeWorker(BaseWorkerClient):
    worker_id: str
    healthy: bool = True
    generate_error: Exception | None = None
    stream_error: Exception | None = None
    stream: FakeStream | None = None
    calls: int = 0
    closed: bool = False

    async def health(self) -> bool:
        if not self.healthy:
            raise WorkerUnavailableError("unavailable")
        return True

    async def readiness(self) -> bool:
        return await self.health()

    async def list_models(self) -> dict[str, Any]:
        return {"object": "list", "data": [{"id": "/models/model"}]}

    async def generate(
        self, payload: dict[str, Any], request_id: str
    ) -> WorkerJSONResponse:
        self.calls += 1
        if self.generate_error is not None:
            raise self.generate_error
        return WorkerJSONResponse(
            payload={"choices": [{"message": {"content": "ok"}}]},
            request_id=request_id,
        )

    async def generate_stream(self, payload: dict[str, Any], request_id: str) -> WorkerStream:
        self.calls += 1
        if self.stream_error is not None:
            raise self.stream_error
        if self.stream is None:
            self.stream = FakeStream([b"data: [DONE]\n\n"])
        self.stream.request_id = request_id
        return self.stream

    async def fetch_metrics(self) -> bytes:
        return b""

    async def aclose(self) -> None:
        self.closed = True


def worker_config(worker_id: str, gpu_id: int) -> WorkerConfig:
    return WorkerConfig(
        worker_id=worker_id,
        backend="sglang",
        base_url=f"http://{worker_id}.test",
        model="/models/model",
        gpu_id=gpu_id,
        timeout_seconds=1.0,
    )


async def healthy(registry: WorkerRegistry, worker_id: str) -> None:
    await registry.record_health(
        worker_id,
        health_ok=True,
        readiness_ok=True,
        failure_threshold=1,
        recovery_threshold=1,
    )


def make_registry() -> tuple[WorkerRegistry, FakeWorker, FakeWorker]:
    first = FakeWorker("sglang-a")
    second = FakeWorker("sglang-b")
    registry = WorkerRegistry(
        [(worker_config("sglang-a", 0), first), (worker_config("sglang-b", 1), second)]
    )
    return registry, first, second


def fleet_config() -> WorkerFleetConfig:
    return WorkerFleetConfig(
        workers=(worker_config("sglang-a", 0), worker_config("sglang-b", 1)),
        health=HealthCheckConfig(
            interval_seconds=60.0,
            timeout_seconds=1.0,
            failure_threshold=1,
            recovery_threshold=1,
        ),
        routing_policy="round_robin",
        max_gateway_concurrency=8,
    )


def fleet_app(
    first: FakeWorker,
    second: FakeWorker,
    *,
    shadow_analyzer: ShadowPrefixAnalyzer | None = None,
    predictor_config: PredictorConfig = PredictorConfig(),
):
    config = AppConfig(
        server=ServerConfig(),
        scheduler=SchedulerConfig(type="fcfs", max_batch_size=1),
        backend=BackendConfig(type="worker_fleet"),
        prefix=PrefixConfig(shadow_enabled=shadow_analyzer is not None),
        predictor=predictor_config,
        fleet=fleet_config(),
    )
    return create_app(
        config=config,
        fleet_clients={"sglang-a": first, "sglang-b": second},
        shadow_analyzer=shadow_analyzer,
    )


def test_latency_predictor_headers_are_shadow_only_and_route_stays_unchanged() -> None:
    async def scenario() -> None:
        first = FakeWorker(
            "sglang-a",
            stream=FakeStream(
                [
                    b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n',
                    b"data: [DONE]\n\n",
                ]
            ),
        )
        second = FakeWorker("sglang-b")
        app = fleet_app(
            first,
            second,
            predictor_config=PredictorConfig(
                enabled=True,
                predictor_type="analytical",
                gpu_sampling_enabled=False,
            ),
        )
        fleet = app.state.fleet
        await healthy(fleet.registry, "sglang-a")
        await healthy(fleet.registry, "sglang-b")
        request_features = fleet.request_feature_builder.build(
            input_tokens=128,
            requested_output_tokens=32,
            stream=True,
            now=1.0,
        )
        response = await _proxy_fleet_completion(
            fleet=fleet,
            metrics=Metrics(),
            payload={
                "stream": True,
                "model": "/models/model",
                "messages": [],
                "max_tokens": 32,
            },
            request_id="prediction-shadow",
            request_features=request_features,
        )
        assert response.headers["x-servelab-worker-id"] == "sglang-a"
        assert response.headers["x-servelab-routing-policy"] == "round_robin"
        assert response.headers["x-servelab-prediction-mode"] == "shadow"
        assert response.headers["x-servelab-prediction-predictor"] == "analytical"
        assert first.calls == 1
        assert second.calls == 0
        assert b"[DONE]" in b"".join(
            [chunk async for chunk in response.body_iterator]
        )
        assert (await fleet.registry.snapshot("sglang-a")).active_requests == 0

    asyncio.run(scenario())


def test_registry_registers_two_workers_and_round_robin_skips_unhealthy() -> None:
    async def scenario() -> None:
        registry, _, _ = make_registry()
        await healthy(registry, "sglang-a")
        await healthy(registry, "sglang-b")
        router = Router("round_robin")
        workers = await registry.healthy_workers()
        assert router.select_worker({}, workers).selected_worker_id == "sglang-a"
        assert router.select_worker({}, workers).selected_worker_id == "sglang-b"
        await registry.record_health(
            "sglang-a",
            health_ok=False,
            readiness_ok=False,
            failure_threshold=1,
            recovery_threshold=1,
        )
        workers = await registry.healthy_workers()
        assert [state.worker_id for state in workers] == ["sglang-b"]
        assert router.select_worker({}, workers).selected_worker_id == "sglang-b"

    asyncio.run(scenario())


def test_least_active_uses_stable_tie_breaker_and_never_goes_negative() -> None:
    async def scenario() -> None:
        registry, _, _ = make_registry()
        await healthy(registry, "sglang-a")
        await healthy(registry, "sglang-b")
        router = Router("least_active")
        assert router.select_worker({}, await registry.healthy_workers()).selected_worker_id == "sglang-a"
        await registry.acquire("sglang-a")
        assert router.select_worker({}, await registry.healthy_workers()).selected_worker_id == "sglang-b"
        await registry.release("sglang-a", succeeded=True, latency_seconds=0.1)
        await registry.release("sglang-a", succeeded=False, latency_seconds=0.1)
        assert (await registry.snapshot("sglang-a")).active_requests == 0

    asyncio.run(scenario())


def test_worker_run_metrics_track_peak_tokens_and_reset() -> None:
    async def scenario() -> None:
        registry, _, _ = make_registry()
        await healthy(registry, "sglang-a")
        await registry.acquire("sglang-a")
        await registry.acquire("sglang-a")
        await registry.release(
            "sglang-a",
            succeeded=True,
            latency_seconds=0.1,
            input_tokens=10,
            output_tokens=4,
        )
        state = await registry.snapshot("sglang-a")
        assert state.active_requests == 1
        assert state.active_requests_peak == 2
        assert state.completed_input_tokens == 10
        assert state.completed_output_tokens == 4
        await registry.reset_run_metrics()
        reset = await registry.snapshot("sglang-a")
        assert reset.active_requests == 1
        assert reset.active_requests_peak == 1
        assert reset.request_count == 0
        assert reset.completed_requests == 0
        await registry.release("sglang-a", succeeded=False, latency_seconds=0.1, timed_out=True)
        final = await registry.snapshot("sglang-a")
        assert final.active_requests == 0
        assert final.upstream_timeout_count == 1

    asyncio.run(scenario())


def test_health_monitor_uses_failure_and_recovery_thresholds_and_stops() -> None:
    async def scenario() -> None:
        registry, first, _ = make_registry()
        first.healthy = False
        monitor = WorkerHealthMonitor(
            registry,
            HealthCheckConfig(
                interval_seconds=60.0,
                timeout_seconds=1.0,
                failure_threshold=2,
                recovery_threshold=2,
            ),
        )
        await monitor.check_once()
        assert (await registry.snapshot("sglang-a")).health_status == HealthStatus.DEGRADED
        await monitor.check_once()
        assert (await registry.snapshot("sglang-a")).health_status == HealthStatus.UNHEALTHY
        first.healthy = True
        await monitor.check_once()
        assert (await registry.snapshot("sglang-a")).health_status == HealthStatus.STARTING
        await monitor.check_once()
        assert (await registry.snapshot("sglang-a")).health_status == HealthStatus.HEALTHY
        assert (await registry.snapshot("sglang-a")).generation == 1
        await monitor.start()
        assert monitor.running
        await monitor.stop()
        assert not monitor.running

    asyncio.run(scenario())


def test_fleet_stream_releases_active_count_after_completion_and_cancellation() -> None:
    async def scenario() -> None:
        first = FakeWorker("sglang-a", stream=FakeStream([b"data: one\n\n", b"data: [DONE]\n\n"]))
        second = FakeWorker("sglang-b")
        app = fleet_app(first, second)
        fleet = app.state.fleet
        await healthy(fleet.registry, "sglang-a")
        await healthy(fleet.registry, "sglang-b")
        response = await _proxy_fleet_completion(
            fleet=fleet,
            metrics=Metrics(),
            payload={"stream": True, "model": "/models/model", "messages": []},
            request_id="stream-1",
        )
        iterator = response.body_iterator
        assert await anext(iterator) == b"data: one\n\n"
        await iterator.aclose()
        assert (await fleet.registry.snapshot("sglang-a")).active_requests == 0

    asyncio.run(scenario())


def test_fleet_fails_over_only_before_stream_output() -> None:
    async def scenario() -> None:
        first = FakeWorker("sglang-a", stream_error=WorkerUnavailableError("connect"))
        second = FakeWorker("sglang-b", stream=FakeStream([b"data: [DONE]\n\n"]))
        app = fleet_app(first, second)
        fleet = app.state.fleet
        await healthy(fleet.registry, "sglang-a")
        await healthy(fleet.registry, "sglang-b")
        response = await _proxy_fleet_completion(
            fleet=fleet,
            metrics=Metrics(),
            payload={"stream": True, "model": "/models/model", "messages": []},
            request_id="failover-1",
        )
        assert response.headers["x-request-id"] == "failover-1"
        assert response.headers["x-servelab-routing-policy"] == "round_robin"
        assert response.headers["x-servelab-routing-reason"] == "healthy_round_robin"
        assert response.headers["x-servelab-worker-request-ordinal"] == "1"
        assert first.calls == 1
        assert second.calls == 1
        assert b"[DONE]" in b"".join([chunk async for chunk in response.body_iterator])
        assert (await fleet.registry.snapshot("sglang-a")).active_requests == 0
        assert (await fleet.registry.snapshot("sglang-b")).active_requests == 0

        first.stream_error = None
        first.stream = FakeStream([b"data: first\n\n"], WorkerHTTPError(500))
        second.calls = 0
        response = await _proxy_fleet_completion(
            fleet=fleet,
            metrics=Metrics(),
            payload={"stream": True, "model": "/models/model", "messages": []},
            request_id="started-stream",
        )
        with pytest.raises(WorkerHTTPError):
            async for _ in response.body_iterator:
                pass
        assert second.calls == 0

    asyncio.run(scenario())


def test_all_unhealthy_returns_503_and_timeout_releases_active_request() -> None:
    async def scenario() -> None:
        first = FakeWorker("sglang-a", generate_error=WorkerTimeoutError("timeout"))
        second = FakeWorker("sglang-b", generate_error=WorkerTimeoutError("timeout"))
        app = fleet_app(first, second)
        fleet = app.state.fleet
        await healthy(fleet.registry, "sglang-a")
        await healthy(fleet.registry, "sglang-b")
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gateway") as client:
            response = await client.post(
                "/v1/chat/completions",
                json={"model": "/models/model", "messages": [{"role": "user", "content": "x"}]},
            )
        assert response.status_code == 504
        assert (await fleet.registry.snapshot("sglang-a")).active_requests == 0
        assert (await fleet.registry.snapshot("sglang-b")).active_requests == 0
        await fleet.registry.record_health(
            "sglang-a", health_ok=False, readiness_ok=False, failure_threshold=1, recovery_threshold=1
        )
        await fleet.registry.record_health(
            "sglang-b", health_ok=False, readiness_ok=False, failure_threshold=1, recovery_threshold=1
        )
        async with httpx.AsyncClient(transport=transport, base_url="http://gateway") as client:
            response = await client.post(
                "/v1/chat/completions",
                json={"model": "/models/model", "messages": [{"role": "user", "content": "x"}]},
            )
        assert response.status_code == 503

    asyncio.run(scenario())


def test_fleet_metric_labels_have_no_request_or_prompt_dimension() -> None:
    labels = set(ROUTING_DECISIONS_TOTAL._labelnames)
    assert labels == {"policy", "worker_id", "outcome"}


def test_shadow_prefix_candidate_does_not_change_round_robin_worker() -> None:
    class Tokenizer:
        fingerprint = TokenizerFingerprint(
            tokenizer_class="tests.Tokenizer",
            tokenizer_config_hash="a" * 64,
            vocabulary_hash="b" * 64,
            chat_template_hash="c" * 64,
            special_tokens_map_hash="d" * 64,
            normalized_model_id="/models/model",
        )

        async def encode_payload(self, payload: dict[str, Any]) -> list[int]:
            return list(range(1, 9))

    async def scenario() -> None:
        first = FakeWorker("sglang-a")
        second = FakeWorker("sglang-b")
        directory = PrefixDirectory()
        hasher = TokenBlockHasher(2)
        tokenizer = Tokenizer()
        analyzer = ShadowPrefixAnalyzer(
            directory=directory,
            hasher=hasher,
            tokenizer=tokenizer,
            model_id="/models/model",
            enabled=True,
            timeout_ms=20,
        )
        chain = hasher.hash_prompt(
            list(range(1, 9)),
            model_id="/models/model",
            tokenizer_fingerprint=tokenizer.fingerprint,
        )
        await directory.observe_chain(
            "sglang-b",
            chain,
            source=DirectorySource.EXACT_EVENT,
            generation=0,
        )
        app = fleet_app(first, second, shadow_analyzer=analyzer)
        fleet = app.state.fleet
        await healthy(fleet.registry, "sglang-a")
        await healthy(fleet.registry, "sglang-b")
        response = await _proxy_fleet_completion(
            fleet=fleet,
            metrics=Metrics(),
            payload={"model": "/models/model", "messages": []},
            request_id="shadow-only",
        )
        assert response.headers["x-servelab-worker-id"] == "sglang-a"
        assert response.headers["x-servelab-shadow-best-worker-id"] == "sglang-b"
        assert response.headers["x-servelab-shadow-reason"] == "shadow_better_prefix_candidate"
        assert first.calls == 1
        assert second.calls == 0

    asyncio.run(scenario())
