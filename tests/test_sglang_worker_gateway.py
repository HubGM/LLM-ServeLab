from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import httpx
import pytest

from servelab.server.app import create_app
from servelab.utils.config import AppConfig, BackendConfig, SchedulerConfig, ServerConfig, WorkerConfig
from servelab.workers.errors import WorkerHTTPError, WorkerTimeoutError
from servelab.workers.sglang_client import SGLangWorkerClient


def worker_config() -> WorkerConfig:
    return WorkerConfig(
        worker_id="sglang-single",
        backend="sglang",
        base_url="http://worker.test",
        model="Qwen3-8B",
        timeout_seconds=1.0,
    )


def gateway_config() -> AppConfig:
    return AppConfig(
        server=ServerConfig(),
        scheduler=SchedulerConfig(type="fcfs", max_batch_size=1),
        backend=BackendConfig(type="sglang_worker"),
        worker=worker_config(),
    )


class _StaticStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


def test_worker_health_and_models() -> None:
    async def scenario() -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/health":
                return httpx.Response(200, json={"status": "ok"})
            if request.url.path == "/v1/models":
                return httpx.Response(200, json={"data": [{"id": "Qwen3-8B"}]})
            return httpx.Response(404)

        client = SGLangWorkerClient(worker_config(), transport=httpx.MockTransport(handler))
        try:
            assert await client.health()
            assert await client.readiness()
            assert (await client.list_models())["data"][0]["id"] == "Qwen3-8B"
        finally:
            await client.aclose()

    asyncio.run(scenario())


def test_worker_health_failure_and_timeout_are_classified() -> None:
    async def scenario() -> None:
        async def unavailable(_: httpx.Request) -> httpx.Response:
            return httpx.Response(503, json={"error": {"message": "unavailable"}})

        client = SGLangWorkerClient(
            worker_config(), transport=httpx.MockTransport(unavailable)
        )
        try:
            with pytest.raises(WorkerHTTPError):
                await client.health()
            assert not await client.readiness()
        finally:
            await client.aclose()

        async def timeout(_: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("simulated timeout")

        timeout_client = SGLangWorkerClient(
            worker_config(), transport=httpx.MockTransport(timeout)
        )
        try:
            with pytest.raises(WorkerTimeoutError):
                await timeout_client.generate({}, "request-1")
        finally:
            await timeout_client.aclose()

    asyncio.run(scenario())


def test_gateway_preserves_non_stream_usage_finish_reason_and_request_id() -> None:
    async def scenario() -> None:
        seen_request_id: str | None = None

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal seen_request_id
            seen_request_id = request.headers.get("x-request-id")
            return httpx.Response(
                200,
                json={
                    "id": "upstream-completion",
                    "object": "chat.completion",
                    "model": "Qwen3-8B",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "ready"},
                            "finish_reason": "length",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 4,
                        "completion_tokens": 1,
                        "total_tokens": 5,
                    },
                },
            )

        worker = SGLangWorkerClient(
            worker_config(), transport=httpx.MockTransport(handler)
        )
        app = create_app(config=gateway_config(), worker_client=worker)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gateway") as client:
            response = await client.post(
                "/v1/chat/completions",
                headers={"X-Request-ID": "request-from-client"},
                json={
                    "model": "Qwen3-8B",
                    "messages": [{"role": "user", "content": "hello"}],
                    "max_tokens": 2,
                    "temperature": 0,
                },
            )
        try:
            assert response.status_code == 200
            assert response.headers["x-request-id"] == "request-from-client"
            assert seen_request_id == "request-from-client"
            assert response.json()["usage"]["total_tokens"] == 5
            assert response.json()["choices"][0]["finish_reason"] == "length"
        finally:
            await worker.aclose()

    asyncio.run(scenario())


def test_gateway_proxies_model_discovery() -> None:
    async def scenario() -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.path == "/v1/models"
            return httpx.Response(200, json={"object": "list", "data": [{"id": "/models/model"}]})

        worker = SGLangWorkerClient(
            worker_config(), transport=httpx.MockTransport(handler)
        )
        app = create_app(config=gateway_config(), worker_client=worker)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gateway") as client:
            response = await client.get("/v1/models")
        try:
            assert response.status_code == 200
            assert response.json()["data"][0]["id"] == "/models/model"
        finally:
            await worker.aclose()

    asyncio.run(scenario())


def test_gateway_transparently_forwards_streaming_sse_and_malformed_events() -> None:
    async def scenario() -> None:
        sse = (
            b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":null}]}\n\n'
            b"data: not-json\n\n"
            b"data: [DONE]\n\n"
        )

        async def handler(_: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                stream=_StaticStream([sse[:31], sse[31:]]),
                headers={"content-type": "text/event-stream"},
            )

        worker = SGLangWorkerClient(
            worker_config(), transport=httpx.MockTransport(handler)
        )
        app = create_app(config=gateway_config(), worker_client=worker)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gateway") as client:
            response = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "Qwen3-8B",
                    "messages": [{"role": "user", "content": "hello"}],
                    "max_tokens": 2,
                    "stream": True,
                },
            )
        try:
            assert response.status_code == 200
            assert response.headers["content-type"].startswith("text/event-stream")
            assert response.content == sse
        finally:
            await worker.aclose()

    asyncio.run(scenario())


class _TrackingStream(httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b"data: partial\n\n"

    async def aclose(self) -> None:
        self.closed = True


def test_stream_close_cancels_upstream_response() -> None:
    async def scenario() -> None:
        stream = _TrackingStream()

        async def handler(_: httpx.Request) -> httpx.Response:
            return httpx.Response(200, stream=stream)

        client = SGLangWorkerClient(worker_config(), transport=httpx.MockTransport(handler))
        try:
            upstream = await client.generate_stream({}, "cancel-request")
            iterator = upstream.iter_bytes()
            assert await anext(iterator) == b"data: partial\n\n"
            await upstream.aclose()
            assert stream.closed
        finally:
            await client.aclose()

    asyncio.run(scenario())
