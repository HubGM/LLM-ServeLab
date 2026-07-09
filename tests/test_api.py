from __future__ import annotations

import json
import asyncio

import httpx

from servelab.server.app import create_app
from servelab.utils.config import AppConfig, BackendConfig, SchedulerConfig, ServerConfig


def make_app():
    config = AppConfig(
        server=ServerConfig(),
        scheduler=SchedulerConfig(type="fcfs", max_batch_size=2),
        backend=BackendConfig(type="mock", mock_token_delay_ms=0),
    )
    return create_app(config=config)


def test_health_returns_ok() -> None:
    async def scenario() -> None:
        transport = httpx.ASGITransport(app=make_app())
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            response = await client.get("/health")

        assert response.status_code == 200
        assert response.json() == {"status": "ok"}

    asyncio.run(scenario())


def test_chat_completions_non_stream_returns_completion() -> None:
    async def scenario() -> None:
        transport = httpx.ASGITransport(app=make_app())
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "mock-llm",
                    "messages": [{"role": "user", "content": "hello"}],
                    "max_tokens": 3,
                    "stream": False,
                },
            )

        assert response.status_code == 200
        payload = response.json()
        assert payload["object"] == "chat.completion"
        assert payload["model"] == "mock-llm"
        assert payload["choices"][0]["message"]["role"] == "assistant"
        assert "mock_token_0" in payload["choices"][0]["message"]["content"]
        assert payload["usage"]["completion_tokens"] == 3

    asyncio.run(scenario())


def test_chat_completions_stream_returns_sse() -> None:
    async def scenario() -> None:
        transport = httpx.ASGITransport(app=make_app())
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "mock-llm",
                    "messages": [{"role": "user", "content": "hello"}],
                    "max_tokens": 2,
                    "stream": True,
                },
            )

        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert "data: [DONE]" in response.text

        data_lines = [
            line.removeprefix("data: ")
            for line in response.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        first_chunk = json.loads(data_lines[0])
        assert first_chunk["object"] == "chat.completion.chunk"
        assert first_chunk["choices"][0]["delta"]["content"] == " mock_token_0"

    asyncio.run(scenario())
