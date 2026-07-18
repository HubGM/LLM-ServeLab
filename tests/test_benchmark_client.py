from __future__ import annotations

import asyncio
import json

import httpx

from benchmark.client import BenchmarkHTTPClient, HTTPClientConfig
from benchmark.records import WorkloadItem
from benchmark.tokenizer import DummyTokenizer


def item(index: int = 0) -> WorkloadItem:
    return WorkloadItem(
        request_id=f"request-{index}",
        workload="synthetic",
        messages=[{"role": "user", "content": "alpha beta"}],
        input_tokens=2,
        expected_output_tokens=2,
        prompt_hash="hash",
    )


def test_streaming_client_records_first_token_and_done() -> None:
    async def scenario() -> None:
        body = (
            'data: {"choices":[{"delta":{"content":" alpha"}}]}\n\n'
            'data: {"choices":[{"delta":{"content":" beta"}}]}\n\n'
            "data: [DONE]\n\n"
        ).encode()
        transport = httpx.MockTransport(
            lambda request: httpx.Response(200, content=body)
        )
        client = BenchmarkHTTPClient(
            HTTPClientConfig(
                url="http://test/v1/chat/completions",
                model_name="mock",
                stream=True,
            ),
            DummyTokenizer(),
            transport=transport,
        )
        try:
            record = await client.send(
                item(), mode="closed_loop", scheduled_time=0.0
            )
        finally:
            await client.aclose()
        assert record.successful
        assert record.first_token_time is not None
        assert record.actual_output_tokens == 2
        assert len(record.token_timestamps) == 2

    asyncio.run(scenario())


def test_non_streaming_client_leaves_ttft_and_tpot_null() -> None:
    async def scenario() -> None:
        response = {
            "choices": [{"message": {"role": "assistant", "content": "alpha beta"}}]
        }
        transport = httpx.MockTransport(
            lambda request: httpx.Response(200, json=response)
        )
        client = BenchmarkHTTPClient(
            HTTPClientConfig(
                url="http://test/v1/chat/completions",
                model_name="mock",
                stream=False,
            ),
            DummyTokenizer(),
            transport=transport,
        )
        try:
            record = await client.send(
                item(), mode="closed_loop", scheduled_time=0.0
            )
        finally:
            await client.aclose()
        assert record.successful
        assert record.ttft is None
        assert record.tpot is None

    asyncio.run(scenario())


def test_client_forwards_configured_temperature() -> None:
    async def scenario() -> None:
        seen_temperature: float | None = None

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal seen_temperature
            seen_temperature = json.loads(request.content)["temperature"]
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "ok"}}]},
            )

        client = BenchmarkHTTPClient(
            HTTPClientConfig(
                url="http://test/v1/chat/completions",
                model_name="mock",
                stream=False,
                temperature=0.0,
            ),
            DummyTokenizer(),
            transport=httpx.MockTransport(handler),
        )
        try:
            record = await client.send(item(), mode="closed_loop", scheduled_time=0.0)
        finally:
            await client.aclose()
        assert record.successful
        assert seen_temperature == 0.0

    asyncio.run(scenario())


def test_client_records_safe_routing_diagnostics() -> None:
    async def scenario() -> None:
        headers = {
            "X-Servelab-Worker-ID": "sglang-a",
            "X-Servelab-Routing-Policy": "round_robin",
            "X-Servelab-Routing-Reason": "healthy_round_robin",
            "X-Servelab-Router-Decision-Us": "37.5",
            "X-Servelab-Selection-Time-Monotonic": "12.5",
            "X-Servelab-Selection-Time-Unix": "1000.25",
            "X-Servelab-Worker-Active-At-Selection": "3",
            "X-Servelab-Worker-Active-Peak-At-Selection": "5",
            "X-Servelab-Worker-Request-Ordinal": "17",
            "X-Servelab-Last-Health-Check-Monotonic": "11.0",
        }
        client = BenchmarkHTTPClient(
            HTTPClientConfig(
                url="http://test/v1/chat/completions",
                model_name="mock",
                stream=False,
            ),
            DummyTokenizer(),
            transport=httpx.MockTransport(
                lambda request: httpx.Response(
                    200,
                    headers=headers,
                    json={"choices": [{"message": {"content": "ok"}}]},
                )
            ),
        )
        try:
            record = await client.send(item(), mode="open_loop", scheduled_time=0.0)
        finally:
            await client.aclose()
        assert record.worker_id == "sglang-a"
        assert record.routing_policy == "round_robin"
        assert record.routing_reason_code == "healthy_round_robin"
        assert record.router_decision_us == 37.5
        assert record.selection_timestamp_monotonic == 12.5
        assert record.selection_timestamp_unix == 1000.25
        assert record.worker_active_at_selection == 3
        assert record.worker_active_peak_at_selection == 5
        assert record.worker_request_ordinal == 17
        assert record.last_health_check_monotonic == 11.0

    asyncio.run(scenario())


def test_http_errors_do_not_crash_other_requests() -> None:
    async def scenario() -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            payload = json.loads(request.content)
            content = payload["messages"][0]["content"]
            if content == "fail":
                return httpx.Response(503, text="unavailable")
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "ok"}}]},
            )

        transport = httpx.MockTransport(handler)
        client = BenchmarkHTTPClient(
            HTTPClientConfig(
                url="http://test/v1/chat/completions",
                model_name="mock",
                stream=False,
            ),
            DummyTokenizer(),
            transport=transport,
        )
        failing = item(1)
        failing.messages[0]["content"] = "fail"
        try:
            records = await asyncio.gather(
                client.send(item(0), mode="closed_loop", scheduled_time=0.0),
                client.send(failing, mode="closed_loop", scheduled_time=0.0),
            )
        finally:
            await client.aclose()
        assert records[0].successful
        assert records[1].error_type == "http_error"

    asyncio.run(scenario())


class SlowTransport(httpx.AsyncBaseTransport):
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(60)
        return httpx.Response(200, json={})


def test_cancellation_becomes_a_record() -> None:
    async def scenario() -> None:
        client = BenchmarkHTTPClient(
            HTTPClientConfig(
                url="http://test/v1/chat/completions",
                model_name="mock",
                stream=False,
            ),
            DummyTokenizer(),
            transport=SlowTransport(),
        )
        try:
            task = asyncio.create_task(
                client.send(item(), mode="closed_loop", scheduled_time=0.0)
            )
            await asyncio.sleep(0)
            task.cancel()
            record = await task
        finally:
            await client.aclose()
        assert record.cancelled
        assert record.error_type == "cancelled"

    asyncio.run(scenario())
