from __future__ import annotations

import asyncio
import shutil

import httpx

from benchmark.runner import BenchmarkConfig, run_benchmark
from benchmark.storage import RESULTS_ROOT
from benchmark.tokenizer import DummyTokenizer
from benchmark.workloads import WorkloadConfig


class HangingTransport(httpx.AsyncBaseTransport):
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(60)
        return httpx.Response(200, content=b"data: [DONE]\n\n")


def test_runner_writes_all_result_files_with_mock_transport(monkeypatch) -> None:
    async def scenario() -> None:
        body = (
            'data: {"choices":[{"delta":{"content":" token0"}}]}\n\n'
            'data: {"choices":[{"delta":{"content":" token1"}}]}\n\n'
            "data: [DONE]\n\n"
        ).encode()
        transport = httpx.MockTransport(
            lambda request: httpx.Response(200, content=body)
        )
        monkeypatch.setattr("benchmark.manifest._gpu_summary", lambda: None)
        config = BenchmarkConfig(
            url="http://test/v1/chat/completions",
            mode="closed_loop",
            model_name="mock-llm",
            backend_name="mock",
            stream=True,
            workload=WorkloadConfig(input_len=8, output_len=2, seed=11),
            concurrency=2,
            num_requests=5,
            max_result_size_mb=1,
        )
        result = await run_benchmark(config, DummyTokenizer(), transport=transport)
        try:
            assert result.summary["traffic"]["successful_requests"] == 5
            assert {path.name for path in result.run_directory.iterdir()} == {
                "manifest.json",
                "requests.jsonl.gz",
                "summary.json",
                "report.md",
                "gpu_gateway_samples.json.gz",
            }
        finally:
            shutil.rmtree(result.run_directory, ignore_errors=True)

    asyncio.run(scenario())


def test_open_loop_runner_handles_wait_for_timeout(monkeypatch) -> None:
    async def scenario() -> None:
        body = (
            'data: {"choices":[{"delta":{"content":" token"}}]}\n\n'
            "data: [DONE]\n\n"
        ).encode()
        transport = httpx.MockTransport(
            lambda request: httpx.Response(200, content=body)
        )
        monkeypatch.setattr("benchmark.manifest._gpu_summary", lambda: None)
        monkeypatch.setattr("benchmark.runner.generate_arrival_offsets", lambda **_: [0.001])
        config = BenchmarkConfig(
            url="http://test/v1/chat/completions",
            mode="open_loop",
            model_name="mock-llm",
            backend_name="mock",
            stream=True,
            workload=WorkloadConfig(input_len=8, output_len=1, seed=12),
            request_rate=10,
            max_concurrency=1,
            num_requests=1,
            max_result_size_mb=1,
        )
        result = await run_benchmark(config, DummyTokenizer(), transport=transport)
        try:
            assert result.summary["traffic"]["successful_requests"] == 1
        finally:
            shutil.rmtree(result.run_directory, ignore_errors=True)

    asyncio.run(scenario())


def test_open_loop_drain_timeout_cancels_partial_requests(monkeypatch) -> None:
    async def scenario() -> None:
        monkeypatch.setattr("benchmark.manifest._gpu_summary", lambda: None)
        monkeypatch.setattr("benchmark.runner.generate_arrival_offsets", lambda **_: [0.0])
        config = BenchmarkConfig(
            url="http://test/v1/chat/completions",
            mode="open_loop",
            model_name="mock-llm",
            backend_name="mock",
            stream=True,
            workload=WorkloadConfig(input_len=8, output_len=1, seed=13),
            request_rate=10,
            max_concurrency=1,
            num_requests=1,
            drain_timeout_seconds=0.01,
            max_result_size_mb=1,
        )
        result = await run_benchmark(config, DummyTokenizer(), transport=HangingTransport())
        try:
            assert result.summary["traffic"]["completed_requests"] == 0
            assert result.summary["reliability"]["drain_timeout_requests"] == 1
            assert result.summary["latency"]["e2e"]["count"] == 0
        finally:
            shutil.rmtree(result.run_directory, ignore_errors=True)

    asyncio.run(scenario())
