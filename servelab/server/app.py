from __future__ import annotations

import argparse
import os
import time
from contextlib import asynccontextmanager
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
from servelab.server.schemas import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseMessage,
    ChatCompletionUsage,
)
from servelab.server.streaming import chat_completion_chunk, sse_done, sse_json
from servelab.utils.config import AppConfig, load_config
from servelab.utils.logger import configure_logging
from servelab.workers.base import BaseWorkerClient, WorkerStream
from servelab.workers.errors import WorkerClientError
from servelab.workers.sglang_client import SGLangWorkerClient


def create_app(
    config_path: str | Path | None = None,
    config: AppConfig | None = None,
    worker_client: BaseWorkerClient | None = None,
) -> FastAPI:
    app_config = config or load_config(config_path)
    configure_logging(app_config.server.log_level)
    engine, configured_worker = _build_runtime(app_config)
    worker = worker_client or configured_worker
    gateway_metrics = Metrics()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        if engine is not None:
            await engine.shutdown()
        if worker is not None:
            await worker.aclose()

    app = FastAPI(title="llm-servelab", version="0.1.0", lifespan=lifespan)
    app.state.config = app_config
    app.state.engine = engine
    app.state.worker = worker

    @app.get("/health")
    async def health() -> dict[str, str]:
        if worker is not None:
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

    @app.get("/v1/models")
    async def list_models() -> Response:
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


def _build_runtime(config: AppConfig) -> tuple[LLMEngine | None, BaseWorkerClient | None]:
    if config.scheduler.type != "fcfs":
        raise ValueError(f"Unsupported scheduler type: {config.scheduler.type}")

    if config.backend.type == "sglang_worker":
        if config.worker is None:
            raise ValueError("sglang_worker backend requires a worker configuration")
        return None, SGLangWorkerClient(config.worker)
    if config.backend.type != "mock":
        raise ValueError(f"Unsupported backend type: {config.backend.type}")

    backend = MockBackend(token_delay_ms=config.backend.mock_token_delay_ms)
    scheduler = FCFSScheduler(max_batch_size=config.scheduler.max_batch_size)
    return LLMEngine(backend=backend, scheduler=scheduler, metrics=Metrics()), None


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
                headers={"X-Request-ID": upstream_stream.request_id},
            )

        response = await worker.generate(payload, request_id)
        elapsed = time.perf_counter() - start
        metrics.observe_gateway_overhead(worker.worker_id, mode, elapsed)
        metrics.finish_upstream(worker.worker_id, mode, "success", elapsed)
        return JSONResponse(response.payload, headers={"X-Request-ID": response.request_id})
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


async def _stream_chat(engine: LLMEngine, request: ChatCompletionRequest):
    async for event in engine.stream(
        model=request.model,
        messages=request.message_dicts(),
        max_tokens=request.max_tokens,
    ):
        yield sse_json(chat_completion_chunk(event))
        if event.finish_reason is not None:
            yield sse_done()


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
