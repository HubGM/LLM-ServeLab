from __future__ import annotations

import argparse
import os
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.responses import Response, StreamingResponse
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


def create_app(
    config_path: str | Path | None = None,
    config: AppConfig | None = None,
) -> FastAPI:
    app_config = config or load_config(config_path)
    configure_logging(app_config.server.log_level)
    engine = _build_engine(app_config)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        await engine.shutdown()

    app = FastAPI(title="llm-servelab", version="0.1.0", lifespan=lifespan)
    app.state.config = app_config
    app.state.engine = engine

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/v1/chat/completions")
    async def chat_completions(request: ChatCompletionRequest):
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


def _build_engine(config: AppConfig) -> LLMEngine:
    if config.backend.type != "mock":
        raise ValueError(f"Unsupported backend type: {config.backend.type}")
    if config.scheduler.type != "fcfs":
        raise ValueError(f"Unsupported scheduler type: {config.scheduler.type}")

    backend = MockBackend(token_delay_ms=config.backend.mock_token_delay_ms)
    scheduler = FCFSScheduler(max_batch_size=config.scheduler.max_batch_size)
    return LLMEngine(backend=backend, scheduler=scheduler, metrics=Metrics())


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

