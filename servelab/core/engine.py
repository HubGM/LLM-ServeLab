from __future__ import annotations

import asyncio
import time
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

from servelab.backends.base import Backend
from servelab.core.metrics import Metrics
from servelab.core.request import (
    GenerationOutput,
    GenerationRequest,
    GenerationStreamEvent,
    new_request_id,
)
from servelab.core.scheduler import FCFSScheduler, Scheduler


_STREAM_END = object()


@dataclass(slots=True)
class _EngineJob:
    request: GenerationRequest
    result_future: asyncio.Future[GenerationOutput] | None
    token_queue: asyncio.Queue[object] | None


class LLMEngine:
    def __init__(
        self,
        backend: Backend,
        scheduler: Scheduler[_EngineJob] | None = None,
        metrics: Metrics | None = None,
    ) -> None:
        self._backend = backend
        self._scheduler = scheduler or FCFSScheduler[_EngineJob]()
        self._metrics = metrics or Metrics()
        self._worker_task: asyncio.Task[None] | None = None
        self._worker_lock = asyncio.Lock()

    async def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        max_tokens: int,
    ) -> GenerationOutput:
        request = self._make_request(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            stream=False,
        )
        loop = asyncio.get_running_loop()
        future: asyncio.Future[GenerationOutput] = loop.create_future()
        job = _EngineJob(request=request, result_future=future, token_queue=None)
        await self._submit(job)
        return await future

    async def stream(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        max_tokens: int,
    ):
        request = self._make_request(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            stream=True,
        )
        token_queue: asyncio.Queue[object] = asyncio.Queue()
        job = _EngineJob(request=request, result_future=None, token_queue=token_queue)
        await self._submit(job)

        while True:
            item = await token_queue.get()
            if item is _STREAM_END:
                yield GenerationStreamEvent(
                    request_id=request.request_id,
                    model=request.model,
                    created=request.created,
                    token=None,
                    finish_reason="stop",
                )
                break
            if isinstance(item, BaseException):
                raise item
            yield GenerationStreamEvent(
                request_id=request.request_id,
                model=request.model,
                created=request.created,
                token=str(item),
            )

    async def shutdown(self) -> None:
        if self._worker_task is None:
            return
        self._worker_task.cancel()
        with suppress(asyncio.CancelledError):
            await self._worker_task

    async def _submit(self, job: _EngineJob) -> None:
        await self._scheduler.submit(job)
        self._metrics.set_queue_size(await self._scheduler.queue_size())
        await self._ensure_worker()

    async def _ensure_worker(self) -> None:
        async with self._worker_lock:
            if self._worker_task is None or self._worker_task.done():
                self._worker_task = asyncio.create_task(self._worker_loop())

    async def _worker_loop(self) -> None:
        while True:
            batch = await self._scheduler.next_batch_nowait()
            if not batch:
                async with self._worker_lock:
                    if await self._scheduler.queue_size() == 0:
                        self._worker_task = None
                        return
                continue

            self._metrics.set_queue_size(await self._scheduler.queue_size())
            for job in batch:
                await self._process_job(job)

    async def _process_job(self, job: _EngineJob) -> None:
        mode = "stream" if job.request.stream else "non_stream"
        start = time.perf_counter()
        completion_tokens = 0
        self._metrics.inc_inflight()
        try:
            pieces: list[str] = []
            async for token in self._backend.generate(job.request):
                completion_tokens += 1
                self._metrics.inc_tokens(mode)
                if job.token_queue is not None:
                    await job.token_queue.put(token)
                else:
                    pieces.append(token)

            output = GenerationOutput(
                request_id=job.request.request_id,
                model=job.request.model,
                created=job.request.created,
                text="".join(pieces).strip(),
                prompt_tokens=_estimate_prompt_tokens(job.request.messages),
                completion_tokens=completion_tokens,
            )
            if job.result_future is not None and not job.result_future.done():
                job.result_future.set_result(output)
            if job.token_queue is not None:
                await job.token_queue.put(_STREAM_END)
            self._metrics.inc_request(mode, "success")
        except Exception as exc:
            if job.result_future is not None and not job.result_future.done():
                job.result_future.set_exception(exc)
            if job.token_queue is not None:
                await job.token_queue.put(exc)
            self._metrics.inc_request(mode, "error")
        finally:
            self._metrics.observe_latency(mode, time.perf_counter() - start)
            self._metrics.dec_inflight()

    def _make_request(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        max_tokens: int,
        stream: bool,
    ) -> GenerationRequest:
        return GenerationRequest(
            request_id=new_request_id(),
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            stream=stream,
        )


def _estimate_prompt_tokens(messages: list[dict[str, Any]]) -> int:
    count = 0
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            count += max(1, len(content.split()))
    return count
