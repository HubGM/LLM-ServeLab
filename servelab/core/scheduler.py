from __future__ import annotations

from typing import Generic, Protocol, TypeVar

from servelab.core.request_queue import RequestQueue


T = TypeVar("T")


class Scheduler(Protocol[T]):
    async def submit(self, item: T) -> None:
        ...

    async def next_batch(self) -> list[T]:
        ...

    async def next_batch_nowait(self) -> list[T]:
        ...

    async def queue_size(self) -> int:
        ...


class FCFSScheduler(Generic[T]):
    def __init__(
        self, request_queue: RequestQueue[T] | None = None, max_batch_size: int = 1
    ) -> None:
        if max_batch_size <= 0:
            raise ValueError("max_batch_size must be greater than 0")
        self._queue = request_queue or RequestQueue[T]()
        self._max_batch_size = max_batch_size

    async def submit(self, item: T) -> None:
        await self._queue.enqueue(item)

    async def next_batch(self) -> list[T]:
        return await self._queue.dequeue_batch(self._max_batch_size)

    async def next_batch_nowait(self) -> list[T]:
        return await self._queue.dequeue_nowait(self._max_batch_size)

    async def queue_size(self) -> int:
        return await self._queue.size()

