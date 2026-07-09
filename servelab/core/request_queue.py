from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
from typing import Deque, Generic, TypeVar


T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class QueuedItem(Generic[T]):
    sequence: int
    item: T


class RequestQueue(Generic[T]):
    def __init__(self) -> None:
        self._items: Deque[QueuedItem[T]] = deque()
        self._next_sequence = 0
        self._condition = asyncio.Condition()

    async def enqueue(self, item: T) -> int:
        async with self._condition:
            sequence = self._next_sequence
            self._next_sequence += 1
            self._items.append(QueuedItem(sequence=sequence, item=item))
            self._condition.notify()
            return sequence

    async def dequeue_batch(self, max_batch_size: int) -> list[T]:
        if max_batch_size <= 0:
            raise ValueError("max_batch_size must be greater than 0")

        async with self._condition:
            while not self._items:
                await self._condition.wait()
            return self._pop_batch(max_batch_size)

    async def dequeue_nowait(self, max_batch_size: int) -> list[T]:
        if max_batch_size <= 0:
            raise ValueError("max_batch_size must be greater than 0")

        async with self._condition:
            if not self._items:
                return []
            return self._pop_batch(max_batch_size)

    async def size(self) -> int:
        async with self._condition:
            return len(self._items)

    def _pop_batch(self, max_batch_size: int) -> list[T]:
        batch: list[T] = []
        while self._items and len(batch) < max_batch_size:
            batch.append(self._items.popleft().item)
        return batch

