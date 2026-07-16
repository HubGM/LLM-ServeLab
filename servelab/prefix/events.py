from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from enum import Enum
from itertools import count
from uuid import uuid4

from servelab.prefix.directory import PrefixDirectory
from servelab.prefix.types import (
    BlockHashChain,
    DirectorySource,
    WorkerBlockPresence,
)


class KVEventType(str, Enum):
    BLOCK_CREATED = "BLOCK_CREATED"
    BLOCK_REMOVED = "BLOCK_REMOVED"
    WORKER_RESET = "WORKER_RESET"
    CACHE_CLEARED = "CACHE_CLEARED"
    SNAPSHOT_BEGIN = "SNAPSHOT_BEGIN"
    SNAPSHOT_END = "SNAPSHOT_END"


class EventSourceState(str, Enum):
    STOPPED = "STOPPED"
    RUNNING = "RUNNING"
    DISABLED = "DISABLED"
    UNSUPPORTED = "UNSUPPORTED"


@dataclass(frozen=True, slots=True)
class EventSourceHealth:
    state: EventSourceState
    source: DirectorySource
    detail: str


@dataclass(frozen=True, slots=True)
class KVEvent:
    event_id: str
    worker_id: str
    generation: int
    sequence: int
    event_type: KVEventType
    block_hash: str | None
    timestamp: float
    model_fingerprint: str
    tokenizer_fingerprint: str
    tenant_fingerprint: str
    block_size: int
    source: DirectorySource


class KVEventSource(ABC):
    @abstractmethod
    async def start(self) -> None:
        ...

    @abstractmethod
    async def stop(self) -> None:
        ...

    @abstractmethod
    def health(self) -> EventSourceHealth:
        ...

    @abstractmethod
    def events(self) -> AsyncIterator[KVEvent]:
        ...

    @abstractmethod
    async def snapshot(self) -> tuple[KVEvent, ...]:
        ...


class NoopKVEventSource(KVEventSource):
    async def start(self) -> None:
        return

    async def stop(self) -> None:
        return

    def health(self) -> EventSourceHealth:
        return EventSourceHealth(
            EventSourceState.DISABLED,
            DirectorySource.UNKNOWN,
            "KV event ingestion is disabled",
        )

    async def _events(self) -> AsyncIterator[KVEvent]:
        if False:
            yield _unreachable_event()

    def events(self) -> AsyncIterator[KVEvent]:
        return self._events()

    async def snapshot(self) -> tuple[KVEvent, ...]:
        return ()


class ApproximateKVEventSource(KVEventSource):
    """Completion observations are hypotheses, never cache-presence proof."""

    def __init__(self, *, ttl_seconds: float = 15.0, max_queue_size: int = 10_000) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be greater than zero")
        self.ttl_seconds = ttl_seconds
        self._queue: asyncio.Queue[KVEvent | None] = asyncio.Queue(max_queue_size)
        self._running = False
        self._sequences: dict[str, count] = {}

    async def start(self) -> None:
        self._running = True

    async def stop(self) -> None:
        self._running = False
        try:
            self._queue.put_nowait(None)
        except asyncio.QueueFull:
            self._queue.get_nowait()
            self._queue.put_nowait(None)

    def health(self) -> EventSourceHealth:
        return EventSourceHealth(
            EventSourceState.RUNNING if self._running else EventSourceState.STOPPED,
            DirectorySource.PREDICTED_INSERTION,
            "Approximate completion observations with bounded TTL",
        )

    async def observe_completion(
        self,
        worker_id: str,
        generation: int,
        chain: BlockHashChain,
        *,
        timestamp: float | None = None,
    ) -> int:
        if not self._running:
            raise RuntimeError("Approximate KV event source is not running")
        observed_at = time.monotonic() if timestamp is None else timestamp
        sequence = self._sequences.setdefault(worker_id, count())
        emitted = 0
        for block_hash in chain.block_hashes:
            event = KVEvent(
                event_id=uuid4().hex,
                worker_id=worker_id,
                generation=generation,
                sequence=next(sequence),
                event_type=KVEventType.BLOCK_CREATED,
                block_hash=block_hash,
                timestamp=observed_at,
                model_fingerprint=chain.model_fingerprint,
                tokenizer_fingerprint=chain.tokenizer_fingerprint,
                tenant_fingerprint=chain.tenant_fingerprint,
                block_size=chain.block_size,
                source=DirectorySource.PREDICTED_INSERTION,
            )
            await self._queue.put(event)
            emitted += 1
        return emitted

    async def _events(self) -> AsyncIterator[KVEvent]:
        while self._running or not self._queue.empty():
            event = await self._queue.get()
            if event is None:
                break
            yield event

    def events(self) -> AsyncIterator[KVEvent]:
        return self._events()

    async def snapshot(self) -> tuple[KVEvent, ...]:
        return ()


class SGLangKVEventSourceStub(KVEventSource):
    async def start(self) -> None:
        return

    async def stop(self) -> None:
        return

    def health(self) -> EventSourceHealth:
        return EventSourceHealth(
            EventSourceState.UNSUPPORTED,
            DirectorySource.UNKNOWN,
            "SGLang ZMQ adapter is not enabled or protocol-verified in Prompt 4A",
        )

    async def _events(self) -> AsyncIterator[KVEvent]:
        if False:
            yield _unreachable_event()

    def events(self) -> AsyncIterator[KVEvent]:
        return self._events()

    async def snapshot(self) -> tuple[KVEvent, ...]:
        return ()


class KVEventProcessor:
    def __init__(
        self,
        directory: PrefixDirectory,
        *,
        exact_ttl_seconds: float = 300.0,
        approximate_ttl_seconds: float = 15.0,
        dedupe_capacity: int = 100_000,
    ) -> None:
        self.directory = directory
        self.exact_ttl_seconds = exact_ttl_seconds
        self.approximate_ttl_seconds = approximate_ttl_seconds
        self.dedupe_capacity = dedupe_capacity
        self._seen_ids: OrderedDict[str, None] = OrderedDict()
        self._last_sequences: dict[tuple[str, int], int] = {}
        self._lock = asyncio.Lock()

    async def apply(self, event: KVEvent) -> str:
        async with self._lock:
            if event.event_id in self._seen_ids:
                return "DUPLICATE"
            sequence_key = (event.worker_id, event.generation)
            last_sequence = self._last_sequences.get(sequence_key)
            if last_sequence is not None and event.sequence < last_sequence:
                return "OUT_OF_ORDER"
            self._remember(event.event_id)
            self._last_sequences[sequence_key] = max(
                event.sequence,
                last_sequence if last_sequence is not None else event.sequence,
            )

            if event.event_type is KVEventType.BLOCK_CREATED:
                if event.block_hash is None:
                    return "INVALID"
                ttl = (
                    self.exact_ttl_seconds
                    if event.source is DirectorySource.EXACT_EVENT
                    else self.approximate_ttl_seconds
                )
                result = await self.directory.insert(
                    WorkerBlockPresence(
                        block_hash=event.block_hash,
                        worker_id=event.worker_id,
                        source=event.source,
                        confidence=event.source.confidence,
                        first_seen=event.timestamp,
                        last_seen=event.timestamp,
                        expiry_time=event.timestamp + ttl,
                        generation=event.generation,
                        model_fingerprint=event.model_fingerprint,
                        tokenizer_fingerprint=event.tokenizer_fingerprint,
                        tenant_fingerprint=event.tenant_fingerprint,
                        block_size=event.block_size,
                        event_sequence=event.sequence,
                    ),
                    now=event.timestamp,
                )
                return result.outcome
            if event.event_type is KVEventType.BLOCK_REMOVED:
                if event.block_hash is None:
                    return "INVALID"
                result = await self.directory.remove(
                    event.worker_id,
                    event.block_hash,
                    source=event.source,
                    event_sequence=event.sequence,
                )
                return result.outcome
            if event.event_type in {
                KVEventType.WORKER_RESET,
                KVEventType.CACHE_CLEARED,
                KVEventType.SNAPSHOT_BEGIN,
            }:
                await self.directory.remove_worker(
                    event.worker_id,
                    reason=event.event_type.value.lower(),
                )
                await self.directory.set_worker_generation(
                    event.worker_id, event.generation
                )
                return "RESET"
            if event.event_type is KVEventType.SNAPSHOT_END:
                return "SNAPSHOT_COMPLETE"
            return "IGNORED"

    async def apply_snapshot(self, events: Sequence[KVEvent]) -> tuple[str, ...]:
        return tuple([await self.apply(event) for event in events])

    def _remember(self, event_id: str) -> None:
        self._seen_ids[event_id] = None
        self._seen_ids.move_to_end(event_id)
        while len(self._seen_ids) > self.dedupe_capacity:
            self._seen_ids.popitem(last=False)


def _unreachable_event() -> KVEvent:
    raise RuntimeError("Unreachable")
