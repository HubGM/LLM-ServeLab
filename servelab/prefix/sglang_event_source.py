from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import zmq
import zmq.asyncio

from servelab.prefix.block_hasher import TokenBlockHasher, TokenHashContext
from servelab.prefix.directory import PrefixDirectory
from servelab.prefix.event_health import (
    EventHealthState,
    EventHealthTracker,
    SequenceDisposition,
)
from servelab.prefix.events import (
    EventSourceHealth,
    EventSourceState,
    KVEvent,
    KVEventSource,
    KVEventType,
)
from servelab.prefix.security import secure_digest
from servelab.prefix.sglang_wire import (
    MalformedWireError,
    OversizedWireError,
    SGLangWireBatch,
    UnknownWireEventError,
    WireAllBlocksCleared,
    WireBlockRemoved,
    WireBlockStored,
    WireDecodeLimits,
    decode_multipart,
)
from servelab.prefix.tokenizer import TokenizerFingerprint
from servelab.prefix.types import (
    BlockSizeSource,
    BlockLifecycleState,
    DirectorySource,
    WorkerBlockPresence,
)


@dataclass(frozen=True, slots=True)
class EventApplySummary:
    inserted_blocks: int = 0
    removed_blocks: int = 0
    cleared_blocks: int = 0
    ignored_events: int = 0


class SGLangEventDirectoryBridge:
    """Converts SGLang-native hash chains into ServeLab's isolated hash domain."""

    def __init__(
        self,
        *,
        worker_id: str,
        directory: PrefixDirectory,
        health: EventHealthTracker,
        model_id: str,
        tokenizer_fingerprint: TokenizerFingerprint | str,
        tenant_cache_salt: str | bytes | None = None,
        exact_ttl_seconds: float = 300.0,
    ) -> None:
        if exact_ttl_seconds <= 0:
            raise ValueError("exact_ttl_seconds must be greater than zero")
        self.worker_id = worker_id
        self.directory = directory
        self.health = health
        self.model_id = model_id
        self.tokenizer_fingerprint = tokenizer_fingerprint
        self.tenant_cache_salt = tenant_cache_salt
        self.exact_ttl_seconds = exact_ttl_seconds
        self._native_to_servelab: dict[int, str] = {}
        self._hasher: TokenBlockHasher | None = None
        self._hash_contexts: dict[str | None, TokenHashContext] = {}

    @property
    def hasher(self) -> TokenBlockHasher | None:
        return self._hasher

    @property
    def event_confirmed_blocks(self) -> int:
        return len(self._native_to_servelab)

    async def apply_batch(
        self,
        batch: SGLangWireBatch,
        *,
        allow_only_clear: bool = False,
    ) -> tuple[EventApplySummary, tuple[KVEvent, ...]]:
        inserted = removed = cleared = ignored = 0
        emitted: list[KVEvent] = []
        for event_index, event in enumerate(batch.events):
            if allow_only_clear and not isinstance(event, WireAllBlocksCleared):
                ignored += 1
                continue
            if isinstance(event, WireBlockStored):
                result = await self._apply_stored(batch, event, event_index)
                if result is None:
                    ignored += 1
                else:
                    inserted += 1
                    emitted.append(result)
            elif isinstance(event, WireBlockRemoved):
                removed_events = await self._apply_removed(batch, event, event_index)
                removed += len(removed_events)
                ignored += max(0, len(event.block_hashes) - len(removed_events))
                emitted.extend(removed_events)
            elif isinstance(event, WireAllBlocksCleared):
                removed_count = await self.directory.remove_worker(
                    self.worker_id, reason="all_blocks_cleared"
                )
                self._native_to_servelab.clear()
                self.health.mark_rebuilt()
                cleared += removed_count
                emitted.append(
                    self._event(
                        batch,
                        event_index,
                        KVEventType.CACHE_CLEARED,
                        block_hash=None,
                        block_size=self.health.runtime_block_size or 0,
                    )
                )
        if inserted or removed:
            await self.directory.publish_read_snapshot()
        if inserted or removed or cleared:
            self.health.observe_snapshot_published(
                correlate_completion=inserted > 0,
            )
        return (
            EventApplySummary(inserted, removed, cleared, ignored),
            tuple(emitted),
        )

    async def worker_restarted(self) -> int:
        self.health.mark_worker_restart()
        self._native_to_servelab.clear()
        self._hasher = None
        self._hash_contexts.clear()
        return await self.directory.set_worker_generation(
            self.worker_id, self.health.generation
        )

    async def _apply_stored(
        self,
        batch: SGLangWireBatch,
        event: WireBlockStored,
        event_index: int,
    ) -> KVEvent | None:
        if len(event.block_hashes) != 1 or len(event.token_ids) != event.block_size:
            self.health.mark_delivery_loss()
            return None

        old_size = self.health.runtime_block_size
        if old_size is not None and old_size != event.block_size:
            self.health.mark_runtime_reconfigured(event.block_size)
            self._native_to_servelab.clear()
            self._hasher = None
            self._hash_contexts.clear()
            await self.directory.set_worker_generation(
                self.worker_id, self.health.generation
            )
        elif not self.health.observe_block_size(event.block_size):
            return None

        if self._hasher is None:
            self._hasher = TokenBlockHasher(
                event.block_size,
                block_size_source=BlockSizeSource.BACKEND_VERIFIED,
            )
        parent_hash: str | None = None
        if event.parent_block_hash is not None:
            parent_hash = self._native_to_servelab.get(event.parent_block_hash)
            if parent_hash is None:
                self.health.mark_delivery_loss()
                return None
        lora_id = str(event.lora_id) if event.lora_id is not None else None
        context = self._hash_contexts.get(lora_id)
        if context is None:
            context = self._hasher.build_context(
                model_id=self.model_id,
                tokenizer_fingerprint=self.tokenizer_fingerprint,
                lora_id=lora_id,
                tenant_cache_salt=self.tenant_cache_salt,
            )
            self._hash_contexts[lora_id] = context
        block_hash = self._hasher.hash_block_with_context(
            event.token_ids,
            parent_block_hash=parent_hash,
            context=context,
        )
        native_hash = event.block_hashes[0]
        self._native_to_servelab[native_hash] = block_hash
        model, tokenizer, tenant = (
            context.model_fingerprint,
            context.tokenizer_digest,
            context.tenant_fingerprint,
        )
        self.health.observe_block_stored(
            receive_monotonic=self.health.last_receive_monotonic
        )
        now = time.monotonic()
        await self.directory.insert(
            WorkerBlockPresence(
                block_hash=block_hash,
                worker_id=self.worker_id,
                source=DirectorySource.EXACT_EVENT,
                confidence=DirectorySource.EXACT_EVENT.confidence,
                first_seen=now,
                last_seen=now,
                expiry_time=now + self.exact_ttl_seconds,
                generation=self.health.generation,
                model_fingerprint=model,
                tokenizer_fingerprint=tokenizer,
                tenant_fingerprint=tenant,
                block_size=event.block_size,
                event_sequence=batch.sequence,
                lifecycle_state=BlockLifecycleState.EVENT_CONFIRMED,
            ),
            now=now,
            publish_snapshot=False,
        )
        return self._event(
            batch,
            event_index,
            KVEventType.BLOCK_CREATED,
            block_hash=block_hash,
            block_size=event.block_size,
            model=model,
            tokenizer=tokenizer,
            tenant=tenant,
        )

    async def _apply_removed(
        self,
        batch: SGLangWireBatch,
        event: WireBlockRemoved,
        event_index: int,
    ) -> tuple[KVEvent, ...]:
        emitted: list[KVEvent] = []
        for offset, native_hash in enumerate(event.block_hashes):
            block_hash = self._native_to_servelab.pop(native_hash, None)
            if block_hash is None:
                continue
            await self.directory.remove(
                self.worker_id,
                block_hash,
                source=DirectorySource.EXACT_EVENT,
                event_sequence=batch.sequence,
                publish_snapshot=False,
            )
            emitted.append(
                self._event(
                    batch,
                    event_index + offset,
                    KVEventType.BLOCK_REMOVED,
                    block_hash=block_hash,
                    block_size=self.health.runtime_block_size or 0,
                )
            )
        return tuple(emitted)

    def _event(
        self,
        batch: SGLangWireBatch,
        event_index: int,
        event_type: KVEventType,
        *,
        block_hash: str | None,
        block_size: int,
        model: str | None = None,
        tokenizer: str | None = None,
        tenant: str | None = None,
    ) -> KVEvent:
        if model is None or tokenizer is None or tenant is None:
            if self._hasher is not None:
                context = self._hash_contexts.get(None)
                if context is None:
                    context = self._hasher.build_context(
                        model_id=self.model_id,
                        tokenizer_fingerprint=self.tokenizer_fingerprint,
                        lora_id=None,
                        tenant_cache_salt=self.tenant_cache_salt,
                    )
                    self._hash_contexts[None] = context
                model, tokenizer, tenant = (
                    context.model_fingerprint,
                    context.tokenizer_digest,
                    context.tenant_fingerprint,
                )
            else:
                model = tokenizer = tenant = "unavailable"
        event_id = secure_digest(
            {
                "worker_id": self.worker_id,
                "generation": self.health.generation,
                "sequence": batch.sequence,
                "event_index": event_index,
                "event_type": event_type.value,
            }
        )
        return KVEvent(
            event_id=event_id,
            worker_id=self.worker_id,
            generation=self.health.generation,
            sequence=batch.sequence,
            event_type=event_type,
            block_hash=block_hash,
            timestamp=time.monotonic(),
            model_fingerprint=model,
            tokenizer_fingerprint=tokenizer,
            tenant_fingerprint=tenant,
            block_size=block_size,
            source=DirectorySource.EXACT_EVENT,
        )


class SGLangKVEventSource(KVEventSource):
    def __init__(
        self,
        *,
        endpoint: str,
        topic: str,
        bridge: SGLangEventDirectoryBridge,
        health: EventHealthTracker,
        limits: WireDecodeLimits | None = None,
        queue_size: int = 10_000,
        context: zmq.asyncio.Context | None = None,
        metrics: Any | None = None,
    ) -> None:
        if queue_size <= 0:
            raise ValueError("queue_size must be greater than zero")
        self.endpoint = endpoint
        self.topic = topic
        self.bridge = bridge
        self.event_health = health
        self.limits = limits or WireDecodeLimits()
        self._context = context or zmq.asyncio.Context.instance()
        self._metrics = metrics
        self._socket: zmq.asyncio.Socket | None = None
        self._task: asyncio.Task[None] | None = None
        self._queue: asyncio.Queue[KVEvent | None] = asyncio.Queue(queue_size)
        self._running = False

    async def start(self) -> None:
        if self._running:
            return
        socket = self._context.socket(zmq.SUB)
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.RCVHWM, self._queue.maxsize)
        socket.setsockopt(zmq.SUBSCRIBE, self.topic.encode("utf-8"))
        socket.connect(self.endpoint)
        self._socket = socket
        self._running = True
        self.event_health.mark_started()
        self._sync_metrics()
        self._task = asyncio.create_task(
            self._receive_loop(),
            name=f"sglang-kv-events-{self.bridge.worker_id}",
        )

    async def stop(self) -> None:
        self._running = False
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        if self._socket is not None:
            self._socket.close(linger=0)
            self._socket = None
        self.event_health.mark_stopped()
        self._sync_metrics()
        with contextlib.suppress(asyncio.QueueFull):
            self._queue.put_nowait(None)

    def health(self) -> EventSourceHealth:
        snapshot = self.event_health.snapshot()
        state = (
            EventSourceState.RUNNING
            if self._running and snapshot.state is not EventHealthState.STOPPED
            else EventSourceState.STOPPED
        )
        return EventSourceHealth(
            state=state,
            source=DirectorySource.EXACT_EVENT,
            detail=(
                f"state={snapshot.state.value}; generation={snapshot.generation}; "
                f"block_size_verified={snapshot.block_size_verified}"
            ),
        )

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

    async def notify_worker_restart(self) -> int:
        return await self.bridge.worker_restarted()

    async def _receive_loop(self) -> None:
        assert self._socket is not None
        while self._running:
            try:
                frames = await self._socket.recv_multipart()
            except asyncio.CancelledError:
                raise
            except zmq.ZMQError:
                self.event_health.mark_reconnect()
                await asyncio.sleep(0.1)
                continue
            try:
                batch = decode_multipart(
                    frames,
                    expected_topic=self.topic,
                    limits=self.limits,
                )
            except OversizedWireError:
                self.event_health.record_decode_error("oversized")
                self._sync_metrics()
                continue
            except UnknownWireEventError:
                self.event_health.record_decode_error("unknown")
                self._sync_metrics()
                continue
            except MalformedWireError:
                self.event_health.record_decode_error("malformed")
                self._sync_metrics()
                continue
            disposition = self.event_health.observe_batch(
                batch.sequence, batch.publisher_timestamp
            )
            if disposition in {
                SequenceDisposition.DUPLICATE,
                SequenceDisposition.OUT_OF_ORDER,
            }:
                continue
            try:
                _, events = await self.bridge.apply_batch(
                    batch,
                    allow_only_clear=disposition is SequenceDisposition.GAP,
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                # Directory/adapter failures must not terminate serving or leave
                # stale exact state eligible for routing.
                self.event_health.record_consumer_error()
                self._sync_metrics()
                continue
            for event in events:
                try:
                    self._queue.put_nowait(event)
                except asyncio.QueueFull:
                    self.event_health.mark_delivery_loss()
                    break
            self._sync_metrics()

    def _sync_metrics(self) -> None:
        if self._metrics is not None:
            self._metrics.observe_event_health(self.event_health.snapshot())
