from __future__ import annotations

import asyncio

from servelab.prefix.block_hasher import TokenBlockHasher
from servelab.prefix.directory import PrefixDirectory
from servelab.prefix.events import (
    ApproximateKVEventSource,
    EventSourceState,
    KVEvent,
    KVEventProcessor,
    KVEventType,
    NoopKVEventSource,
    SGLangKVEventSourceStub,
)
from servelab.prefix.types import DirectorySource


def make_chain():
    return TokenBlockHasher(2).hash_prompt(
        [1, 2, 3, 4],
        model_id="model",
        tokenizer_fingerprint="tokenizer",
        tenant_cache_salt="tenant",
    )


def make_event(event_id: str, sequence: int, event_type=KVEventType.BLOCK_CREATED, block_index=0, generation=1):
    chain = make_chain()
    return KVEvent(
        event_id=event_id,
        worker_id="worker-a",
        generation=generation,
        sequence=sequence,
        event_type=event_type,
        block_hash=(chain.block_hashes[block_index] if event_type in {KVEventType.BLOCK_CREATED, KVEventType.BLOCK_REMOVED} else None),
        timestamp=10.0,
        model_fingerprint=chain.model_fingerprint,
        tokenizer_fingerprint=chain.tokenizer_fingerprint,
        tenant_fingerprint=chain.tenant_fingerprint,
        block_size=chain.block_size,
        source=DirectorySource.EXACT_EVENT,
    )


def test_noop_event_source_is_disabled_and_empty() -> None:
    async def scenario() -> None:
        source = NoopKVEventSource()
        await source.start()
        assert source.health().state is EventSourceState.DISABLED
        assert [event async for event in source.events()] == []
        assert await source.snapshot() == ()
    asyncio.run(scenario())


def test_approximate_source_emits_completion_hypotheses() -> None:
    async def scenario() -> None:
        source = ApproximateKVEventSource(ttl_seconds=2)
        await source.start()
        assert await source.observe_completion("worker-a", 1, make_chain(), timestamp=10) == 2
        await source.stop()
        events = [event async for event in source.events()]
        assert len(events) == 2
        assert all(event.source is DirectorySource.PREDICTED_INSERTION for event in events)
        assert source.ttl_seconds == 2
    asyncio.run(scenario())


def test_sglang_stub_reports_unsupported() -> None:
    source = SGLangKVEventSourceStub()
    assert source.health().state is EventSourceState.UNSUPPORTED


def test_event_processor_rejects_out_of_order_sequence() -> None:
    async def scenario() -> None:
        processor = KVEventProcessor(PrefixDirectory())
        assert await processor.apply(make_event("new", 5)) == "INSERTED"
        assert await processor.apply(make_event("old", 4, block_index=1)) == "OUT_OF_ORDER"
    asyncio.run(scenario())


def test_event_processor_deduplicates_event_id() -> None:
    async def scenario() -> None:
        processor = KVEventProcessor(PrefixDirectory())
        event = make_event("same", 1)
        assert await processor.apply(event) == "INSERTED"
        assert await processor.apply(event) == "DUPLICATE"
    asyncio.run(scenario())


def test_exact_remove_event_deletes_block() -> None:
    async def scenario() -> None:
        directory = PrefixDirectory()
        processor = KVEventProcessor(directory)
        assert await processor.apply(make_event("create", 1)) == "INSERTED"
        assert await processor.apply(make_event("remove", 2, KVEventType.BLOCK_REMOVED)) == "REMOVED"
        assert await directory.size() == 0
    asyncio.run(scenario())


def test_snapshot_begin_resets_worker_generation_and_blocks() -> None:
    async def scenario() -> None:
        directory = PrefixDirectory()
        processor = KVEventProcessor(directory)
        await processor.apply(make_event("create", 1))
        result = await processor.apply(make_event("snapshot", 2, KVEventType.SNAPSHOT_BEGIN, generation=2))
        assert result == "RESET"
        assert await directory.size() == 0
    asyncio.run(scenario())


def test_approximate_event_uses_short_ttl_when_ingested() -> None:
    async def scenario() -> None:
        directory = PrefixDirectory()
        processor = KVEventProcessor(directory, approximate_ttl_seconds=1)
        event = make_event("approx", 1)
        event = KVEvent(
            event_id=event.event_id,
            worker_id=event.worker_id,
            generation=event.generation,
            sequence=event.sequence,
            event_type=event.event_type,
            block_hash=event.block_hash,
            timestamp=event.timestamp,
            model_fingerprint=event.model_fingerprint,
            tokenizer_fingerprint=event.tokenizer_fingerprint,
            tenant_fingerprint=event.tenant_fingerprint,
            block_size=event.block_size,
            source=DirectorySource.PREDICTED_INSERTION,
        )
        await processor.apply(event)
        match = await directory.match("worker-a", make_chain(), generation=1, now=12)
        assert match.stale_blocks_ignored == 1
    asyncio.run(scenario())
