from __future__ import annotations

import asyncio

from servelab.prefix.block_hasher import TokenBlockHasher
from servelab.prefix.directory import PrefixDirectory
from servelab.prefix.event_health import EventHealthState, EventHealthTracker
from servelab.prefix.sglang_event_source import SGLangEventDirectoryBridge
from servelab.prefix.sglang_wire import (
    SGLangWireBatch,
    WireAllBlocksCleared,
    WireBlockRemoved,
    WireBlockStored,
)
from servelab.prefix.types import BlockSizeSource, DirectoryMode


def batch(sequence: int, *events) -> SGLangWireBatch:
    return SGLangWireBatch("kv", sequence, 100.0, tuple(events), 0)


def stored(native_hash: int, tokens: tuple[int, ...], parent: int | None = None):
    return WireBlockStored((native_hash,), parent, tokens, len(tokens), None)


def setup_bridge():
    directory = PrefixDirectory(mode=DirectoryMode.EXACT)
    health = EventHealthTracker("worker-a")
    health.mark_started()
    health.observe_batch(0, 100, now_unix=100)
    bridge = SGLangEventDirectoryBridge(
        worker_id="worker-a",
        directory=directory,
        health=health,
        model_id="model",
        tokenizer_fingerprint="tokenizer",
        tenant_cache_salt="tenant",
    )
    return directory, health, bridge


def test_event_insert_matches_request_chain() -> None:
    async def scenario() -> None:
        directory, health, bridge = setup_bridge()
        summary, _ = await bridge.apply_batch(batch(0, stored(101, (1, 2))))
        chain = TokenBlockHasher(2, block_size_source=BlockSizeSource.BACKEND_VERIFIED).hash_prompt(
            [1, 2], model_id="model", tokenizer_fingerprint="tokenizer", tenant_cache_salt="tenant"
        )
        match = await directory.match("worker-a", chain, generation=health.generation)
        assert summary.inserted_blocks == 1
        assert match.matched_tokens == 2
        assert match.directory_mode is DirectoryMode.EXACT
    asyncio.run(scenario())


def test_parent_chain_matches_consecutive_blocks() -> None:
    async def scenario() -> None:
        directory, health, bridge = setup_bridge()
        await bridge.apply_batch(batch(0, stored(101, (1, 2))))
        await bridge.apply_batch(batch(1, stored(102, (3, 4), parent=101)))
        chain = TokenBlockHasher(2, block_size_source=BlockSizeSource.BACKEND_VERIFIED).hash_prompt(
            [1, 2, 3, 4], model_id="model", tokenizer_fingerprint="tokenizer", tenant_cache_salt="tenant"
        )
        assert (await directory.match("worker-a", chain, generation=health.generation)).matched_tokens == 4
    asyncio.run(scenario())


def test_remove_event_deletes_exact_entry() -> None:
    async def scenario() -> None:
        directory, _, bridge = setup_bridge()
        await bridge.apply_batch(batch(0, stored(101, (1, 2))))
        summary, _ = await bridge.apply_batch(batch(1, WireBlockRemoved((101,))))
        assert summary.removed_blocks == 1
        assert await directory.size() == 0
    asyncio.run(scenario())


def test_clear_event_deletes_worker_entries() -> None:
    async def scenario() -> None:
        directory, health, bridge = setup_bridge()
        await bridge.apply_batch(batch(0, stored(101, (1, 2))))
        summary, _ = await bridge.apply_batch(batch(1, WireAllBlocksCleared()))
        assert summary.cleared_blocks == 1
        assert await directory.size() == 0
        assert health.state is EventHealthState.HEALTHY
    asyncio.run(scenario())


def test_worker_restart_invalidates_generation() -> None:
    async def scenario() -> None:
        directory, health, bridge = setup_bridge()
        await bridge.apply_batch(batch(0, stored(101, (1, 2))))
        removed = await bridge.worker_restarted()
        assert removed == 1
        assert health.generation == 1
        assert await directory.size() == 0
    asyncio.run(scenario())


def test_missing_parent_marks_directory_stale() -> None:
    async def scenario() -> None:
        directory, health, bridge = setup_bridge()
        summary, _ = await bridge.apply_batch(batch(1, stored(102, (3, 4), parent=999)))
        assert summary.ignored_events == 1
        assert health.state is EventHealthState.STALE
        assert await directory.size() == 0
    asyncio.run(scenario())


def test_block_size_change_creates_new_generation() -> None:
    async def scenario() -> None:
        directory, health, bridge = setup_bridge()
        await bridge.apply_batch(batch(0, stored(101, (1, 2))))
        await bridge.apply_batch(batch(1, stored(201, (1, 2, 3, 4))))
        assert health.generation == 1
        assert health.runtime_block_size == 4
        assert await directory.size() == 1
    asyncio.run(scenario())


def test_multiple_backend_hashes_are_rejected_safely() -> None:
    async def scenario() -> None:
        directory, health, bridge = setup_bridge()
        event = WireBlockStored((1, 2), None, (1, 2), 2, None)
        summary, _ = await bridge.apply_batch(batch(0, event))
        assert summary.ignored_events == 1
        assert health.state is EventHealthState.STALE
        assert await directory.size() == 0
    asyncio.run(scenario())


def test_partial_backend_block_is_rejected_safely() -> None:
    async def scenario() -> None:
        directory, health, bridge = setup_bridge()
        event = WireBlockStored((1,), None, (1,), 2, None)
        summary, _ = await bridge.apply_batch(batch(0, event))
        assert summary.ignored_events == 1
        assert health.state is EventHealthState.STALE
        assert await directory.size() == 0
    asyncio.run(scenario())


def test_model_and_tokenizer_domains_do_not_cross_match() -> None:
    async def scenario() -> None:
        directory, health, bridge = setup_bridge()
        await bridge.apply_batch(batch(0, stored(101, (1, 2))))
        wrong = TokenBlockHasher(2).hash_prompt(
            [1, 2], model_id="other", tokenizer_fingerprint="other", tenant_cache_salt="tenant"
        )
        match = await directory.match("worker-a", wrong, generation=health.generation)
        assert match.matched_tokens == 0
    asyncio.run(scenario())
