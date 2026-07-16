from __future__ import annotations

import asyncio
from dataclasses import replace

from servelab.prefix.block_hasher import TokenBlockHasher
from servelab.prefix.directory import PrefixDirectory
from servelab.prefix.types import DirectorySource, WorkerBlockPresence


def make_chain(tokens: list[int] | None = None):
    return TokenBlockHasher(2).hash_prompt(
        tokens or [1, 2, 3, 4, 5, 6],
        model_id="model",
        tokenizer_fingerprint="tokenizer",
        tenant_cache_salt="tenant-secret",
    )


def presence(chain, index: int, *, worker: str = "a", source=DirectorySource.EXACT_EVENT, now=10.0, generation=1):
    return WorkerBlockPresence(
        block_hash=chain.block_hashes[index],
        worker_id=worker,
        source=source,
        confidence=source.confidence,
        first_seen=now,
        last_seen=now,
        expiry_time=now + 10,
        generation=generation,
        model_fingerprint=chain.model_fingerprint,
        tokenizer_fingerprint=chain.tokenizer_fingerprint,
        tenant_fingerprint=chain.tenant_fingerprint,
        block_size=chain.block_size,
        event_sequence=index,
    )


def test_consecutive_prefix_hit() -> None:
    async def scenario() -> None:
        directory, chain = PrefixDirectory(), make_chain()
        await directory.insert(presence(chain, 0), now=10)
        await directory.insert(presence(chain, 1), now=10)
        result = await directory.match("a", chain, generation=1, now=11)
        assert result.matched_full_blocks == 2
        assert result.matched_tokens == 4
        assert result.first_missing_block_index == 2
    asyncio.run(scenario())


def test_middle_miss_stops_consecutive_match_but_preserves_set_overlap() -> None:
    async def scenario() -> None:
        directory, chain = PrefixDirectory(), make_chain()
        await directory.insert(presence(chain, 0), now=10)
        await directory.insert(presence(chain, 2), now=10)
        result = await directory.match("a", chain, generation=1, now=11)
        assert result.matched_full_blocks == 1
        assert result.set_overlap_blocks == 2
    asyncio.run(scenario())


def test_non_contiguous_only_hit_is_not_a_prefix_match() -> None:
    async def scenario() -> None:
        directory, chain = PrefixDirectory(), make_chain()
        await directory.insert(presence(chain, 1), now=10)
        result = await directory.match("a", chain, generation=1, now=11)
        assert result.matched_tokens == 0
        assert result.set_overlap_blocks == 1
    asyncio.run(scenario())


def test_stale_block_is_ignored_and_removed() -> None:
    async def scenario() -> None:
        directory, chain = PrefixDirectory(), make_chain()
        stale = replace(presence(chain, 0), expiry_time=10.5)
        await directory.insert(stale, now=10)
        result = await directory.match("a", chain, generation=1, now=11)
        assert result.stale_blocks_ignored == 1
        assert await directory.size() == 0
    asyncio.run(scenario())


def test_worker_generation_mismatch_does_not_match() -> None:
    async def scenario() -> None:
        directory, chain = PrefixDirectory(), make_chain()
        await directory.insert(presence(chain, 0, generation=1), now=10)
        assert (await directory.match("a", chain, generation=2, now=11)).matched_tokens == 0
    asyncio.run(scenario())


async def _mismatch(field: str, value: object) -> int:
    directory, chain = PrefixDirectory(), make_chain()
    await directory.insert(presence(chain, 0), now=10)
    changed = replace(chain, **{field: value})
    return (await directory.match("a", changed, generation=1, now=11)).matched_tokens


def test_model_mismatch_does_not_match() -> None:
    assert asyncio.run(_mismatch("model_fingerprint", "other")) == 0


def test_tokenizer_mismatch_does_not_match() -> None:
    assert asyncio.run(_mismatch("tokenizer_fingerprint", "other")) == 0


def test_block_size_mismatch_does_not_match() -> None:
    assert asyncio.run(_mismatch("block_size", 4)) == 0


def test_tenant_isolation_does_not_match() -> None:
    assert asyncio.run(_mismatch("tenant_fingerprint", "other")) == 0


def test_insert_update_and_remove() -> None:
    async def scenario() -> None:
        directory, chain = PrefixDirectory(), make_chain()
        assert (await directory.insert(presence(chain, 0), now=10)).outcome == "INSERTED"
        updated = replace(presence(chain, 0, now=11), event_sequence=2)
        assert (await directory.insert(updated, now=11)).outcome == "UPDATED"
        assert (await directory.remove("a", chain.block_hashes[0], event_sequence=3)).outcome == "REMOVED"
    asyncio.run(scenario())


def test_ttl_expiry() -> None:
    async def scenario() -> None:
        directory, chain = PrefixDirectory(), make_chain()
        await directory.insert(replace(presence(chain, 0), expiry_time=11), now=10)
        assert await directory.expire(now=12) == 1
    asyncio.run(scenario())


def test_lru_capacity_evicts_oldest_presence() -> None:
    async def scenario() -> None:
        directory, chain = PrefixDirectory(max_blocks=2), make_chain()
        for index in range(3):
            await directory.insert(presence(chain, index, now=10 + index), now=10 + index)
        assert await directory.size() == 2
        assert directory.eviction_counts["capacity"] == 1
        result = await directory.match("a", chain, generation=1, now=13)
        assert result.matched_tokens == 0
    asyncio.run(scenario())


def test_worker_down_cleanup() -> None:
    async def scenario() -> None:
        directory, chain = PrefixDirectory(), make_chain()
        await directory.observe_chain("a", chain, source=DirectorySource.EXACT_EVENT, generation=1, now=10)
        assert await directory.remove_worker("a") == 3
        assert await directory.size() == 0
    asyncio.run(scenario())


def test_worker_restart_generation_cleans_old_blocks() -> None:
    async def scenario() -> None:
        directory, chain = PrefixDirectory(), make_chain()
        await directory.observe_chain("a", chain, source=DirectorySource.EXACT_EVENT, generation=1, now=10)
        assert await directory.set_worker_generation("a", 2) == 3
        assert await directory.size() == 0
    asyncio.run(scenario())


def test_lower_confidence_does_not_overwrite_exact_presence() -> None:
    async def scenario() -> None:
        directory, chain = PrefixDirectory(), make_chain()
        await directory.insert(presence(chain, 0), now=10)
        approximate = presence(chain, 0, source=DirectorySource.PREDICTED_INSERTION, now=11)
        result = await directory.insert(approximate, now=11)
        assert result.outcome == "LOWER_CONFIDENCE_IGNORED"
        snapshot = await directory.snapshot(now=11)
        assert snapshot["entries"][0]["source"] == "EXACT_EVENT"
    asyncio.run(scenario())


def test_exact_event_delete_removes_approximate_presence() -> None:
    async def scenario() -> None:
        directory, chain = PrefixDirectory(), make_chain()
        await directory.insert(presence(chain, 0, source=DirectorySource.PREDICTED_INSERTION), now=10)
        result = await directory.remove("a", chain.block_hashes[0], source=DirectorySource.EXACT_EVENT)
        assert result.outcome == "REMOVED"
    asyncio.run(scenario())


def test_concurrent_lookup_and_updates_are_safe() -> None:
    async def scenario() -> None:
        directory, chain = PrefixDirectory(max_blocks=100), make_chain()
        await asyncio.gather(
            *(directory.observe_chain(f"w{index}", chain, source=DirectorySource.TRACE_REPLAY, generation=1, now=10) for index in range(10))
        )
        matches = await asyncio.gather(
            *(directory.match(f"w{index}", chain, generation=1, now=11) for index in range(10))
        )
        assert all(match.matched_full_blocks == 3 for match in matches)
    asyncio.run(scenario())


def test_worker_metric_does_not_claim_block_presence() -> None:
    async def scenario() -> None:
        directory, chain = PrefixDirectory(), make_chain()
        results = await directory.observe_chain("a", chain, source=DirectorySource.WORKER_METRIC, generation=1, now=10)
        assert {result.outcome for result in results} == {"AGGREGATE_ONLY"}
        assert await directory.size() == 0
    asyncio.run(scenario())


def test_snapshot_is_redacted() -> None:
    async def scenario() -> None:
        directory, chain = PrefixDirectory(), make_chain()
        await directory.insert(presence(chain, 0), now=10)
        text = str(await directory.snapshot(now=11))
        assert chain.block_hashes[0] not in text
        assert "tenant-secret" not in text
        assert "token_ids" not in text
    asyncio.run(scenario())
