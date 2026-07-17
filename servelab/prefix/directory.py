from __future__ import annotations

import asyncio
import time
from collections import Counter
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, Mapping

from servelab.prefix.security import short_digest
from servelab.prefix.types import (
    BlockHashChain,
    BlockLifecycleState,
    DirectoryMode,
    DirectorySource,
    DirectoryUpdateResult,
    PrefixMatchResult,
    WorkerBlockPresence,
)


@dataclass(frozen=True, slots=True)
class PrefixDirectoryReadSnapshot:
    entries: Mapping[str, Mapping[str, WorkerBlockPresence]]
    worker_generations: Mapping[str, int]
    size: int
    version: int
    created_monotonic: float

    @classmethod
    def empty(cls) -> PrefixDirectoryReadSnapshot:
        return cls(
            entries=MappingProxyType({}),
            worker_generations=MappingProxyType({}),
            size=0,
            version=0,
            created_monotonic=time.monotonic(),
        )

    def first_block_workers(
        self,
        block_hash: str,
        *,
        healthy_worker_ids: frozenset[str],
        generations: Mapping[str, int],
        now: float | None = None,
        exact_only: bool = True,
    ) -> frozenset[str]:
        timestamp = time.monotonic() if now is None else now
        matches = {
            worker_id
            for worker_id, presence in self.entries.get(block_hash, {}).items()
            if worker_id in healthy_worker_ids
            and presence.expiry_time > timestamp
            and presence.generation == generations.get(worker_id, 0)
            and (
                not exact_only
                or (
                    presence.source is DirectorySource.EXACT_EVENT
                    and presence.lifecycle_state
                    is BlockLifecycleState.EVENT_CONFIRMED
                )
            )
        }
        return frozenset(matches)

    def match(
        self,
        worker_id: str,
        chain: BlockHashChain,
        *,
        generation: int | None = None,
        now: float | None = None,
        exact_only: bool = False,
    ) -> PrefixMatchResult:
        timestamp = time.monotonic() if now is None else now
        expected_generation = (
            self.worker_generations.get(worker_id, 0)
            if generation is None
            else generation
        )
        compatible: list[WorkerBlockPresence | None] = []
        stale = 0
        for block_hash in chain.block_hashes:
            presence = self.entries.get(block_hash, {}).get(worker_id)
            if presence is not None and presence.expiry_time <= timestamp:
                stale += 1
                presence = None
            if presence is not None and not PrefixDirectory._compatible(
                presence, chain, expected_generation
            ):
                presence = None
            if (
                presence is not None
                and exact_only
                and (
                    presence.source is not DirectorySource.EXACT_EVENT
                    or presence.lifecycle_state
                    is not BlockLifecycleState.EVENT_CONFIRMED
                )
            ):
                presence = None
            compatible.append(presence)
        return _match_result(worker_id, chain, compatible, stale)


class PrefixDirectory:
    def __init__(
        self,
        *,
        max_blocks: int = 100_000,
        default_ttl_seconds: float = 30.0,
        mode: DirectoryMode = DirectoryMode.APPROXIMATE,
        metrics: Any | None = None,
    ) -> None:
        if max_blocks <= 0:
            raise ValueError("max_blocks must be greater than zero")
        if default_ttl_seconds <= 0:
            raise ValueError("default_ttl_seconds must be greater than zero")
        self.max_blocks = max_blocks
        self.default_ttl_seconds = default_ttl_seconds
        self.mode = mode
        self._metrics = metrics
        self._entries: dict[str, dict[str, WorkerBlockPresence]] = {}
        self._worker_blocks: dict[str, set[str]] = {}
        self._worker_generations: dict[str, int] = {}
        self._lock = asyncio.Lock()
        self._evictions: Counter[str] = Counter()
        self._snapshot_version = 0
        self._read_snapshot = PrefixDirectoryReadSnapshot.empty()

    @property
    def eviction_counts(self) -> dict[str, int]:
        return dict(self._evictions)

    def read_snapshot(self) -> PrefixDirectoryReadSnapshot:
        return self._read_snapshot

    async def insert(
        self,
        presence: WorkerBlockPresence,
        *,
        now: float | None = None,
        publish_snapshot: bool = True,
    ) -> DirectoryUpdateResult:
        timestamp = time.monotonic() if now is None else now
        async with self._lock:
            result = self._insert_locked(presence, timestamp)
            if publish_snapshot:
                self._publish_read_snapshot_locked()
                self._sync_metrics_locked()
            return result

    async def observe_chain(
        self,
        worker_id: str,
        chain: BlockHashChain,
        *,
        source: DirectorySource,
        generation: int,
        ttl_seconds: float | None = None,
        event_sequence_start: int | None = None,
        now: float | None = None,
    ) -> tuple[DirectoryUpdateResult, ...]:
        timestamp = time.monotonic() if now is None else now
        ttl = self.default_ttl_seconds if ttl_seconds is None else ttl_seconds
        if ttl <= 0:
            raise ValueError("ttl_seconds must be greater than zero")
        if source is DirectorySource.WORKER_METRIC:
            results = tuple(
                DirectoryUpdateResult("AGGREGATE_ONLY")
                for _ in chain.block_hashes
            )
            for _ in results:
                self._record_update("BLOCK_CREATED", source, "AGGREGATE_ONLY")
            return results
        results: list[DirectoryUpdateResult] = []
        async with self._lock:
            self._set_generation_locked(worker_id, generation)
            for index, block_hash in enumerate(chain.block_hashes):
                sequence = (
                    event_sequence_start + index
                    if event_sequence_start is not None
                    else None
                )
                results.append(
                    self._insert_locked(
                        WorkerBlockPresence(
                            block_hash=block_hash,
                            worker_id=worker_id,
                            source=source,
                            confidence=source.confidence,
                            first_seen=timestamp,
                            last_seen=timestamp,
                            expiry_time=timestamp + ttl,
                            generation=generation,
                            model_fingerprint=chain.model_fingerprint,
                            tokenizer_fingerprint=chain.tokenizer_fingerprint,
                            tenant_fingerprint=chain.tenant_fingerprint,
                            block_size=chain.block_size,
                            event_sequence=sequence,
                        ),
                        timestamp,
                    )
                )
            self._publish_read_snapshot_locked()
            self._sync_metrics_locked()
        return tuple(results)

    async def remove(
        self,
        worker_id: str,
        block_hash: str,
        *,
        source: DirectorySource = DirectorySource.EXACT_EVENT,
        event_sequence: int | None = None,
        publish_snapshot: bool = True,
    ) -> DirectoryUpdateResult:
        async with self._lock:
            existing = self._entries.get(block_hash, {}).get(worker_id)
            if existing is None:
                result = DirectoryUpdateResult("NOT_FOUND")
            elif (
                event_sequence is not None
                and existing.event_sequence is not None
                and event_sequence < existing.event_sequence
            ):
                result = DirectoryUpdateResult("OUT_OF_ORDER")
            elif source is not DirectorySource.EXACT_EVENT and source.confidence < existing.confidence:
                result = DirectoryUpdateResult("LOWER_CONFIDENCE_IGNORED")
            else:
                self._remove_locked(worker_id, block_hash)
                result = DirectoryUpdateResult("REMOVED")
            self._record_update("BLOCK_REMOVED", source, result.outcome)
            if publish_snapshot:
                self._publish_read_snapshot_locked()
                self._sync_metrics_locked()
            return result

    async def publish_read_snapshot(self) -> int:
        async with self._lock:
            self._publish_read_snapshot_locked()
            self._sync_metrics_locked()
            return self._read_snapshot.version

    async def remove_worker(self, worker_id: str, *, reason: str = "worker_down") -> int:
        async with self._lock:
            removed = self._remove_worker_locked(worker_id)
            self._evictions[reason] += removed
            self._record_eviction(reason, removed)
            self._publish_read_snapshot_locked()
            self._sync_metrics_locked()
            return removed

    async def set_worker_generation(self, worker_id: str, generation: int) -> int:
        async with self._lock:
            removed = self._set_generation_locked(worker_id, generation)
            self._publish_read_snapshot_locked()
            self._sync_metrics_locked()
            return removed

    async def expire(self, *, now: float | None = None) -> int:
        timestamp = time.monotonic() if now is None else now
        async with self._lock:
            stale = [
                (worker_id, block_hash)
                for block_hash, workers in self._entries.items()
                for worker_id, presence in workers.items()
                if presence.expiry_time <= timestamp
            ]
            for worker_id, block_hash in stale:
                self._remove_locked(worker_id, block_hash)
            self._evictions["ttl"] += len(stale)
            self._record_eviction("ttl", len(stale))
            self._publish_read_snapshot_locked()
            self._sync_metrics_locked()
            return len(stale)

    async def match(
        self,
        worker_id: str,
        chain: BlockHashChain,
        *,
        generation: int | None = None,
        now: float | None = None,
    ) -> PrefixMatchResult:
        timestamp = time.monotonic() if now is None else now
        async with self._lock:
            expected_generation = (
                self._worker_generations.get(worker_id, 0)
                if generation is None
                else generation
            )
            compatible: list[WorkerBlockPresence | None] = []
            stale = 0
            stale_keys: list[str] = []
            for block_hash in chain.block_hashes:
                presence = self._entries.get(block_hash, {}).get(worker_id)
                if presence is not None and presence.expiry_time <= timestamp:
                    stale += 1
                    stale_keys.append(block_hash)
                    presence = None
                if presence is not None and not self._compatible(
                    presence, chain, expected_generation
                ):
                    presence = None
                compatible.append(presence)

            for block_hash in stale_keys:
                self._remove_locked(worker_id, block_hash)
            if stale_keys:
                self._evictions["ttl"] += len(stale_keys)
                self._record_eviction("ttl", len(stale_keys))

            set_overlap = sum(presence is not None for presence in compatible)
            consecutive = 0
            matched_presences: list[WorkerBlockPresence] = []
            for presence in compatible:
                if presence is None:
                    break
                consecutive += 1
                matched_presences.append(presence)
            matched_tokens = consecutive * chain.block_size
            ratio = (
                matched_tokens / chain.total_prompt_tokens
                if chain.total_prompt_tokens
                else 0.0
            )
            first_missing = (
                consecutive if consecutive < chain.full_block_count else None
            )
            quality = min(
                (presence.confidence for presence in matched_presences),
                default=0.0,
            )
            sources = tuple(presence.source for presence in matched_presences)
            mode = self._match_mode(sources)
            result = PrefixMatchResult(
                total_prompt_tokens=chain.total_prompt_tokens,
                full_block_count=chain.full_block_count,
                partial_block_tokens=chain.partial_block_tokens,
                matched_full_blocks=consecutive,
                matched_tokens=matched_tokens,
                match_ratio=ratio,
                consecutive_prefix_blocks=consecutive,
                first_missing_block_index=first_missing,
                set_overlap_blocks=set_overlap,
                directory_source_quality=quality,
                directory_mode=mode,
                stale_blocks_ignored=stale,
                worker_id=worker_id,
                matched_sources=sources,
            )
            if self._metrics is not None:
                self._metrics.observe_lookup(result)
            self._sync_metrics_locked()
            return result

    async def snapshot(self, *, now: float | None = None) -> dict[str, Any]:
        timestamp = time.monotonic() if now is None else now
        async with self._lock:
            entries = []
            for block_hash, workers in sorted(self._entries.items()):
                for worker_id, presence in sorted(workers.items()):
                    entries.append(
                        {
                            "block": short_digest(block_hash),
                            "worker_id": worker_id,
                            "source": presence.source.value,
                            "confidence": presence.confidence,
                            "generation": presence.generation,
                            "block_size": presence.block_size,
                            "stale": presence.expiry_time <= timestamp,
                            "ttl_remaining_seconds": max(
                                0.0, presence.expiry_time - timestamp
                            ),
                        }
                    )
            return {
                "mode": self.mode.value,
                "workers": len(self._worker_blocks),
                "entries": entries,
                "evictions": dict(self._evictions),
            }

    async def size(self) -> int:
        async with self._lock:
            return self._size_locked()

    def _insert_locked(
        self, presence: WorkerBlockPresence, now: float
    ) -> DirectoryUpdateResult:
        if presence.expiry_time <= now:
            result = DirectoryUpdateResult("STALE_REJECTED")
            self._record_update("BLOCK_CREATED", presence.source, result.outcome)
            return result
        current_generation = self._worker_generations.get(presence.worker_id)
        if current_generation is None:
            self._worker_generations[presence.worker_id] = presence.generation
        elif presence.generation < current_generation:
            result = DirectoryUpdateResult("OLD_GENERATION_IGNORED")
            self._record_update("BLOCK_CREATED", presence.source, result.outcome)
            return result
        elif presence.generation > current_generation:
            self._set_generation_locked(presence.worker_id, presence.generation)

        existing = self._entries.get(presence.block_hash, {}).get(presence.worker_id)
        if existing is not None:
            if (
                presence.event_sequence is not None
                and existing.event_sequence is not None
                and presence.event_sequence < existing.event_sequence
            ):
                result = DirectoryUpdateResult("OUT_OF_ORDER")
                self._record_update("BLOCK_CREATED", presence.source, result.outcome)
                return result
            if presence.confidence < existing.confidence and existing.expiry_time > now:
                result = DirectoryUpdateResult("LOWER_CONFIDENCE_IGNORED")
                self._record_update("BLOCK_CREATED", presence.source, result.outcome)
                return result
            presence = replace(presence, first_seen=existing.first_seen)
            outcome = "UPDATED"
        else:
            outcome = "INSERTED"

        self._entries.setdefault(presence.block_hash, {})[
            presence.worker_id
        ] = presence
        self._worker_blocks.setdefault(presence.worker_id, set()).add(
            presence.block_hash
        )
        evicted = self._enforce_capacity_locked()
        result = DirectoryUpdateResult(outcome, evicted_entries=evicted)
        self._record_update("BLOCK_CREATED", presence.source, result.outcome)
        return result

    def _enforce_capacity_locked(self) -> int:
        evicted = 0
        while self._size_locked() > self.max_blocks:
            oldest = min(
                (
                    (presence.last_seen, worker_id, block_hash)
                    for block_hash, workers in self._entries.items()
                    for worker_id, presence in workers.items()
                ),
                default=None,
            )
            if oldest is None:
                break
            _, worker_id, block_hash = oldest
            self._remove_locked(worker_id, block_hash)
            evicted += 1
        if evicted:
            self._evictions["capacity"] += evicted
            self._record_eviction("capacity", evicted)
        return evicted

    def _set_generation_locked(self, worker_id: str, generation: int) -> int:
        current = self._worker_generations.get(worker_id)
        if current == generation:
            return 0
        removed = self._remove_worker_locked(worker_id)
        self._worker_generations[worker_id] = generation
        if removed:
            self._evictions["generation"] += removed
            self._record_eviction("generation", removed)
        return removed

    def _remove_worker_locked(self, worker_id: str) -> int:
        block_hashes = tuple(self._worker_blocks.get(worker_id, ()))
        for block_hash in block_hashes:
            self._remove_locked(worker_id, block_hash)
        return len(block_hashes)

    def _remove_locked(self, worker_id: str, block_hash: str) -> None:
        workers = self._entries.get(block_hash)
        if workers is None:
            return
        workers.pop(worker_id, None)
        if not workers:
            self._entries.pop(block_hash, None)
        worker_blocks = self._worker_blocks.get(worker_id)
        if worker_blocks is not None:
            worker_blocks.discard(block_hash)
            if not worker_blocks:
                self._worker_blocks.pop(worker_id, None)

    @staticmethod
    def _compatible(
        presence: WorkerBlockPresence,
        chain: BlockHashChain,
        generation: int,
    ) -> bool:
        return (
            presence.generation == generation
            and presence.model_fingerprint == chain.model_fingerprint
            and presence.tokenizer_fingerprint == chain.tokenizer_fingerprint
            and presence.tenant_fingerprint == chain.tenant_fingerprint
            and presence.block_size == chain.block_size
        )

    def _match_mode(self, sources: tuple[DirectorySource, ...]) -> DirectoryMode:
        if not sources:
            return DirectoryMode.EMPTY
        if all(source is DirectorySource.EXACT_EVENT for source in sources):
            return DirectoryMode.EXACT
        if all(source is DirectorySource.TRACE_REPLAY for source in sources):
            return DirectoryMode.TRACE_REPLAY
        return DirectoryMode.APPROXIMATE

    def _size_locked(self) -> int:
        return sum(len(workers) for workers in self._entries.values())

    def _record_update(
        self, event_type: str, source: DirectorySource, outcome: str
    ) -> None:
        if self._metrics is not None:
            self._metrics.observe_update(event_type, source, outcome)

    def _record_eviction(self, reason: str, count: int) -> None:
        if count and self._metrics is not None:
            self._metrics.observe_eviction(reason, count)

    def _sync_metrics_locked(self) -> None:
        if self._metrics is not None:
            self._metrics.set_directory_state(
                self._entries,
                self._worker_blocks,
                stale_entries=sum(
                    presence.expiry_time <= time.monotonic()
                    for workers in self._entries.values()
                    for presence in workers.values()
                ),
            )

    def _publish_read_snapshot_locked(self) -> None:
        self._snapshot_version += 1
        entries = {
            block_hash: MappingProxyType(dict(workers))
            for block_hash, workers in self._entries.items()
        }
        self._read_snapshot = PrefixDirectoryReadSnapshot(
            entries=MappingProxyType(entries),
            worker_generations=MappingProxyType(dict(self._worker_generations)),
            size=self._size_locked(),
            version=self._snapshot_version,
            created_monotonic=time.monotonic(),
        )


def _match_result(
    worker_id: str,
    chain: BlockHashChain,
    compatible: list[WorkerBlockPresence | None],
    stale: int,
) -> PrefixMatchResult:
    set_overlap = sum(presence is not None for presence in compatible)
    consecutive = 0
    matched_presences: list[WorkerBlockPresence] = []
    for presence in compatible:
        if presence is None:
            break
        consecutive += 1
        matched_presences.append(presence)
    matched_tokens = consecutive * chain.block_size
    ratio = (
        matched_tokens / chain.total_prompt_tokens
        if chain.total_prompt_tokens
        else 0.0
    )
    first_missing = consecutive if consecutive < chain.full_block_count else None
    quality = min(
        (presence.confidence for presence in matched_presences),
        default=0.0,
    )
    sources = tuple(presence.source for presence in matched_presences)
    if not sources:
        mode = DirectoryMode.EMPTY
    elif all(source is DirectorySource.EXACT_EVENT for source in sources):
        mode = DirectoryMode.EXACT
    elif all(source is DirectorySource.TRACE_REPLAY for source in sources):
        mode = DirectoryMode.TRACE_REPLAY
    else:
        mode = DirectoryMode.APPROXIMATE
    return PrefixMatchResult(
        total_prompt_tokens=chain.total_prompt_tokens,
        full_block_count=chain.full_block_count,
        partial_block_tokens=chain.partial_block_tokens,
        matched_full_blocks=consecutive,
        matched_tokens=matched_tokens,
        match_ratio=ratio,
        consecutive_prefix_blocks=consecutive,
        first_missing_block_index=first_missing,
        set_overlap_blocks=set_overlap,
        directory_source_quality=quality,
        directory_mode=mode,
        stale_blocks_ignored=stale,
        worker_id=worker_id,
        matched_sources=sources,
    )
