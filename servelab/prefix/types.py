from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class DirectorySource(str, Enum):
    EXACT_EVENT = "EXACT_EVENT"
    WORKER_METRIC = "WORKER_METRIC"
    OBSERVED_COMPLETION = "OBSERVED_COMPLETION"
    PREDICTED_INSERTION = "PREDICTED_INSERTION"
    TRACE_REPLAY = "TRACE_REPLAY"
    UNKNOWN = "UNKNOWN"

    @property
    def confidence(self) -> float:
        return {
            DirectorySource.EXACT_EVENT: 1.0,
            DirectorySource.WORKER_METRIC: 0.0,
            DirectorySource.OBSERVED_COMPLETION: 0.65,
            DirectorySource.PREDICTED_INSERTION: 0.4,
            DirectorySource.TRACE_REPLAY: 0.8,
            DirectorySource.UNKNOWN: 0.0,
        }[self]


class DirectoryMode(str, Enum):
    EXACT = "EXACT"
    APPROXIMATE = "APPROXIMATE"
    TRACE_REPLAY = "TRACE_REPLAY"
    EMPTY = "EMPTY"


class BlockSizeSource(str, Enum):
    BACKEND_VERIFIED = "BACKEND_VERIFIED"
    ESTIMATED = "ESTIMATED"


class BlockLifecycleState(str, Enum):
    UNCONFIRMED = "UNCONFIRMED"
    EVENT_CONFIRMED = "EVENT_CONFIRMED"
    REMOVED = "REMOVED"
    STALE = "STALE"


@dataclass(frozen=True, slots=True)
class BlockHashChain:
    block_hashes: tuple[str, ...]
    total_prompt_tokens: int
    full_block_count: int
    partial_block_tokens: int
    block_size: int
    block_size_source: BlockSizeSource
    model_fingerprint: str
    tokenizer_fingerprint: str
    tenant_fingerprint: str
    schema_version: str
    hash_algorithm: str


@dataclass(frozen=True, slots=True)
class WorkerBlockPresence:
    block_hash: str
    worker_id: str
    source: DirectorySource
    confidence: float
    first_seen: float
    last_seen: float
    expiry_time: float
    generation: int
    model_fingerprint: str
    tokenizer_fingerprint: str
    tenant_fingerprint: str
    block_size: int
    event_sequence: int | None = None
    lifecycle_state: BlockLifecycleState = BlockLifecycleState.UNCONFIRMED


@dataclass(frozen=True, slots=True)
class DirectoryUpdateResult:
    outcome: str
    evicted_entries: int = 0


@dataclass(frozen=True, slots=True)
class PrefixMatchResult:
    total_prompt_tokens: int
    full_block_count: int
    partial_block_tokens: int
    matched_full_blocks: int
    matched_tokens: int
    match_ratio: float
    consecutive_prefix_blocks: int
    first_missing_block_index: int | None
    set_overlap_blocks: int
    directory_source_quality: float
    directory_mode: DirectoryMode
    stale_blocks_ignored: int
    worker_id: str
    matched_sources: tuple[DirectorySource, ...] = ()


@dataclass(frozen=True, slots=True)
class ShadowCandidate:
    worker_id: str
    matched_tokens: int
    matched_full_blocks: int
    match_ratio: float
    directory_confidence: float
    active_requests: int
    estimated_uncached_prefill_tokens: int


@dataclass(frozen=True, slots=True)
class ShadowDecision:
    actual_worker_id: str
    shadow_best_prefix_worker_id: str | None
    actual_worker_matched_tokens: int
    shadow_best_matched_tokens: int
    potential_additional_matched_tokens: int
    directory_mode: DirectoryMode
    confidence: float
    decision_agreement: bool
    safe_reason_code: str
    candidates: tuple[ShadowCandidate, ...] = ()
