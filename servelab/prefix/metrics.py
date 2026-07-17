from __future__ import annotations

from collections import Counter as ValueCounter
from typing import Any

from prometheus_client import Counter, Gauge, Histogram

from servelab.prefix.types import DirectorySource, PrefixMatchResult, ShadowDecision


PREFIX_DIRECTORY_BLOCKS = Gauge(
    "servelab_prefix_directory_blocks",
    "Prefix Directory block presences by worker and evidence source.",
    ["worker_id", "source"],
)
PREFIX_DIRECTORY_WORKERS = Gauge(
    "servelab_prefix_directory_workers",
    "Workers currently represented in the Prefix Directory.",
)
PREFIX_DIRECTORY_UPDATES_TOTAL = Counter(
    "servelab_prefix_directory_updates_total",
    "Prefix Directory updates by event type, evidence source, and outcome.",
    ["event_type", "source", "outcome"],
)
PREFIX_DIRECTORY_EVICTIONS_TOTAL = Counter(
    "servelab_prefix_directory_evictions_total",
    "Prefix Directory entries evicted by reason.",
    ["reason"],
)
PREFIX_LOOKUP_TOTAL = Counter(
    "servelab_prefix_lookup_total",
    "Prefix Directory lookups by outcome and directory mode.",
    ["outcome", "directory_mode"],
)
PREFIX_MATCHED_TOKENS = Histogram(
    "servelab_prefix_matched_tokens",
    "Consecutive prompt tokens predicted reusable by the Prefix Directory.",
    buckets=(0, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096),
)
PREFIX_MATCH_RATIO = Histogram(
    "servelab_prefix_match_ratio",
    "Consecutive prefix match ratio predicted by the Prefix Directory.",
    buckets=(0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0),
)
PREFIX_SHADOW_DECISIONS_TOTAL = Counter(
    "servelab_prefix_shadow_decisions_total",
    "Shadow prefix decisions; these do not alter real request routing.",
    ["actual_policy", "agreement", "directory_mode"],
)
PREFIX_SHADOW_POTENTIAL_TOKENS = Histogram(
    "servelab_prefix_shadow_potential_tokens",
    "Additional matched tokens predicted by a shadow prefix decision.",
    buckets=(0, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096),
)
PREFIX_DIRECTORY_STALE_ENTRIES = Gauge(
    "servelab_prefix_directory_stale_entries",
    "Expired Prefix Directory entries awaiting cleanup.",
)
KV_EVENT_SOURCE_HEALTH = Gauge(
    "servelab_kv_event_source_health",
    "KV event source health (1 healthy, 0 not exact-usable).",
    ["worker_id"],
)
KV_EVENT_LAG_SECONDS = Gauge(
    "servelab_kv_event_lag_seconds",
    "Latest publisher-to-consumer KV event transport lag.",
    ["worker_id"],
)
KV_EVENT_SEQUENCE_GAPS = Gauge(
    "servelab_kv_event_sequence_gaps",
    "Cumulative sequence gaps observed by the current Gateway process.",
    ["worker_id"],
)
KV_EVENT_DUPLICATES = Gauge(
    "servelab_kv_event_duplicates",
    "Cumulative duplicate event batches observed by the current Gateway process.",
    ["worker_id"],
)
KV_EVENT_OUT_OF_ORDER = Gauge(
    "servelab_kv_event_out_of_order",
    "Cumulative out-of-order event batches observed by the current Gateway process.",
    ["worker_id"],
)
KV_EVENT_RUNTIME_BLOCK_SIZE = Gauge(
    "servelab_kv_event_runtime_block_size_tokens",
    "Backend-verified KV event block size in tokens.",
    ["worker_id"],
)
PREFIX_ROUTER_DECISION_SECONDS = Histogram(
    "servelab_prefix_router_decision_seconds",
    "Prefix routing context and decision latency.",
    ["policy"],
    buckets=(0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1),
)
PREFIX_ROUTER_FALLBACKS_TOTAL = Counter(
    "servelab_prefix_router_fallbacks_total",
    "Prefix router fallbacks by bounded reason code.",
    ["policy", "reason"],
)
PREFIX_ROUTER_OVERRIDES_TOTAL = Counter(
    "servelab_prefix_router_overrides_total",
    "Requests selected by an active prefix routing policy.",
    ["policy"],
)
PREFIX_ROUTER_STAGE_SECONDS = Histogram(
    "servelab_prefix_router_stage_seconds",
    "Sampled KV router hot-path stage latency.",
    ["policy", "mode", "stage"],
    buckets=(
        0.000001,
        0.000005,
        0.00001,
        0.00005,
        0.0001,
        0.0005,
        0.001,
        0.005,
        0.01,
        0.05,
    ),
)
PREFIX_TOKENIZER_CACHE_TOTAL = Counter(
    "servelab_prefix_tokenizer_cache_total",
    "Sampled tokenization cache outcomes.",
    ["outcome"],
)


class PrefixMetrics:
    def __init__(self) -> None:
        self._known_block_labels: set[tuple[str, str]] = set()

    def observe_update(
        self, event_type: str, source: DirectorySource, outcome: str
    ) -> None:
        PREFIX_DIRECTORY_UPDATES_TOTAL.labels(
            event_type=event_type,
            source=source.value,
            outcome=outcome,
        ).inc()

    def observe_eviction(self, reason: str, count: int) -> None:
        PREFIX_DIRECTORY_EVICTIONS_TOTAL.labels(reason=reason).inc(count)

    def observe_lookup(self, result: PrefixMatchResult) -> None:
        outcome = "hit" if result.matched_full_blocks else "miss"
        PREFIX_LOOKUP_TOTAL.labels(
            outcome=outcome,
            directory_mode=result.directory_mode.value,
        ).inc()
        PREFIX_MATCHED_TOKENS.observe(result.matched_tokens)
        PREFIX_MATCH_RATIO.observe(result.match_ratio)

    def observe_shadow(self, decision: ShadowDecision, actual_policy: str) -> None:
        PREFIX_SHADOW_DECISIONS_TOTAL.labels(
            actual_policy=actual_policy,
            agreement="true" if decision.decision_agreement else "false",
            directory_mode=decision.directory_mode.value,
        ).inc()
        PREFIX_SHADOW_POTENTIAL_TOKENS.observe(
            decision.potential_additional_matched_tokens
        )

    def observe_event_health(self, snapshot: Any) -> None:
        worker_id = snapshot.worker_id
        KV_EVENT_SOURCE_HEALTH.labels(worker_id=worker_id).set(
            1 if snapshot.state.value == "HEALTHY" and snapshot.block_size_verified else 0
        )
        KV_EVENT_LAG_SECONDS.labels(worker_id=worker_id).set(
            snapshot.event_lag_seconds or 0.0
        )
        KV_EVENT_SEQUENCE_GAPS.labels(worker_id=worker_id).set(
            snapshot.sequence_gap_count
        )
        KV_EVENT_DUPLICATES.labels(worker_id=worker_id).set(snapshot.duplicate_count)
        KV_EVENT_OUT_OF_ORDER.labels(worker_id=worker_id).set(
            snapshot.out_of_order_count
        )
        KV_EVENT_RUNTIME_BLOCK_SIZE.labels(worker_id=worker_id).set(
            snapshot.runtime_block_size or 0
        )

    def observe_router_decision(
        self,
        *,
        policy: str,
        seconds: float,
        fallback_used: bool,
        reason: str,
    ) -> None:
        PREFIX_ROUTER_DECISION_SECONDS.labels(policy=policy).observe(seconds)
        if fallback_used:
            PREFIX_ROUTER_FALLBACKS_TOTAL.labels(
                policy=policy, reason=reason
            ).inc()
        else:
            PREFIX_ROUTER_OVERRIDES_TOTAL.labels(policy=policy).inc()

    def observe_hot_path(self, profile: Any) -> None:
        stages = {
            "request_normalization": profile.request_normalization_us,
            "chat_template": profile.chat_template_us,
            "tokenization": profile.tokenization_us,
            "tokenizer_cache_lookup": profile.tokenizer_cache_lookup_us,
            "block_hashing": profile.block_hashing_us,
            "directory_lookup": profile.directory_lookup_us,
            "prefix_match": profile.prefix_match_us,
            "load_feature_read": profile.load_feature_read_us,
            "cost_model": profile.cost_model_us,
            "diagnostic_record": profile.diagnostic_record_us,
            "total_router": profile.total_router_us,
        }
        for stage, microseconds in stages.items():
            PREFIX_ROUTER_STAGE_SECONDS.labels(
                policy=profile.policy,
                mode=profile.mode,
                stage=stage,
            ).observe(max(0.0, microseconds) / 1_000_000)
        PREFIX_TOKENIZER_CACHE_TOTAL.labels(
            outcome="hit" if profile.tokenizer_cache_hit else "miss"
        ).inc()

    def set_directory_state(
        self,
        entries: dict[str, dict[str, Any]],
        worker_blocks: dict[str, set[str]],
        *,
        stale_entries: int,
    ) -> None:
        counts: ValueCounter[tuple[str, str]] = ValueCounter()
        for workers in entries.values():
            for worker_id, presence in workers.items():
                counts[(worker_id, presence.source.value)] += 1
        current = set(counts)
        for worker_id, source in self._known_block_labels - current:
            PREFIX_DIRECTORY_BLOCKS.labels(worker_id=worker_id, source=source).set(0)
        for (worker_id, source), count in counts.items():
            PREFIX_DIRECTORY_BLOCKS.labels(worker_id=worker_id, source=source).set(
                count
            )
        self._known_block_labels = current
        PREFIX_DIRECTORY_WORKERS.set(len(worker_blocks))
        PREFIX_DIRECTORY_STALE_ENTRIES.set(stale_entries)
