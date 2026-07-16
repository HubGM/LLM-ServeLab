from __future__ import annotations

import asyncio
from dataclasses import dataclass

from servelab.prefix.block_hasher import TokenBlockHasher
from servelab.prefix.directory import PrefixDirectory
from servelab.prefix.metrics import (
    PREFIX_DIRECTORY_BLOCKS,
    PREFIX_DIRECTORY_EVICTIONS_TOTAL,
    PREFIX_DIRECTORY_STALE_ENTRIES,
    PREFIX_DIRECTORY_UPDATES_TOTAL,
    PREFIX_DIRECTORY_WORKERS,
    PREFIX_LOOKUP_TOTAL,
    PREFIX_MATCHED_TOKENS,
    PREFIX_MATCH_RATIO,
    PREFIX_SHADOW_DECISIONS_TOTAL,
    PREFIX_SHADOW_POTENTIAL_TOKENS,
    PrefixMetrics,
)
from servelab.prefix.shadow import ShadowPrefixAnalyzer
from servelab.prefix.tokenizer import TokenizerFingerprint
from servelab.prefix.types import DirectorySource


class FakePromptTokenizer:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self._fingerprint = TokenizerFingerprint(
            tokenizer_class="tests.FakePromptTokenizer",
            tokenizer_config_hash="a" * 64,
            vocabulary_hash="b" * 64,
            chat_template_hash="c" * 64,
            special_tokens_map_hash="d" * 64,
            normalized_model_id="model",
        )

    @property
    def fingerprint(self) -> TokenizerFingerprint:
        return self._fingerprint

    async def encode_payload(self, payload):
        if self.fail:
            raise RuntimeError("tokenizer unavailable")
        return list(range(1, 9))


@dataclass
class Worker:
    worker_id: str
    active_requests: int = 0
    generation: int = 1


def analyzer(directory=None, *, tokenizer=None, timeout_ms=20):
    return ShadowPrefixAnalyzer(
        directory=directory or PrefixDirectory(),
        hasher=TokenBlockHasher(2),
        tokenizer=tokenizer or FakePromptTokenizer(),
        model_id="model",
        enabled=True,
        timeout_ms=timeout_ms,
    )


def hashed(analyzer_instance):
    return analyzer_instance.hasher.hash_prompt(
        list(range(1, 9)),
        model_id="model",
        tokenizer_fingerprint=analyzer_instance.tokenizer.fingerprint,
    )


def test_shadow_finds_better_worker_without_changing_actual_worker() -> None:
    async def scenario() -> None:
        item = analyzer()
        await item.directory.observe_chain("b", hashed(item), source=DirectorySource.EXACT_EVENT, generation=1)
        result = await item.analyze_tokens(
            list(range(1, 9)), actual_worker_id="a", actual_policy="round_robin", healthy_workers=[Worker("a"), Worker("b")]
        )
        assert result.actual_worker_id == "a"
        assert result.shadow_best_prefix_worker_id == "b"
        assert result.potential_additional_matched_tokens == 8
    asyncio.run(scenario())


def test_shadow_agreement() -> None:
    async def scenario() -> None:
        item = analyzer()
        await item.directory.observe_chain("a", hashed(item), source=DirectorySource.EXACT_EVENT, generation=1)
        result = await item.analyze_tokens(
            list(range(1, 9)), actual_worker_id="a", actual_policy="least_active", healthy_workers=[Worker("a"), Worker("b")]
        )
        assert result.decision_agreement is True
        assert result.safe_reason_code == "shadow_agreement"
    asyncio.run(scenario())


def test_shadow_tokenizer_exception_is_contained() -> None:
    async def scenario() -> None:
        item = analyzer(tokenizer=FakePromptTokenizer(fail=True))
        result = await item.analyze_payload(
            {"messages": []}, actual_worker_id="a", actual_policy="round_robin", healthy_workers=[Worker("a")]
        )
        assert result.safe_reason_code == "shadow_error"
        assert result.actual_worker_id == "a"
    asyncio.run(scenario())


def test_shadow_timeout_is_contained() -> None:
    class SlowDirectory(PrefixDirectory):
        async def match(self, *args, **kwargs):
            await asyncio.sleep(0.05)
            return await super().match(*args, **kwargs)

    async def scenario() -> None:
        item = analyzer(directory=SlowDirectory(), timeout_ms=1)
        result = await item.analyze_tokens(
            list(range(1, 9)), actual_worker_id="a", actual_policy="round_robin", healthy_workers=[Worker("a")]
        )
        assert result.safe_reason_code == "shadow_timeout"
    asyncio.run(scenario())


def test_completed_request_creates_only_approximate_presence() -> None:
    async def scenario() -> None:
        item = analyzer()
        inserted = await item.observe_completion_payload(
            {"messages": []}, worker_id="a", generation=1
        )
        assert inserted == 4
        match = await item.directory.match("a", hashed(item), generation=1)
        assert match.matched_sources == (DirectorySource.PREDICTED_INSERTION,) * 4
    asyncio.run(scenario())


def test_shadow_snapshot_contains_no_prompt_tokens_or_hashes() -> None:
    async def scenario() -> None:
        item = analyzer()
        await item.analyze_tokens(
            list(range(1, 9)), actual_worker_id="a", actual_policy="round_robin", healthy_workers=[Worker("a")]
        )
        text = str(item.snapshot())
        assert "prompt" not in text.lower()
        assert "token_ids" not in text
        assert "block_hash" not in text
    asyncio.run(scenario())


def test_disabled_shadow_returns_without_directory_work() -> None:
    async def scenario() -> None:
        item = analyzer()
        item.enabled = False
        result = await item.analyze_tokens(
            [1, 2], actual_worker_id="a", actual_policy="round_robin", healthy_workers=[Worker("a")]
        )
        assert result.safe_reason_code == "shadow_disabled"
        assert await item.directory.size() == 0
    asyncio.run(scenario())


def test_prefix_metrics_have_only_low_cardinality_labels() -> None:
    prohibited = {"block_hash", "request_id", "session_id", "prompt", "tenant_salt"}
    metrics = [
        PREFIX_DIRECTORY_BLOCKS,
        PREFIX_DIRECTORY_UPDATES_TOTAL,
        PREFIX_LOOKUP_TOTAL,
        PREFIX_SHADOW_DECISIONS_TOTAL,
        PREFIX_DIRECTORY_EVICTIONS_TOTAL,
        PREFIX_DIRECTORY_STALE_ENTRIES,
        PREFIX_DIRECTORY_WORKERS,
        PREFIX_MATCHED_TOKENS,
        PREFIX_MATCH_RATIO,
        PREFIX_SHADOW_POTENTIAL_TOKENS,
    ]
    for metric in metrics:
        assert prohibited.isdisjoint(metric._labelnames)
    assert isinstance(PrefixMetrics(), PrefixMetrics)
