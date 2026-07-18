from __future__ import annotations

import asyncio
import json
import time
from dataclasses import replace

import pytest

from servelab.prefix.block_hasher import TokenBlockHasher
from servelab.prefix.directory import PrefixDirectory
from servelab.prefix.event_health import EventHealthTracker
from servelab.prefix.metrics import PREFIX_ROUTER_STAGE_SECONDS
from servelab.prefix.sglang_event_source import SGLangEventDirectoryBridge
from servelab.prefix.sglang_wire import (
    SGLangWireBatch,
    WireAllBlocksCleared,
    WireBlockStored,
)
from servelab.prefix.tokenizer import (
    HuggingFacePromptTokenizer,
    TokenizationResult,
    TokenizerFingerprint,
)
from servelab.prefix.types import (
    BlockLifecycleState,
    DirectoryMode,
    DirectorySource,
    WorkerBlockPresence,
)
from servelab.router.canary import PrefixRoutingMode
from servelab.router.diagnostics import (
    AsyncRouterDiagnosticRecorder,
    RouterHotPathProfile,
)
from servelab.router.live_prefix import LivePrefixRoutingRuntime
from servelab.router.load_and_prefix import (
    LoadAndPrefixCostModel,
    LoadAndPrefixRouter,
)
from servelab.router.prefix_affinity import PrefixAffinityRouter
from servelab.workers.state import HealthStatus, WorkerState


class CountingTokenizer:
    fingerprint = TokenizerFingerprint(
        tokenizer_class="tests.CountingTokenizer",
        tokenizer_config_hash="a" * 64,
        vocabulary_hash="b" * 64,
        chat_template_hash="c" * 64,
        special_tokens_map_hash="d" * 64,
        normalized_model_id="model",
    )

    def __init__(self, token_ids: tuple[int, ...] = (1, 2, 3, 4)) -> None:
        self.token_ids = token_ids
        self.calls = 0
        self.tenant_cache_salts: list[str | bytes | None] = []

    async def encode_payload(self, _payload):
        self.calls += 1
        return list(self.token_ids)

    async def encode_payload_profiled(
        self, _payload, *, tenant_cache_salt=None
    ) -> TokenizationResult:
        self.calls += 1
        self.tenant_cache_salts.append(tenant_cache_salt)
        return TokenizationResult(
            token_ids=self.token_ids,
            request_normalization_us=1.0,
            chat_template_us=2.0,
            tokenization_us=3.0,
            cache_lookup_us=0.5,
            cache_hit=False,
        )


class SlowTokenizer(CountingTokenizer):
    async def encode_payload_profiled(
        self, payload, *, tenant_cache_salt=None
    ) -> TokenizationResult:
        await asyncio.sleep(0.02)
        return await super().encode_payload_profiled(
            payload,
            tenant_cache_salt=tenant_cache_salt,
        )


def worker(worker_id: str, active: int = 0) -> WorkerState:
    return WorkerState(
        worker_id=worker_id,
        backend="sglang",
        model="model",
        base_url=f"http://{worker_id}",
        gpu_id=None,
        health_status=HealthStatus.HEALTHY,
        readiness_status=HealthStatus.HEALTHY,
        active_requests=active,
    )


def cost_model() -> LoadAndPrefixCostModel:
    return LoadAndPrefixCostModel(
        active_request_cost_seconds=0.1,
        queued_request_cost_seconds=0.01,
        stale_base_penalty_seconds=0.1,
        stale_age_penalty_seconds_per_second=0.01,
        low_confidence_penalty_seconds=0.1,
        error_penalty_seconds=0.2,
    )


def setup_runtime(
    *,
    tokenizer: CountingTokenizer | None = None,
    min_matched_tokens: int = 2,
    min_saving_ms: float = 0.0,
    timeout_seconds: float = 0.05,
    policy: str = "prefix_affinity",
    cost_model_available: bool = True,
) -> tuple[
    LivePrefixRoutingRuntime,
    PrefixDirectory,
    dict[str, EventHealthTracker],
    dict[str, SGLangEventDirectoryBridge],
    CountingTokenizer,
]:
    directory = PrefixDirectory(mode=DirectoryMode.EXACT)
    health: dict[str, EventHealthTracker] = {}
    bridges: dict[str, SGLangEventDirectoryBridge] = {}
    active_tokenizer = tokenizer or CountingTokenizer()
    for worker_id in ("a", "b"):
        tracker = EventHealthTracker(worker_id)
        tracker.mark_started()
        tracker.observe_batch(
            0,
            time.time(),
            now_unix=time.time(),
            now_monotonic=10.0,
        )
        tracker.observe_block_size(2)
        health[worker_id] = tracker
        bridges[worker_id] = SGLangEventDirectoryBridge(
            worker_id=worker_id,
            directory=directory,
            health=tracker,
            model_id="model",
            tokenizer_fingerprint=active_tokenizer.fingerprint,
        )
    runtime = LivePrefixRoutingRuntime(
        directory=directory,
        tokenizer=active_tokenizer,
        model_id="model",
        sources={},
        bridges=bridges,
        health=health,
        mode=PrefixRoutingMode.ACTIVE,
        policy=policy,
        prefix_router=PrefixAffinityRouter(),
        load_router=LoadAndPrefixRouter(cost_model()),
        canary_fraction=1.0,
        decision_timeout_seconds=timeout_seconds,
        prefill_tokens_per_second=1000.0,
        decode_tokens_per_second=100.0,
        canary_slo_seconds=1.0,
        min_matched_blocks=1,
        min_matched_tokens=min_matched_tokens,
        min_estimated_prefill_saving_ms=min_saving_ms,
        cost_model_available=cost_model_available,
        diagnostics=AsyncRouterDiagnosticRecorder(
            output_path=None,
            sample_rate=0.0,
        ),
    )
    return runtime, directory, health, bridges, active_tokenizer


def stored_batch(
    sequence: int = 0, token_ids: tuple[int, ...] = (1, 2)
) -> SGLangWireBatch:
    return SGLangWireBatch(
        topic="kv",
        sequence=sequence,
        publisher_timestamp=time.time(),
        events=(
            WireBlockStored(
                block_hashes=(101,),
                parent_block_hash=None,
                token_ids=token_ids,
                block_size=2,
                lora_id=None,
            ),
        ),
        attention_dp_rank=0,
    )


async def route(runtime: LivePrefixRoutingRuntime):
    return await runtime.route(
        payload={"messages": [{"role": "user", "content": "x"}], "max_tokens": 8},
        workers=(worker("a", active=2), worker("b", active=0)),
        stable_session_key="session",
    )


def test_block_stored_before_and_after_active_match() -> None:
    async def scenario() -> None:
        runtime, _, health, bridges, _ = setup_runtime()
        before = await route(runtime)
        assert before.decision.safe_reason_code == "empty_directory_fast_path"
        health["a"].observe_batch(1, time.time(), now_unix=time.time())
        await bridges["a"].apply_batch(stored_batch(sequence=1))
        after = await route(runtime)
        assert after.decision.selected_worker_id == "a"
        assert after.decision.safe_reason_code == "exact_prefix_max_match"

    asyncio.run(scenario())


def test_cache_clear_invalidates_active_snapshot_immediately() -> None:
    async def scenario() -> None:
        runtime, directory, health, bridges, _ = setup_runtime()
        health["a"].observe_batch(1, time.time(), now_unix=time.time())
        await bridges["a"].apply_batch(stored_batch(sequence=1))
        health["a"].observe_batch(2, time.time(), now_unix=time.time())
        await bridges["a"].apply_batch(
            SGLangWireBatch(
                "kv",
                2,
                time.time(),
                (WireAllBlocksCleared(),),
                0,
            )
        )
        assert directory.read_snapshot().size == 0
        assert (await route(runtime)).decision.safe_reason_code == (
            "empty_directory_fast_path"
        )

    asyncio.run(scenario())


def test_generation_reset_invalidates_active_snapshot() -> None:
    async def scenario() -> None:
        runtime, directory, health, bridges, _ = setup_runtime()
        health["a"].observe_batch(1, time.time(), now_unix=time.time())
        await bridges["a"].apply_batch(stored_batch(sequence=1))
        assert await bridges["a"].worker_restarted() == 1
        assert directory.read_snapshot().size == 0
        assert (await route(runtime)).decision.fallback_used

    asyncio.run(scenario())


def test_sequence_gap_forces_least_active_fallback() -> None:
    async def scenario() -> None:
        runtime, _, health, bridges, _ = setup_runtime()
        health["a"].observe_batch(1, time.time(), now_unix=time.time())
        await bridges["a"].apply_batch(stored_batch(sequence=1))
        health["a"].observe_batch(3, time.time(), now_unix=time.time())
        result = await route(runtime)
        assert result.decision.fallback_used
        assert result.decision.safe_reason_code == "event_source_unhealthy"

    asyncio.run(scenario())


def test_event_watermark_and_visibility_delay() -> None:
    tracker = EventHealthTracker("a")
    tracker.mark_started()
    tracker.observe_batch(
        7,
        100.0,
        now_unix=100.2,
        now_monotonic=10.0,
    )
    tracker.observe_block_size(2)
    tracker.record_request_completion(
        request_started_monotonic=9.0,
        request_completed_monotonic=10.5,
    )
    tracker.observe_block_stored(receive_monotonic=10.8)
    tracker.observe_snapshot_published(
        publish_monotonic=10.9,
        correlate_completion=True,
    )
    snapshot = tracker.snapshot()
    assert snapshot.last_sequence == 7
    assert snapshot.last_publisher_timestamp == 100.0
    assert snapshot.last_receive_timestamp == 100.2
    assert snapshot.last_receive_monotonic == 10.0
    assert snapshot.event_visibility_delay_count == 1
    assert snapshot.last_snapshot_publish_monotonic == 10.9
    assert snapshot.event_visibility_delay_p50_seconds == pytest.approx(0.4)


def test_no_full_block_fast_path() -> None:
    async def scenario() -> None:
        runtime, _, health, bridges, _ = setup_runtime(
            tokenizer=CountingTokenizer((9,))
        )
        health["a"].observe_batch(1, time.time(), now_unix=time.time())
        await bridges["a"].apply_batch(stored_batch(sequence=1))
        assert (await route(runtime)).decision.safe_reason_code == (
            "no_full_block_fast_path"
        )

    asyncio.run(scenario())


def test_empty_directory_skips_tokenization() -> None:
    async def scenario() -> None:
        runtime, _, _, _, tokenizer = setup_runtime()
        result = await route(runtime)
        assert result.decision.safe_reason_code == "empty_directory_fast_path"
        assert tokenizer.calls == 0

    asyncio.run(scenario())


def test_zero_first_block_match_fast_path() -> None:
    async def scenario() -> None:
        runtime, _, health, bridges, tokenizer = setup_runtime(
            tokenizer=CountingTokenizer((8, 9, 10, 11))
        )
        health["a"].observe_batch(1, time.time(), now_unix=time.time())
        await bridges["a"].apply_batch(stored_batch(sequence=1))
        result = await route(runtime)
        assert result.decision.safe_reason_code == "zero_first_block_match"
        assert tokenizer.calls == 1

    asyncio.run(scenario())


def test_match_threshold_fast_path() -> None:
    async def scenario() -> None:
        runtime, _, health, bridges, _ = setup_runtime(
            min_matched_tokens=4
        )
        health["a"].observe_batch(1, time.time(), now_unix=time.time())
        await bridges["a"].apply_batch(stored_batch(sequence=1))
        assert (await route(runtime)).decision.safe_reason_code == (
            "prefix_below_match_threshold"
        )

    asyncio.run(scenario())


def test_prefill_saving_threshold_fast_path() -> None:
    async def scenario() -> None:
        runtime, _, health, bridges, _ = setup_runtime(min_saving_ms=10.0)
        health["a"].observe_batch(1, time.time(), now_unix=time.time())
        await bridges["a"].apply_batch(stored_batch(sequence=1))
        assert (await route(runtime)).decision.safe_reason_code == (
            "prefix_below_saving_threshold"
        )

    asyncio.run(scenario())


def test_router_budget_timeout_falls_back() -> None:
    async def scenario() -> None:
        runtime, _, health, bridges, _ = setup_runtime(
            tokenizer=SlowTokenizer(),
            timeout_seconds=0.001,
        )
        health["a"].observe_batch(1, time.time(), now_unix=time.time())
        await bridges["a"].apply_batch(stored_batch(sequence=1))
        result = await route(runtime)
        assert result.decision.safe_reason_code == "router_context_failure"

    asyncio.run(scenario())


def test_canary_baseline_skips_tokenization_outside_bucket() -> None:
    async def scenario() -> None:
        runtime, _, health, bridges, tokenizer = setup_runtime()
        runtime.mode = PrefixRoutingMode.CANARY
        runtime.canary_fraction = 0.0
        health["a"].observe_batch(1, time.time(), now_unix=time.time())
        await bridges["a"].apply_batch(stored_batch(sequence=1))
        result = await route(runtime)
        assert result.decision.safe_reason_code == (
            "outside_deterministic_canary_bucket"
        )
        assert tokenizer.calls == 0

    asyncio.run(scenario())


def test_active_request_tokenizes_only_once() -> None:
    async def scenario() -> None:
        runtime, _, health, bridges, tokenizer = setup_runtime()
        health["a"].observe_batch(1, time.time(), now_unix=time.time())
        await bridges["a"].apply_batch(stored_batch(sequence=1))
        result = await route(runtime)
        assert result.decision.selected_worker_id == "a"
        assert tokenizer.calls == 1

    asyncio.run(scenario())


def test_runtime_passes_bounded_user_as_tokenizer_cache_tenant() -> None:
    async def scenario() -> None:
        runtime, _, health, bridges, tokenizer = setup_runtime()
        health["a"].observe_batch(1, time.time(), now_unix=time.time())
        await bridges["a"].apply_batch(stored_batch(sequence=1))
        await runtime.route(
            payload={
                "messages": [{"role": "user", "content": "x"}],
                "max_tokens": 8,
                "user": "tenant-a",
            },
            workers=(worker("a", active=2), worker("b", active=0)),
            stable_session_key="session",
        )
        assert tokenizer.tenant_cache_salts == ["tenant-a"]

    asyncio.run(scenario())


def test_approximate_entry_never_participates_in_active_exact_route() -> None:
    async def scenario() -> None:
        runtime, directory, health, bridges, tokenizer = setup_runtime()
        health["a"].observe_batch(1, time.time(), now_unix=time.time())
        await bridges["a"].apply_batch(stored_batch(sequence=1))
        await directory.remove_worker("a")
        hasher = bridges["a"].hasher
        assert hasher is not None
        chain = hasher.hash_prompt(
            tokenizer.token_ids,
            model_id="model",
            tokenizer_fingerprint=tokenizer.fingerprint,
        )
        now = time.monotonic()
        await directory.insert(
            WorkerBlockPresence(
                block_hash=chain.block_hashes[0],
                worker_id="a",
                source=DirectorySource.PREDICTED_INSERTION,
                confidence=DirectorySource.PREDICTED_INSERTION.confidence,
                first_seen=now,
                last_seen=now,
                expiry_time=now + 60,
                generation=health["a"].generation,
                model_fingerprint=chain.model_fingerprint,
                tokenizer_fingerprint=chain.tokenizer_fingerprint,
                tenant_fingerprint=chain.tenant_fingerprint,
                block_size=chain.block_size,
                lifecycle_state=BlockLifecycleState.UNCONFIRMED,
            )
        )
        result = await route(runtime)
        assert result.decision.safe_reason_code == "zero_first_block_match"
        assert result.decision.selected_worker_id == "b"

    asyncio.run(scenario())


def test_read_snapshot_is_immutable() -> None:
    directory = PrefixDirectory()
    snapshot = directory.read_snapshot()
    with pytest.raises(TypeError):
        snapshot.entries["x"] = {}  # type: ignore[index]


def test_exact_source_with_unconfirmed_state_is_not_active_eligible() -> None:
    async def scenario() -> None:
        runtime, directory, health, bridges, tokenizer = setup_runtime()
        health["a"].observe_batch(1, time.time(), now_unix=time.time())
        await bridges["a"].apply_batch(stored_batch(sequence=1))
        snapshot = directory.read_snapshot()
        presence = next(iter(snapshot.entries.values()))["a"]
        await directory.remove_worker("a")
        await directory.insert(
            replace(
                presence,
                source=DirectorySource.EXACT_EVENT,
                lifecycle_state=BlockLifecycleState.UNCONFIRMED,
            )
        )
        result = await route(runtime)
        assert result.decision.safe_reason_code == "zero_first_block_match"
        assert tokenizer.calls == 1

    asyncio.run(scenario())


def test_snapshot_lookup_does_not_wait_for_writer_lock() -> None:
    async def scenario() -> None:
        directory = PrefixDirectory()
        chain = TokenBlockHasher(2).hash_prompt(
            [1, 2],
            model_id="model",
            tokenizer_fingerprint="tokenizer",
        )
        await directory._lock.acquire()
        try:
            result = directory.read_snapshot().match("a", chain, exact_only=True)
        finally:
            directory._lock.release()
        assert result.matched_tokens == 0

    asyncio.run(scenario())


class FakeHFTokenizer:
    init_kwargs = {}
    chat_template = "template"
    special_tokens_map = {}

    def __init__(self) -> None:
        self.vocab_calls = 0
        self.template_calls = 0
        self.encode_calls = 0

    def get_vocab(self):
        self.vocab_calls += 1
        return {"x": 1}

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert tokenize is False
        self.template_calls += 1
        return json.dumps(messages, sort_keys=True)

    def encode(self, rendered, *, add_special_tokens):
        assert add_special_tokens is False
        self.encode_calls += 1
        return [len(rendered), 1]


def test_fingerprint_is_built_once_and_tokenizer_cache_hits() -> None:
    backend = FakeHFTokenizer()
    tokenizer = HuggingFacePromptTokenizer(backend, "model")
    payload = {"messages": [{"role": "user", "content": "hello"}]}
    first = tokenizer._encode_payload_profiled_sync(payload, "tenant-a")
    second = tokenizer._encode_payload_profiled_sync(payload, "tenant-a")
    assert backend.vocab_calls == 1
    assert backend.template_calls == 1
    assert backend.encode_calls == 1
    assert not first.cache_hit
    assert second.cache_hit


def test_anonymous_tokenization_is_not_cached_across_callers() -> None:
    backend = FakeHFTokenizer()
    tokenizer = HuggingFacePromptTokenizer(backend, "model")
    payload = {"messages": [{"role": "user", "content": "hello"}]}
    first = tokenizer._encode_payload_profiled_sync(payload, None)
    second = tokenizer._encode_payload_profiled_sync(payload, None)
    assert not first.cache_hit
    assert not second.cache_hit
    assert backend.template_calls == 2


def test_tokenizer_cache_is_tenant_isolated() -> None:
    backend = FakeHFTokenizer()
    tokenizer = HuggingFacePromptTokenizer(backend, "model")
    payload = {"messages": [{"role": "user", "content": "hello"}]}
    tokenizer._encode_payload_profiled_sync(payload, "tenant-a")
    hit = tokenizer._encode_payload_profiled_sync(payload, "tenant-a")
    isolated = tokenizer._encode_payload_profiled_sync(payload, "tenant-b")
    assert hit.cache_hit
    assert not isolated.cache_hit
    assert backend.template_calls == 2


def test_diagnostic_queue_full_never_blocks() -> None:
    recorder = AsyncRouterDiagnosticRecorder(
        output_path=None,
        sample_rate=1.0,
        queue_capacity=1,
    )
    profile = RouterHotPathProfile("prefix_affinity", "active", "test")
    started = time.perf_counter()
    recorder.enqueue_nowait(profile)
    recorder.enqueue_nowait(profile)
    assert time.perf_counter() - started < 0.01
    assert recorder.dropped == 1


def test_event_visible_before_completion_records_zero_delay() -> None:
    tracker = EventHealthTracker("a")
    tracker.mark_started()
    tracker.observe_batch(1, 100.0, now_unix=100.0, now_monotonic=10.0)
    tracker.observe_block_size(2)
    tracker.observe_block_stored(receive_monotonic=10.2)
    tracker.observe_snapshot_published(
        publish_monotonic=10.25,
        correlate_completion=True,
    )
    tracker.record_request_completion(
        request_started_monotonic=10.1,
        request_completed_monotonic=10.5,
    )
    snapshot = tracker.snapshot()
    assert snapshot.event_visibility_delay_count == 1
    assert snapshot.event_visibility_delay_p99_seconds == 0.0
    assert snapshot.last_visibility_receive_monotonic == 10.2
    assert snapshot.last_visibility_snapshot_publish_monotonic == 10.25


def test_router_metrics_have_only_bounded_labels() -> None:
    assert set(PREFIX_ROUTER_STAGE_SECONDS._labelnames) == {
        "policy",
        "mode",
        "stage",
    }


def test_calibrated_cost_model_preserves_seconds(tmp_path) -> None:
    path = tmp_path / "model.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": "servelab-kv-cost-model-v1",
                "model_version": "test-v1",
                "training_range": {
                    "uncached_tokens_min": 64,
                    "uncached_tokens_max": 2048,
                },
                "fit": {
                    "intercept_seconds": 0.01,
                    "seconds_per_uncached_token": 0.0001,
                    "mae_seconds": 0.002,
                },
            }
        )
    )
    model = LoadAndPrefixCostModel.from_artifact(
        path,
        active_request_cost_seconds=0.1,
        queued_request_cost_seconds=0.02,
    )
    assert model.version == "test-v1"
    assert model.prefill_intercept_seconds == pytest.approx(0.01)
    assert model.prefill_seconds_per_uncached_token == pytest.approx(0.0001)


def test_calibrated_model_does_not_require_prefill_rate() -> None:
    model = replace(
        cost_model(),
        prefill_seconds_per_uncached_token=0.0001,
        calibration_max_tokens=2048,
    )
    from servelab.router.prefix_affinity import PrefixRouteCandidate

    decision = LoadAndPrefixRouter(model).select_worker(
        (
            PrefixRouteCandidate(
                "a",
                True,
                0,
                matched_prefix_tokens=64,
                prompt_tokens=128,
                directory_mode=DirectoryMode.EXACT,
                directory_confidence=1.0,
                event_source_healthy=True,
                block_size_verified=True,
                prefill_tokens_per_second=None,
                decode_tokens_per_second=100.0,
            ),
        ),
        expected_output_tokens=16,
    )
    assert not decision.fallback_used
    assert decision.estimated_cost_seconds is not None


def test_unavailable_calibrated_model_falls_back_to_least_active() -> None:
    async def scenario() -> None:
        runtime, _, health, bridges, _ = setup_runtime(
            policy="load_and_prefix",
            cost_model_available=False,
        )
        health["a"].observe_batch(1, time.time(), now_unix=time.time())
        await bridges["a"].apply_batch(stored_batch(sequence=1))
        result = await route(runtime)
        assert result.decision.fallback_used
        assert result.decision.safe_reason_code == "cost_model_unavailable"
        assert result.decision.selected_worker_id == "b"

    asyncio.run(scenario())
