from __future__ import annotations

import asyncio
import contextlib
import time
from dataclasses import dataclass, replace
from typing import Any

from servelab.prefix.block_hasher import TokenHashContext
from servelab.prefix.directory import PrefixDirectory
from servelab.prefix.event_health import EventHealthTracker
from servelab.prefix.sglang_event_source import (
    SGLangEventDirectoryBridge,
    SGLangKVEventSource,
)
from servelab.prefix.tokenizer import PromptTokenizer, TokenizationResult
from servelab.prefix.types import DirectoryMode, PrefixMatchResult
from servelab.router.canary import (
    CanaryGuard,
    PrefixRoutingController,
    PrefixRoutingMode,
)
from servelab.router.diagnostics import (
    AsyncRouterDiagnosticRecorder,
    RouterHotPathProfile,
)
from servelab.router.load_and_prefix import LoadAndPrefixRouter
from servelab.router.prefix_affinity import (
    PrefixAffinityRouter,
    PrefixRouteCandidate,
    PrefixRoutingDecision,
    _least_active,
)
from servelab.workers.state import WorkerState


@dataclass(frozen=True, slots=True)
class LiveShadowDecision:
    selected_worker_id: str
    matched_prefix_tokens: int
    actual_worker_matched_tokens: int
    exact_usable: bool
    safe_reason_code: str


@dataclass(frozen=True, slots=True)
class LiveRoutingResult:
    decision: PrefixRoutingDecision
    exact_usable: bool
    profile: RouterHotPathProfile


@dataclass(slots=True)
class _BuildState:
    candidates: tuple[PrefixRouteCandidate, ...]
    fast_path_reason: str | None = None
    request_normalization_us: float = 0.0
    chat_template_us: float = 0.0
    tokenization_us: float = 0.0
    tokenizer_cache_lookup_us: float = 0.0
    block_hashing_us: float = 0.0
    directory_lookup_us: float = 0.0
    prefix_match_us: float = 0.0
    load_feature_read_us: float = 0.0
    tokenizer_cache_hit: bool = False
    snapshot_version: int = 0
    exact_usable: bool = False


class LivePrefixRoutingRuntime:
    def __init__(
        self,
        *,
        directory: PrefixDirectory,
        tokenizer: PromptTokenizer,
        model_id: str,
        sources: dict[str, SGLangKVEventSource],
        bridges: dict[str, SGLangEventDirectoryBridge],
        health: dict[str, EventHealthTracker],
        mode: PrefixRoutingMode,
        policy: str,
        prefix_router: PrefixAffinityRouter,
        load_router: LoadAndPrefixRouter,
        canary_fraction: float,
        decision_timeout_seconds: float,
        prefill_tokens_per_second: float,
        decode_tokens_per_second: float,
        canary_slo_seconds: float,
        min_matched_blocks: int = 1,
        min_matched_tokens: int = 16,
        min_estimated_prefill_saving_ms: float = 5.0,
        cleanup_interval_seconds: float = 1.0,
        cost_model_available: bool = True,
        diagnostics: AsyncRouterDiagnosticRecorder | None = None,
        metrics: Any | None = None,
    ) -> None:
        if min_matched_blocks < 1 or min_matched_tokens < 1:
            raise ValueError("prefix match thresholds must be positive")
        if min_estimated_prefill_saving_ms < 0:
            raise ValueError("minimum prefill saving must be non-negative")
        if cleanup_interval_seconds <= 0:
            raise ValueError("directory cleanup interval must be positive")
        self.directory = directory
        self.tokenizer = tokenizer
        self.model_id = model_id
        self.sources = sources
        self.bridges = bridges
        self.health = health
        self.mode = mode
        self.policy = policy
        self.prefix_router = prefix_router
        self.load_router = load_router
        self.canary_fraction = canary_fraction
        self.decision_timeout_seconds = decision_timeout_seconds
        self.prefill_tokens_per_second = prefill_tokens_per_second
        self.decode_tokens_per_second = decode_tokens_per_second
        self.canary_slo_seconds = canary_slo_seconds
        self.min_matched_blocks = min_matched_blocks
        self.min_matched_tokens = min_matched_tokens
        self.min_estimated_prefill_saving_ms = min_estimated_prefill_saving_ms
        self.cleanup_interval_seconds = cleanup_interval_seconds
        self.cost_model_available = cost_model_available
        self.guard = CanaryGuard()
        self.diagnostics = diagnostics or AsyncRouterDiagnosticRecorder(
            output_path=None,
            sample_rate=0.01,
        )
        self.metrics = metrics
        self._maintenance_task: asyncio.Task[None] | None = None
        self._hash_contexts: dict[int, TokenHashContext] = {}

    async def start(self) -> None:
        for source in self.sources.values():
            await source.start()
        await self.diagnostics.start()
        self._maintenance_task = asyncio.create_task(
            self._maintenance_loop(),
            name="prefix-directory-maintenance",
        )

    async def stop(self) -> None:
        if self._maintenance_task is not None:
            self._maintenance_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._maintenance_task
            self._maintenance_task = None
        await self.diagnostics.stop()
        for source in self.sources.values():
            await source.stop()

    async def route(
        self,
        *,
        payload: dict[str, Any],
        workers: tuple[WorkerState, ...],
        stable_session_key: str,
    ) -> LiveRoutingResult:
        total_started = time.perf_counter_ns()
        baseline = tuple(self._baseline_candidate(worker) for worker in workers)
        expected_output_tokens = max(0, int(payload.get("max_tokens", 0)))
        build_state = _BuildState(candidates=baseline)
        cost_model_us = 0.0

        def selector(
            candidates: tuple[PrefixRouteCandidate, ...],
        ) -> PrefixRoutingDecision:
            nonlocal cost_model_us
            if build_state.fast_path_reason is not None:
                return _least_active(
                    candidates,
                    self.policy,
                    build_state.fast_path_reason,
                )
            started = time.perf_counter_ns()
            if self.policy == "prefix_affinity":
                decision = self.prefix_router.select_worker(candidates)
            elif self.policy == "load_and_prefix":
                decision = self.load_router.select_worker(
                    candidates,
                    expected_output_tokens=expected_output_tokens,
                )
            else:
                raise ValueError(
                    f"Unsupported live prefix policy: {self.policy}"
                )
            cost_model_us = (time.perf_counter_ns() - started) / 1_000
            return decision

        async def load_candidates() -> tuple[PrefixRouteCandidate, ...]:
            nonlocal build_state
            build_state = await self._build_candidates(payload, workers)
            return build_state.candidates

        controller = PrefixRoutingController(
            active_selector=selector,
            mode=self.mode,
            canary_fraction=self.canary_fraction,
            decision_timeout_seconds=self.decision_timeout_seconds,
            guard=self.guard,
        )
        decision = await controller.select_worker(
            stable_session_key=stable_session_key,
            candidates=baseline,
            candidate_loader=load_candidates,
        )
        total_us = (time.perf_counter_ns() - total_started) / 1_000
        profile = RouterHotPathProfile(
            policy=self.policy,
            mode=self.mode.value,
            reason=decision.safe_reason_code,
            request_normalization_us=build_state.request_normalization_us,
            chat_template_us=build_state.chat_template_us,
            tokenization_us=build_state.tokenization_us,
            tokenizer_cache_lookup_us=build_state.tokenizer_cache_lookup_us,
            block_hashing_us=build_state.block_hashing_us,
            directory_lookup_us=build_state.directory_lookup_us,
            prefix_match_us=build_state.prefix_match_us,
            load_feature_read_us=build_state.load_feature_read_us,
            cost_model_us=cost_model_us,
            total_router_us=total_us,
            tokenizer_cache_hit=build_state.tokenizer_cache_hit,
            directory_snapshot_version=build_state.snapshot_version,
        )
        if self.diagnostics.should_sample():
            diagnostic_us = self.diagnostics.enqueue_nowait(profile)
            profile = replace(
                profile,
                diagnostic_record_us=diagnostic_us,
                total_router_us=total_us + diagnostic_us,
            )
            if self.metrics is not None:
                self.metrics.observe_hot_path(profile)
        if self.metrics is not None:
            self.metrics.observe_router_decision(
                policy=self.policy,
                seconds=profile.total_router_us / 1_000_000,
                fallback_used=decision.fallback_used,
                reason=decision.safe_reason_code,
            )
        return LiveRoutingResult(
            decision=decision,
            exact_usable=build_state.exact_usable,
            profile=profile,
        )

    async def select_worker(
        self,
        *,
        payload: dict[str, Any],
        workers: tuple[WorkerState, ...],
        stable_session_key: str,
    ) -> PrefixRoutingDecision:
        return (
            await self.route(
                payload=payload,
                workers=workers,
                stable_session_key=stable_session_key,
            )
        ).decision

    async def shadow_decision(
        self,
        *,
        payload: dict[str, Any],
        workers: tuple[WorkerState, ...],
        actual_worker_id: str,
    ) -> LiveShadowDecision:
        state = await self._build_candidates(payload, workers)
        if state.fast_path_reason is not None:
            decision = _least_active(
                state.candidates,
                self.policy,
                state.fast_path_reason,
            )
        else:
            decision = self.prefix_router.select_worker(state.candidates)
        actual = next(
            (
                item
                for item in state.candidates
                if item.worker_id == actual_worker_id
            ),
            None,
        )
        return LiveShadowDecision(
            selected_worker_id=decision.selected_worker_id,
            matched_prefix_tokens=decision.matched_prefix_tokens,
            actual_worker_matched_tokens=(
                actual.matched_prefix_tokens if actual is not None else 0
            ),
            exact_usable=state.exact_usable,
            safe_reason_code=decision.safe_reason_code,
        )

    def record_outcome(
        self,
        *,
        routing_policy: str,
        succeeded: bool,
        latency_seconds: float,
    ) -> None:
        if self.mode is not PrefixRoutingMode.CANARY:
            return
        self.guard.record(
            canary=routing_policy
            in {"prefix_affinity", "load_and_prefix"},
            failed=not succeeded,
            slo_met=succeeded
            and latency_seconds <= self.canary_slo_seconds,
        )

    def record_request_completion(
        self,
        *,
        worker_id: str,
        request_started_monotonic: float,
        request_completed_monotonic: float,
    ) -> None:
        tracker = self.health.get(worker_id)
        if tracker is not None:
            tracker.record_request_completion(
                request_started_monotonic=request_started_monotonic,
                request_completed_monotonic=request_completed_monotonic,
            )

    def health_snapshot(self) -> dict[str, dict[str, object]]:
        return {
            worker_id: tracker.snapshot().to_dict()
            for worker_id, tracker in sorted(self.health.items())
        }

    async def status_snapshot(self) -> dict[str, object]:
        snapshot = self.directory.read_snapshot()
        return {
            "workers": self.health_snapshot(),
            "event_confirmed_blocks": {
                worker_id: bridge.event_confirmed_blocks
                for worker_id, bridge in sorted(self.bridges.items())
            },
            "directory_entries": snapshot.size,
            "directory_snapshot_version": snapshot.version,
            "diagnostics": self.diagnostics.snapshot(),
            "cost_model_available": self.cost_model_available,
        }

    async def _build_candidates(
        self,
        payload: dict[str, Any],
        workers: tuple[WorkerState, ...],
    ) -> _BuildState:
        baseline = tuple(self._baseline_candidate(worker) for worker in workers)
        healthy_workers = tuple(worker for worker in workers if worker.is_healthy)
        trackers = {
            worker.worker_id: self.health.get(worker.worker_id)
            for worker in healthy_workers
        }
        if not healthy_workers or any(
            tracker is None or not tracker.exact_usable()
            for tracker in trackers.values()
        ):
            return _BuildState(
                candidates=baseline,
                fast_path_reason="event_source_unhealthy",
            )

        snapshot = self.directory.read_snapshot()
        if snapshot.size == 0:
            return _BuildState(
                candidates=baseline,
                fast_path_reason="empty_directory_fast_path",
                snapshot_version=snapshot.version,
                exact_usable=True,
            )

        tokenization = await self._tokenize_once(payload)
        state = _BuildState(
            candidates=baseline,
            request_normalization_us=tokenization.request_normalization_us,
            chat_template_us=tokenization.chat_template_us,
            tokenization_us=tokenization.tokenization_us,
            tokenizer_cache_lookup_us=tokenization.cache_lookup_us,
            tokenizer_cache_hit=tokenization.cache_hit,
            snapshot_version=snapshot.version,
            exact_usable=True,
        )
        runtime_sizes = {
            tracker.runtime_block_size
            for tracker in trackers.values()
            if tracker is not None and tracker.block_size_verified
        }
        if len(runtime_sizes) != 1:
            state.fast_path_reason = "block_size_unverified"
            return state
        block_size = next(iter(runtime_sizes))
        if len(tokenization.token_ids) < block_size:
            state.fast_path_reason = "no_full_block_fast_path"
            return state
        hasher = next(
            (bridge.hasher for bridge in self.bridges.values() if bridge.hasher),
            None,
        )
        if hasher is None or hasher.block_size != block_size:
            state.fast_path_reason = "block_size_unverified"
            return state
        context = self._hash_contexts.get(block_size)
        if context is None:
            context = hasher.build_context(
                model_id=self.model_id,
                tokenizer_fingerprint=self.tokenizer.fingerprint,
                lora_id=None,
                tenant_cache_salt=None,
            )
            self._hash_contexts[block_size] = context
        started = time.perf_counter_ns()
        chain = hasher.hash_prompt_with_context(
            tokenization.token_ids,
            context=context,
        )
        state.block_hashing_us = (time.perf_counter_ns() - started) / 1_000

        generations = {
            worker_id: tracker.generation
            for worker_id, tracker in trackers.items()
            if tracker is not None
        }
        started = time.perf_counter_ns()
        first_block_workers = snapshot.first_block_workers(
            chain.block_hashes[0],
            healthy_worker_ids=frozenset(generations),
            generations=generations,
            exact_only=True,
        )
        state.directory_lookup_us = (
            time.perf_counter_ns() - started
        ) / 1_000
        if not first_block_workers:
            state.fast_path_reason = "zero_first_block_match"
            return state

        started = time.perf_counter_ns()
        matches = {
            worker_id: snapshot.match(
                worker_id,
                chain,
                generation=generations[worker_id],
                exact_only=True,
            )
            for worker_id in first_block_workers
        }
        state.prefix_match_us = (time.perf_counter_ns() - started) / 1_000
        maximum_tokens = max(
            (match.matched_tokens for match in matches.values()),
            default=0,
        )
        if maximum_tokens < max(
            self.min_matched_tokens,
            self.min_matched_blocks * block_size,
        ):
            state.fast_path_reason = "prefix_below_match_threshold"
            return state
        saving_ms = (
            maximum_tokens / self.prefill_tokens_per_second * 1_000
        )
        if saving_ms < self.min_estimated_prefill_saving_ms:
            state.fast_path_reason = "prefix_below_saving_threshold"
            return state
        if self.policy == "load_and_prefix" and not self.cost_model_available:
            state.fast_path_reason = "cost_model_unavailable"
            return state

        started = time.perf_counter_ns()
        candidates = tuple(
            self._candidate_from_match(
                worker,
                matches.get(worker.worker_id),
                prompt_tokens=len(tokenization.token_ids),
                tracker=self.health.get(worker.worker_id),
            )
            for worker in workers
        )
        state.load_feature_read_us = (
            time.perf_counter_ns() - started
        ) / 1_000
        state.candidates = candidates
        return state

    async def _tokenize_once(
        self, payload: dict[str, Any]
    ) -> TokenizationResult:
        profiled = getattr(self.tokenizer, "encode_payload_profiled", None)
        if profiled is not None:
            tenant_cache_salt = payload.get("user")
            if (
                not isinstance(tenant_cache_salt, str)
                or not tenant_cache_salt
                or len(tenant_cache_salt) > 128
            ):
                tenant_cache_salt = None
            return await profiled(
                payload,
                tenant_cache_salt=tenant_cache_salt,
            )
        started = time.perf_counter_ns()
        token_ids = await self.tokenizer.encode_payload(payload)
        elapsed = (time.perf_counter_ns() - started) / 1_000
        return TokenizationResult(
            token_ids=tuple(token_ids),
            request_normalization_us=0.0,
            chat_template_us=0.0,
            tokenization_us=elapsed,
            cache_lookup_us=0.0,
            cache_hit=False,
        )

    def _candidate_from_match(
        self,
        worker: WorkerState,
        match: PrefixMatchResult | None,
        *,
        prompt_tokens: int,
        tracker: EventHealthTracker | None,
    ) -> PrefixRouteCandidate:
        request_count = max(1, worker.request_count)
        return PrefixRouteCandidate(
            worker_id=worker.worker_id,
            healthy=worker.is_healthy,
            active_requests=worker.active_requests,
            waiting_requests=0,
            kv_utilization=0.0,
            recent_error_rate=worker.failed_requests / request_count,
            matched_prefix_tokens=match.matched_tokens if match else 0,
            prompt_tokens=prompt_tokens,
            directory_mode=(
                match.directory_mode if match else DirectoryMode.EMPTY
            ),
            directory_confidence=(
                match.directory_source_quality if match else 0.0
            ),
            directory_age_seconds=(
                tracker.event_lag_seconds if tracker else 0.0
            )
            or 0.0,
            event_source_healthy=bool(
                tracker is not None and tracker.exact_usable()
            ),
            block_size_verified=bool(
                tracker is not None and tracker.block_size_verified
            ),
            prefill_tokens_per_second=self.prefill_tokens_per_second,
            decode_tokens_per_second=self.decode_tokens_per_second,
        )

    def _baseline_candidate(
        self, worker: WorkerState, prompt_tokens: int = 0
    ) -> PrefixRouteCandidate:
        return PrefixRouteCandidate(
            worker_id=worker.worker_id,
            healthy=worker.is_healthy,
            active_requests=worker.active_requests,
            prompt_tokens=prompt_tokens,
            directory_mode=DirectoryMode.EMPTY,
            prefill_tokens_per_second=self.prefill_tokens_per_second,
            decode_tokens_per_second=self.decode_tokens_per_second,
        )

    async def _maintenance_loop(self) -> None:
        while True:
            await asyncio.sleep(self.cleanup_interval_seconds)
            await self.directory.expire()
