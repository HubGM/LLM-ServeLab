from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

from servelab.prefix.directory import PrefixDirectory
from servelab.prefix.event_health import EventHealthTracker
from servelab.prefix.sglang_event_source import (
    SGLangEventDirectoryBridge,
    SGLangKVEventSource,
)
from servelab.prefix.tokenizer import PromptTokenizer
from servelab.prefix.types import DirectoryMode
from servelab.router.canary import CanaryGuard, PrefixRoutingController, PrefixRoutingMode
from servelab.router.load_and_prefix import LoadAndPrefixRouter
from servelab.router.prefix_affinity import (
    PrefixAffinityRouter,
    PrefixRouteCandidate,
    PrefixRoutingDecision,
)
from servelab.workers.state import WorkerState


@dataclass(frozen=True, slots=True)
class LiveShadowDecision:
    selected_worker_id: str
    matched_prefix_tokens: int
    actual_worker_matched_tokens: int
    exact_usable: bool
    safe_reason_code: str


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
        metrics: Any | None = None,
    ) -> None:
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
        self.guard = CanaryGuard()
        self.metrics = metrics

    async def start(self) -> None:
        for source in self.sources.values():
            await source.start()

    async def stop(self) -> None:
        for source in self.sources.values():
            await source.stop()

    async def select_worker(
        self,
        *,
        payload: dict[str, Any],
        workers: tuple[WorkerState, ...],
        stable_session_key: str,
    ) -> PrefixRoutingDecision:
        baseline = tuple(self._baseline_candidate(worker) for worker in workers)
        expected_output_tokens = max(0, int(payload.get("max_tokens", 0)))
        if self.policy == "prefix_affinity":
            selector = self.prefix_router.select_worker
        elif self.policy == "load_and_prefix":
            selector = lambda candidates: self.load_router.select_worker(
                candidates,
                expected_output_tokens=expected_output_tokens,
            )
        else:
            raise ValueError(f"Unsupported live prefix policy: {self.policy}")
        controller = PrefixRoutingController(
            active_selector=selector,
            mode=self.mode,
            canary_fraction=self.canary_fraction,
            decision_timeout_seconds=self.decision_timeout_seconds,
            guard=self.guard,
        )
        started = time.perf_counter()
        decision = await controller.select_worker(
            stable_session_key=stable_session_key,
            candidates=baseline,
            candidate_loader=lambda: self._build_candidates(payload, workers),
        )
        if self.metrics is not None:
            self.metrics.observe_router_decision(
                policy=self.policy,
                seconds=time.perf_counter() - started,
                fallback_used=decision.fallback_used,
                reason=decision.safe_reason_code,
            )
        return decision

    async def shadow_decision(
        self,
        *,
        payload: dict[str, Any],
        workers: tuple[WorkerState, ...],
        actual_worker_id: str,
    ) -> LiveShadowDecision:
        candidates = await self._build_candidates(payload, workers)
        decision = self.prefix_router.select_worker(candidates)
        actual = next(
            (item for item in candidates if item.worker_id == actual_worker_id),
            None,
        )
        sources_exact = all(
            candidate.event_source_healthy
            and candidate.block_size_verified
            and candidate.exact_match_usable
            for candidate in candidates
            if candidate.healthy
        )
        return LiveShadowDecision(
            selected_worker_id=decision.selected_worker_id,
            matched_prefix_tokens=decision.matched_prefix_tokens,
            actual_worker_matched_tokens=(
                actual.matched_prefix_tokens if actual is not None else 0
            ),
            exact_usable=sources_exact,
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
            canary=routing_policy in {"prefix_affinity", "load_and_prefix"},
            failed=not succeeded,
            slo_met=succeeded and latency_seconds <= self.canary_slo_seconds,
        )

    def health_snapshot(self) -> dict[str, dict[str, object]]:
        return {
            worker_id: tracker.snapshot().to_dict()
            for worker_id, tracker in sorted(self.health.items())
        }

    async def status_snapshot(self) -> dict[str, object]:
        return {
            "workers": self.health_snapshot(),
            "event_confirmed_blocks": {
                worker_id: bridge.event_confirmed_blocks
                for worker_id, bridge in sorted(self.bridges.items())
            },
            "directory_entries": await self.directory.size(),
        }

    async def _build_candidates(
        self,
        payload: dict[str, Any],
        workers: tuple[WorkerState, ...],
    ) -> tuple[PrefixRouteCandidate, ...]:
        token_ids = await self.tokenizer.encode_payload(payload)
        runtime_sizes = {
            tracker.runtime_block_size
            for tracker in self.health.values()
            if tracker.block_size_verified
        }
        if len(runtime_sizes) != 1:
            return tuple(self._baseline_candidate(worker) for worker in workers)
        hasher = next(
            (bridge.hasher for bridge in self.bridges.values() if bridge.hasher),
            None,
        )
        if hasher is None or hasher.block_size != next(iter(runtime_sizes)):
            return tuple(self._baseline_candidate(worker) for worker in workers)
        chain = hasher.hash_prompt(
            token_ids,
            model_id=self.model_id,
            tokenizer_fingerprint=self.tokenizer.fingerprint,
            tenant_cache_salt=None,
        )
        candidates: list[PrefixRouteCandidate] = []
        for worker in workers:
            tracker = self.health.get(worker.worker_id)
            if tracker is None:
                candidates.append(self._baseline_candidate(worker, len(token_ids)))
                continue
            match = await self.directory.match(
                worker.worker_id,
                chain,
                generation=tracker.generation,
            )
            request_count = max(1, worker.request_count)
            candidates.append(
                PrefixRouteCandidate(
                    worker_id=worker.worker_id,
                    healthy=worker.is_healthy,
                    active_requests=worker.active_requests,
                    waiting_requests=0,
                    kv_utilization=0.0,
                    recent_error_rate=worker.failed_requests / request_count,
                    matched_prefix_tokens=match.matched_tokens,
                    prompt_tokens=len(token_ids),
                    directory_mode=match.directory_mode,
                    directory_confidence=match.directory_source_quality,
                    directory_age_seconds=tracker.event_lag_seconds or 0.0,
                    event_source_healthy=tracker.exact_usable(),
                    block_size_verified=tracker.block_size_verified,
                    prefill_tokens_per_second=self.prefill_tokens_per_second,
                    decode_tokens_per_second=self.decode_tokens_per_second,
                )
            )
        return tuple(candidates)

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
