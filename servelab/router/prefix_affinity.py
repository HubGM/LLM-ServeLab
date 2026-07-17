from __future__ import annotations

from dataclasses import dataclass

from servelab.prefix.types import DirectoryMode


@dataclass(frozen=True, slots=True)
class PrefixRouteCandidate:
    worker_id: str
    healthy: bool
    active_requests: int
    waiting_requests: int = 0
    kv_utilization: float = 0.0
    recent_error_rate: float = 0.0
    matched_prefix_tokens: int = 0
    prompt_tokens: int = 0
    directory_mode: DirectoryMode = DirectoryMode.EMPTY
    directory_confidence: float = 0.0
    directory_age_seconds: float = 0.0
    event_source_healthy: bool = False
    block_size_verified: bool = False
    prefill_tokens_per_second: float | None = None
    decode_tokens_per_second: float | None = None

    @property
    def exact_match_usable(self) -> bool:
        return (
            self.healthy
            and self.event_source_healthy
            and self.block_size_verified
            and (
                self.directory_mode is DirectoryMode.EXACT
                or (
                    self.directory_mode is DirectoryMode.EMPTY
                    and self.matched_prefix_tokens == 0
                )
            )
        )


@dataclass(frozen=True, slots=True)
class PrefixRoutingDecision:
    selected_worker_id: str
    policy: str
    safe_reason_code: str
    candidate_count: int
    matched_prefix_tokens: int
    fallback_used: bool
    estimated_cost_seconds: float | None = None
    cost_components: tuple[tuple[str, float], ...] = ()


class PrefixAffinityRouter:
    policy = "prefix_affinity"

    def __init__(
        self,
        *,
        minimum_confidence: float = 1.0,
        max_active_requests: int = 16,
        max_waiting_requests: int = 8,
        max_kv_utilization: float = 0.95,
        max_recent_error_rate: float = 0.05,
    ) -> None:
        self.minimum_confidence = minimum_confidence
        self.max_active_requests = max_active_requests
        self.max_waiting_requests = max_waiting_requests
        self.max_kv_utilization = max_kv_utilization
        self.max_recent_error_rate = max_recent_error_rate

    def select_worker(
        self, candidates: tuple[PrefixRouteCandidate, ...]
    ) -> PrefixRoutingDecision:
        healthy = tuple(candidate for candidate in candidates if candidate.healthy)
        if not healthy:
            raise LookupError("No healthy workers available")
        if not all(candidate.event_source_healthy for candidate in healthy):
            return _least_active(healthy, self.policy, "event_source_unhealthy")
        if not all(candidate.block_size_verified for candidate in healthy):
            return _least_active(healthy, self.policy, "block_size_unverified")
        exact = tuple(
            candidate
            for candidate in healthy
            if candidate.exact_match_usable
            and (
                candidate.matched_prefix_tokens == 0
                or candidate.directory_confidence >= self.minimum_confidence
            )
        )
        if len(exact) != len(healthy):
            return _least_active(healthy, self.policy, "directory_stale_or_inexact")
        best = min(
            exact,
            key=lambda candidate: (
                -candidate.matched_prefix_tokens,
                candidate.active_requests,
                candidate.worker_id,
            ),
        )
        if best.matched_prefix_tokens <= 0:
            return _least_active(healthy, self.policy, "zero_prefix_match")
        if self._overloaded(best):
            return _least_active(healthy, self.policy, "prefix_worker_overloaded")
        return PrefixRoutingDecision(
            selected_worker_id=best.worker_id,
            policy=self.policy,
            safe_reason_code="exact_prefix_max_match",
            candidate_count=len(healthy),
            matched_prefix_tokens=best.matched_prefix_tokens,
            fallback_used=False,
        )

    def _overloaded(self, candidate: PrefixRouteCandidate) -> bool:
        return (
            candidate.active_requests > self.max_active_requests
            or candidate.waiting_requests > self.max_waiting_requests
            or candidate.kv_utilization > self.max_kv_utilization
            or candidate.recent_error_rate > self.max_recent_error_rate
        )


def _least_active(
    candidates: tuple[PrefixRouteCandidate, ...],
    requested_policy: str,
    reason: str,
) -> PrefixRoutingDecision:
    selected = min(
        candidates,
        key=lambda candidate: (candidate.active_requests, candidate.worker_id),
    )
    return PrefixRoutingDecision(
        selected_worker_id=selected.worker_id,
        policy=requested_policy,
        safe_reason_code=reason,
        candidate_count=len(candidates),
        matched_prefix_tokens=selected.matched_prefix_tokens,
        fallback_used=True,
    )
