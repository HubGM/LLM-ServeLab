from __future__ import annotations

from dataclasses import dataclass

from servelab.router.prefix_affinity import (
    PrefixRouteCandidate,
    PrefixRoutingDecision,
    _least_active,
)


@dataclass(frozen=True, slots=True)
class LoadAndPrefixCostModel:
    active_request_cost_seconds: float
    queued_request_cost_seconds: float
    stale_base_penalty_seconds: float
    stale_age_penalty_seconds_per_second: float
    low_confidence_penalty_seconds: float
    error_penalty_seconds: float

    def __post_init__(self) -> None:
        if any(
            value < 0
            for value in (
                self.active_request_cost_seconds,
                self.queued_request_cost_seconds,
                self.stale_base_penalty_seconds,
                self.stale_age_penalty_seconds_per_second,
                self.low_confidence_penalty_seconds,
                self.error_penalty_seconds,
            )
        ):
            raise ValueError("cost model values must be non-negative seconds")

    @classmethod
    def from_baseline(
        cls,
        *,
        median_active_request_seconds: float,
        median_queue_wait_seconds: float,
    ) -> LoadAndPrefixCostModel:
        if median_active_request_seconds <= 0 or median_queue_wait_seconds < 0:
            raise ValueError("baseline latency values must be valid seconds")
        return cls(
            active_request_cost_seconds=median_active_request_seconds,
            queued_request_cost_seconds=median_queue_wait_seconds,
            stale_base_penalty_seconds=median_active_request_seconds,
            stale_age_penalty_seconds_per_second=0.01,
            low_confidence_penalty_seconds=median_active_request_seconds,
            error_penalty_seconds=2.0 * median_active_request_seconds,
        )


class LoadAndPrefixRouter:
    policy = "load_and_prefix"

    def __init__(self, cost_model: LoadAndPrefixCostModel) -> None:
        self.cost_model = cost_model

    def select_worker(
        self,
        candidates: tuple[PrefixRouteCandidate, ...],
        *,
        expected_output_tokens: int,
    ) -> PrefixRoutingDecision:
        healthy = tuple(candidate for candidate in candidates if candidate.healthy)
        if not healthy:
            raise LookupError("No healthy workers available")
        if expected_output_tokens < 0:
            raise ValueError("expected_output_tokens must be non-negative")
        if not all(candidate.event_source_healthy for candidate in healthy):
            return _least_active(healthy, self.policy, "event_source_unhealthy")
        if not all(candidate.block_size_verified for candidate in healthy):
            return _least_active(healthy, self.policy, "block_size_unverified")
        if any(
            candidate.prefill_tokens_per_second is None
            or candidate.prefill_tokens_per_second <= 0
            or candidate.decode_tokens_per_second is None
            or candidate.decode_tokens_per_second <= 0
            for candidate in healthy
        ):
            return _least_active(healthy, self.policy, "throughput_cold_start")

        costs = tuple(
            (candidate, self._cost(candidate, expected_output_tokens))
            for candidate in healthy
        )
        selected, components = min(
            costs,
            key=lambda item: (
                sum(value for _, value in item[1]),
                item[0].active_requests,
                item[0].worker_id,
            ),
        )
        total = sum(value for _, value in components)
        return PrefixRoutingDecision(
            selected_worker_id=selected.worker_id,
            policy=self.policy,
            safe_reason_code="minimum_estimated_service_cost",
            candidate_count=len(healthy),
            matched_prefix_tokens=selected.matched_prefix_tokens,
            fallback_used=False,
            estimated_cost_seconds=total,
            cost_components=components,
        )

    def _cost(
        self,
        candidate: PrefixRouteCandidate,
        expected_output_tokens: int,
    ) -> tuple[tuple[str, float], ...]:
        assert candidate.prefill_tokens_per_second is not None
        assert candidate.decode_tokens_per_second is not None
        uncached_tokens = max(
            0, candidate.prompt_tokens - candidate.matched_prefix_tokens
        )
        prefill = uncached_tokens / candidate.prefill_tokens_per_second
        decode = expected_output_tokens / candidate.decode_tokens_per_second
        load = (
            candidate.active_requests
            * self.cost_model.active_request_cost_seconds
            + candidate.waiting_requests
            * self.cost_model.queued_request_cost_seconds
        )
        stale = 0.0
        if not candidate.exact_match_usable:
            stale += self.cost_model.stale_base_penalty_seconds
        stale += (
            max(0.0, candidate.directory_age_seconds)
            * self.cost_model.stale_age_penalty_seconds_per_second
        )
        stale += (
            max(0.0, 1.0 - candidate.directory_confidence)
            * self.cost_model.low_confidence_penalty_seconds
        )
        error = (
            max(0.0, candidate.recent_error_rate)
            * self.cost_model.error_penalty_seconds
        )
        return (
            ("uncached_prefill_seconds", prefill),
            ("decode_seconds", decode),
            ("load_penalty_seconds", load),
            ("stale_penalty_seconds", stale),
            ("error_penalty_seconds", error),
        )
