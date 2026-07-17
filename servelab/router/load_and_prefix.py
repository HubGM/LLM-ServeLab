from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
    prefill_intercept_seconds: float = 0.0
    prefill_seconds_per_uncached_token: float | None = None
    calibration_min_tokens: int = 0
    calibration_max_tokens: int | None = None
    calibration_fit_mae_seconds: float | None = None
    version: str = "baseline-rate-v1"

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
                self.prefill_intercept_seconds,
            )
        ):
            raise ValueError("cost model values must be non-negative seconds")
        if (
            self.prefill_seconds_per_uncached_token is not None
            and self.prefill_seconds_per_uncached_token <= 0
        ):
            raise ValueError("calibrated prefill token cost must be positive")
        if self.calibration_min_tokens < 0 or (
            self.calibration_max_tokens is not None
            and self.calibration_max_tokens < self.calibration_min_tokens
        ):
            raise ValueError("invalid cost model calibration range")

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

    @classmethod
    def from_artifact(
        cls,
        path: str | Path,
        *,
        active_request_cost_seconds: float,
        queued_request_cost_seconds: float,
    ) -> LoadAndPrefixCostModel:
        payload: Any = json.loads(Path(path).read_text(encoding="utf-8"))
        if (
            not isinstance(payload, dict)
            or payload.get("schema_version")
            != "servelab-kv-cost-model-v1"
        ):
            raise ValueError("unsupported KV cost model artifact")
        training = payload.get("training_range")
        fit = payload.get("fit")
        if not isinstance(training, dict) or not isinstance(fit, dict):
            raise ValueError("KV cost model artifact is incomplete")
        return cls(
            active_request_cost_seconds=active_request_cost_seconds,
            queued_request_cost_seconds=queued_request_cost_seconds,
            stale_base_penalty_seconds=active_request_cost_seconds,
            stale_age_penalty_seconds_per_second=0.01,
            low_confidence_penalty_seconds=active_request_cost_seconds,
            error_penalty_seconds=2.0 * active_request_cost_seconds,
            prefill_intercept_seconds=float(fit["intercept_seconds"]),
            prefill_seconds_per_uncached_token=float(
                fit["seconds_per_uncached_token"]
            ),
            calibration_min_tokens=int(training["uncached_tokens_min"]),
            calibration_max_tokens=int(training["uncached_tokens_max"]),
            calibration_fit_mae_seconds=float(fit["mae_seconds"]),
            version=str(payload["model_version"]),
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
            (
                self.cost_model.prefill_seconds_per_uncached_token is None
                and (
                    candidate.prefill_tokens_per_second is None
                    or candidate.prefill_tokens_per_second <= 0
                )
            )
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
        assert candidate.decode_tokens_per_second is not None
        uncached_tokens = max(
            0, candidate.prompt_tokens - candidate.matched_prefix_tokens
        )
        if self.cost_model.prefill_seconds_per_uncached_token is None:
            assert candidate.prefill_tokens_per_second is not None
            prefill = uncached_tokens / candidate.prefill_tokens_per_second
        else:
            prefill = (
                self.cost_model.prefill_intercept_seconds
                + uncached_tokens
                * self.cost_model.prefill_seconds_per_uncached_token
            )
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
        if (
            uncached_tokens < self.cost_model.calibration_min_tokens
            or (
                self.cost_model.calibration_max_tokens is not None
                and uncached_tokens > self.cost_model.calibration_max_tokens
            )
        ):
            stale += self.cost_model.calibration_fit_mae_seconds or 0.0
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
