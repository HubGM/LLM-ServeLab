from __future__ import annotations

import asyncio
import hashlib
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import Enum

from servelab.router.prefix_affinity import (
    PrefixRouteCandidate,
    PrefixRoutingDecision,
    _least_active,
)


class PrefixRoutingMode(str, Enum):
    SHADOW = "shadow"
    CANARY = "canary"
    ACTIVE = "active"


@dataclass(frozen=True, slots=True)
class CanaryObservation:
    canary: bool
    failed: bool
    slo_met: bool


class CanaryGuard:
    def __init__(
        self,
        *,
        window_size: int = 200,
        minimum_samples_per_arm: int = 20,
        max_failure_rate_delta: float = 0.02,
        max_slo_attainment_drop: float = 0.05,
    ) -> None:
        if window_size <= 0 or minimum_samples_per_arm <= 0:
            raise ValueError("canary window and sample count must be positive")
        self._observations: deque[CanaryObservation] = deque(maxlen=window_size)
        self.minimum_samples_per_arm = minimum_samples_per_arm
        self.max_failure_rate_delta = max_failure_rate_delta
        self.max_slo_attainment_drop = max_slo_attainment_drop
        self.enabled = True
        self.disable_reason: str | None = None

    def record(self, *, canary: bool, failed: bool, slo_met: bool) -> None:
        self._observations.append(CanaryObservation(canary, failed, slo_met))
        self._evaluate()

    def _evaluate(self) -> None:
        if not self.enabled:
            return
        canary = [item for item in self._observations if item.canary]
        baseline = [item for item in self._observations if not item.canary]
        if min(len(canary), len(baseline)) < self.minimum_samples_per_arm:
            return
        canary_failure = sum(item.failed for item in canary) / len(canary)
        baseline_failure = sum(item.failed for item in baseline) / len(baseline)
        if canary_failure - baseline_failure > self.max_failure_rate_delta:
            self.enabled = False
            self.disable_reason = "canary_failure_rate_regression"
            return
        canary_slo = sum(item.slo_met for item in canary) / len(canary)
        baseline_slo = sum(item.slo_met for item in baseline) / len(baseline)
        if baseline_slo - canary_slo > self.max_slo_attainment_drop:
            self.enabled = False
            self.disable_reason = "canary_slo_regression"


class PrefixRoutingController:
    def __init__(
        self,
        *,
        active_selector: Callable[
            [tuple[PrefixRouteCandidate, ...]], PrefixRoutingDecision
        ],
        mode: PrefixRoutingMode = PrefixRoutingMode.SHADOW,
        canary_fraction: float = 0.05,
        decision_timeout_seconds: float = 0.010,
        guard: CanaryGuard | None = None,
    ) -> None:
        if not 0.0 <= canary_fraction <= 1.0:
            raise ValueError("canary_fraction must be between zero and one")
        if decision_timeout_seconds <= 0:
            raise ValueError("decision_timeout_seconds must be positive")
        self.active_selector = active_selector
        self.mode = mode
        self.canary_fraction = canary_fraction
        self.decision_timeout_seconds = decision_timeout_seconds
        self.guard = guard or CanaryGuard()

    def is_canary(self, stable_session_key: str) -> bool:
        digest = hashlib.sha256(stable_session_key.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:8], "big") / float(1 << 64)
        return bucket < self.canary_fraction

    async def select_worker(
        self,
        *,
        stable_session_key: str,
        candidates: tuple[PrefixRouteCandidate, ...] | None = None,
        candidate_loader: Callable[
            [], Awaitable[tuple[PrefixRouteCandidate, ...]]
        ]
        | None = None,
    ) -> PrefixRoutingDecision:
        if candidates is None and candidate_loader is None:
            raise ValueError("candidates or candidate_loader is required")
        baseline_candidates = tuple(candidates or ())
        healthy_baseline = tuple(
            item for item in baseline_candidates if item.healthy
        )
        if self.mode is PrefixRoutingMode.SHADOW and healthy_baseline:
            return _least_active(
                healthy_baseline, "least_active", "mode_baseline"
            )
        if self.mode is PrefixRoutingMode.CANARY and (
            not self.guard.enabled or not self.is_canary(stable_session_key)
        ):
            if not healthy_baseline:
                raise LookupError("No healthy workers available")
            reason = (
                self.guard.disable_reason
                or "outside_deterministic_canary_bucket"
            )
            return _least_active(healthy_baseline, "least_active", reason)

        loaded = candidates
        if candidate_loader is not None:
            try:
                loaded = await asyncio.wait_for(
                    candidate_loader(), timeout=self.decision_timeout_seconds
                )
            except Exception:
                # Routing failures are isolated from the serving request path.
                if healthy_baseline:
                    return _least_active(
                        healthy_baseline,
                        "least_active",
                        "router_context_failure",
                    )
                raise LookupError("No routing context or healthy baseline available")
        assert loaded is not None
        healthy = tuple(item for item in loaded if item.healthy)
        if not healthy:
            raise LookupError("No healthy workers available")
        try:
            started = time.perf_counter()
            decision = self.active_selector(healthy)
            if time.perf_counter() - started > self.decision_timeout_seconds:
                return _least_active(
                    healthy, "least_active", "router_timeout_or_error"
                )
            return decision
        except Exception:
            return _least_active(healthy, "least_active", "router_timeout_or_error")


class StreamingRouteLatch:
    """A per-request latch: once streaming starts, selection is immutable."""

    def __init__(self) -> None:
        self._decision: PrefixRoutingDecision | None = None

    def set(self, decision: PrefixRoutingDecision) -> PrefixRoutingDecision:
        if self._decision is None:
            self._decision = decision
        return self._decision

    @property
    def decision(self) -> PrefixRoutingDecision | None:
        return self._decision
