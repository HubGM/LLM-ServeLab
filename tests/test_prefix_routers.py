from __future__ import annotations

import asyncio
import time

import pytest

from servelab.prefix.types import DirectoryMode
from servelab.router.canary import (
    CanaryGuard,
    PrefixRoutingController,
    PrefixRoutingMode,
    StreamingRouteLatch,
)
from servelab.router.load_and_prefix import LoadAndPrefixCostModel, LoadAndPrefixRouter
from servelab.router.prefix_affinity import PrefixAffinityRouter, PrefixRouteCandidate


def candidate(worker_id: str, **changes) -> PrefixRouteCandidate:
    values = {
        "worker_id": worker_id,
        "healthy": True,
        "active_requests": 0,
        "matched_prefix_tokens": 64,
        "prompt_tokens": 128,
        "directory_mode": DirectoryMode.EXACT,
        "directory_confidence": 1.0,
        "event_source_healthy": True,
        "block_size_verified": True,
        "prefill_tokens_per_second": 1000.0,
        "decode_tokens_per_second": 100.0,
    }
    values.update(changes)
    return PrefixRouteCandidate(**values)


def cost_model() -> LoadAndPrefixCostModel:
    return LoadAndPrefixCostModel(
        active_request_cost_seconds=0.1,
        queued_request_cost_seconds=0.2,
        stale_base_penalty_seconds=0.5,
        stale_age_penalty_seconds_per_second=0.01,
        low_confidence_penalty_seconds=0.5,
        error_penalty_seconds=2.0,
    )


def test_prefix_affinity_selects_maximum_match() -> None:
    decision = PrefixAffinityRouter().select_worker(
        (candidate("a", matched_prefix_tokens=32), candidate("b", matched_prefix_tokens=96))
    )
    assert decision.selected_worker_id == "b"
    assert not decision.fallback_used


def test_prefix_affinity_zero_match_falls_back_least_active() -> None:
    decision = PrefixAffinityRouter().select_worker(
        (
            candidate("a", matched_prefix_tokens=0, active_requests=2),
            candidate("b", matched_prefix_tokens=0, active_requests=1),
        )
    )
    assert decision.selected_worker_id == "b"
    assert decision.safe_reason_code == "zero_prefix_match"


def test_empty_exact_worker_is_valid_zero_match_candidate() -> None:
    decision = PrefixAffinityRouter().select_worker(
        (
            candidate("a", matched_prefix_tokens=64),
            candidate(
                "b",
                matched_prefix_tokens=0,
                directory_mode=DirectoryMode.EMPTY,
                directory_confidence=0.0,
            ),
        )
    )
    assert decision.selected_worker_id == "a"
    assert not decision.fallback_used


def test_all_empty_exact_workers_fallback_without_becoming_stale() -> None:
    candidates = (
        candidate(
            "a",
            matched_prefix_tokens=0,
            directory_mode=DirectoryMode.EMPTY,
            directory_confidence=0.0,
        ),
        candidate(
            "b",
            matched_prefix_tokens=0,
            directory_mode=DirectoryMode.EMPTY,
            directory_confidence=0.0,
        ),
    )
    assert all(item.exact_match_usable for item in candidates)
    decision = PrefixAffinityRouter().select_worker(candidates)
    assert decision.safe_reason_code == "zero_prefix_match"


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"directory_mode": DirectoryMode.APPROXIMATE}, "directory_stale_or_inexact"),
        ({"directory_confidence": 0.5}, "directory_stale_or_inexact"),
        ({"event_source_healthy": False}, "event_source_unhealthy"),
        ({"block_size_verified": False}, "block_size_unverified"),
    ],
)
def test_prefix_affinity_exact_gate_fallback(change, reason: str) -> None:
    decision = PrefixAffinityRouter().select_worker((candidate("a", **change), candidate("b")))
    assert decision.fallback_used
    assert decision.safe_reason_code == reason


@pytest.mark.parametrize(
    "change",
    [
        {"active_requests": 5},
        {"waiting_requests": 3},
        {"kv_utilization": 0.9},
        {"recent_error_rate": 0.2},
    ],
)
def test_prefix_affinity_overload_protection(change) -> None:
    router = PrefixAffinityRouter(
        max_active_requests=4,
        max_waiting_requests=2,
        max_kv_utilization=0.8,
        max_recent_error_rate=0.1,
    )
    decision = router.select_worker(
        (candidate("a", matched_prefix_tokens=128, **change), candidate("b", matched_prefix_tokens=64))
    )
    assert decision.fallback_used
    assert decision.safe_reason_code == "prefix_worker_overloaded"


def test_prefix_affinity_tie_uses_least_active() -> None:
    decision = PrefixAffinityRouter().select_worker(
        (candidate("a", active_requests=3), candidate("b", active_requests=1))
    )
    assert decision.selected_worker_id == "b"


def test_prefix_affinity_stable_worker_id_tie_break() -> None:
    decision = PrefixAffinityRouter().select_worker((candidate("b"), candidate("a")))
    assert decision.selected_worker_id == "a"


def test_prefix_affinity_filters_unhealthy_worker() -> None:
    decision = PrefixAffinityRouter().select_worker(
        (candidate("a", healthy=False, matched_prefix_tokens=128), candidate("b"))
    )
    assert decision.selected_worker_id == "b"


def test_load_and_prefix_cost_prefers_cached_prefill() -> None:
    router = LoadAndPrefixRouter(cost_model())
    decision = router.select_worker(
        (
            candidate("a", matched_prefix_tokens=0),
            candidate("b", matched_prefix_tokens=128, active_requests=1),
        ),
        expected_output_tokens=16,
    )
    assert decision.selected_worker_id == "b"
    assert decision.estimated_cost_seconds is not None


def test_load_and_prefix_cost_components_are_seconds() -> None:
    decision = LoadAndPrefixRouter(cost_model()).select_worker(
        (candidate("a"),), expected_output_tokens=16
    )
    assert {name for name, _ in decision.cost_components} == {
        "uncached_prefill_seconds",
        "decode_seconds",
        "load_penalty_seconds",
        "stale_penalty_seconds",
        "error_penalty_seconds",
    }


def test_load_and_prefix_cold_start_falls_back() -> None:
    decision = LoadAndPrefixRouter(cost_model()).select_worker(
        (candidate("a", prefill_tokens_per_second=None), candidate("b")),
        expected_output_tokens=16,
    )
    assert decision.fallback_used
    assert decision.safe_reason_code == "throughput_cold_start"


def test_load_and_prefix_unverified_block_size_falls_back() -> None:
    decision = LoadAndPrefixRouter(cost_model()).select_worker(
        (candidate("a", block_size_verified=False), candidate("b")),
        expected_output_tokens=16,
    )
    assert decision.fallback_used
    assert decision.safe_reason_code == "block_size_unverified"


def test_load_and_prefix_error_penalty_changes_selection() -> None:
    decision = LoadAndPrefixRouter(cost_model()).select_worker(
        (
            candidate("a", recent_error_rate=0.8),
            candidate("b", recent_error_rate=0.0),
        ),
        expected_output_tokens=16,
    )
    assert decision.selected_worker_id == "b"


def test_load_and_prefix_stale_penalty_is_explicit() -> None:
    decision = LoadAndPrefixRouter(cost_model()).select_worker(
        (
            candidate("a", directory_mode=DirectoryMode.APPROXIMATE),
            candidate("b", matched_prefix_tokens=0),
        ),
        expected_output_tokens=16,
    )
    assert decision.selected_worker_id == "b"


def test_cost_model_can_be_derived_from_baseline_seconds() -> None:
    model = LoadAndPrefixCostModel.from_baseline(
        median_active_request_seconds=0.4, median_queue_wait_seconds=0.05
    )
    assert model.active_request_cost_seconds == 0.4
    assert model.error_penalty_seconds == 0.8


def test_canary_split_is_deterministic_and_session_sticky() -> None:
    controller = PrefixRoutingController(
        active_selector=PrefixAffinityRouter().select_worker,
        mode=PrefixRoutingMode.CANARY,
        canary_fraction=0.5,
    )
    assert controller.is_canary("session-a") == controller.is_canary("session-a")


def test_canary_fraction_boundaries() -> None:
    off = PrefixRoutingController(
        active_selector=PrefixAffinityRouter().select_worker, canary_fraction=0.0
    )
    on = PrefixRoutingController(
        active_selector=PrefixAffinityRouter().select_worker, canary_fraction=1.0
    )
    assert not off.is_canary("session")
    assert on.is_canary("session")


def test_canary_guard_disables_on_error_regression() -> None:
    guard = CanaryGuard(
        minimum_samples_per_arm=2,
        max_failure_rate_delta=0.1,
        max_slo_attainment_drop=1.0,
    )
    for _ in range(2):
        guard.record(canary=False, failed=False, slo_met=True)
        guard.record(canary=True, failed=True, slo_met=False)
    assert not guard.enabled
    assert guard.disable_reason == "canary_failure_rate_regression"


def test_canary_guard_disables_on_slo_regression() -> None:
    guard = CanaryGuard(
        minimum_samples_per_arm=2,
        max_failure_rate_delta=1.0,
        max_slo_attainment_drop=0.1,
    )
    for _ in range(2):
        guard.record(canary=False, failed=False, slo_met=True)
        guard.record(canary=True, failed=False, slo_met=False)
    assert not guard.enabled
    assert guard.disable_reason == "canary_slo_regression"


def test_shadow_mode_keeps_least_active() -> None:
    async def scenario() -> None:
        controller = PrefixRoutingController(
            active_selector=PrefixAffinityRouter().select_worker,
            mode=PrefixRoutingMode.SHADOW,
        )
        decision = await controller.select_worker(
            stable_session_key="session",
            candidates=(
                candidate("a", active_requests=2, matched_prefix_tokens=128),
                candidate("b", active_requests=0, matched_prefix_tokens=0),
            ),
        )
        assert decision.selected_worker_id == "b"
        assert decision.policy == "least_active"
    asyncio.run(scenario())


def test_active_mode_uses_prefix_router() -> None:
    async def scenario() -> None:
        controller = PrefixRoutingController(
            active_selector=PrefixAffinityRouter().select_worker,
            mode=PrefixRoutingMode.ACTIVE,
        )
        decision = await controller.select_worker(
            stable_session_key="session",
            candidates=(
                candidate("a", active_requests=2, matched_prefix_tokens=128),
                candidate("b", active_requests=0, matched_prefix_tokens=0),
            ),
        )
        assert decision.selected_worker_id == "a"
    asyncio.run(scenario())


def test_router_context_timeout_falls_back_least_active() -> None:
    async def scenario() -> None:
        async def slow_loader():
            await asyncio.sleep(0.05)
            return (candidate("a"),)

        controller = PrefixRoutingController(
            active_selector=PrefixAffinityRouter().select_worker,
            mode=PrefixRoutingMode.ACTIVE,
            decision_timeout_seconds=0.001,
        )
        decision = await controller.select_worker(
            stable_session_key="session",
            candidates=(candidate("a", active_requests=2), candidate("b", active_requests=0)),
            candidate_loader=slow_loader,
        )
        assert decision.selected_worker_id == "b"
        assert decision.safe_reason_code == "router_context_failure"
    asyncio.run(scenario())


def test_router_exception_falls_back_least_active() -> None:
    def broken(_):
        raise RuntimeError("synthetic failure")

    async def scenario() -> None:
        controller = PrefixRoutingController(
            active_selector=broken,
            mode=PrefixRoutingMode.ACTIVE,
        )
        decision = await controller.select_worker(
            stable_session_key="session",
            candidates=(candidate("a", active_requests=1), candidate("b", active_requests=0)),
        )
        assert decision.selected_worker_id == "b"
        assert decision.safe_reason_code == "router_timeout_or_error"
    asyncio.run(scenario())


def test_router_computation_timeout_falls_back() -> None:
    def slow(items):
        time.sleep(0.02)
        return PrefixAffinityRouter().select_worker(items)

    async def scenario() -> None:
        controller = PrefixRoutingController(
            active_selector=slow,
            mode=PrefixRoutingMode.ACTIVE,
            decision_timeout_seconds=0.001,
        )
        decision = await controller.select_worker(
            stable_session_key="session", candidates=(candidate("a"), candidate("b"))
        )
        assert decision.fallback_used
        assert decision.safe_reason_code == "router_timeout_or_error"
    asyncio.run(scenario())


def test_streaming_route_is_immutable() -> None:
    latch = StreamingRouteLatch()
    first = PrefixAffinityRouter().select_worker(
        (candidate("a", matched_prefix_tokens=128), candidate("b", matched_prefix_tokens=0))
    )
    second = PrefixAffinityRouter().select_worker(
        (candidate("a", matched_prefix_tokens=0), candidate("b", matched_prefix_tokens=128))
    )
    assert latch.set(first).selected_worker_id == "a"
    assert latch.set(second).selected_worker_id == "a"
