from __future__ import annotations

from typing import Any

from servelab.router.base import BaseRouter
from servelab.router.decisions import RoutingDecision
from servelab.workers.state import WorkerState


class RoundRobinRouter(BaseRouter):
    policy = "round_robin"

    def __init__(self) -> None:
        self._next = 0

    def select_worker(
        self, request: Any, healthy_workers: tuple[WorkerState, ...]
    ) -> RoutingDecision:
        if not healthy_workers:
            raise LookupError("No healthy workers available")
        candidates = tuple(sorted(healthy_workers, key=lambda state: state.worker_id))
        selected = candidates[self._next % len(candidates)]
        self._next += 1
        return RoutingDecision(
            selected_worker_id=selected.worker_id,
            policy=self.policy,
            candidate_count=len(candidates),
            safe_reason_code="healthy_round_robin",
        )
