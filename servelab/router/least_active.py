from __future__ import annotations

from typing import Any

from servelab.router.base import BaseRouter
from servelab.router.decisions import RoutingDecision
from servelab.workers.state import WorkerState


class LeastActiveRouter(BaseRouter):
    policy = "least_active"

    def select_worker(
        self, request: Any, healthy_workers: tuple[WorkerState, ...]
    ) -> RoutingDecision:
        if not healthy_workers:
            raise LookupError("No healthy workers available")
        selected = min(
            healthy_workers,
            key=lambda state: (state.active_requests, state.worker_id),
        )
        return RoutingDecision(
            selected_worker_id=selected.worker_id,
            policy=self.policy,
            candidate_count=len(healthy_workers),
            safe_reason_code="healthy_least_active",
        )
