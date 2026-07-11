from __future__ import annotations

from typing import Any

from servelab.router.base import BaseRouter
from servelab.router.decisions import RoutingDecision
from servelab.router.least_active import LeastActiveRouter
from servelab.router.round_robin import RoundRobinRouter
from servelab.workers.state import WorkerState


class Router:
    """Policy holder; request content is intentionally not retained."""

    def __init__(self, policy: str) -> None:
        if policy == "round_robin":
            self._policy: BaseRouter = RoundRobinRouter()
        elif policy == "least_active":
            self._policy = LeastActiveRouter()
        else:
            raise ValueError(f"Unsupported routing policy: {policy}")

    @property
    def policy(self) -> str:
        return self._policy.policy

    def select_worker(
        self, request: Any, healthy_workers: tuple[WorkerState, ...]
    ) -> RoutingDecision:
        return self._policy.select_worker(request, healthy_workers)
