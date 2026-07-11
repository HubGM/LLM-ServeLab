from __future__ import annotations

import abc
from typing import Any

from servelab.router.decisions import RoutingDecision
from servelab.workers.state import WorkerState


class BaseRouter(abc.ABC):
    policy: str

    @abc.abstractmethod
    def select_worker(
        self, request: Any, healthy_workers: tuple[WorkerState, ...]
    ) -> RoutingDecision:
        raise NotImplementedError
