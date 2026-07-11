from __future__ import annotations

from servelab.workers.base import BaseWorkerClient


class WorkerRegistry:
    """Explicit single-worker registry; routing is intentionally out of scope."""

    def __init__(self, worker: BaseWorkerClient) -> None:
        self._worker = worker

    def get(self, worker_id: str) -> BaseWorkerClient:
        if worker_id != self._worker.worker_id:
            raise KeyError(f"Unknown worker: {worker_id}")
        return self._worker

    def only_worker(self) -> BaseWorkerClient:
        return self._worker
