from __future__ import annotations

import asyncio
from contextlib import suppress

from servelab.utils.config import HealthCheckConfig
from servelab.workers.base import BaseWorkerClient
from servelab.workers.registry import WorkerRegistry


class WorkerHealthMonitor:
    """Background health/readiness monitor that never blocks request handling."""

    def __init__(self, registry: WorkerRegistry, config: HealthCheckConfig) -> None:
        self._registry = registry
        self._config = config
        self._task: asyncio.Task[None] | None = None

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    async def start(self) -> None:
        if self.running:
            return
        self._task = asyncio.create_task(self._run(), name="servelab-worker-health")

    async def stop(self) -> None:
        if self._task is None:
            return
        self._task.cancel()
        with suppress(asyncio.CancelledError):
            await self._task
        self._task = None

    async def check_once(self) -> None:
        worker_ids = await self._registry.worker_ids()
        await asyncio.gather(*(self._check_worker(worker_id) for worker_id in worker_ids))

    async def _run(self) -> None:
        while True:
            await self.check_once()
            await asyncio.sleep(self._config.interval_seconds)

    async def _check_worker(self, worker_id: str) -> None:
        client = self._registry.get(worker_id)
        try:
            health_ok = await asyncio.wait_for(
                client.health(), timeout=self._config.timeout_seconds
            )
            readiness_ok = health_ok and await self._check_model_discovery(client)
        except Exception:
            health_ok = False
            readiness_ok = False
        await self._registry.record_health(
            worker_id,
            health_ok=bool(health_ok),
            readiness_ok=bool(readiness_ok),
            failure_threshold=self._config.failure_threshold,
            recovery_threshold=self._config.recovery_threshold,
        )

    async def _check_model_discovery(self, client: BaseWorkerClient) -> bool:
        """Bound readiness separately from health to avoid nested timeouts."""
        await asyncio.wait_for(
            client.list_models(), timeout=self._config.timeout_seconds
        )
        return True
