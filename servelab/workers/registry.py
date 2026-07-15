from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterable
from typing import Any

from servelab.utils.config import WorkerConfig
from servelab.workers.base import BaseWorkerClient
from servelab.workers.state import WorkerState


class WorkerRegistry:
    """Static worker registry with lock-protected request accounting."""

    def __init__(
        self,
        entries: Iterable[tuple[WorkerConfig, BaseWorkerClient]],
        *,
        on_state_change: Callable[[WorkerState], None] | None = None,
    ) -> None:
        self._clients: dict[str, BaseWorkerClient] = {}
        self._states: dict[str, WorkerState] = {}
        self._lock = asyncio.Lock()
        self._on_state_change = on_state_change
        for config, client in entries:
            if config.worker_id in self._clients:
                raise ValueError(f"Duplicate worker ID: {config.worker_id}")
            self._clients[config.worker_id] = client
            self._states[config.worker_id] = WorkerState(
                worker_id=config.worker_id,
                backend=config.backend,
                model=config.model,
                base_url=config.base_url,
                gpu_id=config.gpu_id,
            )

    def get(self, worker_id: str) -> BaseWorkerClient:
        try:
            return self._clients[worker_id]
        except KeyError as exc:
            raise KeyError(f"Unknown worker: {worker_id}") from exc

    def only_worker(self) -> BaseWorkerClient:
        if len(self._clients) != 1:
            raise RuntimeError("Registry does not contain exactly one worker")
        return next(iter(self._clients.values()))

    async def worker_ids(self) -> tuple[str, ...]:
        async with self._lock:
            return tuple(sorted(self._states))

    async def snapshot(self, worker_id: str) -> WorkerState:
        async with self._lock:
            return self._states[worker_id].snapshot()

    async def snapshots(self) -> tuple[WorkerState, ...]:
        async with self._lock:
            return tuple(state.snapshot() for state in self._states.values())

    async def healthy_workers(self, excluded: set[str] | None = None) -> tuple[WorkerState, ...]:
        excluded = excluded or set()
        async with self._lock:
            return tuple(
                state.snapshot()
                for state in self._states.values()
                if state.worker_id not in excluded and state.is_healthy
            )

    async def acquire(self, worker_id: str) -> WorkerState | None:
        async with self._lock:
            state = self._states[worker_id]
            if not state.is_healthy:
                return None
            state.start_request()
            snapshot = state.snapshot()
        self._notify(snapshot)
        return snapshot

    async def release(
        self,
        worker_id: str,
        *,
        succeeded: bool,
        latency_seconds: float | None,
        input_tokens: int = 0,
        output_tokens: int = 0,
        timed_out: bool = False,
    ) -> WorkerState:
        async with self._lock:
            state = self._states[worker_id]
            state.finish_request(
                succeeded=succeeded,
                latency_seconds=latency_seconds,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                timed_out=timed_out,
            )
            snapshot = state.snapshot()
        self._notify(snapshot)
        return snapshot

    async def reset_run_metrics(self) -> tuple[WorkerState, ...]:
        async with self._lock:
            for state in self._states.values():
                state.reset_run_metrics()
            snapshots = tuple(state.snapshot() for state in self._states.values())
        for state in snapshots:
            self._notify(state)
        return snapshots

    async def record_failover(self, worker_id: str) -> WorkerState:
        async with self._lock:
            state = self._states[worker_id]
            state.record_failover()
            snapshot = state.snapshot()
        self._notify(snapshot)
        return snapshot

    async def record_health(
        self,
        worker_id: str,
        *,
        health_ok: bool,
        readiness_ok: bool,
        failure_threshold: int,
        recovery_threshold: int,
    ) -> WorkerState:
        async with self._lock:
            state = self._states[worker_id]
            state.apply_health_check(
                health_ok=health_ok,
                readiness_ok=readiness_ok,
                failure_threshold=failure_threshold,
                recovery_threshold=recovery_threshold,
            )
            snapshot = state.snapshot()
        self._notify(snapshot)
        return snapshot

    async def aclose(self) -> None:
        await asyncio.gather(*(client.aclose() for client in self._clients.values()))

    def _notify(self, state: WorkerState) -> None:
        if self._on_state_change is not None:
            self._on_state_change(state)
