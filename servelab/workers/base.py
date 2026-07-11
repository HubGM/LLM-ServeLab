from __future__ import annotations

import abc
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class WorkerJSONResponse:
    payload: dict[str, Any]
    request_id: str


class WorkerStream(abc.ABC):
    request_id: str
    content_type: str

    @abc.abstractmethod
    def iter_bytes(self) -> AsyncIterator[bytes]:
        raise NotImplementedError

    @abc.abstractmethod
    async def aclose(self) -> None:
        raise NotImplementedError


class BaseWorkerClient(abc.ABC):
    worker_id: str

    @abc.abstractmethod
    async def health(self) -> bool:
        raise NotImplementedError

    @abc.abstractmethod
    async def readiness(self) -> bool:
        raise NotImplementedError

    @abc.abstractmethod
    async def list_models(self) -> dict[str, Any]:
        raise NotImplementedError

    @abc.abstractmethod
    async def generate(
        self, payload: dict[str, Any], request_id: str
    ) -> WorkerJSONResponse:
        raise NotImplementedError

    @abc.abstractmethod
    async def generate_stream(self, payload: dict[str, Any], request_id: str) -> WorkerStream:
        raise NotImplementedError

    @abc.abstractmethod
    async def fetch_metrics(self) -> bytes:
        raise NotImplementedError

    async def cancel(self, request_id: str) -> bool:
        """Best-effort cancellation hook for worker protocols that expose one."""
        return False

    @abc.abstractmethod
    async def aclose(self) -> None:
        raise NotImplementedError
