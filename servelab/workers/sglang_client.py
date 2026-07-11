from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import httpx

from servelab.utils.config import WorkerConfig
from servelab.workers.base import BaseWorkerClient, WorkerJSONResponse, WorkerStream
from servelab.workers.errors import (
    WorkerHTTPError,
    WorkerProtocolError,
    WorkerTimeoutError,
    WorkerUnavailableError,
)


@dataclass(slots=True)
class _HTTPXWorkerStream(WorkerStream):
    response: httpx.Response
    request_id: str
    content_type: str
    _closed: bool = False

    async def _iterator(self) -> AsyncIterator[bytes]:
        try:
            async for chunk in self.response.aiter_raw():
                yield chunk
        finally:
            await self.aclose()

    def iter_bytes(self) -> AsyncIterator[bytes]:
        return self._iterator()

    async def aclose(self) -> None:
        if not self._closed:
            self._closed = True
            await self.response.aclose()


class SGLangWorkerClient(BaseWorkerClient):
    """Async OpenAI-compatible client for one configured SGLang worker."""

    def __init__(
        self,
        config: WorkerConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if config.backend != "sglang":
            raise ValueError(f"Expected sglang worker config, got {config.backend!r}")
        self.worker_id = config.worker_id
        self.base_url = config.base_url.rstrip("/")
        self.model = config.model
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(config.timeout_seconds),
            transport=transport,
        )

    async def health(self) -> bool:
        await self._request_success("GET", "/health")
        return True

    async def readiness(self) -> bool:
        try:
            await self.health()
            await self.list_models()
        except (WorkerUnavailableError, WorkerHTTPError, WorkerTimeoutError):
            return False
        return True

    async def list_models(self) -> dict[str, Any]:
        response = await self._request_success("GET", "/v1/models")
        try:
            payload = response.json()
        except ValueError as exc:
            raise WorkerProtocolError("Upstream /v1/models response was not JSON") from exc
        if not isinstance(payload, dict):
            raise WorkerProtocolError("Upstream /v1/models response was not an object")
        return payload

    async def generate(
        self, payload: dict[str, Any], request_id: str
    ) -> WorkerJSONResponse:
        response = await self._request_success(
            "POST",
            "/v1/chat/completions",
            json=payload,
            headers={"X-Request-ID": request_id},
        )
        try:
            body = response.json()
        except ValueError as exc:
            raise WorkerProtocolError("Upstream completion response was not JSON") from exc
        if not isinstance(body, dict):
            raise WorkerProtocolError("Upstream completion response was not an object")
        return WorkerJSONResponse(
            payload=body,
            request_id=response.headers.get("x-request-id", request_id),
        )

    async def generate_stream(self, payload: dict[str, Any], request_id: str) -> WorkerStream:
        request = self._client.build_request(
            "POST",
            "/v1/chat/completions",
            json=payload,
            headers={"X-Request-ID": request_id},
        )
        try:
            response = await self._client.send(request, stream=True)
        except httpx.TimeoutException as exc:
            raise WorkerTimeoutError("Upstream worker timed out") from exc
        except httpx.HTTPError as exc:
            raise WorkerUnavailableError("Upstream worker is unavailable") from exc
        if response.status_code >= 400:
            await response.aclose()
            raise WorkerHTTPError(response.status_code)
        return _HTTPXWorkerStream(
            response=response,
            request_id=response.headers.get("x-request-id", request_id),
            content_type=response.headers.get("content-type", "text/event-stream"),
        )

    async def fetch_metrics(self) -> bytes:
        response = await self._request_success("GET", "/metrics")
        return response.content

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _request_success(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        try:
            response = await self._client.request(method, path, **kwargs)
        except httpx.TimeoutException as exc:
            raise WorkerTimeoutError("Upstream worker timed out") from exc
        except httpx.HTTPError as exc:
            raise WorkerUnavailableError("Upstream worker is unavailable") from exc
        if response.status_code >= 400:
            raise WorkerHTTPError(response.status_code)
        return response
