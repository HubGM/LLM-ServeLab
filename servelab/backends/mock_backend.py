from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from servelab.backends.base import Backend
from servelab.core.request import GenerationRequest


class MockBackend(Backend):
    def __init__(self, token_delay_ms: int = 20) -> None:
        if token_delay_ms < 0:
            raise ValueError("token_delay_ms must be non-negative")
        self._token_delay_seconds = token_delay_ms / 1000.0

    async def generate(self, request: GenerationRequest) -> AsyncIterator[str]:
        for token_idx in range(request.max_tokens):
            if self._token_delay_seconds:
                await asyncio.sleep(self._token_delay_seconds)
            yield f" mock_token_{token_idx}"

