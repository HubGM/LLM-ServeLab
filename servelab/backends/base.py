from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from servelab.core.request import GenerationRequest


class Backend(ABC):
    @abstractmethod
    def generate(self, request: GenerationRequest) -> AsyncIterator[str]:
        """Generate token text for a request."""

