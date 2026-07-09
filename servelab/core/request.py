from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any


def new_request_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex}"


@dataclass(slots=True)
class GenerationRequest:
    request_id: str
    model: str
    messages: list[dict[str, Any]]
    max_tokens: int
    stream: bool = False
    created: int = field(default_factory=lambda: int(time.time()))


@dataclass(frozen=True, slots=True)
class GenerationOutput:
    request_id: str
    model: str
    created: int
    text: str
    prompt_tokens: int
    completion_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass(frozen=True, slots=True)
class GenerationStreamEvent:
    request_id: str
    model: str
    created: int
    token: str | None
    finish_reason: str | None = None

