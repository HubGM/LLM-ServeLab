from __future__ import annotations

import json
from typing import Any

from servelab.core.request import GenerationStreamEvent


def chat_completion_chunk(event: GenerationStreamEvent) -> dict[str, Any]:
    choice: dict[str, Any] = {
        "index": 0,
        "delta": {},
        "finish_reason": event.finish_reason,
    }
    if event.token is not None:
        choice["delta"] = {"content": event.token}

    return {
        "id": event.request_id,
        "object": "chat.completion.chunk",
        "created": event.created,
        "model": event.model,
        "choices": [choice],
    }


def sse_json(data: dict[str, Any]) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


def sse_done() -> str:
    return "data: [DONE]\n\n"

