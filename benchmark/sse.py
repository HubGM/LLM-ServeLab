from __future__ import annotations

import codecs
import json
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class SSEEvent:
    data: str
    json_data: dict[str, Any] | None = None
    done: bool = False
    malformed: bool = False
    error: str | None = None


class SSEDecoder:
    """Incremental UTF-8 and SSE decoder independent of HTTP chunk boundaries."""

    def __init__(self) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")("strict")
        self._text_buffer = ""
        self._data_lines: list[str] = []

    def feed(self, chunk: bytes) -> list[SSEEvent]:
        self._text_buffer += self._decoder.decode(chunk, final=False)
        return self._drain_complete_lines()

    def finish(self) -> list[SSEEvent]:
        self._text_buffer += self._decoder.decode(b"", final=True)
        events = self._drain_complete_lines()
        if self._text_buffer:
            self._consume_line(self._text_buffer.rstrip("\r"), events)
            self._text_buffer = ""
        event = self._dispatch()
        if event is not None:
            events.append(event)
        return events

    def _drain_complete_lines(self) -> list[SSEEvent]:
        events: list[SSEEvent] = []
        while "\n" in self._text_buffer:
            line, self._text_buffer = self._text_buffer.split("\n", 1)
            self._consume_line(line.rstrip("\r"), events)
        return events

    def _consume_line(self, line: str, events: list[SSEEvent]) -> None:
        if line == "":
            event = self._dispatch()
            if event is not None:
                events.append(event)
            return
        if line.startswith(":"):
            return
        field, separator, value = line.partition(":")
        if not separator:
            value = ""
        elif value.startswith(" "):
            value = value[1:]
        if field == "data":
            self._data_lines.append(value)

    def _dispatch(self) -> SSEEvent | None:
        if not self._data_lines:
            return None
        data = "\n".join(self._data_lines)
        self._data_lines.clear()
        if data.strip() == "[DONE]":
            return SSEEvent(data=data, done=True)
        try:
            parsed = json.loads(data)
        except json.JSONDecodeError as exc:
            return SSEEvent(
                data=data,
                malformed=True,
                error=f"JSONDecodeError at position {exc.pos}",
            )
        if not isinstance(parsed, dict):
            return SSEEvent(
                data=data,
                malformed=True,
                error="SSE JSON payload is not an object",
            )
        return SSEEvent(data=data, json_data=parsed)


def openai_delta_content(event: SSEEvent) -> str:
    if event.json_data is None:
        return ""
    choices = event.json_data.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    choice = choices[0]
    if not isinstance(choice, dict):
        return ""
    delta = choice.get("delta")
    if not isinstance(delta, dict):
        return ""
    content = delta.get("content")
    return content if isinstance(content, str) else ""
