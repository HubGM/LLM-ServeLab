from __future__ import annotations

from benchmark.sse import SSEDecoder, openai_delta_content


def test_sse_event_split_across_chunks_and_utf8_boundary() -> None:
    payload = 'data: {"choices":[{"delta":{"content":"你好"}}]}\n\n'.encode()
    split = payload.index("好".encode()) + 1
    decoder = SSEDecoder()
    assert decoder.feed(payload[:split]) == []
    events = decoder.feed(payload[split:])
    assert len(events) == 1
    assert openai_delta_content(events[0]) == "你好"


def test_multiple_sse_events_in_one_chunk() -> None:
    decoder = SSEDecoder()
    events = decoder.feed(
        b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n'
        b'data: {"choices":[{"delta":{"content":"b"}}]}\n\n'
    )
    assert [openai_delta_content(event) for event in events] == ["a", "b"]


def test_sse_done_comments_and_empty_lines() -> None:
    decoder = SSEDecoder()
    events = decoder.feed(b": keepalive\n\ndata: [DONE]\n\n")
    assert len(events) == 1
    assert events[0].done


def test_malformed_sse_is_reported_not_raised() -> None:
    decoder = SSEDecoder()
    events = decoder.feed(b"data: {not-json}\n\n")
    assert len(events) == 1
    assert events[0].malformed
    assert "JSONDecodeError" in str(events[0].error)
