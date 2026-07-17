from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import msgspec


class SGLangWireError(ValueError):
    pass


class MalformedWireError(SGLangWireError):
    pass


class OversizedWireError(SGLangWireError):
    pass


class UnknownWireEventError(SGLangWireError):
    pass


@dataclass(frozen=True, slots=True)
class WireDecodeLimits:
    max_payload_bytes: int = 4 * 1024 * 1024
    max_events_per_batch: int = 8192
    max_hashes_per_event: int = 1024
    max_token_ids_per_event: int = 4096


@dataclass(frozen=True, slots=True)
class WireBlockStored:
    block_hashes: tuple[int, ...] = field(repr=False)
    parent_block_hash: int | None = field(repr=False)
    token_ids: tuple[int, ...] = field(repr=False)
    block_size: int
    lora_id: int | None
    storage_medium: str | None = None

    @property
    def token_count(self) -> int:
        return len(self.token_ids)


@dataclass(frozen=True, slots=True)
class WireBlockRemoved:
    block_hashes: tuple[int, ...] = field(repr=False)


@dataclass(frozen=True, slots=True)
class WireAllBlocksCleared:
    pass


WireEvent = WireBlockStored | WireBlockRemoved | WireAllBlocksCleared


@dataclass(frozen=True, slots=True)
class SGLangWireBatch:
    topic: str
    sequence: int
    publisher_timestamp: float
    events: tuple[WireEvent, ...]
    attention_dp_rank: int | None


def decode_multipart(
    frames: list[bytes] | tuple[bytes, ...],
    *,
    expected_topic: str | bytes | None = None,
    limits: WireDecodeLimits | None = None,
) -> SGLangWireBatch:
    active_limits = limits or WireDecodeLimits()
    if len(frames) != 3:
        raise MalformedWireError("expected exactly three multipart frames")
    topic_frame, sequence_frame, payload = frames
    if len(topic_frame) > 256:
        raise OversizedWireError("topic frame exceeds limit")
    if len(sequence_frame) != 8:
        raise MalformedWireError("sequence frame must be eight bytes")
    if len(payload) > active_limits.max_payload_bytes:
        raise OversizedWireError("event payload exceeds limit")
    if expected_topic is not None:
        expected = (
            expected_topic.encode("utf-8")
            if isinstance(expected_topic, str)
            else expected_topic
        )
        if topic_frame != expected:
            raise MalformedWireError("unexpected event topic")
    try:
        topic = topic_frame.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise MalformedWireError("topic is not valid UTF-8") from exc
    sequence = int.from_bytes(sequence_frame, byteorder="big", signed=False)
    timestamp, events, attention_dp_rank = decode_event_batch(
        payload, limits=active_limits
    )
    return SGLangWireBatch(
        topic=topic,
        sequence=sequence,
        publisher_timestamp=timestamp,
        events=events,
        attention_dp_rank=attention_dp_rank,
    )


def decode_event_batch(
    payload: bytes,
    *,
    limits: WireDecodeLimits | None = None,
) -> tuple[float, tuple[WireEvent, ...], int | None]:
    active_limits = limits or WireDecodeLimits()
    if len(payload) > active_limits.max_payload_bytes:
        raise OversizedWireError("event payload exceeds limit")
    try:
        decoded = msgspec.msgpack.decode(payload)
    except msgspec.DecodeError as exc:
        raise MalformedWireError("invalid msgpack event payload") from exc
    if not isinstance(decoded, list) or len(decoded) not in {2, 3}:
        raise MalformedWireError("EventBatch must be a two- or three-field array")
    timestamp, raw_events = decoded[0], decoded[1]
    if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)):
        raise MalformedWireError("publisher timestamp must be numeric")
    if not isinstance(raw_events, list):
        raise MalformedWireError("EventBatch events must be an array")
    if len(raw_events) > active_limits.max_events_per_batch:
        raise OversizedWireError("event count exceeds limit")
    attention_dp_rank = decoded[2] if len(decoded) == 3 else None
    if attention_dp_rank is not None and not _is_int(attention_dp_rank):
        raise MalformedWireError("attention DP rank must be an integer or null")
    events = tuple(
        _decode_event(event, limits=active_limits) for event in raw_events
    )
    return float(timestamp), events, attention_dp_rank


def _decode_event(event: Any, *, limits: WireDecodeLimits) -> WireEvent:
    if not isinstance(event, list) or not event or not isinstance(event[0], str):
        raise MalformedWireError("event must be a tagged array")
    tag = event[0]
    if tag == "BlockStored":
        if len(event) not in {5, 6, 7}:
            raise MalformedWireError("BlockStored has an unexpected field count")
        hashes = _decode_hashes(event[1], limits)
        parent = event[2]
        if parent is not None and not _is_int(parent):
            raise MalformedWireError("parent block hash must be an integer or null")
        token_ids = _decode_token_ids(event[3], limits)
        block_size = event[4]
        if not _is_int(block_size) or block_size <= 0:
            raise MalformedWireError("block size must be a positive integer")
        lora_id = event[5] if len(event) >= 6 else None
        if lora_id is not None and not _is_int(lora_id):
            raise MalformedWireError("LoRA ID must be an integer or null")
        storage_medium = event[6] if len(event) == 7 else None
        if storage_medium is not None and not isinstance(storage_medium, str):
            raise MalformedWireError("storage medium must be a string or null")
        return WireBlockStored(
            block_hashes=hashes,
            parent_block_hash=parent,
            token_ids=token_ids,
            block_size=block_size,
            lora_id=lora_id,
            storage_medium=storage_medium,
        )
    if tag == "BlockRemoved":
        if len(event) != 2:
            raise MalformedWireError("BlockRemoved has an unexpected field count")
        return WireBlockRemoved(block_hashes=_decode_hashes(event[1], limits))
    if tag == "AllBlocksCleared":
        if len(event) != 1:
            raise MalformedWireError("AllBlocksCleared has an unexpected field count")
        return WireAllBlocksCleared()
    raise UnknownWireEventError("unknown KV event type")


def _decode_hashes(value: Any, limits: WireDecodeLimits) -> tuple[int, ...]:
    if not isinstance(value, list):
        raise MalformedWireError("block hashes must be an array")
    if len(value) > limits.max_hashes_per_event:
        raise OversizedWireError("block hash count exceeds limit")
    if not all(_is_int(item) for item in value):
        raise MalformedWireError("block hashes must be integers")
    return tuple(value)


def _decode_token_ids(value: Any, limits: WireDecodeLimits) -> tuple[int, ...]:
    if not isinstance(value, list):
        raise MalformedWireError("token IDs must be an array")
    if len(value) > limits.max_token_ids_per_event:
        raise OversizedWireError("token ID count exceeds limit")
    if not all(_is_int(item) and item >= 0 for item in value):
        raise MalformedWireError("token IDs must be non-negative integers")
    return tuple(value)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)
