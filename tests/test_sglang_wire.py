from __future__ import annotations

import msgspec
import pytest

from servelab.prefix.sglang_wire import (
    MalformedWireError,
    OversizedWireError,
    UnknownWireEventError,
    WireAllBlocksCleared,
    WireBlockRemoved,
    WireBlockStored,
    WireDecodeLimits,
    decode_event_batch,
    decode_multipart,
)


def payload(events, *, timestamp=100.0, rank=0) -> bytes:
    return msgspec.msgpack.encode([timestamp, events, rank])


def frames(events, *, sequence=7, topic=b"kv") -> list[bytes]:
    return [topic, sequence.to_bytes(8, "big"), payload(events)]


def stored(*, hashes=None, tokens=None, block_size=2, storage_marker=False):
    event = [
        "BlockStored",
        hashes or [101],
        None,
        tokens or [11, 12],
        block_size,
        None,
    ]
    if storage_marker:
        event.append("device")
    return event


def test_decode_block_stored() -> None:
    batch = decode_multipart(frames([stored()]), expected_topic="kv")
    event = batch.events[0]
    assert isinstance(event, WireBlockStored)
    assert event.token_count == 2
    assert event.block_size == 2


def test_decode_block_removed() -> None:
    batch = decode_multipart(frames([["BlockRemoved", [101, 102]]]))
    assert isinstance(batch.events[0], WireBlockRemoved)
    assert len(batch.events[0].block_hashes) == 2


def test_decode_all_blocks_cleared() -> None:
    batch = decode_multipart(frames([["AllBlocksCleared"]]))
    assert isinstance(batch.events[0], WireAllBlocksCleared)


def test_decode_multipart_metadata() -> None:
    batch = decode_multipart(frames([stored()], sequence=987))
    assert batch.topic == "kv"
    assert batch.sequence == 987
    assert batch.publisher_timestamp == 100.0
    assert batch.attention_dp_rank == 0


def test_decode_optional_storage_medium() -> None:
    event = decode_multipart(frames([stored(storage_marker=True)])).events[0]
    assert isinstance(event, WireBlockStored)
    assert event.storage_medium == "device"


@pytest.mark.parametrize("frame_count", [0, 1, 2, 4])
def test_reject_wrong_multipart_frame_count(frame_count: int) -> None:
    with pytest.raises(MalformedWireError):
        decode_multipart([b"x"] * frame_count)


def test_reject_wrong_sequence_size() -> None:
    with pytest.raises(MalformedWireError):
        decode_multipart([b"kv", b"short", payload([])])


def test_reject_wrong_topic() -> None:
    with pytest.raises(MalformedWireError):
        decode_multipart(frames([], topic=b"other"), expected_topic="kv")


def test_reject_malformed_msgpack() -> None:
    with pytest.raises(MalformedWireError):
        decode_event_batch(b"\xc1")


def test_reject_oversized_payload() -> None:
    limits = WireDecodeLimits(max_payload_bytes=3)
    with pytest.raises(OversizedWireError):
        decode_multipart(frames([]), limits=limits)


def test_reject_oversized_hash_list() -> None:
    limits = WireDecodeLimits(max_hashes_per_event=1)
    with pytest.raises(OversizedWireError):
        decode_multipart(frames([stored(hashes=[1, 2])]), limits=limits)


def test_reject_oversized_token_list() -> None:
    limits = WireDecodeLimits(max_token_ids_per_event=1)
    with pytest.raises(OversizedWireError):
        decode_multipart(frames([stored(tokens=[1, 2])]), limits=limits)


def test_reject_oversized_event_count() -> None:
    limits = WireDecodeLimits(max_events_per_batch=1)
    with pytest.raises(OversizedWireError):
        decode_multipart(frames([["AllBlocksCleared"], ["AllBlocksCleared"]]), limits=limits)


def test_reject_unknown_event() -> None:
    with pytest.raises(UnknownWireEventError):
        decode_multipart(frames([["FutureEvent", 1]]))


@pytest.mark.parametrize(
    "event",
    [
        ["BlockStored"],
        ["BlockStored", [1], None, [-1], 1, None],
        ["BlockStored", [1], "bad-parent", [1], 1, None],
        ["BlockStored", [1], None, [1], 0, None],
        ["BlockRemoved", "not-a-list"],
        ["AllBlocksCleared", "extra"],
    ],
)
def test_reject_malformed_event_shapes(event) -> None:
    with pytest.raises(MalformedWireError):
        decode_multipart(frames([event]))


def test_sensitive_fields_are_hidden_from_repr() -> None:
    event = decode_multipart(
        frames([stored(hashes=[918273645], tokens=[987654321, 987654322])])
    ).events[0]
    rendered = repr(event)
    assert "918273645" not in rendered
    assert "987654321" not in rendered
