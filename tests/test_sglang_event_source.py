from __future__ import annotations

import asyncio

import zmq

from servelab.prefix.directory import PrefixDirectory
from servelab.prefix.event_health import EventHealthState, EventHealthTracker
from servelab.prefix.events import EventSourceState
from servelab.prefix.sglang_event_source import (
    SGLangEventDirectoryBridge,
    SGLangKVEventSource,
)


class FakeSocket:
    def __init__(self, results=None) -> None:
        self.results = asyncio.Queue()
        for result in results or []:
            self.results.put_nowait(result)
        self.closed = False
        self.connected_endpoint = None

    def setsockopt(self, *_args) -> None:
        return

    def connect(self, endpoint: str) -> None:
        self.connected_endpoint = endpoint

    async def recv_multipart(self):
        result = await self.results.get()
        if isinstance(result, Exception):
            raise result
        return result

    def close(self, *, linger: int) -> None:
        assert linger == 0
        self.closed = True


class FakeContext:
    def __init__(self, socket: FakeSocket) -> None:
        self.fake_socket = socket

    def socket(self, socket_type):
        assert socket_type == zmq.SUB
        return self.fake_socket


def source_with(socket: FakeSocket):
    health = EventHealthTracker("worker-a")
    bridge = SGLangEventDirectoryBridge(
        worker_id="worker-a",
        directory=PrefixDirectory(),
        health=health,
        model_id="model",
        tokenizer_fingerprint="tokenizer",
    )
    return SGLangKVEventSource(
        endpoint="tcp://127.0.0.1:19999",
        topic="kv",
        bridge=bridge,
        health=health,
        context=FakeContext(socket),
    ), health


def test_event_source_start_and_shutdown_closes_socket() -> None:
    async def scenario() -> None:
        socket = FakeSocket()
        source, health = source_with(socket)
        await source.start()
        assert source.health().state is EventSourceState.RUNNING
        assert socket.connected_endpoint == "tcp://127.0.0.1:19999"
        await source.stop()
        assert socket.closed
        assert health.state is EventHealthState.STOPPED
    asyncio.run(scenario())


def test_event_source_malformed_payload_does_not_crash_task() -> None:
    async def scenario() -> None:
        socket = FakeSocket([[b"kv", (0).to_bytes(8, "big"), b"\xc1"]])
        source, health = source_with(socket)
        await source.start()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert health.malformed_count == 1
        assert source.health().state is EventSourceState.RUNNING
        await source.stop()
    asyncio.run(scenario())


def test_event_source_receive_error_records_reconnect() -> None:
    async def scenario() -> None:
        socket = FakeSocket([zmq.ZMQError(zmq.EAGAIN)])
        source, health = source_with(socket)
        await source.start()
        await asyncio.sleep(0)
        assert health.reconnect_count == 1
        await source.stop()
    asyncio.run(scenario())


def test_event_source_bridge_failure_does_not_crash_task() -> None:
    async def scenario() -> None:
        import msgspec

        payload = msgspec.msgpack.encode([100.0, [["AllBlocksCleared"]], 0])
        socket = FakeSocket([[b"kv", (0).to_bytes(8, "big"), payload]])
        source, health = source_with(socket)

        async def fail_apply(*_args, **_kwargs):
            raise RuntimeError("synthetic directory failure")

        source.bridge.apply_batch = fail_apply
        await source.start()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert health.consumer_error_count == 1
        assert health.state is EventHealthState.UNHEALTHY
        assert source.health().state is EventSourceState.RUNNING
        await source.stop()
    asyncio.run(scenario())


def test_event_source_stop_is_idempotent() -> None:
    async def scenario() -> None:
        source, _ = source_with(FakeSocket())
        await source.start()
        await source.stop()
        await source.stop()
        assert source.health().state is EventSourceState.STOPPED
    asyncio.run(scenario())
