from __future__ import annotations

import asyncio
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class RouterHotPathProfile:
    policy: str
    mode: str
    reason: str
    request_normalization_us: float = 0.0
    chat_template_us: float = 0.0
    tokenization_us: float = 0.0
    tokenizer_cache_lookup_us: float = 0.0
    block_hashing_us: float = 0.0
    directory_lookup_us: float = 0.0
    prefix_match_us: float = 0.0
    load_feature_read_us: float = 0.0
    cost_model_us: float = 0.0
    diagnostic_record_us: float = 0.0
    total_router_us: float = 0.0
    tokenizer_cache_hit: bool = False
    directory_snapshot_version: int = 0


class AsyncRouterDiagnosticRecorder:
    """Bounded sampled diagnostics; the request path never waits for disk."""

    def __init__(
        self,
        *,
        output_path: Path | None,
        sample_rate: float = 0.01,
        queue_capacity: int = 1024,
        batch_size: int = 64,
    ) -> None:
        if not 0.0 <= sample_rate <= 1.0:
            raise ValueError("diagnostic sample_rate must be between zero and one")
        if queue_capacity <= 0 or batch_size <= 0:
            raise ValueError("diagnostic queue and batch sizes must be positive")
        self.output_path = output_path
        self.sample_rate = sample_rate
        self.batch_size = batch_size
        self._queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue(
            maxsize=queue_capacity
        )
        self._task: asyncio.Task[None] | None = None
        self._counter = 0
        self.sampled = 0
        self.dropped = 0
        self.written = 0

    async def start(self) -> None:
        if self._task is not None:
            return
        self._task = asyncio.create_task(
            self._writer_loop(),
            name="kv-router-diagnostic-writer",
        )

    async def stop(self) -> None:
        if self._task is None:
            return
        await self._queue.put(None)
        await self._task
        self._task = None

    def should_sample(self) -> bool:
        if self.sample_rate <= 0:
            return False
        self._counter += 1
        if self.sample_rate >= 1:
            return True
        interval = max(1, round(1.0 / self.sample_rate))
        return self._counter % interval == 0

    def enqueue_nowait(self, profile: RouterHotPathProfile) -> float:
        started = time.perf_counter_ns()
        self.sampled += 1
        payload = asdict(profile)
        try:
            self._queue.put_nowait(payload)
        except asyncio.QueueFull:
            self.dropped += 1
        elapsed_us = (time.perf_counter_ns() - started) / 1_000
        payload["diagnostic_record_us"] = elapsed_us
        payload["total_router_us"] = profile.total_router_us + elapsed_us
        return elapsed_us

    def snapshot(self) -> dict[str, int | float]:
        return {
            "sample_rate": self.sample_rate,
            "sampled": self.sampled,
            "dropped": self.dropped,
            "written": self.written,
            "queued": self._queue.qsize(),
        }

    async def _writer_loop(self) -> None:
        batch: list[dict[str, Any]] = []
        while True:
            item = await self._queue.get()
            if item is None:
                if batch:
                    await self._write_batch(batch)
                return
            batch.append(item)
            if len(batch) >= self.batch_size:
                await self._write_batch(batch)
                batch = []

    async def _write_batch(self, batch: list[dict[str, Any]]) -> None:
        if self.output_path is None:
            self.written += len(batch)
            return
        lines = "".join(
            json.dumps(item, sort_keys=True, separators=(",", ":")) + "\n"
            for item in batch
        )
        await asyncio.to_thread(self._append_text, lines)
        self.written += len(batch)

    def _append_text(self, text: str) -> None:
        assert self.output_path is not None
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with self.output_path.open("a", encoding="utf-8") as handle:
            handle.write(text)
