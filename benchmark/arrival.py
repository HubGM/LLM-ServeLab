from __future__ import annotations

import asyncio
import math
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal


ArrivalDistribution = Literal["constant", "poisson", "burst"]


def generate_arrival_offsets(
    *,
    request_rate: float,
    distribution: ArrivalDistribution,
    seed: int,
    num_requests: int | None = None,
    duration: float | None = None,
) -> list[float]:
    if request_rate <= 0:
        raise ValueError("request_rate must be greater than 0")
    if num_requests is None and duration is None:
        raise ValueError("num_requests or duration must be provided")
    if num_requests is not None and num_requests <= 0:
        raise ValueError("num_requests must be greater than 0")
    if duration is not None and duration <= 0:
        raise ValueError("duration must be greater than 0")

    rng = random.Random(seed)
    offsets: list[float] = []
    index = 0
    current = 0.0
    burst_size = max(2, math.ceil(request_rate))
    burst_period = burst_size / request_rate

    while num_requests is None or index < num_requests:
        if distribution == "constant":
            current = index / request_rate
        elif distribution == "poisson":
            if index == 0:
                current = 0.0
            else:
                current += rng.expovariate(request_rate)
        elif distribution == "burst":
            current = (index // burst_size) * burst_period
        else:
            raise ValueError(f"Unsupported arrival distribution: {distribution}")

        if duration is not None and current >= duration:
            break
        offsets.append(current)
        index += 1
    return offsets


@dataclass(frozen=True, slots=True)
class ClosedLoopResult:
    results: list[Any]
    max_inflight: int


async def execute_closed_loop(
    *,
    num_requests: int,
    concurrency: int,
    request_fn: Callable[[int], Awaitable[Any]],
    duration: float | None = None,
    clock: Callable[[], float] = time.monotonic,
    stop_event: asyncio.Event | None = None,
) -> ClosedLoopResult:
    if num_requests <= 0:
        raise ValueError("num_requests must be greater than 0")
    if concurrency <= 0:
        raise ValueError("concurrency must be greater than 0")

    next_index = 0
    index_lock = asyncio.Lock()
    state_lock = asyncio.Lock()
    inflight = 0
    max_inflight = 0
    results: list[Any] = []
    start = clock()

    async def worker() -> None:
        nonlocal next_index, inflight, max_inflight
        while True:
            async with index_lock:
                if next_index >= num_requests:
                    return
                if stop_event is not None and stop_event.is_set():
                    return
                if duration is not None and clock() - start >= duration:
                    return
                index = next_index
                next_index += 1
            async with state_lock:
                inflight += 1
                max_inflight = max(max_inflight, inflight)
            try:
                results.append(await request_fn(index))
            finally:
                async with state_lock:
                    inflight -= 1

    await asyncio.gather(*(worker() for _ in range(min(concurrency, num_requests))))
    return ClosedLoopResult(results=results, max_inflight=max_inflight)
