from __future__ import annotations

import asyncio

from benchmark.arrival import execute_closed_loop, generate_arrival_offsets


def test_fixed_arrival() -> None:
    offsets = generate_arrival_offsets(
        request_rate=4,
        distribution="constant",
        seed=1,
        num_requests=5,
    )
    assert offsets == [0.0, 0.25, 0.5, 0.75, 1.0]


def test_poisson_arrival_is_seeded_and_has_expected_mean() -> None:
    first = generate_arrival_offsets(
        request_rate=10,
        distribution="poisson",
        seed=42,
        num_requests=5000,
    )
    second = generate_arrival_offsets(
        request_rate=10,
        distribution="poisson",
        seed=42,
        num_requests=5000,
    )
    assert first == second
    intervals = [right - left for left, right in zip(first, first[1:])]
    assert abs(sum(intervals) / len(intervals) - 0.1) < 0.01


def test_burst_arrival_groups_requests_without_changing_average_rate() -> None:
    offsets = generate_arrival_offsets(
        request_rate=4,
        distribution="burst",
        seed=1,
        num_requests=8,
    )
    assert offsets[:4] == [0.0] * 4
    assert offsets[4:] == [1.0] * 4


def test_closed_loop_never_exceeds_concurrency() -> None:
    async def scenario() -> None:
        async def request(index: int) -> int:
            await asyncio.sleep(0.001)
            return index

        result = await execute_closed_loop(
            num_requests=25,
            concurrency=4,
            request_fn=request,
        )
        assert sorted(result.results) == list(range(25))
        assert result.max_inflight == 4

    asyncio.run(scenario())
