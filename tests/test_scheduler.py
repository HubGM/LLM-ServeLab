from __future__ import annotations

import asyncio

from servelab.core.request import GenerationRequest
from servelab.core.request_queue import RequestQueue
from servelab.core.scheduler import FCFSScheduler


def test_fcfs_scheduler_preserves_submit_order() -> None:
    async def scenario() -> None:
        queue: RequestQueue[GenerationRequest] = RequestQueue()
        scheduler = FCFSScheduler(queue, max_batch_size=2)
        requests = [
            GenerationRequest(
                request_id=f"req-{idx}",
                model="mock-llm",
                messages=[],
                max_tokens=1,
            )
            for idx in range(3)
        ]

        for request in requests:
            await scheduler.submit(request)

        first_batch = await scheduler.next_batch()
        second_batch = await scheduler.next_batch()

        assert [request.request_id for request in first_batch] == ["req-0", "req-1"]
        assert [request.request_id for request in second_batch] == ["req-2"]

    asyncio.run(scenario())

