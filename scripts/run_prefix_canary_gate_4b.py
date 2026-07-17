from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the bounded Prompt 4B canary gate")
    parser.add_argument("--url", default="http://127.0.0.1:18781/v1/chat/completions")
    parser.add_argument("--num-requests", type=int, default=200)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--seed", type=int, default=4301)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def words(seed: str, count: int) -> str:
    return " ".join(
        f"w{hashlib.sha256(f'{seed}:{index}'.encode()).hexdigest()[:10]}"
        for index in range(count)
    )


async def main() -> int:
    args = parse_args()
    semaphore = asyncio.Semaphore(args.concurrency)
    system = words(f"canary-{args.seed}-shared", 128)
    records: list[dict[str, Any]] = []
    async with httpx.AsyncClient(timeout=120) as client:
        warm_messages = [
            {"role": "system", "content": words(f"canary-{args.seed}-warm", 64)},
            {"role": "user", "content": "warm"},
        ]
        for direct_url in (
            "http://127.0.0.1:18710/v1/chat/completions",
            "http://127.0.0.1:18711/v1/chat/completions",
        ):
            response = await client.post(
                direct_url,
                json={
                    "model": "/models/model",
                    "messages": warm_messages,
                    "max_tokens": 2,
                    "temperature": 0.0,
                    "stream": False,
                },
            )
            response.raise_for_status()
        await asyncio.sleep(1)

        async def one(index: int) -> None:
            async with semaphore:
                started = time.perf_counter()
                response = await client.post(
                    args.url,
                    headers={"X-Request-ID": f"canary-{args.seed}-{index}"},
                    json={
                        "model": "/models/model",
                        "messages": [
                            {"role": "system", "content": system},
                            {"role": "user", "content": f"item {index % 8}"},
                        ],
                        "max_tokens": 2,
                        "temperature": 0.0,
                        "stream": False,
                        "user": f"canary-session-{args.seed}-{index}",
                    },
                )
                records.append(
                    {
                        "status": response.status_code,
                        "policy": response.headers.get("X-Servelab-Routing-Policy"),
                        "worker": response.headers.get("X-Servelab-Worker-ID"),
                        "latency_seconds": time.perf_counter() - started,
                    }
                )

        await asyncio.gather(*(one(index) for index in range(args.num_requests)))
        health_url = args.url.replace(
            "/v1/chat/completions", "/_servelab/prefix/health"
        )
        health_response = await client.get(health_url)
        health_response.raise_for_status()
        health = health_response.json()

    policies = Counter(record["policy"] for record in records)
    workers = Counter(record["worker"] for record in records)
    successes = sum(record["status"] == 200 for record in records)
    canary_count = sum(
        count
        for policy, count in policies.items()
        if policy in {"prefix_affinity", "load_and_prefix"}
    )
    canary_rate = canary_count / len(records)
    summary = {
        "schema_version": "servelab-prefix-canary-gate-v1",
        "requests": len(records),
        "successes": successes,
        "errors": len(records) - successes,
        "policy_distribution": dict(policies),
        "worker_distribution": dict(workers),
        "canary_requests": canary_count,
        "canary_rate": canary_rate,
        "mean_latency_seconds": sum(record["latency_seconds"] for record in records) / len(records),
        "canary_enabled_after_run": health.get("canary_enabled"),
        "canary_disable_reason": health.get("canary_disable_reason"),
        "event_health": health.get("workers", {}),
    }
    summary["gate_passed"] = bool(
        successes == len(records)
        and 0.01 <= canary_rate <= 0.12
        and summary["canary_enabled_after_run"] is True
        and all(
            worker.get("state") == "HEALTHY"
            and worker.get("sequence_gap_count") == 0
            for worker in summary["event_health"].values()
        )
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(json.dumps({
        "gate_passed": summary["gate_passed"],
        "requests": summary["requests"],
        "errors": summary["errors"],
        "canary_requests": summary["canary_requests"],
        "canary_rate": summary["canary_rate"],
        "canary_enabled_after_run": summary["canary_enabled_after_run"],
    }, sort_keys=True))
    return 0 if summary["gate_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
