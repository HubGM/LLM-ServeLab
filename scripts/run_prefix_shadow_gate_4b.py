from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import httpx


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run bounded Prompt 4B shadow workloads")
    parser.add_argument("--url", default="http://127.0.0.1:18781/v1/chat/completions")
    parser.add_argument("--requests-per-workload", type=int, default=8)
    parser.add_argument("--seed", type=int, default=4202)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def stable_words(seed: str, count: int) -> str:
    words = []
    for index in range(count):
        digest = hashlib.sha256(f"{seed}:{index}".encode()).hexdigest()[:12]
        words.append(f"w{digest}")
    return " ".join(words)


def workload_messages(
    name: str, index: int, *, seed: int
) -> tuple[str, list[dict[str, str]]]:
    namespace = f"seed-{seed}"
    if name == "no_shared_prefix":
        session = f"{namespace}-no-shared-{index}"
        system = stable_words(session, 192)
        turns = [{"role": "user", "content": stable_words(f"question-{index}", 16)}]
    elif name == "stable_shared_prefix":
        session = f"{namespace}-stable-{index}"
        system = stable_words(f"{namespace}-stable-common-system", 192)
        turns = [{"role": "user", "content": stable_words(f"stable-question-{index}", 16)}]
    elif name == "multi_turn_interleaved":
        session_index = index % 4
        turn = index // 4
        session = f"{namespace}-multi-{session_index}"
        system = stable_words(f"{namespace}-multi-system-{session_index}", 128)
        turns = []
        for prior in range(turn + 1):
            turns.append(
                {"role": "user", "content": stable_words(f"multi-{session_index}-q-{prior}", 12)}
            )
            if prior < turn:
                turns.append(
                    {"role": "assistant", "content": stable_words(f"multi-{session_index}-a-{prior}", 8)}
                )
    elif name == "prefix_churn":
        hot_set = (index // 2) % 6
        session = f"{namespace}-churn-{hot_set}"
        system = stable_words(f"{namespace}-churn-prefix-{hot_set}", 192)
        turns = [{"role": "user", "content": stable_words(f"churn-question-{index}", 16)}]
    else:
        raise ValueError(f"unknown workload: {name}")
    return session, [{"role": "system", "content": system}, *turns]


def cached_tokens(payload: dict[str, Any]) -> int:
    usage = payload.get("usage", {})
    details = usage.get("prompt_tokens_details", {}) if isinstance(usage, dict) else {}
    value = details.get("cached_tokens", 0) if isinstance(details, dict) else 0
    return int(value) if isinstance(value, (int, float)) else 0


async def main() -> int:
    args = parse_args()
    workloads = (
        "no_shared_prefix",
        "stable_shared_prefix",
        "multi_turn_interleaved",
        "prefix_churn",
    )
    records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    async with httpx.AsyncClient(timeout=120) as client:
        warm_messages = [
            {
                "role": "system",
                "content": stable_words(f"seed-{args.seed}-equal-worker-warmup", 64),
            },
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
                    "max_tokens": 4,
                    "temperature": 0.0,
                    "stream": False,
                },
            )
            response.raise_for_status()
        await asyncio.sleep(1)
        for workload in workloads:
            for index in range(args.requests_per_workload):
                session, messages = workload_messages(
                    workload, index, seed=args.seed
                )
                started = time.perf_counter()
                response = await client.post(
                    args.url,
                    headers={"X-Request-ID": f"shadow-{workload}-{index}"},
                    json={
                        "model": "/models/model",
                        "messages": messages,
                        "max_tokens": 8,
                        "temperature": 0.0,
                        "stream": False,
                        "user": session,
                    },
                )
                elapsed = time.perf_counter() - started
                response.raise_for_status()
                payload = response.json()
                predicted = int(
                    response.headers.get("X-Servelab-Live-Actual-Matched-Tokens", "0")
                )
                reported = cached_tokens(payload)
                records[workload].append(
                    {
                        "actual_worker": response.headers.get("X-Servelab-Worker-ID"),
                        "shadow_worker": response.headers.get("X-Servelab-Live-Shadow-Worker-ID"),
                        "predicted_matched_tokens": predicted,
                        "reported_cached_tokens": reported,
                        "absolute_error": abs(predicted - reported),
                        "overpredicted": predicted > reported,
                        "underpredicted": predicted < reported,
                        "exact_usable": response.headers.get("X-Servelab-Live-Exact-Usable") == "true",
                        "latency_seconds": elapsed,
                    }
                )
                await asyncio.sleep(0.1)

        health_response = await client.get(args.url.replace("/v1/chat/completions", "/_servelab/prefix/health"))
        health_response.raise_for_status()
        health = health_response.json()

    summary: dict[str, Any] = {
        "schema_version": "servelab-prefix-shadow-gate-v1",
        "workloads": {},
        "event_health": health,
    }
    total = 0
    over = under = stale = 0
    absolute_error = 0
    for workload, workload_records in records.items():
        count = len(workload_records)
        total += count
        workload_over = sum(item["overpredicted"] for item in workload_records)
        workload_under = sum(item["underpredicted"] for item in workload_records)
        workload_stale = sum(not item["exact_usable"] for item in workload_records)
        workload_error = sum(item["absolute_error"] for item in workload_records)
        over += workload_over
        under += workload_under
        stale += workload_stale
        absolute_error += workload_error
        summary["workloads"][workload] = {
            "requests": count,
            "worker_distribution": dict(Counter(item["actual_worker"] for item in workload_records)),
            "shadow_agreement_rate": sum(item["actual_worker"] == item["shadow_worker"] for item in workload_records) / count,
            "mean_reported_cached_tokens": sum(item["reported_cached_tokens"] for item in workload_records) / count,
            "mean_predicted_matched_tokens": sum(item["predicted_matched_tokens"] for item in workload_records) / count,
            "mean_absolute_error_tokens": workload_error / count,
            "overprediction_rate": workload_over / count,
            "underprediction_rate": workload_under / count,
            "stale_or_fallback_rate": workload_stale / count,
            "mean_latency_seconds": sum(item["latency_seconds"] for item in workload_records) / count,
        }
    summary["aggregate"] = {
        "requests": total,
        "mean_absolute_error_tokens": absolute_error / total,
        "overprediction_rate": over / total,
        "underprediction_rate": under / total,
        "stale_or_fallback_rate": stale / total,
    }
    event_workers = health.get("workers", {}) if isinstance(health, dict) else {}
    summary["gate_passed"] = bool(
        total
        and over / total <= 0.05
        and stale / total <= 0.25
        and all(
            worker.get("state") == "HEALTHY"
            and worker.get("block_size_verified") is True
            and worker.get("sequence_gap_count") == 0
            for worker in event_workers.values()
        )
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(json.dumps({"gate_passed": summary["gate_passed"], **summary["aggregate"]}, sort_keys=True))
    return 0 if summary["gate_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
