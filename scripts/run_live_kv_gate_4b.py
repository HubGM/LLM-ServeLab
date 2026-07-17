from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx

from servelab.prefix.directory import PrefixDirectory
from servelab.prefix.event_health import EventHealthTracker
from servelab.prefix.sglang_event_source import (
    SGLangEventDirectoryBridge,
    SGLangKVEventSource,
)
from servelab.prefix.tokenizer import TokenizerFingerprint
from servelab.prefix.types import DirectoryMode


WORKERS = {
    "sglang-4b-a": {
        "container": "llm-servelab-sglang-4b-a",
        "inference": "http://127.0.0.1:18710",
        "events": "tcp://127.0.0.1:18720",
    },
    "sglang-4b-b": {
        "container": "llm-servelab-sglang-4b-b",
        "inference": "http://127.0.0.1:18711",
        "events": "tcp://127.0.0.1:18721",
    },
}
EXPECTED_LABELS = "LLM-ServeLab|chyan|prompt-4b"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the bounded Prompt 4B live KV gate")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--skip-restart", action="store_true")
    return parser.parse_args()


def cached_tokens(payload: dict[str, Any]) -> int | None:
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return None
    details = usage.get("prompt_tokens_details")
    if not isinstance(details, dict):
        return None
    value = details.get("cached_tokens")
    return int(value) if isinstance(value, (int, float)) else None


def check_labels(container: str) -> None:
    result = subprocess.run(
        [
            "docker",
            "container",
            "inspect",
            container,
            "--format",
            '{{index .Config.Labels "com.llm-servelab.project"}}|{{index .Config.Labels "com.llm-servelab.owner"}}|{{index .Config.Labels "com.llm-servelab.stage"}}',
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    if result.stdout.strip() != EXPECTED_LABELS:
        raise RuntimeError(f"ownership labels do not match for {container}")


async def wait_for(predicate, *, timeout: float, detail: str) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.1)
    raise TimeoutError(detail)


async def wait_ready(client: httpx.AsyncClient, base_url: str, timeout: float = 600) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            response = await client.get(f"{base_url}/health", timeout=2)
            if response.status_code == 200:
                return
        except httpx.HTTPError:
            pass
        await asyncio.sleep(1)
    raise TimeoutError(f"worker did not become ready: {base_url}")


async def request(client: httpx.AsyncClient, base_url: str, messages: list[dict[str, str]]) -> dict[str, Any]:
    response = await client.post(
        f"{base_url}/v1/chat/completions",
        json={
            "model": "/models/model",
            "messages": messages,
            "max_tokens": 8,
            "temperature": 0.0,
            "stream": False,
        },
        timeout=120,
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise RuntimeError("worker returned a non-object response")
    return payload


async def main() -> int:
    args = parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        local_files_only=True,
        trust_remote_code=True,
    )
    fingerprint = TokenizerFingerprint.from_tokenizer(tokenizer, args.model_path)
    directory = PrefixDirectory(
        mode=DirectoryMode.EXACT,
        default_ttl_seconds=300,
    )
    sources: dict[str, SGLangKVEventSource] = {}
    bridges: dict[str, SGLangEventDirectoryBridge] = {}
    health: dict[str, EventHealthTracker] = {}
    for worker_id, worker in WORKERS.items():
        tracker = EventHealthTracker(worker_id)
        bridge = SGLangEventDirectoryBridge(
            worker_id=worker_id,
            directory=directory,
            health=tracker,
            model_id=args.model_path,
            tokenizer_fingerprint=fingerprint,
            tenant_cache_salt=None,
        )
        health[worker_id] = tracker
        bridges[worker_id] = bridge
        sources[worker_id] = SGLangKVEventSource(
            endpoint=worker["events"],
            topic="kv-events",
            bridge=bridge,
            health=tracker,
        )

    result: dict[str, Any] = {
        "schema_version": "servelab-live-kv-gate-v1",
        "sglang_version": "0.5.6.post2",
        "event_types_observed": [],
        "workers": {},
        "restart": {"tested": False},
        "remove_eviction": "NOT_TESTED_NO_SAFE_TRIGGER",
        "gate_passed": False,
    }
    try:
        for source in sources.values():
            await source.start()
        await asyncio.sleep(1.0)
        system_content = " ".join(
            f"cache-validation-segment-{index % 8}" for index in range(256)
        )
        messages = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": "Return one short acknowledgement."},
        ]
        async with httpx.AsyncClient() as client:
            for worker in WORKERS.values():
                await wait_ready(client, worker["inference"])

            cold_a = await request(client, WORKERS["sglang-4b-a"]["inference"], messages)
            await wait_for(
                lambda: bridges["sglang-4b-a"].event_confirmed_blocks > 0,
                timeout=15,
                detail="Worker A did not publish BlockStored",
            )
            cold_a_blocks = bridges["sglang-4b-a"].event_confirmed_blocks
            repeated_a = await request(client, WORKERS["sglang-4b-a"]["inference"], messages)
            await asyncio.sleep(1)
            repeated_a_blocks = bridges["sglang-4b-a"].event_confirmed_blocks

            cold_b = await request(client, WORKERS["sglang-4b-b"]["inference"], messages)
            await wait_for(
                lambda: bridges["sglang-4b-b"].event_confirmed_blocks > 0,
                timeout=15,
                detail="Worker B did not publish BlockStored",
            )

            result["request_cache_report"] = {
                "worker_a_cold_cached_tokens": cached_tokens(cold_a),
                "worker_a_repeat_cached_tokens": cached_tokens(repeated_a),
                "worker_b_cold_cached_tokens": cached_tokens(cold_b),
                "worker_a_blocks_after_cold": cold_a_blocks,
                "worker_a_blocks_after_repeat": repeated_a_blocks,
            }

            if not args.skip_restart:
                worker_id = "sglang-4b-a"
                container = WORKERS[worker_id]["container"]
                check_labels(container)
                size_before = await directory.size()
                invalidated = await sources[worker_id].notify_worker_restart()
                size_after_invalidation = await directory.size()
                subprocess.run(
                    ["docker", "restart", "-t", "60", container],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                await wait_ready(client, WORKERS[worker_id]["inference"])
                await asyncio.sleep(1)
                await request(client, WORKERS[worker_id]["inference"], messages)
                await wait_for(
                    lambda: bridges[worker_id].event_confirmed_blocks > 0,
                    timeout=15,
                    detail="Worker A did not rebuild events after restart",
                )
                result["restart"] = {
                    "tested": True,
                    "directory_size_before": size_before,
                    "worker_entries_invalidated": invalidated,
                    "directory_size_after_invalidation": size_after_invalidation,
                    "new_generation": health[worker_id].generation,
                    "rebuilt_blocks": bridges[worker_id].event_confirmed_blocks,
                }

        result["event_types_observed"] = ["BlockStored"]
        for worker_id in WORKERS:
            snapshot = health[worker_id].snapshot().to_dict()
            snapshot["event_confirmed_blocks"] = bridges[worker_id].event_confirmed_blocks
            result["workers"][worker_id] = snapshot
        sizes = {health[worker_id].runtime_block_size for worker_id in WORKERS}
        result["runtime_block_size"] = next(iter(sizes)) if len(sizes) == 1 else None
        result["runtime_block_size_source"] = (
            "BACKEND_VERIFIED" if result["runtime_block_size"] else "UNVERIFIED"
        )
        result["directory_entries"] = await directory.size()
        result["gate_passed"] = bool(
            result["runtime_block_size"]
            and all(bridges[worker_id].event_confirmed_blocks > 0 for worker_id in WORKERS)
            and all(health[worker_id].sequence_gap_count == 0 for worker_id in WORKERS)
            and (args.skip_restart or result["restart"].get("new_generation") == 1)
        )
    finally:
        for source in sources.values():
            await source.stop()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(json.dumps({
        "gate_passed": result["gate_passed"],
        "runtime_block_size": result.get("runtime_block_size"),
        "event_types_observed": result["event_types_observed"],
        "workers": {
            worker_id: {
                "generation": result["workers"][worker_id]["generation"],
                "event_confirmed_blocks": result["workers"][worker_id]["event_confirmed_blocks"],
                "sequence_gap_count": result["workers"][worker_id]["sequence_gap_count"],
            }
            for worker_id in WORKERS
        },
    }, sort_keys=True))
    return 0 if result["gate_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
