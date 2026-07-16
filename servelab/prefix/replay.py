from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from servelab.prefix.block_hasher import TokenBlockHasher
from servelab.prefix.directory import PrefixDirectory
from servelab.prefix.security import secure_digest
from servelab.prefix.tokenizer import TokenizerFingerprint
from servelab.prefix.types import BlockSizeSource, DirectoryMode, DirectorySource


@dataclass(frozen=True, slots=True)
class ReplayRequest:
    token_ids: tuple[int, ...]


@dataclass(slots=True)
class ReplayWorker:
    worker_id: str
    generation: int = 0
    active_until: list[float] | None = None

    def active(self, now: float) -> int:
        if self.active_until is None:
            self.active_until = []
        self.active_until = [finish for finish in self.active_until if finish > now]
        return len(self.active_until)

    def schedule(self, finish: float) -> None:
        if self.active_until is None:
            self.active_until = []
        self.active_until.append(finish)


def synthetic_tokenizer_fingerprint(model_id: str) -> TokenizerFingerprint:
    return TokenizerFingerprint(
        tokenizer_class="servelab.replay.SyntheticTokenizer",
        tokenizer_config_hash=secure_digest({"kind": "synthetic", "version": 1}),
        vocabulary_hash=secure_digest({"vocabulary": "synthetic-integers"}),
        chat_template_hash=secure_digest({"template": "synthetic-trace"}),
        special_tokens_map_hash=secure_digest({"bos": 1, "eos": 2}),
        normalized_model_id=model_id,
    )


def generate_trace(config: dict[str, Any]) -> tuple[ReplayRequest, ...]:
    scenario = str(config.get("scenario", "shared_prefix"))
    seed = int(config.get("seed", 4101))
    rng = random.Random(seed)
    requests = int(config.get("requests", 60))
    input_tokens = int(config.get("input_tokens", 128))
    shared_tokens = min(int(config.get("shared_prefix_tokens", 96)), input_tokens)
    if requests <= 0 or input_tokens <= 0:
        raise ValueError("replay requests and input_tokens must be greater than zero")

    if scenario == "multi_turn":
        sessions = max(1, int(config.get("sessions", 8)))
        system_tokens = _token_sequence(10_000, shared_tokens)
        traces = []
        histories: dict[int, list[int]] = {session: [] for session in range(sessions)}
        for index in range(requests):
            session = index % sessions
            histories[session].extend(
                _token_sequence(100_000 + session * 10_000 + index * 100, 16)
            )
            body_length = max(0, input_tokens - len(system_tokens))
            body = ([50_000 + session] + histories[session])[-body_length:]
            prompt = list(system_tokens) + body
            if len(prompt) < input_tokens:
                prompt.extend(_random_tokens(rng, input_tokens - len(prompt)))
            traces.append(ReplayRequest(tuple(prompt[:input_tokens])))
        return tuple(traces)

    if scenario == "agent_tools":
        system = _token_sequence(20_000, shared_tokens)
        tools = _token_sequence(30_000, min(32, input_tokens - shared_tokens))
        return tuple(
            ReplayRequest(
                tuple(
                    (list(system) + list(tools) + _random_tokens(rng, input_tokens))[
                        :input_tokens
                    ]
                )
            )
            for _ in range(requests)
        )

    if scenario == "prefix_churn":
        prefix_count = max(2, int(config.get("prefix_count", 12)))
        return tuple(
            ReplayRequest(
                tuple(
                    _token_sequence(40_000 + (index % prefix_count) * 1_000, shared_tokens)
                    + _random_tokens(rng, input_tokens - shared_tokens)
                )
            )
            for index in range(requests)
        )

    common = _token_sequence(60_000, shared_tokens)
    return tuple(
        ReplayRequest(
            tuple(common + _random_tokens(rng, input_tokens - shared_tokens))
        )
        for _ in range(requests)
    )


def load_trace_jsonl(path: str | Path, *, seed: int = 4101) -> tuple[ReplayRequest, ...]:
    rng = random.Random(seed)
    requests: list[ReplayRequest] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            payload = json.loads(line)
            token_ids = payload.get("prompt_token_ids")
            if isinstance(token_ids, list):
                requests.append(ReplayRequest(tuple(int(item) for item in token_ids)))
                continue
            input_len = int(payload.get("input_len", 0))
            if input_len <= 0:
                raise ValueError(
                    f"Trace line {line_number} requires prompt_token_ids or input_len"
                )
            requests.append(ReplayRequest(tuple(_random_tokens(rng, input_len))))
    return tuple(requests)


async def replay_trace(
    trace: tuple[ReplayRequest, ...],
    config: dict[str, Any],
    *,
    policy: str,
    source: DirectorySource,
) -> dict[str, Any]:
    directory_config = config.get("directory", {})
    block_size = int(directory_config.get("block_size", 16))
    ttl = float(directory_config.get("ttl_seconds", 30.0))
    max_blocks = int(directory_config.get("max_blocks", 10_000))
    mode = (
        DirectoryMode.TRACE_REPLAY
        if source is DirectorySource.TRACE_REPLAY
        else DirectoryMode.APPROXIMATE
    )
    directory = PrefixDirectory(
        max_blocks=max_blocks,
        default_ttl_seconds=ttl,
        mode=mode,
    )
    hasher = TokenBlockHasher(
        block_size,
        block_size_source=BlockSizeSource.ESTIMATED,
    )
    model_id = str(config.get("model_id", "replay-model"))
    tokenizer = synthetic_tokenizer_fingerprint(model_id)
    worker_ids = tuple(config.get("workers", ("worker-a", "worker-b")))
    workers = [ReplayWorker(str(worker_id)) for worker_id in worker_ids]
    arrival_interval = float(config.get("arrival_interval_seconds", 0.1))
    service_seconds = float(config.get("service_seconds", 0.25))
    restart_at = config.get("restart_at")
    if restart_at is None and config.get("scenario") == "worker_restart":
        restart_at = len(trace) // 2
    restart_worker = str(config.get("restart_worker", worker_ids[0]))

    matched_blocks: list[int] = []
    matched_ratios: list[float] = []
    potential_saved = 0
    actual_saved = 0
    hits = 0
    stale_lookups = 0
    agreements = 0
    better = 0
    locality: Counter[str] = Counter()
    confidence: Counter[str] = Counter()

    for index, request in enumerate(trace):
        now = index * arrival_interval
        if restart_at is not None and index == int(restart_at):
            worker = next(item for item in workers if item.worker_id == restart_worker)
            worker.generation += 1
            await directory.set_worker_generation(worker.worker_id, worker.generation)

        chain = hasher.hash_prompt(
            request.token_ids,
            model_id=model_id,
            tokenizer_fingerprint=tokenizer,
            tenant_cache_salt="offline-replay-isolation",
        )
        matches = [
            await directory.match(
                worker.worker_id,
                chain,
                generation=worker.generation,
                now=now,
            )
            for worker in workers
        ]
        active = [worker.active(now) for worker in workers]
        ideal_index = min(
            range(len(workers)),
            key=lambda item: (-matches[item].matched_tokens, active[item], workers[item].worker_id),
        )
        if policy == "round_robin":
            selected_index = index % len(workers)
        elif policy == "least_active":
            selected_index = min(
                range(len(workers)),
                key=lambda item: (active[item], workers[item].worker_id),
            )
        elif policy == "ideal_prefix_affinity":
            selected_index = ideal_index
        else:
            raise ValueError(f"Unsupported replay policy: {policy}")

        selected = workers[selected_index]
        match = matches[selected_index]
        selected.schedule(now + service_seconds)
        locality[selected.worker_id] += 1
        matched_blocks.append(match.matched_full_blocks)
        matched_ratios.append(match.match_ratio)
        actual_saved += match.matched_tokens
        potential = max(0, matches[ideal_index].matched_tokens - match.matched_tokens)
        potential_saved += potential
        hits += int(match.matched_full_blocks > 0)
        stale_lookups += int(match.stale_blocks_ignored > 0)
        agreements += int(selected_index == ideal_index)
        better += int(potential > 0)
        confidence[f"{match.directory_source_quality:.2f}"] += 1

        await directory.observe_chain(
            selected.worker_id,
            chain,
            source=source,
            generation=selected.generation,
            ttl_seconds=ttl,
            now=now + service_seconds,
        )

    count = len(trace)
    full_blocks = [len(request.token_ids) // block_size for request in trace]
    return {
        "policy": policy,
        "directory_mode": mode.value,
        "source": source.value,
        "total_requests": count,
        "average_full_blocks_per_request": _mean(full_blocks),
        "average_consecutive_matched_blocks": _mean(matched_blocks),
        "matched_token_ratio": _mean(matched_ratios),
        "observed_prefill_tokens_matched": actual_saved,
        "potential_additional_prefill_tokens_saved": potential_saved,
        "worker_locality_distribution": dict(sorted(locality.items())),
        "directory_hit_rate": hits / count if count else 0.0,
        "stale_lookup_rate": stale_lookups / count if count else 0.0,
        "eviction_count": sum(directory.eviction_counts.values()),
        "shadow_agreement_rate": agreements / count if count else 0.0,
        "potential_better_worker_rate": better / count if count else 0.0,
        "source_confidence_distribution": dict(sorted(confidence.items())),
        "estimate_warning": "Token savings are directory estimates, not measured TTFT or throughput gains.",
    }


async def replay_suite(
    config: dict[str, Any],
    *,
    trace_path: str | Path | None = None,
) -> dict[str, Any]:
    trace = (
        load_trace_jsonl(trace_path, seed=int(config.get("seed", 4101)))
        if trace_path is not None
        else generate_trace(config)
    )
    policies = tuple(
        config.get(
            "policies",
            ("round_robin", "least_active", "ideal_prefix_affinity"),
        )
    )
    source_names = tuple(config.get("sources", ("TRACE_REPLAY", "PREDICTED_INSERTION")))
    results = []
    for source_name in source_names:
        source = DirectorySource(str(source_name))
        for policy in policies:
            results.append(
                await replay_trace(trace, config, policy=str(policy), source=source)
            )
    return {
        "schema_version": "servelab-prefix-replay-v1",
        "scenario": str(config.get("scenario", "shared_prefix")),
        "seed": int(config.get("seed", 4101)),
        "trace_fingerprint": secure_digest(
            {
                "lengths": [len(request.token_ids) for request in trace],
                "request_count": len(trace),
                "seed": int(config.get("seed", 4101)),
            }
        )[:12],
        "results": results,
    }


def _token_sequence(start: int, length: int) -> list[int]:
    return [start + index for index in range(max(0, length))]


def _random_tokens(rng: random.Random, length: int) -> list[int]:
    return [rng.randrange(100, 32_000) for _ in range(max(0, length))]


def _mean(values: list[int] | list[float]) -> float:
    return sum(values) / len(values) if values else 0.0
