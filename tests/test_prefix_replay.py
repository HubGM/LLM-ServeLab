from __future__ import annotations

import asyncio
import json

from servelab.prefix.replay import generate_trace, load_trace_jsonl, replay_suite


def config(scenario="shared_prefix", **overrides):
    payload = {
        "scenario": scenario,
        "seed": 99,
        "requests": 24,
        "input_tokens": 64,
        "shared_prefix_tokens": 48,
        "sessions": 4,
        "workers": ["a", "b"],
        "policies": ["round_robin", "least_active", "ideal_prefix_affinity"],
        "sources": ["TRACE_REPLAY", "PREDICTED_INSERTION"],
        "arrival_interval_seconds": 0.1,
        "service_seconds": 0.25,
        "directory": {"block_size": 8, "ttl_seconds": 30, "max_blocks": 1000},
    }
    payload.update(overrides)
    return payload


def test_shared_prefix_replay_has_directory_hits() -> None:
    summary = asyncio.run(replay_suite(config()))
    assert summary["scenario"] == "shared_prefix"
    assert max(result["directory_hit_rate"] for result in summary["results"]) > 0.9


def test_multi_turn_replay_has_prefix_locality() -> None:
    summary = asyncio.run(replay_suite(config("multi_turn")))
    assert max(result["matched_token_ratio"] for result in summary["results"]) > 0


def test_worker_restart_replay_clears_generation() -> None:
    summary = asyncio.run(replay_suite(config("worker_restart", restart_at=12)))
    assert any(result["eviction_count"] > 0 for result in summary["results"])


def test_prefix_churn_replay_enforces_capacity() -> None:
    payload = config("prefix_churn", prefix_count=12)
    payload["directory"] = {"block_size": 8, "ttl_seconds": 30, "max_blocks": 8}
    summary = asyncio.run(replay_suite(payload))
    assert all(result["eviction_count"] > 0 for result in summary["results"])


def test_seeded_replay_is_reproducible() -> None:
    first = asyncio.run(replay_suite(config()))
    second = asyncio.run(replay_suite(config()))
    assert first == second


def test_exact_and_approximate_results_are_distinguished() -> None:
    summary = asyncio.run(replay_suite(config()))
    modes = {(result["source"], result["directory_mode"]) for result in summary["results"]}
    assert ("TRACE_REPLAY", "TRACE_REPLAY") in modes
    assert ("PREDICTED_INSERTION", "APPROXIMATE") in modes


def test_jsonl_trace_uses_lengths_without_persisting_tokens(tmp_path) -> None:
    path = tmp_path / "trace.jsonl"
    path.write_text(json.dumps({"input_len": 12}) + "\n", encoding="utf-8")
    trace = load_trace_jsonl(path, seed=7)
    assert len(trace) == 1
    assert len(trace[0].token_ids) == 12


def test_agent_trace_generation_is_seeded() -> None:
    first = generate_trace(config("agent_tools"))
    second = generate_trace(config("agent_tools"))
    assert first == second
