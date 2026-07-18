from __future__ import annotations

import json

import pytest

from benchmark.g1 import (
    atomic_write_json,
    build_no_shared_summary,
    checkpoint_point,
    fit_kv_cost_model,
    load_run_state,
    recover_interrupted_points,
    should_run_point,
    summarize_profiles,
)
from scripts.run_kv_cost_calibration_4co import (
    point_matrix,
    resolve_cached_tokens,
    validate_cache_state,
)


def test_atomic_checkpoint_and_resume_state(tmp_path) -> None:
    path = tmp_path / "state.json"
    state = load_run_state(path, schema_version="test-v1")
    checkpoint_point(state, path, "point-a", "RUNNING", seed=7)
    loaded = load_run_state(path, schema_version="test-v1")
    assert loaded["points"]["point-a"]["attempt"] == 1
    assert recover_interrupted_points(loaded) == 1
    atomic_write_json(path, loaded)
    assert json.loads(path.read_text())["points"]["point-a"]["status"] == "PARTIAL"
    assert should_run_point(
        loaded["points"]["point-a"],
        resume=True,
        skip_completed=True,
        rerun_failed=True,
    )


def test_completed_point_is_never_overwritten(tmp_path) -> None:
    path = tmp_path / "state.json"
    state = load_run_state(path, schema_version="test-v1")
    checkpoint_point(state, path, "point-a", "COMPLETED", validity="VALID")
    assert not should_run_point(
        state["points"]["point-a"],
        resume=True,
        skip_completed=True,
        rerun_failed=True,
    )
    with pytest.raises(ValueError):
        checkpoint_point(state, path, "point-a", "RUNNING")


def test_calibration_matrix_has_all_162_core_samples() -> None:
    config = {
        "phase_a": {
            "input_lengths": [64, 256, 1024],
            "output_lengths": [32],
        },
        "phase_b": {
            "combinations": [
                [64, 16],
                [64, 64],
                [128, 16],
                [128, 32],
                [128, 64],
                [256, 16],
                [256, 64],
                [512, 16],
                [512, 32],
                [512, 64],
                [1024, 16],
                [1024, 64],
                [2048, 16],
                [2048, 32],
                [2048, 64],
            ]
        },
        "cache_states": [
            "cold",
            "fully_cached_prefix",
            "partially_cached_prefix",
        ],
        "repeats": 3,
    }
    points = point_matrix(config, "all")
    assert len(points) == 162
    assert len(
        {
            (
                point["phase"],
                point["input_len"],
                point["output_len"],
                point["cache_state"],
                point["repeat"],
            )
            for point in points
        }
    ) == 162


def test_cold_missing_cache_report_is_zero_only_after_verified_flush() -> None:
    cached, source = resolve_cached_tokens(
        "cold",
        None,
        cache_clear_verified=True,
    )
    assert cached == 0
    assert source == "verified_zero_after_flush"
    assert validate_cache_state(
        "cold",
        prompt_tokens=66,
        cached_tokens=cached,
        block_size=16,
    ) == ("VALID", None)

    cached, source = resolve_cached_tokens(
        "cold",
        None,
        cache_clear_verified=False,
    )
    assert cached is None
    assert source == "unavailable"


def test_non_cold_cache_report_cannot_be_inferred_from_flush() -> None:
    for cache_state in ("fully_cached_prefix", "partially_cached_prefix"):
        cached, source = resolve_cached_tokens(
            cache_state,
            None,
            cache_clear_verified=True,
        )
        assert cached is None
        assert source == "unavailable"


def test_linear_cost_model_reports_units_and_error() -> None:
    samples = []
    for cache_state, cached in (
        ("cold", 0),
        ("fully_cached_prefix", 192),
        ("partially_cached_prefix", 96),
    ):
        for prompt in (64, 256, 1024):
            cached_tokens = min(cached, prompt)
            uncached = prompt - cached_tokens
            samples.append(
                {
                    "status": "VALID",
                    "cache_state": cache_state,
                    "prompt_tokens": prompt,
                    "uncached_tokens": uncached,
                    "ttft_seconds": 0.01 + uncached * 0.0002,
                }
            )
    model = fit_kv_cost_model(
        samples,
        metadata={
            "calibration_timestamp": "2026-07-18T00:00:00Z",
            "image_id": "sha256:test",
            "model_fingerprint": "model",
            "tokenizer_fingerprint": "tokenizer",
            "sglang_version": "test",
            "runtime_block_size": 16,
        },
    )
    assert model["schema_version"] == "servelab-kv-cost-model-v1"
    assert model["train_sample_count"] == 9
    assert model["fit"]["mae_ms"] == pytest.approx(0.0)
    assert model["fit"]["ms_per_uncached_token"] == pytest.approx(0.2)
    assert model["valid_input_range"]["uncached_tokens"] == [0, 1024]


def test_profile_summary_has_fixed_stage_percentiles() -> None:
    profile = summarize_profiles(
        [
            {
                "reason": "zero_first_block_match",
                "tokenization_us": 10.0,
                "cost_model_us": 0.0,
                "total_router_us": 20.0,
                "tokenizer_cache_hit": False,
            },
            {
                "reason": "zero_first_block_match",
                "tokenization_us": 12.0,
                "cost_model_us": 0.0,
                "total_router_us": 24.0,
                "tokenizer_cache_hit": True,
            },
        ]
    )
    assert profile["sample_count"] == 2
    assert profile["stages"]["tokenization_us"]["p95"] == pytest.approx(11.9)
    assert profile["stages"]["cost_model_us"]["p95"] == 0.0
    assert profile["tokenizer_cache_hit_rate"] == 0.5


def _run(policy: str, load: int, repeat: int) -> dict:
    return {
        "status": "COMPLETED",
        "validity": {"status": "VALID"},
        "policy": policy,
        "offered_rps": load,
        "repeat": repeat,
        "metrics": {
            "completed_rps": float(load),
            "goodput_rps": float(load),
            "slo_attainment": 1.0,
            "ttft_p50": 0.08,
            "ttft_p95": 0.10,
            "ttft_p99": 0.11,
            "tpot_p50": 0.02,
            "tpot_p95": 0.03,
            "tpot_p99": 0.04,
            "e2e_p50": 0.8,
            "e2e_p95": 1.0,
            "e2e_p99": 1.1,
            "router_p50": 0.0001,
            "router_p95": 0.0002,
            "router_p99": 0.0003,
        },
        "false_prefix_matches": 0,
        "stale_active_lookups": 0,
        "stale_fallbacks": 0,
        "event_error_count": 0,
        "router_profile": {
            "sample_count": 2,
            "stages": {"cost_model_us": {"p95": 0.0}},
        },
    }


def test_no_shared_gate_passes_paired_three_repeats() -> None:
    runs = [
        _run(policy, load, repeat)
        for load in (12, 20)
        for repeat in (1, 2, 3)
        for policy in ("least_active", "prefix_affinity", "load_and_prefix")
    ]
    summary = build_no_shared_summary(runs)
    assert summary["valid_runs"] == 18
    assert summary["gates"]["prefix_affinity"]["status"] == "PASS"
    assert summary["gates"]["load_and_prefix"]["status"] == "PASS"
    assert summary["allow_g2"] is True


def test_no_shared_gate_rejects_goodput_and_false_match() -> None:
    runs = [
        _run(policy, load, repeat)
        for load in (12, 20)
        for repeat in (1, 2, 3)
        for policy in ("least_active", "prefix_affinity", "load_and_prefix")
    ]
    for run in runs:
        if run["policy"] == "prefix_affinity":
            run["metrics"]["goodput_rps"] *= 0.9
            run["false_prefix_matches"] = 1
    gate = build_no_shared_summary(runs)["gates"]["prefix_affinity"]
    assert gate["status"] == "FAIL"
    assert any("goodput_regression" in item for item in gate["failures"])
    assert any("false_prefix_match" in item for item in gate["failures"])
