from __future__ import annotations

from pathlib import Path

import pytest

from benchmark.tokenizer import DummyTokenizer
from benchmark.workloads import (
    WorkloadConfig,
    build_workload_generator,
    load_jsonl_trace,
)


FIXTURES = Path(__file__).parent / "fixtures"


def test_dummy_tokenizer_counts_tokens_not_characters() -> None:
    tokenizer = DummyTokenizer()
    assert tokenizer.count_text("alpha beta gamma") == 3
    assert tokenizer.count_text("alphabetagamma") == 1
    assert tokenizer.is_dummy


def test_seeded_synthetic_workload_is_reproducible() -> None:
    config = WorkloadConfig(
        workload="synthetic",
        input_len=32,
        output_len=8,
        input_len_distribution="normal",
        output_len_distribution="uniform",
        seed=7,
    )
    first = build_workload_generator(config, DummyTokenizer()).next_item(0)
    second = build_workload_generator(config, DummyTokenizer()).next_item(0)
    assert first.messages == second.messages
    assert first.input_tokens == second.input_tokens
    assert first.expected_output_tokens == second.expected_output_tokens


def test_repeat_seed_changes_trace_without_changing_fixed_lengths() -> None:
    first = build_workload_generator(
        WorkloadConfig(workload="synthetic", input_len=32, output_len=8, seed=3202),
        DummyTokenizer(),
    ).next_item(0)
    second = build_workload_generator(
        WorkloadConfig(workload="synthetic", input_len=32, output_len=8, seed=3203),
        DummyTokenizer(),
    ).next_item(0)
    assert first.prompt_hash != second.prompt_hash
    assert first.input_tokens == second.input_tokens == 32
    assert first.expected_output_tokens == second.expected_output_tokens == 8
    assert first.request_index == second.request_index == 0


def test_no_shared_prefix_uses_distinct_request_leading_content() -> None:
    config = WorkloadConfig(
        workload="no_shared_prefix",
        input_len=64,
        output_len=8,
        seed=99,
    )
    generator = build_workload_generator(config, DummyTokenizer())
    first = generator.next_item(0)
    second = generator.next_item(1)
    first_words = first.messages[0]["content"].split()
    second_words = second.messages[0]["content"].split()
    assert first_words[0] != second_words[0]
    assert set(first_words).isdisjoint(second_words)


def test_shared_prefix_records_prefix_identity_and_length() -> None:
    config = WorkloadConfig(
        workload="shared_prefix",
        input_len=32,
        output_len=8,
        shared_prefix_len=12,
        prefix_groups=2,
        seed=3,
    )
    generator = build_workload_generator(config, DummyTokenizer())
    first = generator.next_item(0)
    same_group = generator.next_item(2)
    assert first.shared_prefix_id == same_group.shared_prefix_id
    assert first.expected_shared_prefix_tokens == 12
    assert first.messages[0]["role"] == "system"


def test_mixed_workload_has_fixed_50_30_20_token_profiles() -> None:
    generator = build_workload_generator(
        WorkloadConfig(workload="mixed", seed=3), DummyTokenizer()
    )
    items = [generator.next_item(index) for index in range(10)]
    assert [item.workload for item in items].count("mixed:short") == 5
    assert [item.workload for item in items].count("mixed:medium") == 3
    assert [item.workload for item in items].count("mixed:long") == 2
    assert [item.expected_output_tokens for item in items] == [24] * 5 + [48] * 3 + [64] * 2


def test_multi_turn_inherits_history() -> None:
    config = WorkloadConfig(
        workload="multi_turn",
        input_len=32,
        output_len=4,
        prefix_groups=1,
        seed=2,
    )
    generator = build_workload_generator(config, DummyTokenizer())
    first = generator.next_item(0)
    second = generator.next_item(1)
    assert first.session_id == second.session_id == "session-0"
    assert first.turn_id == 0
    assert second.turn_id == 1
    assert any(message["role"] == "assistant" for message in second.messages)


def test_jsonl_trace_validation_and_loading() -> None:
    items = load_jsonl_trace(
        FIXTURES / "benchmark_trace.jsonl", DummyTokenizer()
    )
    assert len(items) == 1
    assert items[0].expected_output_tokens == 8
    assert items[0].shared_prefix_id == "group-a"

    with pytest.raises(ValueError, match="messages must be a non-empty list"):
        load_jsonl_trace(
            FIXTURES / "benchmark_trace_invalid.jsonl", DummyTokenizer()
        )
