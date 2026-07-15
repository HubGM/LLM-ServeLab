from __future__ import annotations

import pytest

from benchmark.metrics import percentile, summarize_records
from benchmark.records import RequestRecord
from benchmark.slo import SLOConfig, evaluate_slo


def make_stream_record(
    *,
    output_tokens: int = 3,
    first: float = 1.2,
    end: float = 1.6,
    status: int = 200,
) -> RequestRecord:
    record = RequestRecord(
        request_id="r1",
        workload="synthetic",
        mode="closed_loop",
        stream=True,
        scheduled_time=0.9,
        actual_send_time=1.0,
        response_header_time=1.1,
        first_token_time=first,
        end_time=end,
        token_timestamps=[first, 1.35, end],
        done_event_time=end,
        http_status=status,
        input_tokens=8,
        expected_output_tokens=output_tokens,
        actual_output_tokens=output_tokens,
        response_completed=True,
    )
    record.finalize()
    return record


def test_ttft_tpot_and_itl_calculation() -> None:
    record = make_stream_record()
    assert record.ttft == pytest.approx(0.2)
    assert record.tpot == pytest.approx(0.2)
    assert record.e2e == pytest.approx(0.6)
    assert record._itl_values == pytest.approx([0.15, 0.25])


def test_non_stream_does_not_invent_ttft_or_tpot() -> None:
    record = RequestRecord(
        request_id="r",
        workload="synthetic",
        mode="closed_loop",
        stream=False,
        scheduled_time=0.0,
        actual_send_time=1.0,
        first_token_time=1.1,
        end_time=2.0,
        http_status=200,
        actual_output_tokens=8,
        response_completed=True,
    )
    record.finalize()
    assert record.ttft is None
    assert record.tpot is None
    assert record._itl_values == []


def test_percentile_uses_linear_interpolation() -> None:
    assert percentile([], 50) is None
    assert percentile([1.0], 99) == 1.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 50) == 2.5


def test_goodput_and_multiple_slo_violations() -> None:
    good = make_stream_record(first=1.05, end=1.2)
    bad = make_stream_record(first=1.3, end=2.0)
    config = SLOConfig(ttft_seconds=0.1, tpot_seconds=0.2, e2e_seconds=0.5)
    assert evaluate_slo(good, config).good
    evaluation = evaluate_slo(bad, config)
    assert not evaluation.good
    assert len(evaluation.violations) >= 2
    summary = summarize_records(
        [good, bad], duration_seconds=2.0, slo_config=config
    )
    assert summary["slo"]["good_requests"] == 1
    assert summary["slo"]["goodput_rps"] == 0.5
    assert summary["slo"]["multiple_violations"] == 1


def test_non_stream_slo_is_unevaluable_not_passing() -> None:
    record = RequestRecord(
        request_id="r",
        workload="synthetic",
        mode="closed_loop",
        stream=False,
        scheduled_time=0.0,
        actual_send_time=0.0,
        end_time=1.0,
            http_status=200,
            actual_output_tokens=2,
            response_completed=True,
        )
    record.finalize()
    evaluation = evaluate_slo(record, SLOConfig(ttft_seconds=0.1))
    assert not evaluation.good
    assert evaluation.unevaluable == ("ttft",)


def test_empty_result_summary_uses_null_rates_and_latencies() -> None:
    summary = summarize_records([], duration_seconds=None)
    assert summary["traffic"]["offered_requests"] == 0
    assert summary["traffic"]["offered_rps"] is None
    assert summary["latency"]["ttft"]["p99"] is None
    assert summary["reliability"]["success_rate"] is None


def test_worker_summary_uses_response_worker_attribution() -> None:
    first = make_stream_record(output_tokens=4)
    first.worker_id = "sglang-a"
    second = make_stream_record(output_tokens=2)
    second.worker_id = "sglang-b"
    summary = summarize_records([first, second], duration_seconds=1.0)
    assert summary["workers"]["sglang-a"]["request_count"] == 1
    assert summary["workers"]["sglang-a"]["completed_output_tokens"] == 4
    assert summary["workers"]["sglang-a"]["ttft"]["count"] == 1
    assert summary["workers"]["sglang-b"]["completed_input_tokens"] == 8
