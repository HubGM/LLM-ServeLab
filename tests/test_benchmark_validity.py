from benchmark.validity import evaluate_validity


def test_validity_rejects_impossible_count_ordering() -> None:
    summary = {
        "traffic": {"sent_requests": 1, "completed_requests": 2, "successful_requests": 2, "completed_rps": 1.0},
        "reliability": {"drain_timeout_requests": 0},
        "slo": {"good_requests": 2},
        "latency": {"e2e": {"mean": 1.0}},
    }
    validity = evaluate_validity(summary)
    assert validity["status"] == "INVALID"
    assert "request_count_ordering" in validity["issues"]


def test_validity_marks_littles_law_difference_as_warning() -> None:
    summary = {
        "traffic": {"sent_requests": 10, "completed_requests": 10, "successful_requests": 10, "completed_rps": 10.0},
        "reliability": {"drain_timeout_requests": 0},
        "slo": {"good_requests": 10},
        "latency": {"e2e": {"mean": 2.0}},
    }
    validity = evaluate_validity(summary, closed_loop_concurrency=4)
    assert validity["status"] == "WARNING"
    assert "METRIC_INCONSISTENCY_WARNING" in validity["warnings"]
