from __future__ import annotations

import pytest

from benchmark.repeated_stats import (
    bootstrap_ci95,
    coefficient_of_variation,
    describe,
    deterministic_path_order,
)


def test_describe_reports_sample_statistics_and_deterministic_ci() -> None:
    summary = describe([1.0, 2.0, 3.0], seed=7)
    assert summary["median"] == 2.0
    assert summary["mean"] == 2.0
    assert summary["stddev"] == 1.0
    assert summary["bootstrap_mean_ci95_low"] <= 2.0
    assert summary["bootstrap_mean_ci95_high"] >= 2.0
    assert bootstrap_ci95([4.0, 4.0, 4.0]) == (4.0, 4.0)


def test_load_imbalance_cv() -> None:
    assert coefficient_of_variation([100.0, 100.0]) == 0.0
    assert coefficient_of_variation([75.0, 125.0]) == pytest.approx(0.25)
    assert coefficient_of_variation([]) is None


def test_path_order_is_repeatable_and_seeded() -> None:
    paths = ["direct", "gateway", "round-robin", "least-active"]
    first = deterministic_path_order(paths, repeat_seed=3202, load_rps=12)
    assert first == deterministic_path_order(paths, repeat_seed=3202, load_rps=12)
    assert sorted(first) == sorted(paths)
    assert first != deterministic_path_order(paths, repeat_seed=3203, load_rps=12)
