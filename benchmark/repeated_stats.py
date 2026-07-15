from __future__ import annotations

import random
import statistics
from collections.abc import Callable, Sequence


def bootstrap_ci95(
    values: Sequence[float],
    *,
    statistic: Callable[[Sequence[float]], float] = statistics.mean,
    samples: int = 10_000,
    seed: int = 0,
) -> tuple[float, float]:
    if not values:
        raise ValueError("values must not be empty")
    if samples <= 0:
        raise ValueError("samples must be positive")
    rng = random.Random(seed)
    population = tuple(float(value) for value in values)
    estimates = sorted(
        statistic([rng.choice(population) for _ in population])
        for _ in range(samples)
    )
    return (
        _percentile(estimates, 2.5),
        _percentile(estimates, 97.5),
    )


def describe(values: Sequence[float], *, seed: int = 0) -> dict[str, float | int]:
    if not values:
        raise ValueError("values must not be empty")
    finite = [float(value) for value in values]
    lower, upper = bootstrap_ci95(finite, seed=seed)
    return {
        "count": len(finite),
        "median": statistics.median(finite),
        "mean": statistics.mean(finite),
        "stddev": statistics.stdev(finite) if len(finite) > 1 else 0.0,
        "min": min(finite),
        "max": max(finite),
        "bootstrap_mean_ci95_low": lower,
        "bootstrap_mean_ci95_high": upper,
    }


def coefficient_of_variation(values: Sequence[float]) -> float | None:
    if not values:
        return None
    mean = statistics.mean(values)
    if mean == 0:
        return None
    return statistics.pstdev(values) / mean


def deterministic_path_order(
    paths: Sequence[str], *, repeat_seed: int, load_rps: int
) -> list[str]:
    shuffled = list(paths)
    random.Random(repeat_seed * 1009 + load_rps * 9176).shuffle(shuffled)
    return shuffled


def _percentile(values: Sequence[float], percentile: float) -> float:
    position = (len(values) - 1) * percentile / 100.0
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    fraction = position - lower
    return values[lower] + (values[upper] - values[lower]) * fraction
