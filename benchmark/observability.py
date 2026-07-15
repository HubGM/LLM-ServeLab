from __future__ import annotations

import asyncio
import gzip
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx


def parse_nvidia_smi_samples(output: str) -> list[dict[str, float | int]]:
    """Parse the fixed, headerless CSV query used by the bounded sampler."""
    samples: list[dict[str, float | int]] = []
    for line in output.splitlines():
        values = [value.strip() for value in line.split(",")]
        if len(values) != 5:
            continue
        try:
            samples.append(
                {
                    "gpu_id": int(values[0]),
                    "memory_used_mib": int(values[1]),
                    "utilization_gpu_percent": int(values[2]),
                    "power_draw_watts": float(values[3]),
                    "temperature_celsius": int(values[4]),
                }
            )
        except ValueError:
            continue
    return samples


def gateway_base_url(completions_url: str) -> str:
    parsed = urlsplit(completions_url)
    return urlunsplit((parsed.scheme, parsed.netloc, "", "", ""))


@dataclass(slots=True)
class RunObserver:
    completions_url: str
    gpu_ids: tuple[int, ...] = ()
    sample_interval_seconds: float = 1.0
    samples: list[dict[str, Any]] = field(default_factory=list)
    gateway_samples: list[dict[str, Any]] = field(default_factory=list)
    worker_snapshot: dict[str, Any] | None = None
    reset_supported: bool = False
    event_loop_lag_samples: list[float] = field(default_factory=list)
    _task: asyncio.Task[None] | None = None
    _stop: asyncio.Event = field(default_factory=asyncio.Event)

    async def start(self) -> None:
        base = gateway_base_url(self.completions_url)
        async with httpx.AsyncClient(timeout=2.0) as client:
            try:
                response = await client.post(f"{base}/_servelab/benchmark/reset")
                self.reset_supported = response.is_success and bool(response.json().get("reset"))
            except (httpx.HTTPError, ValueError):
                self.reset_supported = False
        self._task = asyncio.create_task(self._sample_loop())

    async def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._task is not None:
            await self._task
        base = gateway_base_url(self.completions_url)
        async with httpx.AsyncClient(timeout=2.0) as client:
            try:
                response = await client.get(f"{base}/_servelab/benchmark/workers")
                if response.is_success:
                    self.worker_snapshot = response.json()
            except (httpx.HTTPError, ValueError):
                pass
        return {
            "reset_supported": self.reset_supported,
            "gpu_sample_count": len(self.samples),
            "gateway_sample_count": len(self.gateway_samples),
            "workers": self.worker_snapshot or {"workers": []},
            "event_loop_lag": _distribution(self.event_loop_lag_samples),
        }

    async def _sample_loop(self) -> None:
        loop = asyncio.get_running_loop()
        expected = loop.time()
        while not self._stop.is_set():
            now = loop.time()
            self.event_loop_lag_samples.append(max(0.0, now - expected))
            timestamp = time.time()
            for sample in await self._gpu_samples():
                if not self.gpu_ids or sample["gpu_id"] in self.gpu_ids:
                    self.samples.append({"timestamp_unix": timestamp, **sample})
            await self._gateway_sample(timestamp)
            try:
                expected += self.sample_interval_seconds
                timeout = max(0.0, expected - loop.time())
                await asyncio.wait_for(self._stop.wait(), timeout=timeout)
            except asyncio.TimeoutError:
                pass

    async def _gpu_samples(self) -> list[dict[str, float | int]]:
        try:
            process = await asyncio.create_subprocess_exec(
                "nvidia-smi",
                "--query-gpu=index,memory.used,utilization.gpu,power.draw,temperature.gpu",
                "--format=csv,noheader,nounits",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
            output, _ = await asyncio.wait_for(process.communicate(), timeout=3.0)
        except (OSError, asyncio.TimeoutError):
            return []
        return parse_nvidia_smi_samples(output.decode("utf-8", errors="replace"))

    async def _gateway_sample(self, timestamp: float) -> None:
        base = gateway_base_url(self.completions_url)
        async with httpx.AsyncClient(timeout=1.0) as client:
            try:
                response = await client.get(f"{base}/_servelab/benchmark/process")
                if response.is_success:
                    self.gateway_samples.append({"timestamp_unix": timestamp, **response.json()})
            except (httpx.HTTPError, ValueError):
                pass


def write_observation_samples(path: Path, payload: dict[str, Any]) -> None:
    with gzip.open(path, "xt", encoding="utf-8") as handle:
        json.dump(payload, handle, sort_keys=True)


def _distribution(values: list[float]) -> dict[str, float | int | None]:
    finite = sorted(value for value in values if math.isfinite(value))
    return {
        "unit": "seconds",
        "count": len(finite),
        "mean": sum(finite) / len(finite) if finite else None,
        "max": max(finite) if finite else None,
        "p50": _percentile(finite, 50),
        "p95": _percentile(finite, 95),
        "p99": _percentile(finite, 99),
    }


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    position = (len(values) - 1) * percentile / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return values[lower]
    fraction = position - lower
    return values[lower] + (values[upper] - values[lower]) * fraction
