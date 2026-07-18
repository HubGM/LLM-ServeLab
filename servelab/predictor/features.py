from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Protocol

from servelab.predictor.security import normalize_safe_class
from servelab.predictor.types import RequestFeatures, WorkerFeatures
from servelab.workers.registry import WorkerRegistry
from servelab.workers.state import WorkerState


INPUT_TOKENS_HEADER = "x-servelab-input-tokens"
OUTPUT_TOKENS_HEADER = "x-servelab-expected-output-tokens"
WORKLOAD_CLASS_HEADER = "x-servelab-workload-class"


def _bounded_nonnegative_int(value: str | int | None, *, maximum: int) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        parsed = int(value) if value is not None else None
    except (TypeError, ValueError):
        return None
    if parsed is None or parsed < 0 or parsed > maximum:
        return None
    return parsed


class RequestFeatureBuilder:
    """Build request features once from an existing trusted token-count context."""

    def __init__(self, *, max_input_tokens: int = 1_000_000) -> None:
        if max_input_tokens <= 0:
            raise ValueError("max_input_tokens must be positive")
        self.max_input_tokens = max_input_tokens
        self.build_count = 0

    def from_headers(
        self,
        headers: Mapping[str, str],
        payload: Mapping[str, object],
        *,
        exact_matched_prefix_tokens: int = 0,
        prefix_features_healthy: bool = False,
        now: float | None = None,
    ) -> RequestFeatures:
        input_tokens = _bounded_nonnegative_int(
            headers.get(INPUT_TOKENS_HEADER), maximum=self.max_input_tokens
        )
        requested_output_tokens = _bounded_nonnegative_int(
            headers.get(OUTPUT_TOKENS_HEADER), maximum=self.max_input_tokens
        )
        payload_output = _bounded_nonnegative_int(
            payload.get("max_tokens"), maximum=self.max_input_tokens
        )
        if requested_output_tokens is None:
            requested_output_tokens = payload_output
        context_available = input_tokens is not None and requested_output_tokens is not None
        return self.build(
            input_tokens=input_tokens or 0,
            requested_output_tokens=requested_output_tokens or 0,
            stream=bool(payload.get("stream", False)),
            exact_matched_prefix_tokens=(
                exact_matched_prefix_tokens if input_tokens is not None else 0
            ),
            workload_class=headers.get(WORKLOAD_CLASS_HEADER),
            prefix_features_healthy=prefix_features_healthy and context_available,
            request_context_available=context_available,
            now=now,
        )

    def build(
        self,
        *,
        input_tokens: int,
        requested_output_tokens: int,
        stream: bool,
        exact_matched_prefix_tokens: int = 0,
        workload_class: str | None = None,
        prefix_features_healthy: bool = False,
        request_context_available: bool = True,
        now: float | None = None,
    ) -> RequestFeatures:
        self.build_count += 1
        if input_tokens < 0 or requested_output_tokens < 0:
            raise ValueError("token counts must be non-negative")
        matched = min(max(0, exact_matched_prefix_tokens), input_tokens)
        normalized_workload = normalize_safe_class(workload_class)
        return RequestFeatures(
            input_tokens=input_tokens,
            requested_output_tokens=requested_output_tokens,
            stream=stream,
            exact_matched_prefix_tokens=matched,
            uncached_input_tokens=input_tokens - matched,
            workload_class=normalized_workload,
            arrival_timestamp_monotonic=time.monotonic() if now is None else now,
            safe_request_class=_safe_request_class(
                input_tokens, requested_output_tokens, stream
            ),
            prefix_features_healthy=prefix_features_healthy,
            request_context_available=request_context_available,
        )


def _safe_request_class(input_tokens: int, output_tokens: int, stream: bool) -> str:
    input_class = _token_bucket(input_tokens, (128, 512, 2048))
    output_class = _token_bucket(output_tokens, (32, 128, 512))
    mode = "s" if stream else "n"
    return f"i{input_class}_o{output_class}_{mode}"


def _token_bucket(value: int, bounds: tuple[int, ...]) -> str:
    for bound in bounds:
        if value <= bound:
            return str(bound)
    return "large"


@dataclass(frozen=True, slots=True)
class GPUSample:
    utilization_ratio: float | None
    memory_utilization_ratio: float | None
    timestamp_monotonic: float


class GPUSampleProvider(Protocol):
    async def sample(self, gpu_ids: tuple[int, ...]) -> Mapping[int, GPUSample]:
        ...


class NvidiaSMISampleProvider:
    """Asynchronous host sampling; never invoked by an individual request."""

    async def sample(self, gpu_ids: tuple[int, ...]) -> Mapping[int, GPUSample]:
        if not gpu_ids:
            return {}
        process = await asyncio.create_subprocess_exec(
            "nvidia-smi",
            "--query-gpu=index,utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            stdout, _ = await asyncio.wait_for(
                process.communicate(), timeout=2.0
            )
        except asyncio.TimeoutError:
            process.kill()
            await process.wait()
            raise
        if process.returncode != 0:
            return {}
        wanted = set(gpu_ids)
        now = time.monotonic()
        result: dict[int, GPUSample] = {}
        for line in stdout.decode("utf-8", errors="replace").splitlines():
            fields = [field.strip() for field in line.split(",")]
            if len(fields) != 4:
                continue
            try:
                gpu_id = int(fields[0])
                utilization = float(fields[1]) / 100.0
                used = float(fields[2])
                total = float(fields[3])
            except ValueError:
                continue
            if gpu_id in wanted:
                result[gpu_id] = GPUSample(
                    utilization_ratio=min(1.0, max(0.0, utilization)),
                    memory_utilization_ratio=(
                        min(1.0, max(0.0, used / total)) if total > 0 else None
                    ),
                    timestamp_monotonic=now,
                )
        return result


@dataclass(slots=True)
class _WorkerHistory:
    timestamp: float
    completed_requests: int
    input_tokens: int
    output_tokens: int
    failed_requests: int
    timeout_requests: int
    completed_rps: float | None = None
    prefill_tps: float | None = None
    decode_tps: float | None = None
    ttft_ewma_ms: float | None = None
    tpot_ewma_ms: float | None = None
    e2e_ewma_ms: float | None = None


class WorkerFeatureStore:
    """Background-refreshed immutable Worker feature directory."""

    def __init__(
        self,
        registry: WorkerRegistry,
        *,
        refresh_interval_seconds: float = 0.25,
        gpu_sample_interval_seconds: float = 1.0,
        gpu_provider: GPUSampleProvider | None = None,
    ) -> None:
        if refresh_interval_seconds <= 0 or gpu_sample_interval_seconds <= 0:
            raise ValueError("feature refresh intervals must be positive")
        self.registry = registry
        self.refresh_interval_seconds = refresh_interval_seconds
        self.gpu_sample_interval_seconds = gpu_sample_interval_seconds
        self.gpu_provider = gpu_provider
        self._directory: Mapping[str, WorkerFeatures] = MappingProxyType({})
        self._history: dict[str, _WorkerHistory] = {}
        self._gpu_samples: Mapping[int, GPUSample] = MappingProxyType({})
        self._task: asyncio.Task[None] | None = None
        self._stopping = asyncio.Event()
        self._last_gpu_sample = 0.0

    @property
    def snapshot(self) -> Mapping[str, WorkerFeatures]:
        return self._directory

    async def start(self) -> None:
        if self._task is not None:
            return
        self._stopping.clear()
        await self.refresh_once()
        self._task = asyncio.create_task(
            self._refresh_loop(), name="predictor-worker-feature-refresh"
        )

    async def stop(self) -> None:
        if self._task is None:
            return
        self._stopping.set()
        await self._task
        self._task = None

    async def refresh_once(self) -> None:
        states = await self.registry.snapshots()
        now = time.monotonic()
        gpu_ids = tuple(
            sorted({state.gpu_id for state in states if state.gpu_id is not None})
        )
        if (
            self.gpu_provider is not None
            and now - self._last_gpu_sample >= self.gpu_sample_interval_seconds
        ):
            try:
                sampled = await self.gpu_provider.sample(gpu_ids)
                self._gpu_samples = MappingProxyType(dict(sampled))
            except (OSError, TimeoutError, asyncio.TimeoutError):
                pass
            self._last_gpu_sample = now
        directory = {
            state.worker_id: self._from_state(state, now=now) for state in states
        }
        self._directory = MappingProxyType(directory)

    def read(
        self, worker_id: str, *, fallback_state: WorkerState | None = None
    ) -> WorkerFeatures | None:
        feature = self._directory.get(worker_id)
        if feature is not None:
            age_ms = max(
                0.0,
                (time.monotonic() - feature.feature_timestamp_monotonic) * 1_000.0,
            )
            if math.isclose(age_ms, feature.feature_age_ms, abs_tol=0.05):
                return feature
            return WorkerFeatures(
                **{
                    field: getattr(feature, field)
                    for field in feature.__dataclass_fields__
                    if field != "feature_age_ms"
                },
                feature_age_ms=age_ms,
            )
        if fallback_state is None:
            return None
        return self._from_state(fallback_state, now=time.monotonic())

    def read_candidates(
        self, candidates: Sequence[WorkerState]
    ) -> tuple[WorkerFeatures, ...]:
        result = []
        for state in candidates:
            feature = self.read(state.worker_id, fallback_state=state)
            if feature is not None:
                result.append(feature)
        return tuple(result)

    def record_completion(
        self,
        worker_id: str,
        *,
        ttft_ms: float,
        e2e_ms: float,
        output_tokens: int,
    ) -> None:
        history = self._history.get(worker_id)
        if history is None:
            return
        history.ttft_ewma_ms = _ewma(history.ttft_ewma_ms, ttft_ms)
        history.e2e_ewma_ms = _ewma(history.e2e_ewma_ms, e2e_ms)
        if output_tokens > 1 and e2e_ms >= ttft_ms:
            history.tpot_ewma_ms = _ewma(
                history.tpot_ewma_ms,
                (e2e_ms - ttft_ms) / (output_tokens - 1),
            )

    async def _refresh_loop(self) -> None:
        while not self._stopping.is_set():
            try:
                await asyncio.wait_for(
                    self._stopping.wait(), timeout=self.refresh_interval_seconds
                )
            except asyncio.TimeoutError:
                try:
                    await self.refresh_once()
                except Exception:
                    continue

    def _from_state(self, state: WorkerState, *, now: float) -> WorkerFeatures:
        previous = self._history.get(state.worker_id)
        elapsed = now - previous.timestamp if previous is not None else 0.0
        if previous is None:
            history = _WorkerHistory(
                timestamp=now,
                completed_requests=state.completed_requests,
                input_tokens=state.completed_input_tokens,
                output_tokens=state.completed_output_tokens,
                failed_requests=state.failed_requests,
                timeout_requests=state.upstream_timeout_count,
                e2e_ewma_ms=(
                    state.recent_latency_ewma * 1_000.0
                    if state.recent_latency_ewma is not None
                    else None
                ),
            )
        else:
            history = previous
            if elapsed > 0:
                history.completed_rps = max(
                    0.0, state.completed_requests - history.completed_requests
                ) / elapsed
                history.prefill_tps = max(
                    0.0, state.completed_input_tokens - history.input_tokens
                ) / elapsed
                history.decode_tps = max(
                    0.0, state.completed_output_tokens - history.output_tokens
                ) / elapsed
            history.timestamp = now
            history.completed_requests = state.completed_requests
            history.input_tokens = state.completed_input_tokens
            history.output_tokens = state.completed_output_tokens
            history.failed_requests = state.failed_requests
            history.timeout_requests = state.upstream_timeout_count
            if state.recent_latency_ewma is not None:
                history.e2e_ewma_ms = state.recent_latency_ewma * 1_000.0
        self._history[state.worker_id] = history
        total = state.completed_requests + state.failed_requests
        gpu = self._gpu_samples.get(state.gpu_id) if state.gpu_id is not None else None
        return WorkerFeatures(
            worker_id=state.worker_id,
            active_requests=state.active_requests,
            average_active_requests_recent=state.average_active_requests,
            waiting_requests=None,
            recent_completed_rps=history.completed_rps,
            recent_prefill_tokens_per_second=history.prefill_tps,
            recent_decode_tokens_per_second=history.decode_tps,
            recent_ttft_ewma_ms=history.ttft_ewma_ms,
            recent_tpot_ewma_ms=history.tpot_ewma_ms,
            recent_e2e_ewma_ms=history.e2e_ewma_ms,
            recent_error_rate=(state.failed_requests / total if total else 0.0),
            recent_timeout_rate=(
                state.upstream_timeout_count / total if total else 0.0
            ),
            circuit_state=state.circuit_state.value,
            event_source_health=None,
            exact_prefix_confidence=0.0,
            gpu_utilization_ratio=gpu.utilization_ratio if gpu else None,
            gpu_memory_utilization_ratio=(
                gpu.memory_utilization_ratio if gpu else None
            ),
            feature_timestamp_monotonic=now,
            feature_age_ms=0.0,
        )


def _ewma(current: float | None, value: float, alpha: float = 0.2) -> float:
    return value if current is None else alpha * value + (1.0 - alpha) * current
