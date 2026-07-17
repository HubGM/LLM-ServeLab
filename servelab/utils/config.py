from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ServerConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "info"


@dataclass(frozen=True)
class SchedulerConfig:
    type: str = "fcfs"
    max_batch_size: int = 4


@dataclass(frozen=True)
class BackendConfig:
    type: str = "mock"
    mock_token_delay_ms: int = 20
    worker_config: str | None = None
    worker_config_path: str | None = None


@dataclass(frozen=True)
class WorkerConfig:
    worker_id: str
    backend: str
    base_url: str
    model: str
    timeout_seconds: float = 120.0
    health_interval_seconds: float = 5.0
    gpu_id: int | None = None
    kv_event_endpoint: str | None = None
    kv_event_topic: str = "kv-events"


@dataclass(frozen=True)
class HealthCheckConfig:
    interval_seconds: float = 2.0
    timeout_seconds: float = 1.0
    failure_threshold: int = 3
    recovery_threshold: int = 2


@dataclass(frozen=True)
class WorkerFleetConfig:
    workers: tuple[WorkerConfig, ...]
    health: HealthCheckConfig = HealthCheckConfig()
    routing_policy: str = "round_robin"
    max_gateway_concurrency: int = 256


@dataclass(frozen=True)
class PrefixConfig:
    shadow_enabled: bool = False
    directory_mode: str = "approximate"
    block_size: int = 16
    block_size_source: str = "estimated"
    directory_ttl_seconds: float = 15.0
    max_blocks: int = 100_000
    shadow_timeout_ms: float = 5.0
    model_id: str = "configured-worker-model"
    live_event_enabled: bool = False
    routing_mode: str = "shadow"
    active_policy: str = "prefix_affinity"
    tokenizer_path: str | None = None
    canary_fraction: float = 0.05
    router_decision_timeout_ms: float = 10.0
    prefill_tokens_per_second: float = 1280.0
    decode_tokens_per_second: float = 34.0
    active_request_cost_seconds: float = 1.0
    queued_request_cost_seconds: float = 0.05
    canary_slo_seconds: float = 2.0
    min_matched_blocks: int = 1
    min_matched_tokens: int = 16
    min_estimated_prefill_saving_ms: float = 5.0
    tokenizer_cache_capacity: int = 512
    tokenizer_cache_ttl_seconds: float = 60.0
    directory_cleanup_interval_seconds: float = 1.0
    diagnostic_sample_rate: float = 0.01
    diagnostic_queue_capacity: int = 1024
    diagnostic_output_path: str | None = None
    cost_model_path: str | None = None


@dataclass(frozen=True)
class AppConfig:
    server: ServerConfig = ServerConfig()
    scheduler: SchedulerConfig = SchedulerConfig()
    backend: BackendConfig = BackendConfig()
    prefix: PrefixConfig = PrefixConfig()
    worker: WorkerConfig | None = None
    fleet: WorkerFleetConfig | None = None


DEFAULT_CONFIG: dict[str, Any] = {
    "server": {
        "host": ServerConfig.host,
        "port": ServerConfig.port,
        "log_level": ServerConfig.log_level,
    },
    "scheduler": {
        "type": SchedulerConfig.type,
        "max_batch_size": SchedulerConfig.max_batch_size,
    },
    "backend": {
        "type": BackendConfig.type,
        "mock_token_delay_ms": BackendConfig.mock_token_delay_ms,
        "worker_config": BackendConfig.worker_config,
        "worker_config_path": BackendConfig.worker_config_path,
    },
    "prefix": {
        "shadow_enabled": PrefixConfig.shadow_enabled,
        "directory_mode": PrefixConfig.directory_mode,
        "block_size": PrefixConfig.block_size,
        "block_size_source": PrefixConfig.block_size_source,
        "directory_ttl_seconds": PrefixConfig.directory_ttl_seconds,
        "max_blocks": PrefixConfig.max_blocks,
        "shadow_timeout_ms": PrefixConfig.shadow_timeout_ms,
        "model_id": PrefixConfig.model_id,
        "live_event_enabled": PrefixConfig.live_event_enabled,
        "routing_mode": PrefixConfig.routing_mode,
        "active_policy": PrefixConfig.active_policy,
        "tokenizer_path": PrefixConfig.tokenizer_path,
        "canary_fraction": PrefixConfig.canary_fraction,
        "router_decision_timeout_ms": PrefixConfig.router_decision_timeout_ms,
        "prefill_tokens_per_second": PrefixConfig.prefill_tokens_per_second,
        "decode_tokens_per_second": PrefixConfig.decode_tokens_per_second,
        "active_request_cost_seconds": PrefixConfig.active_request_cost_seconds,
        "queued_request_cost_seconds": PrefixConfig.queued_request_cost_seconds,
        "canary_slo_seconds": PrefixConfig.canary_slo_seconds,
        "min_matched_blocks": PrefixConfig.min_matched_blocks,
        "min_matched_tokens": PrefixConfig.min_matched_tokens,
        "min_estimated_prefill_saving_ms": (
            PrefixConfig.min_estimated_prefill_saving_ms
        ),
        "tokenizer_cache_capacity": PrefixConfig.tokenizer_cache_capacity,
        "tokenizer_cache_ttl_seconds": PrefixConfig.tokenizer_cache_ttl_seconds,
        "directory_cleanup_interval_seconds": (
            PrefixConfig.directory_cleanup_interval_seconds
        ),
        "diagnostic_sample_rate": PrefixConfig.diagnostic_sample_rate,
        "diagnostic_queue_capacity": PrefixConfig.diagnostic_queue_capacity,
        "diagnostic_output_path": PrefixConfig.diagnostic_output_path,
        "cost_model_path": PrefixConfig.cost_model_path,
    },
}


def load_config(path: str | Path | None = None) -> AppConfig:
    config_path = Path(path or os.getenv("LLM_SERVELAB_CONFIG", "configs/server.yaml"))
    data = DEFAULT_CONFIG.copy()

    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as f:
            file_data = yaml.safe_load(f) or {}
        data = _deep_merge(DEFAULT_CONFIG, file_data)

    config = config_from_dict(data)
    if config.backend.type not in {"sglang_worker", "worker_fleet"}:
        return config

    worker_path = config.backend.worker_config_path or config.backend.worker_config
    if not worker_path:
        raise ValueError(f"{config.backend.type} backend requires a worker config path")
    resolved_worker_path = _resolve_worker_path(Path(worker_path), config_path)
    if config.backend.type == "sglang_worker":
        return replace(config, worker=load_worker_config(resolved_worker_path))
    return replace(config, fleet=load_worker_fleet_config(resolved_worker_path))


def config_from_dict(data: dict[str, Any]) -> AppConfig:
    server_data = data.get("server", {})
    scheduler_data = data.get("scheduler", {})
    backend_data = data.get("backend", {})
    prefix_data = data.get("prefix", {})

    prefix_config = PrefixConfig(
        shadow_enabled=bool(prefix_data.get("shadow_enabled", False)),
        directory_mode=str(prefix_data.get("directory_mode", "approximate")).lower(),
        block_size=int(prefix_data.get("block_size", 16)),
        block_size_source=str(prefix_data.get("block_size_source", "estimated")).lower(),
        directory_ttl_seconds=float(prefix_data.get("directory_ttl_seconds", 15.0)),
        max_blocks=int(prefix_data.get("max_blocks", 100_000)),
        shadow_timeout_ms=float(prefix_data.get("shadow_timeout_ms", 5.0)),
        model_id=str(prefix_data.get("model_id", "configured-worker-model")),
        live_event_enabled=bool(prefix_data.get("live_event_enabled", False)),
        routing_mode=str(prefix_data.get("routing_mode", "shadow")).lower(),
        active_policy=str(prefix_data.get("active_policy", "prefix_affinity")).lower(),
        tokenizer_path=(
            str(prefix_data["tokenizer_path"])
            if prefix_data.get("tokenizer_path") is not None
            else None
        ),
        canary_fraction=float(prefix_data.get("canary_fraction", 0.05)),
        router_decision_timeout_ms=float(
            prefix_data.get("router_decision_timeout_ms", 10.0)
        ),
        prefill_tokens_per_second=float(
            prefix_data.get("prefill_tokens_per_second", 1280.0)
        ),
        decode_tokens_per_second=float(
            prefix_data.get("decode_tokens_per_second", 34.0)
        ),
        active_request_cost_seconds=float(
            prefix_data.get("active_request_cost_seconds", 1.0)
        ),
        queued_request_cost_seconds=float(
            prefix_data.get("queued_request_cost_seconds", 0.05)
        ),
        canary_slo_seconds=float(prefix_data.get("canary_slo_seconds", 2.0)),
        min_matched_blocks=int(prefix_data.get("min_matched_blocks", 1)),
        min_matched_tokens=int(prefix_data.get("min_matched_tokens", 16)),
        min_estimated_prefill_saving_ms=float(
            prefix_data.get("min_estimated_prefill_saving_ms", 5.0)
        ),
        tokenizer_cache_capacity=int(
            prefix_data.get("tokenizer_cache_capacity", 512)
        ),
        tokenizer_cache_ttl_seconds=float(
            prefix_data.get("tokenizer_cache_ttl_seconds", 60.0)
        ),
        directory_cleanup_interval_seconds=float(
            prefix_data.get("directory_cleanup_interval_seconds", 1.0)
        ),
        diagnostic_sample_rate=float(
            prefix_data.get("diagnostic_sample_rate", 0.01)
        ),
        diagnostic_queue_capacity=int(
            prefix_data.get("diagnostic_queue_capacity", 1024)
        ),
        diagnostic_output_path=(
            str(prefix_data["diagnostic_output_path"])
            if prefix_data.get("diagnostic_output_path") is not None
            else None
        ),
        cost_model_path=(
            str(prefix_data["cost_model_path"])
            if prefix_data.get("cost_model_path") is not None
            else None
        ),
    )
    if prefix_config.directory_mode not in {"approximate", "exact", "trace_replay"}:
        raise ValueError("prefix.directory_mode must be approximate, exact, or trace_replay")
    if prefix_config.block_size_source not in {"estimated", "backend_verified"}:
        raise ValueError("prefix.block_size_source must be estimated or backend_verified")
    if prefix_config.routing_mode not in {"shadow", "canary", "active"}:
        raise ValueError("prefix.routing_mode must be shadow, canary, or active")
    if prefix_config.active_policy not in {"prefix_affinity", "load_and_prefix"}:
        raise ValueError(
            "prefix.active_policy must be prefix_affinity or load_and_prefix"
        )
    if not 0 <= prefix_config.canary_fraction <= 1:
        raise ValueError("prefix.canary_fraction must be between zero and one")
    if not 0 <= prefix_config.diagnostic_sample_rate <= 1:
        raise ValueError(
            "prefix.diagnostic_sample_rate must be between zero and one"
        )
    if (
        prefix_config.block_size <= 0
        or prefix_config.directory_ttl_seconds <= 0
        or prefix_config.max_blocks <= 0
        or prefix_config.shadow_timeout_ms <= 0
        or prefix_config.router_decision_timeout_ms <= 0
        or prefix_config.prefill_tokens_per_second <= 0
        or prefix_config.decode_tokens_per_second <= 0
        or prefix_config.active_request_cost_seconds < 0
        or prefix_config.queued_request_cost_seconds < 0
        or prefix_config.canary_slo_seconds <= 0
        or prefix_config.min_matched_blocks <= 0
        or prefix_config.min_matched_tokens <= 0
        or prefix_config.min_estimated_prefill_saving_ms < 0
        or prefix_config.tokenizer_cache_capacity <= 0
        or prefix_config.tokenizer_cache_ttl_seconds <= 0
        or prefix_config.directory_cleanup_interval_seconds <= 0
        or prefix_config.diagnostic_queue_capacity <= 0
    ):
        raise ValueError("prefix numeric settings must be greater than zero")

    return AppConfig(
        server=ServerConfig(
            host=str(server_data.get("host", ServerConfig.host)),
            port=int(server_data.get("port", ServerConfig.port)),
            log_level=str(server_data.get("log_level", ServerConfig.log_level)),
        ),
        scheduler=SchedulerConfig(
            type=str(scheduler_data.get("type", SchedulerConfig.type)).lower(),
            max_batch_size=int(
                scheduler_data.get("max_batch_size", SchedulerConfig.max_batch_size)
            ),
        ),
        backend=BackendConfig(
            type=str(backend_data.get("type", BackendConfig.type)).lower(),
            mock_token_delay_ms=int(
                backend_data.get(
                    "mock_token_delay_ms", BackendConfig.mock_token_delay_ms
                )
            ),
            worker_config=(
                str(backend_data["worker_config"])
                if backend_data.get("worker_config") is not None
                else None
            ),
            worker_config_path=(
                str(backend_data["worker_config_path"])
                if backend_data.get("worker_config_path") is not None
                else None
            ),
        ),
        prefix=prefix_config,
        worker=_worker_config_from_mapping(data.get("worker")),
    )


def load_worker_config(path: str | Path) -> WorkerConfig:
    worker_path = Path(path)
    if not worker_path.is_file():
        raise ValueError(f"Worker config does not exist: {worker_path}")
    with worker_path.open("r", encoding="utf-8") as file:
        payload = yaml.safe_load(file) or {}
    return _worker_config_from_mapping(payload) or _missing_worker_config(worker_path)


def load_worker_fleet_config(path: str | Path) -> WorkerFleetConfig:
    fleet_path = Path(path)
    if not fleet_path.is_file():
        raise ValueError(f"Worker fleet config does not exist: {fleet_path}")
    with fleet_path.open("r", encoding="utf-8") as file:
        payload = yaml.safe_load(file) or {}
    if not isinstance(payload, dict):
        raise ValueError("Worker fleet configuration must be a mapping")
    worker_payloads = payload.get("workers")
    if not isinstance(worker_payloads, list) or len(worker_payloads) < 2:
        raise ValueError("Worker fleet config requires at least two workers")
    workers = tuple(_worker_config_from_mapping(item) for item in worker_payloads)
    if any(worker is None for worker in workers):
        raise ValueError("Worker fleet entries cannot be empty")
    typed_workers = tuple(worker for worker in workers if worker is not None)
    ids = [worker.worker_id for worker in typed_workers]
    if len(ids) != len(set(ids)):
        raise ValueError("Worker fleet IDs must be unique")
    health_data = payload.get("health", {})
    if not isinstance(health_data, dict):
        raise ValueError("Worker fleet health configuration must be a mapping")
    health = HealthCheckConfig(
        interval_seconds=float(health_data.get("interval_seconds", 2.0)),
        timeout_seconds=float(health_data.get("timeout_seconds", 1.0)),
        failure_threshold=int(health_data.get("failure_threshold", 3)),
        recovery_threshold=int(health_data.get("recovery_threshold", 2)),
    )
    if health.interval_seconds <= 0 or health.timeout_seconds <= 0:
        raise ValueError("Worker fleet health intervals must be greater than 0")
    if health.failure_threshold <= 0 or health.recovery_threshold <= 0:
        raise ValueError("Worker fleet health thresholds must be greater than 0")
    routing_data = payload.get("routing", {})
    if not isinstance(routing_data, dict):
        raise ValueError("Worker fleet routing configuration must be a mapping")
    policy = str(routing_data.get("policy", "round_robin")).lower()
    if policy not in {"round_robin", "least_active"}:
        raise ValueError(f"Unsupported fleet routing policy: {policy}")
    max_gateway_concurrency = int(payload.get("max_gateway_concurrency", 256))
    if max_gateway_concurrency <= 0:
        raise ValueError("max_gateway_concurrency must be greater than 0")
    return WorkerFleetConfig(
        workers=typed_workers,
        health=health,
        routing_policy=policy,
        max_gateway_concurrency=max_gateway_concurrency,
    )


def _worker_config_from_mapping(data: Any) -> WorkerConfig | None:
    if data is None:
        return None
    if not isinstance(data, dict):
        raise ValueError("Worker configuration must be a mapping")
    required = ("worker_id", "backend", "base_url", "model")
    missing = [key for key in required if not data.get(key)]
    if missing:
        raise ValueError(f"Worker config missing required field(s): {', '.join(missing)}")
    return WorkerConfig(
        worker_id=str(data["worker_id"]),
        backend=str(data["backend"]).lower(),
        base_url=str(data["base_url"]).rstrip("/"),
        model=str(data["model"]),
        timeout_seconds=float(data.get("timeout_seconds", 120.0)),
        health_interval_seconds=float(data.get("health_interval_seconds", 5.0)),
        gpu_id=(int(data["gpu_id"]) if data.get("gpu_id") is not None else None),
        kv_event_endpoint=(
            str(data["kv_event_endpoint"])
            if data.get("kv_event_endpoint") is not None
            else None
        ),
        kv_event_topic=str(data.get("kv_event_topic", "kv-events")),
    )


def _missing_worker_config(path: Path) -> WorkerConfig:
    raise ValueError(f"Worker config is empty: {path}")


def _resolve_worker_path(worker_path: Path, server_config_path: Path) -> Path:
    if worker_path.is_absolute():
        return worker_path
    relative_to_server = server_config_path.parent / worker_path
    if relative_to_server.is_file():
        return relative_to_server
    return worker_path


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for key, value in base.items():
        if isinstance(value, dict):
            merged[key] = value.copy()
        else:
            merged[key] = value

    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged
