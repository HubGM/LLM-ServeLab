from __future__ import annotations

import os
from dataclasses import dataclass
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


@dataclass(frozen=True)
class AppConfig:
    server: ServerConfig = ServerConfig()
    scheduler: SchedulerConfig = SchedulerConfig()
    backend: BackendConfig = BackendConfig()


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
    },
}


def load_config(path: str | Path | None = None) -> AppConfig:
    config_path = Path(path or os.getenv("LLM_SERVELAB_CONFIG", "configs/server.yaml"))
    data = DEFAULT_CONFIG.copy()

    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as f:
            file_data = yaml.safe_load(f) or {}
        data = _deep_merge(DEFAULT_CONFIG, file_data)

    return config_from_dict(data)


def config_from_dict(data: dict[str, Any]) -> AppConfig:
    server_data = data.get("server", {})
    scheduler_data = data.get("scheduler", {})
    backend_data = data.get("backend", {})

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
        ),
    )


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

