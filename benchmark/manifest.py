from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from benchmark.storage import disk_snapshot


UTC = getattr(datetime, "UTC", timezone.utc)


_SENSITIVE_KEYS = {
    "api_key",
    "authorization",
    "authorization_header",
    "credential",
    "credentials",
    "headers",
    "hf_token",
    "password",
    "registry_token",
    "secret",
}


def sanitize_arguments(arguments: dict[str, Any]) -> dict[str, Any]:
    sanitized: dict[str, Any] = {}
    for key, value in arguments.items():
        if key.lower() in _SENSITIVE_KEYS:
            continue
        if key.lower() == "url" and isinstance(value, str):
            sanitized[key] = sanitize_url(value)
        elif isinstance(value, Path):
            sanitized[key] = str(value)
        elif isinstance(value, dict):
            sanitized[key] = sanitize_arguments(value)
        elif isinstance(value, (str, int, float, bool)) or value is None:
            sanitized[key] = value
        elif isinstance(value, (list, tuple)):
            sanitized[key] = [str(item) for item in value]
        else:
            sanitized[key] = str(value)
    return sanitized


def build_manifest(
    *,
    run_id: str,
    arguments: dict[str, Any],
    result_directory: Path,
    tokenizer: dict[str, Any],
    backend_name: str,
    model_name: str,
    server_config: Path | None,
    disk_before: dict[str, Any],
    runtime_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    git = _git_snapshot()
    sanitized_arguments = sanitize_arguments(arguments)
    return {
        "schema_version": 1,
        "run_id": run_id,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git_commit": git["commit"],
        "git_branch": git["branch"],
        "git_dirty": git["dirty"],
        "hostname": socket.gethostname(),
        "python_version": sys.version,
        "python_executable": sys.executable,
        "os": platform.platform(),
        "arguments": sanitized_arguments,
        "url": sanitized_arguments.get("url"),
        "backend_name": backend_name,
        "model_name": model_name,
        "tokenizer": tokenizer,
        "runtime": {
            "benchmark": {
                "python_version": sys.version,
                "python_executable": sys.executable,
            },
            **(runtime_metadata or {}),
        },
        "model_config_sha256": (runtime_metadata or {}).get("model_config_sha256")
        or _file_sha256(_local_config_path(model_name, "config.json")),
        "tokenizer_config_sha256": (runtime_metadata or {}).get("tokenizer_config_sha256")
        or _file_sha256(_local_config_path(str(tokenizer.get("name", "")), "tokenizer_config.json")),
        "seed": arguments.get("seed"),
        "workload": arguments.get("workload"),
        "warmup": {
            "requests": arguments.get("warmup_requests"),
            "duration_seconds": arguments.get("warmup_duration"),
        },
        "server_config_sha256": _file_sha256(server_config),
        "gpu_summary": _gpu_summary(),
        "result_directory": str(result_directory.resolve()),
        "result_filesystem": disk_snapshot(result_directory),
        "disk_before": disk_before,
        "disk_after": None,
        "package_versions": _package_versions(),
    }


def _git_snapshot() -> dict[str, Any]:
    def run(*args: str) -> str:
        try:
            return subprocess.check_output(
                ["git", *args], text=True, stderr=subprocess.DEVNULL, timeout=3
            ).strip()
        except (OSError, subprocess.SubprocessError):
            return "unknown"

    status = run("status", "--porcelain")
    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("symbolic-ref", "--short", "HEAD"),
        "dirty": bool(status and status != "unknown"),
    }


def _file_sha256(path: Path | None) -> str | None:
    if path is None:
        return None
    if not path.is_file():
        raise ValueError(f"Server config file does not exist: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _local_config_path(reference: str, filename: str) -> Path | None:
    path = Path(reference)
    return path / filename if path.is_dir() else None


def _gpu_summary() -> list[dict[str, str]] | None:
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    rows = []
    for line in output.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 4:
            rows.append(
                {
                    "index": parts[0],
                    "name": parts[1],
                    "memory_total": parts[2],
                    "driver_version": parts[3],
                }
            )
    return rows or None


def _package_versions() -> dict[str, str | None]:
    packages = ("httpx", "PyYAML", "pytest", "fastapi", "transformers", "tokenizers")
    result: dict[str, str | None] = {}
    for package in packages:
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = None
    return result


def manifest_contains_sensitive_keys(manifest: dict[str, Any]) -> bool:
    encoded = json.dumps(manifest).lower()
    return any(f'"{key}"' in encoded for key in _SENSITIVE_KEYS)


def sanitize_url(url: str) -> str:
    parsed = urlsplit(url)
    hostname = parsed.hostname or ""
    if ":" in hostname and not hostname.startswith("["):
        hostname = f"[{hostname}]"
    netloc = hostname
    if parsed.port is not None:
        netloc = f"{netloc}:{parsed.port}"
    query = []
    for key, value in parse_qsl(parsed.query, keep_blank_values=True):
        if key.lower() in _SENSITIVE_KEYS or any(
            marker in key.lower() for marker in ("token", "secret", "password", "key")
        ):
            continue
        query.append((key, value))
    return urlunsplit((parsed.scheme, netloc, parsed.path, urlencode(query), ""))
