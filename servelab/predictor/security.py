from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any


_SAFE_CLASS = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
_FORBIDDEN_KEYS = {
    "prompt",
    "messages",
    "token_ids",
    "tokens",
    "session_id",
    "request_id",
    "tenant_salt",
    "tenant_cache_salt",
    "block_hash",
    "hashes",
    "authorization",
    "password",
    "secret",
}


def normalize_safe_class(value: str | None, *, default: str = "unknown") -> str:
    if value is None:
        return default
    normalized = value.strip().lower().replace(" ", "_")
    return normalized if _SAFE_CLASS.fullmatch(normalized) else default


def assert_safe_persistence(payload: Any, *, path: tuple[str, ...] = ()) -> None:
    """Reject content-bearing keys before a predictor artifact reaches disk."""

    if isinstance(payload, Mapping):
        for key, value in payload.items():
            normalized = str(key).strip().lower()
            if normalized in _FORBIDDEN_KEYS:
                location = ".".join((*path, str(key)))
                raise ValueError(f"forbidden predictor persistence field: {location}")
            assert_safe_persistence(value, path=(*path, str(key)))
        return
    if isinstance(payload, (list, tuple)):
        for index, value in enumerate(payload):
            assert_safe_persistence(value, path=(*path, str(index)))
