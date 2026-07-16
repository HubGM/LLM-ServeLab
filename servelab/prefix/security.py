from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any


def normalize_identifier(value: str) -> str:
    return "/".join(part for part in value.strip().replace("\\", "/").split("/") if part)


def canonicalize(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, bytes):
        return {"bytes_sha256": hashlib.sha256(value).hexdigest()}
    if isinstance(value, Mapping):
        return {
            str(key): canonicalize(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [canonicalize(item) for item in value]
    if hasattr(value, "to_dict"):
        return canonicalize(value.to_dict())
    if hasattr(value, "__dict__"):
        public = {
            key: item for key, item in vars(value).items() if not key.startswith("_")
        }
        return canonicalize(public)
    return {"type": f"{type(value).__module__}.{type(value).__qualname__}"}


def stable_json_bytes(value: Any) -> bytes:
    return json.dumps(
        canonicalize(value),
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def secure_digest(value: Any, algorithm: str = "sha256") -> str:
    digest = hashlib.new(algorithm)
    digest.update(stable_json_bytes(value))
    return digest.hexdigest()


def short_digest(digest: str, length: int = 12) -> str:
    if length < 8 or length > 16:
        raise ValueError("Short digest length must be between 8 and 16")
    return digest[:length]


def secret_fingerprint(secret: str | bytes | None, *, domain: str) -> str:
    if secret is None:
        material: str | bytes = "servelab-default-isolation-domain"
    else:
        material = secret
    return secure_digest({"domain": domain, "secret": material})
