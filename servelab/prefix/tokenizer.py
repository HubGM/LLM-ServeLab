from __future__ import annotations

import asyncio
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Protocol

from servelab.prefix.security import (
    normalize_identifier,
    secret_fingerprint,
    secure_digest,
)


@dataclass(frozen=True, slots=True)
class TokenizerFingerprint:
    tokenizer_class: str
    tokenizer_config_hash: str
    vocabulary_hash: str
    chat_template_hash: str
    special_tokens_map_hash: str
    normalized_model_id: str

    @classmethod
    def from_tokenizer(cls, tokenizer: Any, model_id: str) -> TokenizerFingerprint:
        tokenizer_class = (
            f"{tokenizer.__class__.__module__}.{tokenizer.__class__.__qualname__}"
        )
        config = getattr(tokenizer, "init_kwargs", {})
        vocabulary = tokenizer.get_vocab()
        chat_template = getattr(tokenizer, "chat_template", None)
        special_tokens = getattr(tokenizer, "special_tokens_map", {})
        return cls(
            tokenizer_class=tokenizer_class,
            tokenizer_config_hash=secure_digest(config),
            vocabulary_hash=secure_digest(vocabulary),
            chat_template_hash=secure_digest(chat_template),
            special_tokens_map_hash=secure_digest(special_tokens),
            normalized_model_id=normalize_identifier(model_id),
        )

    @property
    def digest(self) -> str:
        return secure_digest(
            {
                "tokenizer_class": self.tokenizer_class,
                "tokenizer_config_hash": self.tokenizer_config_hash,
                "vocabulary_hash": self.vocabulary_hash,
                "chat_template_hash": self.chat_template_hash,
                "special_tokens_map_hash": self.special_tokens_map_hash,
                "normalized_model_id": self.normalized_model_id,
            }
        )


@dataclass(frozen=True, slots=True)
class TokenizationResult:
    token_ids: tuple[int, ...]
    request_normalization_us: float
    chat_template_us: float
    tokenization_us: float
    cache_lookup_us: float
    cache_hit: bool


class TenantTokenizationCache:
    def __init__(self, *, capacity: int = 512, ttl_seconds: float = 60.0) -> None:
        if capacity <= 0 or ttl_seconds <= 0:
            raise ValueError("tokenization cache capacity and TTL must be positive")
        self.capacity = capacity
        self.ttl_seconds = ttl_seconds
        self._entries: OrderedDict[str, tuple[float, tuple[int, ...]]] = (
            OrderedDict()
        )
        self._lock = threading.Lock()

    def key(
        self,
        messages: list[dict[str, Any]],
        *,
        model_id: str,
        tenant_cache_salt: str | bytes | None,
    ) -> str:
        return secure_digest(
            {
                "domain": "servelab-tokenization-cache-v1",
                "tenant": secret_fingerprint(
                    tenant_cache_salt,
                    domain="servelab-tokenization-tenant-v1",
                ),
                "model": normalize_identifier(model_id),
                "messages": messages,
            }
        )

    def get(self, key: str, *, now: float | None = None) -> tuple[int, ...] | None:
        timestamp = time.monotonic() if now is None else now
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            expiry, token_ids = entry
            if expiry <= timestamp:
                self._entries.pop(key, None)
                return None
            self._entries.move_to_end(key)
            return token_ids

    def put(
        self,
        key: str,
        token_ids: tuple[int, ...],
        *,
        now: float | None = None,
    ) -> None:
        timestamp = time.monotonic() if now is None else now
        with self._lock:
            self._entries[key] = (timestamp + self.ttl_seconds, token_ids)
            self._entries.move_to_end(key)
            while len(self._entries) > self.capacity:
                self._entries.popitem(last=False)


class PromptTokenizer(Protocol):
    @property
    def fingerprint(self) -> TokenizerFingerprint:
        ...

    async def encode_payload(self, payload: dict[str, Any]) -> list[int]:
        ...


class HuggingFacePromptTokenizer:
    def __init__(
        self,
        tokenizer: Any,
        model_id: str,
        *,
        cache_capacity: int = 512,
        cache_ttl_seconds: float = 60.0,
    ) -> None:
        self._tokenizer = tokenizer
        self._model_id = model_id
        self._fingerprint = TokenizerFingerprint.from_tokenizer(tokenizer, model_id)
        self._cache = TenantTokenizationCache(
            capacity=cache_capacity,
            ttl_seconds=cache_ttl_seconds,
        )

    @property
    def fingerprint(self) -> TokenizerFingerprint:
        return self._fingerprint

    async def encode_payload(self, payload: dict[str, Any]) -> list[int]:
        result = await self.encode_payload_profiled(payload)
        return list(result.token_ids)

    async def encode_payload_profiled(
        self,
        payload: dict[str, Any],
        *,
        tenant_cache_salt: str | bytes | None = None,
    ) -> TokenizationResult:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None,
            self._encode_payload_profiled_sync,
            payload,
            tenant_cache_salt,
        )

    def _encode_payload_profiled_sync(
        self,
        payload: dict[str, Any],
        tenant_cache_salt: str | bytes | None,
    ) -> TokenizationResult:
        started = time.perf_counter_ns()
        messages = payload.get("messages")
        if not isinstance(messages, list):
            raise ValueError("Chat payload must contain a messages list")
        normalized: list[dict[str, Any]] = []
        for message in messages:
            if not isinstance(message, dict):
                raise ValueError("Each chat message must be an object")
            normalized.append(dict(message))
        normalized_at = time.perf_counter_ns()
        cache_key: str | None = None
        cached: tuple[int, ...] | None = None
        if tenant_cache_salt is not None:
            cache_key = self._cache.key(
                normalized,
                model_id=self._model_id,
                tenant_cache_salt=tenant_cache_salt,
            )
            cached = self._cache.get(cache_key)
        cache_at = time.perf_counter_ns()
        if cached is not None:
            return TokenizationResult(
                token_ids=cached,
                request_normalization_us=(normalized_at - started) / 1_000,
                chat_template_us=0.0,
                tokenization_us=0.0,
                cache_lookup_us=(cache_at - normalized_at) / 1_000,
                cache_hit=True,
            )
        apply_template = getattr(self._tokenizer, "apply_chat_template", None)
        if apply_template is None:
            raise ValueError("Tokenizer does not expose apply_chat_template")
        rendered = apply_template(
            normalized,
            tokenize=False,
            add_generation_prompt=True,
        )
        templated_at = time.perf_counter_ns()
        encode = getattr(self._tokenizer, "encode", None)
        if encode is not None:
            token_ids = encode(rendered, add_special_tokens=False)
        else:
            encoded = self._tokenizer(rendered, add_special_tokens=False)
            token_ids = encoded["input_ids"]
        if hasattr(token_ids, "tolist"):
            token_ids = token_ids.tolist()
        if token_ids and isinstance(token_ids[0], list):
            if len(token_ids) != 1:
                raise ValueError("Expected one tokenized prompt")
            token_ids = token_ids[0]
        immutable_ids = tuple(int(token_id) for token_id in token_ids)
        encoded_at = time.perf_counter_ns()
        if cache_key is not None:
            self._cache.put(cache_key, immutable_ids)
        return TokenizationResult(
            token_ids=immutable_ids,
            request_normalization_us=(normalized_at - started) / 1_000,
            chat_template_us=(templated_at - cache_at) / 1_000,
            tokenization_us=(encoded_at - templated_at) / 1_000,
            cache_lookup_us=(cache_at - normalized_at) / 1_000,
            cache_hit=False,
        )


class UnavailablePromptTokenizer:
    def __init__(self, model_id: str = "unavailable") -> None:
        self._fingerprint = TokenizerFingerprint(
            tokenizer_class="unavailable",
            tokenizer_config_hash=secure_digest("unavailable"),
            vocabulary_hash=secure_digest("unavailable"),
            chat_template_hash=secure_digest("unavailable"),
            special_tokens_map_hash=secure_digest("unavailable"),
            normalized_model_id=normalize_identifier(model_id),
        )

    @property
    def fingerprint(self) -> TokenizerFingerprint:
        return self._fingerprint

    async def encode_payload(self, payload: dict[str, Any]) -> list[int]:
        raise RuntimeError("A backend-compatible tokenizer was not configured")
