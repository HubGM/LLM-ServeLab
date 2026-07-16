from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Protocol

from servelab.prefix.security import normalize_identifier, secure_digest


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


class PromptTokenizer(Protocol):
    @property
    def fingerprint(self) -> TokenizerFingerprint:
        ...

    async def encode_payload(self, payload: dict[str, Any]) -> list[int]:
        ...


class HuggingFacePromptTokenizer:
    def __init__(self, tokenizer: Any, model_id: str) -> None:
        self._tokenizer = tokenizer
        self._fingerprint = TokenizerFingerprint.from_tokenizer(tokenizer, model_id)

    @property
    def fingerprint(self) -> TokenizerFingerprint:
        return self._fingerprint

    async def encode_payload(self, payload: dict[str, Any]) -> list[int]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._encode_payload_sync, payload)

    def _encode_payload_sync(self, payload: dict[str, Any]) -> list[int]:
        messages = payload.get("messages")
        if not isinstance(messages, list):
            raise ValueError("Chat payload must contain a messages list")
        apply_template = getattr(self._tokenizer, "apply_chat_template", None)
        if apply_template is None:
            raise ValueError("Tokenizer does not expose apply_chat_template")
        token_ids = apply_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
        )
        if hasattr(token_ids, "tolist"):
            token_ids = token_ids.tolist()
        if token_ids and isinstance(token_ids[0], list):
            if len(token_ids) != 1:
                raise ValueError("Expected one tokenized prompt")
            token_ids = token_ids[0]
        return [int(token_id) for token_id in token_ids]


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
