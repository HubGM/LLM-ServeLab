from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass

from servelab.prefix.security import (
    normalize_identifier,
    secret_fingerprint,
    stable_json_bytes,
)
from servelab.prefix.tokenizer import TokenizerFingerprint
from servelab.prefix.types import BlockHashChain, BlockSizeSource


@dataclass(frozen=True, slots=True)
class TokenHashContext:
    normalized_model: str
    model_fingerprint: str
    tokenizer_digest: str
    tenant_fingerprint: str
    lora_fingerprint: str | None


class TokenBlockHasher:
    SCHEMA_VERSION = "servelab-token-block-v1"

    def __init__(
        self,
        block_size: int,
        *,
        block_size_source: BlockSizeSource = BlockSizeSource.ESTIMATED,
        hash_algorithm: str = "sha256",
    ) -> None:
        if block_size <= 0:
            raise ValueError("block_size must be greater than zero")
        if hash_algorithm.lower() not in {"sha256", "sha384", "sha512"}:
            raise ValueError("hash_algorithm must be SHA-256, SHA-384, or SHA-512")
        self.block_size = block_size
        self.block_size_source = block_size_source
        self.hash_algorithm = hash_algorithm.lower()

    def hash_prompt(
        self,
        prompt_token_ids: Sequence[int],
        *,
        model_id: str,
        tokenizer_fingerprint: TokenizerFingerprint | str,
        lora_id: str | None = None,
        tenant_cache_salt: str | bytes | None = None,
        multimodal_hash: str | None = None,
    ) -> BlockHashChain:
        token_ids = tuple(int(token_id) for token_id in prompt_token_ids)
        if any(token_id < 0 for token_id in token_ids):
            raise ValueError("prompt token IDs must be non-negative")
        context = self.build_context(
            model_id=model_id,
            tokenizer_fingerprint=tokenizer_fingerprint,
            lora_id=lora_id,
            tenant_cache_salt=tenant_cache_salt,
        )
        return self.hash_prompt_with_context(
            token_ids,
            context=context,
            multimodal_hash=multimodal_hash,
        )

    def hash_prompt_with_context(
        self,
        prompt_token_ids: Sequence[int],
        *,
        context: TokenHashContext,
        multimodal_hash: str | None = None,
    ) -> BlockHashChain:
        token_ids = tuple(int(token_id) for token_id in prompt_token_ids)
        if any(token_id < 0 for token_id in token_ids):
            raise ValueError("prompt token IDs must be non-negative")
        full_block_count = len(token_ids) // self.block_size
        partial_tokens = len(token_ids) % self.block_size
        parent_digest: str | None = None
        block_hashes: list[str] = []

        for block_index in range(full_block_count):
            start = block_index * self.block_size
            full_block = token_ids[start : start + self.block_size]
            parent_digest = self._hash_block_with_context(
                full_block,
                parent_block_hash=parent_digest,
                normalized_model=context.normalized_model,
                tokenizer_digest=context.tokenizer_digest,
                lora_fingerprint=context.lora_fingerprint,
                tenant_fingerprint=context.tenant_fingerprint,
                multimodal_hash=multimodal_hash,
            )
            block_hashes.append(parent_digest)

        return BlockHashChain(
            block_hashes=tuple(block_hashes),
            total_prompt_tokens=len(token_ids),
            full_block_count=full_block_count,
            partial_block_tokens=partial_tokens,
            block_size=self.block_size,
            block_size_source=self.block_size_source,
            model_fingerprint=context.model_fingerprint,
            tokenizer_fingerprint=context.tokenizer_digest,
            tenant_fingerprint=context.tenant_fingerprint,
            schema_version=self.SCHEMA_VERSION,
            hash_algorithm=self.hash_algorithm,
        )

    def hash_block(
        self,
        block_token_ids: Sequence[int],
        *,
        parent_block_hash: str | None,
        model_id: str,
        tokenizer_fingerprint: TokenizerFingerprint | str,
        lora_id: str | None = None,
        tenant_cache_salt: str | bytes | None = None,
        multimodal_hash: str | None = None,
    ) -> str:
        """Hash one backend-verified full block onto an existing hash chain."""
        token_ids = tuple(int(token_id) for token_id in block_token_ids)
        if len(token_ids) != self.block_size:
            raise ValueError("block_token_ids must contain exactly block_size tokens")
        if any(token_id < 0 for token_id in token_ids):
            raise ValueError("block token IDs must be non-negative")
        context = self.build_context(
            model_id=model_id,
            tokenizer_fingerprint=tokenizer_fingerprint,
            lora_id=lora_id,
            tenant_cache_salt=tenant_cache_salt,
        )
        return self.hash_block_with_context(
            token_ids,
            parent_block_hash=parent_block_hash,
            context=context,
            multimodal_hash=multimodal_hash,
        )

    def hash_block_with_context(
        self,
        block_token_ids: Sequence[int],
        *,
        parent_block_hash: str | None,
        context: TokenHashContext,
        multimodal_hash: str | None = None,
    ) -> str:
        token_ids = tuple(int(token_id) for token_id in block_token_ids)
        if len(token_ids) != self.block_size:
            raise ValueError("block_token_ids must contain exactly block_size tokens")
        if any(token_id < 0 for token_id in token_ids):
            raise ValueError("block token IDs must be non-negative")
        return self._hash_block_with_context(
            token_ids,
            parent_block_hash=parent_block_hash,
            normalized_model=context.normalized_model,
            tokenizer_digest=context.tokenizer_digest,
            lora_fingerprint=context.lora_fingerprint,
            tenant_fingerprint=context.tenant_fingerprint,
            multimodal_hash=multimodal_hash,
        )

    def context_fingerprints(
        self,
        *,
        model_id: str,
        tokenizer_fingerprint: TokenizerFingerprint | str,
        lora_id: str | None = None,
        tenant_cache_salt: str | bytes | None = None,
    ) -> tuple[str, str, str]:
        context = self.build_context(
            model_id=model_id,
            tokenizer_fingerprint=tokenizer_fingerprint,
            lora_id=lora_id,
            tenant_cache_salt=tenant_cache_salt,
        )
        return (
            context.model_fingerprint,
            context.tokenizer_digest,
            context.tenant_fingerprint,
        )

    def build_context(
        self,
        *,
        model_id: str,
        tokenizer_fingerprint: TokenizerFingerprint | str,
        lora_id: str | None,
        tenant_cache_salt: str | bytes | None,
    ) -> TokenHashContext:
        tokenizer_digest = (
            tokenizer_fingerprint.digest
            if isinstance(tokenizer_fingerprint, TokenizerFingerprint)
            else str(tokenizer_fingerprint)
        )
        normalized_model = normalize_identifier(model_id)
        tenant_fingerprint = secret_fingerprint(
            tenant_cache_salt,
            domain="servelab-prefix-tenant-v1",
        )
        model_fingerprint = self._digest({"model_id": normalized_model})
        lora_fingerprint = self._digest({"lora_id": lora_id}) if lora_id else None
        return TokenHashContext(
            normalized_model=normalized_model,
            model_fingerprint=model_fingerprint,
            tokenizer_digest=tokenizer_digest,
            tenant_fingerprint=tenant_fingerprint,
            lora_fingerprint=lora_fingerprint,
        )

    def _hash_block_with_context(
        self,
        token_ids: tuple[int, ...],
        *,
        parent_block_hash: str | None,
        normalized_model: str,
        tokenizer_digest: str,
        lora_fingerprint: str | None,
        tenant_fingerprint: str,
        multimodal_hash: str | None,
    ) -> str:
        return self._digest(
            {
                "version": self.SCHEMA_VERSION,
                "parent_block_hash": parent_block_hash,
                "token_ids": token_ids,
                "model_id": normalized_model,
                "tokenizer_fingerprint": tokenizer_digest,
                "lora_fingerprint": lora_fingerprint,
                "tenant_fingerprint": tenant_fingerprint,
                "multimodal_hash": multimodal_hash,
                "block_size": self.block_size,
            }
        )

    def _digest(self, payload: object) -> str:
        digest = hashlib.new(self.hash_algorithm)
        digest.update(stable_json_bytes(payload))
        return digest.hexdigest()
