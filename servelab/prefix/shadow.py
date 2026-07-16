from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Sequence
from typing import Any

from servelab.prefix.block_hasher import TokenBlockHasher
from servelab.prefix.directory import PrefixDirectory
from servelab.prefix.metrics import PrefixMetrics
from servelab.prefix.tokenizer import PromptTokenizer
from servelab.prefix.types import (
    BlockHashChain,
    DirectoryMode,
    DirectorySource,
    ShadowCandidate,
    ShadowDecision,
)


class ShadowPrefixAnalyzer:
    def __init__(
        self,
        *,
        directory: PrefixDirectory,
        hasher: TokenBlockHasher,
        tokenizer: PromptTokenizer,
        model_id: str,
        enabled: bool = False,
        timeout_ms: float = 5.0,
        approximate_ttl_seconds: float = 15.0,
        metrics: PrefixMetrics | None = None,
        decision_history_size: int = 1_000,
    ) -> None:
        if timeout_ms <= 0:
            raise ValueError("timeout_ms must be greater than zero")
        self.directory = directory
        self.hasher = hasher
        self.tokenizer = tokenizer
        self.model_id = model_id
        self.enabled = enabled
        self.timeout_seconds = timeout_ms / 1_000.0
        self.approximate_ttl_seconds = approximate_ttl_seconds
        self.metrics = metrics or PrefixMetrics()
        self._history: deque[ShadowDecision] = deque(maxlen=decision_history_size)

    async def analyze_payload(
        self,
        payload: dict[str, Any],
        *,
        actual_worker_id: str,
        actual_policy: str,
        healthy_workers: Sequence[Any],
        tenant_cache_salt: str | bytes | None = None,
        lora_id: str | None = None,
        multimodal_hash: str | None = None,
    ) -> ShadowDecision:
        if not self.enabled:
            return self._safe_result(actual_worker_id, "shadow_disabled")
        try:
            decision = await asyncio.wait_for(
                self._analyze_payload(
                    payload,
                    actual_worker_id=actual_worker_id,
                    healthy_workers=healthy_workers,
                    tenant_cache_salt=tenant_cache_salt,
                    lora_id=lora_id,
                    multimodal_hash=multimodal_hash,
                ),
                timeout=self.timeout_seconds,
            )
        except TimeoutError:
            decision = self._safe_result(actual_worker_id, "shadow_timeout")
        except Exception:
            decision = self._safe_result(actual_worker_id, "shadow_error")
        self._history.append(decision)
        self.metrics.observe_shadow(decision, actual_policy)
        return decision

    async def analyze_tokens(
        self,
        prompt_token_ids: Sequence[int],
        *,
        actual_worker_id: str,
        actual_policy: str,
        healthy_workers: Sequence[Any],
        tenant_cache_salt: str | bytes | None = None,
        lora_id: str | None = None,
        multimodal_hash: str | None = None,
    ) -> ShadowDecision:
        if not self.enabled:
            return self._safe_result(actual_worker_id, "shadow_disabled")
        try:
            chain = self.hasher.hash_prompt(
                prompt_token_ids,
                model_id=self.model_id,
                tokenizer_fingerprint=self.tokenizer.fingerprint,
                tenant_cache_salt=tenant_cache_salt,
                lora_id=lora_id,
                multimodal_hash=multimodal_hash,
            )
            decision = await asyncio.wait_for(
                self._analyze_chain(
                    chain,
                    actual_worker_id=actual_worker_id,
                    healthy_workers=healthy_workers,
                ),
                timeout=self.timeout_seconds,
            )
        except TimeoutError:
            decision = self._safe_result(actual_worker_id, "shadow_timeout")
        except Exception:
            decision = self._safe_result(actual_worker_id, "shadow_error")
        self._history.append(decision)
        self.metrics.observe_shadow(decision, actual_policy)
        return decision

    async def observe_completion_payload(
        self,
        payload: dict[str, Any],
        *,
        worker_id: str,
        generation: int,
        tenant_cache_salt: str | bytes | None = None,
    ) -> int:
        if not self.enabled:
            return 0
        try:
            return await asyncio.wait_for(
                self._observe_completion(
                    payload,
                    worker_id=worker_id,
                    generation=generation,
                    tenant_cache_salt=tenant_cache_salt,
                ),
                timeout=self.timeout_seconds,
            )
        except Exception:
            return 0

    def snapshot(self) -> tuple[dict[str, Any], ...]:
        return tuple(
            {
                "actual_worker_id": decision.actual_worker_id,
                "shadow_best_prefix_worker_id": decision.shadow_best_prefix_worker_id,
                "actual_worker_matched_tokens": decision.actual_worker_matched_tokens,
                "shadow_best_matched_tokens": decision.shadow_best_matched_tokens,
                "potential_additional_matched_tokens": decision.potential_additional_matched_tokens,
                "directory_mode": decision.directory_mode.value,
                "confidence": decision.confidence,
                "decision_agreement": decision.decision_agreement,
                "safe_reason_code": decision.safe_reason_code,
            }
            for decision in self._history
        )

    async def _analyze_payload(
        self,
        payload: dict[str, Any],
        *,
        actual_worker_id: str,
        healthy_workers: Sequence[Any],
        tenant_cache_salt: str | bytes | None,
        lora_id: str | None,
        multimodal_hash: str | None,
    ) -> ShadowDecision:
        token_ids = await self.tokenizer.encode_payload(payload)
        chain = self.hasher.hash_prompt(
            token_ids,
            model_id=self.model_id,
            tokenizer_fingerprint=self.tokenizer.fingerprint,
            tenant_cache_salt=tenant_cache_salt,
            lora_id=lora_id,
            multimodal_hash=multimodal_hash,
        )
        return await self._analyze_chain(
            chain,
            actual_worker_id=actual_worker_id,
            healthy_workers=healthy_workers,
        )

    async def _analyze_chain(
        self,
        chain: BlockHashChain,
        *,
        actual_worker_id: str,
        healthy_workers: Sequence[Any],
    ) -> ShadowDecision:
        if not healthy_workers:
            return self._safe_result(actual_worker_id, "no_healthy_workers")
        matches = await asyncio.gather(
            *(
                self.directory.match(
                    worker.worker_id,
                    chain,
                    generation=getattr(worker, "generation", None),
                )
                for worker in healthy_workers
            )
        )
        candidates = tuple(
            ShadowCandidate(
                worker_id=worker.worker_id,
                matched_tokens=match.matched_tokens,
                matched_full_blocks=match.matched_full_blocks,
                match_ratio=match.match_ratio,
                directory_confidence=match.directory_source_quality,
                active_requests=int(getattr(worker, "active_requests", 0)),
                estimated_uncached_prefill_tokens=max(
                    0, chain.total_prompt_tokens - match.matched_tokens
                ),
            )
            for worker, match in zip(healthy_workers, matches, strict=True)
        )
        best = min(
            candidates,
            key=lambda candidate: (
                -candidate.matched_tokens,
                candidate.active_requests,
                candidate.worker_id,
            ),
        )
        actual = next(
            (candidate for candidate in candidates if candidate.worker_id == actual_worker_id),
            None,
        )
        actual_tokens = actual.matched_tokens if actual is not None else 0
        modes = [match.directory_mode for match in matches if match.matched_full_blocks]
        mode = (
            DirectoryMode.EXACT
            if modes and all(item is DirectoryMode.EXACT for item in modes)
            else DirectoryMode.TRACE_REPLAY
            if modes and all(item is DirectoryMode.TRACE_REPLAY for item in modes)
            else DirectoryMode.APPROXIMATE
            if modes
            else DirectoryMode.EMPTY
        )
        agreement = best.worker_id == actual_worker_id
        additional_tokens = max(0, best.matched_tokens - actual_tokens)
        if agreement:
            reason = "shadow_agreement"
        elif additional_tokens > 0:
            reason = "shadow_better_prefix_candidate"
        else:
            reason = "shadow_equal_prefix_tiebreak"
        return ShadowDecision(
            actual_worker_id=actual_worker_id,
            shadow_best_prefix_worker_id=best.worker_id,
            actual_worker_matched_tokens=actual_tokens,
            shadow_best_matched_tokens=best.matched_tokens,
            potential_additional_matched_tokens=additional_tokens,
            directory_mode=mode,
            confidence=best.directory_confidence,
            decision_agreement=agreement,
            safe_reason_code=reason,
            candidates=candidates,
        )

    async def _observe_completion(
        self,
        payload: dict[str, Any],
        *,
        worker_id: str,
        generation: int,
        tenant_cache_salt: str | bytes | None,
    ) -> int:
        token_ids = await self.tokenizer.encode_payload(payload)
        chain = self.hasher.hash_prompt(
            token_ids,
            model_id=self.model_id,
            tokenizer_fingerprint=self.tokenizer.fingerprint,
            tenant_cache_salt=tenant_cache_salt,
        )
        results = await self.directory.observe_chain(
            worker_id,
            chain,
            source=DirectorySource.PREDICTED_INSERTION,
            generation=generation,
            ttl_seconds=self.approximate_ttl_seconds,
        )
        return sum(result.outcome in {"INSERTED", "UPDATED"} for result in results)

    @staticmethod
    def _safe_result(actual_worker_id: str, reason: str) -> ShadowDecision:
        return ShadowDecision(
            actual_worker_id=actual_worker_id,
            shadow_best_prefix_worker_id=None,
            actual_worker_matched_tokens=0,
            shadow_best_matched_tokens=0,
            potential_additional_matched_tokens=0,
            directory_mode=DirectoryMode.EMPTY,
            confidence=0.0,
            decision_agreement=False,
            safe_reason_code=reason,
        )
