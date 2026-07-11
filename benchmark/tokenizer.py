from __future__ import annotations

import abc
import os
import re
from pathlib import Path
from typing import Any


DEFAULT_HF_HOME = Path("/lfs1/users/chyan/.cache/huggingface")


class TokenizerLoadError(RuntimeError):
    pass


class BaseTokenizerAdapter(abc.ABC):
    name: str
    is_dummy: bool = False

    @abc.abstractmethod
    def encode_text(self, text: str) -> list[int]:
        raise NotImplementedError

    @abc.abstractmethod
    def render_messages(self, messages: list[dict[str, str]]) -> str:
        raise NotImplementedError

    def count_text(self, text: str) -> int:
        return len(self.encode_text(text))

    def count_messages(self, messages: list[dict[str, str]]) -> int:
        return self.count_text(self.render_messages(messages))


class DummyTokenizer(BaseTokenizerAdapter):
    """Whitespace-like tokenizer for tests and MockBackend smoke runs only."""

    name = "dummy"
    is_dummy = True
    _token_pattern = re.compile(r"\S+")

    def encode_text(self, text: str) -> list[int]:
        return list(range(len(self._token_pattern.findall(text))))

    def render_messages(self, messages: list[dict[str, str]]) -> str:
        return " ".join(message.get("content", "") for message in messages).strip()


class HuggingFaceTokenizerAdapter(BaseTokenizerAdapter):
    is_dummy = False

    def __init__(self, tokenizer_ref: str, hf_home: Path = DEFAULT_HF_HOME) -> None:
        os.environ.setdefault("HF_HOME", str(hf_home))
        os.environ.setdefault("TRANSFORMERS_CACHE", str(hf_home))
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise TokenizerLoadError(
                "Hugging Face tokenization requires the optional benchmark extra: "
                "pip install '.[benchmark]'"
            ) from exc

        try:
            self._tokenizer = AutoTokenizer.from_pretrained(tokenizer_ref)
        except Exception as exc:
            raise TokenizerLoadError(
                f"Failed to load tokenizer {tokenizer_ref!r}: {type(exc).__name__}: {exc}"
            ) from exc
        self.name = tokenizer_ref

    def encode_text(self, text: str) -> list[int]:
        return list(self._tokenizer.encode(text, add_special_tokens=False))

    def render_messages(self, messages: list[dict[str, str]]) -> str:
        apply_template = getattr(self._tokenizer, "apply_chat_template", None)
        if callable(apply_template):
            try:
                rendered = apply_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                if isinstance(rendered, str):
                    return rendered
            except (TypeError, ValueError):
                pass
        return "\n".join(
            f"{message.get('role', 'user')}: {message.get('content', '')}"
            for message in messages
        ) + "\nassistant:"


def create_tokenizer(tokenizer_ref: str) -> BaseTokenizerAdapter:
    if tokenizer_ref.lower() == "dummy":
        return DummyTokenizer()
    return HuggingFaceTokenizerAdapter(tokenizer_ref)


def tokenizer_metadata(adapter: BaseTokenizerAdapter) -> dict[str, Any]:
    return {"name": adapter.name, "is_dummy": adapter.is_dummy}
