from __future__ import annotations

import ast
import inspect
import subprocess
import sys

import pytest

from servelab.prefix.block_hasher import TokenBlockHasher
from servelab.prefix.tokenizer import TokenizerFingerprint


class FakeTokenizer:
    init_kwargs = {"normalizer": "none", "version": 1}
    chat_template = "{{ messages }}"
    special_tokens_map = {"bos_token": "<s>", "eos_token": "</s>"}

    def get_vocab(self) -> dict[str, int]:
        return {"<s>": 0, "hello": 1, "world": 2, "</s>": 3}


@pytest.fixture
def fingerprint() -> TokenizerFingerprint:
    return TokenizerFingerprint.from_tokenizer(FakeTokenizer(), "org/model")


def chain(fingerprint: TokenizerFingerprint, **kwargs: object):
    return TokenBlockHasher(2).hash_prompt(
        [1, 2, 3, 4, 5],
        model_id=str(kwargs.pop("model_id", "org/model")),
        tokenizer_fingerprint=kwargs.pop("tokenizer_fingerprint", fingerprint),
        **kwargs,
    )


def test_identical_input_has_deterministic_hashes(fingerprint: TokenizerFingerprint) -> None:
    assert chain(fingerprint).block_hashes == chain(fingerprint).block_hashes


def test_hash_is_deterministic_across_processes() -> None:
    code = (
        "from servelab.prefix.block_hasher import TokenBlockHasher;"
        "print(TokenBlockHasher(2).hash_prompt([1,2,3,4],model_id='m',"
        "tokenizer_fingerprint='t',tenant_cache_salt='s').block_hashes[-1])"
    )
    first = subprocess.check_output([sys.executable, "-c", code], text=True).strip()
    second = subprocess.check_output([sys.executable, "-c", code], text=True).strip()
    assert first == second


def test_parent_change_changes_all_following_blocks(fingerprint: TokenizerFingerprint) -> None:
    hasher = TokenBlockHasher(2)
    first = hasher.hash_prompt([1, 2, 3, 4], model_id="m", tokenizer_fingerprint=fingerprint)
    second = hasher.hash_prompt([9, 2, 3, 4], model_id="m", tokenizer_fingerprint=fingerprint)
    assert first.block_hashes[0] != second.block_hashes[0]
    assert first.block_hashes[1] != second.block_hashes[1]


def test_token_change_only_changes_that_block_and_descendants(
    fingerprint: TokenizerFingerprint,
) -> None:
    hasher = TokenBlockHasher(2)
    first = hasher.hash_prompt([1, 2, 3, 4], model_id="m", tokenizer_fingerprint=fingerprint)
    second = hasher.hash_prompt([1, 2, 9, 4], model_id="m", tokenizer_fingerprint=fingerprint)
    assert first.block_hashes[0] == second.block_hashes[0]
    assert first.block_hashes[1] != second.block_hashes[1]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("model_id", "other/model"),
        ("tokenizer_fingerprint", "different-tokenizer"),
        ("lora_id", "adapter-b"),
        ("tenant_cache_salt", "tenant-b-secret"),
        ("multimodal_hash", "image-b"),
    ],
)
def test_extra_key_changes_hash(
    fingerprint: TokenizerFingerprint, field: str, value: str
) -> None:
    baseline = chain(fingerprint).block_hashes
    changed = chain(fingerprint, **{field: value}).block_hashes
    assert baseline != changed


def test_partial_block_is_counted_but_not_hashed(fingerprint: TokenizerFingerprint) -> None:
    result = chain(fingerprint)
    assert result.full_block_count == 2
    assert result.partial_block_tokens == 1
    assert len(result.block_hashes) == 2


def test_prompt_shorter_than_block_has_no_cache_hash(
    fingerprint: TokenizerFingerprint,
) -> None:
    result = TokenBlockHasher(8).hash_prompt(
        [1, 2, 3], model_id="m", tokenizer_fingerprint=fingerprint
    )
    assert result.block_hashes == ()
    assert result.partial_block_tokens == 3


def test_hash_implementation_does_not_call_python_builtin_hash() -> None:
    tree = ast.parse(inspect.getsource(TokenBlockHasher))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "hash"
    ]
    assert calls == []


def test_tokenizer_fingerprint_covers_required_components(
    fingerprint: TokenizerFingerprint,
) -> None:
    assert fingerprint.tokenizer_class.endswith("FakeTokenizer")
    assert len(fingerprint.tokenizer_config_hash) == 64
    assert len(fingerprint.vocabulary_hash) == 64
    assert len(fingerprint.chat_template_hash) == 64
    assert len(fingerprint.special_tokens_map_hash) == 64
    assert fingerprint.normalized_model_id == "org/model"


def test_invalid_hash_algorithm_is_rejected() -> None:
    with pytest.raises(ValueError):
        TokenBlockHasher(16, hash_algorithm="md5")
