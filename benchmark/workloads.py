from __future__ import annotations

import json
import math
import random
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from benchmark.records import WorkloadItem, text_sha256
from benchmark.tokenizer import BaseTokenizerAdapter


LengthDistribution = Literal["fixed", "uniform", "normal", "lognormal"]
WorkloadName = Literal[
    "synthetic",
    "no_shared_prefix",
    "mixed",
    "shared_prefix",
    "multi_turn",
    "jsonl_trace",
]


@dataclass(frozen=True, slots=True)
class WorkloadConfig:
    workload: WorkloadName = "synthetic"
    input_len: int = 128
    output_len: int = 32
    input_len_distribution: LengthDistribution = "fixed"
    output_len_distribution: LengthDistribution = "fixed"
    seed: int = 1
    shared_prefix_len: int = 64
    prefix_groups: int = 4
    prefix_churn_rate: float = 0.0
    trace_path: Path | None = None


class WorkloadGenerator(Protocol):
    def next_item(self, index: int) -> WorkloadItem:
        ...


class LengthSampler:
    def __init__(
        self, target: int, distribution: LengthDistribution, rng: random.Random
    ) -> None:
        if target <= 0:
            raise ValueError("target token length must be greater than 0")
        self.target = target
        self.distribution = distribution
        self.rng = rng

    def sample(self) -> int:
        if self.distribution == "fixed":
            value = float(self.target)
        elif self.distribution == "uniform":
            value = self.rng.uniform(self.target * 0.8, self.target * 1.2)
        elif self.distribution == "normal":
            value = self.rng.gauss(self.target, max(1.0, self.target * 0.1))
        elif self.distribution == "lognormal":
            sigma = 0.35
            mean = math.log(self.target) - (sigma * sigma / 2)
            value = self.rng.lognormvariate(mean, sigma)
        else:
            raise ValueError(f"Unsupported length distribution: {self.distribution}")
        return max(1, int(round(value)))


class SyntheticWorkloadGenerator:
    _vocabulary = (
        "alpha",
        "beta",
        "gamma",
        "delta",
        "epsilon",
        "zeta",
        "theta",
        "lambda",
    )

    def __init__(
        self, config: WorkloadConfig, tokenizer: BaseTokenizerAdapter
    ) -> None:
        self.config = config
        self.tokenizer = tokenizer
        self.rng = random.Random(config.seed)
        self.input_sampler = LengthSampler(
            config.input_len, config.input_len_distribution, self.rng
        )
        self.output_sampler = LengthSampler(
            config.output_len, config.output_len_distribution, self.rng
        )
        self._prefixes: dict[int, tuple[str, str, int]] = {}
        self._sessions: dict[int, list[dict[str, str]]] = {}

    def next_item(self, index: int) -> WorkloadItem:
        target_input = self.input_sampler.sample()
        target_output = self.output_sampler.sample()
        workload = self.config.workload
        shared_prefix_id: str | None = None
        expected_shared_prefix_tokens: int | None = None
        session_id: str | None = None
        turn_id: int | None = None

        if workload == "synthetic":
            messages = self._fit_messages(
                [], target_input, index + self.config.seed * 1_000_003
            )
        elif workload == "no_shared_prefix":
            messages = self._fit_unique_messages(
                target_input,
                namespace=f"{self.config.seed}:{index}",
            )
        elif workload == "mixed":
            # Fixed 50/30/20 cycling keeps all repeated runs on the same trace.
            bucket = index % 10
            if bucket < 5:
                target_input, target_output, workload = 96, 24, "mixed:short"
            elif bucket < 8:
                target_input, target_output, workload = 384, 48, "mixed:medium"
            else:
                # Kept below the requested 1-2k suggestion for shared-server cost.
                target_input, target_output, workload = 768, 64, "mixed:long"
            messages = self._fit_messages([], target_input, index)
        elif workload == "shared_prefix":
            group = index % self.config.prefix_groups
            if (
                group not in self._prefixes
                or self.rng.random() < self.config.prefix_churn_rate
            ):
                prefix_text = self._fit_text(
                    self.config.shared_prefix_len, index + group * 997
                )
                shared_prefix_id = (
                    f"prefix-{group}-{self.rng.getrandbits(32):08x}"
                )
                expected_shared_prefix_tokens = self.tokenizer.count_text(prefix_text)
                self._prefixes[group] = (
                    shared_prefix_id,
                    prefix_text,
                    expected_shared_prefix_tokens,
                )
            shared_prefix_id, prefix_text, expected_shared_prefix_tokens = (
                self._prefixes[group]
            )
            messages = self._fit_messages(
                [{"role": "system", "content": prefix_text}], target_input, index
            )
        elif workload == "multi_turn":
            group = index % self.config.prefix_groups
            history = self._sessions.setdefault(group, [])
            session_id = f"session-{group}"
            turn_id = len([m for m in history if m["role"] == "user"])
            messages = self._fit_messages(list(history), target_input, index)
            user_message = messages[-1]
            history.append(dict(user_message))
            history.append(
                {
                    "role": "assistant",
                    "content": self._fit_text(target_output, index + 100_000),
                }
            )
        else:
            raise ValueError(f"Unsupported synthetic workload: {workload}")

        input_tokens = self.tokenizer.count_messages(messages)
        rendered = self.tokenizer.render_messages(messages)
        return WorkloadItem(
            request_id=f"bench-{uuid.uuid4().hex}",
            workload=workload,
            messages=messages,
            input_tokens=input_tokens,
            expected_output_tokens=target_output,
            prompt_hash=text_sha256(rendered),
            shared_prefix_id=shared_prefix_id,
            expected_shared_prefix_tokens=expected_shared_prefix_tokens,
            session_id=session_id,
            turn_id=turn_id,
            request_index=index,
        )

    def _fit_messages(
        self, base_messages: list[dict[str, str]], target: int, salt: int
    ) -> list[dict[str, str]]:
        best_messages: list[dict[str, str]] | None = None
        best_distance = math.inf
        low = 1
        high = max(16, target * 3 + 32)
        while low <= high:
            count = (low + high) // 2
            content = self._words(count, salt)
            candidate = [*base_messages, {"role": "user", "content": content}]
            measured = self.tokenizer.count_messages(candidate)
            distance = abs(measured - target)
            if distance < best_distance:
                best_messages = candidate
                best_distance = distance
            if measured < target:
                low = count + 1
            elif measured > target:
                high = count - 1
            else:
                return candidate
        assert best_messages is not None
        return best_messages

    def _fit_text(self, target: int, salt: int) -> str:
        best = ""
        best_distance = math.inf
        low = 1
        high = max(16, target * 3 + 32)
        while low <= high:
            count = (low + high) // 2
            candidate = self._words(count, salt)
            measured = self.tokenizer.count_text(candidate)
            distance = abs(measured - target)
            if distance < best_distance:
                best = candidate
                best_distance = distance
            if measured < target:
                low = count + 1
            elif measured > target:
                high = count - 1
            else:
                return candidate
        return best

    def _fit_unique_messages(
        self, target: int, *, namespace: str
    ) -> list[dict[str, str]]:
        best_messages: list[dict[str, str]] | None = None
        best_distance = math.inf
        low = 1
        high = max(16, target * 3 + 32)
        while low <= high:
            count = (low + high) // 2
            content = self._unique_words(count, namespace)
            candidate = [{"role": "user", "content": content}]
            measured = self.tokenizer.count_messages(candidate)
            distance = abs(measured - target)
            if distance < best_distance:
                best_messages = candidate
                best_distance = distance
            if measured < target:
                low = count + 1
            elif measured > target:
                high = count - 1
            else:
                return candidate
        assert best_messages is not None
        return best_messages

    def _words(self, count: int, salt: int) -> str:
        return " ".join(
            self._vocabulary[(salt + offset) % len(self._vocabulary)]
            for offset in range(count)
        )

    @staticmethod
    def _unique_words(count: int, namespace: str) -> str:
        import hashlib

        return " ".join(
            "u"
            + hashlib.sha256(
                f"{namespace}:{offset}".encode("utf-8")
            ).hexdigest()[:16]
            for offset in range(count)
        )


class JSONLTraceWorkloadGenerator:
    def __init__(
        self,
        trace_path: Path,
        tokenizer: BaseTokenizerAdapter,
    ) -> None:
        self.trace_path = trace_path
        self.tokenizer = tokenizer
        self.items = load_jsonl_trace(trace_path, tokenizer)

    def next_item(self, index: int) -> WorkloadItem:
        source = self.items[index % len(self.items)]
        return WorkloadItem(
            request_id=f"bench-{uuid.uuid4().hex}",
            workload=source.workload,
            messages=[dict(message) for message in source.messages],
            input_tokens=source.input_tokens,
            expected_output_tokens=source.expected_output_tokens,
            prompt_hash=source.prompt_hash,
            shared_prefix_id=source.shared_prefix_id,
            expected_shared_prefix_tokens=source.expected_shared_prefix_tokens,
            session_id=source.session_id,
            turn_id=source.turn_id,
            request_index=index,
        )


def load_jsonl_trace(
    path: Path, tokenizer: BaseTokenizerAdapter
) -> list[WorkloadItem]:
    if not path.is_file():
        raise ValueError(f"Trace file does not exist: {path}")
    items: list[WorkloadItem] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on trace line {line_number}: {exc.msg}"
                ) from exc
            if not isinstance(payload, dict):
                raise ValueError(f"Trace line {line_number} must be a JSON object")
            messages = payload.get("messages")
            if not isinstance(messages, list) or not messages:
                raise ValueError(
                    f"Trace line {line_number}: messages must be a non-empty list"
                )
            validated: list[dict[str, str]] = []
            for message_index, message in enumerate(messages):
                if not isinstance(message, dict):
                    raise ValueError(
                        f"Trace line {line_number}, message {message_index}: must be an object"
                    )
                role = message.get("role")
                content = message.get("content")
                if not isinstance(role, str) or not isinstance(content, str):
                    raise ValueError(
                        f"Trace line {line_number}, message {message_index}: "
                        "role and content must be strings"
                    )
                validated.append({"role": role, "content": content})
            output_tokens = payload.get("expected_output_tokens")
            if not isinstance(output_tokens, int) or output_tokens <= 0:
                raise ValueError(
                    f"Trace line {line_number}: expected_output_tokens must be a positive integer"
                )
            turn_id = payload.get("turn_id")
            if turn_id is not None and not isinstance(turn_id, int):
                raise ValueError(f"Trace line {line_number}: turn_id must be an integer")
            rendered = tokenizer.render_messages(validated)
            items.append(
                WorkloadItem(
                    request_id=f"trace-{line_number}",
                    workload="jsonl_trace",
                    messages=validated,
                    input_tokens=tokenizer.count_messages(validated),
                    expected_output_tokens=output_tokens,
                    prompt_hash=text_sha256(rendered),
                    shared_prefix_id=_optional_string(
                        payload.get("shared_prefix_id"), line_number, "shared_prefix_id"
                    ),
                    expected_shared_prefix_tokens=_optional_positive_int(
                        payload.get("expected_shared_prefix_tokens"),
                        line_number,
                        "expected_shared_prefix_tokens",
                    ),
                    session_id=_optional_string(
                        payload.get("session_id"), line_number, "session_id"
                    ),
                    turn_id=turn_id,
                )
            )
    if not items:
        raise ValueError(f"Trace file contains no requests: {path}")
    return items


def build_workload_generator(
    config: WorkloadConfig, tokenizer: BaseTokenizerAdapter
) -> WorkloadGenerator:
    if config.workload == "jsonl_trace":
        if config.trace_path is None:
            raise ValueError("jsonl_trace workload requires --trace-path")
        return JSONLTraceWorkloadGenerator(config.trace_path, tokenizer)
    if config.prefix_groups <= 0:
        raise ValueError("prefix_groups must be greater than 0")
    if not 0.0 <= config.prefix_churn_rate <= 1.0:
        raise ValueError("prefix_churn_rate must be between 0 and 1")
    return SyntheticWorkloadGenerator(config, tokenizer)


def _optional_string(value: object, line: int, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"Trace line {line}: {field} must be a string")
    return value


def _optional_positive_int(value: object, line: int, field: str) -> int | None:
    if value is None:
        return None
    if not isinstance(value, int) or value < 0:
        raise ValueError(f"Trace line {line}: {field} must be a non-negative integer")
    return value
