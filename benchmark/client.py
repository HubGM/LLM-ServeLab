from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any, Callable

import httpx

from benchmark.records import RequestRecord, WorkloadItem, safe_error_summary, text_sha256
from benchmark.sse import SSEDecoder, SSEEvent, openai_delta_content
from benchmark.tokenizer import BaseTokenizerAdapter


@dataclass(frozen=True, slots=True)
class HTTPClientConfig:
    url: str
    model_name: str
    stream: bool
    temperature: float | None = None
    timeout_seconds: float = 60.0
    max_connections: int = 256
    worker_id_hint: str | None = None


class BenchmarkHTTPClient:
    def __init__(
        self,
        config: HTTPClientConfig,
        tokenizer: BaseTokenizerAdapter,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config
        self.tokenizer = tokenizer
        self.clock = clock
        timeout = httpx.Timeout(
            config.timeout_seconds,
            connect=min(config.timeout_seconds, 10.0),
            pool=min(config.timeout_seconds, 10.0),
        )
        limits = httpx.Limits(
            max_connections=config.max_connections,
            max_keepalive_connections=config.max_connections,
        )
        self._client = httpx.AsyncClient(
            timeout=timeout,
            limits=limits,
            transport=transport,
        )
        self._seen_connections: set[int] = set()

    async def aclose(self) -> None:
        await self._client.aclose()

    async def send(
        self,
        item: WorkloadItem,
        *,
        mode: str,
        scheduled_time: float,
    ) -> RequestRecord:
        record = RequestRecord(
            request_id=item.request_id,
            workload=item.workload,
            mode=mode,
            stream=self.config.stream,
            scheduled_time=scheduled_time,
            input_tokens=item.input_tokens,
            expected_output_tokens=item.expected_output_tokens,
            shared_prefix_id=item.shared_prefix_id,
            expected_shared_prefix_tokens=item.expected_shared_prefix_tokens,
            session_id=item.session_id,
            turn_id=item.turn_id,
            prompt_hash=item.prompt_hash,
            request_index=item.request_index,
        )
        payload = {
            "model": self.config.model_name,
            "messages": item.messages,
            "max_tokens": item.expected_output_tokens,
            "stream": self.config.stream,
        }
        if self.config.stream:
            payload["stream_options"] = {"include_usage": True}
        if item.session_id:
            payload["user"] = item.session_id
        if self.config.temperature is not None:
            payload["temperature"] = self.config.temperature
        headers = {
            "X-Servelab-Input-Tokens": str(item.input_tokens),
            "X-Servelab-Expected-Output-Tokens": str(item.expected_output_tokens),
            "X-Servelab-Workload-Class": (
                item.workload.lower().replace(":", "_")[:32]
            ),
        }
        record.actual_send_time = self.clock()
        output_text = ""
        try:
            async with self._client.stream(
                "POST", self.config.url, json=payload, headers=headers
            ) as response:
                record.response_header_time = self.clock()
                record.http_status = response.status_code
                record.worker_id = (
                    response.headers.get("x-servelab-worker-id")
                    or self.config.worker_id_hint
                )
                record.routing_policy = response.headers.get(
                    "x-servelab-routing-policy"
                )
                record.routing_reason_code = response.headers.get(
                    "x-servelab-routing-reason"
                )
                record.router_decision_us = _optional_float_header(
                    response, "x-servelab-router-decision-us"
                )
                record.live_shadow_worker_id = response.headers.get(
                    "x-servelab-live-shadow-worker-id"
                )
                record.predicted_matched_tokens = _optional_int_header(
                    response, "x-servelab-live-shadow-matched-tokens"
                )
                record.actual_worker_predicted_matched_tokens = _optional_int_header(
                    response, "x-servelab-live-actual-matched-tokens"
                )
                exact_usable = response.headers.get("x-servelab-live-exact-usable")
                if exact_usable in {"true", "false"}:
                    record.live_exact_usable = exact_usable == "true"
                record.selection_timestamp_monotonic = _optional_float_header(
                    response, "x-servelab-selection-time-monotonic"
                )
                record.selection_timestamp_unix = _optional_float_header(
                    response, "x-servelab-selection-time-unix"
                )
                record.worker_active_at_selection = _optional_int_header(
                    response, "x-servelab-worker-active-at-selection"
                )
                record.worker_active_peak_at_selection = _optional_int_header(
                    response, "x-servelab-worker-active-peak-at-selection"
                )
                record.worker_request_ordinal = _optional_int_header(
                    response, "x-servelab-worker-request-ordinal"
                )
                record.last_health_check_monotonic = _optional_float_header(
                    response, "x-servelab-last-health-check-monotonic"
                )
                record.connection_reused = self._connection_reused(response)
                record.prediction_mode = response.headers.get(
                    "x-servelab-prediction-mode"
                )
                record.predictor_type = response.headers.get(
                    "x-servelab-prediction-predictor"
                )
                record.predictor_version = response.headers.get(
                    "x-servelab-prediction-version"
                )
                record.prediction_confidence = response.headers.get(
                    "x-servelab-prediction-confidence"
                )
                record.predicted_best_worker_id = response.headers.get(
                    "x-servelab-predicted-best-worker-id"
                )
                agreement = response.headers.get(
                    "x-servelab-prediction-agreement"
                )
                if agreement in {"true", "false"}:
                    record.prediction_agreement = agreement == "true"
                record.predicted_ttft_ms = _optional_float_header(
                    response, "x-servelab-predicted-ttft-ms"
                )
                record.predicted_e2e_ms = _optional_float_header(
                    response, "x-servelab-predicted-e2e-ms"
                )
                record.predicted_slo_probability = _optional_float_header(
                    response, "x-servelab-predicted-slo-probability"
                )
                record.prediction_decision_us = _optional_float_header(
                    response, "x-servelab-prediction-decision-us"
                )
                record.prediction_candidate_count = _optional_int_header(
                    response, "x-servelab-prediction-candidate-count"
                )
                record.prediction_fallback_reason = response.headers.get(
                    "x-servelab-prediction-fallback"
                )
                if response.status_code >= 400:
                    body = (await response.aread()).decode("utf-8", errors="replace")
                    record.error_type = "http_error"
                    record.error_message = f"HTTP {response.status_code}: {body[:160]}"
                elif self.config.stream:
                    output_text = await self._consume_stream(response, record)
                else:
                    output_text = await self._consume_non_stream(response, record)
        except httpx.TimeoutException as exc:
            record.timed_out = True
            record.error_type = "timeout"
            record.error_message = safe_error_summary(exc)
        except asyncio.CancelledError:
            record.cancelled = True
            record.cancellation_time = self.clock()
            record.error_type = "cancelled"
            record.error_message = "Request cancelled during graceful shutdown"
        except httpx.HTTPError as exc:
            record.error_type = "transport_error"
            record.error_message = safe_error_summary(exc)
        except (UnicodeDecodeError, ValueError) as exc:
            record.error_type = "response_parse_error"
            record.error_message = safe_error_summary(exc)
        except Exception as exc:  # benchmark isolation boundary
            record.error_type = type(exc).__name__
            record.error_message = safe_error_summary(exc)
        finally:
            record.end_time = self.clock()
            if output_text:
                record.actual_output_tokens = self.tokenizer.count_text(output_text)
                record.output_hash = text_sha256(output_text)
            record.finalize()
        return record

    def _connection_reused(self, response: httpx.Response) -> bool | None:
        stream = response.extensions.get("network_stream")
        if stream is None:
            return None
        marker = id(stream)
        reused = marker in self._seen_connections
        self._seen_connections.add(marker)
        return reused

    async def _consume_stream(
        self, response: httpx.Response, record: RequestRecord
    ) -> str:
        decoder = SSEDecoder()
        output = ""
        previous_tokens = 0
        saw_done = False
        async for chunk in response.aiter_bytes():
            for event in decoder.feed(chunk):
                output, previous_tokens, event_done = self._handle_sse_event(
                    event, output, previous_tokens, record
                )
                saw_done = saw_done or event_done
        for event in decoder.finish():
            output, previous_tokens, event_done = self._handle_sse_event(
                event, output, previous_tokens, record
            )
            saw_done = saw_done or event_done
        if not saw_done and record.error_type is None:
            record.error_type = "upstream_disconnect"
            record.error_message = "Streaming response ended before data: [DONE]"
        if saw_done:
            record.done_event_time = self.clock()
            record.response_completed = True
        if record.malformed_sse_count and record.error_type is None:
            record.error_type = "malformed_sse"
            record.error_message = (
                f"Encountered {record.malformed_sse_count} malformed SSE event(s)"
            )
        return output

    def _handle_sse_event(
        self,
        event: SSEEvent,
        output: str,
        previous_tokens: int,
        record: RequestRecord,
    ) -> tuple[str, int, bool]:
        if event.done:
            return output, previous_tokens, True
        if event.malformed:
            record.malformed_sse_count += 1
            return output, previous_tokens, False
        self._record_usage(event.json_data, record)
        content = openai_delta_content(event)
        if not content:
            return output, previous_tokens, False
        timestamp = self.clock()
        if record.first_token_time is None:
            record.first_token_time = timestamp
        record.final_content_time = timestamp
        output += content
        current_tokens = self.tokenizer.count_text(output)
        new_tokens = max(1, current_tokens - previous_tokens)
        record.token_timestamps.extend(timestamp for _ in range(new_tokens))
        return output, current_tokens, False

    async def _consume_non_stream(
        self, response: httpx.Response, record: RequestRecord
    ) -> str:
        await response.aread()
        payload: Any = response.json()
        if not isinstance(payload, dict):
            raise ValueError("Non-streaming response must be a JSON object")
        self._record_usage(payload, record)
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError("Non-streaming response has no choices")
        choice = choices[0]
        if not isinstance(choice, dict):
            raise ValueError("Non-streaming choice must be an object")
        message = choice.get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise ValueError("Non-streaming response has no assistant content")
        record.response_completed = True
        return message["content"]

    @staticmethod
    def _record_usage(payload: dict[str, Any] | None, record: RequestRecord) -> None:
        if not isinstance(payload, dict):
            return
        usage = payload.get("usage")
        if not isinstance(usage, dict):
            return
        details = usage.get("prompt_tokens_details")
        if not isinstance(details, dict):
            return
        cached = details.get("cached_tokens")
        if isinstance(cached, int) and not isinstance(cached, bool) and cached >= 0:
            record.reported_cached_tokens = cached


def _optional_float_header(response: httpx.Response, name: str) -> float | None:
    value = response.headers.get(name)
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _optional_int_header(response: httpx.Response, name: str) -> int | None:
    value = response.headers.get(name)
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        return None
