# Worker Protocol

The V2 gateway currently supports one explicitly configured worker. It does not
implement routing, failover, load balancing, prefix affinity, or multi-worker
registry selection.

## Interface

`BaseWorkerClient` defines the control-plane and data-plane operations used by
the gateway:

| Method | Purpose |
| --- | --- |
| `health()` | Check the worker health endpoint and raise a classified upstream error on failure. |
| `readiness()` | Require both health and model discovery to succeed. |
| `list_models()` | Fetch the OpenAI-compatible model list. |
| `generate()` | Forward a non-streaming chat-completions request and preserve the JSON body. |
| `generate_stream()` | Open an upstream streaming response and expose its raw byte iterator. |
| `fetch_metrics()` | Fetch the worker metrics payload without rewriting it. |
| `cancel()` | Optional protocol hook; SGLang cancellation is currently performed by closing the upstream stream. |

`SGLangWorkerClient` uses `httpx` and receives its base URL, model identity, and
timeout from `configs/workers/sglang-single.yaml`. It never logs request
messages, authorization values, or upstream response bodies.

## Streaming And Cancellation

The Gateway opens the upstream `POST /v1/chat/completions` stream before
returning its own response. It forwards raw upstream SSE bytes without parsing,
coalescing, retrying, or synthesizing events. This preserves OpenAI-compatible
`usage`, `finish_reason`, and `[DONE]` semantics from SGLang.

If a downstream client disconnects, Starlette closes the response iterator; the
gateway then closes the associated `httpx` response in a `finally` block. There
is no retry after a stream has begun. A future backend-specific cancellation API
can implement `cancel()` without changing the gateway contract.

## Errors And Timeouts

| Condition | Gateway status | Metric error type |
| --- | ---: | --- |
| Worker connection failure | 503 | `worker_unavailable` |
| Upstream request timeout | 504 | `upstream_timeout` |
| Upstream 4xx/5xx | 502 | `upstream_http_error` |
| Invalid upstream JSON | 502 | `upstream_protocol_error` |
| Stream interruption after headers | Existing stream closes | `stream_interrupted` |

Only error classes and status codes are returned to clients. Upstream bodies are
not copied into Gateway responses or logs because they can contain user data.

## Metrics

The gateway exposes its own Prometheus metrics at `/metrics`:

- `gateway_upstream_requests_total`
- `gateway_upstream_errors_total`
- `gateway_upstream_latency_seconds`
- `gateway_overhead_seconds`
- `gateway_active_upstream_requests`
- `worker_health`

Labels are limited to fixed worker IDs, request mode, status, and error class.
`gateway_overhead_seconds` covers Gateway dispatch through upstream response
header setup; formal Gateway overhead must be calculated by comparing matched
direct and Gateway benchmark runs, not by treating this one metric as model
latency.
