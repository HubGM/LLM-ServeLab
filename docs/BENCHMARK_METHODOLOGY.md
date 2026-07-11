# Benchmark Methodology

LLM-ServeLab benchmarks are client-side experiments against an
OpenAI-compatible `/v1/chat/completions` endpoint. The benchmark separates
offered load, actual send behavior, server completion, token latency, and SLO
goodput so that overload is not mistaken for throughput improvement.

## Traffic Models

### Closed Loop

Closed-loop mode keeps a fixed number of concurrent client slots. A slot sends
its next request only after its current request completes. This models bounded
client concurrency and is useful for capacity curves, but slow responses reduce
the offered request rate. It must not be described as an externally fixed
arrival process.

### Open Loop

Open-loop mode schedules arrivals independently from response completion. It
records the intended `scheduled_time` separately from `actual_send_time`.

- Constant arrivals use a fixed inter-arrival interval.
- Poisson arrivals draw exponential inter-arrival intervals from a seeded RNG.
- Burst arrivals schedule groups at the same instant while preserving the
  requested long-run average rate.

`max_concurrency` is a client safety limit, not a queue that reshapes the target
arrival process. When it is reached, the scheduled request is recorded as a
client-side drop. A high drop rate or queue delay means the load generator is no
longer faithfully producing the intended workload.

## Latency Definitions

All timing uses a monotonic clock. JSON files store latency in seconds and carry
unit metadata. Markdown reports display milliseconds.

```text
client_queue_delay = actual_send_time - scheduled_time
response_header    = response_header_time - actual_send_time
TTFT               = first_token_time - actual_send_time
E2E                = end_time - actual_send_time
TPOT                = (end_time - first_token_time) / (output_tokens - 1)
```

TPOT is defined only for streaming requests with more than one output token and
a valid first-token timestamp. ITL is the distribution of adjacent effective
token timestamps. If one SSE content event contains multiple tokenizer tokens,
those tokens share the event observation timestamp.

The first token is the first non-empty assistant `delta.content`. HTTP headers,
role-only chunks, finish reasons, comments, empty events, and `[DONE]` are not
tokens.

Non-streaming responses provide the complete body at once, so TTFT, TPOT, and
ITL are `null`. E2E must never be relabeled as TTFT.

## Offered Load, Achieved Load, and Goodput

- Offered RPS counts all scheduled requests, including client-side drops.
- Achieved send RPS counts requests that actually entered the HTTP client.
- Completed RPS counts requests that reached an end state.
- Output token throughput counts tokenizer-measured output from successful
  requests.
- Goodput counts successful requests that satisfy every configured and
  evaluable SLO.

A non-streaming request cannot satisfy configured TTFT or TPOT SLOs because those
metrics are unavailable. It is marked unevaluable and is not a good request.

## Tokenization

Formal model reports require `HuggingFaceTokenizerAdapter` with the exact model
tokenizer. It uses `AutoTokenizer`, chat templates where available, and real
encoding for both prompts and generated output. Loading errors are fatal; there
is no silent character-count or whitespace fallback.

`DummyTokenizer` is deterministic and network-free. It exists only for unit
tests and MockBackend smoke checks. Its counts are not comparable with a real
model tokenizer.

The default Hugging Face cache is:

```text
/lfs1/users/chyan/.cache/huggingface
```

## Workloads

- `synthetic` generates tokenizer-fitted prompts and configurable token-length
  distributions.
- `shared_prefix` creates seeded system-prefix groups and records expected
  shared-prefix tokens.
- `multi_turn` carries previous user/assistant history within a session.
- `jsonl_trace` validates and replays explicit message records.

Results save prompt hashes and token lengths, not full prompts. Trace files and
model data must be reviewed for sensitivity before use.

## Warm-Up

Warm-up requests use the same client and workload definitions but are excluded
from formal records and summary percentiles. The benchmark records only warm-up
sent/success counts, waits for the configured stabilization interval, recreates
the seeded workload generator, and then starts a fresh monotonic measurement
window. It never restarts the server.

## Detecting a Client Bottleneck

Treat a run as client-limited when one or more of these occur:

- achieved send RPS is materially below offered RPS;
- client drop rate is non-zero;
- client queue-delay tail grows with offered load;
- CPU use of the benchmark process saturates;
- throughput stops increasing while server utilization remains below capacity;
- result serialization or full token timestamps materially change achieved RPS.

Repeat suspicious runs from a separate host or process, reduce timestamp detail,
and compare constant versus Poisson arrivals before attributing the limit to the
server.

## Results and Reproducibility

Each run creates a non-overwriting UTC/random run directory under
`benchmark/results/` containing:

- `manifest.json`
- `requests.jsonl.gz`
- `summary.json`
- `report.md`

The manifest records code/environment/configuration metadata without API keys,
authorization headers, full prompts, SSH data, or Docker credentials. Detailed
request output is gzip-compressed and bounded by `--max-result-size-mb`.
Timestamp detail is removed as the cap approaches while aggregate statistics
continue in memory.

On this shared server, results, model weights, and Hugging Face caches belong
under `/lfs1/users/chyan`; they must not be written into Docker layers or the
nearly full root filesystem. Real run directories are gitignored.

## Validity of Mock Results

MockBackend sleeps and emits deterministic strings. It does not execute a model,
allocate KV cache, run CUDA kernels, batch tokens, or communicate across GPUs.
Mock results validate the benchmark and API plumbing only. They must not appear
as model-serving performance claims, publications, or resume achievements.
