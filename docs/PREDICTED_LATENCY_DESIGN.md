# Predicted-Latency Shadow Design

## Scope

Prompt 5A adds a low-overhead latency and SLO predictor beside the cluster
router. It is observation-only: least-active or the explicitly configured
baseline router selects and acquires the actual Worker first. The predictor
then evaluates the immutable candidate snapshot, records a predicted-best
Worker, and never changes the selected Worker or `active_requests`.

Active KV routing remains disabled. Prefix evidence is optional and must be
exact and healthy; otherwise matched prefix tokens are zero and confidence is
lowered.

## Feature Contract

`RequestFeatures` contains token counts already produced by the trusted
benchmark/request context, streaming mode, exact matched prefix count, uncached
tokens, a bounded workload class, arrival time, and a tenant-independent size
class. Predictor code does not invoke a chat template, tokenizer, or prefix
hasher. Missing trusted input-token context is represented explicitly and
causes fallback.

`WorkerFeatures` is a frozen snapshot containing active/waiting load, recent
rates, TTFT/TPOT/E2E EWMAs, error/timeout rates, circuit and event health, exact
prefix confidence, asynchronous GPU utilization/memory samples, timestamp, and
age. `WorkerFeatureStore` publishes a new immutable directory from a background
task. The request path reads references from that directory and never calls
`nvidia-smi` or deep-copies the Worker Registry.

The persisted feature schema is
`servelab-predictor-features-v1`. Prompt text, messages, token IDs, request or
session IDs, tenant salt, and full block hashes are not feature fields.

## Predictors

The analytical predictor loads the versioned Prompt 4C-O KV cost artifact:

```text
uncached_tokens = input_tokens - exact_matched_prefix_tokens
prefill_ms = intercept_ms + uncached_tokens * ms_per_uncached_token
decode_ms = requested_output_tokens * recent_decode_ms_per_token
ttft_ms = observed_queue_ms + prefill_ms + gateway_ms
e2e_ms = ttft_ms + decode_ms
```

Continuous batching is not modeled as serial `active * E2E`. Observed queue
time is derived from recent TTFT after subtracting prefill and Gateway time.
Only explicitly waiting requests add serialized recent service time, divided
by the active sharing cohort. Missing cost artifacts fall back to Worker EWMA;
stale features and out-of-calibration token ranges lower confidence.

The online predictor is a small Huber-robust ridge regression with L2
regularization. Separate coefficient vectors predict TTFT and E2E, either
directly or as a residual on the analytical estimate. Features include token
lengths, load and load/token interactions, bounded load buckets, recent EWMAs
and rates, asynchronous GPU snapshots, feature age, analytical output, and
low-cardinality workload indicators.

Only completed requests selected by the real router become labels. Samples are
ordered by completion timestamp and retained in a bounded sliding window.
Fitting runs in an explicitly managed background thread. A fitted immutable
model is atomically swapped into the inference path; the request that supplied
a label can only affect later fits and never its own prediction.

## SLO Probability

SLO probability is the minimum empirical residual CDF probability for the TTFT
and E2E thresholds. Sorted residual windows are cached and invalidated only
when a completed sample is added. This keeps probability lookup logarithmic
without sorting on every request.

Evaluation includes Brier score, expected calibration error, reliability
buckets, precision, recall, F1, false-accept rate, and false-reject rate. These
metrics use only the actually selected Worker. Candidate predictions for
unselected Workers have no actual counterfactual label and are excluded from
error and classification metrics.

## Runtime Boundaries

Detailed diagnostics use a bounded non-blocking queue and a background writer.
Queue saturation increments a drop count rather than blocking the Gateway.
Prometheus metrics use only bounded labels such as predictor, outcome, target,
classification result, and fallback reason. They never label request IDs,
sessions, URLs, paths, or feature values.

Model files contain schema and feature versions, coefficients, scaler,
training time range, sample count, train error, valid feature range, and a
SHA-256 checksum. Writes use `fsync` plus atomic replace. A missing, malformed,
wrong-schema, or checksum-invalid model falls back without affecting serving.
Runtime models, training state, and diagnostics live under
`runtime/predictor/` and are gitignored.

Streaming labels use the first non-empty OpenAI `delta.content` observed by a
bounded pass-through SSE probe. Non-streaming requests receive predictions but
do not manufacture TTFT labels.

## Configuration

The feature is off by default. Prompt 5A's explicit shadow config is
`configs/server-sglang-5a-shadow.yaml`; its matched baseline is
`configs/server-sglang-5a-shadow-off.yaml`. Both use least-active and disable
live prefix routing. The configuration validator rejects predictor routing
modes other than `shadow`.

Current limitations include no model-family feature, no CPU/NUMA utilization
snapshot, no backend waiting-queue metric in the current SGLang protocol, and
no trustworthy counterfactual ranking labels. Prompt 5B active canary is
forbidden until the complete quality, overhead, and stability gate passes.
