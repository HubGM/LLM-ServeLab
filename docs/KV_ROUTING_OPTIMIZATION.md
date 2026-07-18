# KV Routing Optimization

## Objective

The 4C-O work isolates KV-aware routing cost from model-serving cost and keeps
experimental routing fail-closed. The active path may use only event-confirmed
exact cache entries. Approximate completion state remains shadow-only, and
least-active remains the fallback for stale events, sequence gaps, deadlines,
invalid calibration, or any Router exception.

## Implemented Changes

- Active requests no longer repeat live-shadow analysis.
- Event-confirmed entries are published through immutable directory snapshots.
- Empty directories, short prompts, and first-block misses exit early.
- Event staleness and sequence gaps force least-active fallback.
- Tokenizer fingerprints and block-hash contexts are reused.
- Anonymous prompts are not cached across tenants.
- Diagnostics use bounded, sampled, non-blocking enqueue.
- Canary baseline requests exit before tokenization.
- Router decision latency is returned in a benchmark-only response header.
- Load-and-prefix loads a versioned, unit-bearing cost artifact and falls back
  when it is missing or corrupt.

No prompt, raw token ID, full block hash, tenant salt, or credential is written
to diagnostics or tracked results.

## Calibration

`configs/prefix/kv_cost_model_4co.json` contains the fixed Qwen3-8B/SGLang
calibration. The model is linear and interpretable:

```text
prefill_time = intercept + uncached_tokens * per_token_cost
```

It records fingerprints, image/runtime identity, block size, units, training
range, sample count, residuals, MAE, P90 error, and confidence behavior. The
runtime never refits it.

## G1 Decision

The optimized path passed correctness but failed the formal no-shared Router
latency gate. Prefix-affinity additionally failed L20 TTFT p95 non-regression.
Consequently:

- `configs/server.yaml` is unchanged;
- least-active remains the default;
- active KV routing remains disabled by default;
- G2 benefit testing is not permitted;
- the next architecture iteration should address preprocessing placement,
  rather than relaxing the benchmark.

Detailed measurements are in `KV_ROUTER_HOT_PATH_PROFILE.md` and
`KV_ROUTING_G1_GATE.md`.
