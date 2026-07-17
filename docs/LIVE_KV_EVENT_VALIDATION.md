# Live SGLang KV Event Validation

## Scope

Prompt 4B validated the KV event path in the fixed SGLang runtime used by
ServeLab. The validation used SGLang `0.5.6.post2`, Qwen3-8B, two RTX A6000
Workers, and image ID
`sha256:6e0b9f24bcf75cbe3ea72f22340eb9e85838220f3453a9044f419120e5ce79c6`.
No image or model was downloaded or modified.

The event gate is independent from the routing performance gate. Passing this
document's checks means the directory can consume exact backend lifecycle
events. It does not by itself establish that active prefix routing is faster.

## Wire Format

The fixed image publishes a three-frame ZMQ multipart message:

1. event topic;
2. unsigned 64-bit big-endian sequence number;
3. msgpack-encoded SGLang `EventBatch`.

The batch is encoded as an array containing publisher timestamp, an event
array, and optional attention data-parallel rank. Tagged event arrays represent
`BlockStored`, `BlockRemoved`, and `AllBlocksCleared`. The decoder is bounded by
payload size, event count, hash count, and token count. Malformed, oversized,
and unknown payloads update bounded health counters and cannot fail serving.

Raw token IDs and native backend hashes exist only transiently in memory. The
bridge converts the backend hash chain into ServeLab's tenant-isolated block
hash chain. Logs, metrics, tracked results, and health responses contain no
prompt, raw token ID, tenant salt, or full block hash.

## End-to-End Gate

The gate completed successfully:

| Check | Result |
| --- | --- |
| Real `BlockStored` received | PASS |
| Worker identity mapping | PASS |
| Runtime block size | 16 tokens, `BACKEND_VERIFIED` |
| Sequence decoding | PASS |
| Gap / duplicate / out-of-order | 0 / 0 / 0 |
| Repeated request cache report | 1,552 cached tokens |
| Worker A restart invalidation | 97 entries invalidated, generation 0 to 1 |
| Worker A directory rebuild | 97 event-confirmed blocks |
| Safe cache clear | `AllBlocksCleared` reduced 40 Worker entries to 0 |
| Real safe eviction trigger | `NOT_TESTED_NO_SAFE_TRIGGER` |

The cold request created 97 entries for Worker A. Repeating the request did
not recreate the same blocks, and SGLang reported 1,552 cached tokens, exactly
`97 * 16`. The same cold prefix then created an independent 97-entry view for
Worker B. Cold or zero-cache responses omit `cached_tokens` in this SGLang
version; omission is treated as unavailable or zero only where the workload
gate has established that interpretation.

The explicit restart incremented the Worker generation, invalidated all old
Worker A entries, and rebuilt entries only from post-restart events. A later
safe `/flush_cache` produced a real `AllBlocksCleared` event and cleared the
directory. `BlockRemoved` is decoded and covered by unit/integration tests, but
was not forced on a shared GPU server through OOM or eviction pressure.

## Reliability And Health

Each source owns an independent asynchronous ZMQ SUB task. The request path
never performs socket I/O. Health is tracked per Worker with sequence, lag,
generation, reconnect, malformed, oversized, and unknown-event counters.

Across all 36 active-policy matrix runs, both event sources remained healthy
and block-size verified. Recorded sequence gap, duplicate, and out-of-order
maxima were all zero. A libzmq connection transparently survived the controlled
Worker restart; no application-level reconnect error was emitted, so the
reconnect counter remained zero. This is not a claim that every network fault
has been tested.

Any unresolved sequence gap, stale/unhealthy source, generation mismatch,
block-size mismatch, tokenizer/model mismatch, or consumer exception makes the
exact context unusable and falls back to least-active. Shutdown cancels the
consumer task and closes the socket without touching the Worker.

## Shadow Gate

The sequential real-request shadow gate passed 32/32 requests across
no-shared, stable shared, multi-turn, and churn workloads. Predicted versus
reported cached-token mean absolute error, overprediction rate, underprediction
rate, and stale/fallback rate were all zero in this controlled gate.

The concurrent matrix exposed a different limitation: active-policy runs had
3,428 paired samples, mean run-level absolute error of 10.5 tokens,
overprediction occurrence of 55.9%, and underprediction occurrence of 0.8%.
The average error is below one verified 16-token block, but frequent positive
error indicates event/request ordering uncertainty under concurrency. Exact
event provenance is therefore retained, while the active performance gate
remains closed by default.

## Artifacts

The tracked aggregate is
`benchmark/examples/live_kv_4b_validation_summary.json`. Full request records,
GPU samples, runtime logs, and resumable state remain under ignored
`benchmark/results/` paths.
