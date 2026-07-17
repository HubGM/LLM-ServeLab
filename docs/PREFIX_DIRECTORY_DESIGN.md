# Prefix Directory Design

## Purpose And Boundary

KV-aware cluster routing needs a conservative answer to: which healthy Worker
is likely to hold the longest reusable prefix for this tokenized request? The
Prefix Directory provides that answer without reaching into the engine
scheduler. The Gateway chooses a Worker; SGLang still owns page allocation,
RadixCache eviction, batching, prefill, and decode scheduling inside that
Worker.

Prompt 4A introduced the shadow-only directory. Prompt 4B added a live exact
event source and experimental active policies. Round-robin or least-active
still makes the formal decision unless an explicit shadow/canary/active Prompt
4B config is selected. Live prefix routing remains disabled in the default
server configuration.

## Token Block Hash Chain

`TokenBlockHasher` consumes backend-compatible tokenizer token IDs. It uses a
versioned, deterministic canonical JSON encoding and SHA-256 by default. Each
full block includes:

- schema version and full parent digest;
- full token IDs for this block, used only in memory while hashing;
- normalized model ID and tokenizer fingerprint;
- optional LoRA and multimodal fingerprints;
- a one-way tenant-salt fingerprint;
- configured block size.

Block zero has no parent. Every later digest includes the complete previous
digest, so changing an ancestor changes all descendants. Python's randomized
`hash()` is never used. Full digests remain internal directory keys; snapshots
show only 8-12 hexadecimal characters.

Only complete blocks are reusable. A trailing partial block contributes to
`partial_block_tokens` but has no cache hash and no matched-token credit unless
a future verified backend explicitly supports partial-block reuse.

## Tokenizer Compatibility

`TokenizerFingerprint` covers tokenizer class, tokenizer configuration,
vocabulary, chat template, special-token map, and normalized model ID. Each
large component is represented by a deterministic digest. A tokenizer name
alone is not a compatibility key. The live shadow API accepts an async
backend-compatible tokenizer wrapper; it does not use whitespace or dummy
tokenization as a substitute.

## Directory Model

The directory maps a full block digest to one or more `WorkerBlockPresence`
records and maintains a reverse Worker index. A presence includes source,
confidence, first/last seen times, expiry, Worker generation, model/tokenizer/
tenant fingerprints, block size, and optional event sequence.

Supported evidence sources are:

| Source | Meaning | Default confidence |
| --- | --- | ---: |
| EXACT_EVENT | Verified block lifecycle event | 1.00 |
| WORKER_METRIC | Aggregate utilization only; never inserts a block | 0.00 |
| OBSERVED_COMPLETION | Request completed on a Worker | 0.65 |
| PREDICTED_INSERTION | Cache insertion hypothesis | 0.40 |
| TRACE_REPLAY | Offline simulation only | 0.80 |
| UNKNOWN | No usable evidence | 0.00 |

Lower-confidence evidence cannot overwrite a live higher-confidence record.
An EXACT_EVENT delete can remove any matching record. TTL cleanup, global
capacity, and last-seen LRU bound stale data and memory. Worker-down cleanup
removes its reverse index. A generation change clears old entries; generation,
model, tokenizer, tenant, or block-size mismatch prevents a lookup hit.

Operations are protected by `asyncio.Lock` and remain in-memory. Lookup does no
network or disk I/O. Snapshot output is redacted and contains neither prompt,
token IDs, salt, nor full block digest.

## Consecutive Prefix Matching

The directory reports both set overlap and reusable consecutive overlap. Only
the latter may influence a future router. If blocks 0 and 1 exist, block 2 is
missing, and block 3 exists, the reusable result is two blocks. Block 3 counts
only as set overlap. Expired or incompatible entries are ignored.

`PrefixMatchResult` reports full/partial block counts, consecutive blocks,
matched tokens, ratio, first missing block, set overlap, evidence quality,
directory mode, stale entries ignored, and Worker ID.

## Events And Approximation

`KVEventSource` defines `start`, `stop`, `health`, async `events`, and
`snapshot`. Implementations are:

- `NoopKVEventSource`: disabled and empty;
- `ApproximateKVEventSource`: emits short-lived completion hypotheses;
- `SGLangKVEventSource`: consumes the verified SGLang ZMQ multipart protocol
  on an independent task and bridges native lifecycle events to exact directory
  insert, remove, and clear operations.

`KVEventProcessor` deduplicates event IDs, rejects out-of-order sequences,
handles create/remove/reset/clear/snapshot boundaries, and applies source-
appropriate TTL. Approximate completion does not prove that a block survived
allocation or eviction.

## Shadow Flow

For every enabled fleet request:

1. The existing policy selects and atomically acquires the actual Worker.
2. Shadow hashes the real tokenizer IDs and looks up every healthy Worker.
3. It ranks by consecutive matched tokens, active requests, then Worker ID.
4. It records agreement, potential additional matched tokens, confidence, and
   a bounded safe reason code.
5. The request is forwarded to the original Worker regardless of the result.

The analysis has a deadline. Timeout, tokenizer failure, or directory failure
returns a skipped/error result and does not fail the request. Success may add a
short-lived predicted completion observation. Headers and metrics contain no
request ID, prompt, token IDs, salt, or block digest.

## Metrics

Prefix metrics use only bounded labels: Worker ID, evidence source, event type,
outcome, eviction reason, directory mode, actual policy, and agreement. Block
hash, request/session ID, prompt, and tenant salt are forbidden labels.

## Tenant And Security Model

Deployments should use one directory isolation domain per tenant and a distinct
`tenant_cache_salt` in the hash. Different salts cannot match. Salt is one-way
fingerprinted before canonical hashing and is never exposed. Directory
generation can be rotated to invalidate state.

The directory is telemetry, not an authorization boundary. It does not replace
tenant authentication or access control. A deployment that does not supply a
tenant-specific salt belongs to one explicit default isolation domain and must
not mix tenants there.

## Live Prompt 4B Interface

The fixed SGLang runtime publishes topic, unsigned big-endian sequence, and a
msgpack `EventBatch` as three ZMQ frames. `BlockStored`, `BlockRemoved`, and
`AllBlocksCleared` are supported. The live gate verified `BlockStored`, safe
clear, restart generation invalidation, and a runtime block size of 16.
`BlockRemoved` is wire/unit verified but was not forced through an unsafe live
eviction test on the shared server.

Only healthy, gap-free, compatible exact evidence may influence
`PrefixAffinityRouter` or `LoadAndPrefixRouter`. Approximate evidence remains
shadow-only. Any stale source, unresolved sequence gap, unverified block size,
generation/model/tokenizer/tenant mismatch, overload, timeout, or exception
falls back to least-active. See `LIVE_KV_EVENT_VALIDATION.md` for protocol and
gate evidence and `PREFIX_ROUTER_DESIGN.md` for the active algorithms.
