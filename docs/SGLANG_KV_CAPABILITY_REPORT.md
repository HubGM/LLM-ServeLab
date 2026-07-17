# SGLang KV Capability Report

## Probe Boundary

Prompt 4A inspected only local image
`sha256:6e0b9f24bcf75cbe3ea72f22340eb9e85838220f3453a9044f419120e5ce79c6`
(SGLang 0.5.6.post2). The probe container was project-labelled, had no GPU,
used `--network none` and a read-only root filesystem, and was removed
automatically. It did not mount a model, start a server, or download data.

The classifications below preserve the Prompt 4A probe boundary and include
the subsequent Prompt 4B live result where noted.

## Capability Matrix

| Capability | Classification | Evidence and limit |
| --- | --- | --- |
| Radix prefix cache | SUPPORTED_AND_VERIFIED | CLI contains `--disable-radix-cache`; `RadixCache` is present. Verification is source/CLI only. |
| KV block store/remove/clear events | LIVE_PARTIALLY_VERIFIED | Prompt 4B consumed real `BlockStored` and `AllBlocksCleared`. `BlockRemoved` is wire/unit verified but was not forced through unsafe eviction pressure. |
| ZMQ KV event transport | LIVE_VERIFIED | Prompt 4B consumed the real three-frame topic/sequence/msgpack stream from two Workers. |
| Ordered/replayable delivery | LIVE_PARTIALLY_VERIFIED | Sequence parsing, zero-gap operation, and restart survival were verified. An induced network-gap replay test was not performed. |
| Aggregate prefix cache hit metric | LIVE_VERIFIED_AGGREGATE_ONLY | Prompt 4B enabled metrics and used counters directionally. They remain aggregate rather than block-presence proof. |
| Per-request matched/cached tokens | LIVE_VERIFIED_WHEN_NONZERO | A repeated request reported 1,552 cached tokens. This version omits the detail when the value is zero. |
| Worker KV utilization | PRESENT_BUT_UNVERIFIED | Scheduler metrics contain token usage, active/total KV capacity, and prefix hit rate. They are aggregate, not block-presence proof. |
| Active backend page size | LIVE_VERIFIED | Both Prompt 4B Workers emitted and used a 16-token runtime block size. |
| Tenant/model/tokenizer identity in native events | NOT_FOUND | Native events do not carry the complete ServeLab compatibility and tenant-isolation key. A trusted adapter must attach verified metadata. |
| Worker restart generation in native events | ADAPTED_EXTERNALLY | Native events omit it; ServeLab increments generation and invalidates old Worker entries on verified lifecycle restart. |
| ServeLab live SGLang consumer | LIVE_VERIFIED | `SGLangKVEventSource` runs an independent bounded ZMQ consumer and updates the exact directory. |

## Event Protocol Observed In Source

`BlockStored` carries one page hash, its parent hash, page token IDs, page size,
and optional LoRA ID. Store events are emitted once per `page_size` chunk;
remove events carry the corresponding hash. The publisher serializes batches
with msgspec and sends ZMQ multipart frames containing topic, sequence, and
payload. Optional replay serves buffered batches starting at a requested
sequence.

The native event includes token IDs. A future consumer must transform them in
memory and must never log or persist them. Native integer hashes are also not
the same schema as ServeLab's tenant-isolated SHA-256 chain, so they cannot be
silently mixed in one directory.

## Block Size Decision

The code-level default page size is 1, but backend-specific initialization may
replace it. Prompt 4A therefore marked replay's 16-token block `ESTIMATED`.
Prompt 4B subsequently verified 16 from both live Workers and now marks the
active exact source `BACKEND_VERIFIED`. Replay evidence remains distinct from
live exact evidence even when the numeric block size is the same.

## Prompt 4A Mode

Prompt 4A uses APPROXIMATE completion observations for optional live shadow
analysis and TRACE_REPLAY evidence for offline evaluation. Neither represents
the real contents of a Worker KV cache. Approximate entries use short TTLs and
are invalidated by Worker generation changes.

Prompt 4B completed a controlled Worker launch with publishing and metrics,
bounded protocol adaptation, endpoint isolation, sequence health, generation
handling, and compatibility metadata. See `LIVE_KV_EVENT_VALIDATION.md` for
the live evidence and its remaining replay/eviction limitations. The active
routing performance gate remains a separate concern and is documented in
`PREFIX_ROUTING_EXPERIMENT.md`.
