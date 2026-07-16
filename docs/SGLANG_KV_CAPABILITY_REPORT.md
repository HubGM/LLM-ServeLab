# SGLang KV Capability Report

## Probe Boundary

Prompt 4A inspected only local image
`sha256:6e0b9f24bcf75cbe3ea72f22340eb9e85838220f3453a9044f419120e5ce79c6`
(SGLang 0.5.6.post2). The probe container was project-labelled, had no GPU,
used `--network none` and a read-only root filesystem, and was removed
automatically. It did not mount a model, start a server, or download data.

The classifications below distinguish source and CLI inspection from a live
model-backed protocol test. Prompt 4A did not enable these features on an
existing Worker.

## Capability Matrix

| Capability | Classification | Evidence and limit |
| --- | --- | --- |
| Radix prefix cache | SUPPORTED_AND_VERIFIED | CLI contains `--disable-radix-cache`; `RadixCache` is present. Verification is source/CLI only. |
| KV block store/remove/clear events | PRESENT_BUT_UNVERIFIED | `BlockStored`, `BlockRemoved`, and `AllBlocksCleared` are emitted by `RadixCache`; no live Worker event was consumed. |
| ZMQ KV event transport | PRESENT_BUT_UNVERIFIED | `--kv-events-config` accepts `null` or `zmq`; the ZMQ publisher uses PUB plus optional ROUTER replay. No endpoint was opened in 4A. |
| Ordered/replayable delivery | PRESENT_BUT_UNVERIFIED | Publisher frames contain a monotonic sequence and an in-memory replay buffer. End-to-end loss/reconnect behavior was not exercised. |
| Aggregate prefix cache hit metric | PRESENT_BUT_UNVERIFIED | `sglang:cache_hit_rate` and prefill cached-token counters exist behind `--enable-metrics`. Current baseline Workers did not enable them. |
| Per-request matched/cached tokens | PRESENT_BUT_UNVERIFIED | `--enable-cache-report` and response-side `cached_tokens` fields exist. Gateway parsing and runtime semantics are not verified. |
| Worker KV utilization | PRESENT_BUT_UNVERIFIED | Scheduler metrics contain token usage, active/total KV capacity, and prefix hit rate. They are aggregate, not block-presence proof. |
| Active backend page size | REQUIRES_WORKER_CHANGE | Source defaults `page_size` to 1 and may change it for attention backends. There is no verified value from the E1/E2 running Worker. |
| Tenant/model/tokenizer identity in native events | NOT_FOUND | Native events do not carry the complete ServeLab compatibility and tenant-isolation key. A trusted adapter must attach verified metadata. |
| Worker restart generation in native events | NOT_FOUND | Endpoint identity and external lifecycle state must supply generation/reset semantics. |
| ServeLab live SGLang consumer | REQUIRES_WORKER_CHANGE | 4A intentionally ships `SGLangKVEventSourceStub`, whose health is `UNSUPPORTED`; it does not fabricate events. |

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
replace it. Because Prompt 4A did not start a model Worker or inspect a live
scheduler, the active baseline value is not operationally verified. ServeLab
therefore uses an experimental 16-token block in replay and marks it
`ESTIMATED`. It must be replaced by a runtime-verified value before exact
integration.

## Prompt 4A Mode

Prompt 4A uses APPROXIMATE completion observations for optional live shadow
analysis and TRACE_REPLAY evidence for offline evaluation. Neither represents
the real contents of a Worker KV cache. Approximate entries use short TTLs and
are invalidated by Worker generation changes.

Enabling exact SGLang events later requires a controlled Worker launch with KV
publishing and metrics flags, a read-only protocol adapter, endpoint security,
sequence/replay validation, generation handling, and compatibility metadata.
Those are Prompt 4B prerequisites, not claims made by this report.
