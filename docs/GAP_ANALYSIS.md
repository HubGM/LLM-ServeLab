# LLM-ServeLab V2 Gap Analysis

## Audited Baseline

This analysis is based on `v0.1-skeleton` at commit `a474fa2` and the code present
when `refactor/servelab-v2` was created.

The current repository provides:

- a FastAPI OpenAI-compatible chat endpoint with streaming and non-streaming
  responses;
- an in-process MockBackend;
- an asyncio RequestQueue and request-level FCFS scheduler;
- basic process-local Prometheus counters, gauges, and latency histograms;
- four tests covering health, both chat modes, and FCFS ordering.

The audit found no `benchmark/` directory, benchmark tests, or benchmark feature
commit in the current repository. Therefore the conditional Prompt 2 commit was
not created. The asynchronous benchmark must be landed or recovered before the
V2 benchmark can be described as an existing implementation.

## Gap Matrix

| Area | Current state | V2 target | Main gap |
| --- | --- | --- | --- |
| API gateway | FastAPI directly constructs one local engine | Stateless gateway forwarding to a router/worker plane | Protocol and execution ownership are coupled |
| Cluster routing | None | SLO-, load-, topology-, and KV-locality-aware worker selection | No worker registry, route policy, admission, or route telemetry |
| Engine scheduling | Request-level FCFS; dequeued batches are processed serially | Token-level continuous batching in Mini-SGLang fork | No prefill/decode scheduler, fairness, or KV pressure control |
| Inference backend | MockBackend only | vLLM/SGLang primary; Transformers correctness baseline | No tokenizer/model runtime, cancellation, or capability contract |
| Multi-GPU | None | Topology-aware worker and parallel groups | No process model, placement, NCCL, or failure handling |
| KV cache | None | Real cache metadata participates in routing and scheduling | No cache pages, prefix index, occupancy, hit, or eviction events |
| Prefix simulator | None | Auxiliary offline/shadow model | Simulator and calibration workflow are absent |
| Benchmark | Not present in audited tree | Async synthetic/trace load generator with SLO metrics | Prompt 2 implementation is missing from repository |
| Observability | Request count, latency, tokens, queue, inflight | Metrics plus structured events and distributed traces | No TTFT/TPOT, routing, cache, scheduler, or experiment metadata |
| Configuration | One YAML file for local mock server | Versioned deployment/policy/backend configuration | No worker inventory, policy schema, or config validation boundaries |
| Reliability | Basic engine shutdown | Backpressure, cancellation, retry boundaries, worker health | No overload/admission model or distributed failure semantics |
| Testing | Four local unit/API tests | Contract, concurrency, backend, routing, trace, and failure tests | No real backend or multi-worker coverage |
| Container runtime | Docker/GPU passthrough works; historical mutable images exist | Pinned, reproducible worker images and launch manifests | No digest-pinned ServeLab workers or automated compatibility matrix |

## Detailed Findings

### Gateway and lifecycle

`servelab.server.app` hard-codes MockBackend and FCFSScheduler construction. The
HTTP layer invokes `LLMEngine` directly, so a future cluster router cannot be
inserted without first defining a gateway-to-router request/stream contract.
Cancellation and client disconnect behavior are not explicitly propagated to
queued or running jobs.

### Scheduler semantics

`max_batch_size` controls how many jobs are dequeued, but `_worker_loop` awaits
each `_process_job` serially. This is not batching at the model/token level and
does not model continuous batching. The scheduler has no request cost estimate,
deadline, prefill/decode distinction, fairness state, or cache pressure signal.

This implementation should remain as deterministic test scaffolding. V2 token
scheduling belongs in the independent Mini-SGLang fork.

### Backend contract

The current backend interface exposes only an async token iterator. V2 needs
capabilities for model/tokenizer identity, health, cancellation, usage accounting,
cache metadata, backend metrics, and optional scheduler controls. These should be
added as versioned contracts before integrating vLLM or SGLang.

TransformersBackend should validate request/response correctness on small models
only. Performance claims must use vLLM/SGLang under explicit hardware and runtime
metadata.

### KV locality

There is no KV-cache implementation or prefix identity in request state. A V2
router therefore has no real locality signal. The first online locality milestone
must expose actual worker prefix matches and metadata freshness; a simulator can
then be calibrated against those observations.

### Benchmark

The audited repository does not contain the stated initial benchmark. Before V2
policy work, land a minimal asynchronous client with per-request records, TTFT,
TPOT, E2E, throughput, errors/timeouts, synthetic workloads, and versioned result
artifacts. Then extend it with trace replay and open-loop arrival processes.

### Observability

Current Prometheus metrics are useful for smoke tests but insufficient for
distributed experiments. V2 needs a shared timestamp model and stable request ID
across gateway, router, worker, scheduler, and backend. High-cardinality routing
and cache details belong in structured events/traces, not metric labels.

### Hardware and environment

The host is suitable for multi-GPU experiments but has important setup risks:

- 10 RTX A6000 GPUs span two NUMA nodes with cross-socket `SYS` links;
- no active NVLink is detected;
- the driver advertises CUDA 12.2 and `/usr/local/cuda` is CUDA 12.1, while PATH
  selects a CUDA 9.1 `nvcc`;
- the project environment has no PyTorch or NCCL;
- Ubuntu 18.04 is old enough to constrain newer backend/container dependencies;
- Prometheus and Grafana servers are not installed.

Docker is installed and operational: Client/Server 20.10.21, Compose v2.18.1,
NVIDIA Container Toolkit 1.13.5, and an all-GPU CUDA-container smoke test passed.
Historical Mini-SGLang containers and `miles-img` are recoverable. The remaining
container gaps are reproducibility and operations: the image uses `latest`, has
no repository digest, its mounted source tree is dirty, default `/dev/shm` is
only 64 MiB, and `/var/lib/docker` sits on a root filesystem that is 98% full.

No system packages need to be changed for the next step. Validate and pin
vLLM/SGLang worker images against driver 535.146.02, keep host control-plane
dependencies in conda, and keep GPU runtime dependencies inside containers.

## Preserve, Refactor, Replace

| Component | Decision |
| --- | --- |
| FastAPI schemas and streaming surface | Preserve; put routing behind it |
| MockBackend | Preserve for deterministic tests only |
| RequestQueue/FCFS | Preserve as local test profile |
| Prometheus endpoint | Preserve and extend through an observability contract |
| Benchmark | Preserve API/results when landed; refactor incrementally |
| Local `LLMEngine` as production engine | Replace with worker/backend adapter path |
| TransformersBackend as performance path | Reject; use only as correctness baseline |
| Prefix simulator as online truth | Reject; use only as auxiliary model |

## Recommended Work Order

1. Land the missing initial asynchronous benchmark and freeze its result schema.
2. Define gateway-router-worker contracts, stable request IDs, cancellation, and
   structured lifecycle events.
3. Add a multi-worker MockBackend harness to test routing, SLO, stale metadata,
   and failures without GPUs.
4. Convert a verified local GPU image into an immutable, digest-pinned worker
   baseline; add TransformersBackend for correctness, then vLLM/SGLang adapters.
5. Export real KV locality from workers and compare load-only, locality-only, and
   SLO-aware routing using trace replay.
6. Integrate the independent Mini-SGLang fork for token scheduling experiments.
7. Run topology-aware multi-GPU evaluations within one NUMA group before testing
   cross-socket configurations.

## V2 Entry Criteria

The project should not claim the V2 architecture is implemented until it has:

- at least two independently addressable workers behind a router;
- one primary real backend (vLLM or SGLang);
- live KV-locality input to routing with freshness/fallback semantics;
- token scheduling experiments implemented in the Mini-SGLang fork;
- trace-driven benchmark replay with SLO metrics and reproducible manifests;
- correlated gateway/router/worker/cache observability;
- tests for overload, cancellation, stale state, worker failure, and routing
  determinism.
