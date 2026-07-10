# LLM-ServeLab V2 Design

## Positioning

LLM-ServeLab is a trace-driven, SLO-aware and KV-locality-aware multi-GPU LLM
serving system.

V2 is an experimental systems platform rather than a new model framework. Its
purpose is to make request routing, token scheduling, cache locality, SLO
behavior, and multi-GPU tradeoffs measurable and replaceable behind explicit
contracts.

## Scope

V2 keeps the existing FastAPI/OpenAI-compatible surface while separating five
responsibilities that are coupled in the current process:

```text
Clients / Trace Replay
        |
        v
FastAPI Gateway ----> Cluster Router ----> Worker / Engine Adapter
        |                    |                       |
        |                    |                       +--> vLLM or SGLang backend
        |                    |                       +--> Mini-SGLang token scheduler
        |                    |
        |                    +--> live worker load, SLO slack, real KV locality
        |
        +--> metrics, logs, traces <---------- all serving components

External Benchmark --------------------------------> Gateway
```

The gateway, router, engine scheduler, inference backend, benchmark, and
observability stack must remain independently testable. A backend integration
must not smuggle cluster routing policy into the gateway, and the cluster router
must not attempt token-level scheduling.

## Architectural Boundaries

| Boundary | Owns | Does not own |
| --- | --- | --- |
| FastAPI gateway | OpenAI protocol, validation, streaming, cancellation, auth hooks | GPU selection, batching, KV allocation |
| Cluster-level request routing | Worker selection, admission, SLO/locality-aware policy | Token batch construction, CUDA execution |
| Engine-level token scheduling | Prefill/decode scheduling, continuous batching, fairness, KV page pressure | Cross-worker placement, public HTTP API |
| Inference backend | Model execution, tokenizer contract, backend-specific cache/runtime adapter | Global routing policy, benchmark generation |
| Benchmark | Trace/synthetic load, arrival process, client metrics, result artifacts | Serving policy or production metrics state |
| Observability | Common metric/event schemas, traces, dashboards, experiment metadata | Scheduling decisions except through policy inputs |

## Cluster-Level Request Routing

The cluster router selects a model-compatible worker before execution begins.
Its policy input is a versioned worker snapshot containing:

- health, model revision, backend type, and GPU/NUMA placement;
- queued and running requests, prefill/decode load, and estimated service time;
- per-request SLO budget and remaining slack;
- live KV-cache capacity and real prefix-match metadata;
- topology cost for the worker's tensor/data parallel group;
- staleness timestamps and confidence for every reported signal.

The baseline policy should be deterministic least-load with admission control.
Later policies can combine load, SLO risk, and cache affinity. Routing decisions
must emit a reason code and the policy inputs used, so trace replay can explain
why a worker was chosen.

Real prefix locality is a required routing signal. A prefix hash or trie summary
must be derived from the actual worker cache state, not inferred only from a
simulator. Locality should be balanced against queueing and SLO risk: a cache hit
is not useful when the selected worker will miss the deadline.

## Engine-Level Token Scheduling

Token scheduling belongs inside an independent Mini-SGLang fork. That fork owns:

- continuous batching and batch mutation between decoding steps;
- prefill/decode mixing and chunked prefill policy;
- token-level fairness, starvation protection, and request cancellation;
- KV page allocation/eviction and cache-hit accounting;
- backend execution timing and scheduler state telemetry.

LLM-ServeLab consumes the fork through a narrow worker control/data-plane API.
It may configure policies and collect traces, but it must not duplicate the
token scheduler in the FastAPI process. The current Python FCFS queue remains a
test scaffold, not the V2 engine scheduler.

## Inference Backends

Backends implement a common capability contract: model identity, streaming,
tokenization accounting, cancellation, cache metadata, health, and optional
scheduler controls.

- vLLM and SGLang are the primary production-grade inference backends.
- SGLang plus the independent Mini-SGLang fork is the main path for scheduler
  research requiring token-level control.
- TransformersBackend is only a correctness baseline for small models and
  reference outputs. It is not a throughput target.
- MockBackend remains deterministic and dependency-light for API, routing, and
  failure-path tests. It must never be presented as performance evidence.

Backend-specific details stay behind adapters. A policy should consume common
load/cache signals and capability flags rather than import vLLM or SGLang types.

## Prefix Cache Model

The Prefix Cache Simulator is an auxiliary model for offline policy design,
counterfactual replay, and capacity planning. It can estimate reuse under policy
variants, but it is not the source of truth for online routing.

Online workers must report real cache occupancy, prefix matches, evictions, and
metadata age. The router may fall back to load-only routing when locality data
is stale or unavailable; it must label that fallback explicitly.

## Benchmark

The benchmark remains an external client and will be refactored incrementally,
not embedded into the serving process. Its V2 responsibilities are:

- synthetic and trace-driven workloads with reproducible seeds;
- open-loop and closed-loop arrival models;
- streaming and non-streaming OpenAI-compatible requests;
- TTFT, TPOT, E2E, throughput, error, timeout, and SLO-attainment metrics;
- per-request routing/cache outcome correlation using returned or traced IDs;
- experiment manifests containing code revision, hardware, backend, model,
  policy, topology, and workload parameters.

Result formats must be versioned. Raw request records stay separate from compact
summaries, and generated result directories must not be committed by default.

## Observability

V2 uses three complementary signals:

- Prometheus metrics for bounded-cardinality service health and SLO summaries;
- structured events for routing, scheduler, cache, and lifecycle decisions;
- distributed traces linking gateway request IDs to worker and backend spans.

Minimum metrics include queue delay, TTFT, inter-token latency/TPOT, E2E,
prefill/decode tokens, active sequences, KV occupancy, prefix-hit tokens,
evictions, route decisions, admission rejects, cancellations, and worker health.
Request IDs, prefix hashes, and model revisions belong in traces/events rather
than high-cardinality Prometheus labels.

## Request Lifecycle

1. The gateway validates the OpenAI request and assigns a stable request ID.
2. The router computes SLO budget and selects a healthy compatible worker using
   load, topology, and real KV-locality signals.
3. The worker admits or rejects the request based on current engine capacity.
4. The Mini-SGLang scheduler performs token-level scheduling and reports actual
   queue/cache/execution events.
5. The backend streams tokens through the worker and gateway without changing
   request identity.
6. Completion, cancellation, timeout, or failure closes all spans and updates
   bounded metrics.

## Compatibility and Migration Rules

The following are retained during V2 migration:

- the FastAPI gateway and OpenAI-compatible chat endpoint;
- MockBackend for deterministic tests only;
- the existing benchmark surface, when present, with later internal refactoring;
- health and Prometheus endpoints;
- current tests as regression coverage.

No existing feature is deleted merely to simplify the new architecture. New
components enter behind interfaces and feature flags, with the current mock/FCFS
path kept as a local test profile.

## Runtime Isolation

V2 separates the control plane from GPU worker software stacks:

- the host `llm-servelab` conda environment runs the gateway, router, benchmark
  client, report generation, and control-plane observability;
- pinned Docker images run vLLM workers, SGLang workers, the Mini-SGLang Engine
  Lab, and their CUDA/PyTorch/Triton dependencies.

Docker daemon and GPU passthrough are verified on the current host. The open
work is not installing Docker; it is converting historical mutable images into
reproducible worker images and validating each against host driver 535.146.02.

Worker manifests must identify image repository, immutable tag, digest, PyTorch,
CUDA runtime, backend version, and scheduler commit. `latest` is forbidden for
benchmark baselines. They must also specify GPU/NUMA placement, shared-memory
size, mounts, and network mode.

The host PATH's CUDA 9.1 nvcc must not enter worker builds or runtime discovery.
Containers bring their own user-space CUDA stack, while the host driver remains
the compatibility boundary exposed by NVIDIA Container Toolkit.

## Delivery Phases

1. Contracts and traces: define router/worker/backend schemas, stable IDs, and
   versioned experiment artifacts.
2. Benchmark baseline: land or restore the asynchronous benchmark, add trace
   replay, arrival models, and SLO metrics.
3. Real backends: build pinned Docker worker images, add the Transformers
   correctness baseline, then vLLM/SGLang adapters with capability and telemetry
   contracts.
4. Locality-aware routing: report live cache state and evaluate load-only versus
   locality/SLO-aware policies.
5. Engine research: integrate the independent Mini-SGLang fork and token-level
   scheduler experiments.
6. Multi-GPU evaluation: add topology-aware worker groups, failure tests, and
   reproducible comparisons on the documented hardware baseline.

Each phase must preserve the mock path and pass unit/integration tests before it
becomes the default experimental profile.
