# Router Design

## Scope

The ServeLab router is a cluster-level Gateway component. It selects a worker
before a request is forwarded. It is separate from the SGLang engine scheduler,
which controls prefill/decode work and batching inside one worker process.

Prompt 3B implements only static registration, health filtering,
round-robin, least-active, and one pre-output failover. It does not inspect or
persist request prompts, prefixes, sessions, or model paths in metrics.

Prompt 4A adds optional shadow prefix analysis. The existing policy still
selects and acquires the real Worker first. Shadow then computes a
counterfactual best-prefix Worker with a bounded deadline and cannot replace
the selection. `PREDICTED_INSERTION` and `TRACE_REPLAY` directory entries are
not real KV cache state and must remain shadow-only.

## Selection Policies

`round_robin` sorts HEALTHY worker IDs and advances a private counter. It is
deterministic, does not use global random state, skips non-HEALTHY workers, and
lets a recovered worker re-enter the candidate set.

`least_active` selects the HEALTHY worker with the smallest active request
count. Equal counts use worker ID as a stable tie-breaker. Registry acquisition
is lock-protected: the count is increased before the upstream request is
opened, decremented after success, failure, timeout, cancellation, or upstream
stream close, and clamped at zero.

## Health And Failover

The background monitor owns shared worker clients and performs health and
readiness checks with bounded timeout. A worker requires consecutive successful
checks to become HEALTHY. It requires the configured number of failures before
the circuit opens as UNHEALTHY; intermediate failures are DEGRADED.

The Gateway may choose one alternate HEALTHY worker only if the first upstream
connection fails before any response bytes are returned. Once a streaming
response begins, retrying would duplicate or reorder output, so the stream is
closed and the error is reported without switching workers.

## Extension Boundary

`RoutingDecision` carries only selected worker ID, policy, candidate count,
monotonic decision time, and a safe reason code. Future KV-locality and
prefix-aware policies can add cache-locality features outside this decision
record while preserving the same Registry acquisition and streaming lifecycle.

The Prompt 4A interface exposes consecutive matched tokens, confidence,
directory mode, estimated uncached prefill tokens, and current active requests.
Prompt 4B may build a real load-and-prefix policy only after exact SGLang event
transport, live page size, tokenizer/model identity, Worker generation, and
tenant isolation are verified. Until then, no TTFT or throughput improvement
is claimed.
