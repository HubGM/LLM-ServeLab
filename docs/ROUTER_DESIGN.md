# Router Design

## Scope

The ServeLab router is a cluster-level Gateway component. It selects a worker
before a request is forwarded. It is separate from the SGLang engine scheduler,
which controls prefill/decode work and batching inside one worker process.

Prompt 3B implements only static registration, health filtering,
round-robin, least-active, and one pre-output failover. It does not inspect or
persist request prompts, prefixes, sessions, or model paths in metrics.

Prompt 4A added optional shadow prefix analysis. Prompt 4B adds real SGLang KV
event ingestion plus experimental prefix-affinity and load-and-prefix policies.
`PREDICTED_INSERTION` and `TRACE_REPLAY` entries remain shadow-only; active
policies require healthy, compatible `EXACT_EVENT` evidence. The default
configuration still selects least-active without live prefix routing because
the Prompt 4B no-shared-prefix performance gate did not pass.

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

`RoutingDecision` carries only selected Worker ID, policy, candidate count,
monotonic decision time, and a safe reason code. Live prefix features remain
outside high-cardinality labels and preserve the same Registry acquisition and
streaming lifecycle.

Prompt 4B verified SGLang event transport, 16-token runtime blocks,
tokenizer/model identity, Worker generation invalidation, and tenant-isolated
hashing. Prefix-affinity ranks consecutive exact matches with least-active
tie-breaking and load guards. Load-and-prefix estimates uncached prefill,
decode, queue/load, stale/confidence, and error time in seconds. Both have a
bounded decision deadline and least-active fallback.

The active policies are available only in explicit experiment configs. The
real event, shadow, and canary mechanics gates passed, but the repeated matrix
showed no general stable benefit and a no-shared-prefix TTFT regression. See
`PREFIX_ROUTER_DESIGN.md` and `PREFIX_ROUTING_EXPERIMENT.md`.

## Predicted-Latency Shadow

Prompt 5A adds a separate predicted-latency sidecar after the actual routing
decision. The ordering is fixed:

1. health-filter candidates;
2. least-active selects the actual Worker;
3. Registry acquisition increments the actual Worker's active count;
4. the predictor reads the prepublished immutable feature directory;
5. candidate TTFT/E2E/SLO predictions are recorded;
6. the request still goes to the least-active Worker.

The predictor has no Registry acquisition API and exceptions are swallowed at
the shadow boundary. Only the selected Worker's completed request becomes a
training and error label. Unselected candidates remain unlabeled predictions;
there is no counterfactual ranking-accuracy claim.

The feature is disabled in the default configuration and constrained to
`routing_mode: shadow` by config validation. Prompt 5A's chronological offline
quality gate failed, so the real GPU shadow matrix was not started and active
predicted-latency routing is not permitted. See `PREDICTED_LATENCY_DESIGN.md`,
`PREDICTOR_OFFLINE_REPLAY.md`, and `PREDICTOR_SHADOW_EXPERIMENT.md`.
