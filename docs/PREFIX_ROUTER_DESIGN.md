# Live Prefix Router Design

## Modes And Safety Boundary

The live prefix controller supports `shadow`, `canary`, and `active` modes.
ServeLab's default configuration keeps live events and active prefix routing
disabled. Least-active remains the production fallback and the default formal
router.

Only `EXACT_EVENT` entries from a healthy, block-size-verified source are
eligible for active decisions. Approximate completion and trace replay remain
shadow-only. Request tokenization, directory lookup, and routing have a bounded
deadline; any exception or timeout returns to least-active. The selected
Worker is latched before upstream streaming starts and never changes after
response bytes are emitted.

## Prefix-Affinity

`PrefixAffinityRouter` performs the following steps:

1. Keep only healthy Worker candidates.
2. Require usable event health and compatible generation, model, tokenizer,
   tenant domain, and runtime block size.
3. Compare consecutive reusable full blocks, not arbitrary set overlap.
4. Select the Worker with the largest matched-token count.
5. Break equal matches by lower active requests and stable Worker ID.
6. Fall back to least-active when all matches are zero or context is unusable.

The best prefix Worker is rejected when active requests, waiting requests, KV
utilization, or recent error rate exceeds configured protection thresholds.
This prevents cache locality from overriding an obviously overloaded Worker.

## Load-And-Prefix

`LoadAndPrefixRouter` minimizes an interpretable estimate in seconds:

```text
uncached_prefill_tokens = max(0, prompt_tokens - matched_prefix_tokens)
prefill_seconds = uncached_prefill_tokens / prefill_tokens_per_second
decode_seconds = expected_output_tokens / decode_tokens_per_second
load_seconds = active_requests * active_request_cost_seconds
             + waiting_requests * queue_cost_seconds
estimated_cost = prefill_seconds + decode_seconds + load_seconds
               + stale_or_confidence_penalty_seconds
               + recent_error_penalty_seconds
```

All rates and costs have explicit units. Missing throughput calibration causes
a cold-start least-active fallback. Bounded reason codes describe selection or
fallback; per-request floating-point costs are sampled only into private
diagnostic records and never become Prometheus labels.

## Event Health And Fallbacks

Active exact routing is disabled for a request when any of these holds:

- source state is stale, unhealthy, starting, or stopped;
- sequence loss remains unresolved;
- runtime block size is unverified or inconsistent;
- Worker generation, model, tokenizer, or tenant domain is incompatible;
- no Worker has a reusable prefix;
- the preferred Worker exceeds a load or error protection threshold;
- tokenizer, directory, or router exceeds the decision budget;
- the controller or event consumer raises an exception.

All fallbacks preserve Registry acquisition, health filtering, one pre-output
failover, accounting, and stream immutability from the baseline router.

## Canary Controller

Canary assignment uses a deterministic SHA-256 bucket over the stable session
key. A default 5% bucket uses the experimental router while the remainder uses
least-active. Sessions remain sticky without storing the source session value.
The guard automatically disables canary routing when its bounded error,
timeout, or SLO window exceeds configured thresholds.

The live canary smoke gate completed 200/200 requests with zero errors. Nine
requests, or 4.5%, entered the configured 5% canary and the guard remained
enabled. This verifies mechanics, not a performance win. The subsequent matrix
failed the broader no-regression gate, so active prefix routing remains off.

## Metrics

Metrics expose only bounded labels. They include source state, sequence gaps,
duplicates, out-of-order events, event lag, verified block size, decision
latency, policy/reason counts, fallback counts, and affinity overrides. Prompts,
request/session IDs, token IDs, salts, hashes, and floating-point cost values
are forbidden labels.

## Current Decision

Real KV event ingestion and exact directory lifecycle are enabled as an
experimental capability. `prefix_affinity` and `load_and_prefix` are available
only through explicit Prompt 4B experiment configs. They are not enabled in
`configs/server.yaml` because the three-repeat matrix did not demonstrate a
general statistically stable benefit and showed a clear no-shared-prefix TTFT
regression.

Prompt 4C-O G1 retained this decision after a stricter optimized-path gate.
The new path removed active live-shadow work and skipped full prefix matching
and cost evaluation on first-block misses. Nevertheless, run-level Router p95
was 5.7-12.8 ms for the two active policies, above the 5 ms budget, and
prefix-affinity regressed L20 TTFT p95. Both policies therefore failed G1.
Least-active remains the default, active KV routing remains off, and the G2
benefit matrix is not authorized. See `KV_ROUTER_HOT_PATH_PROFILE.md` and
`KV_ROUTING_G1_GATE.md` for the calibration, event-delay, and gate evidence.
