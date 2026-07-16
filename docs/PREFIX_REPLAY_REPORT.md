# Prefix Replay Report

## Method

The CPU-only replay uses two simulated Workers, a 16-token `ESTIMATED` block,
fixed synthetic token-ID traces, and deterministic seeds. It compares
round-robin, least-active, and ideal prefix-affinity under TRACE_REPLAY and
PREDICTED_INSERTION evidence. The latter is explicitly approximate.

Validation suite seeds are 4301-4304. Each scenario has 48 requests of 128
tokens. The tracked aggregate is
`benchmark/examples/prefix_replay_summary.json`; larger individual outputs are
gitignored under `benchmark/results/`. Repeating the entire suite produced the
same file digest.

## Results

Values below use TRACE_REPLAY evidence. Approximate mode produced the same
simulated locality because it replays identical insertions, but confidence and
directory mode remain distinct.

| Scenario / policy | Matched token ratio | Directory hit rate | Shadow agreement | Better-worker rate | Estimated additional tokens | Evictions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| shared / round-robin | 0.719 | 0.958 | 0.500 | 0.021 | 96 | 0 |
| shared / least-active | 0.719 | 0.958 | 0.979 | 0.021 | 96 | 0 |
| shared / ideal affinity | 0.734 | 0.979 | 1.000 | 0.000 | 0 | 0 |
| multi-turn / round-robin | 0.484 | 0.958 | 0.750 | 0.021 | 48 | 0 |
| multi-turn / least-active | 0.427 | 0.958 | 0.646 | 0.354 | 400 | 0 |
| multi-turn / ideal affinity | 0.492 | 0.979 | 1.000 | 0.000 | 0 | 0 |
| prefix churn / round-robin | 0.000 | 0.000 | 0.521 | 0.000 | 0 | 320 |
| restart / round-robin | 0.703 | 0.938 | 0.479 | 0.042 | 192 | 30 |

Shared-prefix locality quickly becomes present on both Workers, so only the
first placement offers a better prefix candidate. This explains the low
better-worker rate and why RR and least-active converge. Ideal affinity keeps
the first shared prefix local and has slightly higher aggregate match ratio.

The churn scenario intentionally limits the directory to 64 presences while
cycling 12 prefixes. Capacity eviction prevents stable reuse and exercises LRU
accounting. The restart scenario increments Worker A generation halfway; old
entries are removed and subsequent requests repopulate the new generation.
TTL expiration, stale lookup, exact delete, and snapshot reset are covered by
unit tests; this short validation trace does not force TTL expiry.

Multi-turn replay preserves a common system prefix and session history. Stable
least-active tie behavior places sessions less consistently than ideal
affinity in this sequential model, producing a 35.4% better-worker rate. This
is an offline locality signal, not a claim that least-active is slower on GPU.

## Interpretation Limits

`observed_prefill_tokens_matched` and
`potential_additional_prefill_tokens_saved` are directory estimates. They are
not measured cache hits, TTFT reduction, throughput, GPU work, or cost savings.
Synthetic token IDs validate hash and routing semantics but do not replace a
real tokenizer trace. TRACE_REPLAY entries are not real Worker state, and
PREDICTED_INSERTION does not model unknown backend eviction.
