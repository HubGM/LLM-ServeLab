# KV Routing G1 Gate

## Result

**FAIL. Do not enter 4C-O G2.**

Both `prefix_affinity` and `load_and_prefix` failed their independent
no-shared Router budget. Active KV routing remains disabled and least-active
remains the default policy. Per the experiment protocol, no stable-shared,
multi-turn, or churn benefit matrix was run.

## Environment And Validity

The experiment used Qwen3-8B, SGLang `0.5.6.post2`, the fixed 4CO image, two
same-NUMA RTX A6000 GPUs, and a backend-verified 16-token block size. All
162/162 cost samples, 12/12 event probes, and 18/18 formal no-shared runs were
valid. Formal runs had zero HTTP errors, timeouts, drain timeouts, event
sequence gaps, duplicates, and out-of-order events.

The two Workers received equal warm-up, each load/repeat reused one trace
across all policies, and policy order was seeded. Results were checkpointed
atomically. No valid run was excluded or overwritten.

## KV Cost Calibration

The direct-Worker matrix covered input lengths 64-2,048, output lengths
16/32/64, cold, fully cached, and partially cached states with three repeats.
Cold zero-cache reports were inferred as zero only after an event-confirmed
cache clear; full and partial samples required SGLang's actual nonzero cached
token report.

The committed linear model is:

```text
prefill_seconds =
0.0320871 + uncached_tokens * 0.000143063
```

It was fitted from 162 valid samples. `R²` was 0.93595, MAE was 8.279 ms, and
P90 absolute error was 13.031 ms. The calibrated uncached range is 1-2,054
tokens. Out-of-range estimates carry an error penalty and reduced confidence;
missing or corrupt model artifacts fall back to least-active.

## Event Visibility

Twelve probes produced 18 request-to-snapshot observations across both
Workers, sequential requests, and concurrency two.

| Metric | Delay |
| --- | ---: |
| p50 | 24.763 ms |
| p90 | 25.919 ms |
| p95 | 26.095 ms |
| p99 | 26.360 ms |
| max | 26.427 ms |

Every probe rebuilt state after an event-confirmed cache clear. Publisher,
subscriber receive, snapshot publication, and request completion clocks were
recorded separately. Sequence gap, duplicate, and out-of-order counts remained
zero.

Active no-shared routing made no positive exact-prefix prediction: 1,364
requests took the zero-first-block path and 172 fell back on the Router
deadline. Therefore observed positive-match overprediction occurrence was
zero. Cached-token MAE is not reported for this negative control because this
SGLang version omits the per-request field when the value is zero. This is more
conservative than treating missing values as paired measurements.

Worker generation invalidation remains unit/integration verified from the 4C-O
checkpoint and live-verified in 4B. G1 did not restart a Worker solely to
repeat that test because its shared-server safety scope allowed creating,
starting with explicit approval, and stopping only the two named containers.

## No-Shared Results

Values are medians across three valid repeats. Latencies are milliseconds.

| Load | Policy | Completed RPS | Goodput RPS | SLO | TTFT p95 | E2E p95 | Router p95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 12 | least-active | 12.000 | 6.875 | 57.29% | 197.660 | 1,282.875 | 0.023 |
| 12 | prefix-affinity | 12.000 | 7.125 | 59.38% | 198.336 | 1,286.687 | 6.266 |
| 12 | load-and-prefix | 12.000 | 7.500 | 62.50% | 197.026 | 1,285.465 | 5.735 |
| 20 | least-active | 20.000 | 0.750 | 3.75% | 247.428 | 1,948.470 | 0.021 |
| 20 | prefix-affinity | 20.000 | 0.750 | 3.75% | 286.058 | 1,911.347 | 12.777 |
| 20 | load-and-prefix | 20.000 | 0.875 | 4.38% | 242.266 | 1,937.355 | 10.860 |

L20 is above the operational SLO capacity of this workload, which explains
the low goodput. It remains useful as a stress condition but must not be
presented as a normal operating point.

## Gate Decisions

### Prefix-Affinity

`FAIL`

- Goodput stayed within the 2% non-regression bound at both loads.
- L12 TTFT p95 stayed within its bound.
- L20 TTFT p95 regressed by 38.631 ms; the allowed bound was 7.423 ms.
- E2E p95 did not show a stable positive regression.
- Router p95 exceeded 5 ms at both loads.
- No false positive match, stale active lookup, event error, or cost-model
  execution occurred.

### Load-And-Prefix

`FAIL`

- Goodput and TTFT stayed within their non-regression bounds at both loads.
- E2E p95 did not show a stable positive regression.
- Router p95 exceeded 5 ms at both loads.
- No false positive match, stale active lookup, event error, or cost-model
  execution occurred.

## Failure Analysis

The active negative-control path now exits before full prefix matching and
cost evaluation, but it still needs the real chat template, tokenization, and
first-block hash whenever the exact directory is non-empty. Those stages
consume roughly 2.9-3.1 ms at median and have enough tail latency and event-loop
contention to violate the five-millisecond run-level p95 budget. At L20 the
deadline fallback itself becomes common enough to expose a prefix-affinity
TTFT tail regression.

This is a valid negative result. The SLO, trace, deadline, and gate were not
changed, and all valid runs remain in the aggregate.

## Safety And Claims

The named 4CO containers ended in `exited`, both GPU allocations returned to
0 MiB, and no other Docker object was modified. Raw request records, profiles,
GPU samples, and runtime logs remain ignored.

It is valid to claim that ServeLab built and tested exact SGLang KV-event
ingestion, calibrated an interpretable KV cost model, measured approximately
25 ms event visibility, and enforced an automated no-regression gate. It is
not valid to claim that KV-aware routing improves production performance, that
either active policy passed G1, or that G2 was completed.
