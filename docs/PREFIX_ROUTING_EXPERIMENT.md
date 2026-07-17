# Prefix Routing Experiment

## Method

Prompt 4B used the fixed SGLang `0.5.6.post2` image and two same-NUMA RTX A6000
Workers. Each run used the real Qwen3-8B tokenizer, streaming responses, the
same trace within a workload/load/repeat, deterministic randomized policy
order, equal cache flush and Worker warm-up, an 8-second bounded measurement,
and the Prompt 3CR SLO: TTFT 0.2 s, TPOT 0.05 s, and E2E 1.2 s.

The bounded priority matrix covered:

- multi-turn interleaved at 12 and 20 offered RPS;
- stable shared prefix at 12 and 20 offered RPS;
- no shared prefix at 12 offered RPS;
- prefix churn at 12 offered RPS;
- round-robin, least-active, prefix-affinity, and load-and-prefix;
- three independent repeats per condition.

There were 84 transport-valid runs. The first 12 no-shared runs used an older
repetitive synthetic generator and were retained in resumable state but marked
`INVALID_WORKLOAD_SEMANTICS_REPETITIVE_SYNTHETIC`. They are not included in
analysis. The corrected request-unique negative control added 12 runs, leaving
72 analysis-valid runs and 24 conditions with three repeats each. No result was
deleted or selected based on performance.

All 84 runs had zero HTTP errors, timeouts, drain timeouts, client drops, and
malformed SSE. Event source gap, duplicate, and out-of-order maxima were zero.
The 72-run analysis contains 1,296 GPU samples: median utilization 99%, median
memory 35,642 MiB per sample, median power 283.6 W, and median temperature 56 C.
No external GPU process was detected by the bounded pre-run ownership check.

## Serving Results

Values are median `[bootstrap 95% CI for the mean]`. Latencies are p95 in ms.
All completed throughput medians equal offered load, so the differentiating
metric is SLO goodput.

| Workload | Load | Policy | Completed RPS | Goodput RPS | TTFT | TPOT | E2E |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Multi-turn | 12 | RR | 12.0 [12.0,12.0] | 12.0 [12.0,12.0] | 112.2 | 29.8 | 1011.4 |
| Multi-turn | 12 | LA | 12.0 [12.0,12.0] | 12.0 [11.4,12.0] | 116.3 | 30.9 | 1058.4 |
| Multi-turn | 12 | Prefix | 12.0 [12.0,12.0] | 12.0 [12.0,12.0] | 128.3 | 29.5 | 1013.4 |
| Multi-turn | 12 | Load+prefix | 12.0 [12.0,12.0] | 11.9 [8.8,12.0] | 133.5 | 29.7 | 1018.9 |
| Multi-turn | 20 | RR | 20.0 [20.0,20.0] | 18.9 [17.2,19.0] | 150.3 | 35.2 | 1204.0 |
| Multi-turn | 20 | LA | 20.0 [20.0,20.0] | 15.1 [15.0,15.9] | 149.5 | 36.8 | 1235.6 |
| Multi-turn | 20 | Prefix | 20.0 [20.0,20.0] | 18.9 [18.2,18.9] | 157.5 | 34.4 | 1202.7 |
| Multi-turn | 20 | Load+prefix | 20.0 [20.0,20.0] | 17.5 [15.8,18.2] | 171.4 | 35.1 | 1215.4 |
| Stable shared | 12 | RR | 12.0 [12.0,12.0] | 12.0 [12.0,12.0] | 110.5 | 29.5 | 992.5 |
| Stable shared | 12 | LA | 12.0 [12.0,12.0] | 12.0 [12.0,12.0] | 107.7 | 29.5 | 1000.6 |
| Stable shared | 12 | Prefix | 12.0 [12.0,12.0] | 12.0 [12.0,12.0] | 114.1 | 28.9 | 994.3 |
| Stable shared | 12 | Load+prefix | 12.0 [12.0,12.0] | 12.0 [12.0,12.0] | 120.2 | 29.1 | 991.5 |
| Stable shared | 20 | RR | 20.0 [20.0,20.0] | 18.2 [16.2,19.4] | 168.9 | 35.5 | 1231.3 |
| Stable shared | 20 | LA | 20.0 [20.0,20.0] | 18.6 [18.5,18.9] | 154.1 | 34.6 | 1201.2 |
| Stable shared | 20 | Prefix | 20.0 [20.0,20.0] | 19.4 [19.2,19.6] | 156.2 | 33.5 | 1166.4 |
| Stable shared | 20 | Load+prefix | 20.0 [20.0,20.0] | 19.2 [18.8,19.6] | 162.3 | 33.9 | 1181.7 |
| No shared | 12 | RR | 12.0 [12.0,12.0] | 10.9 [8.5,10.9] | 142.9 | 36.0 | 1219.3 |
| No shared | 12 | LA | 12.0 [12.0,12.0] | 9.5 [8.5,11.0] | 168.9 | 35.9 | 1220.3 |
| No shared | 12 | Prefix | 12.0 [12.0,12.0] | 8.8 [7.4,8.9] | 196.1 | 36.1 | 1261.0 |
| No shared | 12 | Load+prefix | 12.0 [12.0,12.0] | 8.9 [7.0,9.5] | 197.9 | 36.2 | 1261.6 |
| Churn | 12 | RR | 12.0 [12.0,12.0] | 12.0 [11.8,12.0] | 114.3 | 29.5 | 997.1 |
| Churn | 12 | LA | 12.0 [12.0,12.0] | 12.0 [12.0,12.0] | 126.1 | 29.7 | 1005.7 |
| Churn | 12 | Prefix | 12.0 [12.0,12.0] | 12.0 [11.9,12.0] | 124.4 | 29.1 | 1002.0 |
| Churn | 12 | Load+prefix | 12.0 [12.0,12.0] | 12.0 [12.0,12.0] | 134.1 | 29.8 | 1025.9 |

Full mean, standard deviation, min/max, p99, SLO, cache, repeat, CI, and path
order fields are in `benchmark/examples/prefix_routing_4b_summary.json`.

## Cache And Prediction

SGLang reported nonzero per-request cached tokens. Median run-level means were
about 239-241 for stable shared, 282-329 for multi-turn, and 232-236 for churn.
The corrected no-shared negative control produced zero exact prefix matches;
this SGLang version omitted the cached-token field for those zero-cache
responses. Aggregate Worker cache counters were used only as directional
checks because they span multiple runs and cannot attribute a block to one
request.

The sequential 32-request shadow gate was exact. Under concurrent active load,
however, 3,428 paired request samples had mean run-level absolute prediction
error 10.5 tokens, overprediction occurrence 55.9%, and underprediction
occurrence 0.8%. The error magnitude is small, but the occurrence rate shows
that backend event visibility and request completion are not an atomic
snapshot. It is unsafe to describe every active decision as exact-at-selection.

## Comparisons

At stable-shared L20, prefix-affinity improved median goodput by 0.75 RPS over
least-active and load-and-prefix by 0.625 RPS. Prefix-affinity's three-repeat
CI was above least-active in this one bounded condition. This did not generalize
to stable L12, where all policies reached 12 goodput and active policies had
higher TTFT.

At multi-turn L20, prefix-affinity improved median goodput by 3.75 RPS versus
least-active, but matched round-robin at 18.875 RPS. That result therefore does
not isolate a KV-locality benefit from least-active behavior or run noise.

The corrected no-shared negative control is the decisive regression gate.
Prefix-affinity and load-and-prefix TTFT p95 medians were 196.1 and 197.9 ms,
versus 168.9 ms for least-active. Their TTFT confidence intervals did not
overlap least-active, and goodput was lower. No false prefix match was observed,
so the likely cost is live tokenization/directory/router overhead rather than
sticky cache routing.

Under churn, completed and median goodput were equivalent at 12 RPS. Active
routing showed no sticky-routing failure or overload event, but load-and-prefix
had higher TTFT than RR and least-active. Confidence intervals and only three
repeats do not establish an advantage.

## Gate Decision And Limits

The real event gate, sequential shadow gate, and 5% canary mechanics gate
passed. The final active performance/no-regression gate did not pass. Default
routing therefore remains least-active and live prefix routing remains an
explicit experiment.

Resume-safe claims:

- built and validated bounded SGLang KV event ingestion with restart and clear
  invalidation;
- implemented exact-evidence prefix-affinity, an interpretable load-and-prefix
  model, strict fallbacks, and deterministic canary;
- completed 72 analysis-valid real-GPU runs with zero transport failures.

Do not claim that prefix routing improves general TTFT, throughput, goodput, or
cache hit rate. Do not use the stable L20 result without its workload, load,
three-repeat CI, negative-control regression, and experimental status.

The next routing step should be a corrective 4B-R/4C investigation of router
decision overhead and event/request ordering. Prompt 5 baseline work can
proceed independently, but active KV-aware routing is not ready as a default.
