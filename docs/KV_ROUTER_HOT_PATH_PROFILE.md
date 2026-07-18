# KV Router Hot-Path Profile

## Scope

Prompt 4C-O G1 profiled the optimized Router against two real SGLang
`0.5.6.post2` Workers running Qwen3-8B on GPU 0 and GPU 1. Both GPUs were RTX
A6000 devices on the same NUMA node. The fixed image ID was
`sha256:6e0b9f24bcf75cbe3ea72f22340eb9e85838220f3453a9044f419120e5ce79c6`,
and the backend-verified KV block size was 16 tokens.

The formal profile uses the corrected independent no-shared workload at 12
and 20 offered requests/s. It contains 18 valid runs and 150 sampled active
Router profiles. Least-active decision latency comes from every response
header; its internal stages are not instrumented because it does not enter the
live prefix runtime. Shared-prefix serving was intentionally not continued
after both active policies failed the no-shared gate.

## 4B Regression

Prompt 4B performed live tokenization, block hashing, directory matching, and
shadow analysis on too much of the request path. It showed a no-shared TTFT
regression even though no reusable prefix existed. The 4C-O checkpoint removed
active live-shadow work, restricted active lookup to event-confirmed exact
entries, introduced immutable snapshots, reused tokenizer/hash context, and
added empty-directory, short-prompt, and zero-first-block-match exits.

Those changes removed full prefix matching and cost evaluation from the
negative-control path. They did not remove the need to tokenize and hash the
first complete block when the exact directory is non-empty.

## Decision Latency

Values below are medians of the three run-level percentiles. Times are
milliseconds.

| Load | Policy | p50 | p95 | p99 | Gate |
| --- | --- | ---: | ---: | ---: | --- |
| 12 | least-active | 0.017 | 0.023 | 0.033 | baseline |
| 12 | prefix-affinity | 3.141 | 6.266 | 10.424 | FAIL |
| 12 | load-and-prefix | 3.145 | 5.735 | 8.967 | FAIL |
| 20 | least-active | 0.015 | 0.021 | 0.030 | baseline |
| 20 | prefix-affinity | 3.039 | 12.777 | 23.612 | FAIL |
| 20 | load-and-prefix | 3.008 | 10.860 | 16.171 | FAIL |

The Router gate requires p95 below 5 ms and below 5% of baseline TTFT p95.
The absolute 5 ms bound is the tighter bound for both loads.

## Sampled Stages

The table aggregates 75 sampled profiles per active policy. Values are p95 in
microseconds.

| Stage | Prefix-affinity | Load-and-prefix |
| --- | ---: | ---: |
| Request normalization | 7.816 | 7.350 |
| Chat template | 410.378 | 401.477 |
| Tokenization | 1,504.749 | 1,818.501 |
| Tokenizer-cache lookup | 0.930 | 0.887 |
| Block hashing | 991.096 | 993.634 |
| Directory lookup | 11.945 | 11.839 |
| Prefix match | 0.000 | 0.000 |
| Load feature read | 0.000 | 0.000 |
| Cost model | 0.000 | 0.000 |
| Diagnostic enqueue | 101.563 | 94.889 |
| Total sampled Router | 4,903.885 | 4,564.398 |

All 150 sampled requests had a tokenizer-cache miss because anonymous
no-shared prompts are intentionally not cached across callers. Of those
profiles, 147 exited on `zero_first_block_match`; three sampled profiles
observed deadline fallback. Across all 1,536 active-policy request outcomes,
1,364 exited on first-block miss and 172 used `router_context_failure`.
No request entered prefix matching or the cost model.

The asynchronous diagnostics path sampled 10% of requests. Its sampled enqueue
p95 was below 102 microseconds, the queue did not drop records, and runtime
logs were written only under ignored `benchmark/results` and `runtime/4co`
paths. The gap between sampled internal p95 and run-level decision p95 at L20
also captures event-loop contention and deadline fallbacks, so the lower
internal number must not be substituted for the end-to-end header metric.

## Interpretation

The optimization fixed the original structural error: no-shared requests no
longer perform a full directory match, load feature read, cost calculation, or
live-shadow pass. The remaining negative-control cost is dominated by real
tokenization and first-block hashing. A five-millisecond asyncio deadline is
also not a CPU preemption boundary while synchronous tokenizer/hash work is
running.

The measured path is correct but does not satisfy the no-shared latency budget.
Further work would require a different architecture, such as a trusted
request-side prefix identity, a bounded first-block fingerprint cache with
tenant isolation, or moving CPU preprocessing off the Gateway event loop.
Raising the gate timeout or changing the trace would hide the failure and was
not done.
