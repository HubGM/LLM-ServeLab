# Repeated Scaling Validation Report

Date: 2026-07-16. This report combines Prompt 3CR-E1 repeat 1 and Prompt
3CR-E2 repeats 2 and 3. All confidence intervals below are deterministic
percentile-bootstrap 95% intervals for the mean. With only three repeats they
describe observed run variation; they are not population-level guarantees.

## Environment Consistency

All three repeats used GPUs 0 and 1, two NVIDIA RTX A6000 devices on the same
NUMA node and PXB path. E2 reused the E1 image ID
`sha256:6e0b9f24bcf75cbe3ea72f22340eb9e85838220f3453a9044f419120e5ce79c6`,
local Qwen3-8B model/tokenizer, SGLang 0.5.6.post2, 32 GiB shared memory, and
`--mem-fraction-static 0.70`. The model and Hugging Face cache were mounted
read-only. No model or image was downloaded.

The workload was stream=true, temperature=0, 128 target input tokens, 32 target
output tokens, constant arrival, 5 seconds path warm-up, 20 seconds measurement,
and 90 seconds bounded drain. The measured tokenizer lengths were 128 or 129
input tokens and exactly 32 output tokens. Four additional requests per Worker
were issued symmetrically before every path run; none entered measurement.

## Repeats And Order

Repeat seeds were 3001, 3202, and 3203. The synthetic generator now includes
the repeat seed in prompt construction, so repeats 2 and 3 have different
prompt hashes while all paths within one repeat replay the same indexed trace.
Token distributions remain fixed.

| Repeat | Load | Deterministic path order |
| ---: | ---: | --- |
| 2 | 12 | direct, least-active, gateway, round-robin |
| 2 | 20 | gateway, round-robin, least-active, direct |
| 2 | 8 | direct, gateway, least-active, round-robin |
| 3 | 12 | round-robin, gateway, least-active, direct |
| 3 | 20 | gateway, direct, least-active, round-robin |
| 3 | 8 | direct, round-robin, gateway, least-active |

Each run recorded pre/post GPU temperature and power and used the same five
second recovery interval. E2 pre-run temperatures ranged from 34-60 C on GPU 0
and 34-56 C on GPU 1. Randomized order prevents one policy from always receiving
the coldest or hottest position, although six orders cannot perfectly balance
every path position.

## Validity

E1 contributed 12/12 VALID runs and E2 contributed 24/24 VALID runs, for 36/36.
Every condition has repeats 1, 2, and 3. There were no HTTP errors, client
drops, timeouts, drain timeouts, malformed SSE events, or unfinished result
records. Active worker counts returned to zero. No pending task leak was
observed; an explicit process-level pending-task counter remains a future
instrumentation item.

## Throughput And Goodput

Cells are `median (standard deviation; bootstrap mean CI95)` across three runs.

| Path / load | Completed RPS | Goodput RPS | SLO attainment |
| --- | ---: | ---: | ---: |
| direct / L1 | 8.00 (0; 8.00-8.00) | 8.00 (0; 8.00-8.00) | 1.000 (0; 1.000-1.000) |
| direct / L2 | 12.00 (0; 12.00-12.00) | 10.55 (0.09; 10.55-10.70) | 0.879 (0.007; 0.879-0.892) |
| direct / L3 | 20.00 (0; 20.00-20.00) | 0.65 (0.03; 0.65-0.70) | 0.033 (0.001; 0.033-0.035) |
| gateway / L1 | 8.00 (0; 8.00-8.00) | 8.00 (0; 8.00-8.00) | 1.000 (0; 1.000-1.000) |
| gateway / L2 | 12.00 (0; 12.00-12.00) | 10.50 (0.12; 10.50-10.70) | 0.875 (0.010; 0.875-0.892) |
| gateway / L3 | 20.00 (0; 20.00-20.00) | 0.65 (0.03; 0.65-0.70) | 0.033 (0.001; 0.033-0.035) |
| round-robin / L1 | 8.00 (0; 8.00-8.00) | 8.00 (0; 8.00-8.00) | 1.000 (0; 1.000-1.000) |
| round-robin / L2 | 12.00 (0; 12.00-12.00) | 12.00 (0.26; 11.55-12.00) | 1.000 (0.022; 0.963-1.000) |
| round-robin / L3 | 20.00 (0; 20.00-20.00) | 19.80 (0.31; 19.40-20.00) | 0.990 (0.015; 0.970-1.000) |
| least-active / L1 | 8.00 (0; 8.00-8.00) | 8.00 (0; 8.00-8.00) | 1.000 (0; 1.000-1.000) |
| least-active / L2 | 12.00 (0; 12.00-12.00) | 12.00 (0; 12.00-12.00) | 1.000 (0; 1.000-1.000) |
| least-active / L3 | 20.00 (0; 20.00-20.00) | 19.55 (0.21; 19.45-19.85) | 0.978 (0.010; 0.973-0.993) |

Completed RPS counts fully completed requests and uses the 20-second offered
window as denominator. All requests completed within bounded drain, so these
values are offered-load-capped and do not locate hard throughput capacity.
Goodput and latency identify an operational single-Worker SLO knee at 12 RPS.

## Latency

P95 medians in milliseconds:

| Path / load | TTFT | TPOT | E2E |
| --- | ---: | ---: | ---: |
| direct / L1, L2, L3 | 99.7 / 119.2 / 161.8 | 30.3 / 36.5 / 52.5 | 1016.0 / 1216.8 / 1718.4 |
| gateway / L1, L2, L3 | 96.6 / 117.3 / 152.4 | 30.3 / 36.4 / 52.4 | 1017.5 / 1215.9 / 1744.8 |
| round-robin / L1, L2, L3 | 82.8 / 109.0 / 132.6 | 29.1 / 29.5 / 33.2 | 973.6 / 989.9 / 1147.8 |
| least-active / L1, L2, L3 | 85.2 / 117.4 / 140.4 | 28.9 / 29.4 / 33.1 | 976.1 / 988.4 / 1138.7 |

P99 cells are `median (standard deviation; bootstrap mean CI95)`, milliseconds.

| Path / load | TTFT p99 | TPOT p99 | E2E p99 |
| --- | ---: | ---: | ---: |
| direct / L1 | 102.4 (36.2; 102.4-165.1) | 30.5 (1.5; 30.3-33.0) | 1062.4 (40.5; 1017.9-1098.6) |
| direct / L2 | 174.5 (81.8; 165.0-311.1) | 37.5 (1.5; 37.2-39.9) | 1368.6 (124.7; 1241.8-1491.2) |
| direct / L3 | 214.1 (46.2; 188.0-277.8) | 53.6 (2.5; 53.5-57.8) | 1859.5 (67.9; 1771.9-1905.6) |
| gateway / L1 | 103.6 (40.0; 101.0-171.6) | 30.8 (1.2; 30.5-32.8) | 1056.2 (34.9; 1029.1-1098.4) |
| gateway / L2 | 134.5 (25.1; 126.2-173.2) | 38.6 (0.8; 37.2-38.6) | 1277.2 (25.9; 1235.4-1282.7) |
| gateway / L3 | 215.7 (38.8; 201.4-274.7) | 59.8 (3.9; 53.4-60.5) | 1954.2 (118.0; 1769.6-1989.3) |
| round-robin / L1 | 85.2 (45.8; 84.0-163.8) | 29.4 (0.4; 28.8-29.5) | 985.2 (9.4; 974.2-992.9) |
| round-robin / L2 | 139.6 (352.4; 137.5-748.8) | 30.7 (0.4; 30.7-31.4) | 1021.3 (533.3; 1020.0-1944.3) |
| round-robin / L3 | 167.8 (10.1; 167.0-184.9) | 33.6 (1.6; 33.4-36.3) | 1199.6 (28.5; 1172.5-1229.5) |
| least-active / L1 | 97.0 (37.0; 85.2-154.3) | 29.5 (0.3; 29.1-29.7) | 992.1 (13.3; 970.1-994.0) |
| least-active / L2 | 136.9 (13.0; 127.6-153.3) | 30.0 (0.8; 29.9-31.3) | 1019.4 (19.8; 1011.2-1048.8) |
| least-active / L3 | 194.8 (5.4; 187.2-197.6) | 35.9 (1.4; 33.8-36.5) | 1212.8 (33.3; 1163.8-1227.2) |

The full p50/p95/p99, standard deviation, min/max, and CI data is in
`benchmark/examples/scaling_repeated_summary.json`.

## Gateway Overhead

Paired single-gateway minus single-direct P95 medians and mean CI95, ms:

| Load | TTFT | E2E |
| --- | ---: | ---: |
| L1 | -3.0 (-5.4 to 10.0) | +1.0 (+0.9 to +2.4) |
| L2 | -3.2 (-6.7 to 21.8) | -1.5 (-5.6 to +2.2) |
| L3 | -1.9 (-11.9 to 24.1) | -6.9 (-87.9 to 108.5) |

Most intervals overlap zero and median deltas are tiny relative to run tails.
The Gateway therefore has no measurable P95 penalty in this range. Gateway CPU
was 8.8-21.5% of one core and RSS was 62.6-71.3 MiB. It was not the bottleneck.

## Worker Balance

Round-robin request CV was exactly zero at all loads; median input/total-token
CV was 0.00098/0.00078. Least-active request CV medians were 0.0125, 0.00833,
and 0.0150 at L1/L2/L3, with similarly small token CV. Both policies therefore
kept request and token load close to 50/50.

At RR-L2:

| Repeat | Requests A/B | Input tokens A/B | Peak A/B | Avg active A/B | Worker latency p99 A/B (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 120/120 | 15390/15360 | 7/13 | unavailable | 1035/2041 |
| 2 | 120/120 | 15390/15360 | 6/6 | 5.386/5.391 | 975/1025 |
| 3 | 120/120 | 15360/15390 | 6/6 | 5.389/5.392 | 974/1024 |

The E1 7/13 peak did not come from request or token imbalance. It was a transient
completion-rate divergence concentrated on Worker B. Repeats 2/3 had equal
peaks and average active counts. Across all E2 dual runs, Worker B minus A
latency-p99 differences changed sign by load and policy; no stable Worker B
slowdown or hardware asymmetry was found. Least-active reduced active imbalance
in the outlier condition, but did not provide a general throughput advantage.

## RR-L2 Tail Diagnosis

RR-L2 repeat p99 values were:

| Repeat | TTFT p99 (ms) | E2E p99 (ms) | Peak A/B |
| ---: | ---: | ---: | ---: |
| 1 | 748.8 | 1944.3 | 7/13 |
| 2 | 137.5 | 1020.0 | 6/6 |
| 3 | 139.6 | 1021.3 | 6/6 |

The old spike did not reproduce. E1's slowest records were all attributed to
Worker B and had the same 128/32 token profile as the rest of the trace. E1
predated selection-active and connection-reuse instrumentation, so those fields
remain unknown for repeat 1.

For repeats 2/3, top TTFT/E2E requests were split across both Workers, selected
at active=5, were not the first connection batch, reused established
connections, and had no health check within 50 ms. Their nearest GPU samples
showed 99% utilization and normal memory/power. Event-loop-lag p99 was 10.2-17.0
ms across E2 and no client backpressure occurred. The best supported conclusion
is that E1 was a one-run Worker-B scheduling/runtime stall, not stable RR
behavior. The exact root cause cannot be assigned retrospectively.

Redacted top-five TTFT and E2E records, including hashed request identity,
selection metadata, and nearest GPU sample, are in
`benchmark/examples/rr_l2_tail_diagnostics.json`; no prompt text is stored.

## GPU And Client

Single paths used GPU 0 at 90.1-95.3% mean utilization while GPU 1 remained an
idle loaded replica. Dual paths used both GPUs at 94.0-96.2% mean utilization.
Peak power stayed below 300 W on GPU 0 and 284 W on GPU 1; maximum measured
temperature was 65 C. Memory was stable near 35.5 GiB per Worker.

E2 connection reuse was 90.0-95.6%. Client queue-delay p99 ranged from 57.5 to
125.3 ms, but sent RPS equaled offered RPS and there were no drops. Event-loop
lag was independently sampled; its p99 range was 10.2-17.0 ms. Client scheduling
jitter remains visible but did not limit throughput at these offered loads.

## Scaling Efficiency

Throughput efficiency uses the required denominator
`dual completed RPS / (2 * 12 RPS operational single saturation)`. Medians are
33.3%, 50.0%, and 83.3% at L1/L2/L3 for both policies, with zero observed
variance. This is load-capped, not a hard-capacity efficiency measurement.

Goodput efficiency uses `dual goodput / (2 * same-repeat single-direct goodput
at the same offered load)`:

| Policy | L1 median | L2 median (CI95) | L3 median (CI95) |
| --- | ---: | ---: | ---: |
| round-robin | 0.500 | 0.561 (0.547-0.569) | 14.923 (14.286-15.231) |
| least-active | 0.500 | 0.569 (0.561-0.569) | 14.962 (14.179-15.038) |

The L3 ratio is mathematically correct but inflated because the single-Worker
goodput denominator collapses to about 0.65 RPS. It must not be presented as a
14.9x hardware speedup.

Round-robin and least-active goodput differences were zero at L1, effectively
zero at L2, and least-active minus RR was -0.15 RPS at L3 with CI -0.25 to +0.05.
The policies are performance-equivalent within this experiment's noise. The
E1-only RR-L2 tail makes least-active's three-run p99 dispersion smaller, but
repeats 2/3 do not support a persistent policy advantage.

## Capacity Probe

The optional 24/28/32 RPS capacity probe was skipped after the formal matrix to
release shared GPUs promptly. Hard single- and dual-Worker throughput capacity
therefore remains unknown. Operational SLO saturation (12 RPS single Worker)
and hard throughput saturation must remain separate claims.

## Resume-Safe Claims

Appropriate claims:

- Built a reproducible 36-run, three-repeat, randomized-order multi-GPU serving
  benchmark with lifecycle validity gates and bootstrap confidence intervals.
- Established a 12 RPS single-Worker operational SLO knee for this fixed
  Qwen3-8B 128/32 workload.
- At 20 offered RPS, dual RR and least-active achieved median goodput 19.80 RPS
  (CI 19.40-20.00) and 19.55 RPS (CI 19.45-19.85), versus 0.65 RPS
  (CI 0.65-0.70) for one Worker under the same SLO.
- Diagnosed an RR p99 outlier with request, routing, Worker-active, GPU, health,
  connection-reuse, and event-loop telemetry; it did not reproduce twice.
- Measured no meaningful Gateway P95 overhead or RR/least-active goodput
  difference at the tested loads.

Claims that are not supported:

- Maximum QPS, hard throughput saturation, or a final two-GPU capacity gain.
- A 14.9x hardware scaling claim derived from the collapsed L3 goodput denominator.
- A general least-active superiority or a stable round-robin p99 defect.
- A definitive root cause for the E1 Worker-B outlier.

## Baseline Readiness

This is a credible non-KV routing baseline for Prompt 4A: traces are paired,
order bias is controlled, lifecycle metrics are validated, tails are diagnosable,
and policy noise is quantified. KV-aware work should preserve these controls and
compare against both RR and least-active without changing workload or SLO.

## Cleanup

Only `llm-servelab-sglang-3cr-e2-a` and
`llm-servelab-sglang-3cr-e2-b` were created and stopped. Ownership labels were
validated before `docker stop -t 60`; both containers are exited and were not
removed. GPU 0/1 subsequently reported 0 MiB and no pmon process. No other
container, image, volume, network, or Docker cache was modified or deleted.
