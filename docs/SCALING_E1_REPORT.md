# Scaling E1 Report

Date: 2026-07-15. Classification: **PRELIMINARY_SINGLE_REPEAT**. These
results are a first-pass validation run, not final capacity or resume data.
Large request-level artifacts remain under ignored `benchmark/results/`.

## Metric Gate

The MockBackend gate passed before any GPU worker was started. Closed-loop
concurrency 1, 4, and 8 respected the client slot bound and produced Little's
Law estimates of 1.00, 3.80, and 7.08. The 5 RPS open-loop run completed at 5
RPS without drain, while the 20 RPS overload run separated 20 offered RPS,
20 sent RPS, and 11.7 completed RPS. Its 83 drain-timeout requests had null
E2E and did not enter completed throughput or latency distributions. See
`docs/MOCK_METRIC_GATE_REPORT.md`.

The real runs also satisfied `sent >= accepted >= completed >= successful >=
good`. All formal requests completed successfully, all active worker counts
returned to zero, and no timeout, drain timeout, malformed SSE event, or HTTP
error occurred. The benchmark process awaited its active task set and exited
cleanly after each point; a separate pending-task counter is not yet exported.

## Environment

- GPUs: NVIDIA RTX A6000 0 and 1, 49,140 MiB each, same NUMA node and PXB path.
- Worker image: `sha256:6e0b9f24bcf75cbe3ea72f22340eb9e85838220f3453a9044f419120e5ce79c6`.
- Model and tokenizer: local Qwen3-8B; model mounted read-only, tokenizer was
  `transformers.AutoTokenizer` and was not a dummy tokenizer.
- Worker runtime: Python 3.12.3, SGLang 0.5.6.post2, PyTorch 2.9.1+cu129,
  CUDA runtime 12.9, Triton 3.5.1, and FlashInfer 0.5.3.
- Client/Gateway runtime: Python 3.11.13; workload was fixed 128 input tokens,
  32 output tokens, stream enabled, temperature 0, and seed 3001.
- Containers started at 2026-07-15 14:54:56 UTC with 32 GiB shared memory.
  Both bounded readiness probes passed before load. Exact readiness timestamps
  were not persisted by the launcher.

## Single Pilot

| Offered RPS | Completed RPS | Goodput RPS | TTFT p95 (ms) | E2E p95 (ms) | Validity |
| ---: | ---: | ---: | ---: | ---: | --- |
| 4 | 4.00 | 3.55 | 294.5 | 1374.2 | VALID |
| 8 | 8.00 | 8.00 | 108.3 | 1052.0 | VALID |
| 12 | 12.00 | 10.55 | 115.0 | 1230.7 | VALID |
| 16 | 16.00 | 1.20 | 136.5 | 1444.9 | VALID |
| 20 | 20.00 | 0.65 | 128.3 | 1832.7 | VALID |
| 24 | 24.00 | 0.60 | 144.1 | 2345.6 | VALID |
| 28 | 28.00 | 0.55 | 160.9 | 3036.3 | VALID |
| 32 | 32.00 | 0.45 | 198.0 | 3052.4 | VALID |

The first 4 RPS point retained a cold/JIT tail despite the warm-up and was not
used to locate the knee. The tested range did not expose a hard completion
plateau: all arrivals finished within the bounded drain. Consequently, 32 RPS
is only a tested completion-throughput lower bound, not a claimed worker
capacity. The operational SLO saturation is **12 RPS**, the last point before
E2E p95 and TPOT cross their SLOs and goodput collapses at 16 RPS.

Formal points were fixed before the matrix as L1=8 RPS (67%), L2=12 RPS
(100%, nearest safe candidate to 105%), and L3=20 RPS (167%). The exact points
are recorded in `benchmark/examples/scaling_e1_manifest.json`.

## First Matrix

All 12 selected path/load results are VALID. Latencies are milliseconds.

| Path | Load | Completed | Goodput | TTFT p95/p99 | TPOT p95 | E2E p95/p99 | Drain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| single-direct | 8 | 8.00 | 8.00 | 108.3 / 165.1 | 31.7 | 1052.0 / 1098.6 | 0 |
| single-direct | 12 | 12.00 | 10.55 | 115.0 / 165.0 | 37.1 | 1230.7 / 1241.8 | 0 |
| single-direct | 20 | 20.00 | 0.65 | 128.3 / 188.0 | 56.0 | 1832.7 / 1905.6 | 0 |
| single-gateway | 8 | 8.00 | 8.00 | 118.2 / 171.6 | 31.8 | 1053.0 / 1098.4 | 0 |
| single-gateway | 12 | 12.00 | 10.70 | 136.8 / 173.2 | 36.7 | 1225.1 / 1235.4 | 0 |
| single-gateway | 20 | 20.00 | 0.70 | 152.4 / 215.7 | 52.4 | 1744.8 / 1954.2 | 0 |
| dual-round-robin | 8 | 8.00 | 8.00 | 106.8 / 163.8 | 27.0 | 914.7 / 974.2 | 0 |
| dual-round-robin | 12 | 12.00 | 11.55 | 154.2 / 748.8 | 29.9 | 1035.3 / 1944.3 | 0 |
| dual-round-robin | 20 | 20.00 | 19.40 | 132.6 / 184.9 | 35.2 | 1175.1 / 1229.5 | 0 |
| dual-least-active | 8 | 8.00 | 8.00 | 108.5 / 154.3 | 27.1 | 911.5 / 970.1 | 0 |
| dual-least-active | 12 | 12.00 | 12.00 | 121.1 / 153.3 | 29.4 | 985.6 / 1048.8 | 0 |
| dual-least-active | 20 | 20.00 | 19.45 | 140.4 / 187.2 | 34.9 | 1146.7 / 1227.2 | 0 |

`completed_rps` counts only fully completed requests and is normalized by the
20-second offered-load window. A request that completes during bounded drain
is still complete, so this number alone must not be interpreted as steady-state
capacity. Goodput and the latency knee are the controlling signals here.

## Routing And Peaks

| Policy / load | Worker A / B requests | Worker A / B active peak | Failover / timeout |
| --- | ---: | ---: | ---: |
| round-robin / 8 | 80 / 80 | 4 / 4 | 0 / 0 |
| round-robin / 12 | 120 / 120 | 7 / 13 | 0 / 0 |
| round-robin / 20 | 200 / 200 | 13 / 13 | 0 / 0 |
| least-active / 8 | 81 / 79 | 4 / 4 | 0 / 0 |
| least-active / 12 | 122 / 118 | 7 / 6 | 0 / 0 |
| least-active / 20 | 203 / 197 | 13 / 12 | 0 / 0 |

Health stayed HEALTHY with no measured transition or no-healthy-worker event.
Round-robin was count-balanced, but at L2 its instantaneous active peak was
imbalanced. Direct and single-worker Gateway paths do not expose a fleet active
peak; their measured average client concurrency was 8.04/13.82/32.44 and
8.06/13.89/31.49 for L1/L2/L3 respectively.

## Overhead And Resources

Relative to direct, single-Gateway TTFT p95 added 10.0, 21.8, and 24.1 ms at
L1/L2/L3. E2E p95 deltas were +1.0, -5.6, and -87.9 ms, which is within run-to-run
variation and does not establish a negative overhead. Gateway CPU was 9.1% to
21.5% of one core and peak RSS stayed below 72 MiB, so it was not the throughput
bottleneck in this range.

Single-worker GPU 0 mean utilization was 91.9% to 95.1%. In dual runs, mean
utilization was 88.2% to 94.4% across both GPUs; observed maxima were 98-100%.
Peak memory was 36,628 MiB on GPU 0 and 35,530 MiB on GPU 1. Maximum observed
temperature was 65 C and power remained below 300 W per GPU.

Client queue-delay p99 ranged from 93.5 to 127.8 ms, while achieved send RPS
equaled offered RPS and no client backpressure drop occurred. This indicates
schedule jitter worth investigating, but no throughput limit at these loads.
Event-loop lag and HTTP connection-pool wait are not independently instrumented
yet, so the client bottleneck conclusion remains provisional.

## Preliminary Efficiency

Using the operational single saturation of 12 RPS, the load-capped L3 completed
efficiency is `20 / (2 * 12) = 83.3%` for both dual policies. Goodput normalized
to the single 12 RPS goodput is 91.9% for round-robin and 92.2% for least-active.
These are **PRELIMINARY_SINGLE_REPEAT** values and lower bounds constrained by
the 20 RPS offered load, not final two-GPU capacity measurements.

The round-robin p99 spike did recur at L2: TTFT p99 was 748.8 ms and E2E p99 was
1944.3 ms, versus 153.3 ms and 1048.8 ms for least-active. It did not recur at
L3. One sample is insufficient to attribute causality; the 7/13 active peak
imbalance is a useful hypothesis for repeat runs.

## Limits And Next Run

- Repeat every point at least twice more in randomized path order.
- Add loads above 20 RPS for both dual policies to locate real completion
  saturation rather than extrapolating from an offered-load cap.
- Export explicit pending-task, event-loop-lag, connection-pool-wait, and router
  reason-code summaries.
- Preserve per-run Gateway resets and correlate p99 outliers with worker active
  peaks and GPU samples.
- Do not use these single-repeat numbers as final public claims.

## Cleanup

Only `llm-servelab-sglang-3cr-a` and `llm-servelab-sglang-3cr-b` were modified.
Their project, owner, stage, and worker labels were revalidated immediately
before `docker stop -t 60`. Both were exited by 2026-07-15 15:10:17 UTC and were
not removed. GPU 0 and 1 subsequently reported 0 MiB used and no pmon process.
No other Docker object was inspected during cleanup, modified, or deleted.
