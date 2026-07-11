# Two-Worker SGLang Fleet Baseline

Prompt 3B is a two independent Worker baseline, not tensor parallelism and not
KV-aware routing. It uses two single-GPU SGLang instances behind the Gateway.

## Fixed Inputs

| Field | Value |
| --- | --- |
| Image ID | `sha256:6e0b9f24bcf75cbe3ea72f22340eb9e85838220f3453a9044f419120e5ce79c6` |
| Image tag | `miles-img:latest`, local known-good baseline only |
| Model | Local Qwen3-8B, mounted read-only at `/models/model` |
| Tokenizer | Local matching Qwen tokenizer; benchmark runtime is recorded per manifest |
| SGLang | 0.5.6.post2 |
| PyTorch / CUDA | 2.9.1+cu129 / 12.9 |
| Static memory fraction | 0.70 |
| Shared memory | 32 GiB per worker |
| Container ports | 30000 internally; distinct loopback host ports |

## Placement

GPU 0 and GPU 1 are in NUMA node 0 and were selected while idle. Their topology
link is PXB; there is no active NVLink on this server. The fleet has no
cross-worker tensor communication, so this placement is primarily to avoid a
cross-NUMA experiment.

## Method

The comparison keeps model, tokenizer, seed, stream mode, temperature, input
and output targets, warm-up, and benchmark client constant. The Prompt 3A
single-worker direct and Gateway baselines are recorded in
[`REAL_WORKER_BASELINE.md`](REAL_WORKER_BASELINE.md).

Prompt 3B adds matched Gateway runs for:

- two-worker `round_robin`;
- two-worker `least_active`;
- fixed synthetic, mixed synthetic, and open-loop Poisson traffic.

Scaling efficiency is defined only for a matched workload and SLO:

```text
scaling_efficiency = two_worker_throughput / (2 * single_worker_throughput)
```

## Observed Results

All fixed-length paths used 100 formal requests, 2 warm-up requests,
concurrency 4, seed 3001, 64 input-token target, 32 output-token target,
temperature 0, streaming, the same local tokenizer, and no SLO threshold. The
benchmark therefore reports goodput equal to completed RPS. Latencies are
p50 / p95 / p99 in milliseconds.

| Path | Success | Completed RPS | Output tok/s | TTFT | TPOT | E2E |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Worker A direct | 100/100 | 4.836 | 154.764 | 71.91 / 76.48 / 78.63 | 24.24 / 24.46 / 24.50 | 822.41 / 830.12 / 833.00 |
| Gateway to Worker A | 100/100 | 4.816 | 154.096 | 73.36 / 78.44 / 84.24 | 24.32 / 24.53 / 24.65 | 826.13 / 836.44 / 839.58 |
| Fleet round robin | 100/100 | 4.528 | 144.906 | 64.26 / 86.48 / 1163.64 | 24.62 / 24.70 / 44.76 | 827.69 / 852.77 / 1994.27 |
| Fleet least active | 100/100 | 4.841 | 154.927 | 70.58 / 77.86 / 81.37 | 24.27 / 24.48 / 24.52 | 821.22 / 831.31 / 833.35 |

The single-Gateway E2E p50 overhead versus direct was +3.71 ms. The fleet
round-robin and least-active scaling efficiencies were respectively 0.4681 and
0.5005 using the documented formula and the matched direct baseline. Neither
fleet policy improved aggregate throughput at concurrency 4. This load leaves
only a small number of simultaneous requests per Worker, so it is not a
two-Worker saturation experiment. Round robin also showed unstable p99 tails;
the result is reported as an observation, not a policy ranking claim.

The fresh fixed least-active and round-robin Gateway processes each recorded
102 successful selections including warm-up: 51 for `sglang-a` and 51 for
`sglang-b`. With a fixed 32 actual output tokens per request, the completed
token distribution is also 1,632 / 1,632; request and completed-token CV are
0, and the maximum imbalance ratio is 1.0. Both processes ended with zero
active Worker requests and zero Gateway inflight requests. No failover, timeout,
HTTP error, malformed SSE, client drop, or no-healthy-worker rejection occurred.

Additional least-active workload coverage:

| Workload | Formal requests | Offered RPS | Completed RPS | Success | E2E p50 / p95 / p99 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mixed synthetic lengths | 20 | 4.504 | 4.504 | 20/20 | 820.27 / 929.56 / 946.26 ms |
| Poisson open loop | 60 | 6.000 | 5.741 | 60/60 | 855.84 / 916.13 / 935.06 ms |

The Poisson result did not drop requests, but achieved/completed RPS was below
the offered rate. This is client-observed under a deliberately small 10-second
run and is not evidence of Worker saturation by itself.

During the fleet run, GPU 0 and GPU 1 each held about 35.5 GiB. The two
containers saw exactly one GPU each. The project-owned Worker containers were
stopped through the label-checking script after the runs; no old container or
image was modified.

Benchmark result directories are Git-ignored:

```text
20260711T163058Z-c751684d  round-robin fixed
20260711T163242Z-5ae5b35b  least-active fixed, initial
20260711T163325Z-2700ff1f  least-active mixed
20260711T163520Z-1e126d39  least-active Poisson
20260711T163650Z-145633f8  Worker A direct fixed
20260711T163804Z-5ebfb25f  Worker A Gateway fixed
20260711T163931Z-5fd63aa6  least-active fixed, fresh distribution
```

## Limits

- No KV locality, prefix affinity, predicted latency, least queue, sticky
  session, or SLO-aware routing is implemented.
- Each worker receives an independent copy of the model; this is a fleet, not
  a multi-GPU model-parallel engine.
- The image tag is mutable and has no RepoDigest.
- Worker active-request peak is not persisted as a high-water metric in this
  baseline; final active gauges were zero. Add a bounded peak gauge before any
  scheduler or saturation conclusion.
- Benchmark tokenization uses the existing user-owned Python 3.10 tokenizer
  runtime because this shared-server stage prohibits package installation; the
  Gateway and tests run under the project Python 3.11 environment.
- The shared server requires a new idle-GPU check before every fleet launch.
