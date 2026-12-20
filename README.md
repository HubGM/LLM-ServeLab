# LLM-ServeLab

**Multi-GPU serving with SGLang, KV-aware routing, and trace replay.**

[Serving code][v2] · [GPU results][scaling] · [Quick start](#quick-start) · [Mini-SGLang scheduler](#mini-sglang-engine-lab)

LLM-ServeLab is an OpenAI-compatible gateway and benchmark suite for studying
how replica selection affects latency. It replays the same requests against
different routing policies and measures **goodput**: how many requests per
second finish successfully within all latency targets.

The gateway, router, and benchmark suite live on [`refactor/servelab-v2`][v2].
`main` retains the original CPU-only mock server. The [companion engine fork][engine]
studies a separate decision: which tokens to schedule **inside** one worker.

## What changes when you add a second replica?

At **20 requests/s**, a single Qwen3-8B replica completed every request within
the drain window, but only **3.3%** met all three latency targets.
Two replicas met the targets for **97.8% to 99.0%** of requests on the same traces.

| Request path | Goodput (req/s) | SLO met | First token p95 | End-to-end p95 |
|:--|--:|--:|--:|--:|
| 1 GPU, direct | 0.65 | 3.3% | 161.8 ms | 1,718.4 ms |
| 1 GPU, gateway | 0.65 | 3.3% | 152.4 ms | 1,744.8 ms |
| 2 GPUs, round-robin | 19.80 | 99.0% | 132.6 ms | 1,147.8 ms |
| 2 GPUs, least-active | 19.55 | 97.8% | 140.4 ms | 1,138.7 ms |

**Setup:** One SGLang replica per RTX A6000, streaming requests targeting
128 input and 32 output tokens. The table shows medians across three paired
runs. A request counts toward goodput only if it meets all three service-level
objectives (SLOs): time to first token ≤ 200 ms, time per output token ≤ 50 ms,
and end-to-end latency ≤ 1,200 ms.

All **36 runs** passed validation across 8, 12, and 20 requests/s. This test
measures latency under a fixed load, not maximum throughput. The difference
between the two routing policies was within run-to-run variation.

[Full results and confidence intervals][scaling] · [Aggregate JSON][aggregate] · [Validity checks][gates]

## How it works

```mermaid
flowchart LR
    C["Client or trace replay"] -->|"HTTP / SSE"| G["FastAPI gateway"]
    G --> R["Replica router"]
    R --> A["SGLang A · GPU 0"]
    R --> B["SGLang B · GPU 1"]
    A -.->|"KV events"| D["Prefix directory"]
    B -.->|"KV events"| D
    D -.->|"Confirmed matches"| R
```

- **[Replica routing][router]** filters out unhealthy workers, then selects a
  replica by round-robin or active request count. The gateway forwards
  streaming and non-streaming chat completions and exports Prometheus metrics.
- **[KV locality][prefix]** consumes SGLang block events over ZeroMQ. Experimental
  policies use confirmed prefix matches and fall back to least-active when
  event state is stale or a sequence gap breaks continuity.
- **[Trace replay][bench]** supports closed-loop concurrency and open-loop
  arrivals with synthetic, shared-prefix, multi-turn, or JSONL workloads.
  It records client queueing separately from model response time.

**Why KV routing is opt-in:** Without shared prefixes, tokenization and hashing
can cost more than routing saves. Both KV policies exceeded the 5 ms router
p95 budget in the [negative-control experiment][kv-gate]. The separate
[latency predictor][predictor] is disabled by default. When enabled, it
records predictions without changing the selected worker.

## Quick start

Use **Python 3.11** for the CPU demo. No model, Docker daemon, or GPU is required.

**Terminal 1** · Clone the serving branch and start the mock backend on loopback:

```bash
git clone --branch refactor/servelab-v2 https://github.com/HubGM/LLM-ServeLab.git
cd LLM-ServeLab
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn servelab.server.app:app --host 127.0.0.1 --port 18080
```

**Terminal 2** · From the cloned repository, stream a response and run 20 test requests:

```bash
source .venv/bin/activate
curl http://127.0.0.1:18080/health
curl -N http://127.0.0.1:18080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mock-llm","messages":[{"role":"user","content":"Hello"}],"max_tokens":5,"stream":true}'

python -m benchmark.cli --config configs/benchmark/mock-smoke.yaml \
  --url http://127.0.0.1:18080/v1/chat/completions
```

The stream ends with `data: [DONE]`. Set `"stream": false` for one JSON response.
Inspect `/metrics` for Prometheus counters. The benchmark writes a manifest,
compressed request records, `summary.json`, and `report.md` to
`benchmark/results/<run-id>/`. Mock timings test the pipeline, not GPU performance.

<details>
<summary>Replay a shared-prefix trace and run the tests (CPU only)</summary>

No running server is required. The replay estimates prefix reuse; it does not
measure saved GPU time.

```bash
python scripts/replay_prefix_directory.py \
  --config configs/prefix/replay-shared-prefix.yaml \
  --output benchmark/results/prefix-replay.json
python -m pytest -q
```

</details>

<details>
<summary>Connect two existing SGLang workers</summary>

Set the worker URLs and served model names in the [fleet config][fleet].
The example expects endpoints on ports 18310 and 18311. Start the gateway
on port 18081, then send requests using the served model name.

```bash
python -m servelab.server.app --config configs/server-sglang-two-workers-least-active.yaml
```

For real model benchmarks, install the tokenizer dependencies with
`python -m pip install '.[benchmark]'` and pass the matching local tokenizer
to the CLI. See the [worker protocol][protocol] and [benchmark methodology][method].
The GPU launch scripts target the original lab environment; they are not
required to connect existing workers.

</details>

## Mini-SGLang Engine Lab

The [Mini-SGLang fork][engine] implements deadline-aware continuous batching,
chunked prefill, and starvation protection. It is a separate experiment, not
the engine used in the SGLang replica comparison above.

Under long-prefill interference, the [deadline scheduler][policy] reduced
short-request time to first token (TTFT) p95 from **349.3 to 221.7 ms**
(36.5%) relative to the default policy. Across **all** requests, TTFT p95
rose from 370.2 to 508.9 ms and completed throughput fell 0.8%.

<details>
<summary>Single-GPU replay: three paired runs on Qwen3-8B</summary>

Each pair used the same trace on the same RTX A6000, with 24 short requests
and six long prefills. Values are short-request TTFT p95 in milliseconds.
The headline comparison uses the median of each column.

| Trace seed | Default | Deadline + aging v2 |
|:--|--:|--:|
| 20261101 | 349.3 | 221.7 |
| 20261102 | 381.3 | 219.9 |
| 20261103 | 338.1 | 221.7 |

</details>

[Scheduling policy][policy] · [Workload generator][traces] · [Cancellation and KV ownership][cancel]

[v2]: https://github.com/HubGM/LLM-ServeLab/tree/refactor/servelab-v2
[scaling]: https://github.com/HubGM/LLM-ServeLab/blob/v0.5-serving-routing-lab/docs/SCALING_REPEATED_REPORT.md
[aggregate]: https://github.com/HubGM/LLM-ServeLab/blob/v0.5-serving-routing-lab/benchmark/examples/scaling_repeated_summary.json
[gates]: https://github.com/HubGM/LLM-ServeLab/blob/v0.5-serving-routing-lab/docs/BENCHMARK_VALIDITY_GATES.md
[router]: https://github.com/HubGM/LLM-ServeLab/tree/refactor/servelab-v2/servelab/router
[prefix]: https://github.com/HubGM/LLM-ServeLab/blob/refactor/servelab-v2/servelab/router/live_prefix.py
[bench]: https://github.com/HubGM/LLM-ServeLab/tree/refactor/servelab-v2/benchmark
[kv-gate]: https://github.com/HubGM/LLM-ServeLab/blob/v0.5-serving-routing-lab/docs/KV_ROUTING_G1_GATE.md
[predictor]: https://github.com/HubGM/LLM-ServeLab/blob/v0.5-serving-routing-lab/docs/PREDICTOR_OFFLINE_REPLAY.md
[fleet]: https://github.com/HubGM/LLM-ServeLab/blob/refactor/servelab-v2/configs/workers/sglang-two-workers-least-active.yaml
[protocol]: https://github.com/HubGM/LLM-ServeLab/blob/refactor/servelab-v2/docs/WORKER_PROTOCOL.md
[method]: https://github.com/HubGM/LLM-ServeLab/blob/refactor/servelab-v2/docs/BENCHMARK_METHODOLOGY.md
[engine]: https://github.com/HubGM/mini-sglang/tree/feature/deadline-token-scheduler
[policy]: https://github.com/HubGM/mini-sglang/blob/dba6c2ddc20bef0e0462cc236184188e19d40f1b/python/minisgl/scheduler/advanced_policy.py#L410
[traces]: https://github.com/HubGM/mini-sglang/blob/dba6c2ddc20bef0e0462cc236184188e19d40f1b/benchmark/deadline_experiment.py
[cancel]: https://github.com/HubGM/mini-sglang/blob/dba6c2ddc20bef0e0462cc236184188e19d40f1b/docs/CANCELLATION_AND_FAILURE_RECOVERY.md
