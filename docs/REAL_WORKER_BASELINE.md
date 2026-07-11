# Real SGLang Single-Worker Baseline

This document records Prompt 3A, a correctness and forwarding baseline only.
It is not a multi-GPU routing experiment and it must not be used as a claim of
production performance.

## Prompt 2R Gate

Prompt 2R was accepted before this stage: the trace-driven benchmark suite
passed 32 tests, its 20-request MockBackend smoke generated the required four
artifacts under `/lfs1/users/chyan/llm-servelab/benchmark/results`, and real
result directories are ignored by Git. Streaming records contained TTFT; unit
tests verify non-streaming TTFT and TPOT remain `null`.

## Baseline Inputs

| Field | Value |
| --- | --- |
| Worker image reference | `miles-img:latest` (local known-good baseline only) |
| Image ID | `sha256:6e0b9f24bcf75cbe3ea72f22340eb9e85838220f3453a9044f419120e5ce79c6` |
| Image created | 2025-12-20T07:26:12.979190486Z |
| Image reproducibility | No RepoDigest; mutable `latest` must not be used as a release identity |
| Model identifier | `Qwen3-8B` local checkpoint, approximately 8B parameters |
| Served model ID | `/models/model` as reported by this SGLang instance |
| Model path handling | Host path is mounted read-only; only its basename is written to runtime manifests |
| Model format check | Qwen3 bf16, 5/5 safetensors shards, matching tokenizer and chat template |
| Selected GPU | `SERVELAB_GPU_ID=0`, verified idle at selection time |
| Shared memory | 32 GiB for this conservative single-worker smoke |
| Static memory fraction | 0.70 |

Historical read-only runtime evidence for the same image reports Python 3.12.3,
PyTorch 2.9.1+cu129, CUDA 12.9, SGLang 0.5.6.post2, Triton 3.5.1, and FlashInfer
0.5.3. Prompt 3A revalidated these values from the new project-owned worker:

| Component | Observed version |
| --- | --- |
| Python | 3.12.3 |
| PyTorch | 2.9.1+cu129 |
| `torch.version.cuda` | 12.9 |
| SGLang | 0.5.6.post2 |
| Triton | 3.5.1 |
| FlashInfer | 0.5.3 |

## Worker Launch

`scripts/launch_sglang_worker.sh` pins the inspected image ID, uses one GPU,
binds the model directory read-only, binds user-owned Hugging Face cache and
runtime logs, limits Docker logs to two 20 MiB local files, uses bridge
networking with a loopback-only port mapping, and applies all three ownership
labels. It first records `python3 -m sglang.launch_server --help` in the
user-owned runtime log, then launches SGLang with:

```text
--model-path /models/model
--host 0.0.0.0
--port 30000
--mem-fraction-static 0.70
--enable-metrics
```

The readiness script requires both `/health` and `/v1/models`. The final run
records startup timing, image ID, GPU memory, worker status, and only safe log
summaries below after the real-worker section is completed.

## Benchmark Method

The matched direct and Gateway configurations use the same seed, model,
workload, request count, input length, output length, stream mode, warm-up, and
real local tokenizer. Run each configuration at concurrency 1, 2, and 4 by
overriding `--concurrency`; the benchmark result directories are unique and
Git-ignored.

```bash
python -m benchmark.cli --config configs/benchmark/sglang-direct-smoke.yaml --concurrency 1
python -m benchmark.cli --config configs/benchmark/sglang-gateway-smoke.yaml --concurrency 1
```

The reports compare success rate, TTFT, TPOT, ITL, E2E, output tokens/s,
timeouts, malformed SSE, and SLO goodput. Gateway overhead is reported as the
matched client-observed difference; small samples do not support a performance
claim.

## Real-Worker Results

The project-owned container was created at `2026-07-11T02:41:13Z`; SGLang
announced readiness at `02:43:20Z`, for an observed readiness time of about 126
seconds. `/health`, `/v1/models`, `/metrics`, non-streaming model discovery,
and OpenAI-compatible streaming chat completions all succeeded. The worker
reported model ID `/models/model` and exposed SGLang metrics.

The 2-request streaming correctness smoke used `temperature=0`, concurrency 1,
the local Qwen tokenizer, and no warm-up. It had 2/2 HTTP 200 responses,
non-empty output, TTFT for both requests, zero malformed SSE events, TTFT p50
63.92 ms, and TPOT p50 23.93 ms.

The following 20-request runs used the same synthetic workload, seed 3001,
64-input-token target, 32-output-token target, temperature 0, stream mode,
two warm-up requests, and the local real tokenizer. Values are p50 / p95 in
milliseconds unless stated otherwise.

| Path | Concurrency | Success | RPS | Output tok/s | TTFT | TPOT | E2E |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 1 | 20/20 | 1.261 | 40.363 | 43.43 / 46.46 | 23.94 / 23.97 | 785.64 / 788.51 |
| Direct | 2 | 20/20 | 2.458 | 78.641 | 62.45 / 65.53 | 23.90 / 24.24 | 805.84 / 816.72 |
| Direct | 4 | 20/20 | 4.842 | 154.954 | 69.85 / 76.40 | 24.19 / 24.42 | 820.61 / 825.51 |
| Gateway | 1 | 20/20 | 1.262 | 40.396 | 42.32 / 43.17 | 23.96 / 23.97 | 785.13 / 786.25 |
| Gateway | 2 | 20/20 | 2.449 | 78.383 | 65.21 / 74.52 | 23.90 / 24.20 | 810.49 / 819.44 |
| Gateway | 4 | 20/20 | 4.811 | 153.944 | 74.79 / 80.96 | 24.19 / 24.46 | 824.44 / 832.50 |

All six formal runs had zero timeouts, zero malformed SSE events, and 100%
success. Matched E2E p50 Gateway minus direct was -0.51 ms at concurrency 1,
+4.65 ms at concurrency 2, and +3.83 ms at concurrency 4; p95 differences
were -2.26, +2.72, and +6.99 ms. The negative c1 difference is small-sample
noise, not a performance claim. Gateway Prometheus metrics recorded 68
successful streaming upstream requests including warm-up, zero upstream errors,
zero active upstream requests after the run, and `worker_health=1`.

Worker metric snapshots recorded 137 total requests and 4,360 generated tokens
over the complete initialization and smoke sequence. Those cumulative counters
include warm-up and correctness traffic, so the per-run benchmark summaries are
the comparison source of record.

The benchmark client used the existing user-owned `miles-dev` tokenizer runtime
(Python 3.10.18, Transformers 4.57.3, Tokenizers 0.22.1) because Prompt 3A
forbids `pip install` and the project Python 3.11 environment has no
Transformers installation. The project test suite itself remains Python 3.11.
Each manifest records the tokenizer runtime explicitly; these results are not a
fully single-environment reproducibility claim.

The Worker was stopped through the ownership-label-checking script at
`2026-07-11T02:51:19Z`. GPU 0 returned from about 35.5 GiB used to 0 MiB.
SGLang emitted a `SystemExit(0)` traceback during its SIGTERM shutdown path;
the container exited cleanly with code 0 and no requests were outstanding.

Result directories are Git-ignored:

```text
20260711T024555Z-7a645fe0  direct correctness
20260711T024627Z-752f7130  direct concurrency 1
20260711T024700Z-27052793  direct concurrency 2
20260711T024722Z-05c24624  direct concurrency 4
20260711T024904Z-70469b5c  gateway correctness
20260711T024918Z-117b7d93  gateway concurrency 1
20260711T024950Z-5ef0c0b8  gateway concurrency 2
20260711T025011Z-dce5f8ba  gateway concurrency 4
```

## Limits

- This is one SGLang worker on one GPU, not a cluster routing implementation.
- `Qwen3-8B` has a local chat template but is not labelled as an `-Instruct`
  checkpoint; this baseline does not assess instruction quality.
- The local image uses a mutable tag and lacks a repository digest.
- The real tokenizer runtime is Python 3.10 while the project runtime is
  Python 3.11; resolve this with a prebuilt, user-owned Python 3.11 benchmark
  environment rather than an ad hoc installation on the shared server.
- No conclusion about multi-GPU scheduling, KV locality, prefix affinity, or
  fault tolerance is valid from this stage.
