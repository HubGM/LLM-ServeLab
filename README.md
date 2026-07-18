# llm-servelab

`llm-servelab` is a lightweight LLM serving runtime for learning and experiments. The first version includes an OpenAI-compatible chat completions API, a mock token generator, FCFS scheduling, Prometheus metrics, and tests.

## Features

- Python 3.11
- FastAPI + Uvicorn server
- OpenAI-compatible `POST /v1/chat/completions`
- Non-streaming and SSE streaming responses
- `GET /health`
- `GET /metrics` with `prometheus-client`
- `MockBackend` that sleeps per generated token
- Basic `RequestQueue` and FCFS scheduler
- YAML configuration in `configs/server.yaml`

## Install

Conda environment, recommended:

```bash
cd llm-servelab
conda create -n llm-servelab python=3.11 -y
conda activate llm-servelab
pip install -r requirements.txt
```

Python venv alternative:

```bash
cd llm-servelab
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
cd llm-servelab
./scripts/run_server.sh
```

The default server listens on `0.0.0.0:8000`. You can edit `configs/server.yaml` to change host, port, scheduler type, mock token delay, and max batch size.

## Curl Examples

Health check:

```bash
curl http://localhost:8000/health
```

Non-streaming chat completion:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mock-llm",
    "messages": [{"role": "user", "content": "Hello"}],
    "max_tokens": 5,
    "stream": false
  }'
```

Streaming chat completion:

```bash
curl -N http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mock-llm",
    "messages": [{"role": "user", "content": "Stream please"}],
    "max_tokens": 5,
    "stream": true
  }'
```

Metrics:

```bash
curl http://localhost:8000/metrics
```

## Benchmark Quick Start

Start the MockBackend server in one shell:

```bash
conda activate llm-servelab
cd /lfs1/users/chyan/llm-servelab
./scripts/run_server.sh
```

Run the small streaming smoke benchmark in another shell:

```bash
./scripts/run_mock_benchmark.sh
```

The script checks `/health` and never starts a background server itself. The
equivalent command is:

```bash
python -m benchmark.cli \
  --config configs/benchmark/mock-smoke.yaml
```

Closed-loop example:

```bash
python -m benchmark.cli \
  --url http://127.0.0.1:8000/v1/chat/completions \
  --mode closed_loop \
  --concurrency 16 \
  --num-requests 100 \
  --workload synthetic \
  --input-len 128 \
  --output-len 32 \
  --tokenizer dummy \
  --stream
```

Open-loop Poisson example:

```bash
python -m benchmark.cli \
  --config configs/benchmark/open-loop-poisson.yaml
```

YAML values are defaults; explicit CLI arguments override them. Available
workloads are `synthetic`, `shared_prefix`, `multi_turn`, and `jsonl_trace`.

Every run creates a unique directory under `benchmark/results/`:

```text
benchmark/results/<UTC_TIMESTAMP>-<RANDOM_ID>/
├── manifest.json
├── requests.jsonl.gz
├── summary.json
└── report.md
```

Key metrics:

- TTFT: send to first non-empty streamed assistant content.
- TPOT: post-first-token generation time divided by remaining output tokens.
- ITL: adjacent streamed token observation intervals.
- E2E: send to response completion.
- Goodput: requests that succeed and satisfy every configured SLO.

Non-streaming responses have no measurable TTFT, TPOT, or ITL. Formal model
benchmarks require the real Hugging Face tokenizer:

```bash
pip install '.[benchmark]'
python -m benchmark.cli --tokenizer /path/to/local/tokenizer ...
```

`DummyTokenizer` and MockBackend are only for test plumbing; their numbers are
not real model performance. See
[`docs/BENCHMARK_METHODOLOGY.md`](docs/BENCHMARK_METHODOLOGY.md) for metric and
validity details.

On this shared server, keep results and model caches under
`/lfs1/users/chyan`. Do not write benchmark artifacts into Docker writable
layers or clean shared Docker data. Real result directories are gitignored.

## Single SGLang Worker Baseline

Prompt 3A supports one explicitly configured SGLang worker behind the Gateway.
It is a correctness and forwarding baseline, not multi-worker routing. The
worker uses the local `miles-img:latest` image only after the launcher verifies
its exact image ID; that mutable tag is not a reproducible release identity.

The launcher never touches existing containers. It creates only a
`llm-servelab-` container with `LLM-ServeLab`, `chyan`, and `prompt-3a` labels,
binds the selected model read-only, exposes the worker only on loopback, and
limits Docker logs. Confirm an approved idle GPU and a complete local model
before running it:

```bash
cd /lfs1/users/chyan/llm-servelab
scripts/launch_sglang_worker.sh \
  --image-id sha256:6e0b9f24bcf75cbe3ea72f22340eb9e85838220f3453a9044f419120e5ce79c6 \
  --gpu-id 0 \
  --model-path /lfs1/users/chyan/models/Qwen3-8B

scripts/check_worker_readiness.sh --url http://127.0.0.1:18300
```

Start the Gateway in a second shell with the single-worker configuration:

```bash
conda activate llm-servelab
python -m servelab.server.app --config configs/server-sglang-single.yaml
```

Run matched direct and Gateway smoke benchmarks with the real local tokenizer.
Prompt 3A does not install packages. On this host, it uses the existing
user-owned `miles-dev` tokenizer runtime in offline mode:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$PWD \
  conda run -n miles-dev python -m benchmark.cli \
  --config configs/benchmark/sglang-direct-smoke.yaml --concurrency 1

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$PWD \
  conda run -n miles-dev python -m benchmark.cli \
  --config configs/benchmark/sglang-gateway-smoke.yaml --concurrency 1
```

Repeat each command with `--concurrency 2` and `--concurrency 4`. Compare the
two reports rather than interpreting either small run as a performance result.
Gateway-specific protocol and metric behavior is documented in
[`docs/WORKER_PROTOCOL.md`](docs/WORKER_PROTOCOL.md); the baseline record and
shared-server constraints are in
[`docs/REAL_WORKER_BASELINE.md`](docs/REAL_WORKER_BASELINE.md).

After the experiment, only stop the project-created worker through its
label-checking script:

```bash
scripts/stop_servelab_worker.sh --container-name llm-servelab-sglang-single
```

Do not stop or enter `mini-sgl-dev` or `miles-container`, do not modify
`miles-img:latest`, and do not run Docker cleanup commands on this shared host.

## Two-Worker Fleet Baseline

Prompt 3B creates two independent, project-labelled SGLang Workers and routes
only between HEALTHY workers. GPU IDs must be confirmed idle and in the same
NUMA group immediately before launch. The default baseline uses GPU 0 and GPU
1, host ports 18310/18311, and Gateway port 18081.

```bash
scripts/launch_sglang_worker_fleet.sh \
  --image-id sha256:6e0b9f24bcf75cbe3ea72f22340eb9e85838220f3453a9044f419120e5ce79c6 \
  --model-path /lfs1/users/chyan/models/Qwen3-8B \
  --gpu-ids 0,1 \
  --base-port 18310

python -m servelab.server.app --config configs/server-sglang-two-workers.yaml
```

`configs/server-sglang-two-workers.yaml` selects `round_robin`; use
`configs/server-sglang-two-workers-least-active.yaml` for the matched
`least_active` alternative, then restart only the Gateway. Benchmark with the
existing offline tokenizer runtime:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$PWD \
  conda run -n miles-dev python -m benchmark.cli \
  --config configs/benchmark/sglang-fleet-round-robin.yaml
```

Use `sglang-fleet-least-active.yaml`, `sglang-fleet-mixed.yaml`, and
`sglang-fleet-poisson.yaml` for the other baseline workloads. Stop only the
two verified Prompt 3B Workers when the experiment ends:

```bash
scripts/stop_servelab_worker_fleet.sh
```

See [`docs/ROUTER_DESIGN.md`](docs/ROUTER_DESIGN.md) and
[`docs/TWO_WORKER_BASELINE.md`](docs/TWO_WORKER_BASELINE.md) for routing,
metrics, safety, and interpretation limits.

## Prefix Directory And Live KV Events

Prompt 4A added a token-block Prefix Directory and shadow analysis. Prompt 4B
validated the fixed SGLang `0.5.6.post2` ZMQ KV event path end to end, verified
16-token runtime blocks, and added experimental prefix-affinity and
load-and-prefix routers with strict least-active fallback and deterministic
canary support.

The default server still has live prefix routing disabled. The real event,
sequential shadow, and canary mechanics gates passed, but the three-repeat GPU
matrix did not show a general stable performance advantage and found a
no-shared-prefix TTFT regression. Active policies must therefore be selected
only through explicit `server-sglang-4b-*.yaml` experiment configs.

Run the CPU-only deterministic replay without starting a model Worker:

```bash
python scripts/replay_prefix_directory.py \
  --config configs/prefix/replay-shared-prefix.yaml \
  --output benchmark/results/prefix_shared_summary.json

python scripts/replay_prefix_directory.py \
  --config configs/prefix/replay-multi-turn.yaml \
  --output benchmark/results/prefix_multi_turn_summary.json
```

Replay outputs contain only aggregate data. Estimated matched or saved tokens
are not measured TTFT or throughput gains. Prompt 4B's tracked summaries are
`benchmark/examples/live_kv_4b_validation_summary.json` and
`benchmark/examples/prefix_routing_4b_summary.json`. Full records remain in the
ignored results directory. See
[`docs/PREFIX_DIRECTORY_DESIGN.md`](docs/PREFIX_DIRECTORY_DESIGN.md),
[`docs/SGLANG_KV_CAPABILITY_REPORT.md`](docs/SGLANG_KV_CAPABILITY_REPORT.md),
[`docs/LIVE_KV_EVENT_VALIDATION.md`](docs/LIVE_KV_EVENT_VALIDATION.md),
[`docs/PREFIX_ROUTER_DESIGN.md`](docs/PREFIX_ROUTER_DESIGN.md), and
[`docs/PREFIX_ROUTING_EXPERIMENT.md`](docs/PREFIX_ROUTING_EXPERIMENT.md).

## Predicted-Latency Shadow Predictor

Prompt 5A adds an optional analytical plus online-linear predictor for
selected-Worker TTFT, E2E, and SLO probability. It is disabled by default and
cannot alter routing: the actual Worker is selected by least-active before the
shadow prediction runs. Request features reuse trusted token counts; the
predictor does not rerun chat templating, tokenization, or prefix hashing.

Run the privacy-safe chronological replay without Docker or GPU:

```bash
conda activate llm-servelab
cd /lfs1/users/chyan/llm-servelab
python -m benchmark.predictor_replay
```

The aggregate output is
`benchmark/examples/predictor_offline_summary.json`. Full historical benchmark
records remain ignored. Prompt 5A's current offline quality gate is `FAIL`, so
the real shadow-on/off GPU matrix was intentionally not started and Prompt 5B
active canary is not allowed. The guarded entry point rechecks that gate and
refuses Docker work while it remains failed:

```bash
scripts/run_predictor_shadow_5a.sh
```

See [`docs/PREDICTED_LATENCY_DESIGN.md`](docs/PREDICTED_LATENCY_DESIGN.md),
[`docs/PREDICTOR_OFFLINE_REPLAY.md`](docs/PREDICTOR_OFFLINE_REPLAY.md), and
[`docs/PREDICTOR_SHADOW_EXPERIMENT.md`](docs/PREDICTOR_SHADOW_EXPERIMENT.md).

## Run Tests

```bash
cd llm-servelab
pytest
```

## Project Layout

```text
llm-servelab/
├── README.md
├── pyproject.toml
├── requirements.txt
├── configs/
│   ├── server.yaml
│   ├── benchmark/
│   └── workers/
├── benchmark/
│   ├── cli.py
│   ├── runner.py
│   ├── client.py
│   ├── workloads.py
│   ├── metrics.py
│   └── results/
├── docs/
│   ├── BENCHMARK_METHODOLOGY.md
│   ├── REAL_WORKER_BASELINE.md
│   └── WORKER_PROTOCOL.md
├── scripts/
│   ├── run_server.sh
│   └── run_mock_benchmark.sh
├── runtime/
│   ├── configs/
│   ├── logs/
│   ├── manifests/
│   └── pids/
├── servelab/
│   ├── server/
│   │   ├── app.py
│   │   ├── schemas.py
│   │   └── streaming.py
│   ├── core/
│   │   ├── request.py
│   │   ├── request_queue.py
│   │   ├── scheduler.py
│   │   ├── engine.py
│   │   └── metrics.py
│   ├── backends/
│   │   ├── base.py
│   │   └── mock_backend.py
│   ├── utils/
│       ├── config.py
│       └── logger.py
│   └── workers/
│       ├── base.py
│       └── sglang_client.py
└── tests/
```
