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
│   └── benchmark/
├── benchmark/
│   ├── cli.py
│   ├── runner.py
│   ├── client.py
│   ├── workloads.py
│   ├── metrics.py
│   └── results/
├── docs/
│   └── BENCHMARK_METHODOLOGY.md
├── scripts/
│   ├── run_server.sh
│   └── run_mock_benchmark.sh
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
│   └── utils/
│       ├── config.py
│       └── logger.py
└── tests/
```
