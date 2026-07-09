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
│   └── server.yaml
├── scripts/
│   └── run_server.sh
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
