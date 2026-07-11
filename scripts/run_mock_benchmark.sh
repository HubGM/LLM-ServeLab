#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

source /lfs1/users/chyan/miniconda3/bin/activate llm-servelab
export HF_HOME=/lfs1/users/chyan/.cache/huggingface
export TRANSFORMERS_CACHE=/lfs1/users/chyan/.cache/huggingface
export SERVELAB_RESULTS_DIR="${PROJECT_DIR}/benchmark/results"
SERVELAB_BASE_URL="${SERVELAB_BASE_URL:-http://127.0.0.1:8000}"

cd "${PROJECT_DIR}"

if ! curl --fail --silent --show-error "${SERVELAB_BASE_URL}/health" \
  | python -c 'import json, sys; payload = json.load(sys.stdin); raise SystemExit(0 if payload == {"status": "ok"} else 1)'; then
  printf 'LLM-ServeLab server is not healthy at %s.\n' "${SERVELAB_BASE_URL}" >&2
  printf 'Start it in another shell with: ./scripts/run_server.sh\n' >&2
  exit 1
fi

python -m benchmark.cli \
  --config configs/benchmark/mock-smoke.yaml \
  --url "${SERVELAB_BASE_URL}/v1/chat/completions" \
  "$@"
