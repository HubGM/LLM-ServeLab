#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNTIME_ROOT="$PROJECT_ROOT/runtime"
IMAGE="miles-img:latest"
IMAGE_ID=""
MODEL_PATH=""
GPU_IDS=""
BASE_PORT="18410"
CONTAINER_PORT="30000"
MEM_FRACTION_STATIC="0.70"
SHM_SIZE="32g"
HF_CACHE="/lfs1/users/chyan/.cache/huggingface"
LOG_DIR="$RUNTIME_ROOT/logs"
CONFIG_OUTPUT="$RUNTIME_ROOT/configs/sglang-3c-two-workers.yaml"

usage() {
  echo "Usage: $0 --image-id ID --model-path PATH --gpu-ids A,B [--base-port PORT]" >&2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --image-id) IMAGE_ID="$2"; shift 2 ;;
    --model-path) MODEL_PATH="$2"; shift 2 ;;
    --gpu-ids) GPU_IDS="$2"; shift 2 ;;
    --base-port) BASE_PORT="$2"; shift 2 ;;
    --log-dir) LOG_DIR="$2"; shift 2 ;;
    *) usage; exit 2 ;;
  esac
done

IFS=',' read -r GPU_A GPU_B EXTRA <<< "$GPU_IDS"
if [[ -z "$IMAGE_ID" || -z "$MODEL_PATH" || -z "$GPU_A" || -z "$GPU_B" || -n "${EXTRA:-}" || "$GPU_A" == "$GPU_B" ]]; then
  usage; exit 2
fi
if [[ ! -f "$MODEL_PATH/config.json" || ! -f "$MODEL_PATH/tokenizer_config.json" || ! -d "$HF_CACHE" ]]; then
  echo "Model or Hugging Face cache precondition is missing" >&2; exit 1
fi
if [[ "$(docker image inspect "$IMAGE" --format '{{.Id}}')" != "$IMAGE_ID" ]]; then
  echo "Image ID mismatch; refusing mutable-tag drift" >&2; exit 1
fi

PORT_A="$BASE_PORT"
PORT_B=$((BASE_PORT + 1))
for name in llm-servelab-sglang-3c-a llm-servelab-sglang-3c-b; do
  if docker container inspect "$name" >/dev/null 2>&1; then
    echo "Container already exists: $name; refusing to overwrite it" >&2; exit 1
  fi
done
for port in "$PORT_A" "$PORT_B"; do
  if ss -ltn "sport = :$port" | tail -n +2 | grep -q .; then
    echo "Host port already in use: $port" >&2; exit 1
  fi
done

mkdir -p "$LOG_DIR" "$RUNTIME_ROOT/pids" "$(dirname "$CONFIG_OUTPUT")"
created=()
cleanup() {
  for name in "${created[@]}"; do
    labels="$(docker container inspect "$name" --format '{{index .Config.Labels "com.llm-servelab.project"}}|{{index .Config.Labels "com.llm-servelab.owner"}}|{{index .Config.Labels "com.llm-servelab.stage"}}' 2>/dev/null || true)"
    if [[ "$labels" == "LLM-ServeLab|chyan|prompt-3c" ]]; then docker stop -t 60 "$name" >/dev/null || true; fi
  done
}
trap cleanup ERR INT TERM

launch_one() {
  local name="$1" worker_id="$2" gpu_id="$3" port="$4"
  local command="exec python3 -m sglang.launch_server --model-path /models/model --host 0.0.0.0 --port ${CONTAINER_PORT} --mem-fraction-static ${MEM_FRACTION_STATIC} --enable-metrics"
  docker run -d --pull never --name "$name" --gpus "device=$gpu_id" --shm-size "$SHM_SIZE" --network bridge \
    -p "127.0.0.1:${port}:${CONTAINER_PORT}" \
    --label com.llm-servelab.project=LLM-ServeLab \
    --label com.llm-servelab.owner=chyan \
    --label com.llm-servelab.stage=prompt-3c \
    --label com.llm-servelab.worker-id="$worker_id" \
    --log-driver local --log-opt max-size=20m --log-opt max-file=2 \
    --mount "type=bind,src=$MODEL_PATH,dst=/models/model,readonly" \
    --mount "type=bind,src=$HF_CACHE,dst=/hf-cache" \
    --mount "type=bind,src=$LOG_DIR,dst=/runtime/logs" \
    -e HF_HOME=/hf-cache -e TRANSFORMERS_CACHE=/hf-cache \
    --entrypoint /bin/bash "$IMAGE" -lc "$command" >/dev/null
  created+=("$name")
}

launch_one llm-servelab-sglang-3c-a sglang-3c-a "$GPU_A" "$PORT_A"
launch_one llm-servelab-sglang-3c-b sglang-3c-b "$GPU_B" "$PORT_B"
scripts/check_worker_fleet.sh --base-port "$BASE_PORT" --timeout-seconds 600

cat > "$CONFIG_OUTPUT" <<EOF
workers:
  - worker_id: sglang-3c-a
    backend: sglang
    base_url: http://127.0.0.1:${PORT_A}
    model: /models/model
    gpu_id: ${GPU_A}
    timeout_seconds: 120
  - worker_id: sglang-3c-b
    backend: sglang
    base_url: http://127.0.0.1:${PORT_B}
    model: /models/model
    gpu_id: ${GPU_B}
    timeout_seconds: 120
health:
  interval_seconds: 2
  timeout_seconds: 5
  failure_threshold: 3
  recovery_threshold: 2
routing:
  policy: round_robin
max_gateway_concurrency: 128
EOF
echo "prompt_3c_workers_ready ports=${PORT_A},${PORT_B} config=${CONFIG_OUTPUT}"
