#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNTIME_ROOT="$PROJECT_ROOT/runtime"
IMAGE="miles-img:latest"
IMAGE_ID=""
MODEL_PATH=""
GPU_IDS=""
BASE_PORT="18310"
CONTAINER_PORT="30000"
MEM_FRACTION_STATIC="0.70"
SHM_SIZE="32g"
LOG_DIR="$RUNTIME_ROOT/logs"
CONFIG_OUTPUT="$RUNTIME_ROOT/configs/sglang-two-workers.yaml"
HF_CACHE="/lfs1/users/chyan/.cache/huggingface"
CONTAINER_MODEL_PATH="/models/model"

usage() {
  cat <<'EOF'
Usage: scripts/launch_sglang_worker_fleet.sh --image-id ID --model-path PATH --gpu-ids A,B [options]

The script creates only llm-servelab-sglang-a and llm-servelab-sglang-b with
Prompt 3B labels. It never pulls images and refuses existing container names.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --image) IMAGE="$2"; shift 2 ;;
    --image-id) IMAGE_ID="$2"; shift 2 ;;
    --model-path) MODEL_PATH="$2"; shift 2 ;;
    --gpu-ids) GPU_IDS="$2"; shift 2 ;;
    --base-port) BASE_PORT="$2"; shift 2 ;;
    --container-port) CONTAINER_PORT="$2"; shift 2 ;;
    --shm-size) SHM_SIZE="$2"; shift 2 ;;
    --mem-fraction-static) MEM_FRACTION_STATIC="$2"; shift 2 ;;
    --log-dir) LOG_DIR="$2"; shift 2 ;;
    --config-output) CONFIG_OUTPUT="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

IFS=',' read -r GPU_A GPU_B EXTRA <<< "$GPU_IDS"
if [[ -z "$IMAGE_ID" || -z "$MODEL_PATH" || -z "$GPU_A" || -z "$GPU_B" || -n "${EXTRA:-}" ]]; then
  echo "--image-id, --model-path, and exactly two comma-separated --gpu-ids are required" >&2
  exit 2
fi
if [[ "$GPU_A" == "$GPU_B" ]]; then
  echo "Fleet workers must use two distinct GPUs" >&2
  exit 2
fi
if [[ ! -d "$MODEL_PATH" || ! -f "$MODEL_PATH/config.json" || ! -f "$MODEL_PATH/tokenizer_config.json" ]]; then
  echo "Model path is incomplete: $MODEL_PATH" >&2
  exit 2
fi
if [[ ! -d "$HF_CACHE" ]]; then
  echo "Hugging Face cache directory does not exist: $HF_CACHE" >&2
  exit 2
fi

actual_image_id="$(docker image inspect "$IMAGE" --format '{{.Id}}')"
if [[ "$actual_image_id" != "$IMAGE_ID" ]]; then
  echo "Image ID mismatch; refusing to use a mutable tag unexpectedly" >&2
  exit 1
fi

PORT_A="$BASE_PORT"
PORT_B=$((BASE_PORT + 1))
for container_name in llm-servelab-sglang-a llm-servelab-sglang-b; do
  if docker container inspect "$container_name" >/dev/null 2>&1; then
    labels="$(docker container inspect "$container_name" --format '{{index .Config.Labels "com.llm-servelab.project"}}|{{index .Config.Labels "com.llm-servelab.owner"}}|{{index .Config.Labels "com.llm-servelab.stage"}}')"
    echo "Container already exists: $container_name ($labels); refusing to alter it" >&2
    exit 1
  fi
done
for port in "$PORT_A" "$PORT_B"; do
  if ss -ltn "sport = :$port" | tail -n +2 | grep -q .; then
    echo "Host port already in use: $port" >&2
    exit 1
  fi
done

mkdir -p "$RUNTIME_ROOT/logs" "$RUNTIME_ROOT/pids" "$RUNTIME_ROOT/manifests" "$(dirname "$CONFIG_OUTPUT")" "$LOG_DIR"
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader > "$LOG_DIR/prompt-3b-gpu-before.log"

created=()
stop_created() {
  for container_name in "${created[@]}"; do
    labels="$(docker container inspect "$container_name" --format '{{index .Config.Labels "com.llm-servelab.project"}}|{{index .Config.Labels "com.llm-servelab.owner"}}|{{index .Config.Labels "com.llm-servelab.stage"}}' 2>/dev/null || true)"
    if [[ "$labels" == "LLM-ServeLab|chyan|prompt-3b" ]]; then
      docker stop --time 30 "$container_name" >/dev/null || true
    fi
  done
}

launch_one() {
  local worker_id="$1"
  local gpu_id="$2"
  local host_port="$3"
  local container_name="llm-servelab-sglang-${worker_id##sglang-}"
  local help_log="/runtime/logs/${container_name}-launch-help.log"
  local server_command="set -e; python3 -m sglang.launch_server --help > ${help_log} 2>&1; exec python3 -m sglang.launch_server --model-path ${CONTAINER_MODEL_PATH} --host 0.0.0.0 --port ${CONTAINER_PORT} --mem-fraction-static ${MEM_FRACTION_STATIC} --enable-metrics"
  local container_id
  container_id="$(docker run -d \
    --pull never \
    --name "$container_name" \
    --gpus "device=$gpu_id" \
    --shm-size "$SHM_SIZE" \
    --network bridge \
    -p "127.0.0.1:${host_port}:${CONTAINER_PORT}" \
    --label com.llm-servelab.project=LLM-ServeLab \
    --label com.llm-servelab.owner=chyan \
    --label com.llm-servelab.stage=prompt-3b \
    --label com.llm-servelab.worker-id="$worker_id" \
    --log-driver local \
    --log-opt max-size=20m \
    --log-opt max-file=2 \
    --mount "type=bind,src=$MODEL_PATH,dst=$CONTAINER_MODEL_PATH,readonly" \
    --mount "type=bind,src=$HF_CACHE,dst=/hf-cache" \
    --mount "type=bind,src=$LOG_DIR,dst=/runtime/logs" \
    -e HF_HOME=/hf-cache \
    -e TRANSFORMERS_CACHE=/hf-cache \
    --entrypoint /bin/bash \
    "$IMAGE" -lc "$server_command")"
  created+=("$container_name")
  printf '%s\n' "$container_id" > "$RUNTIME_ROOT/pids/${container_name}.container_id"
}

trap stop_created ERR
launch_one sglang-a "$GPU_A" "$PORT_A"
launch_one sglang-b "$GPU_B" "$PORT_B"
scripts/check_worker_fleet.sh --base-port "$BASE_PORT" --timeout-seconds 600
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader > "$LOG_DIR/prompt-3b-gpu-ready.log"

printf '%s\n' "workers:" > "$CONFIG_OUTPUT"
for worker_id in sglang-a sglang-b; do
  if [[ "$worker_id" == "sglang-a" ]]; then gpu_id="$GPU_A"; host_port="$PORT_A"; else gpu_id="$GPU_B"; host_port="$PORT_B"; fi
  printf '%s\n' "  - worker_id: $worker_id" >> "$CONFIG_OUTPUT"
  printf '%s\n' "    backend: sglang" >> "$CONFIG_OUTPUT"
  printf '%s\n' "    base_url: http://127.0.0.1:$host_port" >> "$CONFIG_OUTPUT"
  printf '%s\n' "    model: /models/model" >> "$CONFIG_OUTPUT"
  printf '%s\n' "    gpu_id: $gpu_id" >> "$CONFIG_OUTPUT"
  printf '%s\n' "    timeout_seconds: 120" >> "$CONFIG_OUTPUT"
done
printf '%s\n' "health:" "  interval_seconds: 2" "  timeout_seconds: 1" "  failure_threshold: 3" "  recovery_threshold: 2" >> "$CONFIG_OUTPUT"
printf '%s\n' "routing:" "  policy: round_robin" "max_gateway_concurrency: 64" >> "$CONFIG_OUTPUT"
echo "worker_fleet_started workers=sglang-a,sglang-b ports=${PORT_A},${PORT_B} config=$CONFIG_OUTPUT"
