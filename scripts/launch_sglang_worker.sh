#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNTIME_ROOT="$PROJECT_ROOT/runtime"
CONTAINER_NAME="llm-servelab-sglang-single"
IMAGE="miles-img:latest"
IMAGE_ID=""
GPU_ID=""
MODEL_PATH=""
CONTAINER_MODEL_PATH="/models/model"
HOST_PORT="18300"
CONTAINER_PORT="30000"
MEM_FRACTION_STATIC="0.70"
SHM_SIZE="32g"
LOG_DIR="$RUNTIME_ROOT/logs"
HF_CACHE="/lfs1/users/chyan/.cache/huggingface"

usage() {
  cat <<'EOF'
Usage: scripts/launch_sglang_worker.sh --image-id IMAGE_ID --gpu-id GPU_ID --model-path PATH [options]

Required:
  --image-id ID                 Expected immutable Docker image ID
  --gpu-id ID                   One approved, idle GPU ID
  --model-path PATH             Host model directory mounted read-only

Options:
  --container-name NAME         Default: llm-servelab-sglang-single
  --image IMAGE                 Default: miles-img:latest
  --host-port PORT              Default: 18300 (loopback only)
  --container-port PORT         Default: 30000
  --mem-fraction-static VALUE   Default: 0.70
  --shm-size SIZE               Default: 32g
  --log-dir PATH                Default: runtime/logs
  --help                        Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --container-name) CONTAINER_NAME="$2"; shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    --image-id) IMAGE_ID="$2"; shift 2 ;;
    --gpu-id) GPU_ID="$2"; shift 2 ;;
    --model-path) MODEL_PATH="$2"; shift 2 ;;
    --host-port) HOST_PORT="$2"; shift 2 ;;
    --container-port) CONTAINER_PORT="$2"; shift 2 ;;
    --mem-fraction-static) MEM_FRACTION_STATIC="$2"; shift 2 ;;
    --shm-size) SHM_SIZE="$2"; shift 2 ;;
    --log-dir) LOG_DIR="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ "$CONTAINER_NAME" != llm-servelab-* ]]; then
  echo "Container name must start with llm-servelab-" >&2
  exit 2
fi
if [[ -z "$IMAGE_ID" || -z "$GPU_ID" || -z "$MODEL_PATH" ]]; then
  echo "--image-id, --gpu-id, and --model-path are required" >&2
  exit 2
fi
if [[ ! -d "$MODEL_PATH" ]]; then
  echo "Model directory does not exist: $MODEL_PATH" >&2
  exit 2
fi
if [[ ! -f "$MODEL_PATH/config.json" || ! -f "$MODEL_PATH/tokenizer_config.json" ]]; then
  echo "Model directory is missing config.json or tokenizer_config.json" >&2
  exit 2
fi
if [[ ! -d "$HF_CACHE" ]]; then
  echo "Hugging Face cache directory does not exist: $HF_CACHE" >&2
  exit 2
fi

existing_image_id="$(docker image inspect "$IMAGE" --format '{{.Id}}')"
if [[ "$existing_image_id" != "$IMAGE_ID" ]]; then
  echo "Image ID mismatch for $IMAGE; refusing to run a mutable tag unexpectedly" >&2
  exit 1
fi
if docker container inspect "$CONTAINER_NAME" >/dev/null 2>&1; then
  labels="$(docker container inspect "$CONTAINER_NAME" --format '{{index .Config.Labels "com.llm-servelab.project"}} {{index .Config.Labels "com.llm-servelab.owner"}} {{index .Config.Labels "com.llm-servelab.stage"}}')"
  echo "Container already exists ($labels); refusing to alter it" >&2
  exit 1
fi
if ss -ltn "sport = :$HOST_PORT" | tail -n +2 | grep -q .; then
  echo "Host port $HOST_PORT is already in use; choose another approved high port" >&2
  exit 1
fi

mkdir -p "$RUNTIME_ROOT/logs" "$RUNTIME_ROOT/pids" "$RUNTIME_ROOT/manifests" "$LOG_DIR"
help_log="/runtime/logs/${CONTAINER_NAME}-launch-help.log"
server_command="set -e; python3 -m sglang.launch_server --help > ${help_log} 2>&1; exec python3 -m sglang.launch_server --model-path ${CONTAINER_MODEL_PATH} --host 0.0.0.0 --port ${CONTAINER_PORT} --mem-fraction-static ${MEM_FRACTION_STATIC} --enable-metrics"

container_id="$(docker run -d \
  --pull never \
  --name "$CONTAINER_NAME" \
  --gpus "device=$GPU_ID" \
  --shm-size "$SHM_SIZE" \
  --network bridge \
  -p "127.0.0.1:${HOST_PORT}:${CONTAINER_PORT}" \
  --label com.llm-servelab.project=LLM-ServeLab \
  --label com.llm-servelab.owner=chyan \
  --label com.llm-servelab.stage=prompt-3a \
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

printf '%s\n' "$container_id" > "$RUNTIME_ROOT/pids/${CONTAINER_NAME}.container_id"
printf '%s\n' "container_name=$CONTAINER_NAME" > "$RUNTIME_ROOT/manifests/${CONTAINER_NAME}.env"
printf '%s\n' "image_id=$IMAGE_ID" >> "$RUNTIME_ROOT/manifests/${CONTAINER_NAME}.env"
printf '%s\n' "gpu_id=$GPU_ID" >> "$RUNTIME_ROOT/manifests/${CONTAINER_NAME}.env"
printf '%s\n' "host_port=$HOST_PORT" >> "$RUNTIME_ROOT/manifests/${CONTAINER_NAME}.env"
printf '%s\n' "model_path_id=$(basename "$MODEL_PATH")" >> "$RUNTIME_ROOT/manifests/${CONTAINER_NAME}.env"
printf '%s\n' "container_id=$container_id" >> "$RUNTIME_ROOT/manifests/${CONTAINER_NAME}.env"
echo "worker_started container=$CONTAINER_NAME host_url=http://127.0.0.1:$HOST_PORT"
