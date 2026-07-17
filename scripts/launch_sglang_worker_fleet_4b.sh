#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE_TAG="miles-img:latest"
IMAGE_ID=""
MODEL=""
GPUS=""
BASE_PORT=18710
EVENT_BASE_PORT=18720
PAGE_SIZE=16

while [[ $# -gt 0 ]]; do
  case "$1" in
    --image-id) IMAGE_ID="$2"; shift 2 ;;
    --model-path) MODEL="$2"; shift 2 ;;
    --gpu-ids) GPUS="$2"; shift 2 ;;
    --base-port) BASE_PORT="$2"; shift 2 ;;
    --event-base-port) EVENT_BASE_PORT="$2"; shift 2 ;;
    --page-size) PAGE_SIZE="$2"; shift 2 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

IFS=',' read -r GPU_A GPU_B EXTRA <<< "$GPUS"
if [[ -z "$IMAGE_ID" || -z "$MODEL" || -z "$GPU_A" || -z "$GPU_B" || -n "${EXTRA:-}" || "$GPU_A" == "$GPU_B" ]]; then
  echo "--image-id, --model-path, and two distinct --gpu-ids are required" >&2
  exit 2
fi
if [[ ! "$PAGE_SIZE" =~ ^[1-9][0-9]*$ ]]; then
  echo "--page-size must be a positive integer" >&2
  exit 2
fi
if [[ ! -f "$MODEL/config.json" || ! -f "$MODEL/tokenizer_config.json" ]]; then
  echo "Local model is incomplete: $MODEL" >&2
  exit 1
fi
if [[ "$(docker image inspect "$IMAGE_TAG" --format '{{.Id}}')" != "$IMAGE_ID" ]]; then
  echo "Image ID mismatch for $IMAGE_TAG" >&2
  exit 1
fi

for name in llm-servelab-sglang-4b-a llm-servelab-sglang-4b-b; do
  if docker container inspect "$name" >/dev/null 2>&1; then
    echo "Container already exists: $name" >&2
    exit 1
  fi
done

for gpu in "$GPU_A" "$GPU_B"; do
  read -r used utilization <<< "$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits -i "$gpu" | tr -d ' ' | tr ',' ' ')"
  if (( used > 100 || utilization > 5 )); then
    echo "GPU $gpu is not idle (memory=${used}MiB utilization=${utilization}%)" >&2
    exit 1
  fi
done

HF_CACHE="/lfs1/users/chyan/.cache/huggingface"
created=()
cleanup() {
  for pair in "${created[@]}"; do
    IFS='|' read -r name worker <<< "$pair"
    labels="$(docker container inspect "$name" --format '{{index .Config.Labels "com.llm-servelab.project"}}|{{index .Config.Labels "com.llm-servelab.owner"}}|{{index .Config.Labels "com.llm-servelab.stage"}}|{{index .Config.Labels "com.llm-servelab.worker-id"}}' 2>/dev/null || true)"
    if [[ "$labels" == "LLM-ServeLab|chyan|prompt-4b|$worker" ]]; then
      docker stop -t 60 "$name" >/dev/null || true
    fi
  done
}
trap cleanup ERR INT TERM

launch() {
  local name="$1" worker="$2" gpu="$3" port="$4" event_port="$5"
  local event_config
  event_config='{"publisher":"zmq","endpoint":"tcp://*:19120","topic":"kv-events","buffer_steps":1,"hwm":100000,"max_queue_size":100000}'
  docker run -d --pull never --name "$name" --gpus "device=$gpu" \
    --shm-size 32g --network bridge \
    -p "127.0.0.1:${port}:30000" \
    -p "127.0.0.1:${event_port}:19120" \
    --label com.llm-servelab.project=LLM-ServeLab \
    --label com.llm-servelab.owner=chyan \
    --label com.llm-servelab.stage=prompt-4b \
    --label com.llm-servelab.worker-id="$worker" \
    --log-driver local --log-opt max-size=20m --log-opt max-file=2 \
    --mount "type=bind,src=$MODEL,dst=/models/model,readonly" \
    --mount "type=bind,src=$HF_CACHE,dst=/hf-cache,readonly" \
    -e HF_HOME=/hf-cache -e TRANSFORMERS_CACHE=/hf-cache \
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
    --entrypoint /bin/bash "$IMAGE_ID" -lc \
    "exec python3 -m sglang.launch_server --model-path /models/model --host 0.0.0.0 --port 30000 --mem-fraction-static 0.70 --page-size $PAGE_SIZE --enable-metrics --enable-cache-report --kv-events-config '$event_config'" >/dev/null
  created+=("$name|$worker")
}

launch llm-servelab-sglang-4b-a sglang-4b-a "$GPU_A" "$BASE_PORT" "$EVENT_BASE_PORT"
launch llm-servelab-sglang-4b-b sglang-4b-b "$GPU_B" "$((BASE_PORT + 1))" "$((EVENT_BASE_PORT + 1))"
"$ROOT/scripts/check_worker_fleet.sh" --base-port "$BASE_PORT" --timeout-seconds 600
trap - ERR INT TERM
echo "prompt_4b_workers_ready inference_ports=${BASE_PORT},$((BASE_PORT + 1)) event_ports=${EVENT_BASE_PORT},$((EVENT_BASE_PORT + 1)) page_size_configured=$PAGE_SIZE"
