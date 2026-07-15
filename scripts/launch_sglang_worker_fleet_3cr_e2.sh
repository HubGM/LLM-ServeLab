#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="miles-img:latest"
IMAGE_ID=""
MODEL=""
GPUS=""
BASE_PORT=18610
while [[ $# -gt 0 ]]; do
  case "$1" in
    --image-id) IMAGE_ID="$2"; shift 2 ;;
    --model-path) MODEL="$2"; shift 2 ;;
    --gpu-ids) GPUS="$2"; shift 2 ;;
    --base-port) BASE_PORT="$2"; shift 2 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done
IFS=',' read -r GPU_A GPU_B EXTRA <<< "$GPUS"
if [[ -z "$IMAGE_ID" || -z "$MODEL" || -z "$GPU_A" || -z "$GPU_B" || -n "${EXTRA:-}" || "$GPU_A" == "$GPU_B" ]]; then
  echo "--image-id, --model-path, and two distinct --gpu-ids are required" >&2; exit 2
fi
if [[ ! -f "$MODEL/config.json" || ! -f "$MODEL/tokenizer_config.json" ]]; then
  echo "Local model is incomplete" >&2; exit 1
fi
if [[ "$(docker image inspect "$IMAGE" --format '{{.Id}}')" != "$IMAGE_ID" ]]; then
  echo "Image ID mismatch" >&2; exit 1
fi
for name in llm-servelab-sglang-3cr-e2-a llm-servelab-sglang-3cr-e2-b; do
  if docker container inspect "$name" >/dev/null 2>&1; then
    echo "Container already exists: $name" >&2; exit 1
  fi
done
LOG_DIR="$ROOT/runtime/logs"
HF_CACHE="/lfs1/users/chyan/.cache/huggingface"
mkdir -p "$LOG_DIR"
created=()
cleanup() {
  for pair in "${created[@]}"; do
    IFS='|' read -r name worker <<< "$pair"
    labels="$(docker container inspect "$name" --format '{{index .Config.Labels "com.llm-servelab.project"}}|{{index .Config.Labels "com.llm-servelab.owner"}}|{{index .Config.Labels "com.llm-servelab.stage"}}|{{index .Config.Labels "com.llm-servelab.worker-id"}}' 2>/dev/null || true)"
    if [[ "$labels" == "LLM-ServeLab|chyan|prompt-3cr-e2|$worker" ]]; then
      docker stop -t 60 "$name" >/dev/null || true
    fi
  done
}
trap cleanup ERR INT TERM
launch() {
  local name="$1" worker="$2" gpu="$3" port="$4"
  docker run -d --pull never --name "$name" --gpus "device=$gpu" --shm-size 32g --network bridge \
    -p "127.0.0.1:${port}:30000" \
    --label com.llm-servelab.project=LLM-ServeLab --label com.llm-servelab.owner=chyan \
    --label com.llm-servelab.stage=prompt-3cr-e2 --label com.llm-servelab.worker-id="$worker" \
    --log-driver local --log-opt max-size=20m --log-opt max-file=2 \
    --mount "type=bind,src=$MODEL,dst=/models/model,readonly" \
    --mount "type=bind,src=$HF_CACHE,dst=/hf-cache,readonly" \
    --mount "type=bind,src=$LOG_DIR,dst=/runtime/logs" \
    -e HF_HOME=/hf-cache -e TRANSFORMERS_CACHE=/hf-cache \
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
    --entrypoint /bin/bash "$IMAGE_ID" -lc \
    "exec python3 -m sglang.launch_server --model-path /models/model --host 0.0.0.0 --port 30000 --mem-fraction-static 0.70 --enable-metrics" >/dev/null
  created+=("$name|$worker")
}
launch llm-servelab-sglang-3cr-e2-a sglang-3cr-e2-a "$GPU_A" "$BASE_PORT"
launch llm-servelab-sglang-3cr-e2-b sglang-3cr-e2-b "$GPU_B" "$((BASE_PORT + 1))"
scripts/check_worker_fleet.sh --base-port "$BASE_PORT" --timeout-seconds 600
echo "prompt_3cr_e2_workers_ready ports=${BASE_PORT},$((BASE_PORT + 1))"
