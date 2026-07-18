#!/usr/bin/env bash
set -euo pipefail

IMAGE_ID="sha256:6e0b9f24bcf75cbe3ea72f22340eb9e85838220f3453a9044f419120e5ce79c6"
MODEL="/lfs1/users/chyan/models/Qwen3-8B"
HF_CACHE="/lfs1/users/chyan/.cache/huggingface"
GPU_A="${1:-0}"
GPU_B="${2:-1}"

if [[ "$GPU_A" == "$GPU_B" ]]; then
  echo "Two distinct GPU IDs are required" >&2
  exit 2
fi
if [[ ! -f "$MODEL/config.json" || ! -f "$MODEL/tokenizer_config.json" ]]; then
  echo "Pinned local model is incomplete: $MODEL" >&2
  exit 1
fi
if ! docker image inspect "$IMAGE_ID" >/dev/null 2>&1; then
  echo "Pinned image ID is unavailable locally; refusing pull/build" >&2
  exit 1
fi

for name in llm-servelab-sglang-5a-a llm-servelab-sglang-5a-b; do
  if docker container inspect "$name" >/dev/null 2>&1; then
    echo "Container already exists; refusing overwrite: $name" >&2
    exit 1
  fi
done

for gpu in "$GPU_A" "$GPU_B"; do
  read -r used utilization <<< "$(
    nvidia-smi \
      --query-gpu=memory.used,utilization.gpu \
      --format=csv,noheader,nounits \
      -i "$gpu" | tr -d ' ' | tr ',' ' '
  )"
  if (( used > 100 || utilization > 5 )); then
    echo "GPU $gpu is not idle (memory=${used}MiB utilization=${utilization}%)" >&2
    exit 1
  fi
done

created=()
cleanup() {
  for pair in "${created[@]}"; do
    IFS='|' read -r name worker <<< "$pair"
    labels="$(
      docker container inspect "$name" \
        --format '{{index .Config.Labels "com.llm-servelab.project"}}|{{index .Config.Labels "com.llm-servelab.owner"}}|{{index .Config.Labels "com.llm-servelab.stage"}}|{{index .Config.Labels "com.llm-servelab.worker-id"}}' \
        2>/dev/null || true
    )"
    if [[ "$labels" == "LLM-ServeLab|chyan|prompt-5a|$worker" ]]; then
      docker stop -t 60 "$name" >/dev/null || true
    fi
  done
}
trap cleanup ERR HUP INT TERM

launch() {
  local name="$1" worker="$2" gpu="$3" port="$4"
  docker run -d \
    --pull never \
    --name "$name" \
    --gpus "device=$gpu" \
    --shm-size 32g \
    --network bridge \
    -p "127.0.0.1:${port}:30000" \
    --label com.llm-servelab.project=LLM-ServeLab \
    --label com.llm-servelab.owner=chyan \
    --label com.llm-servelab.stage=prompt-5a \
    --label com.llm-servelab.worker-id="$worker" \
    --log-driver local \
    --log-opt max-size=20m \
    --log-opt max-file=2 \
    --mount "type=bind,src=$MODEL,dst=/models/model,readonly" \
    --mount "type=bind,src=$HF_CACHE,dst=/hf-cache,readonly" \
    -e HF_HOME=/hf-cache \
    -e TRANSFORMERS_CACHE=/hf-cache \
    -e HF_HUB_OFFLINE=1 \
    -e TRANSFORMERS_OFFLINE=1 \
    --entrypoint /bin/bash \
    "$IMAGE_ID" \
    -lc "exec python3 -m sglang.launch_server --model-path /models/model --host 0.0.0.0 --port 30000 --mem-fraction-static 0.70 --page-size 16 --enable-metrics --enable-cache-report" \
    >/dev/null
  created+=("$name|$worker")
}

launch llm-servelab-sglang-5a-a sglang-5a-a "$GPU_A" 18910
launch llm-servelab-sglang-5a-b sglang-5a-b "$GPU_B" 18911

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
"$ROOT/scripts/check_worker_fleet.sh" --base-port 18910 --timeout-seconds 600
trap - ERR HUP INT TERM
echo "prompt_5a_workers_ready inference_ports=18910,18911"
