#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
started=()

cleanup() {
  for pair in "${started[@]}"; do
    IFS='|' read -r name worker <<< "$pair"
    labels="$(docker container inspect "$name" --format '{{index .Config.Labels "com.llm-servelab.project"}}|{{index .Config.Labels "com.llm-servelab.owner"}}|{{index .Config.Labels "com.llm-servelab.stage"}}|{{index .Config.Labels "com.llm-servelab.worker-id"}}' 2>/dev/null || true)"
    if [[ "$labels" == "LLM-ServeLab|chyan|prompt-4co|$worker" ]]; then
      docker stop -t 60 "$name" >/dev/null || true
    fi
  done
}
trap cleanup ERR HUP INT TERM

for pair in "llm-servelab-sglang-4co-a|sglang-4co-a" "llm-servelab-sglang-4co-b|sglang-4co-b"; do
  IFS='|' read -r name worker <<< "$pair"
  metadata="$(docker container inspect "$name" --format '{{.State.Status}}|{{index .Config.Labels "com.llm-servelab.project"}}|{{index .Config.Labels "com.llm-servelab.owner"}}|{{index .Config.Labels "com.llm-servelab.stage"}}|{{index .Config.Labels "com.llm-servelab.worker-id"}}' 2>/dev/null || true)"
  if [[ "$metadata" != "exited|LLM-ServeLab|chyan|prompt-4co|$worker" ]]; then
    echo "Refusing start: state or ownership labels do not match for $name" >&2
    exit 1
  fi
done

for gpu in 0 1; do
  read -r used utilization <<< "$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits -i "$gpu" | tr -d ' ' | tr ',' ' ')"
  if (( used > 100 || utilization > 5 )); then
    echo "GPU $gpu is not idle (memory=${used}MiB utilization=${utilization}%)" >&2
    exit 1
  fi
done

for pair in "llm-servelab-sglang-4co-a|sglang-4co-a" "llm-servelab-sglang-4co-b|sglang-4co-b"; do
  IFS='|' read -r name worker <<< "$pair"
  docker start "$name" >/dev/null
  started+=("$name|$worker")
done

"$ROOT/scripts/check_worker_fleet.sh" --base-port 18810 --timeout-seconds 600
trap - ERR HUP INT TERM
echo "prompt_4co_workers_resumed inference_ports=18810,18811 event_ports=18820,18821"
