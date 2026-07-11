#!/usr/bin/env bash
set -euo pipefail

for pair in "llm-servelab-sglang-a|sglang-a" "llm-servelab-sglang-b|sglang-b"; do
  IFS='|' read -r container_name worker_id <<< "$pair"
  if ! docker container inspect "$container_name" >/dev/null 2>&1; then
    echo "Container does not exist: $container_name" >&2
    exit 1
  fi
  labels="$(docker container inspect "$container_name" --format '{{index .Config.Labels "com.llm-servelab.project"}}|{{index .Config.Labels "com.llm-servelab.owner"}}|{{index .Config.Labels "com.llm-servelab.stage"}}|{{index .Config.Labels "com.llm-servelab.worker-id"}}')"
  if [[ "$labels" != "LLM-ServeLab|chyan|prompt-3b|$worker_id" ]]; then
    echo "Ownership labels do not match Prompt 3B for $container_name" >&2
    exit 1
  fi
done

docker stop --time 30 llm-servelab-sglang-a
docker stop --time 30 llm-servelab-sglang-b
