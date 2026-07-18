#!/usr/bin/env bash
set -euo pipefail

for pair in \
  "llm-servelab-sglang-5a-a|sglang-5a-a" \
  "llm-servelab-sglang-5a-b|sglang-5a-b"; do
  IFS='|' read -r name worker <<< "$pair"
  labels="$(
    docker container inspect "$name" \
      --format '{{index .Config.Labels "com.llm-servelab.project"}}|{{index .Config.Labels "com.llm-servelab.owner"}}|{{index .Config.Labels "com.llm-servelab.stage"}}|{{index .Config.Labels "com.llm-servelab.worker-id"}}' \
      2>/dev/null || true
  )"
  if [[ "$labels" != "LLM-ServeLab|chyan|prompt-5a|$worker" ]]; then
    echo "Refusing stop: ownership labels do not match for $name" >&2
    exit 1
  fi
done

docker stop -t 60 \
  llm-servelab-sglang-5a-a \
  llm-servelab-sglang-5a-b
