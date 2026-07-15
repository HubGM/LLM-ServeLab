#!/usr/bin/env bash
set -euo pipefail
for pair in "llm-servelab-sglang-3cr-a|sglang-3cr-a" "llm-servelab-sglang-3cr-b|sglang-3cr-b"; do
  IFS='|' read -r name worker <<< "$pair"
  labels="$(docker container inspect "$name" --format '{{index .Config.Labels "com.llm-servelab.project"}}|{{index .Config.Labels "com.llm-servelab.owner"}}|{{index .Config.Labels "com.llm-servelab.stage"}}|{{index .Config.Labels "com.llm-servelab.worker-id"}}' 2>/dev/null || true)"
  if [[ "$labels" != "LLM-ServeLab|chyan|prompt-3cr|$worker" ]]; then
    echo "Refusing stop: ownership labels do not match for $name" >&2; exit 1
  fi
done
docker stop -t 60 llm-servelab-sglang-3cr-a llm-servelab-sglang-3cr-b
