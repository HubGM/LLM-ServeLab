#!/usr/bin/env bash
set -euo pipefail

CONTAINER_NAME="llm-servelab-sglang-single"

usage() {
  cat <<'EOF'
Usage: scripts/stop_servelab_worker.sh [--container-name NAME]

Only a container carrying all Prompt 3A LLM-ServeLab labels can be stopped.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --container-name) CONTAINER_NAME="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ "$CONTAINER_NAME" != llm-servelab-* ]]; then
  echo "Refusing a container name outside the llm-servelab- namespace" >&2
  exit 2
fi
if ! docker container inspect "$CONTAINER_NAME" >/dev/null 2>&1; then
  echo "Container does not exist: $CONTAINER_NAME" >&2
  exit 1
fi
labels="$(docker container inspect "$CONTAINER_NAME" --format '{{index .Config.Labels "com.llm-servelab.project"}}|{{index .Config.Labels "com.llm-servelab.owner"}}|{{index .Config.Labels "com.llm-servelab.stage"}}')"
if [[ "$labels" != "LLM-ServeLab|chyan|prompt-3a" ]]; then
  echo "Ownership labels do not match Prompt 3A; refusing to stop container" >&2
  exit 1
fi

docker stop --time 30 "$CONTAINER_NAME"
