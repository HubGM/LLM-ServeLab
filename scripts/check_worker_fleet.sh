#!/usr/bin/env bash
set -euo pipefail

BASE_PORT=""
TIMEOUT_SECONDS=600
INTERVAL_SECONDS=5

usage() {
  cat <<'EOF'
Usage: scripts/check_worker_fleet.sh --base-port PORT [options]

Checks prompt-3b Worker A at PORT and Worker B at PORT+1. Each worker must
serve both /health and /v1/models before the shared deadline expires.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --base-port) BASE_PORT="$2"; shift 2 ;;
    --timeout-seconds) TIMEOUT_SECONDS="$2"; shift 2 ;;
    --interval-seconds) INTERVAL_SECONDS="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "$BASE_PORT" ]]; then
  echo "--base-port is required" >&2
  exit 2
fi

ready() {
  local port="$1"
  curl --fail --silent --show-error "http://127.0.0.1:${port}/health" >/dev/null 2>&1 && \
    curl --fail --silent --show-error "http://127.0.0.1:${port}/v1/models" >/dev/null 2>&1
}

port_a="$BASE_PORT"
port_b=$((BASE_PORT + 1))
deadline=$((SECONDS + TIMEOUT_SECONDS))
while (( SECONDS < deadline )); do
  if ready "$port_a" && ready "$port_b"; then
    echo "worker_fleet_ready ports=${port_a},${port_b}"
    exit 0
  fi
  sleep "$INTERVAL_SECONDS"
done

echo "worker_fleet_not_ready ports=${port_a},${port_b} timeout_seconds=$TIMEOUT_SECONDS" >&2
exit 1
