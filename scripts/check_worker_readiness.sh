#!/usr/bin/env bash
set -euo pipefail

URL=""
TIMEOUT_SECONDS=600
INTERVAL_SECONDS=5

usage() {
  cat <<'EOF'
Usage: scripts/check_worker_readiness.sh --url URL [options]

Options:
  --url URL                 Worker base URL, for example http://127.0.0.1:18300
  --timeout-seconds SECONDS Maximum readiness wait (default: 600)
  --interval-seconds SECONDS Poll interval (default: 5)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --url) URL="$2"; shift 2 ;;
    --timeout-seconds) TIMEOUT_SECONDS="$2"; shift 2 ;;
    --interval-seconds) INTERVAL_SECONDS="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "$URL" ]]; then
  echo "--url is required" >&2
  exit 2
fi

deadline=$((SECONDS + TIMEOUT_SECONDS))
while (( SECONDS < deadline )); do
  if curl --fail --silent --show-error "${URL%/}/health" >/dev/null 2>&1; then
    if curl --fail --silent --show-error "${URL%/}/v1/models" >/dev/null 2>&1; then
      echo "worker_ready url=${URL%/}"
      exit 0
    fi
  fi
  sleep "$INTERVAL_SECONDS"
done

echo "worker_not_ready url=${URL%/} timeout_seconds=$TIMEOUT_SECONDS" >&2
exit 1
