#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE_ID="sha256:6e0b9f24bcf75cbe3ea72f22340eb9e85838220f3453a9044f419120e5ce79c6"
MODEL_PATH="/lfs1/users/chyan/models/Qwen3-8B"
WORKERS_STARTED=0
CLEANUP_DONE=0
EXIT_STATUS="COMPLETED"
RESUME_EXISTING=0

if [[ "${1:-}" == "--resume-existing" ]]; then
  RESUME_EXISTING=1
  shift
fi
if [[ $# -ne 0 ]]; then
  echo "Usage: scripts/run_4co_g1.sh [--resume-existing]" >&2
  exit 2
fi

cleanup() {
  local exit_code=$?
  if (( CLEANUP_DONE )); then
    return
  fi
  CLEANUP_DONE=1
  if (( exit_code != 0 )); then
    EXIT_STATUS="FAILED"
  fi
  if (( WORKERS_STARTED )); then
    "$ROOT/scripts/stop_servelab_worker_fleet_4co.sh" || EXIT_STATUS="PARTIAL"
  fi
  python "$ROOT/scripts/check_4co_state.py" \
    --record-cleanup "$EXIT_STATUS" || true
}
cancel() {
  EXIT_STATUS="CANCELLED"
  exit 130
}
trap cleanup EXIT
trap cancel HUP INT TERM

cd "$ROOT"
mkdir -p \
  runtime/4co/manifests \
  runtime/4co/logs \
  runtime/4co/state \
  runtime/4co/calibration

if (( RESUME_EXISTING )); then
  scripts/start_servelab_worker_fleet_4co.sh
else
  scripts/launch_sglang_worker_fleet_4co.sh \
    --image-id "$IMAGE_ID" \
    --model-path "$MODEL_PATH" \
    --gpu-ids 0,1
fi
WORKERS_STARTED=1

python scripts/check_4co_state.py

python scripts/run_kv_cost_calibration_4co.py \
  --phase all \
  --resume \
  --skip-completed \
  --rerun-failed

python scripts/run_kv_noshared_gate_4co.py \
  --resume \
  --skip-completed \
  --rerun-failed
