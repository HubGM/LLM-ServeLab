#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
cleanup() {
  scripts/stop_servelab_worker_fleet_3cr_e2.sh || true
}
trap cleanup EXIT INT TERM
scripts/launch_sglang_worker_fleet_3cr_e2.sh \
  --image-id sha256:6e0b9f24bcf75cbe3ea72f22340eb9e85838220f3453a9044f419120e5ce79c6 \
  --model-path /lfs1/users/chyan/models/Qwen3-8B \
  --gpu-ids 0,1 \
  --base-port 18610
python scripts/run_scaling_e2.py \
  --repeats 2,3 \
  --manifest runtime/manifests/3cr-e2-matrix.json \
  --recovery-seconds 5
