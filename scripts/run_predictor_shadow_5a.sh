#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

source /lfs1/users/chyan/miniconda3/bin/activate llm-servelab
python -m benchmark.predictor_replay

gate="$(
  python -c 'import json; print(json.load(open("benchmark/examples/predictor_offline_summary.json"))["offline_quality_gate"]["status"])'
)"
if [[ "$gate" != "PASS" && "$gate" != "PASS_WITH_WARNING" ]]; then
  echo "Prompt 5A offline gate is $gate; refusing Docker/GPU experiment" >&2
  exit 3
fi

echo "Offline gate passed. GPU runner is intentionally a separate, reviewable step."
echo "Launch only after shared-server ownership and GPU checks:"
echo "  scripts/launch_sglang_worker_fleet_5a.sh 0 1"
