#!/usr/bin/env bash
set -u

TEST_IMAGE=""

usage() {
  printf 'Usage: %s [--test-image <local-image>]\n' "$0"
  printf '\n'
  printf 'Runs read-only Docker and NVIDIA runtime checks.\n'
  printf 'No image is pulled. A GPU smoke test runs only with --test-image.\n'
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --test-image)
      if [[ $# -lt 2 ]]; then
        printf 'ERROR: --test-image requires a local image name.\n' >&2
        exit 1
      fi
      TEST_IMAGE="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      printf 'ERROR: unknown argument: %s\n' "$1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

print_section() {
  printf '\n[%s]\n' "$1"
}

finish() {
  local status="$1"
  local detail="$2"
  printf '\nRESULT: %s\n' "$status"
  printf 'DETAIL: %s\n' "$detail"
  if [[ "$status" == "BLOCKED" ]]; then
    exit 1
  fi
  exit 0
}

print_section "Docker client"
if ! command -v docker >/dev/null 2>&1; then
  finish "BLOCKED" "Docker CLI is not installed or not on PATH."
fi
docker --version

if docker compose version >/dev/null 2>&1; then
  docker compose version
else
  printf 'Docker Compose v2: not available\n'
fi

print_section "Docker context"
docker context ls || finish "BLOCKED" "Docker context inspection failed."

print_section "Docker server"
if ! docker version; then
  finish "BLOCKED" "Docker daemon is unavailable or the current user lacks permission."
fi

if ! docker info; then
  finish "BLOCKED" "Docker daemon info is unavailable."
fi

print_section "NVIDIA container integration"
RUNTIMES="$(docker info --format '{{json .Runtimes}}' 2>/dev/null || true)"
printf 'Configured Docker runtimes: %s\n' "${RUNTIMES:-unknown}"

if command -v nvidia-container-cli >/dev/null 2>&1; then
  nvidia-container-cli --version
else
  finish "BLOCKED" "nvidia-container-cli is not installed; GPU passthrough is unavailable."
fi

print_section "Relevant local images"
FOUND_RELEVANT=0
while IFS=$'\t' read -r repository tag image_id created size; do
  image_ref="${repository}:${tag}"
  case "${image_ref,,}" in
    *sglang*|*mini-sglang*|*vllm*|*pytorch*|*cuda*|*flashinfer*|*triton*|*miles*)
      printf '%s\t%s\t%s\t%s\n' "$image_ref" "$image_id" "$created" "$size"
      FOUND_RELEVANT=1
      ;;
  esac
done < <(docker images --format '{{.Repository}}\t{{.Tag}}\t{{.ID}}\t{{.CreatedAt}}\t{{.Size}}')

if [[ "$FOUND_RELEVANT" -eq 0 ]]; then
  printf 'No relevant local images found.\n'
fi

if [[ -z "$TEST_IMAGE" ]]; then
  finish "PARTIAL" "Docker daemon and NVIDIA toolkit are available; GPU passthrough was not tested because --test-image was not provided."
fi

print_section "GPU passthrough smoke test"
if ! docker image inspect "$TEST_IMAGE" >/dev/null 2>&1; then
  finish "PARTIAL" "The requested test image is not present locally; no image was pulled."
fi

printf 'Testing local image: %s\n' "$TEST_IMAGE"
if docker run --rm --pull=never --gpus all --entrypoint nvidia-smi "$TEST_IMAGE"; then
  finish "PASS" "Docker daemon and GPU passthrough are operational with the requested local image."
fi

finish "BLOCKED" "The local GPU smoke test failed; inspect Docker/NVIDIA runtime compatibility."
