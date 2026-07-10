# Docker and GPU Container Runtime Audit

Captured on 2026-07-10 on host `omnisky`. The audit was read-only: it did not
install, upgrade, remove, pull, restart, or clean any system or Docker resource.
No credential files, private keys, registry tokens, or environment variable
values were inspected or printed.

## Shared-Server Scope

This is a multi-user server. Docker daemon state and the data under
`/var/lib/docker` may belong to multiple users and projects. Container/image
counts and `docker system df` values in this document are global summaries, not
an ownership inventory. In particular, reported reclaimable space is not data
that the current user is authorized to remove.

All Docker cleanup, data-root migration, and daemon configuration changes must
be coordinated by the server administrator. LLM-ServeLab must follow
[`SHARED_SERVER_SAFETY.md`](SHARED_SERVER_SAFETY.md). The exact-name,
ownership-gated recovery record is in
[`MINISGLANG_BASELINE.md`](MINISGLANG_BASELINE.md).

## Result

**PASS**: the Docker daemon is available to the current user, Docker Compose v2
is installed, NVIDIA Container Toolkit is installed, and a short-lived local
CUDA container saw all 10 RTX A6000 GPUs with the host driver.

The earlier Docker conclusion was a check error. Docker CLI availability alone
does not prove daemon access, but the daemon and GPU passthrough are both now
directly verified.

## Client, Server, and GPU Runtime

These are separate layers:

- Docker Client is `/usr/bin/docker`. It parses commands and talks to a daemon.
- Docker Server is the daemon behind `unix:///var/run/docker.sock`. Images,
  containers, networks, and storage belong to this server.
- NVIDIA Container Toolkit connects Docker GPU DeviceRequests to the host NVIDIA
  driver. It injects devices and compatible driver libraries into a container;
  it does not replace the host driver.

| Item | Observed result |
| --- | --- |
| Docker Client | 20.10.21, API 1.41 |
| Docker Server | 20.10.21, API 1.41 |
| Docker Compose | v2.18.1 |
| Current context | `default` |
| Docker endpoint | `unix:///var/run/docker.sock` |
| Current user access | Yes; daemon queries succeed without sudo |
| NVIDIA Container Toolkit | 1.13.5 |
| `nvidia-docker2` | 2.13.0-1 |
| Named `nvidia` runtime in `docker info` | Not listed |
| Docker `--gpus` DeviceRequests path | Operational |
| GPU smoke test | Passed with all 10 GPUs visible |

`docker info` lists only runc/containerd runtime names, but this does not mean
GPU passthrough is unavailable on this host. The toolkit packages are installed,
historical containers retain GPU DeviceRequests, and a new `docker run --gpus
all` smoke test succeeded. The verified capability is more important than the
absence of a runtime literally named `nvidia` in the daemon's runtime map.

## GPU Passthrough Test

The test used the existing local image
`nvidia/cuda:12.2.0-base-ubuntu22.04` with `--pull=never`. It ran only
`nvidia-smi`, then exited and was removed.

- GPUs visible: 10 x NVIDIA RTX A6000
- Memory per GPU: 49,140 MiB
- Container-visible driver: 535.146.02
- Container-visible driver CUDA compatibility: 12.2
- Residual container: none (`--rm`)

No model, inference server, or long-running GPU process was started.

## Recoverable Mini-SGLang Environment

Two relevant historical containers were found and left untouched:

| Container | Image | Created | Status | GPU request | Network | Shared memory |
| --- | --- | --- | --- | --- | --- | ---: |
| `c35d173390ef` / `mini-sgl-dev` | `miles-img` | 2025-12-21 | Running | All GPUs | host | 64 GiB |
| `8b686d316501` / `miles-container` | `miles-img` | 2025-12-20 | Running | All GPUs | host | 64 GiB |

`mini-sgl-dev` bind-mounts `/lfs1/users/chyan/mini-sglang` at
`/workspace/mini-sglang`. Both containers use
`/opt/nvidia/nvidia_entrypoint.sh`, run `/bin/bash`, and mount user workspaces.
Only environment variable names were recorded; values were intentionally not
read or emitted.

The local image identity is:

- repository/tag: `miles-img:latest`
- image ID: `sha256:6e0b9f24bcf75cbe3ea72f22340eb9e85838220f3453a9044f419120e5ce79c6`
- created: 2025-12-20
- size: approximately 54 GB
- repository digest: unavailable for this local image

A short-lived GPU-0-only probe of the image reported:

| Component | Version/result |
| --- | --- |
| Python | 3.12.3 |
| PyTorch | 2.9.1+cu129 |
| `torch.version.cuda` | 12.9 |
| `torch.cuda.is_available()` | `True` |
| `torch.cuda.device_count()` | 1, as requested by the probe |
| SGLang | 0.5.6.post2 |
| Triton | 3.5.1 |
| FlashInfer | 0.5.3 |
| Mini-SGLang Python package | Not installed/importable in the base image |
| Mounted Mini-SGLang checkout | commit `144024ee9cb96adf5fb6efba8898e6a61b42ad9f` |

The mounted Mini-SGLang checkout currently has uncommitted changes, so the
commit alone is not a complete reproduction of the running development state.
The image also has no repository digest and uses a `latest` tag. It is useful for
recovery and investigation, but it is not yet a reproducible V2 worker image.

PyTorch cu129 successfully initialized on this host during the probe, despite
the driver reporting CUDA compatibility 12.2. This may depend on compatibility
libraries packaged in the image and must be revalidated for every pinned worker
image; it should not be generalized to arbitrary CUDA 12.9 images.

## Other Relevant Local Images

The daemon contains local SGLang, vLLM, CUDA, FlashInfer/VERL, and Triton-capable
images, including:

- `lmsysorg/sglang:v0.5.9`
- `lmsysorg/sglang:nightly-dev-20251208-5e2cda61`
- `vllm/vllm-openai:latest`
- `nvidia/cuda:12.1.1-runtime-ubuntu22.04`
- `nvidia/cuda:12.2.0-base-ubuntu22.04`
- `nvidia/cuda:12.4.0-base-ubuntu22.04`

No image was pulled during this audit. Existing containers and images were not
started, stopped, removed, or modified, apart from the explicitly disposable
smoke-test containers.

## Host nvcc Versus Container CUDA

The host PATH resolves `nvcc` to `/usr/bin/nvcc` 9.1, while
`/usr/local/cuda` points to CUDA 12.1. Host compiler selection is inconsistent
and must not leak into worker builds.

Container workers should bring their own pinned CUDA runtime, PyTorch, Triton,
and backend dependencies. Docker builds must not mount or copy the host nvcc,
CUDA libraries, or Python environment into the image.

The host NVIDIA driver remains the hard compatibility boundary. Containers do
not carry a kernel driver; the NVIDIA toolkit exposes the host devices and driver
libraries. A container CUDA runtime or framework must be compatible with driver
535.146.02, or provide a deliberately validated forward-compatibility path.

## Recommended Responsibility Split

Host / `llm-servelab` conda environment:

- FastAPI gateway
- cluster router
- benchmark client and trace replay
- report generation
- control-plane metrics and experiment manifests

Docker containers:

- vLLM workers
- SGLang workers
- Mini-SGLang Engine Lab
- CUDA, PyTorch, Triton, FlashInfer, NCCL, and backend-specific dependencies

This keeps the control plane lightweight while isolating conflicting GPU
software stacks per worker image.

## Storage and Shared Memory

Docker Root Dir is `/var/lib/docker` on the root filesystem.

| Resource | Observed usage |
| --- | --- |
| Root filesystem | 869 GB total, 807 GB used, 19 GB available, 98% used |
| `/lfs1` | 15 TB total, 13 TB used, 1.6 TB available, 90% used |
| Docker images | 287.9 GB; 99.46 GB reported reclaimable |
| Docker containers | 471.3 GB; 48.05 GB reported reclaimable |
| Docker default `/dev/shm` | 64 MiB |
| Historical Mini-SGLang `/dev/shm` | 64 GiB |

The root filesystem is the immediate capacity risk. This audit did not clean any
Docker data. New model weights and benchmark artifacts should live on a planned
large filesystem, not inside container writable layers. Worker launch manifests
must set an explicit shared-memory size; Docker's 64 MiB default is too small for
typical multi-process LLM inference.

Because the root partition and Docker data-root are shared, the 99.46 GB of image
data and 48.05 GB of container data reported as reclaimable cannot be attributed
to this user. The root-space issue requires administrator-led analysis and
coordinated cleanup. This project must not run prune, rm, rmi, or equivalent
commands against the shared daemon.

User-owned caches and results should be directed to `/lfs1/users/chyan` rather
than Docker writable layers:

```bash
export HF_HOME=/lfs1/users/chyan/.cache/huggingface
export TRANSFORMERS_CACHE=/lfs1/users/chyan/.cache/huggingface
export SERVELAB_RESULTS_DIR=/lfs1/users/chyan/llm-servelab/benchmark/results
```

These are recommended per-session settings only; the audit does not modify shell
profiles or global configuration.

## Reproducibility Requirements

Every V2 worker image and experiment manifest must pin and record:

- image repository;
- immutable image tag;
- image digest;
- PyTorch version;
- CUDA runtime version;
- backend and scheduler version/commit;
- Triton, FlashInfer, and NCCL versions when used;
- host driver version and selected GPU topology.

Do not use an unqualified or mutable `latest` tag for reproducible experiments.
Local development images without a repository digest must be rebuilt and pushed
to a controlled registry before they become benchmark baselines.

## Repeatable Check

Run the read-only audit without a GPU container test:

```bash
bash scripts/check_docker_gpu_runtime.sh
```

This returns `PARTIAL` because no test image was requested. To repeat the verified
GPU smoke test using an already-local image:

```bash
bash scripts/check_docker_gpu_runtime.sh \
  --test-image nvidia/cuda:12.2.0-base-ubuntu22.04
```

The script never pulls an image and uses no sudo.
