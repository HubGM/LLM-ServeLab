# ServeLab Hardware Inventory

Captured on 2026-07-10 for the `refactor/servelab-v2` baseline. This audit was
read-only: no CUDA, driver, runtime, or system package was installed or changed.

## Host Summary

| Item | Observed value |
| --- | --- |
| Hostname | `omnisky` |
| Linux distribution | Ubuntu 18.04.6 LTS (Bionic Beaver) |
| Kernel | `5.4.0-150-generic` |
| Architecture | `x86_64` |
| Project Python | `/lfs1/users/chyan/miniconda3/envs/llm-servelab/bin/python` |
| Python version | 3.11.13 |
| PyTorch | Not installed in the `llm-servelab` conda environment |
| NVIDIA driver | 535.146.02 |
| Driver-reported CUDA compatibility | 12.2 |
| Default CUDA toolkit | 12.1 (`/usr/local/cuda -> /usr/local/cuda-12.1`) |
| Default toolkit nvcc | 12.1.105 (`/usr/local/cuda/bin/nvcc`) |
| PATH nvcc | 9.1.85 (`/usr/bin/nvcc`) |
| GPU inventory | 10 x NVIDIA RTX A6000, 49,140 MiB each |
| Active NVLink | No active NVLink detected |
| NCCL | Not detected in conda, dpkg, or shared-library scans |
| Docker | Client and Server 20.10.21; daemon access verified |
| Docker Compose | v2.18.1 |
| NVIDIA container integration | Toolkit 1.13.5; all-GPU smoke test passed |
| Nsight Systems | Installed, 2023.1.2.43 |
| Prometheus server | Not installed; Python `prometheus-client` 0.25.0 is installed |
| Grafana server | Not installed |

## CUDA Interpretation

There are three CUDA version signals on this host, and they should not be
treated as interchangeable:

- `nvidia-smi` reports CUDA 12.2. This is the maximum CUDA driver API level
  advertised by driver 535.146.02, not a guarantee that a 12.2 toolkit is the
  active compiler toolchain.
- `/usr/local/cuda` resolves to CUDA 12.1, whose compiler is nvcc 12.1.105.
- The first `nvcc` on the current PATH is `/usr/bin/nvcc`, an old CUDA 9.1.85
  wrapper/binary.

V2 build and benchmark scripts must use an explicit CUDA toolkit path and log
it with every result. The project environment currently has no PyTorch package,
so there is no `torch.version.cuda` value to record.

## GPU Inventory

| GPU | Name | Memory | Driver | NUMA node |
| ---: | --- | ---: | --- | ---: |
| 0 | NVIDIA RTX A6000 | 49,140 MiB | 535.146.02 | 0 |
| 1 | NVIDIA RTX A6000 | 49,140 MiB | 535.146.02 | 0 |
| 2 | NVIDIA RTX A6000 | 49,140 MiB | 535.146.02 | 0 |
| 3 | NVIDIA RTX A6000 | 49,140 MiB | 535.146.02 | 0 |
| 4 | NVIDIA RTX A6000 | 49,140 MiB | 535.146.02 | 0 |
| 5 | NVIDIA RTX A6000 | 49,140 MiB | 535.146.02 | 1 |
| 6 | NVIDIA RTX A6000 | 49,140 MiB | 535.146.02 | 1 |
| 7 | NVIDIA RTX A6000 | 49,140 MiB | 535.146.02 | 1 |
| 8 | NVIDIA RTX A6000 | 49,140 MiB | 535.146.02 | 1 |
| 9 | NVIDIA RTX A6000 | 49,140 MiB | 535.146.02 | 1 |

### `nvidia-smi -L`

```text
GPU 0: NVIDIA RTX A6000 (UUID: GPU-b560b4cc-7f97-abc6-6f16-a543c7703ad6)
GPU 1: NVIDIA RTX A6000 (UUID: GPU-13452c90-96f6-4bf1-0041-76960196045c)
GPU 2: NVIDIA RTX A6000 (UUID: GPU-d0e73292-3727-5da4-8d9c-c1baf5d399f1)
GPU 3: NVIDIA RTX A6000 (UUID: GPU-3e5da3c2-6967-012f-6f00-e00a0c27789a)
GPU 4: NVIDIA RTX A6000 (UUID: GPU-ec9906d0-fbc2-5dc0-8b6b-21f6c6b753a1)
GPU 5: NVIDIA RTX A6000 (UUID: GPU-f00f9537-ce79-37b8-d917-6e8f92491fbc)
GPU 6: NVIDIA RTX A6000 (UUID: GPU-473940b9-ea4c-6b0e-ad5c-1eb735e72423)
GPU 7: NVIDIA RTX A6000 (UUID: GPU-3e54f8db-22aa-b7ba-087c-0896dc9c36e4)
GPU 8: NVIDIA RTX A6000 (UUID: GPU-80067186-b867-3960-4b37-9a8c632b7c93)
GPU 9: NVIDIA RTX A6000 (UUID: GPU-b696b403-5bca-85a8-76b7-0a9bf20b00e3)
```

## Topology and NVLink

The host is split into two five-GPU NUMA groups. GPU 0-4 are close to NUMA 0,
and GPU 5-9 are close to NUMA 1. Cross-group traffic is `SYS`, meaning it
crosses PCIe plus the CPU inter-socket interconnect. The topology contains no
`NV#` links.

### `nvidia-smi topo -m`

```text
        GPU0 GPU1 GPU2 GPU3 GPU4 GPU5 GPU6 GPU7 GPU8 GPU9 CPU Affinity  NUMA Affinity
GPU0     X   PXB  PXB  PXB  PXB  SYS  SYS  SYS  SYS  SYS  0-25,52-77   0
GPU1    PXB   X   PIX  PXB  PXB  SYS  SYS  SYS  SYS  SYS  0-25,52-77   0
GPU2    PXB  PIX   X   PXB  PXB  SYS  SYS  SYS  SYS  SYS  0-25,52-77   0
GPU3    PXB  PXB  PXB   X   PIX  SYS  SYS  SYS  SYS  SYS  0-25,52-77   0
GPU4    PXB  PXB  PXB  PIX   X   SYS  SYS  SYS  SYS  SYS  0-25,52-77   0
GPU5    SYS  SYS  SYS  SYS  SYS   X   PXB  PXB  PXB  PXB  26-51,78-103 1
GPU6    SYS  SYS  SYS  SYS  SYS  PXB   X   PIX  PXB  PXB  26-51,78-103 1
GPU7    SYS  SYS  SYS  SYS  SYS  PXB  PIX   X   PXB  PXB  26-51,78-103 1
GPU8    SYS  SYS  SYS  SYS  SYS  PXB  PXB  PXB   X   PIX  26-51,78-103 1
GPU9    SYS  SYS  SYS  SYS  SYS  PXB  PXB  PXB  PIX   X   26-51,78-103 1
```

`nvidia-smi nvlink --status` reports that all NVLink links are inactive for all
10 GPUs. This establishes that V2 cannot assume an active NVLink fabric on this
host. Physical bridge presence would require a separate chassis inspection.

## Runtime and Operations Tooling

| Component | Status | Evidence |
| --- | --- | --- |
| PyTorch | Not installed | Import in `llm-servelab` raises `ModuleNotFoundError` |
| NCCL | Not detected on host | No project-conda package, dpkg package, or host `libnccl.so` found; worker images may include NCCL |
| Docker Client/Server | Installed and usable | Both report 20.10.21; current user can query the daemon without sudo |
| Docker Compose | Installed | v2.18.1 |
| NVIDIA Container Toolkit | Installed and usable | 1.13.5; `docker run --gpus all` saw all 10 GPUs |
| Nsight Systems | Installed | `NVIDIA Nsight Systems version 2023.1.2.43` |
| Prometheus server | Not installed | Binary and dpkg package absent |
| Grafana server | Not installed | Binary and dpkg package absent |
| Prometheus client | Installed | `prometheus-client` 0.25.0 in project environment |

## V2 Implications

- Worker placement should be NUMA-aware. Treat GPU 0-4 and GPU 5-9 as two
  locality groups and penalize cross-socket coordination.
- Tensor-parallel experiments should begin within one NUMA group and explicitly
  measure PXB versus PIX pairs.
- Do not design around NVLink availability on this machine.
- Pin the selected CUDA toolkit in build scripts before adding vLLM, SGLang,
  PyTorch, or NCCL; the current PATH can silently select CUDA 9.1.
- Prefer pinned Docker worker images for GPU backends so the host nvcc and Python
  environment do not leak into vLLM, SGLang, or Mini-SGLang runtime builds.
- Docker itself is not missing. The remaining container risks are image/driver
  compatibility, immutable image identity, explicit shared memory, and storage
  pressure under `/var/lib/docker`.
- Record driver, toolkit, backend version, GPU set, and topology with every
  benchmark artifact.

## Docker Correction

An earlier CLI-only check was insufficient to determine Docker availability.
The follow-up audit verified all of the following:

- Docker Client and Server are both version 20.10.21.
- The current user can access the daemon through the default context without
  sudo.
- Docker Compose v2.18.1 is available.
- NVIDIA Container Toolkit 1.13.5 and `nvidia-docker2` 2.13.0 are installed.
- A local CUDA 12.2 base container saw all 10 RTX A6000 GPUs and driver
  535.146.02, then exited without residue.
- Historical `mini-sgl-dev` and `miles-container` containers and their local
  `miles-img` image are available for recovery.

The complete evidence and storage analysis are in
[`CONTAINER_RUNTIME_AUDIT.md`](CONTAINER_RUNTIME_AUDIT.md).
