# Mini-SGLang Read-Only Baseline

Captured on 2026-07-10 under the shared-server safety policy. This record used
only exact-name Docker inspect operations and previously captured version
evidence. It did not execute a command inside either running container and did
not create, start, stop, restart, pause, modify, tag, or delete any Docker object.

## Ownership Assessment

| Object | Assessment | Evidence |
| --- | --- | --- |
| Container `mini-sgl-dev` | `LIKELY_CONFIRMED` | Bind mounts are `/lfs1/users/chyan` and `/lfs1/users/chyan/mini-sglang`; name and mount match prior Mini-SGLang work |
| Container `miles-container` | `LIKELY_CONFIRMED` | Bind mounts are `/lfs1/users/chyan` and `/lfs1/users/chyan/miles`; name and mount match prior work |
| Image `miles-img:latest` | `BASELINE_ASSOCIATED` | Both confirmed containers reference its exact image ID |

The image's exclusive ownership cannot be proven from Docker metadata: it has no
user-specific owner label and may be shared by other containers or users. It is
therefore recorded only as the image associated with the confirmed containers.
It must not be retagged, rebuilt, removed, or otherwise modified by this project.

## Container Metadata

| Field | `mini-sgl-dev` | `miles-container` |
| --- | --- | --- |
| Created | 2025-12-21T07:36:50Z | 2025-12-20T07:45:25Z |
| State at audit | Running | Running |
| Working directory | `/root` | `/root` |
| Image ID | `sha256:6e0b9f24bcf75cbe3ea72f22340eb9e85838220f3453a9044f419120e5ce79c6` | Same |
| Shared memory | 68,719,476,736 bytes (64 GiB) | 68,719,476,736 bytes (64 GiB) |
| GPU DeviceRequests | Count `-1`, capability `gpu` (all GPUs) | Count `-1`, capability `gpu` (all GPUs) |
| Bind mounts | User root and `mini-sglang` source | User root and `miles` source |

Observed labels are generic NVIDIA/Ubuntu image labels and do not establish
ownership. Environment variables and their values were not inspected.

## Associated Image

| Field | Value |
| --- | --- |
| Tag | `miles-img:latest` |
| Image ID | `sha256:6e0b9f24bcf75cbe3ea72f22340eb9e85838220f3453a9044f419120e5ce79c6` |
| Created | 2025-12-20T07:26:12.979190486Z |
| Size | 53,995,777,939 bytes (approximately 54 GB) |
| Repository digest | Not available |

The mutable `latest` tag and missing repository digest make this unsuitable as
a formal reproducible baseline. The image is retained only as a read-only
recovery reference.

## Runtime Versions

These values come from the previously completed read-only runtime audit of the
same image. No new container or `docker exec` was used for this shared-server
baseline record.

| Component | Version/result |
| --- | --- |
| Python | 3.12.3 |
| PyTorch | 2.9.1+cu129 |
| `torch.version.cuda` | 12.9 |
| SGLang | 0.5.6.post2 |
| Triton | 3.5.1 |
| FlashInfer | 0.5.3 |
| `torch.cuda.is_available()` | `True` in the prior GPU-0-only probe |
| Visible GPU count | 1 in that intentionally GPU-0-only probe |
| Visible GPU | NVIDIA RTX A6000 |

Mini-SGLang is source-mounted rather than importable as an installed package in
the base image.

| Mini-SGLang source field | Value |
| --- | --- |
| Mounted source | `/lfs1/users/chyan/mini-sglang` |
| Commit | `144024ee9cb96adf5fb6efba8898e6a61b42ad9f` |
| Branch | `main` tracking `origin/main` |
| Git status | `DIRTY`: modified and untracked files are present |

The dirty source status means the commit does not fully describe the historical
development environment. No attempt was made to stage, commit, reset, clean, or
otherwise alter that separate repository.

## Baseline Use

This baseline may support read-only comparison and recovery planning. Before it
is used for a formal V2 benchmark, the owner should create a reproducible worker
image through a coordinated workflow that records an immutable tag and digest,
captures the Mini-SGLang source state, and uses explicit user-owned mounts for
models and results.

No Docker cleanup is authorized by this record.
