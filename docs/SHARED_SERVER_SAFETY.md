# Shared GPU Server Safety Policy

This LLM-ServeLab checkout runs on a multi-user GPU server. The Docker daemon,
images, containers, volumes, networks, build cache, and Docker data-root are
shared infrastructure. An object being visible to the current user does not
prove that it belongs to this project or that the current user may change it.

## Non-Negotiable Rules

- LLM-ServeLab must not clean, delete, stop, restart, retag, rebuild, or otherwise
  modify shared Docker resources during audits or benchmarks.
- Only explicitly named objects whose ownership has been reasonably confirmed
  may be used as read-only baselines.
- Unknown objects, mounts outside `/lfs1/users/chyan`, and objects without enough
  ownership evidence are marked `OWNERSHIP_UNCONFIRMED` and left untouched.
- Docker capacity summaries are global. A reclaimable byte count does not mean
  that the data belongs to this user or may be removed by this user.
- Docker data-root cleanup, relocation, quota changes, and daemon configuration
  are administrator-owned operations.
- No audit may read or print registry credentials, Docker credential files,
  private keys, tokens, API keys, or sensitive environment variable values.

## Prohibited Commands

The project must not execute these commands or equivalent variants on this
shared host:

```text
docker system prune
docker image prune
docker container prune
docker volume prune
docker builder prune
docker rm
docker rmi
docker stop
docker restart
docker kill
docker commit
docker tag
```

The same prohibition applies to pausing containers, deleting networks or
volumes, changing daemon configuration, and creating replacement image tags.
Do not use sudo to bypass Docker access controls.

## Ownership Gate

Before inspecting a candidate baseline beyond basic existence and metadata:

1. Use the exact object name; do not enumerate unrelated Docker objects.
2. Confirm bind mounts are rooted under `/lfs1/users/chyan`.
3. Check that the name, working directory, labels, or mounted source are
   consistent with the user's project history.
4. Avoid environment values and container command lines that may contain
   credentials.
5. If evidence is insufficient, stop and mark the object
   `OWNERSHIP_UNCONFIRMED`.

Ownership confirmation is permission to record a read-only baseline, not
permission to mutate or delete the object. A shared image may be associated with
this project while still being used by other users.

## Storage Policy

Docker Root Dir is `/var/lib/docker` on the shared root partition. The root
partition currently has little free space, but individual users must not perform
Docker cleanup. Contact the server administrator for coordinated cleanup or
data-root migration.

User-owned model and experiment data should live under `/lfs1/users/chyan`, with
these project defaults:

```bash
export HF_HOME=/lfs1/users/chyan/.cache/huggingface
export TRANSFORMERS_CACHE=/lfs1/users/chyan/.cache/huggingface
export SERVELAB_RESULTS_DIR=/lfs1/users/chyan/llm-servelab/benchmark/results
```

These values are documentation only; this audit does not modify global or user
shell configuration.

Do not bake model weights, Hugging Face caches, benchmark results, or mutable
source trees into Docker images or container writable layers. Use explicit
user-owned bind mounts and record them in experiment manifests.

## Reproducibility Policy

- Do not use `latest` as a formal benchmark or release baseline.
- Record image repository, immutable tag, image ID/digest, CUDA, PyTorch,
  backend, scheduler commit, mounts, GPU set, shared memory, and host driver.
- A local image without a repository digest is a recovery artifact, not an
  immutable baseline.
- A dirty source checkout must be recorded as non-reproducible until its changes
  are committed or otherwise captured by the owner.

The currently confirmed Mini-SGLang recovery information is documented in
[`MINISGLANG_BASELINE.md`](MINISGLANG_BASELINE.md).
