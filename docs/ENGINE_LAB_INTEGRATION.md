# Mini-SGLang Engine Lab Integration

## Scope

LLM-ServeLab keeps cluster-level routing experiments in this repository and
token-level engine scheduling experiments in an independent Mini-SGLang fork.
The upstream engine is not vendored here, and no claim is made that
Mini-SGLang was implemented from scratch.

| Field | Baseline |
| --- | --- |
| Official upstream | `https://github.com/sgl-project/mini-sglang.git` |
| Pinned upstream commit | `144024ee9cb96adf5fb6efba8898e6a61b42ad9f` |
| Engine Lab fork | `git@github.com:HubGM/mini-sglang.git` |
| Engine Lab branch | `feature/deadline-token-scheduler` |
| Engine Lab baseline commit | `b5a699e` |
| License | MIT |
| Docker image ID | `sha256:6e0b9f24bcf75cbe3ea72f22340eb9e85838220f3453a9044f419120e5ce79c6` |
| Model | Local Qwen3-8B, mounted read-only |
| GPU baseline | One NVIDIA RTX A6000 |
| Engine policy | `upstream_default` |

The Engine Lab source checkout is
`/lfs1/users/chyan/mini-sglang-engine-lab`. Runtime data is deliberately
separate at `/lfs1/users/chyan/mini-sglang-engine-lab-runtime`.

## Patch Summary

Prompt 6A introduces a minimal `BaseSchedulingPolicy` boundary and an
`UpstreamDefaultPolicy` that preserves the pinned prefill-first,
decode-fallback behavior. The policy receives immutable waiting/running
snapshots, available token and KV budgets, current batch state, and a monotonic
timestamp. Its decision records selected prefill/decode requests, prefill
chunk sizes, optional preemption IDs, reason codes, and decision latency.

The lab also contains:

- scheduler decision, waiting-time, and starvation telemetry;
- CPU scheduler/cache/benchmark tests;
- fixed-seed GPU token correctness checks;
- a resumable single-Worker benchmark and offline profiler harness;
- a minimal attributed backport of official upstream FlashInfer race fix
  `20fcd7f`.

The backport was required because the pinned baseline reused a pinned
FlashInfer planning buffer before its asynchronous H2D copy completed. The
unfixed long-prefill pilot produced a CUDA illegal-memory-access failure.

## Reproduction

The validated container exposed its internal Mini-SGLang port `1919` as host
loopback port `19161`. Inside the project container, the Worker command was:

```bash
PYTHONPATH=/workspace/engine-lab/python \
python -m minisgl \
  --model-path /models/Qwen3-8B \
  --host 0.0.0.0 \
  --port 1919 \
  --memory-ratio 0.75 \
  --max-running-requests 64 \
  --max-extend-length 4096 \
  --cuda-graph-max-bs 32 \
  --attention-backend fi \
  --cache-type radix \
  --scheduling-policy upstream_default \
  --scheduler-metrics-path \
    /workspace/runtime/results/server_scheduler_metrics.json
```

After the Worker is ready, run the complete three-repeat matrix from the
Engine Lab checkout:

```bash
cd /lfs1/users/chyan/mini-sglang-engine-lab
ENGINE_LAB_BASE_URL=http://127.0.0.1:19161/v1 \
ENGINE_LAB_TOKENIZER=/lfs1/users/chyan/models/Qwen3-8B \
ENGINE_LAB_RUNTIME_ROOT=/lfs1/users/chyan/mini-sglang-engine-lab-runtime \
  scripts/run_engine_baseline.sh

python benchmark/summarize_baseline.py \
  /lfs1/users/chyan/mini-sglang-engine-lab-runtime/results/baseline_final \
  /lfs1/users/chyan/mini-sglang-engine-lab-runtime/results/baseline_final_aggregate.json
```

The tracked analysis is in the Engine Lab's
`docs/ENGINE_ARCHITECTURE.md` and `docs/ENGINE_BASELINE_PROFILE.md`. Full
request records, logs, scheduler JSON, Nsight reports, and PyTorch traces stay
under `/lfs1/users/chyan/mini-sglang-engine-lab-runtime` and are not committed.

## Router And Scheduler Boundary

The LLM-ServeLab Gateway chooses a Worker replica. Its inputs include Worker
health, active load, live KV-prefix state, and shadow predicted latency. Its
output is one Worker endpoint. The default production-facing choice remains
`least-active`; KV-aware and predicted-latency policies remain explicit
experiments.

The Mini-SGLang engine scheduler runs inside the selected Worker. It chooses
the waiting and running requests used by the next GPU step, decides
prefill/decode/chunking behavior, and operates under token, request-table, and
KV-page limits. It does not choose among Worker replicas.

The integration contract is therefore:

1. Gateway selects one healthy Worker and forwards an OpenAI request.
2. The Worker tokenizes and admits the request to its local waiting queue.
3. The engine policy selects the next local GPU batch.
4. Worker-level lifecycle and latency signals return through the existing
   Gateway protocol; engine policy internals remain owned by the Engine Lab.

## Baseline Status

Prompt 6A completed 30/30 benchmark conditions and 360/360 requests after the
documented FlashInfer fix. Three fixed-seed, temperature-zero requests produced
identical token-ID sequences before and after the policy refactor.

The baseline is suitable for source analysis, policy-interface work, and
repeatable performance comparison. It is not yet a complete Prompt 6B gate:

- pinned upstream cancellation does not reach the scheduler, so cancellation
  KV cleanup is not proven;
- a scheduler child crash can leave the API process falsely ready;
- exception-path KV release is not yet proven end to end;
- decode ordering uses a set and is not a deterministic FIFO contract.

Prompt 6B should first close those lifecycle and readiness gaps, add A/B policy
overhead measurement, and only then implement and compare a deadline-aware
token scheduler. The cluster Router in this repository must remain unchanged
during that engine-level work.

## Compliance And Shared-Server Safety

Mini-SGLang engine, scheduler, cache, model, kernel, API, and distributed
runtime code originate from the official upstream project. The accurate
description is “based on Mini-SGLang, modified the token scheduler and
implemented experimental policies with correctness and performance gates.”

Only the labelled Prompt 6A container
`llm-servelab-engine-6a` may be operated for this baseline. Model files are
read-only, results stay under `/lfs1/users/chyan`, and no Docker image,
volume, network, or unrelated container may be modified or removed. Shared
Docker cleanup commands remain prohibited.
