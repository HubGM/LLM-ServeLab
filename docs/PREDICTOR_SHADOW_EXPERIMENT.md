# Predictor Shadow Experiment

## Status

**NOT_RUN_OFFLINE_GATE_BLOCKED**

The CPU implementation and offline replay completed, but Prompt 5A's mandatory
prediction-quality gate failed. The experiment protocol says real Workers may
start only after that gate passes. Consequently:

- real shadow VALID runs: 0;
- shadow-off versus shadow-on serving overhead: not measured;
- real TTFT/E2E prediction error: not measured;
- predicted-best versus least-active agreement: not measured;
- timeout, drain-timeout, and pending-task claims for a GPU run: not measured;
- `llm-servelab-sglang-5a-a` and
  `llm-servelab-sglang-5a-b` were not created or modified.

No value in the offline report is presented as a real Prompt 5A shadow result.

## Prepared Protocol

The pinned Worker configuration uses the existing local image ID
`sha256:6e0b9f24bcf75cbe3ea72f22340eb9e85838220f3453a9044f419120e5ce79c6`,
the local Qwen3-8B model, ports 18910/18911, read-only model/cache mounts, 32 GiB
shared memory, bounded Docker logs, and exact project/owner/stage/worker labels.
The actual Gateway policy is least-active in both matched configs.

`scripts/run_predictor_shadow_5a.sh` always reruns the offline replay and exits
before Docker work unless the aggregate gate is `PASS` or
`PASS_WITH_WARNING`. The launch script refuses existing exact-name containers,
pulls or builds nothing, checks the two selected GPUs are idle, and creates
only the two Prompt 5A names. The stop script validates all ownership labels
before issuing:

```bash
docker stop -t 60 \
  llm-servelab-sglang-5a-a \
  llm-servelab-sglang-5a-b
```

It never removes containers, images, volumes, networks, or build cache.

After a future offline-quality fix, the real matrix still requires matched
traces, randomized shadow-off/on order, equal Worker warm-up, three repeats,
mixed 12/20 RPS, Poisson 12/20 RPS, burst 12 RPS, validity gates, atomic
resume checkpoints, external GPU-process monitoring, and unconditional
label-verified cleanup. The final gate must additionally show prediction p95
below 1 ms, p99 below 2 ms, no stable serving regression above 2%, no
HTTP/timeout/drain failures, and no background task leak.

## Decision

Prompt 5B active canary is **not allowed**. The default and Prompt 5A actual
router remain least-active, active KV routing remains disabled, and the next
work item is predictor generalization and rare-negative SLO calibration rather
than active routing.
