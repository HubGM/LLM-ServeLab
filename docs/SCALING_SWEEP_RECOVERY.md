# Scaling Sweep Recovery

Every real run must use a bounded warm-up, measurement window, and independent
drain deadline. After measurement, no new arrivals are created; pending tasks
are awaited only until `drain_timeout_seconds`, then cancelled and marked
`drain_timeout`.

The prior global suite deadline was not sufficient because a child benchmark
could remain in drain. Do not reuse any partial Prompt 3C result for scaling
claims. Restart only from a completed validity-gated point, and use the
label-verifying stop command for the corresponding stage if a run is
interrupted.

For Prompt 3C-R the only allowed Worker names are
`llm-servelab-sglang-3cr-a` and `llm-servelab-sglang-3cr-b`; a future launcher
must refuse existing names and stop only exact project/owner/stage labels.
