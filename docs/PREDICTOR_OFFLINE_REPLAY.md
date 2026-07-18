# Predictor Offline Replay

## Method

The replay reads existing gitignored benchmark records but keeps only requests
from runs whose stored validity status is `VALID` and whose streaming TTFT and
E2E labels are complete. The loader immediately projects each row onto safe
numeric fields. It does not retain prompts, messages, request/session IDs,
prompt/output hashes, token IDs, block hashes, or tenant salts.

The 23,724 eligible observations are ordered by run timestamp and completion
time, then split without shuffling:

| Partition | Samples | Use |
|---|---:|---|
| Train, first 60% | 14,234 | fit coefficients and residual calibration |
| Validation, next 20% | 4,744 | inspection only; not added to training |
| Holdout, final 20% | 4,746 | final gate |

The fixed SLOs are TTFT <= 750 ms and E2E <= 2,500 ms. Four methods are
compared: per-Worker naive EWMA, analytical, direct online linear, and
analytical plus online residual. Final claims below use only holdout.

## Holdout Results

| Predictor | TTFT MAE ms | TTFT P90 error ms | E2E MAE ms | E2E P90 error ms |
|---|---:|---:|---:|---:|
| Naive EWMA | 28.81 | 66.81 | 73.44 | 184.32 |
| Analytical | 29.23 | 68.12 | 85.71 | 200.13 |
| Online linear | 37.74 | 98.57 | 86.61 | 218.18 |
| Analytical + residual | 37.74 | 98.62 | 85.43 | 214.16 |

The hybrid result regressed against naive EWMA by 31.0% for TTFT MAE, 47.6%
for TTFT P90 absolute error, and 16.3% for E2E MAE. The global chronological
split exposes a real distribution shift: the final period contains a
no-shared-prefix experiment regime that was absent from the earlier fit.

An environment-consistent no-shared-prefix sensitivity analysis keeps the same
chronological 60/20/20 rule over 3,456 observations. On its 692-request
holdout, hybrid TTFT MAE improved only 2.43%, TTFT P90 error improved 4.32%,
and E2E MAE improved 18.10%. This confirms that the global failure is not only
an artifact of regime shift: TTFT remains too noisy for the required 15%
improvement over a strong recent EWMA.

## Calibration

The global holdout contains only five SLO misses. Hybrid precision is 0.9989,
recall is 1.0, F1 is 0.9995, Brier score is 0.00105, and expected calibration
error is 0.00055. Those attractive aggregate values are class-imbalanced:
false-accept rate is 1.0 because every rare miss was predicted to pass.
Therefore the SLO classifier does not pass despite high F1.

Prediction coverage is 100%. The input feature cold-start rate is 1.73% and
the replay stale-feature rate is zero. The two-candidate CPU decision
microbenchmark measured p50 90.99 us, p95 92.62 us, and p99 96.34 us, so the
CPU low-overhead precondition passes with wide margin.

## Gate

Prompt 5A offline quality status is **FAIL**:

- TTFT improvement gate: FAIL.
- E2E improvement gate: FAIL on global holdout; PASS only in sensitivity.
- SLO F1 gate: PASS.
- False-accept reasonableness: FAIL on global holdout.
- CPU prediction decision p95/p99: PASS.

The prescribed experiment order permits real Workers only after CPU tests and
offline replay pass. No Prompt 5A container was created, no GPU benchmark was
run, and no holdout result was reused for training or SLO adjustment.

The machine-readable, aggregate-only result is
`benchmark/examples/predictor_offline_summary.json`.
