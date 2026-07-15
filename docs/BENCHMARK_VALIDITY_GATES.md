# Benchmark Validity Gates

Prompt 3C's interrupted open-loop scan is not a scaling baseline. Its arrival
window ended while outstanding requests were gathered without a bounded drain;
some summaries therefore mixed a short throughput denominator with requests
that completed much later. Those results, including the apparent 28.64 RPS /
154-second E2E conflict, are invalid for performance conclusions.

Each run now distinguishes scheduled/offered, sent, accepted (response header),
completed (full response or SSE `[DONE]`), successful, and SLO-good requests.
Drain-timeout and cancelled requests are never completed or successful and have
no E2E sample. Throughput uses only the configured measurement window.

Validity is `INVALID` for impossible count ordering or zero completions;
`WARNING` records drain timeouts and a Little's-Law consistency deviation; only
`VALID` runs may enter a scaling-efficiency calculation.
