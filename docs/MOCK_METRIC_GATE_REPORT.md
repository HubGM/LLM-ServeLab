# MockBackend Metric Gate Report

Date: 2026-07-15. Backend delay was 20 ms/token with five requested output
tokens. All artifacts remain under the ignored `benchmark/results/` tree.

| Mode | Load | Offered / sent / completed RPS | Completed | Drain timeout | Validity |
| --- | ---: | ---: | ---: | ---: | --- |
| closed loop | c=1 | 8.907 / 8.907 / 8.907 | 30/30 | 0 | VALID |
| closed loop | c=4 | 9.828 / 9.828 / 9.828 | 30/30 | 0 | VALID |
| closed loop | c=8 | 9.815 / 9.815 / 9.815 | 30/30 | 0 | VALID |
| open loop below capacity | 5 RPS | 5.000 / 5.000 / 5.000 | 50/50 | 0 | VALID |
| open loop overload | 20 RPS | 20.000 / 20.000 / 11.700 | 117/200 | 83 | WARNING |

Closed-loop Little's-Law estimates were 1.00, 3.80, and 7.08 average
in-flight requests for configured concurrency 1, 4, and 8. Queue and active
request gauges were both zero after the overload run. The 83 cancelled drain
requests had null E2E and were excluded from completed and successful RPS.

Gate result: PASS. The overload warning is expected evidence that offered,
sent, completed, and drain-timeout semantics remain distinct under pressure.
