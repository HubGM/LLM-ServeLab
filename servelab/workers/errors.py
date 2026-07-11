from __future__ import annotations


class WorkerClientError(RuntimeError):
    """Safe, client-facing description of an upstream worker failure."""

    status_code = 502
    error_type = "upstream_error"


class WorkerUnavailableError(WorkerClientError):
    status_code = 503
    error_type = "worker_unavailable"


class WorkerTimeoutError(WorkerClientError):
    status_code = 504
    error_type = "upstream_timeout"


class WorkerProtocolError(WorkerClientError):
    status_code = 502
    error_type = "upstream_protocol_error"


class WorkerHTTPError(WorkerClientError):
    error_type = "upstream_http_error"

    def __init__(self, status_code: int) -> None:
        self.upstream_status_code = status_code
        super().__init__(f"Upstream worker returned HTTP {status_code}")
